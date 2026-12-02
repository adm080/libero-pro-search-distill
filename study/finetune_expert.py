"""Experiment 1b: update pi0.5's weights on the successes found by per-scene DYCORS.

Search-then-distill: the successful episodes from scene_dycors.py (both camera views,
state and executed action at every control step) become imitation data. pi0.5 is
trained with its own flow-matching loss on (observation, next 50 actions) samples.

What is trained (fits a 16 GB GPU), with the vision-language backbone frozen:
  --mode lora (default): LoRA adapters on the action expert's attention q/v projections
    plus the action/time projections -- LeRobot's default pi0.5 PEFT targets -- or, with
    --targets all-expert, on every linear layer of the expert. Saved as
    adapter.safetensors and merged into the weights at evaluation time.
  --mode full-expert: every working weight of the action expert (~430M: attention, MLP,
    the time-conditioned norm layers, the action/time projections; not its unused 263M
    text head). Adafactor without momentum, a 32-bit master copy of each 16-bit weight,
    and each weight is updated inside the backward pass as soon as its gradient is ready,
    so the full set of gradients never sits in memory. Saved as expert.safetensors.
Both are loaded with serve_policy_official.py --adapter <file>.

Recipe options (defaults reproduce the runs above; the openpi values are from its pi05_libero
config and models/model.py):
  --tail-weight W   loss weight of chunk steps after --head-steps (10, PI's action horizon); only
                    the first 5 run before the next replan, so the far tail should count less.
  --augment         openpi's image augmentation (main camera: 95% crop + up to 5 degrees rotation;
                    both cameras: colour jitter).
  --ema D           exponential moving average of the expert weights (openpi: 0.999), kept in 32-bit
                    on the CPU and saved as ema-expert.safetensors next to expert.safetensors.
  --task-balance    draw training frames uniformly (frames), or tasks first with weight
                    (task frames)^0.5 (sqrt) or equally (equal), then a frame of that task.
  --exclude FILE    leave out listed <stage>/<episode> names (runs/ejection-audit/flagged.txt).
  --weights FILE    sample weights from sort_data.py: frames are drawn in proportion to their weight
                    (episodes weighted 0 are not loaded); with --task-balance, tasks count weighted frames.
  --init-expert F   start from an earlier round's expert weights (incremental training) instead of the
                    checkpoint's own expert.
"""
import argparse
import collections
import ctypes
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file
from peft import LoraConfig, inject_adapter_in_model
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from pi05_policy import FrozenPi05, batch_from_observation, ROOT

TARGETS = r"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))"
# Option A: every linear layer of the action expert (attention and MLP) plus the projections.
TARGETS_ALL = (r"(.*\.gemma_expert\..*\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
               r"|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))")


def load_episodes(run_dirs, scenes=None, stride=1, exclude=(), weights=None):
    """Successful episodes. Observations are kept every `stride` control steps (the training
    samples; neighbouring frames are near-duplicates), actions at every step. weights (sort_data.py):
    {name: weight or per-step weights}; an episode whose weights are all 0 is not loaded."""
    episodes = []
    for run in run_dirs:
        for f in sorted((Path(run) / "successes").glob("*.npz")):
            scene = int(re.match(r"scene(\d+)_", f.stem).group(1))
            if scenes is not None and scene not in scenes:
                continue
            name = f"{Path(run).name}/{f.stem}"
            if name in exclude:  # e.g. runs/ejection-audit/flagged.txt
                print(f"excluding {name} (ejection audit)", flush=True)
                continue
            w = 1.0 if weights is None else weights.get(name, 1.0)
            if not np.any(np.asarray(w) > 0):
                continue
            try:
                z = np.load(f)
                action = z["action"]
                keep = np.arange(0, len(action), stride)
                episode = {"name": name, "scene": scene, "frames": keep,
                           "weight": np.asarray(w, dtype=np.float64)[keep] if np.ndim(w) else np.full(len(keep), float(w)),
                           "image": z["image"][keep], "wrist": z["wrist"][keep], "state": z["state"][keep],
                           "action": action, "instruction": str(z["instruction"])}
            except Exception as exc:  # e.g. a file cut short when a run was stopped at its deadline
                print(f"skipping unreadable {f}: {exc!r}", flush=True)
                continue
            episodes.append(episode)
    return episodes


def make_batch(episodes, picks, chunk=50):
    """picks: (episode, kept-frame index); the action target is the next `chunk` executed actions."""
    images, wrists, states, actions, prompts = [], [], [], [], []
    for e, j in picks:
        ep = episodes[e]
        t = ep["frames"][j]
        a = ep["action"][t:t + chunk]
        if len(a) < chunk:  # hold the final command past the end of the episode
            a = np.concatenate([a, np.repeat(a[-1:], chunk - len(a), axis=0)])
        images.append(ep["image"][j])
        wrists.append(ep["wrist"][j])
        states.append(ep["state"][j])
        actions.append(a)
        prompts.append(ep["instruction"])
    batch = batch_from_observation({"image": np.stack(images), "wrist_image": np.stack(wrists),
                                    "state": np.stack(states)}, prompts)
    batch["action"] = torch.from_numpy(np.stack(actions).astype(np.float32))
    return batch


TASK_RE = re.compile(r"suite-(?:r\d+-)?([a-z]+)-(\d+)")


def task_key(episode):
    m = TASK_RE.match(episode["name"].split("/")[0])
    return f"{m.group(1)}-{m.group(2)}" if m else episode["instruction"]


def make_sampler(episodes, train_frames, mode, batch_size):
    """Returns (draw, task shares). frames: uniform over all training frames (the original scheme);
    sqrt / equal: a task first, with weight (its training frames)^0.5 or 1, then one of its frames.
    With sample weights (--weights), "frames" counts weighted frames and frames are drawn by weight."""
    fw = [episodes[i]["weight"][j] for i, j in train_frames]
    weighted = any(w != 1.0 for w in fw)
    if mode == "frames":
        if not weighted:
            return (lambda: random.sample(train_frames, batch_size)), {}
        return (lambda: random.choices(train_frames, fw, k=batch_size)), {}
    by_task, by_task_w = collections.defaultdict(list), collections.defaultdict(list)
    for pick, w in zip(train_frames, fw):
        if w > 0:
            by_task[task_key(episodes[pick[0]])].append(pick)
            by_task_w[task_key(episodes[pick[0]])].append(w)
    tasks = sorted(by_task)
    weights = [sum(by_task_w[t]) ** {"sqrt": 0.5, "equal": 0.0}[mode] for t in tasks]
    shares = {t: round(w / sum(weights), 4) for t, w in zip(tasks, weights)}
    if not weighted:
        return (lambda: [random.choice(by_task[t]) for t in random.choices(tasks, weights, k=batch_size)]), shares
    return (lambda: [random.choices(by_task[t], by_task_w[t])[0] for t in random.choices(tasks, weights, k=batch_size)]), shares


def augment(batch):
    """openpi's training augmentation (models/model.py, preprocess_observation): the main camera gets a
    random crop of 95% per side, resized back, and a rotation of up to 5 degrees; both cameras get colour
    jitter (brightness 0.3, contrast 0.4, saturation 0.5). Images are float in [0, 1] here."""
    import torchvision.transforms.v2.functional as F
    for key, geometric in (("observation.images.image", True), ("observation.images.image2", False)):
        out = []
        for img in batch[key]:
            if geometric:
                h, w = img.shape[-2:]
                ch, cw = int(h * 0.95), int(w * 0.95)
                img = F.crop(img, random.randint(0, h - ch), random.randint(0, w - cw), ch, cw)
                img = F.rotate(F.resize(img, [h, w], antialias=True), random.uniform(-5.0, 5.0))
            img = F.adjust_brightness(img, random.uniform(0.7, 1.3))
            img = F.adjust_contrast(img, random.uniform(0.6, 1.4))
            out.append(F.adjust_saturation(img, random.uniform(0.5, 1.5)).clamp(0, 1))
        batch[key] = torch.stack(out)
    return batch


def chunk_weighted_loss(policy, batch, weights):
    """pi0.5's own flow-matching loss (the steps of PI05Policy.forward), averaged over the chunk with a
    weight per step instead of uniformly."""
    assert policy.config.rtc_training_max_delay == 0, "chunk weights assume no RTC prefix"
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    actions = policy.prepare_action(batch)
    noise = policy.model.sample_noise(actions.shape, actions.device)
    t = policy.model.sample_time(actions.shape[0], actions.device)
    losses = policy.model.forward(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                  actions, noise, t, states=states, state_masks=state_masks)
    losses = losses[:, :, :policy.config.output_features[ACTION].shape[0]].mean(dim=2)  # (batch, chunk)
    return (losses * weights).sum(dim=1).mean() / weights.sum()


def attach_lora(policy, rank, alpha, targets=TARGETS):
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets)
    inject_adapter_in_model(config, policy)
    trainable = 0
    for name, param in policy.named_parameters():
        is_lora = "lora_" in name
        param.requires_grad = is_lora
        if is_lora:
            param.data = param.data.float()
            trainable += param.numel()
    return trainable


EXPERT_PREFIXES = ("model.paligemma_with_expert.gemma_expert.", "model.action_in_proj", "model.action_out_proj",
                   "model.time_mlp_in", "model.time_mlp_out")


def attach_full_expert(policy):
    """Train every working parameter of the action expert (not its unused text head) plus projections."""
    trainable = []
    for name, param in policy.named_parameters():
        use = name.startswith(EXPERT_PREFIXES) and "lm_head" not in name and "embed_tokens" not in name
        param.requires_grad = use
        if use:
            trainable.append((name, param))
    return trainable


def fused_step(p, m, opt, lr_now):
    """Backward hook: update one weight (via its master copy m) as soon as its gradient is complete."""
    def hook(_):
        if m is not p:
            m.grad = p.grad.float()
            p.grad = None
        opt.param_groups[0]["lr"] = lr_now[0]
        opt.step()
        m.grad = None
        if m is not p:
            with torch.no_grad():
                p.copy_(m)
    return hook


def main(args):
    if sys.platform == "win32":  # keep the PC awake while this process runs (released when it exits)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wrapper = FrozenPi05(Path(args.checkpoint))  # before the data, so their RAM peaks do not add up
    if args.init_expert:  # start from an earlier round's action expert instead of the checkpoint's own
        from safetensors.torch import load_file
        start = load_file(args.init_expert)
        state = wrapper.policy.state_dict()
        assert set(start) <= set(state), "init-expert tensors do not match the policy"
        with torch.no_grad():
            for name, tensor in start.items():
                state[name].copy_(tensor.to(device=state[name].device, dtype=state[name].dtype))
        print(f"expert initialised from {args.init_expert} ({len(start)} tensors)", flush=True)
    exclude = set(Path(args.exclude).read_text().split()) if args.exclude else set()
    sample_weights = json.loads(Path(args.weights).read_text()) if args.weights else None
    episodes = load_episodes(args.runs, set(args.scenes) if args.scenes else None, args.frame_stride, exclude,
                             sample_weights)
    assert episodes, "no successful episodes found"
    scenes = sorted({e["scene"] for e in episodes})
    val_scenes = set(scenes[-args.val_scenes:]) if args.val_scenes else set()
    train_idx = [i for i, e in enumerate(episodes) if e["scene"] not in val_scenes]
    val_idx = [i for i, e in enumerate(episodes) if e["scene"] in val_scenes]
    train_frames = [(i, j) for i in train_idx for j in range(len(episodes[i]["frames"]))]
    val_step = max(1, 5 // args.frame_stride)  # stride 1: every 5th step, as before
    val_frames = [(i, j) for i in val_idx for j in range(0, len(episodes[i]["frames"]), val_step)]
    draw, task_shares = make_sampler(episodes, train_frames, args.task_balance, args.batch_size)
    chunk_weights = None
    if args.tail_weight != 1.0:
        chunk_weights = torch.ones(wrapper.config.chunk_size, device="cuda")
        chunk_weights[args.head_steps:] = args.tail_weight
        head_only = (chunk_weights == 1.0).float()
    assert not args.ema or args.mode == "full-expert", "--ema is implemented for --mode full-expert"

    wrapper._hook.remove()  # the feature-capture hook is only for inference
    policy = wrapper.policy
    targets = TARGETS_ALL if args.targets == "all-expert" else TARGETS
    lr_now = [0.0]
    masters, optimizer = [], None
    if args.mode == "lora":
        trainable = attach_lora(policy, args.rank, args.alpha, targets)
        params = [p for p in policy.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    else:
        # Update size is bounded by Adafactor's own clipping (no global gradient-norm clip,
        # since the gradients are never all present at once).
        assert args.accumulate == 1, "full-expert mode updates each weight inside the backward pass"
        from transformers.optimization import Adafactor
        named = attach_full_expert(policy)
        trainable = sum(p.numel() for _, p in named)
        for name, p in named:
            # 16-bit weights get a 32-bit master copy so small updates are not rounded away.
            m = p.detach().float().clone().requires_grad_(True) if p.dtype != torch.float32 else p
            opt = Adafactor([m], lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False,
                            beta1=None, weight_decay=0.0, clip_threshold=1.0)
            p.register_post_accumulate_grad_hook(fused_step(p, m, opt, lr_now))
            masters.append((name, p, m))
    ema = {name: m.detach().float().cpu().clone() for name, _, m in masters} if args.ema else None
    policy.model.gradient_checkpointing_enable()
    policy.train()
    meta = {"episodes": len(episodes), "train_episodes": len(train_idx), "val_episodes": len(val_idx),
            "train_frames": len(train_frames), "val_frames": len(val_frames), "scenes": scenes,
            "val_scenes": sorted(val_scenes), "trainable_parameters": trainable, "excluded": sorted(exclude),
            "weighted_train_frames": round(float(sum(episodes[i]["weight"][j] for i, j in train_frames)), 1),
            "task_shares": task_shares, "args": vars(args), "base": wrapper.metadata}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("args", "base")}), flush=True)

    def evaluate():
        """Unweighted loss (comparable with earlier runs) and, with chunk weights, the loss on the head steps."""
        if not val_frames:
            return {}
        policy.eval()
        losses, heads = [], []
        with torch.no_grad():
            for k in range(0, len(val_frames), args.batch_size):
                batch = wrapper.preprocess(make_batch(episodes, val_frames[k:k + args.batch_size]))
                loss, _ = policy.forward(batch)
                losses.append(float(loss))
                if chunk_weights is not None:
                    heads.append(float(chunk_weighted_loss(policy, batch, head_only)))
        policy.train()
        return {"val_loss": float(np.mean(losses)), **({"val_head_loss": float(np.mean(heads))} if heads else {})}

    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    started = time.perf_counter()
    running = []
    for step in range(args.steps):
        lr_now[0] = args.lr * min(1.0, (step + 1) / args.warmup)
        batch = wrapper.preprocess(make_batch(episodes, draw()))
        if args.augment:
            batch = augment(batch)
        if chunk_weights is None:
            loss, _ = policy.forward(batch)
        else:
            loss = chunk_weighted_loss(policy, batch, chunk_weights)
        (loss / args.accumulate).backward()  # full-expert mode: weights are updated here
        running.append(loss.item())
        if ema is not None and (step + 1) % args.ema_every == 0:
            d = args.ema ** args.ema_every
            with torch.no_grad():
                for name, _, m in masters:
                    ema[name].mul_(d).add_(m.detach().float().cpu(), alpha=1 - d)
        if optimizer is not None and (step + 1) % args.accumulate == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % args.log_every == 0 or step == 0:
            row = {"step": step + 1, "train_loss": float(np.mean(running[-args.log_every:])),
                   "lr": lr_now[0], "seconds": round(time.perf_counter() - started, 1),
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
                row.update(evaluate())
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    if args.mode == "lora":
        adapter = {n: p.detach().to(torch.float32).cpu().contiguous() for n, p in policy.named_parameters() if "lora_" in n}
        save_file(adapter, str(out / "adapter.safetensors"))
        (out / "adapter.json").write_text(json.dumps({"rank": args.rank, "alpha": args.alpha, "targets": targets,
                                                      "checkpoint": str(args.checkpoint), "tensors": len(adapter)}, indent=2))
    else:
        weights = {n: p.detach().cpu().contiguous() for n, p, _ in masters}
        save_file(weights, str(out / "expert.safetensors"))
        if ema is not None:  # the name must end in expert.safetensors for serve_policy_official.py
            save_file({n: ema[n].to(p.dtype).contiguous() for n, p, _ in masters}, str(out / "ema-expert.safetensors"))
        (out / "expert.json").write_text(json.dumps({"mode": "full-expert", "checkpoint": str(args.checkpoint),
                                                     "tensors": len(weights), "parameters": trainable}, indent=2))
    (out / "completion.json").write_text(json.dumps({"steps": args.steps, "seconds": time.perf_counter() - started}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["runs/scene-dycors-spatial1"])
    p.add_argument("--exclude", default=None, help="file listing <stage>/<episode> names to leave out (ejection audit)")
    p.add_argument("--weights", default=None, help="sample weights from sort_data.py (runs/data-weights/*.json)")
    p.add_argument("--init-expert", default=None, help="expert.safetensors of an earlier round to start from")
    p.add_argument("--scenes", type=int, nargs="*", default=None)
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints/pi05-libero-official"))
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--targets", choices=["qv", "all-expert"], default="qv")
    p.add_argument("--mode", choices=["lora", "full-expert"], default="lora")
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--val-scenes", type=int, default=3)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--frame-stride", type=int, default=1, help="keep observations every k control steps")
    p.add_argument("--tail-weight", type=float, default=1.0, help="loss weight of chunk steps after --head-steps")
    p.add_argument("--head-steps", type=int, default=10)
    p.add_argument("--augment", action="store_true", help="openpi's image augmentation")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of the expert weights (0 = off)")
    p.add_argument("--ema-every", type=int, default=10, help="update the EMA every k steps (decay^k)")
    p.add_argument("--task-balance", choices=["frames", "sqrt", "equal"], default="frames")
    p.add_argument("--output", required=True)
    main(p.parse_args())
