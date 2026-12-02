"""Strictly loaded, frozen public Pi0.5 policy and reusable context features."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import sentencepiece
import torch
from safetensors.torch import load_file

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints/pi05-libero-v044"
torch.set_num_threads(8)


class PublicPaligemmaTokenizer:
    """The original OpenPI SentencePiece vocabulary, with its BOS/padding rules.

    The public file is the same asset directly loaded by OpenPI. This small
    adapter supplies the tokenizer interface expected by LeRobot's processor.
    No remote model code or account login is used.
    """

    def __init__(self, path):
        data = Path(path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=data)

    def __call__(self, texts, max_length, truncation, padding, padding_side, return_tensors):
        assert padding == "max_length" and padding_side == "right" and return_tensors == "pt"
        if isinstance(texts, str):
            texts = [texts]
        ids, masks = [], []
        for text in texts:
            tokens = self.sp.encode(text, add_bos=True)
            if len(tokens) > max_length and not truncation:
                raise ValueError("Prompt exceeds tokenizer limit")
            tokens = tokens[:max_length]
            count = len(tokens)
            ids.append(tokens + [0] * (max_length - count))
            masks.append([1] * count + [0] * (max_length - count))
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long)}


def configuration(path=CHECKPOINT):
    config = PI05Config.from_pretrained(path)
    config.compile_model = False  # No Windows Triton dependency; same eager model math.
    config.gradient_checkpointing = False
    config.n_action_steps = 10  # Released checkpoint's documented evaluation setting.
    config.push_to_hub = False
    assert not config.use_visual_memory and not config.use_proprioceptive_memory
    return config


def processors(config, path=CHECKPOINT):
    return make_pre_post_processors(config, path, preprocessor_overrides={
        "device_processor": {"device": "cuda"},
        "tokenizer_processor": {"tokenizer": PublicPaligemmaTokenizer(path / "paligemma_tokenizer.model")},
    })


def batch_from_observation(obs, prompt):
    def image(value):
        value = np.asarray(value)
        if value.ndim == 3:
            value = value[None]
        assert value.dtype == np.uint8 and value.shape[-1] == 3
        return torch.from_numpy(value.copy()).permute(0, 3, 1, 2).float() / 255
    state = np.asarray(obs["state"], dtype=np.float32)
    if state.ndim == 1:
        state = state[None]
    prompts = [prompt] * len(state) if isinstance(prompt, str) else list(prompt)
    return {"observation.images.image": image(obs["image"]),
            "observation.images.image2": image(obs["wrist_image"]),
            "observation.state": torch.from_numpy(state.copy()), "task": prompts}


class FrozenPi05:
    def __init__(self, checkpoint=CHECKPOINT):
        start = time.perf_counter()
        self.path = Path(checkpoint)
        manifest = json.loads((self.path / "verified-manifest.json").read_text())
        self.config = configuration(self.path)
        self.config.device = "cpu"
        # Never use the upstream loader's catch-and-return-random-weights fallback.
        self.policy = PI05Policy(self.config)
        self.policy.to("cuda")
        self.config.device = "cuda"
        source = load_file(self.path / "model.safetensors")
        remapped = self.policy._convert_openpi_state_dict(source)
        loaded = self.policy.load_state_dict(remapped, strict=True)
        assert not loaded.missing_keys and not loaded.unexpected_keys
        checked = 0
        for name, tensor in self.policy.state_dict().items():
            reference = remapped[name].reshape(-1)
            actual = tensor.reshape(-1)
            if actual.numel():
                ix = torch.tensor([0, actual.numel() // 2, actual.numel() - 1])
                torch.testing.assert_close(actual[ix.to(actual.device)].cpu(),
                                           reference[ix].to(actual.dtype), rtol=0, atol=0)
                checked += 1
        del source, remapped
        self.policy.requires_grad_(False)
        self.policy.eval()
        self.preprocess, self.postprocess = processors(self.config, self.path)
        self._vision = []
        projector = self.policy.model.paligemma_with_expert.paligemma.model.multi_modal_projector
        self._hook = projector.register_forward_hook(self._capture_vision)
        self.metadata = {"repo": manifest["repo"], "revision": manifest["revision"],
                         "parameters": sum(p.numel() for p in self.policy.parameters()),
                         "verified_state_tensors": checked, "trainable_parameters": 0,
                         "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                         "replan_steps": 10, "diffusion_steps": self.config.num_inference_steps,
                         "load_seconds": time.perf_counter() - start}

    def _capture_vision(self, module, args, output):
        self._vision.append(output.detach().float().mean(dim=1))

    @torch.inference_mode()
    def infer(self, obs, prompt, seed=7):
        self._vision.clear()
        batch = self.preprocess(batch_from_observation(obs, prompt))
        batch_size = len(batch["observation.state"])
        seeds = [int(seed) + i for i in range(batch_size)] if np.ndim(seed) == 0 else list(seed)
        assert len(seeds) == batch_size
        # Per-example generators make sampling independent of evaluation batching.
        noise = torch.stack([torch.randn((50, 32), device="cuda",
                              generator=torch.Generator(device="cuda").manual_seed(int(s))) for s in seeds])
        torch.cuda.synchronize()
        start = time.perf_counter()
        normalized = self.policy.predict_action_chunk(batch, noise=noise)
        actions = self.postprocess(normalized).cpu().numpy()
        batch_size = len(actions)
        vision = torch.cat(self._vision).reshape(3, batch_size, -1)[:2]
        features = vision.permute(1, 0, 2).reshape(batch_size, -1).cpu().numpy()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        assert actions.shape == (batch_size, 50, 7) and np.isfinite(actions).all()
        assert features.shape == (batch_size, 4096) and np.isfinite(features).all()
        return {"actions": actions, "features": features,
                "normalized_state": batch["observation.state"].cpu().numpy(),
                "inference_seconds": np.asarray(seconds)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation", type=Path, default=ROOT / "evidence/libero/libero_spatial-observation.npz")
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()
    obs = np.load(args.observation)
    prompt = str(obs["prompt"])
    out = ROOT / "evidence/policy"
    out.mkdir(parents=True, exist_ok=True)
    if args.preprocess_only:
        pre, post = processors(configuration())
        batch = pre(batch_from_observation(obs, prompt))
        info = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "finite": bool(torch.isfinite(v).all())}
                for k, v in batch.items() if isinstance(v, torch.Tensor)}
        (out / "preprocessing-smoke.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
    else:
        policy = FrozenPi05()
        result = policy.infer(obs, prompt)
        np.savez_compressed(out / "first-inference.npz", **result)
        metadata = {**policy.metadata, "inference_seconds": float(result["inference_seconds"]),
                    "action_shape": list(result["actions"].shape),
                    "feature_shape": list(result["features"].shape),
                    "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 1024**3}
        (out / "model-smoke.json").write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata, indent=2), flush=True)
