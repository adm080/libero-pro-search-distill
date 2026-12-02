"""Fit on train episodes, select on validation episodes, then score untouched test episodes."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

from rbf_memory import encode, fit_encoder, local_prediction, support_radius, RBFMemory


def load_split(root, protocol, split):
    grouped = {}
    for episode, label in protocol["splits"].items():
        if label != split:
            continue
        with np.load(root / f"episode-{int(episode):04d}.npz", allow_pickle=False) as data:
            task = int(data["task_id"][0])
            grouped.setdefault(task, []).append({k: data[k] for k in data.files})
    return {task: {k: np.concatenate([d[k] for d in rows]) for k in rows[0]} for task, rows in grouped.items()}


def episode_equal_mse(pred, target, episodes, scale):
    # Robosuite clips motion commands; apply that same rule to every method.
    loss = np.mean(((np.clip(pred[..., :6], -1, 1) - target[..., :6]) / scale) ** 2, axis=(1, 2))
    return float(np.mean([np.mean(loss[episodes == e]) for e in np.unique(episodes)]))


def main(args):
    source, out = Path(args.features), Path(args.output)
    assert (source / "completion.json").exists(), "Feature extraction must complete before fitting"
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((source / "protocol.json").read_text())
    labels = protocol["splits"]
    sets = {s: {e for e, v in labels.items() if v == s} for s in ["train", "validation", "offline_test"]}
    assert not any(sets[a] & sets[b] for a, b in itertools.combinations(sets, 2))
    train, validation = load_split(source, protocol, "train"), load_split(source, protocol, "validation")
    state_weights = [.5, 1., 2.]
    settings = []
    for method in ["nearest", "rbf"]:
        for w, k, bw, alpha, clip in itertools.product(state_weights,
                [1] if method == "nearest" else [8, 16],
                [1.] if method == "nearest" else [.5, 1., 2.],
                [0., .25, .5, 1.], [.1, .25, .5]):
            settings.append({"method": method, "state_weight": w, "neighbors": k,
                             "bandwidth": bw, "ridge": .01, "alpha": alpha, "clip": clip})
    losses = np.zeros(len(settings))
    files, scales = {}, {}
    started = time.perf_counter()
    counts = {s: len(v) for s, v in sets.items()}
    for task, data in sorted(train.items()):
        val = validation[task]
        encoder = fit_encoder(data["features"], data["state"])
        residuals = data["expert_actions"][:, :, :6] - data["base_actions"][:, :, :6]
        scale = np.maximum(np.std(data["expert_actions"][:, :, :6], axis=(0, 1)), .05)
        scales[str(task)] = scale.tolist()
        for w in state_weights:
            keys = encode(encoder, data["features"], data["state"], w)
            radius = support_radius(keys, data["episode_id"])
            bank = {**encoder, "keys": keys, "residuals": residuals, "support_radius": radius,
                    "episode_id": data["episode_id"], "frame_id": data["frame_id"]}
            p = out / f"task-{task:02d}-weight-{w:g}.npz"
            np.savez_compressed(p, **bank)
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            query = encode(encoder, val["features"], val["state"], w)
            cache = {}
            for i, config in enumerate(settings):
                if config["state_weight"] != w:
                    continue
                key = (config["method"], config["neighbors"], config["bandwidth"])
                if key not in cache:
                    results = [local_prediction(keys, residuals, q, method=key[0], neighbors=key[1],
                                                bandwidth=key[2], ridge=.01) for q in query]
                    delta = np.stack([r[0] for r in results])
                    distance = np.asarray([r[1] for r in results])
                    gate = np.exp(-.5 * (distance / radius)**2) * (distance <= 2 * radius)
                    cache[key] = delta, gate
                delta, gate = cache[key]
                pred = val["base_actions"].copy()
                pred[:, :, :6] = np.clip(pred[:, :, :6] + config["alpha"] * gate[:, None, None] *
                                        np.clip(delta, -config["clip"], config["clip"]), -1, 1)
                losses[i] += episode_equal_mse(pred, val["expert_actions"], val["episode_id"], scale) / len(train)
        print(json.dumps({"fitted_task": task, "train_samples": len(data["state"]),
                          "validation_samples": len(val["state"]), "seconds": time.perf_counter()-started}), flush=True)
    selected = {}
    for method in ["nearest", "rbf"]:
        indices = [i for i, c in enumerate(settings) if c["method"] == method]
        winner = min(indices, key=lambda i: (losses[i], settings[i]["alpha"], settings[i]["neighbors"]))
        selected[method] = settings[winner]
    ranking = [{**c, "validation_motion_nmse": float(l)} for c, l in zip(settings, losses)]
    ranking.sort(key=lambda x: x["validation_motion_nmse"])
    (out / "validation-search.json").write_text(json.dumps(ranking, indent=2))
    manifest = {"kind": "local_regularized_gaussian_rbf_residual_memory", "selected": selected,
                "prompts": protocol["prompts"], "episode_counts": counts,
                "sample_counts": {"train": sum(len(d["state"]) for d in train.values()),
                                  "validation": sum(len(d["state"]) for d in validation.values())},
                "split_protocol_sha256": hashlib.sha256((source / "protocol.json").read_bytes()).hexdigest(),
                "feature_completion_sha256": hashlib.sha256((source / "completion.json").read_bytes()).hexdigest(),
                "motion_scales": scales, "files": files, "base_model": protocol["model"],
                "selection_metric": "trajectory-equal motion NMSE, then macro-average across 40 tasks",
                "gripper": "unchanged pretrained action", "test_use": "none during fitting or selection",
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [Path(__file__), Path(__file__).with_name("rbf_memory.py")]}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("FROZEN " + json.dumps(selected), flush=True)
    # Only now read the held-out demonstration split.
    test = load_split(source, protocol, "offline_test")
    memories = {m: RBFMemory(out, m) for m in ["nearest", "rbf"]}
    scores = {m: [] for m in ["base", "nearest", "rbf"]}
    for task, data in sorted(test.items()):
        prompt = protocol["prompts"][str(task)]
        scale = np.asarray(scales[str(task)])
        for name in scores:
            pred = data["base_actions"] if name == "base" else np.stack([
                memories[name].apply(b, f, s, prompt)[0] for b, f, s in
                zip(data["base_actions"], data["features"], data["state"])])
            scores[name].append({"task": task, "motion_nmse": episode_equal_mse(
                pred, data["expert_actions"], data["episode_id"], scale)})
    report = {"episodes": counts["offline_test"], "samples": sum(len(d["state"]) for d in test.values()),
              "macro_motion_nmse": {m: float(np.mean([r["motion_nmse"] for r in rows])) for m, rows in scores.items()},
              "per_task": scores,
              "caveat": "Offline imitation error is not robot task success; held out only from memory fitting."}
    (out / "offline-test.json").write_text(json.dumps(report, indent=2))
    print("COMPLETE " + json.dumps(report["macro_motion_nmse"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="memory/demo-features")
    parser.add_argument("--output", default="memory/rbf-v1")
    main(parser.parse_args())
