"""Assemble checkpoints/pi05-libero-official from Physical Intelligence's pi05_libero weights.

Weights: lerobot/pi05_libero_base, LeRobot's PyTorch conversion of PI's official
`pi05_libero` (LeRobot docs: "We take the Physical Intelligence LIBERO base model
(`pi05_libero`)"). That repository ships no normalization statistics, so this uses
openpi's own published statistics for the checkpoint
(gs://openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json)
with pi0.5's default quantile normalization, as openpi trains and serves it.
Inference dtype is bfloat16 (the official config stores float32 weights).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "downloads/pi05-libero-base"
REF = ROOT / "checkpoints/pi05-libero-v044"
OUT = ROOT / "checkpoints/pi05-libero-official"
WEIGHTS_SHA = "21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4"
REVISION = "5fcf06fc42b6717e22ab885fd381a096574b12c7"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weights = SRC / "model.safetensors"
    assert sha(weights) == WEIGHTS_SHA, "official weights hash mismatch"
    target = OUT / "model.safetensors"
    if not target.exists():
        os.link(weights, target)  # same volume: no 14.5 GB copy
    shutil.copy2(REF / "paligemma_tokenizer.model", OUT / "paligemma_tokenizer.model")

    config = json.loads((SRC / "config.json").read_text())
    config["dtype"] = "bfloat16"
    config["device"] = "cuda"
    config["normalization_mapping"] = {"ACTION": "QUANTILES", "STATE": "QUANTILES", "VISUAL": "IDENTITY"}
    config["input_features"]["observation.images.empty_camera_0"] = {"type": "VISUAL", "shape": [3, 224, 224]}
    (OUT / "config.json").write_text(json.dumps(config, indent=4))

    norm = json.loads((SRC / "norm_stats.json").read_text())["norm_stats"]
    stats = {}
    for name, key in [("observation.state", "state"), ("action", "actions")]:
        s = norm[key]
        for stat in ["mean", "std", "q01", "q99"]:
            stats[f"{name}.{stat}"] = np.asarray(s[stat], dtype=np.float32)
        stats[f"{name}.min"] = np.asarray(s["q01"], dtype=np.float32)
        stats[f"{name}.max"] = np.asarray(s["q99"], dtype=np.float32)
    for js, state_file, features in [
        ("policy_preprocessor.json", "policy_preprocessor_step_2_normalizer_processor.safetensors", None),
        ("policy_postprocessor.json", "policy_postprocessor_step_0_unnormalizer_processor.safetensors", None),
    ]:
        pipe = json.loads((REF / js).read_text())
        for step in pipe["steps"]:
            if step["registry_name"] in ("normalizer_processor", "unnormalizer_processor"):
                step["config"]["norm_map"] = {"ACTION": "QUANTILES", "STATE": "QUANTILES", "VISUAL": "IDENTITY"}
        (OUT / js).write_text(json.dumps(pipe, indent=2))
        save_file(stats, str(OUT / state_file))

    manifest = {"repo": "lerobot/pi05_libero_base", "revision": REVISION,
                "upstream": "Physical Intelligence pi05_libero (openpi), converted to PyTorch by LeRobot",
                "weights_sha256": WEIGHTS_SHA,
                "norm_stats": "openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json",
                "norm_stats_sha256": sha(SRC / "norm_stats.json"),
                "normalization": "QUANTILES (pi0.5 default, as in openpi)", "inference_dtype": "bfloat16"}
    (OUT / "verified-manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
