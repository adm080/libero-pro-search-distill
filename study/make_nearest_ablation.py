"""Freeze a nonzero nearest-neighbor ablation, selected only from validation.

The unrestricted nearest-neighbor selector chose zero memory weight. Preserve
that result; this separate artifact tests what happens if retrieval is enabled.
"""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from fit_memory import load_split, episode_equal_mse
from rbf_memory import RBFMemory


def main():
    root = Path(__file__).resolve().parent
    source = root / "memory/rbf-v1"
    target = root / "memory/nearest-positive-v1"
    original = json.loads((source / "manifest.json").read_text())
    assert original["selected"]["nearest"]["alpha"] == 0., "Ablation rule only applies to disabled retrieval"
    ranking = json.loads((source / "validation-search.json").read_text())
    choices = [r for r in ranking if r["method"] == "nearest" and r["alpha"] > 0]
    chosen = min(choices, key=lambda r: (r["validation_motion_nmse"],r["alpha"],r["neighbors"]))
    config = {k:v for k,v in chosen.items() if k != "validation_motion_nmse"}
    config["ablation"] = "positive-only validation selection; unrestricted nearest-neighbor selected alpha=0"
    target.mkdir(parents=True, exist_ok=False)
    for filename in original["files"]:
        shutil.copy2(source / filename, target / filename)
    manifest = {**original, "selected": {**original["selected"], "nearest": config},
                "parent_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
                "derivation": "Best positive-strength nearest-neighbor configuration on the existing validation split",
                "derivation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "validation_motion_nmse": chosen["validation_motion_nmse"],
                "frozen_unix": time.time()}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    addendum = {"reason": "Avoid using a second zero-correction method as the only retrieval comparison",
                "automatic_nearest_selection": original["selected"]["nearest"], "positive_ablation": config,
                "selection_data": "validation trajectories only", "robot_outcomes_used_for_selection": False,
                "episode_plans": "unchanged", "created_unix": time.time()}
    (root / "plans/nearest-ablation-addendum.json").write_text(json.dumps(addendum,indent=2))
    features = root / "memory/demo-features"
    protocol = json.loads((features / "protocol.json").read_text())
    test = load_split(features, protocol, "offline_test")
    memory = RBFMemory(target, "nearest")
    rows = []
    for task,data in sorted(test.items()):
        pred = np.stack([memory.apply(b,f,s,protocol["prompts"][str(task)])[0]
                         for b,f,s in zip(data["base_actions"],data["features"],data["state"])])
        rows.append({"task":task,"motion_nmse":episode_equal_mse(pred,data["expert_actions"],data["episode_id"],
                    np.asarray(manifest["motion_scales"][str(task)]))})
    report={"episodes":253,"samples":sum(len(d["state"]) for d in test.values()),"per_task":rows,
            "macro_motion_nmse":float(np.mean([r["motion_nmse"] for r in rows])),
            "caveat":"Offline imitation error; not robot task success. This is a forced-positive retrieval ablation."}
    (target / "offline-test.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"selected":config,"offline_motion_nmse":report["macro_motion_nmse"]},indent=2))


if __name__ == "__main__":
    main()
