"""Why do Spatial 3, 6 and 9 fail on every official scene for every model (0/50 for v0, v1, v2, v2.i)?

For the 5 Spatial tasks left out of the search (3, 4, 6, 7, 9), prints where the official LIBERO-PRO scenes put the
two black bowls relative to the plate and the reference objects (cookie box, cabinet, stove), next to the task
file's own sampler (a fresh layout), and the goal predicate at the start. Initial states only: no policy, no
training data. Diagnosis of the benchmark scenes; nothing here feeds the search or training.

  .venv-sim/Scripts/python.exe spatial_mismatch_check.py
"""
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from steer_sim import Slot, activate

ROOT = Path(__file__).resolve().parent
KEYS = ("bowl", "plate", "cookie", "cabinet", "stove", "ramekin")


def describe(env):
    names = sorted(env.obj_body_id)
    pos = {n: np.asarray(env.sim.data.body_xpos[env.obj_body_id[n]], dtype=float) for n in names}
    out = {n: [round(float(v), 3) for v in pos[n]] for n in names if any(k in n for k in KEYS)}
    plate = next((n for n in names if n.startswith("plate")), None)
    for b in ("akita_black_bowl_1", "akita_black_bowl_2"):
        if b in pos and plate:
            out[f"{b}_to_plate_xy_cm"] = round(100 * float(np.linalg.norm(pos[b][:2] - pos[plate][:2])), 1)
    return out


def main():
    activate("libero_pro")
    from libero.libero import benchmark
    with contextlib.redirect_stdout(io.StringIO()):
        suite = benchmark.get_benchmark_dict()["libero_spatial_swap"]()
    report = {}
    for t in (3, 4, 6, 7, 9):
        slot = Slot()
        task = suite.get_task(t)
        rows = []
        for ep in (0, 1, 2, 3, 4):
            slot.prepare(suite, {"suite": "libero_spatial_swap", "task_id": t, "episode": ep}, 7)
            rows.append({"official_scene": ep, **describe(slot.env.env), "goal": slot.progress()})
        slot.prepare(suite, {"suite": "libero_spatial_swap", "task_id": t, "episode": 1000,
                             "scene_file": str(ROOT / f"scenes/libero_spatial_swap-{t}-fresh.npz"), "scene_index": 0}, 7)
        rows.append({"fresh_layout": 1000, **describe(slot.env.env), "goal": slot.progress()})
        slot.close()
        report[t] = {"language": task.language, "rows": rows}
        print(f"\nspatial {t}: {task.language}")
        for r in rows:
            tag = f"official {r['official_scene']}" if "official_scene" in r else "fresh 1000 "
            bowls = {k: v for k, v in r.items() if "bowl" in k}
            print(f"  {tag}: {bowls} | others {({k: v for k, v in r.items() if any(x in k for x in ('plate_1', 'cookie', 'cabinet', 'stove')) and 'bowl' not in k})}")
    (ROOT / "runs/spatial-mismatch.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
