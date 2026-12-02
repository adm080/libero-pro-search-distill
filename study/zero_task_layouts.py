"""Per-layout near-miss stats from the round-3 search for the tasks that search barely solved (at most 3 of its fresh
layouts): tries, successes, best score, best goal fraction, closest final miss, how often a goal object was carried
(analyze_failures.carried) and the closest gripper approach to one. Used to pick the tasks and layouts for the
round-4 long searches (plans/long-r4-plan.json). Selection uses fresh-layout search results only; v2.i's official
per-task score is recorded for reference and is not used to choose (the official scenes are the test set).
Labels only. Writes runs/zero-task-layouts.json.

  .venv-sim/Scripts/python.exe zero_task_layouts.py
"""
import collections
import json
import re
from pathlib import Path

import numpy as np

from analyze_failures import TASK_RE, carried, FIXTURE_WORDS, SUITE

ROOT = Path(__file__).resolve().parent
MAX_SOLVED_LAYOUTS = 3

official = collections.Counter()  # reference only
for r in map(json.loads, (ROOT / "runs/ft-incremental-r1-r2-eval/episodes.jsonl").read_text().splitlines()):
    official[(r["suite"], r["task_id"])] += int(r["success"])
goals = json.loads((ROOT / "runs/task-goals.json").read_text())
out = {}
for stage in sorted((ROOT / "runs").glob("suite-r3-*")):
    m = TASK_RE.match(stage.name)
    suite, task, short = SUITE[m.group(1)], int(m.group(2)), m.group(1)
    rows = [json.loads(l) for l in (stage / "episodes.jsonl").read_text().splitlines()]
    solved = len({r["scene"] for r in rows if r["success"]})
    if solved > MAX_SOLVED_LAYOUTS:
        continue
    g = goals[f"{suite}:{task}"]
    targets = sorted({p[1] for p in g["goal"] if len(p) == 3 and not any(w in p[1] for w in FIXTURE_WORDS[:5])})
    per = collections.defaultdict(lambda: {"n": 0, "succ": 0, "best": 0.0, "gf": 0.0, "final_cm": 1e9,
                                           "lift": 0, "reach_cm": 1e9, "traj": 0})
    for r in rows:
        s = per[r["scene"]]
        s["n"] += 1
        s["succ"] += int(r["success"])
        s["best"] = max(s["best"], r["score"])
        s["gf"] = max(s["gf"], r["goal_fraction"])
        if not r["success"]:
            s["final_cm"] = min(s["final_cm"], 100 * r["min_unsatisfied_xy_distance"])
    for f in sorted((stage / "trajectories").glob("*.npz")):
        z = np.load(f)
        if "body_pos" not in z.files:
            continue
        sc = int(re.match(r"scene(\d+)_", f.stem).group(1))
        pos, eef, names, act = z["body_pos"], z["eef"], [str(x) for x in z["body_names"]], z["action"]
        closed = act[:, -1] > 0
        idx = {nm: i for i, nm in enumerate(names)}
        ti = [idx[t] for t in targets if t in idx]
        s = per[sc]
        s["traj"] += 1
        if ti:
            s["lift"] += int(any(carried(pos, eef, closed, i).any() for i in ti))
            s["reach_cm"] = min(s["reach_cm"], 100 * min(
                float(np.linalg.norm(pos[:len(act), i, :] - eef[:len(act), :], axis=1).min()) for i in ti))
    lay = sorted(per.items(), key=lambda kv: (-kv[1]["succ"], -kv[1]["best"]))
    out[f"{short}-{task}"] = {"r3_solved_layouts": solved, "official_v2i_reference": official[(suite, task)],
                              "targets": targets, "layouts": {k: v for k, v in lay}}
    print(f"\n{short} {task}: round 3 solved {solved}/{len(per)} layouts in {len(rows)} tries | targets {targets}")
    for sc, s in lay[:6]:
        print(f"  {sc}: n={s['n']:2d} succ={s['succ']} best={s['best']:.3f} gf={s['gf']:.2f} "
              f"final={s['final_cm']:.1f}cm lifted={s['lift']}/{s['traj']} reach={s['reach_cm']:.1f}cm")
(ROOT / "runs/zero-task-layouts.json").write_text(json.dumps(out, indent=1))
