"""How does the policy fail on a task? Reads search trajectories (body tracks recorded with every attempt since the
ejection filter, round 3 on) and the task goals (runs/task-goals.json from task_goals.py), and classifies each attempt:
  target lifted        - an object named in a goal predicate was carried (lifted > 3 cm, moving with the closed gripper);
  wrong object lifted  - some other movable object was carried and no target was;
  reached, no lift     - the gripper came within 6 cm of a target but lifted nothing;
  went elsewhere       - nothing lifted and the gripper never came within 6 cm of a target.
Per task it also reports the closest gripper-to-target approach, the best final target-to-goal distance and which wrong
objects were taken. Labels only; nothing here is a policy input. Writes runs/failure-analysis.json and prints a table.

  python analyze_failures.py runs/suite-r3-goal-2 runs/suite-r3-long-6 ...
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TASK_RE = re.compile(r"suite-(?:r\d+-)?([a-z]+)-(\d+)")
SUITE = {"spatial": "libero_spatial_swap", "object": "libero_object_swap", "goal": "libero_goal_swap", "long": "libero_10_swap"}
FIXTURE_WORDS = ("cabinet", "stove", "microwave", "rack", "caddy", "basket", "plate", "table", "region")


def carried(pos, eef, closed, i):
    """Steps where body i is off the table and moves rigidly with the closed gripper."""
    T = len(closed)
    rise = pos[:T, i, 2] - pos[0, i, 2]
    offset = pos[:T + 1, i, :] - eef[:T + 1, :]
    rigid = np.r_[False, np.linalg.norm(np.diff(offset, axis=0), axis=1)[:T - 1] < 0.01]
    return closed & (rise > 0.03) & rigid


def analyse(stage, goals):
    m = TASK_RE.match(Path(stage).name)
    key = f"{SUITE[m.group(1)]}:{int(m.group(2))}"
    g = goals[key]
    targets = sorted({p[1] for p in g["goal"] if len(p) == 3 and not any(w in p[1] for w in FIXTURE_WORDS[:5])})
    rows = {(r["scene"], r["attempt"]): r for r in map(json.loads, (ROOT / stage / "episodes.jsonl").read_text().splitlines())}
    out = {"task": key, "language": g["language"], "goal": g["goal"], "targets": targets, "attempts": 0,
           "classes": collections.Counter(), "wrong_objects": collections.Counter(), "closest_cm": [], "best_final_cm": None,
           "goal_fraction_max": 0.0, "successes": 0}
    for f in sorted((ROOT / stage / "trajectories").glob("*.npz")):
        z = np.load(f)
        if "body_pos" not in z.files:
            continue
        sm = re.match(r"scene(\d+)_attempt(\d+)", f.stem)
        row = rows.get((int(sm.group(1)), int(sm.group(2))), {})
        pos, eef, names, act = z["body_pos"], z["eef"], [str(n) for n in z["body_names"]], z["action"]
        closed = act[:, -1] > 0
        idx = {n: i for i, n in enumerate(names)}
        movable = [i for i, n in enumerate(names) if not any(w in n for w in ("cabinet", "stove", "microwave", "rack", "caddy", "table"))]
        lifted = {names[i] for i in movable if carried(pos, eef, closed, i).any()}
        tl = [t for t in targets if t in lifted]
        dist = [float(np.linalg.norm(pos[:len(act), idx[t], :] - eef[:len(act), :], axis=1).min()) for t in targets if t in idx]
        out["attempts"] += 1
        out["successes"] += int(row.get("success", False))
        out["goal_fraction_max"] = max(out["goal_fraction_max"], float(row.get("goal_fraction", 0.0)))
        if dist:
            out["closest_cm"].append(100 * min(dist))
        if row.get("min_unsatisfied_xy_distance"):
            d = 100 * row["min_unsatisfied_xy_distance"]
            out["best_final_cm"] = d if out["best_final_cm"] is None else min(out["best_final_cm"], d)
        if not targets:
            cls = "fixture task (see goal fraction)"
        elif tl:
            cls = "target lifted"
        elif lifted:
            cls = "wrong object lifted"
            out["wrong_objects"].update(lifted)
        elif dist and min(dist) < 0.06:
            cls = "reached target, no lift"
        else:
            cls = "went elsewhere"
        out["classes"][cls] += 1
    out["closest_cm"] = [round(x, 1) for x in sorted(out["closest_cm"])[:5]]
    return out


def main(stages):
    goals = json.loads((ROOT / "runs/task-goals.json").read_text())
    results = [analyse(s, goals) for s in stages]
    path = ROOT / "runs/failure-analysis.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({r["task"]: {**r, "classes": dict(r["classes"]), "wrong_objects": dict(r["wrong_objects"])} for r in results})
    path.write_text(json.dumps(old, indent=1))
    for r in results:
        n = max(1, r["attempts"])
        cls = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in r["classes"].most_common())
        print(f"{r['task']:24s} n={r['attempts']:3d} succ={r['successes']} gf_max={r['goal_fraction_max']:.2f} "
              f"best_final={r['best_final_cm'] and round(r['best_final_cm'], 1)}cm closest={r['closest_cm'][:3]} | {cls}"
              + (f" | wrong: {dict(r['wrong_objects'].most_common(3))}" if r["wrong_objects"] else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
