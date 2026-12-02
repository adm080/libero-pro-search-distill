"""Sorts search successes by how they succeeded, from the objects' own motion (2026-10-22).

Tracks: rounds 1-2 from the ejection audit's exact replays (runs/ejection-audit/tracks/<stage>/<episode>.npz,
which also name each task's goal objects), round 3 from its own trajectories (body_pos/eef, recorded live).
Per episode, from object positions, the end-effector position and the gripper command:
  - carried objects: goal objects that end > 5 cm from where they started;
  - held: gripper commanded closed and the end effector within 9 cm of the object;
  - grasp attempts: closed runs >= 5 steps; one near a carried object that lifts nothing (< 1.5 cm) is a
    failed grasp; a closed run far from every carried object is a habit, not a mistake;
  - lucky success: a carried object that was never held, or that travelled > 6 cm sideways after its last
    release (rolled, slid, bounced or was pushed into place), or that moved > 0.6 m/s sideways while free;
  - bumps: a goal object that is not carried (basket, plate, caddy) displaced > 3 cm, or any other object
    displaced > 2 cm;
  - length relative to the shortest success on the same layout.
Weights per control step (the training sample at step t is the observation at t; it learns the next actions):
  curated:      lucky episode -> 0; steps 15 before a failed grasp through its end -> 0.25; steps 10 before
                a bump through 2 after -> 0.25; recovery after a miss keeps 1; whole episode x clip(best/len,
                0.5, 1); a layout's only non-lucky success keeps at least 0.25 everywhere.
  luck-filter:  lucky episode -> 0, everything else 1.
  clean-first:  per layout, its clean successes (no failed grasp, no bump) at 1, or, if it has none, only its
                least messy one; everything else 0 (episode-level selection, no recovery examples kept).
Writes runs/data-weights/{curated,luck-filter,clean-first}.json ({"<stage>/<episode>": weight or [per-step weights]}),
signals.jsonl (one row per episode) and report.md.
"""
import collections
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/data-weights"
TASK_RE = re.compile(r"suite-(?:r[23]-)?([a-z]+)-(\d+)")
DT = 0.05
HOLD, LIFT, FAIL_LIFT = 0.09, 0.02, 0.015
CARRIED, FREE_SLIDE, FREE_SPEED = 0.05, 0.06, 0.6
BUMP_GOAL, BUMP_OTHER = 0.03, 0.02


def runs_of(mask):
    out, start = [], None
    for t, v in enumerate(mask):
        if v and start is None:
            start = t
        if not v and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def load_track(stage, stem, interest_by_task):
    audit = ROOT / "runs/ejection-audit/tracks" / stage / f"{stem}.npz"
    if audit.exists():
        z = np.load(audit)
        return z["pos"], z["eef"], [str(n) for n in z["names"]], [str(n) for n in z["interest"]]
    traj = ROOT / "runs" / stage / "trajectories" / f"{stem}.npz"
    if traj.exists():
        z = np.load(traj)
        if "body_pos" in z.files:
            m = TASK_RE.match(stage)
            return z["body_pos"], z["eef"], [str(n) for n in z["body_names"]], interest_by_task.get(f"{m.group(1)}-{m.group(2)}", [])
    return None


def analyse(actions, pos, eef, names, interest):
    T = len(actions)
    pos, eef = pos[:T + 1], eef[:T + 1]
    closed = actions[:, -1] > 0
    disp = np.linalg.norm(pos[:, :, :2] - pos[:1, :, :2], axis=2)  # (T+1, bodies)
    rise = pos[:, :, 2] - pos[:1, :, 2]
    goal = [i for i, n in enumerate(names) if n in interest]
    # carried = moved AND lifted; a basket pushed across the table is a bump, not a carried object
    carried = [i for i in goal if disp[-1, i] > CARRIED and rise[:, i].max() > 0.05]
    dist = np.linalg.norm(pos[:T, :, :] - eef[:T, None, :], axis=2)  # (T, bodies)
    # held = gripper closed, object off the table and moving rigidly with the end effector (books and
    # bottles are gripped > 9 cm from their centre, so distance alone misses them)
    offset = pos[:T + 1, :, :] - eef[:T + 1, None, :]
    rigid = np.r_[np.zeros((1, pos.shape[1]), bool), np.linalg.norm(np.diff(offset, axis=0), axis=2)[:T - 1] < 0.01]
    held_all = closed[:, None] & (rise[:T] > FAIL_LIFT) & rigid & (dist < 0.2)
    sig = {"steps": T, "carried": [names[i] for i in carried], "failed_grasps": [], "habit_closes": 0, "bumps": [], "lucky": []}
    for s, e in runs_of(closed):
        if e - s < 5:
            continue
        near = [i for i in carried if dist[s:e, i].min() < HOLD]
        if not near:
            sig["habit_closes"] += 1
            continue
        lifted = max(rise[s:e + 1, i].max() - rise[s, i] for i in near)
        if lifted < FAIL_LIFT:
            sig["failed_grasps"].append([s, e])
    for i in carried:
        held = held_all[:, i]
        if not held.any():
            sig["lucky"].append(f"{names[i]} never held")
            continue
        last = int(np.nonzero(held)[0][-1])
        slide = float(np.linalg.norm(pos[-1, i, :2] - pos[last + 1, i, :2]))
        if slide > FREE_SLIDE:
            sig["lucky"].append(f"{names[i]} slid {100 * slide:.0f} cm after release")
        v = np.linalg.norm(np.diff(pos[:, i, :2], axis=0), axis=1) / DT  # (T,)
        free_fast = (~held) & (v > FREE_SPEED)
        if free_fast[last:].any():
            sig["lucky"].append(f"{names[i]} {v[last:][free_fast[last:]].max():.2f} m/s while free")
    for i, n in enumerate(names):
        if i in carried:
            continue
        limit = BUMP_GOAL if i in goal else BUMP_OTHER
        over = np.nonzero(disp[:, i] > limit)[0]
        if len(over):
            first = int(np.nonzero(disp[:, i] > 0.01)[0][0])
            sig["bumps"].append([n, first, round(float(disp[:, i].max()) * 100, 1)])
    return sig


def step_weights(sig, len_factor, floor):
    w = np.full(sig["steps"], 1.0)
    for s, e in sig["failed_grasps"]:
        w[max(0, s - 15):e] = np.minimum(w[max(0, s - 15):e], 0.25)
    for _, t, _ in sig["bumps"]:
        w[max(0, t - 10):t + 3] = np.minimum(w[max(0, t - 10):t + 3], 0.25)
    return np.maximum(w * len_factor, floor)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    interest_by_task = {}
    for f in (ROOT / "runs/ejection-audit/tracks").glob("suite-*/*.npz"):
        m = TASK_RE.match(f.parent.name)
        interest_by_task.setdefault(f"{m.group(1)}-{m.group(2)}", [str(n) for n in np.load(f)["interest"]])
    rows = []
    for f in sorted(ROOT.glob("runs/suite-*/successes/*.npz")):
        stage, stem = f.parent.parent.name, f.stem
        m = TASK_RE.match(stage)
        if not m:
            continue
        with np.load(f) as z:
            actions = z["action"]
        task = f"{m.group(1)}-{m.group(2)}"
        row = {"name": f"{stage}/{stem}", "task": task, "layout": int(re.match(r"scene(\d+)_", stem).group(1)),
               "round": "r3" if "-r3-" in stage else ("r2" if "-r2-" in stage else "r1")}
        track = load_track(stage, stem, interest_by_task)
        if track is None:
            row.update(steps=len(actions), tracked=False)
        else:
            row.update(analyse(actions, *track), tracked=True)
        rows.append(row)
    best = collections.defaultdict(lambda: 10 ** 9)
    clean_count = collections.Counter()
    for r in rows:
        if not r.get("lucky"):
            best[(r["task"], r["layout"])] = min(best[(r["task"], r["layout"])], r["steps"])
            clean_count[(r["task"], r["layout"])] += 1
    curated, luck = {}, {}
    for r in rows:
        if r.get("lucky"):
            curated[r["name"]] = luck[r["name"]] = 0.0
            continue
        luck[r["name"]] = 1.0
        if not r["tracked"]:
            curated[r["name"]] = 1.0
            continue
        factor = float(np.clip(best[(r["task"], r["layout"])] / r["steps"], 0.5, 1.0))
        floor = 0.25 if clean_count[(r["task"], r["layout"])] == 1 else 0.0
        w = step_weights(r, factor, floor)
        curated[r["name"]] = round(float(w[0]), 4) if np.all(w == w[0]) else [round(float(x), 3) for x in w]
        r["mean_weight"] = round(float(w.mean()), 3)
    # clean-first: per layout, every clean success (no failed grasp, no bump) at full weight; if a layout has
    # none, only its least messy success (fewest failed grasps + bumps, then shortest) at full weight
    clean_first = {r["name"]: 0.0 for r in rows}
    by_layout = collections.defaultdict(list)
    for r in rows:
        if not r.get("lucky"):
            by_layout[(r["task"], r["layout"])].append(r)
    for group in by_layout.values():
        mess = lambda r: (len(r.get("failed_grasps", [])) + len(r.get("bumps", [])), r["steps"])
        clean = [r for r in group if r["tracked"] and mess(r)[0] == 0]
        for r in clean or [min(group, key=mess)]:
            clean_first[r["name"]] = 1.0
    (OUT / "curated.json").write_text(json.dumps(curated))
    (OUT / "luck-filter.json").write_text(json.dumps(luck))
    (OUT / "clean-first.json").write_text(json.dumps(clean_first))
    with open(OUT / "signals.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    lines = ["# Success sorting (sort_data.py)", "",
             "| Task | Successes | Tracked | Lucky (dropped) | With a failed grasp | Bumped something | Mean curated weight |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for task in sorted({r["task"] for r in rows}):
        tr = [r for r in rows if r["task"] == task]
        tk = [r for r in tr if r["tracked"]]
        mw = [r.get("mean_weight", 0.0) for r in tr if r["tracked"]]
        lines.append(f"| {task} | {len(tr)} | {len(tk)} | {sum(bool(r.get('lucky')) for r in tr)} | "
                     f"{sum(bool(r.get('failed_grasps')) for r in tk)} | {sum(bool(r.get('bumps')) for r in tk)} | "
                     f"{np.mean(mw) if mw else 1:.2f} |")
    tk = [r for r in rows if r["tracked"]]
    lines += ["", f"All: {len(rows)} successes, {len(tk)} tracked, {sum(bool(r.get('lucky')) for r in rows)} lucky, "
                  f"{sum(bool(r.get('failed_grasps')) for r in tk)} with a failed grasp, {sum(bool(r.get('bumps')) for r in tk)} with a bump.",
              f"clean-first keeps {sum(v > 0 for v in clean_first.values())} episodes on {len(by_layout)} layouts; "
              f"curated keeps every non-lucky episode, mean weight {np.mean([r.get('mean_weight', 1.0) for r in rows if not r.get('lucky')]):.2f}."]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
