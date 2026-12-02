"""Builds PC2's long-DYCORS plan as a curriculum: rarely solved tasks first, then tasks at 0/50.

Order (the user's choice, 2026-10-21):
  1. tasks the current model solves rarely but not never on the official test: ratio between 1/50 and
     --near (default 10/50), easier first (higher ratio first);
  2. then tasks at 0/50, the ones whose searches came closest first.
One scene per task: the layout its searches tried but never solved, with the best partial score. The
newest search data for the task is used (round 2's, with the round-1 model, if it has started), and
layouts already solved by a long run are skipped. Tasks whose failures all score the same (drawer
open/close goals) are skipped: the surrogate gets no signal there. The 5 Spatial tasks whose official
scenes do not match their task files have no fresh layouts and are not searchable.
Note for the paper: ordering by official ratios uses test results to decide where search effort goes
(no test scene is searched or trained on).
"""
import argparse
import collections
import json
from glob import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHORT = {"libero_spatial_swap": "spatial", "libero_object_swap": "object", "libero_goal_swap": "goal", "libero_10_swap": "long"}
COMMON = ["--budget", "1000", "--target", "3", "--workers", "8", "--replan", "5", "--seed", "7"]


FRESH_BASE = 1000                 # scene ids below this are the official benchmark scenes (the test set)
HELD_OUT = {("libero_spatial_swap", s) for s in range(1300, 1400)}   # Spatial 1's untouched fresh test layouts


def fresh_layout(suite, scene):
    return scene >= FRESH_BASE and (suite, scene) not in HELD_OUT


def layouts_by_task():
    """(suite, task) -> {scene: [(row, by_current_model)]} over every search so far.

    Round-2 runs (runs/suite-r2-*) and long runs with the round-1 model (runs/long-dycors-r1m-*) used the
    current model; round-1 runs (runs/suite-*) and the night's long runs used plain pi0.5."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    sources = [(d, Path(d).name.startswith("suite-r2-")) for d in glob(str(ROOT / "runs/suite-*"))]
    sources += [(d, "r1m" in Path(d).name) for d in glob(str(ROOT / "runs/long-dycors-*"))]
    for d, current in sources:
        p = Path(d)
        files = [p / "episodes.jsonl"] if (p / "episodes.jsonl").exists() else list(p.glob("*/episodes.jsonl"))
        for f in files:
            for r in map(json.loads, f.read_text().splitlines()):
                key = (r["suite"], r["task"]) if "task" in r else None
                if key is None:
                    pr = json.loads((p / "protocol.json").read_text())
                    key = (pr["suite"], pr["task"])
                if not fresh_layout(key[0], r["scene"]):
                    continue  # never a benchmark scene, never the held-out test layouts
                out[key][r["scene"]].append((r, current))
    return out


def pick_scene(scenes):
    """The layout to search: not yet solved by the current model, closest to success.

    Closeness is the remaining distance of the unfinished step on the best try; a layout where plain pi0.5
    already succeeded counts as distance 0 (a solution is known to exist). Tries whose unfinished step has
    no distance (a drawer to open or close) carry no signal. Returns (scene, gap_m) or None."""
    best = []
    for scene, tries in scenes.items():
        if any(r["success"] and current for r, current in tries):
            continue  # the current model already solves it
        if any(r["success"] for r, _ in tries):
            best.append((0.0, scene))
            continue
        gaps = [r["min_unsatisfied_xy_distance"] for r, _ in tries if not r["success"] and r["min_unsatisfied_xy_distance"] > 0]
        if gaps:
            best.append((min(gaps), scene))
    return min(best) if best else None


def main(a):
    ratio = collections.Counter()
    for r in map(json.loads, (ROOT / a.ratios / "episodes.jsonl").read_text().splitlines()):
        ratio[(r["suite"], r["task_id"])] += r["success"]
    tasks = layouts_by_task()
    near, zero, notes = [], [], []
    for key, scenes in tasks.items():
        n = ratio.get(key, 0)
        if n > a.near or key not in ratio:
            continue
        pick = pick_scene(scenes)
        label = f"{SHORT[key[0]]}-{key[1]}"
        if pick is None:
            notes.append(f"{label}: skipped, no unsolved layout with a distance signal")
            continue
        gap, scene = pick
        assert fresh_layout(key[0], scene), f"{label}: scene {scene} is not a fresh training layout"
        (near if n > 0 else zero).append((n, gap, key, scene))
    near.sort(key=lambda e: (-e[0], e[1]))   # rarely solved tasks, easier (higher ratio) first
    zero.sort(key=lambda e: e[1])            # tasks at 0/50, closest first
    stages = []
    for n, gap, (suite, task), scene in near + zero:
        name = f"long-dycors-r1m-{SHORT[suite]}-{task}-{scene}"
        why = "plain pi0.5 solved it once" if gap == 0 else f"best try ended {100 * gap:.1f} cm short"
        stages.append({"name": name, "output": f"runs/{name}", "script": "long_dycors.py", "report": "report_scene_dycors.py",
                       "about": f"{SHORT[suite]} {task}: round-1 model {n}/50 on the official test; scene {scene}, {why}",
                       "args": ["--scenes", f"{suite}:{task}:{scene}", *COMMON]})
    plan = {"registered": "long DYCORS on PC2 during round-2 training, as a curriculum (make_long_plan.py): tasks the round-1 "
                          f"model solves rarely but not never (1 to {a.near} of 50) first, easier first, then tasks at 0/50, "
                          "closest first; one scene per task.",
            "server_script": "serve_policy_round1.py", "stages": stages[:a.max_stages]}
    (ROOT / a.output).write_text(json.dumps(plan, indent=1))
    for s in plan["stages"]:
        print(s["name"], "|", s["about"])
    for line in notes:
        print(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ratios", default="runs/ft-pro-position-full-eval", help="official-test episodes of the current model")
    p.add_argument("--near", type=int, default=10, help="largest count out of 50 that still counts as near 0")
    p.add_argument("--max-stages", type=int, default=12)
    p.add_argument("--output", default="plans/long-dycors-r2-plan.json")
    main(p.parse_args())
