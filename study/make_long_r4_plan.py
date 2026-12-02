"""Writes plans/long-r4-plan.json: round-4 long DYCORS searches on the tasks the best model (v2.i) never solves on
the official test (runs/zero-task-layouts.json from zero_task_layouts.py; failure classes from analyze_failures.py).

Long searches (long-r4-*): tasks where the round-3 search came close. Per task the 3 layouts that came closest in
round 3 (successes, then best score, then the closest final miss), 200 evaluations each, stop a layout at 3 successes
(its simulators move to the task's other layouts).

Lever probes (probe-r4-*): tasks where every round-3 try failed the same way: the drawer is never closed (Long 3) or
opened (Goal 0), the right object goes to the wrong place (Goal 2, Goal 4, Long 4), the wrong object is taken
(Object 2, Object 7) or nothing is engaged (Goal 6). 2 layouts x 100 evaluations: enough to see whether the noise
lever moves the progress score at all before spending more (budget vs lever).

Spatial searches (suite-r4-spatial-*), first: Spatial 3, 4, 6, 7 and 9 were never searched, because their layout
files left a bowl or the plate in the air (LIBERO places objects that start on a fixture before moving the
fixture; make_fresh_scenes.py --fix-fixture-sites, 2026-10-23). With the fixed files (fresh-to-official spacing
1.4-1.7 cm, as official-to-official) they get round 3's search for tasks with some successes: 60 layouts, stop a
layout at 2 successes or 15 tries, at most 300 tries, give up after 64 tries without a success. The same settings
for all five (no fresh-layout evidence yet, and no benchmark score is used to set them).

All stages: fresh layouts only (ids 1116+ from scenes/<suite>-<task>-fresh.npz; the dev check's 1100-1115 and the
official scenes are never searched); the ejection filter; a new set of 8 noise directions at every restart
(--basis-per-restart); the progress objective (--objective progress: fixture joints, carrying and reaching count, so
the score is not flat on these tasks). The policy is set by server_script (start_long_r4.py picks v2.i or v3.ir).

  python make_long_r4_plan.py [--workers 8]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITE = {"spatial": "libero_spatial_swap", "object": "libero_object_swap", "goal": "libero_goal_swap", "long": "libero_10_swap"}
LONG = {  # strongest evidence first; layouts: round-3 near misses
    ("long", 2): ([1125, 1130, 1128], "4 round-3 successes on 3 layouts (1125: 2 of 5); 1130 / 1128 reached goal fraction 0.5"),
    ("long", 6): ([1123, 1122, 1120], "mug always placed (goal fraction 0.5); best tries ended 3.1-3.3 cm off"),
    ("long", 7): ([1122, 1116, 1119], "soup in the basket; cream cheese ended 5.3 cm away on 1122"),
    ("object", 4): ([1123, 1121, 1119], "ketchup carried once on 1123 and 1121, ended 6.8 / 10.1 cm from the basket"),
    ("long", 0): ([1117, 1121, 1120], "one can in the basket; the other ended 7.8-14 cm away"),
    ("long", 9): ([1117, 1118, 1120], "mug carried 3-4 of 8 times, ended 15.7-16.3 cm from the microwave region"),
    ("long", 8): ([1118, 1119, 1122], "stove starts on, one moka pot placed (0.67); second pot 11.7 cm away on 1118"),
    ("object", 8): ([1117, 1123], "pudding carried once on each (gripper 3-4 cm from it); the rest went to other objects"),
}
PROBE = {
    ("long", 3): ([1116, 1117], "bowl always put in the drawer, drawer never closed (goal fraction 0.5 on every try)"),
    ("goal", 0): ([1116, 1117], "middle drawer never opened; outcome score identical (0.3) on every try"),
    ("goal", 2): ([1121, 1117], "wine bottle carried 7-8 of 8 times, never to the cabinet top (31-36 cm off)"),
    ("goal", 4): ([1123, 1120], "bowl carried 8 of 8 times, never to the cabinet top (34-36 cm off)"),
    ("long", 4): ([1118, 1123], "one mug placed; the other always ends ~35 cm from its plate"),
    ("object", 2): ([1116, 1118], "salad dressing never touched (gripper 17 cm from it at best); ketchup taken instead"),
    ("object", 7): ([1116, 1121], "milk never touched (gripper 16-17 cm); cream cheese taken instead"),
    ("goal", 6): ([1120, 1116], "cream cheese never approached (gripper 31 cm from it at best)"),
}
ORDER = [("long", 2), ("long", 6), ("long", 3), ("long", 7), ("goal", 0), ("object", 4), ("long", 0), ("long", 9),
         ("long", 8), ("object", 8), ("goal", 2), ("goal", 4), ("long", 4), ("object", 2), ("object", 7), ("goal", 6)]


SPATIAL = [4, 7, 3, 6, 9]  # 4 and 7 first: the policy already solves some of their official-like layouts


def main(a):
    stats = json.loads((ROOT / "runs/zero-task-layouts.json").read_text())
    stages = []
    for t in SPATIAL:
        name = f"suite-r4-spatial-{t}"
        stages.append({"name": name, "output": f"runs/{name}", "script": "scene_dycors.py",
                       "report": "report_scene_dycors.py", "kind": "new (layout file fixed)",
                       "about": f"spatial {t}: never searched before the layout-file fix",
                       "args": ["--suite", "libero_spatial_swap", "--task", str(t), "--scene-file",
                                f"scenes/libero_spatial_swap-{t}-fresh.npz", "--scenes", *map(str, range(1116, 1176)),
                                "--budget", "15", "--target", "2", "--window", "8", "--max-tries", "300",
                                "--give-up-after", "64", "--replan", "5", "--seed", "7"]})
    for short, task in ORDER:
        probe = (short, task) in PROBE
        scenes, why = (PROBE if probe else LONG)[(short, task)]
        s = stats[f"{short}-{task}"]
        assert all(str(x) in s["layouts"] for x in scenes) and all(x >= 1116 for x in scenes)
        name = f"{'probe' if probe else 'long'}-r4-{short}-{task}"
        stages.append({"name": name, "output": f"runs/{name}", "script": "long_dycors.py",
                       "report": "report_scene_dycors.py",
                       "about": f"{short} {task}: round 3 solved {s['r3_solved_layouts']} of {len(s['layouts'])} fresh "
                                f"layouts; {why}",
                       "args": ["--scenes", *[f"{SUITE[short]}:{task}:{x}" for x in scenes],
                                "--budget", "100" if probe else "200", "--target", "2" if probe else "3",
                                "--workers", str(a.workers), "--replan", "5", "--seed", "7",
                                "--basis-per-restart", "--objective", "progress"]})
    plan = {"registered": "2026-10-23 local; " + " ".join(__doc__.split("\n\n")[1:5]).replace("\n", " "),
            "server_script": "serve_policy_v2i.py", "stages": stages}
    (ROOT / "plans/long-r4-plan.json").write_text(json.dumps(plan, indent=1))
    for st in stages:
        print(st["name"], st["args"][1:st["args"].index("--budget")])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8, help="simulators (PC2: 8; PC1 with 32 GB: 6)")
    main(p.parse_args())
