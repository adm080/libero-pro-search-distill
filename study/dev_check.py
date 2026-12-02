"""Fresh-layout dev check: one plain try (x = 0, each layout's own base noise) on 16 never-used fresh layouts
for each of the 19 tasks that have training data, so recipes and checkpoints can be compared without
touching an official LIBERO-PRO scene (the per-task first-try rate on fresh layouts tracked the official
per-task score for the round-1 model).

Layouts: scenes/dev/<suite>-<task>-fresh.npz ids 1100-1115 (each task's file regenerated with 116 layouts
from the same seed; ids 1000-1099 are the search layouts), and Spatial 1's own file ids 1200-1215
(1100-1188 were searched, 1300-1399 are its fresh test set). Output folders are runs/dev-<tag>/..., which
the training globs (runs/suite-*) never pick up.

  python dev_check.py --tag r2 --weights runs/ft-pro-position-r2/expert.safetensors
  python dev_check.py --tag plain --weights plain
  python dev_check.py --compare r2 r2-recipe
"""
import argparse
import ctypes
import json
from math import comb
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
NAMES = {"libero_spatial_swap": "Spatial", "libero_object_swap": "Object", "libero_goal_swap": "Goal", "libero_10_swap": "Long"}
TASKS = [("libero_spatial_swap", t) for t in (0, 1, 2, 5, 8)] + \
        [("libero_object_swap", t) for t in (0, 1, 3, 4, 5, 6, 9)] + \
        [("libero_goal_swap", t) for t in (1, 3, 7, 8, 9)] + [("libero_10_swap", t) for t in (1, 5)]


def layouts(suite, task, n):
    if (suite, task) == ("libero_spatial_swap", 1):
        return "scenes/libero_spatial_swap-1-fresh.npz", list(range(1200, 1200 + n))
    return f"scenes/dev/{suite}-{task}-fresh.npz", list(range(1100, 1100 + n))


def log(out, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(out / "dev.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def serve(weights, port, out):
    cmd = [POLICY_PY, "-u", "serve_policy_official.py", "--port", str(port)]
    if weights != "plain":
        cmd += ["--adapter", str(weights)]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(out / "policy-server.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(240):
        if proc.poll() is not None:
            break
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5)).get("status") == "ready":
                return proc
        except Exception:
            time.sleep(5)
    proc.terminate()
    sys.exit(f"policy server did not start; see {out / 'policy-server.log'}")


def first_tries(tag):
    """{(suite, task, scene): success} for the plain first try of every finished dev layout."""
    rows = {}
    for suite, task in TASKS:
        path = ROOT / f"runs/dev-{tag}/{suite}-{task}/episodes.jsonl"
        if path.exists():
            for r in map(json.loads, path.read_text().splitlines()):
                if r["attempt"] == 0:
                    rows[(suite, task, r["scene"])] = bool(r["success"])
    return rows


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def summarize(tag):
    rows = first_tries(tag)
    lines = [f"# Dev check {tag}", "", "| Suite | Task | Successes |", "|---|---:|---:|"]
    suites = {}
    for suite, task in TASKS:
        hits = [v for (s, t, _), v in rows.items() if (s, t) == (suite, task)]
        if hits:
            lines.append(f"| {NAMES[suite]} | {task} | {sum(hits)}/{len(hits)} |")
            agg = suites.setdefault(suite, [0, 0])
            agg[0] += sum(hits)
            agg[1] += len(hits)
    lines += ["", "| Suite | Successes |", "|---|---:|"]
    lines += [f"| {NAMES[s]} | {a}/{n} ({100 * a / n:.1f}%) |" for s, (a, n) in suites.items()]
    total = sum(rows.values())
    lines.append(f"| **All** | **{total}/{len(rows)} ({100 * total / max(1, len(rows)):.1f}%)** |")
    (ROOT / f"runs/dev-{tag}/summary.md").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def compare(a, b):
    ra, rb = first_tries(a), first_tries(b)
    keys = sorted(set(ra) & set(rb))
    lines = [f"# Dev check: {b} against {a} ({len(keys)} paired layouts)", "",
             f"| Suite | {a} | {b} | Rescued | Broken | Sign test p |", "|---|---:|---:|---:|---:|---:|"]
    for suite in list(NAMES) + ["all"]:
        ks = [k for k in keys if suite == "all" or k[0] == suite]
        if not ks:
            continue
        resc = sum(1 for k in ks if rb[k] and not ra[k])
        brok = sum(1 for k in ks if ra[k] and not rb[k])
        label = "**All**" if suite == "all" else NAMES[suite]
        lines.append(f"| {label} | {sum(ra[k] for k in ks)}/{len(ks)} | {sum(rb[k] for k in ks)}/{len(ks)} | "
                     f"{resc} | {brok} | {sign_p(resc, brok):.3g} |")
    return "\n".join(lines)


def main(a):
    if a.compare:
        print(compare(*a.compare))
        return
    out = ROOT / f"runs/dev-{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    todo = [(s, t) for s, t in TASKS if not (out / f"{s}-{t}" / "completion.json").exists()]
    log(out, f"dev check {a.tag}: weights {a.weights}; {len(todo)} of {len(TASKS)} tasks to run")
    if todo:
        server = serve(a.weights, a.port, out)
        try:
            for suite, task in todo:
                scene_file, ids = layouts(suite, task, a.layouts)
                with open(out / "scene-dycors.log", "a") as f:
                    code = subprocess.run([SIM_PY, "-u", "scene_dycors.py", "--suite", suite, "--task", str(task),
                                           "--scene-file", scene_file, "--scenes", *map(str, ids), "--budget", "1",
                                           "--target", "1", "--replan", "5", "--seed", "7", "--port", str(a.port),
                                           "--output", str((out / f"{suite}-{task}").relative_to(ROOT))],
                                          cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
                if code:
                    sys.exit(f"scene_dycors failed on {suite} {task} (exit {code}); rerun to resume")
                log(out, f"{NAMES[suite]} {task} done")
        finally:
            server.terminate()
            server.wait(timeout=60)
    print(summarize(a.tag))
    log(out, "dev check finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag")
    p.add_argument("--weights", help="expert.safetensors / ema-expert.safetensors from finetune_expert.py, or plain")
    p.add_argument("--layouts", type=int, default=16)
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    main(p.parse_args())
