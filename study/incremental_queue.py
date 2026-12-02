"""Incremental training versus retraining on the union (user-directed 2026-10-22; backlog T1, variant 3).

Round 2 retrained the action expert from the official weights on the successes of rounds 1 and 2
(runs/ft-pro-position-r2: 681/2000). This run instead continues the ROUND-1 expert (runs/ft-pro-position-full)
on the round-2 successes only, with round 2's recipe otherwise unchanged (full expert, 6,000 steps, lr 2.5e-5,
warmup 200, a frame every 9 steps, uniform frames, no augmentation / EMA / chunk weighting, nothing excluded),
then runs the official 2,000-episode test on this PC (suite_queue.py --skip-train), writes
runs/incremental-vs-union.md paired with round 2 and plain pi0.5, and runs the fresh-layout dev check.
It first waits for round 3's search here to end: every stage of plans/round3-plan.json complete, or no
night_supervisor.py left after the 18:02 continuation. Keeps the PC awake. Log: incremental-queue.log.
"""
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
OUT = "runs/ft-incremental-r1-r2"
TAG = Path(OUT).name
NAMES = {"libero_spatial_swap": "Spatial", "libero_object_swap": "Object", "libero_goal_swap": "Goal", "libero_10_swap": "Long"}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "incremental-queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def supervisor_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL).stdout
    return "night_supervisor.py" in out


def wait_search():
    stages = json.loads((ROOT / "plans/round3-plan.json").read_text())["stages"]
    while True:
        left = [s["name"] for s in stages if not (ROOT / s["output"] / "completion.json").exists()]
        if not left:
            log("round 3 search complete")
            return
        if datetime.now() > datetime(2026, 10, 22, 18, 10) and not supervisor_running():
            log(f"no round-3 supervisor running and {len(left)} stages unfinished ({left[:3]}...); starting anyway")
            return
        time.sleep(120)


def run(args, logfile):
    log("run " + " ".join(args)[:240])
    with open(ROOT / logfile, "a") as f:
        code = subprocess.run([POLICY_PY, "-u", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL).returncode
    if code:
        log(f"FAILED (exit {code}); see {logfile}")
        sys.exit(code)


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def compare():
    def load(d):
        return {(r["suite"], r["task_id"], r["episode"]): r["success"] for r in
                map(json.loads, (ROOT / d / "episodes.jsonl").read_text().splitlines())}
    inc, union, plain = load(f"runs/{TAG}-eval"), load("runs/ft-pro-position-r2-eval"), load("runs/pro-position-official")
    lines = ["# Incremental training vs retraining on the union (round 2 data)", "",
             "Incremental: the round-1 expert trained 6,000 more steps on the round-2 successes only. Union: round 2 "
             "as run (official weights, 6,000 steps on rounds 1 + 2). Same recipe otherwise; same 2,000 official "
             "episodes and seeds.", "",
             "| Suite | Plain | Union (round 2) | Incremental | Incremental vs union: rescued / broken | p |",
             "|---|---:|---:|---:|---:|---:|"]
    for suite in list(NAMES) + ["all"]:
        ks = [k for k in inc if suite == "all" or k[0] == suite]
        a, b = sum(1 for k in ks if inc[k] and not union[k]), sum(1 for k in ks if union[k] and not inc[k])
        lines.append(f"| {'**All**' if suite == 'all' else NAMES[suite]} | {sum(plain[k] for k in ks)} | "
                     f"{sum(union[k] for k in ks)} | {sum(inc[k] for k in ks)} | {a} / {b} | {sign_p(a, b):.3g} |")
    tasks = sorted({k[:2] for k in inc})
    lines += ["", "| Task | Union | Incremental |", "|---|---:|---:|"]
    for s, t in tasks:
        ks = [k for k in inc if k[:2] == (s, t)]
        lines.append(f"| {NAMES[s]} {t} | {sum(union[k] for k in ks)} | {sum(inc[k] for k in ks)} |")
    (ROOT / "runs/incremental-vs-union.md").write_text("\n".join(lines), encoding="utf-8")
    log("comparison written: runs/incremental-vs-union.md")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log("waiting for round 3's search on this PC")
    wait_search()
    if not (ROOT / OUT / "completion.json").exists():
        r2_runs = [r for r in json.loads((ROOT / "runs/ft-pro-position-r2/meta.json").read_text())["args"]["runs"]
                   if Path(r).name.startswith("suite-r2-")]
        run(["finetune_expert.py", "--mode", "full-expert", "--runs", *r2_runs,
             "--init-expert", "runs/ft-pro-position-full/expert.safetensors", "--frame-stride", "9", "--lr", "2.5e-05",
             "--warmup", "200", "--steps", "6000", "--log-every", "50", "--eval-every", "500", "--output", OUT],
            f"{TAG}.log")
    if not (ROOT / f"runs/{TAG}-eval/completion.json").exists():
        run(["suite_queue.py", "--skip-train", "--output", OUT], f"{TAG}-queue.log")
    compare()
    run(["dev_check.py", "--tag", "r2-incremental", "--weights", f"{OUT}/expert.safetensors"], "dev-r2-incremental.log")
    log("incremental experiment finished")


if __name__ == "__main__":
    main()
