"""Rebalances the round-2 benchmark test between the two PCs (the split gave PC2 both slow suites).

suite_queue.py split the test as Spatial + Object here, Long + Goal on PC2. Once this PC's share is done,
this script runs the Goal suite here in REVERSE task order (9 -> 0) into its own folder, while PC2 works
through Long and then Goal in forward order. When the two together cover all 500 Goal episodes it:
  1. stops the local Goal run;
  2. adds its episodes to runs/<tag>-eval/episodes.jsonl (only keys not there yet), unless the queue's
     final pass has already started writing that file;
  3. stops PC2's eval worker, so suite_queue.py merges PC2's episodes (it skips keys already present),
     runs its final pass over anything still missing, the fresh-layout test, and the report.
If anything looks off, it only stops its own run: the queue's final pass still covers every missing
episode, so the report stays complete. Log: balance-eval.log.
"""
import argparse
import json
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pc2_coordinator as pc2

ROOT = Path(__file__).resolve().parent
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
LOG = ROOT / "balance-eval.log"
GOAL = "libero_goal_swap"


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def protocol_processes():
    """Command lines of local official_protocol.py runs."""
    cmd = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
           "Where-Object { $_.CommandLine -match 'official_protocol\\.py' } | ForEach-Object { [string]$_.CommandLine }")
    return [l for l in subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                                      text=True).stdout.splitlines() if l.strip()]


def keys(path, suite=None):
    if not Path(path).exists():
        return set()
    out = set()
    for line in Path(path).read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if suite is None or r["suite"] == suite:
            out.add((r["suite"], r["task_id"], r["episode"]))
    return out


def pc2_goal_keys(tag):
    tmp = Path(tempfile.mkdtemp()) / "pc2.jsonl"
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/runs/{tag}-eval/episodes.jsonl", str(tmp)],
                   timeout=300)
    return keys(tmp, GOAL)


def main(a):
    tag = a.tag
    main_file = ROOT / f"runs/{tag}-eval/episodes.jsonl"
    here_dir = f"runs/{tag}-eval-goal-here"
    log("waiting for this PC's share of the test (Spatial, Object) to finish")
    while True:
        procs = protocol_processes()
        mine = keys(main_file)
        if not any("libero_spatial_swap" in p for p in procs) and \
                sum(1 for k in mine if k[0] in ("libero_spatial_swap", "libero_object_swap")) >= 1000:
            break
        if any("libero_10_swap" in p and "libero_goal_swap" in p and "libero_spatial_swap" in p for p in procs):
            log("the queue's final pass is already running; nothing to rebalance")
            return
        time.sleep(30)
    log("this PC's share is done; running Goal here in reverse task order while PC2 finishes Long")
    run = subprocess.Popen([SIM_PY, "-u", "official_protocol.py", "--suites", GOAL, "--task-ids", *map(str, range(9, -1, -1)),
                            "--episodes", *map(str, range(50)), "--replan", "5", "--seed", "7", "--port", str(a.port),
                            "--output", here_dir], cwd=ROOT, stdout=open(ROOT / f"{tag}-eval-goal-here.log", "a"),
                           stderr=subprocess.STDOUT)
    while run.poll() is None:
        time.sleep(60)
        try:
            covered = keys(ROOT / here_dir / "episodes.jsonl", GOAL) | pc2_goal_keys(tag)
        except (subprocess.SubprocessError, OSError) as exc:
            log(f"could not read PC2's episodes ({exc!r}); retrying")
            continue
        if len(covered) >= 500:
            log(f"PC2 and this PC together cover all 500 Goal episodes")
            break
    if run.poll() is None:
        run.terminate()
        run.wait(timeout=120)
    time.sleep(5)
    if any("libero_10_swap" in p and "libero_spatial_swap" in p for p in protocol_processes()):
        log("the queue's final pass is already writing the results; leaving the merge to it")
        return
    have = keys(main_file)
    new = [l for l in (ROOT / here_dir / "episodes.jsonl").read_text().splitlines()
           if l.strip() and (json.loads(l)["suite"], json.loads(l)["task_id"], json.loads(l)["episode"]) not in have]
    with main_file.open("a", encoding="utf-8") as f:
        f.writelines(l + "\n" for l in new)
    log(f"added {len(new)} Goal episodes run here to {main_file.relative_to(ROOT)}")
    log("stopping PC2's eval worker: " + pc2.kill_tree("--eval-worker"))
    log("rebalance done; suite_queue.py merges PC2's episodes and finishes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="ft-pro-position-r2")
    p.add_argument("--port", type=int, default=8767)
    main(p.parse_args())
