"""This PC's share of the long-DYCORS scenes, once its morning benchmark test is done.

Waits until no suite_queue.py process has run and the GPU has been idle for --quiet-minutes. Then:
  1. claims scenes from the BACK of plans/long-dycors-scenes.json that PC2 (long_dycors_pc2.py, which
     takes them from the front) has not claimed, and runs each here through night_supervisor.py;
  2. if PC2 has started every scene, splits the work left on the scene PC2 is running: writes
     stop_after.json on PC2 so its run ends at half of its remaining budget, and runs the other half
     here as a second, independent restart stream (long_dycors.py --stream 1).
Log: long-dycors-pc1.log.
"""
import argparse
import ctypes
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pc2_coordinator as pc2
from long_dycors import SHORT
from long_dycors_pc2 import PLAN, claim
from long_dycors_queue import gpu_used_mib, queue_running

ROOT = Path(__file__).resolve().parent
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
LOG = ROOT / "long-dycors-pc1.log"


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_here(stage, server_script, a):
    path = ROOT / f"plans/pc1-{stage['name']}.json"
    path.write_text(json.dumps({"server_script": server_script, "stages": [stage]}, indent=1))
    log(f"{stage['name']}: running here ({' '.join(stage['args'])[:160]})")
    with open(ROOT / "night-supervisor-long-dycors.out", "a") as out:
        code = subprocess.run([SIM_PY, "-u", "night_supervisor.py", "--plan", str(path.relative_to(ROOT)),
                               "--deadline", a.deadline, "--port", str(a.port)], cwd=ROOT, stdout=out,
                              stderr=subprocess.STDOUT).returncode
    done = (ROOT / stage["output"] / "completion.json").exists()
    log(f"{stage['name']}: supervisor exited ({code}); {'complete' if done else 'not complete'}")


def tag_of(stage):
    suite, task, scene = stage["args"][stage["args"].index("--scenes") + 1].split(":")
    return f"{SHORT[suite]}-{task}-{scene}"


def split_running(stages, server_script, a):
    try:
        status = json.loads((ROOT / "long-dycors-pc2.json").read_text())
    except (OSError, ValueError):
        status = {}
    name = status.get("running")
    if not name:
        log("PC2 is not running a scene; nothing to split")
        return
    stage = next(s for s in stages if s["name"] == name)
    tag = tag_of(stage)
    budget = int(stage["args"][stage["args"].index("--budget") + 1])
    lines = pc2.remote(f"(Get-Content '{pc2.R2}\\runs\\{name}\\{tag}\\episodes.jsonl' -ErrorAction SilentlyContinue "
                       "| Measure-Object -Line).Lines")
    done_evals = int(lines or 0)
    left = budget - done_evals
    if left < a.min_split:
        log(f"{name}: only {left} evaluations left on PC2; not worth splitting")
        return
    cap = done_evals + math.ceil(left / 2)
    pc2.remote(f"Set-Content -Encoding ascii -Path '{pc2.R2}\\runs\\{name}\\stop_after.json' "
               f"-Value '{json.dumps({tag: cap})}'", check=True)
    log(f"{name}: PC2 had {done_evals} of {budget} evaluations; it now stops at {cap}, "
        f"and this PC runs the other {left - math.ceil(left / 2)} as stream 1")
    args = list(stage["args"])
    args[args.index("--budget") + 1] = str(left - math.ceil(left / 2))
    second = {**stage, "name": f"{name}-stream1", "output": f"runs/{name}-stream1", "args": args + ["--stream", "1"]}
    run_here(second, server_script, a)


def main(a):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    plan = json.loads((ROOT / PLAN).read_text())
    stages, server_script = plan["stages"], plan["server_script"]
    log("waiting for the morning suite queue to finish and the GPU to go idle")
    quiet = 0
    while quiet < a.quiet_minutes:
        quiet = quiet + 1 if not queue_running() and gpu_used_mib() < 1500 else 0
        time.sleep(60)
    while True:
        stage = next((s for s in reversed(stages) if claim(s["name"], "PC1")), None)
        if stage is None:
            break
        run_here(stage, server_script, a)
    split_running(stages, server_script, a)  # whatever PC2 is still running gets shared
    log("this PC's long-DYCORS share is done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--deadline", default="2026-10-21T20:00")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--quiet-minutes", type=int, default=10)
    p.add_argument("--min-split", type=int, default=96, help="split only if at least this many evaluations are left")
    main(p.parse_args())
