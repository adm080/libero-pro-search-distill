"""Runs the long-DYCORS scene stages (plans/long-dycors-scenes.json) on PC2, from the front.

Waits until pc2_coordinator.py has finished tonight's suite search on PC2, copies long_dycors.py and the
plan to PC2 (checked by SHA-256), then runs one stage at a time through PC2's night_supervisor.py with a
one-stage plan, as pc2_coordinator.py does. Before starting a stage it claims it by creating
runs/long-dycors-claims/<stage> atomically; long_dycors_pc1.py claims from the back, so a scene never
runs twice. A finished stage is copied back into runs/<stage>/ with a ran-on-pc2.json marker.
Status: long-dycors-pc2.json; log: long-dycors-pc2.log.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pc2_coordinator as pc2

ROOT = Path(__file__).resolve().parent
PLAN = "plans/long-dycors-scenes.json"
CLAIMS = ROOT / "runs" / "long-dycors-claims"
STATUS = ROOT / "long-dycors-pc2.json"
LOG = ROOT / "long-dycors-pc2.log"


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def claim(name, who):
    """True if this caller now owns the stage (the marker did not exist yet)."""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(CLAIMS / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"by": who, "at": datetime.now().isoformat(timespec="seconds")}))
    return True


def suite_coordinator_done():
    try:
        finished = json.loads((ROOT / "pc2-status.json").read_text()).get("finished")
    except (OSError, ValueError):
        return False
    cmd = ("@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
           "Where-Object { $_.CommandLine -match 'pc2_coordinator\\.py' }).Count")
    running = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()
    return bool(finished) and int(running or 0) == 0


def push(rel):
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", str(ROOT / rel), f"pc2:{pc2.R2_SCP}/{rel}"], check=True, timeout=600)
    here = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    there = pc2.remote(f"(Get-FileHash '{pc2.R2}\\{Path(rel)}' -Algorithm SHA256).Hash").lower()
    if here != there:
        raise RuntimeError(f"{rel} differs on PC2")


def copy_back(stage, note):
    dest = ROOT / stage["output"]
    if dest.exists():
        log(f"{stage['name']}: this PC already has {stage['output']}; PC2's copy not used")
        return False
    tmp = ROOT / "pc2-incoming" / dest.name
    tmp.parent.mkdir(exist_ok=True)
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run([pc2.SCP, "-r", "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/{stage['output']}", str(tmp)],
                   check=True, timeout=7200)
    for name in (f"{stage['name']}.log", f"pc2-supervisor-{stage['name']}.log"):
        subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/{name}",
                        str(ROOT / name.replace(".log", ".pc2.log"))], timeout=600)
    (tmp / "ran-on-pc2.json").write_text(json.dumps({"host": "PC2 (RTX 4070 Ti SUPER, i9-14900KF)", "note": note,
                                                     "copied_back": datetime.now().isoformat(timespec="seconds")}, indent=2))
    tmp.rename(dest)
    log(f"{stage['name']}: copied back into {stage['output']} ({note})")
    return True


def write_status(**info):
    data = json.loads(STATUS.read_text()) if STATUS.exists() else {"history": []}
    data.update(info)
    data["updated"] = datetime.now().isoformat(timespec="seconds")
    STATUS.write_text(json.dumps(data, indent=2))


def main(a):
    plan = json.loads((ROOT / a.plan).read_text())
    stages, server_script = plan["stages"], plan["server_script"]
    write_status(running=None, finished=False)
    log("waiting for pc2_coordinator.py to finish tonight's suite search on PC2")
    while not suite_coordinator_done():
        time.sleep(30)
    for rel in ("long_dycors.py", a.plan):
        push(rel)
    log("PC2 has long_dycors.py and the plan (SHA-256 checked)")
    for stage in stages:
        name = stage["name"]
        if not claim(name, "PC2"):
            log(f"{name}: already claimed by this PC; skipping")
            continue
        pc2.ensure_server(a.port, server_script)
        one = json.dumps({"server_script": server_script, "stages": [stage]})
        pc2.remote(f"Set-Content -Encoding ascii -Path '{pc2.R2}\\plans\\pc2-{name}.json' -Value '{one}'", check=True)
        pc2.launch(f"stage-{name}", rf".venv-sim\Scripts\python.exe -u night_supervisor.py --plan plans/pc2-{name}.json "
                                   f"--deadline {a.deadline} --port {a.port} --keep-server > pc2-supervisor-{name}.log 2>&1")
        started = datetime.now()
        log(f"{name}: started on PC2")
        write_status(running=name, started=started.isoformat(timespec="seconds"))
        time.sleep(60)
        misses = 0
        while misses < 3:  # an empty SSH reply once looked like a finished task (2026-10-21 14:41)
            try:
                state = pc2.task_state(f"stage-{name}")
            except (subprocess.SubprocessError, OSError) as exc:
                log(f"poll failed ({exc!r}); retrying")
                state = "Running"
            misses = 0 if state == "Running" else misses + 1
            time.sleep(60 if misses == 0 else 20)
        minutes = round((datetime.now() - started).total_seconds() / 60)
        done = pc2.remote_exists(f"{stage['output']}\\completion.json")
        try:
            copy_back(stage, f"finished on PC2 in {minutes} min" if done else "partial: PC2 stopped before the stage finished")
        except (subprocess.SubprocessError, OSError) as exc:
            log(f"{name}: copy back failed ({exc!r}); the run is still on PC2 under {stage['output']}")
        data = json.loads(STATUS.read_text())
        data["history"].append({"stage": name, "minutes": minutes, "complete": done})
        STATUS.write_text(json.dumps(data, indent=2))
        write_status(running=None)
    log("stopping the PC2 policy server: " + pc2.kill_tree(server_script))
    write_status(running=None, finished=True)
    log("long-DYCORS PC2 runner finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--deadline", default="2026-10-21T14:00")
    p.add_argument("--plan", default=PLAN)
    p.add_argument("--port", type=int, default=8766)
    main(p.parse_args())
