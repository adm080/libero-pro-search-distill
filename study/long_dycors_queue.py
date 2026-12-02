"""Start the long-DYCORS test (plans/long-dycors-plan.json) once the morning suite queue is done.

Waits until no suite_queue.py process has run and the GPU has been idle for --quiet-minutes, so a
relaunched or delayed queue is never overlapped, then runs night_supervisor.py on the plan (policy
server health checks, resume on crash, deadline). Keeps the PC awake while waiting.
"""
import argparse
import ctypes
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def queue_running():
    cmd = ("@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
           "Where-Object { $_.CommandLine -match 'suite_queue\\.py' }).Count")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()
    return int(out or 0) > 0


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def main(a):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log("waiting for the suite queue to finish and the GPU to go idle")
    quiet = 0
    while quiet < a.quiet_minutes:
        quiet = quiet + 1 if not queue_running() and gpu_used_mib() < 1500 else 0
        time.sleep(60)
    log(f"starting night_supervisor.py --plan {a.plan} --deadline {a.deadline}")
    with open(ROOT / "night-supervisor-long-dycors.out", "a") as out:
        code = subprocess.run([SIM_PY, "-u", "night_supervisor.py", "--plan", a.plan, "--deadline", a.deadline,
                               "--port", str(a.port)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    log(f"supervisor exited ({code}); reports: runs/long-dycors-a/report.md, runs/long-dycors-b/report.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="plans/long-dycors-plan.json")
    p.add_argument("--deadline", default="2026-10-21T22:00")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--quiet-minutes", type=int, default=10)
    main(p.parse_args())
