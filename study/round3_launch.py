"""Starts round 3 of the search on this PC once the dev checks here are done (runs/dev-plain/summary.md written
and no dev_check.py running), so they finish under unchanged code:
  1. swaps the ejection-audit filter into the search code (staged-search-filter/: steer_sim.py and
     scene_dycors.py from runs/ejection-audit/filter-proposal.patch, plus ejection_filter.py; the originals go
     to staged-search-filter/backup/);
  2. smoke-tests it with the round-2 model on two spare layouts (Object 1, ids 1198-1199, in no plan);
     if the smoke test fails, the originals are restored and round 3 runs without the filter;
  3. runs night_supervisor.py on plans/round3-plan.json (server: serve_policy_round2.py).
Log: round3-launch.log. To stop round 3: end this process and night_supervisor.py (the stage resumes on rerun).
"""
import argparse
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
STAGED = ROOT / "staged-search-filter"
FILES = ["steer_sim.py", "scene_dycors.py", "ejection_filter.py"]
SMOKE = ROOT / "runs/smoke-round3-filter"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "round3-launch.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dev_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
                          "ForEach-Object { $_.CommandLine }"], capture_output=True, text=True).stdout
    return "dev_check.py" in out


def wait_dev(limit_hours):
    start = time.time()
    while not ((ROOT / "runs/dev-plain/summary.md").exists() and not dev_running()):
        if time.time() - start > limit_hours * 3600 and not dev_running():
            log(f"dev checks not finished after {limit_hours} h and none running; starting round 3 anyway")
            return
        time.sleep(60)
    log("dev checks on this PC finished")


def swap_in():
    (STAGED / "backup").mkdir(exist_ok=True)
    for name in FILES:
        if (ROOT / name).exists() and not (STAGED / "backup" / name).exists():
            shutil.copyfile(ROOT / name, STAGED / "backup" / name)
        shutil.copyfile(STAGED / name, ROOT / name)


def restore():
    for name in FILES:
        if (STAGED / "backup" / name).exists():
            shutil.copyfile(STAGED / "backup" / name, ROOT / name)
        else:
            (ROOT / name).unlink(missing_ok=True)


def smoke(port):
    shutil.rmtree(SMOKE, ignore_errors=True)
    server = subprocess.Popen([POLICY_PY, "-u", "serve_policy_round2.py", "--port", str(port)], cwd=ROOT,
                              stdout=open(ROOT / "policy-server-smoke.log", "a"), stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5)).get("status") == "ready":
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            return False, "policy server did not start"
        code = subprocess.run([SIM_PY, "-u", "scene_dycors.py", "--suite", "libero_object_swap", "--task", "1",
                               "--scene-file", "scenes/libero_object_swap-1-fresh.npz", "--scenes", "1198", "1199",
                               "--budget", "1", "--target", "1", "--batch-size", "2", "--replan", "5", "--seed", "7",
                               "--port", str(port), "--output", str(SMOKE.relative_to(ROOT))], cwd=ROOT,
                              stdout=open(ROOT / "round3-smoke.log", "a"), stderr=subprocess.STDOUT).returncode
        rows = [json.loads(l) for l in (SMOKE / "episodes.jsonl").read_text().splitlines()] \
            if (SMOKE / "episodes.jsonl").exists() else []
        trajs = sorted((SMOKE / "trajectories").glob("*.npz"))
        tracked = bool(trajs) and "body_pos" in np.load(trajs[0]).files
        ok = code == 0 and len(rows) == 2 and tracked
        return ok, f"exit {code}, {len(rows)} episodes, successes {sum(r['success'] for r in rows)}, body tracks {tracked}"
    finally:
        server.terminate()
        server.wait(timeout=60)


def main(a):
    log("waiting for the dev checks on this PC")
    wait_dev(a.wait_hours)
    swap_in()
    ok, info = smoke(a.port)
    if ok:
        log(f"ejection filter on for round 3 (smoke test: {info})")
    else:
        restore()
        log(f"smoke test failed ({info}); originals restored, round 3 runs without the filter (see round3-smoke.log)")
    log("starting night_supervisor.py on plans/round3-plan.json")
    code = subprocess.run([POLICY_PY, "-u", "night_supervisor.py", "--plan", "plans/round3-plan.json",
                           "--deadline", a.deadline, "--port", str(a.port)], cwd=ROOT,
                          stdout=open(ROOT / "night-supervisor-round3.out", "a"), stderr=subprocess.STDOUT).returncode
    log(f"round 3 supervisor finished (exit {code}); status in night-status.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--deadline", default="2026-10-22T18:00")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--wait-hours", type=float, default=4.0)
    main(p.parse_args())
