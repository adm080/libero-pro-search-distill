"""Overnight supervisor for the steering study (Windows).

- Holds a process-level "system required" wake request (SetThreadExecutionState),
  released automatically when this process exits; no power settings are changed.
- Keeps the steerable policy server alive (health check, restart on failure).
- Runs each registered stage to completion with resume-on-crash, then its report.
- Writes night-status.json after every event; stops at --deadline (local time).
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = ROOT / ".venv-policy/Scripts/python.exe"
SIM_PY = ROOT / ".venv-sim/Scripts/python.exe"
STATUS = ROOT / "night-status.json"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def stay_awake():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def status(**info):
    data = json.loads(STATUS.read_text()) if STATUS.exists() else {"events": []}
    data.update({k: v for k, v in info.items() if k != "event"})
    if "event" in info:
        data["events"].append({"time": datetime.now().isoformat(timespec="seconds"), "event": info["event"]})
    data["updated"] = datetime.now().isoformat(timespec="seconds")
    STATUS.write_text(json.dumps(data, indent=2))


def server_ready(port):
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=10)).get("status") == "ready"
    except Exception:
        return False


def ensure_server(port, state):
    if server_ready(port) and state.get("running_script", state["server_script"]) == state["server_script"]:
        return
    proc = state.get("server")
    if proc is not None and proc.poll() is None:
        proc.terminate()
        time.sleep(5)
    log = open(ROOT / "policy-server-night.log", "a", encoding="utf-8")
    script = state.get("server_script", "serve_policy_steer.py")
    for _ in range(24):  # a server this supervisor did not start (or one just terminated) must free the port
        if not server_ready(port):
            break
        time.sleep(5)
    state["server"] = subprocess.Popen([str(POLICY_PY), "-u", script, "--port", str(port)],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    state["running_script"] = script
    status(event=f"policy server started (pid {state['server'].pid}, {script})")
    for _ in range(240):
        if server_ready(port):
            status(event="policy server ready")
            return
        time.sleep(5)
    raise RuntimeError("policy server did not become ready")


def run_stage(stage, port, state, deadline):
    out = ROOT / stage["output"]
    if (out / "completion.json").exists():
        status(event=f"stage {stage['name']} already complete")
        return True
    for attempt in range(1, 8):
        if datetime.now() >= deadline:
            status(event=f"deadline reached before/during stage {stage['name']}")
            return False
        ensure_server(port, state)
        log = open(ROOT / f"{stage['name']}.log", "a", encoding="utf-8")
        cmd = [str(SIM_PY), "-u", stage.get("script", "steer_study.py"), "--output", stage["output"],
               "--port", str(port)] + stage["args"]
        status(stage=stage["name"], event=f"stage {stage['name']} attempt {attempt}: {' '.join(cmd[2:])}")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            stay_awake()
            if datetime.now() >= deadline:
                proc.terminate()
                status(event=f"deadline: stopped stage {stage['name']} (resumable)")
                return False
            time.sleep(30)
            st = out / "status.json"
            if st.exists():
                try:
                    status(progress=json.loads(st.read_text()))
                except Exception:
                    pass
        if proc.returncode == 0 and (out / "completion.json").exists():
            status(event=f"stage {stage['name']} complete")
            subprocess.run([str(SIM_PY), stage.get("report", "report_steer_study.py"), stage["output"]], cwd=ROOT,
                           stdout=open(ROOT / f"{stage['name']}-report.log", "w"), stderr=subprocess.STDOUT)
            status(event=f"report written for {stage['name']}")
            return True
        status(event=f"stage {stage['name']} exited {proc.returncode}; restarting with resume")
        time.sleep(20)
    return False


def main(args):
    stay_awake()
    deadline = datetime.fromisoformat(args.deadline)
    status(started=datetime.now().isoformat(timespec="seconds"), plan=args.plan, deadline=args.deadline,
           event="supervisor started")
    state, tried = {}, set()
    try:
        while True:
            # The plan is re-read before every stage, so stages can be appended while the supervisor runs; a stage
            # may name its own server_script (the policy server is restarted when it changes).
            plan = json.loads(Path(args.plan).read_text())
            stage = next((s for s in plan["stages"] if s["name"] not in tried), None)
            if stage is None:
                break
            tried.add(stage["name"])
            state["server_script"] = stage.get("server_script", plan.get("server_script", "serve_policy_steer.py"))
            if not run_stage(stage, args.port, state, deadline):
                if datetime.now() >= deadline:
                    break
        status(event="supervisor finished", finished=datetime.now().isoformat(timespec="seconds"))
    except Exception as exc:
        status(event=f"supervisor error: {exc!r}")
        raise
    finally:
        # Leave the policy server running only if the supervisor started it? Stop it to free the GPU.
        proc = state.get("server")
        if proc is not None and proc.poll() is None and not args.keep_server:
            proc.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="plans/night-plan.json")
    p.add_argument("--deadline", required=True, help="local ISO time, e.g. 2026-10-19T10:00")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--keep-server", action="store_true")
    main(p.parse_args())
