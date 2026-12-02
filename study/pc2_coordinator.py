"""Hands the tail of a night plan to a second PC (PC2) while night_supervisor.py works forward here.

PC2 holds a copy of this project (C:/Users/<pc2-user>\\lewm\\robot-benchmarks) and runs one stage at a
time, taken from the END of the plan, through its own night_supervisor.py with a one-stage plan
(same script, same arguments, same policy weights, verified by SHA-256). A finished stage is copied
back into runs/<stage>/ here, so:
  - the local supervisor skips it (it skips any stage whose completion.json exists), and
  - suite_queue.py trains on it (it globs runs/suite-*/successes).
A stage is copied back only if this PC never started it. If the local supervisor reaches the stage
PC2 is running, PC2's run is stopped and this PC's is kept. PC2 never takes a stage closer than
--gap stages ahead of the local one. A stage PC2 could not finish (deadline, crash) still comes
back if this PC has not started it: its successes count for training, and the local supervisor
resumes the stage from that output if it gets there.

PC2 jobs start through launch.ps1 (a scheduled task in the signed-in desktop session), because
MuJoCo renders through GLFW and processes started directly by sshd have no desktop.
"""
import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
SCP = r"C:\Windows\System32\OpenSSH\scp.exe"
R2 = r"C:/Users/<pc2-user>\lewm\robot-benchmarks"
R2_SCP = "C:/Users/<pc2-user>/lewm/robot-benchmarks"  # scp wants forward slashes
LAUNCH = r"C:/Users/<pc2-user>\lewm\launch.ps1"
STATUS = ROOT / "pc2-status.json"
LOG = ROOT / "pc2-coordinator.log"


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def remote(cmd, timeout=180, check=False):
    # stdin=DEVNULL: under a scheduled task stdin is a console that never closes, and ssh forwards it, so the
    # remote shell waits forever (2026-10-22: every call from recipe_queue.py timed out until this was added).
    r = subprocess.run([SSH, "-o", "BatchMode=yes", "pc2", cmd], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise RuntimeError(f"pc2 command failed ({r.returncode}): {cmd[:200]}\n{r.stderr.strip()[:500]}")
    return r.stdout.strip()


def launch(name, command):
    return remote(f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File {LAUNCH} -Name {name} '
                  f'-Command "{command}"', check=True)


def task_state(name):
    return remote(f"(Get-ScheduledTask lewm-{name} -ErrorAction SilentlyContinue).State") or "Missing"


def remote_exists(path):
    return remote(f"Test-Path '{R2}\\{path}'") == "True"


def kill_tree(pattern):
    """Stops every PC2 process whose command line contains pattern, with all its descendants."""
    return remote("$all = Get-CimInstance Win32_Process; "
                  f"$roots = $all | Where-Object {{ $_.CommandLine -like '*{pattern}*' -and $_.ProcessId -ne $PID }}; "
                  "$ids = New-Object System.Collections.Generic.List[int]; $queue = [System.Collections.Queue]::new(); "
                  "$roots | ForEach-Object { $queue.Enqueue([int]$_.ProcessId) }; "
                  "while ($queue.Count) { $p = $queue.Dequeue(); $ids.Add($p); "
                  "$all | Where-Object { $_.ParentProcessId -eq $p } | ForEach-Object { $queue.Enqueue([int]$_.ProcessId) } }; "
                  "$ids | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }; \"stopped $($ids.Count)\"")


def server_ready(port):
    return remote(f"try {{ (Invoke-RestMethod http://127.0.0.1:{port} -TimeoutSec 10).status }} catch {{ 'down' }}") == "ready"


def ensure_server(port, script):
    if server_ready(port):
        return
    log(f"starting PC2 policy server ({script}, port {port})")
    launch("server", rf".venv-policy\Scripts\python.exe -u {script} --port {port} > policy-server-pc2.log 2>&1")
    for _ in range(120):
        time.sleep(10)
        if server_ready(port):
            log("PC2 policy server ready")
            return
    raise RuntimeError("PC2 policy server did not become ready")


def local_position(stages):
    """Index of the stage the local supervisor is on (len(stages) once it has finished)."""
    for attempt in range(10):
        try:
            st = json.loads((ROOT / "night-status.json").read_text())
            break
        except (OSError, ValueError):  # caught mid-write
            if attempt == 9:
                raise
            time.sleep(1)
    events = [e["event"] for e in st.get("events", [])]
    if events and events[-1].startswith("supervisor finished"):
        return len(stages)
    names = [s["name"] for s in stages]
    return names.index(st["stage"]) if st.get("stage") in names else -1


def copy_back(stage, note):
    name = stage["name"]
    dest = ROOT / stage["output"]
    if dest.exists():
        log(f"{name}: this PC already has {stage['output']}; keeping it, PC2's copy not used")
        return False
    # Stage the copy outside runs/: suite_queue.py trains on every runs/suite-*/successes it finds.
    tmp = ROOT / "pc2-incoming" / dest.name
    tmp.parent.mkdir(exist_ok=True)
    if tmp.exists():
        shutil.rmtree(tmp)
    subprocess.run([SCP, "-r", "-q", "-o", "BatchMode=yes", f"pc2:{R2_SCP}/{stage['output']}", str(tmp)],
                   check=True, timeout=3600)
    for log_name in (f"{name}.log", f"{name}-report.log"):
        subprocess.run([SCP, "-q", "-o", "BatchMode=yes", f"pc2:{R2_SCP}/{log_name}",
                        str(ROOT / log_name.replace(name, name + ".pc2", 1))], timeout=600)
    (tmp / "ran-on-pc2.json").write_text(json.dumps({"host": "PC2 (RTX 4070 Ti SUPER, i9-14900KF)", "note": note,
                                                     "copied_back": datetime.now().isoformat(timespec="seconds")}, indent=2))
    try:
        tmp.rename(dest)
    except OSError:
        log(f"{name}: this PC started the stage while copying; PC2's copy left in pc2-incoming/")
        return False
    log(f"{name}: copied back into {stage['output']} ({note})")
    return True


class Coordinator:
    def __init__(self, a):
        self.a = a
        plan = json.loads((ROOT / a.plan).read_text())
        self.stages = plan["stages"]
        self.server_script = plan.get("server_script", "serve_policy_steer.py")
        self.deadline = datetime.fromisoformat(a.deadline)
        self.tried, self.history, self.running = set(), [], None  # running = (plan index, start time)

    def check_running(self, here, now):
        j, started = self.running
        stage = self.stages[j]
        name = stage["name"]
        if here >= j or (ROOT / stage["output"]).exists():
            log(f"{name}: this PC reached it first; stopping PC2's run ({kill_tree(f'pc2-{name}.json')})")
            self.history.append({"stage": name, "result": "abandoned (this PC ran it)"})
            self.running = None
            return
        if task_state(f"stage-{name}") == "Running":
            return
        if remote_exists(f"{stage['output']}\\completion.json"):
            ok = copy_back(stage, f"finished on PC2 in {round((now - started).total_seconds() / 60)} min")
            self.history.append({"stage": name, "result": "copied back" if ok else "kept this PC's run"})
        else:
            log(f"{name}: PC2 supervisor exited without completion.json (deadline or failure)")
            ok = remote_exists(f"{stage['output']}\\protocol.json") and \
                copy_back(stage, "partial: PC2 stopped before the stage finished")
            self.history.append({"stage": name, "result": "partial copied back" if ok else "incomplete on PC2"})
        self.running = None

    def start_next(self, here, now):
        """Starts PC2 on the last free stage; returns False when there is nothing left for PC2."""
        if now >= self.deadline - timedelta(minutes=self.a.min_minutes) or here >= len(self.stages):
            log("no time or work left for PC2")
            return False
        free = [j for j in range(len(self.stages) - 1, here + self.a.gap, -1)
                if j not in self.tried and not (ROOT / self.stages[j]["output"]).exists()]
        if not free:
            log("no stage left that PC2 can take without overlapping this PC")
            return False
        j = free[0]
        stage = self.stages[j]
        name = stage["name"]
        self.tried.add(j)
        ensure_server(self.a.port, self.server_script)
        one = json.dumps({"server_script": self.server_script, "stages": [stage]})
        remote(f"Set-Content -Encoding ascii -Path '{R2}\\plans\\pc2-{name}.json' -Value '{one}'", check=True)
        launch(f"stage-{name}", rf".venv-sim\Scripts\python.exe -u night_supervisor.py --plan plans/pc2-{name}.json "
                                f"--deadline {self.a.deadline} --port {self.a.port} --keep-server "
                                f"> pc2-supervisor-{name}.log 2>&1")
        log(f"{name}: started on PC2 (plan index {j}; this PC is on index {here})")
        self.running = (j, now)
        return True

    def write_status(self, here, finished=False):
        STATUS.write_text(json.dumps({"updated": datetime.now().isoformat(timespec="seconds"), "local_index": here,
                                      "pc2_running": self.stages[self.running[0]]["name"] if self.running else None,
                                      "finished": finished, "history": self.history}, indent=2))

    def run(self):
        log(f"coordinator started: plan {self.a.plan}, PC2 deadline {self.a.deadline}, gap {self.a.gap}")
        here = -1
        while True:
            try:
                here = local_position(self.stages)
                now = datetime.now()
                if self.running is not None:
                    self.check_running(here, now)
                if self.running is None and not self.start_next(here, now):
                    break
            except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as exc:
                log(f"poll failed ({exc!r}); retrying next poll")  # e.g. a dropped SSH call
            self.write_status(here)
            time.sleep(self.a.poll)
        log("stopping the PC2 policy server: " + kill_tree(self.server_script))
        self.write_status(here, finished=True)
        log("coordinator finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", default="plans/suite-plan.json")
    p.add_argument("--deadline", required=True, help="local ISO time when PC2 stages stop")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--gap", type=int, default=1, help="PC2 only takes stages more than this far ahead of this PC")
    p.add_argument("--min-minutes", type=int, default=20, help="do not start a PC2 stage this close to the deadline")
    p.add_argument("--poll", type=int, default=60)
    Coordinator(p.parse_args()).run()
