"""Watchdog for every long job on both PCs (2026-10-23, after two stalls only surfaced when the user asked).

Every 5 minutes it checks, on this PC and on PC2 (over ssh):
  - progress: each running training (finetune_expert.py: its train_log.jsonl), official test (official_protocol.py:
    its episodes.jsonl) and search / dev check (scene_dycors.py: its episodes.jsonl; long_dycors.py: its
    status.json) must keep writing; no new line
    for 20 minutes (training: 20, tests: 20, searches: 40, since a long-horizon batch takes minutes) = STALL;
  - health: available RAM under 2 GB, sustained paging, GPU memory above 97% = WARN;
  - failures: a lewm-* scheduled task that stopped with a non-zero result in the last hour, and 'FAILED' /
    'Traceback' / 'stopping' lines appearing in *.log files written in the last 10 minutes = ALERT.
Repair: a stalled official test or search/dev stage is stopped (its process tree), so the retry loop around it
(train_eval_queue.py, remote_eval.py, night_supervisor.py, the PC2 .cmd loops) resumes it from its saved episodes.
A stalled training is only reported (it cannot resume).
Writes runs/watchdog.json (current state; alerts carry a stable id) and appends to watchdog.log. Run it as a
scheduled task (launch_local.ps1 -Name watchdog) so it survives Claude restarts. `--local-only pc2` watches only the
machine it runs on (PC2's own copy, used while PC1 is lent to other work).
"""
import json
import re
import subprocess
import time
import zlib
from datetime import datetime
from pathlib import Path

import pc2_coordinator as pc2

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "runs/watchdog.json"
LOG = ROOT / "watchdog.log"
STALL_MIN = {"finetune_expert.py": 20, "official_protocol.py": 20, "scene_dycors.py": 40, "long_dycors.py": 40}
PS_PROCS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
            "ForEach-Object { [string]$_.ProcessId + '|' + [string]$_.ParentProcessId + '|' + $_.CommandLine }")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")


def local_ps(cmd, timeout=120):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL).stdout


def jobs_from(proc_text):
    """(pid, script, output dir) for each worker process; venv launchers appear twice, keep the outer one."""
    rows = [l.split("|", 2) for l in proc_text.splitlines() if l.count("|") >= 2]
    pids = {r[0] for r in rows}
    jobs = {}
    for pid, parent, cmd in rows:
        for script in STALL_MIN:
            if script in cmd:
                m = re.search(r"--output\s+(\S+)", cmd)
                if m and (parent not in pids or script not in next((c for p, _, c in rows if p == parent), "")):
                    jobs[(script, m.group(1))] = pid
    return jobs


def progress_file(script, out):
    out = out.replace("\\", "/")
    if script == "long_dycors.py":
        return f"{out}/status.json"  # rewritten after every round; episodes go to per-scene folders
    return f"{out}/train_log.jsonl" if script == "finetune_expert.py" else f"{out}/episodes.jsonl"


def check(machine, prev, local=True):
    alerts, jobs_out = [], []
    if local:
        procs = local_ps(PS_PROCS)
    else:
        procs = pc2.remote(PS_PROCS, timeout=120)
    for (script, out), pid in jobs_from(procs).items():
        rel = progress_file(script, out)
        if local:
            path = ROOT / rel
            stamp = path.stat().st_mtime if path.exists() else None
            lines = len(path.read_text(errors="ignore").splitlines()) if path.exists() else 0
        else:
            info = pc2.remote(f"if (Test-Path '{pc2.R2}\\{Path(rel)}') {{ $i = Get-Item '{pc2.R2}\\{Path(rel)}'; "
                              f"[string]([DateTimeOffset]$i.LastWriteTimeUtc).ToUnixTimeSeconds() + '|' + "
                              f"(Get-Content '{pc2.R2}\\{Path(rel)}' | Measure-Object -Line).Lines }}")
            stamp, lines = (float(info.split("|")[0]), int(info.split("|")[1])) if "|" in info else (None, 0)
        key = f"{machine}:{script}:{out}"
        seen = prev.get("seen", {}).get(key)
        # idle counts from the later of the last write and when this process was first seen, so a job restarted
        # by its retry loop (same output, new pid, progress file still old) gets a full stall window
        first_seen = seen["t"] if isinstance(seen, dict) and seen.get("pid") == pid else time.time()
        idle = (time.time() - max(stamp or 0, first_seen)) / 60
        job = {"machine": machine, "script": script, "output": out, "pid": pid, "lines": lines, "idle_min": round(idle, 1)}
        jobs_out.append(job)
        if idle > STALL_MIN[script]:
            alert = {"id": f"stall:{key}:{int(stamp or first_seen)}", "level": "STALL",
                     "msg": f"{machine} {script} {out}: no progress for {idle:.0f} min ({lines} lines)"}
            if script != "finetune_expert.py":
                if local:
                    subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True, stdin=subprocess.DEVNULL)
                else:
                    pc2.remote(f"taskkill /PID {pid} /T /F")
                alert["msg"] += "; stopped it so its retry loop resumes"
            alerts.append(alert)
        prev.setdefault("seen_next", {})[key] = {"pid": pid, "t": first_seen}
    return alerts, jobs_out


def health_local(label="PC1"):
    out = local_ps("$c = Get-Counter '\\Memory\\Available MBytes','\\Memory\\Pages Input/sec' -SampleInterval 3 -MaxSamples 3; "
                   "($c.CounterSamples | Group-Object Path | ForEach-Object { [string]([math]::Round(($_.Group | "
                   "Measure-Object CookedValue -Average).Average)) }) -join '|'; "
                   "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits")
    lines = [l for l in out.splitlines() if l.strip()]  # "<available MB>|<pages in/s>", then "<used>, <total>"
    alerts, health = [], {}
    try:
        avail, paging = (float(x) for x in lines[0].split("|"))
        used, total = (float(x) for x in lines[1].split(","))
        health = {"ram_available_gb": round(avail / 1024, 1), "pages_in_per_s": paging, "gpu_mem_pct": round(100 * used / total)}
        if avail < 2048:
            alerts.append({"id": f"ram:pc1:{datetime.now():%Y%m%d%H}", "level": "WARN", "msg": f"{label} RAM available {avail / 1024:.1f} GB"})
        if paging > 500:
            alerts.append({"id": f"paging:pc1:{datetime.now():%Y%m%d%H}", "level": "WARN", "msg": f"{label} paging {paging:.0f} pages/s"})
        if used / total > 0.97:
            alerts.append({"id": f"gpu:pc1:{datetime.now():%Y%m%d%H}", "level": "WARN", "msg": f"{label} GPU memory {100 * used / total:.0f}%"})
    except Exception:
        pass
    return alerts, health


def failed_tasks(machine, local=True):
    cmd = ("Get-ScheduledTask lewm-* | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo; "
           "if ($_.State -ne 'Running' -and $i.LastRunTime -gt (Get-Date).AddHours(-1) -and $i.LastTaskResult -ne 0 "
           "-and $i.LastTaskResult -ne 267011) { $_.TaskName + '|' + $i.LastTaskResult + '|' + $i.LastRunTime.ToString('s') } }")
    out = local_ps(cmd) if local else pc2.remote(cmd)
    return [{"id": f"task:{machine}:{l.split('|')[0]}:{l.split('|')[2]}", "level": "ALERT",
             "msg": f"{machine} task {l.split('|')[0]} ended with code {l.split('|')[1]}"} for l in out.splitlines() if l.count("|") == 2]


def log_errors(since):
    alerts = []
    for f in list(ROOT.glob("*.log")):
        if f.name == LOG.name or f.stat().st_mtime < since:
            continue
        lines = f.read_text(errors="ignore").splitlines()[-60:]
        for i, l in enumerate(lines):
            if re.search(r"\bFAILED\b|Traceback|stopping|did not complete", l):
                alerts.append({"id": f"log:{f.name}:{zlib.crc32(l.encode())}", "level": "ALERT", "msg": f"{f.name}: {l.strip()[:200]}"})
    return alerts


def main(once=False, local_label=None):
    """local_label: watch only this machine under that name (PC2 runs its own copy while PC1 is lent out)."""
    prev = json.loads(STATE.read_text()) if STATE.exists() else {}
    machines = [(local_label, True)] if local_label else [("pc1", True), ("pc2", False)]
    log("watchdog started" + (" (one pass)" if once else "") + (f" ({local_label} only)" if local_label else ""))
    last = time.time() - 600
    while True:
        state = {"updated": datetime.now().isoformat(timespec="seconds"), "jobs": [], "alerts": []}
        for machine, local in machines:
            try:
                alerts, jobs = check(machine, prev, local)
                state["alerts"] += alerts + failed_tasks(machine, local)
                state["jobs"] += jobs
            except Exception as exc:
                state["alerts"].append({"id": f"watchdog:{machine}:{datetime.now():%Y%m%d%H}", "level": "WARN",
                                        "msg": f"could not check {machine}: {exc!r}"[:200]})
        alerts, health = health_local((local_label or "pc1").upper())
        state["alerts"] += alerts + log_errors(last)
        state["health_pc1"] = health
        state["seen"] = prev.get("seen_next", {})
        known = {a["id"] for a in prev.get("alerts_all", [])}
        new = [a for a in state["alerts"] if a["id"] not in known]
        for a in new:
            log(f"{a['level']} {a['msg']}")
        state["alerts_all"] = (prev.get("alerts_all", []) + new)[-200:]
        state["new_alerts"] = new
        STATE.write_text(json.dumps(state, indent=1))
        prev, last = state, time.time()
        if once:
            return
        time.sleep(300)


if __name__ == "__main__":
    import sys
    main(once="--once" in sys.argv,
         local_label=sys.argv[sys.argv.index("--local-only") + 1] if "--local-only" in sys.argv else None)
