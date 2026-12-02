"""PC2: run the round-4 searches (plans/long-r4-plan.json) once the v3.ir test there is finished.

Written 2026-10-23 when PC1 was lent to other work for 1-2.5 days; everything below runs on PC2, started once with
launch.ps1 (desktop session, MuJoCo needs it):
  1. wait until the v3.ir (m7) official test and dev check are done (runs/dev-m7/summary.md), or until their task has
     not been running for 15 minutes;
  2. install the search code staged in incoming-r4/ (copied from PC1; held back so the running test kept its code);
  3. pick the search policy: v3.ir when it is at least as good as v2.i on both the official test (721) and the dev
     check (208), else v2.i; the next training round starts from the better model, so its search should use it;
  4. smoke-test the progress objective live (one round of 2 episodes on Long 3, a drawer task); if it fails, the
     plan falls back to the outcome objective rather than failing every stage;
  5. run the plan under night_supervisor.py, with this PC's own watchdog (watchdog.py --local-only pc2) alongside.
Log: long-r4-chain.log.
"""
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM_PY = ROOT / ".venv-sim/Scripts/python.exe"
POLICY_PY = ROOT / ".venv-policy/Scripts/python.exe"
LOG = ROOT / "long-r4-chain.log"
PLAN = ROOT / "plans/long-r4-plan.json"
V2I = {"official": 721, "dev": 208}
DEADLINE = "2026-10-27T12:00"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")


def eval_running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-ScheduledTask lewm-eval-m7 -ErrorAction SilentlyContinue).State"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()
    return out == "Running"


def scores():
    """(official successes or None if incomplete, dev first-try successes or None) of v3.ir on this PC."""
    official = dev = None
    ep = ROOT / "runs/m7-eval/episodes.jsonl"
    if ep.exists():
        rows = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
        if len(rows) >= 2000:
            official = sum(bool(r["success"]) for r in rows)
    try:
        out = subprocess.run([str(SIM_PY), "-c", "import dev_check; print(sum(dev_check.first_tries('m7').values()))"],
                             cwd=ROOT, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        dev = int(out.stdout.strip().splitlines()[-1])
    except Exception as exc:
        log(f"dev score unavailable ({exc!r})")
    return official, dev


def main():
    log("chain started; waiting for the v3.ir test")
    idle = 0
    while not (ROOT / "runs/dev-m7/summary.md").exists():
        idle = 0 if eval_running() else idle + 1
        if idle >= 3:
            log("lewm-eval-m7 is not running and the dev check never finished; starting the searches anyway")
            break
        time.sleep(300)
    incoming = ROOT / "incoming-r4"
    for f in sorted(p for p in incoming.rglob("*") if p.is_file()):
        dst = ROOT / f.relative_to(incoming)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        log(f"installed {f.relative_to(incoming)}")
    official, dev = scores()
    better = official is not None and dev is not None and official >= V2I["official"] and dev >= V2I["dev"]
    script = "serve_policy_v3ir.py" if better else "serve_policy_v2i.py"
    log(f"v3.ir official {official}/2000, dev {dev}/304 (v2.i: 721, 208) -> search policy {script}")
    plan = json.loads(PLAN.read_text())
    plan["server_script"] = script
    plan["policy_choice"] = {"v3ir_official": official, "v3ir_dev": dev, "v2i": V2I, "server_script": script,
                             "decided": datetime.now().isoformat(timespec="seconds")}
    PLAN.write_text(json.dumps(plan, indent=1))
    # the watchdog covers the smoke test too: a stalled search is stopped so its supervisor resumes it
    watchdog = subprocess.Popen([str(POLICY_PY), "-u", "watchdog.py", "--local-only", "pc2"], cwd=ROOT,
                                stdout=open(ROOT / "watchdog.out", "a"), stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    log(f"watchdog started (pid {watchdog.pid})")
    smoke = {"server_script": script, "stages": [{
        "name": "long-r4-smoke", "output": "runs/long-r4-smoke", "script": "long_dycors.py",
        "report": "report_scene_dycors.py", "about": "live check of --objective progress before the plan",
        "args": ["--scenes", "libero_10_swap:3:1116", "--budget", "2", "--target", "1", "--workers", "2",
                 "--replan", "5", "--seed", "7", "--basis-per-restart", "--objective", "progress"]}]}
    (ROOT / "plans/long-r4-smoke.json").write_text(json.dumps(smoke, indent=1))
    with open(ROOT / "long-r4-supervisor.log", "a", encoding="utf-8") as out:
        subprocess.run([str(SIM_PY), "-u", "night_supervisor.py", "--plan", "plans/long-r4-smoke.json", "--deadline",
                        DEADLINE, "--port", "8770", "--keep-server"], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL)
    rows = []
    ep = ROOT / "runs/long-r4-smoke/long-3-1116/episodes.jsonl"
    if ep.exists():
        rows = [json.loads(l) for l in ep.read_text().splitlines() if l.strip()]
    ok = (ROOT / "runs/long-r4-smoke/completion.json").exists() and len(rows) == 2 and all(
        any(g.get("joint_remaining") is not None for g in r.get("goal", [])) for r in rows)
    if ok:
        log("smoke test passed: " + "; ".join(f"score {r['score']:.3f} (outcome {r['outcome_score']:.3f}), goal "
                                              + str([(g['predicate'][0], g['satisfied'], g['joint_remaining'])
                                                     for g in r['goal']]) for r in rows))
    else:
        for st in plan["stages"]:
            if "--objective" in st["args"]:
                i = st["args"].index("--objective")
                del st["args"][i:i + 2]
        plan["objective_fallback"] = "progress objective failed its live smoke test; searching on the outcome score"
        PLAN.write_text(json.dumps(plan, indent=1))
        log(f"smoke test FAILED ({len(rows)} rows); plan falls back to the outcome objective")
    log(f"supervisor starting, deadline {DEADLINE}")
    with open(ROOT / "long-r4-supervisor.log", "a", encoding="utf-8") as out:
        code = subprocess.run([str(SIM_PY), "-u", "night_supervisor.py", "--plan", "plans/long-r4-plan.json",
                               "--deadline", DEADLINE, "--port", "8770"], cwd=ROOT, stdout=out,
                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    log(f"supervisor exited with code {code}")
    watchdog.terminate()
    log("chain finished")


if __name__ == "__main__":
    main()
