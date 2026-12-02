"""Official test + fresh-layout dev check of one model on PC2, driven from this PC (no GPU needed here).

  python remote_eval.py --tag m7               (--fetch-only: the PC2 run is going; just collect it)

runs/<tag>/expert.safetensors and meta.json (the weights to test) are copied to PC2 (SHA-256 checked); a partial
runs/<tag>-eval/episodes.jsonl from an interrupted test is carried over, because official_protocol.py resumes by
episode key. PC2 then runs, in its signed-in desktop session (launch.ps1, MuJoCo needs it), the official 2,000-episode
test and the dev check, each rerun up to 4 times until complete. This script waits, copies the results back and
writes runs/<tag>-report.md (suite_queue.report) and runs/dev-<tag>/. Progress goes to remote-eval-<tag>.log and
remote-eval-<tag>.json, which watchdog.py reads. Created 2026-10-23 after PC1 ran out of memory during a test.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import dev_check
import pc2_coordinator as pc2
from suite_queue import report, sha256

ROOT = Path(__file__).resolve().parent
SUITES = "libero_spatial_swap libero_object_swap libero_goal_swap libero_10_swap"
PY = r".venv-policy\Scripts\python.exe -u"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--fetch-only", action="store_true",
                   help="the PC2 run was already started (this collector was stopped): only wait for it and copy the results back")
    a = p.parse_args()
    tag, task = a.tag, f"eval-{a.tag}"
    log_path, state_path = ROOT / f"remote-eval-{tag}.log", ROOT / f"remote-eval-{tag}.json"

    def log(msg, **state):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        state_path.write_text(json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "message": msg, **state}))

    def scp(src, dst):
        subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", src, dst], check=True, timeout=3600,
                       stdin=subprocess.DEVNULL)

    def remote_lines(rel):
        try:
            return int(pc2.remote(f"if (Test-Path '{pc2.R2}\\{Path(rel)}') {{ (Get-Content '{pc2.R2}\\{Path(rel)}' | "
                                  "Measure-Object -Line).Lines } else { 0 }") or 0)
        except Exception:
            return -1

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if not a.fetch_only:
        pc2.remote(f"New-Item -ItemType Directory -Force '{pc2.R2}\\runs\\{tag}', '{pc2.R2}\\runs\\{tag}-eval' | Out-Null", check=True)
        weights = ROOT / f"runs/{tag}/expert.safetensors"
        there = pc2.remote(f"if (Test-Path '{pc2.R2}\\runs\\{tag}\\expert.safetensors') "
                           f"{{ (Get-FileHash '{pc2.R2}\\runs\\{tag}\\expert.safetensors' -Algorithm SHA256).Hash }}").lower()
        if there != sha256(weights):
            scp(str(weights), f"pc2:{pc2.R2_SCP}/runs/{tag}/expert.safetensors")
            there = pc2.remote(f"(Get-FileHash '{pc2.R2}\\runs\\{tag}\\expert.safetensors' -Algorithm SHA256).Hash").lower()
            if there != sha256(weights):
                log("weights differ on PC2 after the copy; stopping")
                sys.exit(1)
        scp(str(ROOT / f"runs/{tag}/meta.json"), f"pc2:{pc2.R2_SCP}/runs/{tag}/meta.json")
        local = ROOT / f"runs/{tag}-eval/episodes.jsonl"
        if local.exists() and len(local.read_text().splitlines()) > remote_lines(f"runs/{tag}-eval/episodes.jsonl"):
            scp(str(local), f"pc2:{pc2.R2_SCP}/runs/{tag}-eval/episodes.jsonl")
            log(f"carried {len(local.read_text().splitlines())} finished episodes over to PC2")
        cmd = ROOT / f"eval_{tag}_pc2.cmd"
        cmd.write_bytes(("\r\n".join([
            "@echo off",
            f"rem PC2: official test then dev check of {tag} (remote_eval.py); each step reruns until complete, at most 4 times.",
            r"cd /d C:/Users/<pc2-user>\lewm\robot-benchmarks",
            f"for /L %%i in (1,1,4) do if not exist runs\\{tag}-eval\\completion.json {PY} suite_queue.py --eval-worker "
            f"--pc2-suites {SUITES} --port 8767 --output runs/{tag} >> {tag}-eval-worker-pc2.log 2>&1",
            f"for /L %%i in (1,1,4) do if not exist runs\\dev-{tag}\\summary.md {PY} dev_check.py --tag {tag} "
            f"--weights runs/{tag}/expert.safetensors >> dev-{tag}-pc2.log 2>&1",
        ]) + "\r\n").encode("ascii"))
        scp(str(cmd), f"pc2:{pc2.R2_SCP}/{cmd.name}")
        while True:  # launch.ps1 tasks only run while someone is signed in on PC2
            try:
                if pc2.remote("(Get-Process explorer -ErrorAction SilentlyContinue | Measure-Object).Count") not in ("", "0"):
                    pc2.launch(task, cmd.name)
                    time.sleep(60)
                    if pc2.task_state(task) == "Running":
                        break
                    log(f"lewm-{task} did not start; retrying in 5 minutes", stage="starting")
                else:
                    log("waiting for someone to sign in on PC2", stage="waiting for sign-in")
            except Exception as exc:
                log(f"ssh failed while starting ({exc!r}); retrying", stage="starting")
            time.sleep(300)
    log("PC2 running the official test", stage="official", done=remote_lines(f"runs/{tag}-eval/episodes.jsonl"), of=2000)
    misses = 0
    while True:
        try:
            if pc2.remote_exists(f"runs\\dev-{tag}\\summary.md"):
                break
            state = pc2.task_state(task)
        except Exception as exc:
            log(f"ssh check failed ({exc!r})", stage="checking")
            time.sleep(300)
            continue
        misses = 0 if state == "Running" else misses + 1
        if misses >= 3:
            log(f"PC2 task lewm-{task} is {state} and the dev check never finished; stopping", stage="failed")
            sys.exit(1)
        n = remote_lines(f"runs/{tag}-eval/episodes.jsonl")
        stage = "dev check" if pc2.remote_exists(f"runs\\{tag}-eval\\completion.json") else "official"
        log(f"PC2 {stage}: {n}/2000 official episodes", stage=stage, done=n, of=2000)
        time.sleep(300)
    for name in ("episodes.jsonl", "protocol.json", "status.json", "completion.json"):
        (ROOT / f"runs/{tag}-eval").mkdir(parents=True, exist_ok=True)
        scp(f"pc2:{pc2.R2_SCP}/runs/{tag}-eval/{name}", str(ROOT / f"runs/{tag}-eval/{name}"))
    meta = json.loads((ROOT / f"runs/{tag}/meta.json").read_text())
    report(tag, [r.replace("\\", "/") for r in meta["args"]["runs"]], meta)
    for suite, t in dev_check.TASKS:
        (ROOT / f"runs/dev-{tag}/{suite}-{t}").mkdir(parents=True, exist_ok=True)
        scp(f"pc2:{pc2.R2_SCP}/runs/dev-{tag}/{suite}-{t}/episodes.jsonl", str(ROOT / f"runs/dev-{tag}/{suite}-{t}/episodes.jsonl"))
    scp(f"pc2:{pc2.R2_SCP}/runs/dev-{tag}/summary.md", str(ROOT / f"runs/dev-{tag}/summary.md"))
    official = sum(json.loads(l)["success"] for l in (ROOT / f"runs/{tag}-eval/episodes.jsonl").read_text().splitlines())
    devscore = sum(dev_check.first_tries(tag).values())
    log(f"finished: official {official}/2000, dev {devscore}/304; runs/{tag}-report.md", stage="finished",
        official=official, dev=devscore)


if __name__ == "__main__":
    main()
