"""Sorted-data experiments on PC2 (user-directed 2026-10-22), driven from this PC without its GPU.

For each variant, in order: train on PC2 with the recipe-fix settings (rounds 1-2 successes, flagged episodes
excluded, a frame every 3 steps, 6,000 steps, augmentation, EMA, chunk weighting, sqrt task balance) with the
sample weights of runs/data-weights/<variant>.json (sort_data.py), then the fresh-layout dev check of its EMA
weights on PC2. Variants:
  curated      - lucky successes dropped; a failed grasp's approach and the failed grasp, and bump moments,
                 weighted 0.25; the recovery after a miss kept at full weight; slower duplicates down to 0.5x;
  clean-first  - per layout only the clean successes, or the least messy one (no recovery examples).
The unsorted reference is the recipe-fix model (runs/ft-pro-position-r2-recipe): same data and settings,
711/2000 official, dev 209/304 on PC2. Training runs as an S4U task (no desktop needed); the dev check and the
official test run through launch.ps1 in the signed-in desktop session (MuJoCo/GLFW), retrying every 5 minutes
until someone is signed in. After both variants: dev results copied back, runs/dev-sorted-comparison.md, and
the official 2,000-episode test on PC2 of the variant with the best dev total if it beats 209
(runs/ft-sorted-<variant>-ema-report.md). Keeps this PC awake. Log: sorted-queue.log.
"""
import ctypes
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import dev_check
import pc2_coordinator as pc2
from suite_queue import report, sha256

ROOT = Path(__file__).resolve().parent
VARIANTS = ["curated", "clean-first"]
REFERENCE_DEV = 209  # recipe-fix EMA weights on PC2
SUITES = "libero_spatial_swap libero_object_swap libero_goal_swap libero_10_swap"
PY = r".venv-policy\Scripts\python.exe -u"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "sorted-queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_cmd(name, lines):
    path = ROOT / name
    path.write_bytes(("\r\n".join(["@echo off", r"cd /d C:/Users/<pc2-user>\lewm\robot-benchmarks", *lines]) + "\r\n").encode("ascii"))
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", str(path), f"pc2:{pc2.R2_SCP}/{name}"], check=True,
                   timeout=600, stdin=subprocess.DEVNULL)


def start_s4u(task, cmd):
    """GPU-only job on PC2 that needs no desktop session."""
    pc2.remote("$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name; "
               f"$a = New-ScheduledTaskAction -Execute 'C:\\Windows\\System32\\cmd.exe' -Argument '/d /c {cmd}' "
               f"-WorkingDirectory '{pc2.R2}'; "
               "$p = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited; "
               "$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
               "-ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew; "
               f"Register-ScheduledTask -TaskName lewm-{task} -Action $a -Principal $p -Settings $s -Force | Out-Null; "
               f"Start-ScheduledTask lewm-{task}", check=True)


def start_desktop(task, cmd):
    """MuJoCo job on PC2: launch.ps1 (Interactive) only runs while <pc2-user> is signed in."""
    warned = False
    while True:
        try:
            signed_in = pc2.remote("(Get-Process explorer -ErrorAction SilentlyContinue | Measure-Object).Count") not in ("", "0")
            if signed_in:
                pc2.launch(task, cmd)
                time.sleep(60)
                if pc2.task_state(task) == "Running":
                    return
                log(f"lewm-{task} did not start; retrying in 5 minutes")
            elif not warned:
                log(f"waiting for someone to sign in on PC2 to run lewm-{task}")
                warned = True
        except Exception as exc:
            log(f"ssh failed while starting lewm-{task} ({exc!r}); retrying")
        time.sleep(300)


def wait_for(rel, task):
    misses = 0
    while True:
        try:
            if pc2.remote_exists(str(Path(rel))):
                return True
            state = pc2.task_state(task)
        except Exception as exc:
            log(f"ssh check failed ({exc!r}); retrying in 5 minutes")
            time.sleep(300)
            continue
        misses = 0 if state == "Running" else misses + 1
        if misses >= 3:
            log(f"PC2 task lewm-{task} is {state} and {rel} never appeared; stopping")
            return False
        time.sleep(300)


def fetch(rel, check_hash=False):
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/{rel}", str(ROOT / rel)],
                   check=True, timeout=3600, stdin=subprocess.DEVNULL)
    if check_hash:
        there = pc2.remote(f"(Get-FileHash '{pc2.R2}\\{Path(rel)}' -Algorithm SHA256).Hash").lower()
        if sha256(ROOT / rel) != there:
            raise RuntimeError(f"{rel} differs after the copy")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    runs = " ".join(json.loads((ROOT / "runs/ft-pro-position-r2-recipe/meta.json").read_text())["args"]["runs"])
    for v in VARIANTS:
        out = f"runs/ft-sorted-{v}"
        if not pc2.remote_exists(str(Path(out) / "completion.json")):
            write_cmd(f"train_sorted_{v}_pc2.cmd", [
                f"{PY} finetune_expert.py --mode full-expert --runs {runs} --exclude runs/ejection-audit/flagged.txt "
                f"--weights runs/data-weights/{v}.json --frame-stride 3 --lr 2.5e-05 --warmup 200 --steps 6000 "
                f"--log-every 50 --eval-every 500 --augment --ema 0.999 --tail-weight 0.1 --task-balance sqrt "
                f"--output {out} > ft-sorted-{v}.log 2>&1"])
            start_s4u(f"train-sorted-{v}", f"train_sorted_{v}_pc2.cmd")
            log(f"PC2 training variant {v}")
            if not wait_for(f"{out}/completion.json", f"train-sorted-{v}"):
                sys.exit(1)
            log(f"PC2 finished training {v}")
        if not pc2.remote_exists(f"runs\\dev-sorted-{v}-ema\\summary.md"):
            write_cmd(f"dev_sorted_{v}_pc2.cmd", [
                f"{PY} dev_check.py --tag sorted-{v}-ema --weights {out}/ema-expert.safetensors > dev-sorted-{v}.log 2>&1"])
            start_desktop(f"dev-sorted-{v}", f"dev_sorted_{v}_pc2.cmd")
            log(f"PC2 dev check of {v} started")
            if not wait_for(f"runs/dev-sorted-{v}-ema/summary.md", f"dev-sorted-{v}"):
                sys.exit(1)
        for suite, task in dev_check.TASKS:
            fetch(f"runs/dev-sorted-{v}-ema/{suite}-{task}/episodes.jsonl")
        fetch(f"runs/dev-sorted-{v}-ema/summary.md")
        log(f"dev check of {v}: {sum(dev_check.first_tries(f'sorted-{v}-ema').values())}/304")
    totals = {t: sum(dev_check.first_tries(t).values()) for t in
              ["r2", "r2-recipe-ema", *[f"sorted-{v}-ema" for v in VARIANTS]]}
    text = [dev_check.compare("r2-recipe-ema", f"sorted-{v}-ema") + "\n" for v in VARIANTS]
    text.append(f"Dev totals: {json.dumps(totals)} (unsorted recipe-fix reference: {REFERENCE_DEV}, all on PC2 except r2)")
    (ROOT / "runs/dev-sorted-comparison.md").write_text("\n".join(text), encoding="utf-8")
    log(f"dev totals {totals}; runs/dev-sorted-comparison.md")
    best = max(VARIANTS, key=lambda v: totals[f"sorted-{v}-ema"])
    if totals[f"sorted-{best}-ema"] <= REFERENCE_DEV:
        log("no sorted variant beats the unsorted recipe on the dev check; official test skipped")
        return
    tag = f"ft-sorted-{best}-ema"
    if not pc2.remote_exists(f"runs\\{tag}-eval\\completion.json"):
        # A simulator worker died once 15 minutes in (EOFError, 2026-10-23 04:33); official_protocol.py resumes
        # by episode key, so the worker is simply rerun until the test completes (at most 4 attempts).
        write_cmd(f"eval_sorted_pc2.cmd", [
            f"if not exist runs\\{tag} mkdir runs\\{tag}",
            f"copy /y runs\\ft-sorted-{best}\\ema-expert.safetensors runs\\{tag}\\expert.safetensors > nul",
            f"copy /y runs\\ft-sorted-{best}\\meta.json runs\\{tag}\\meta.json > nul",
            f"for /L %%i in (1,1,4) do if not exist runs\\{tag}-eval\\completion.json "
            f"{PY} suite_queue.py --eval-worker --pc2-suites {SUITES} --port 8767 --output runs/{tag} "
            f">> sorted-{best}-eval-worker-pc2.log 2>&1"])
        start_desktop("eval-sorted", "eval_sorted_pc2.cmd")
        log(f"PC2 official test of {best} started")
        if not wait_for(f"runs/{tag}-eval/completion.json", "eval-sorted"):
            sys.exit(1)
    for name in ("expert.safetensors", "ema-expert.safetensors"):
        fetch(f"runs/ft-sorted-{best}/{name}", check_hash=True)
    for name in ("meta.json", "train_log.jsonl", "expert.json", "completion.json"):
        fetch(f"runs/ft-sorted-{best}/{name}")
    (ROOT / f"runs/{tag}").mkdir(exist_ok=True)
    shutil.copyfile(ROOT / f"runs/ft-sorted-{best}/ema-expert.safetensors", ROOT / f"runs/{tag}/expert.safetensors")
    shutil.copyfile(ROOT / f"runs/ft-sorted-{best}/meta.json", ROOT / f"runs/{tag}/meta.json")
    for name in ("episodes.jsonl", "protocol.json", "status.json", "completion.json"):
        fetch(f"runs/{tag}-eval/{name}")
    meta = json.loads((ROOT / f"runs/{tag}/meta.json").read_text())
    report(tag, [r.replace("\\", "/") for r in meta["args"]["runs"]], meta)
    log(f"official test of {best} collected; report runs/{tag}-report.md")


if __name__ == "__main__":
    main()
