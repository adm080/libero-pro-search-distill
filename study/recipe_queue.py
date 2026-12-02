"""Drives and collects the PC2 recipe-fix chain from this PC, using no GPU, so round 3 of the search can run here:
  1. waits for PC2's training (train_recipe_pc2.cmd, S4U task lewm-train-recipe-s4u: it needs no desktop);
  2. copies back PC2's fresh-layout dev checks of both weight sets (EMA and raw) and writes
     runs/dev-recipe-comparison.md against round 2 (dev check run on this PC);
  3. starts PC2's official test of the EMA weights (eval_official_pc2.cmd via launch.ps1, task lewm-eval-official)
     unless it is running or done, as soon as <pc2-user> is signed in on PC2 (MuJoCo renders through GLFW, which needs
     the desktop session); until then it re-checks every 5 minutes;
  4. waits for it (runs/ft-pro-position-r2-recipe-ema-eval/completion.json), copies back the training run
     (weights SHA-256 checked) and the evaluation, and writes runs/ft-pro-position-r2-recipe-ema-report.md with
     suite_queue.report (paired with the plain run).
A PC2 task gone for 3 checks in a row without its output = failure, stop. Keeps the PC awake. Log: recipe-queue.log.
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
RUN = "runs/ft-pro-position-r2-recipe"
TAG = "ft-pro-position-r2-recipe-ema"
EVAL_TASK = "eval-official"  # eval_official_pc2.cmd; the first chain (eval_recipe_pc2.cmd) lost its official test


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "recipe-queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def fetch(rel, check_hash=False):
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/{rel}", str(ROOT / rel)],
                   check=True, timeout=3600, stdin=subprocess.DEVNULL)
    if check_hash:
        there = pc2.remote(f"(Get-FileHash '{pc2.R2}\\{Path(rel)}' -Algorithm SHA256).Hash").lower()
        if sha256(ROOT / rel) != there:
            raise RuntimeError(f"{rel} differs after the copy")


def wait_for(rel, what, task):
    misses = 0
    while True:
        try:
            if pc2.remote_exists(str(Path(rel))):
                return True
            state = pc2.task_state(task)
        except Exception as exc:  # a dropped or hung ssh call is not a PC2 failure; ask again later
            log(f"ssh check failed ({exc!r}); retrying in 5 minutes")
            time.sleep(300)
            continue
        misses = 0 if state == "Running" else misses + 1
        if misses >= 3:
            log(f"PC2 task lewm-{task} is {state} and {what} never appeared; stopping (logs on PC2)")
            return False
        time.sleep(300)


def desktop_signed_in():
    return pc2.remote("(Get-Process explorer -ErrorAction SilentlyContinue | Measure-Object).Count") not in ("", "0")


def start_eval():
    """launch.ps1 registers an Interactive task; it only runs while <pc2-user> has a desktop session."""
    if pc2.task_state(EVAL_TASK) == "Running":
        log("PC2 official test already running")
        return
    warned = False
    while True:
        if desktop_signed_in():
            pc2.launch(EVAL_TASK, "eval_official_pc2.cmd")
            time.sleep(60)
            if pc2.task_state(EVAL_TASK) == "Running":
                log("PC2 official test of the EMA weights started")
                return
            log("PC2 official-test task did not start; retrying in 5 minutes")
        elif not warned:
            log("training done; waiting for someone to sign in on PC2 (the official test needs its desktop session)")
            warned = True
        time.sleep(300)


def collect_dev():
    """PC2's fresh-layout dev checks of both weight sets (they ran before the official test, 2026-10-22)."""
    if not pc2.remote_exists("runs\\dev-r2-recipe\\summary.md"):
        log("PC2 dev checks not found; skipped")
        return
    for tag in ("r2-recipe-ema", "r2-recipe"):
        for suite, task in dev_check.TASKS:
            fetch(f"runs/dev-{tag}/{suite}-{task}/episodes.jsonl")
        fetch(f"runs/dev-{tag}/summary.md")
    totals = {t: sum(dev_check.first_tries(t).values()) for t in ("plain", "r2", "r2-recipe", "r2-recipe-ema")}
    text = [dev_check.compare("r2", "r2-recipe-ema"), "", dev_check.compare("r2", "r2-recipe"), "",
            dev_check.compare("plain", "r2"), "", f"Dev totals: {json.dumps(totals)}", "",
            "Round 2 and plain ran on this PC, the recipe weights on PC2 (same code and layouts; the two CPUs "
            "differ at the 1e-11 level, which can flip a chaotic episode)."]
    (ROOT / "runs/dev-recipe-comparison.md").write_text("\n".join(text), encoding="utf-8")
    log(f"dev checks collected: {totals}; runs/dev-recipe-comparison.md")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log("waiting for PC2's recipe training")
    if not wait_for(f"{RUN}/completion.json", "the training's completion.json", "train-recipe-s4u"):
        sys.exit(1)
    log("PC2 training finished")
    collect_dev()
    if not pc2.remote_exists(f"runs\\{TAG}-eval\\completion.json"):
        start_eval()
        if not wait_for(f"runs/{TAG}-eval/completion.json", "the official test's completion.json", EVAL_TASK):
            sys.exit(1)
    for name in ("expert.safetensors", "ema-expert.safetensors"):
        fetch(f"{RUN}/{name}", check_hash=True)
    for name in ("meta.json", "train_log.jsonl", "expert.json", "completion.json"):
        fetch(f"{RUN}/{name}")
    (ROOT / f"runs/{TAG}").mkdir(exist_ok=True)
    shutil.copyfile(ROOT / RUN / "ema-expert.safetensors", ROOT / f"runs/{TAG}/expert.safetensors")
    shutil.copyfile(ROOT / RUN / "meta.json", ROOT / f"runs/{TAG}/meta.json")
    for name in ("episodes.jsonl", "protocol.json", "status.json", "completion.json"):
        fetch(f"runs/{TAG}-eval/{name}")
    meta = json.loads((ROOT / RUN / "meta.json").read_text())
    train_runs = [r.replace("\\", "/") for r in meta["args"]["runs"]]
    report(TAG, train_runs, meta)
    log(f"official test collected; report runs/{TAG}-report.md")


if __name__ == "__main__":
    main()
