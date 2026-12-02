"""Train one registry model on this PC, then test it (see MODELS.md for the IDs).

  1. finetune_expert.py into runs/<id>-train (skipped if it already completed);
  2. runs/<id>/ gets the weights to test (the EMA copy with --test ema) and meta.json;
  3. the official 2,000-episode test with suite_queue.py --skip-train --output runs/<id>, rerun until
     runs/<id>-eval/completion.json exists (official_protocol.py resumes by episode key; at most 4 attempts),
     report runs/<id>-report.md;
  4. the fresh-layout dev check, runs/dev-<id>.
Every argument after -- goes to finetune_expert.py unchanged. Keeps the PC awake. Log: <id>-queue.log.

  python train_eval_queue.py --id m7 --test ema -- --mode full-expert --runs ... --init-expert ...
"""
import argparse
import ctypes
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True)
    p.add_argument("--test", choices=["ema", "raw"], default="ema")
    a, train_args = p.parse_known_args()
    train_args = [x for x in train_args if x != "--"]
    log_path = ROOT / f"{a.id}-queue.log"

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def run(args, logfile):
        log("run " + " ".join(args)[:240])
        with open(ROOT / logfile, "a") as f:
            return subprocess.run([POLICY_PY, "-u", *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL).returncode

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    train, test = ROOT / f"runs/{a.id}-train", ROOT / f"runs/{a.id}"
    if not (train / "completion.json").exists():
        if run(["finetune_expert.py", *train_args, "--output", f"runs/{a.id}-train"], f"{a.id}-train.log"):
            log(f"training failed; see {a.id}-train.log")
            sys.exit(1)
        log("training finished")
    test.mkdir(exist_ok=True)
    shutil.copyfile(train / ("ema-expert.safetensors" if a.test == "ema" else "expert.safetensors"), test / "expert.safetensors")
    shutil.copyfile(train / "meta.json", test / "meta.json")
    for attempt in range(1, 5):
        if (ROOT / f"runs/{a.id}-eval/completion.json").exists():
            break
        code = run(["suite_queue.py", "--skip-train", "--output", f"runs/{a.id}"], f"{a.id}-official.log")
        log(f"official test attempt {attempt} exited {code}")
    if not (ROOT / f"runs/{a.id}-eval/completion.json").exists():
        log("official test did not complete after 4 attempts")
        sys.exit(1)
    if not (ROOT / f"runs/{a.id}-report.md").exists():  # a resumed attempt may stop before the report
        run(["suite_queue.py", "--skip-train", "--output", f"runs/{a.id}"], f"{a.id}-official.log")
    log(f"official test done; runs/{a.id}-report.md")
    if run(["dev_check.py", "--tag", a.id, "--weights", f"runs/{a.id}/expert.safetensors"], f"dev-{a.id}.log"):
        log("dev check failed")
        sys.exit(1)
    log(f"dev check done; runs/dev-{a.id}/summary.md")


if __name__ == "__main__":
    main()
