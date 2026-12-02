"""Queue for the full action-expert run (experiment 1b on the option-B success data).

Waits until the GPU is free (the queued LoRA run and its evaluation have finished), then:
  1. a 30-step smoke test of finetune_expert.py --mode full-expert (GPU memory, saving);
  2. a load test of the saved weights in serve_policy_official.py;
  3. the full training run on the three per-scene DYCORS success sets;
  4. eval_finetune.py on the result (same paired protocol as the LoRA runs).
Keeps the PC awake while it runs and stops at the first failed step.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
RUNS = ["runs/scene-dycors-spatial1", "runs/scene-dycors-spatial1-s8", "runs/scene-dycors-spatial1-s9"]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def wait_gpu_free(report, quiet_minutes):
    """Free = the previous evaluation wrote its report, or the GPU sat idle for quiet_minutes."""
    quiet = 0
    while quiet < quiet_minutes:
        if (ROOT / report).exists():
            log(f"found {report}")
            time.sleep(60)
            return
        quiet = quiet + 1 if gpu_used_mib() < 1500 else 0
        time.sleep(60)
    log(f"GPU idle for {quiet_minutes} min")


def run(args, logfile):
    log("run " + " ".join(args))
    with open(ROOT / logfile, "a") as out:
        code = subprocess.run([POLICY_PY, "-u", *args], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    if code:
        log(f"FAILED (exit {code}); see {logfile}")
        sys.exit(code)


def load_test(weights, port):
    proc = subprocess.Popen([POLICY_PY, "-u", "serve_policy_official.py", "--port", str(port), "--adapter", weights],
                            cwd=ROOT, stdout=open(ROOT / "policy-server-full-smoke.log", "a"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                return None
            try:
                meta = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5))
                if meta.get("status") == "ready":
                    return meta
            except Exception:
                time.sleep(5)
        return None
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def main(a):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    wait_gpu_free(a.wait_report, a.quiet_minutes)

    smoke = f"{a.output}-smoke"
    run(["finetune_expert.py", "--mode", "full-expert", "--runs", RUNS[0], "--steps", "30", "--log-every", "5",
         "--eval-every", "1000", "--output", smoke], Path(smoke).name + ".log")
    rows = [json.loads(l) for l in (ROOT / smoke / "train_log.jsonl").read_text().splitlines()]
    meta = json.loads((ROOT / smoke / "meta.json").read_text())
    log(f"smoke ok: {meta['trainable_parameters']:,} trainable, peak {max(r['peak_gib'] for r in rows)} GiB, "
        f"loss {rows[0]['train_loss']:.3f} -> {rows[-1]['train_loss']:.3f}, val {rows[-1].get('val_loss')}")
    time.sleep(30)
    served = load_test(str(ROOT / smoke / "expert.safetensors"), a.port)
    if not served or not served.get("expert_tensors_loaded"):
        log("FAILED: the policy server did not load the expert weights; see policy-server-full-smoke.log")
        sys.exit(1)
    log(f"load test ok: {served['expert_tensors_loaded']} tensors loaded")
    time.sleep(30)

    run(["finetune_expert.py", "--mode", "full-expert", "--runs", *RUNS, "--lr", str(a.lr), "--warmup", str(a.warmup),
         "--steps", str(a.steps), "--log-every", "50", "--eval-every", "500", "--output", a.output],
        Path(a.output).name + ".log")
    log("training done")
    run(["eval_finetune.py", "--finetune", a.output], "eval-" + Path(a.output).name + ".log")
    log(f"evaluation done: runs/{Path(a.output).name}-eval-report.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait-report", default="runs/ft-spatial1-lora-all-b-eval-report.md")
    p.add_argument("--quiet-minutes", type=int, default=10)
    p.add_argument("--output", default="runs/ft-spatial1-full-b")
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--port", type=int, default=8768)
    main(p.parse_args())
