"""Experiment 2, morning queue: train on all per-scene DYCORS successes, then test generalization.

Waits for the night run (plans/fresh-plan.json, via its chain_after.py process) to exit, then:
  1. trains finetune_expert.py on every success set: official scenes 0-29 (three noise
     sequences) plus the night's fresh training layouts (ids 1000-1299), frame stride 4;
  2. eval_finetune.py: all 50 official scenes (30-49 never seen) and the forgetting checks;
  3. one try on each of the 100 fresh test layouts (ids 1300-1399, never searched) with the
     updated weights, paired with the night's plain-model try on the same layouts (same
     per-scene noise), and writes runs/<output>-fresh-test-report.md.
Keeps the PC awake and stops at the first failed step.
"""
import argparse
import ctypes
from math import comb
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
RUNS = ["runs/scene-dycors-spatial1", "runs/scene-dycors-spatial1-s8", "runs/scene-dycors-spatial1-s9",
        "runs/scene-dycors-spatial1-fresh"]
SCENE_FILE = "scenes/libero_spatial_swap-1-fresh.npz"
PLAIN_TEST = "runs/scene-plain-spatial1-fresh-test"


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def wait_pid(pid):
    handle = ctypes.windll.kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if handle:
        ctypes.windll.kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
        ctypes.windll.kernel32.CloseHandle(handle)


def run(py, args, logfile):
    log("run " + " ".join(args)[:300])
    with open(ROOT / logfile, "a") as out:
        code = subprocess.run([py, "-u", *args], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
    if code:
        log(f"FAILED (exit {code}); see {logfile}")
        sys.exit(code)


def serve(weights, port, logfile):
    proc = subprocess.Popen([POLICY_PY, "-u", "serve_policy_official.py", "--port", str(port), "--adapter", weights],
                            cwd=ROOT, stdout=open(ROOT / logfile, "a"), stderr=subprocess.STDOUT)
    for _ in range(240):
        if proc.poll() is not None:
            break
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5)).get("status") == "ready":
                return proc
        except Exception:
            time.sleep(5)
    proc.terminate()
    log(f"FAILED: policy server with {weights} did not start; see {logfile}")
    sys.exit(1)


def sign_p(rescued, broken):
    n, k = rescued + broken, max(rescued, broken)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def fresh_report(out_dir, tag):
    def first(path):
        rows = [json.loads(l) for l in (ROOT / path / "episodes.jsonl").read_text().splitlines()]
        return {r["scene"]: r["success"] for r in rows if r["attempt"] == 0}
    plain, updated = first(PLAIN_TEST), first(out_dir)
    scenes = sorted(set(plain) & set(updated))
    rescued = sum(1 for s in scenes if updated[s] and not plain[s])
    broken = sum(1 for s in scenes if plain[s] and not updated[s])
    lines = [f"# Experiment 2: fresh test layouts ({tag})", "",
             "One try per layout, ids 1300-1399: drawn by the task's own placement sampler, never searched or "
             "trained on. Plain and updated pi0.5 use the same per-scene noise (scene_dycors.py identity try).", "",
             "| Layouts | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |", "|---:|---:|---:|---:|---:|---:|",
             f"| {len(scenes)} | {sum(plain[s] for s in scenes)} | {sum(updated[s] for s in scenes)} | {rescued} | "
             f"{broken} | {sign_p(rescued, broken):.3f} |"]
    (ROOT / f"runs/{tag}-fresh-test-report.md").write_text("\n".join(lines), encoding="utf-8")
    log(" ".join(lines[-1].split()))


def main(a):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if a.wait_pid:
        log(f"waiting for pid {a.wait_pid}")
        wait_pid(a.wait_pid)
        time.sleep(60)
    tag = Path(a.output).name
    train = ["finetune_expert.py", "--mode", a.mode, "--runs", *RUNS, "--frame-stride", str(a.frame_stride),
             "--lr", str(a.lr), "--warmup", str(a.warmup), "--steps", str(a.steps), "--log-every", "50",
             "--eval-every", "500", "--output", a.output]
    if a.mode == "lora":
        train += ["--targets", "all-expert", "--rank", "64", "--alpha", "64"]
    run(POLICY_PY, train, f"{tag}.log")
    log("training done")
    run(POLICY_PY, ["eval_finetune.py", "--finetune", a.output, "--port", str(a.port)], f"eval-{tag}.log")
    log(f"official-scene evaluation done: runs/{tag}-eval-report.md")
    time.sleep(30)
    ft = ROOT / a.output
    weights = ft / "adapter.safetensors" if (ft / "adapter.safetensors").exists() else ft / "expert.safetensors"
    server = serve(str(weights), a.port, f"policy-server-{tag}-fresh.log")
    out_dir = f"runs/{tag}-fresh-test"
    try:
        run(SIM_PY, ["scene_dycors.py", "--suite", "libero_spatial_swap", "--task", "1", "--scene-file", SCENE_FILE,
                     "--scenes", *[str(1300 + k) for k in range(100)], "--budget", "1", "--target", "1",
                     "--replan", "5", "--seed", "7", "--port", str(a.port), "--output", out_dir], f"{tag}-fresh-test.log")
    finally:
        server.terminate()
        server.wait(timeout=60)
    fresh_report(out_dir, tag)
    log("experiment 2 queue finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait-pid", type=int, default=0)
    p.add_argument("--mode", choices=["lora", "full-expert"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--frame-stride", type=int, default=4)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--output", default="runs/ft-spatial1-exp2")
    main(p.parse_args())
