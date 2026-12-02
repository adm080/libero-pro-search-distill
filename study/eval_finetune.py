"""Experiment 1b evaluation: the weight-updated pi0.5 (no steering) vs plain pi0.5, paired.

Waits for finetune_expert.py to finish, serves the merged adapter, and runs the
published protocol (official_protocol.py: 5 actions per replan, server-seeded noise,
filename instruction) on:
  - the target task, all 50 official starting scenes (0-26 trained on, 27-29 held out
    from training, 30-49 never seen by search or training);
  - forgetting checks: neighbouring Position tasks 0 and 2, and the original
    (unperturbed) LIBERO task, scenes 0-9.
Plain pi0.5 outcomes on the Position tasks come from runs/pro-position-official, which
used the same seeds; the original task's baseline is run here with the plain weights.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
POLICY_PY = ROOT / ".venv-policy/Scripts/python.exe"
SIM_PY = ROOT / ".venv-sim/Scripts/python.exe"


def wait_ready(port, proc, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError("policy server exited")
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=5)).get("status") == "ready":
                return
        except Exception:
            time.sleep(5)
    raise TimeoutError("policy server not ready")


def serve(port, adapter, log):
    cmd = [str(POLICY_PY), "-u", "serve_policy_official.py", "--port", str(port)]
    if adapter:
        cmd += ["--adapter", str(adapter)]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(ROOT / log, "a"), stderr=subprocess.STDOUT)
    wait_ready(port, proc)
    return proc


def protocol(output, suite, tasks, episodes, port):
    cmd = [str(SIM_PY), "-u", "official_protocol.py", "--suites", suite, "--task-ids", *map(str, tasks),
           "--episodes", *map(str, episodes), "--replan", "5", "--port", str(port), "--output", output]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=open(ROOT / (Path(output).name + ".log"), "a"),
                   stderr=subprocess.STDOUT)
    return [json.loads(l) for l in (ROOT / output / "episodes.jsonl").read_text().splitlines()]


def rate(rows):
    return f"{sum(r['success'] for r in rows)}/{len(rows)} ({100 * sum(r['success'] for r in rows) / max(len(rows), 1):.0f}%)"


def main(args):
    ft = ROOT / args.finetune
    while not (ft / "completion.json").exists():
        time.sleep(30)
    time.sleep(90)  # let the training process exit and release its ~20 GB of RAM and the GPU
    meta = json.loads((ft / "meta.json").read_text())
    adapter = ft / "adapter.safetensors" if (ft / "adapter.safetensors").exists() else ft / "expert.safetensors"
    tag = ft.name
    server = serve(args.port, adapter, f"policy-server-{tag}.log")
    try:
        target = protocol(f"runs/{tag}-eval-target", "libero_spatial_swap", [args.task], list(range(50)), args.port)
        neigh = protocol(f"runs/{tag}-eval-neighbours", "libero_spatial_swap", args.neighbours, list(range(10)), args.port)
        orig = protocol(f"runs/{tag}-eval-original", "libero_spatial", [args.original_task], list(range(10)), args.port)
    finally:
        server.terminate()
        server.wait(timeout=60)
    time.sleep(10)
    server = serve(args.port, None, f"policy-server-{tag}-base.log")
    try:
        orig_base = protocol(f"runs/{tag}-eval-original-base", "libero_spatial", [args.original_task], list(range(10)), args.port)
    finally:
        server.terminate()
        server.wait(timeout=60)

    base = {(r["suite"], r["task_id"], r["episode"]): r for r in
            (json.loads(l) for l in (ROOT / "runs/pro-position-official/episodes.jsonl").read_text().splitlines())}
    trained = set(meta["scenes"]) - set(meta["val_scenes"])

    def paired(rows):
        pairs = [(base[(r["suite"], r["task_id"], r["episode"])]["success"], r["success"]) for r in rows]
        return (f"{sum(b for b, _ in pairs)}/{len(pairs)}", f"{sum(f for _, f in pairs)}/{len(pairs)}",
                sum(1 for b, f in pairs if f and not b), sum(1 for b, f in pairs if b and not f))

    groups = [("Scenes trained on", [r for r in target if r["episode"] in trained]),
              ("Search scenes held out from training (27-29)", [r for r in target if r["episode"] in set(meta["val_scenes"])]),
              ("Search scenes with no success found (not trained on)",
               [r for r in target if r["episode"] < 30 and r["episode"] not in set(meta["scenes"])]),
              ("**Never-seen official scenes 30-49**", [r for r in target if r["episode"] >= 30]),
              ("All 50 official scenes", target)]
    lines = [f"# Experiment 1b: weight-updated pi0.5 on {target[0]['task']}", "",
             f"Weights `{adapter.relative_to(ROOT)}` ({'LoRA on' if adapter.name.startswith('adapter') else 'full training of'} the action expert, trained on {meta['train_episodes']} "
             f"DYCORS-found successful episodes from scenes {sorted(trained)}). Published protocol, same seeds as the "
             "plain-pi0.5 official run; no steering at test time.", "",
             "| Scenes | Plain pi0.5 | Updated pi0.5 | Rescued | Broken |", "|---|---:|---:|---:|---:|"]
    for name, rows in groups:
        if rows:
            b, f, resc, reg = paired(rows)
            lines.append(f"| {name} | {b} | {f} | {resc} | {reg} |")
    lines += ["", "## Forgetting checks", "", "| Check | Plain pi0.5 | Updated pi0.5 |", "|---|---:|---:|"]
    for t in args.neighbours:
        rows = [r for r in neigh if r["task_id"] == t]
        b, f, _, _ = paired(rows)
        lines.append(f"| Position task {t} ({rows[0]['task'][:50]}), scenes 0-9 | {b} | {f} |")
    lines.append(f"| Original unperturbed task (libero_spatial {args.original_task}), scenes 0-9 | {rate(orig_base)} | {rate(orig)} |")
    (ROOT / f"runs/{tag}-eval-report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--finetune", default="runs/ft-spatial1-lora")
    p.add_argument("--task", type=int, default=1)
    p.add_argument("--neighbours", type=int, nargs="+", default=[0, 2])
    p.add_argument("--original-task", type=int, default=1)
    p.add_argument("--port", type=int, default=8767)
    main(p.parse_args())
