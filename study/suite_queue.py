"""Suite-level search-then-distill, morning queue (LIBERO-PRO Position, 40 tasks).

Waits for the night search (plans/suite-plan.json, run by night_supervisor.py) to exit, then:
  1. trains the full action expert on every success found on fresh layouts
     (runs/suite-*/ and runs/scene-dycors-spatial1-fresh/); no official scene is used;
  2. evaluates the updated pi0.5 with the published protocol on all 40 tasks x 50 official
     scenes (official_protocol.py: 5 actions per replan, filename instruction, seed 7),
     paired episode by episode with the plain run runs/pro-position-official;
  3. one try on spatial task 1's 100 fresh test layouts, paired with the plain stage;
  4. writes runs/<tag>-report.md (per suite and task, rescued/broken, sign tests, the
     published comparison rows).
Keeps the PC awake; stops at the first failed step. --skip-train reuses finished weights.

--pc2-suites S...: step 2 is shared with the second PC (pc2_coordinator.py has the connection
details). The trained expert is copied there (SHA-256 checked) and PC2 evaluates those suites with
this same script in --eval-worker mode, into its own runs/<tag>-eval/; this PC evaluates the rest.
PC2's episodes are then appended here, and a last official_protocol.py pass over all four suites
writes the report: it skips every episode already recorded and runs any PC2 did not finish, so a
PC2 failure only costs time.
"""
import argparse
import collections
import ctypes
from glob import glob
import hashlib
from math import comb
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = str(ROOT / ".venv-policy/Scripts/python.exe")
SIM_PY = str(ROOT / ".venv-sim/Scripts/python.exe")
SUITES = ["libero_spatial_swap", "libero_object_swap", "libero_goal_swap", "libero_10_swap"]
NAMES = {"libero_spatial_swap": "Spatial", "libero_object_swap": "Object", "libero_goal_swap": "Goal", "libero_10_swap": "Long"}
PLAIN = "runs/pro-position-official"
PLAIN_FRESH = "runs/scene-plain-spatial1-fresh-test"
MEMORY_RUN = "runs/pro-position-official-memory"  # stopped early (user request); 20 tasks have all three test arms
# Published LIBERO-PRO Position rows (README; QuoVLA arXiv 2605.24890 Table 1b; SimVLA; PatchWAM arXiv 2609.25961).
PUBLISHED = [("OpenVLA, pi0", [0, 0, 0, 0], 0.0), ("SimVLA", [29, 1, 0, 3], 8.3), ("PatchWAM", [None] * 4, 8.8),
             ("pi0.5 (published)", [20, 17, 38, 8], 20.8), ("QuoVLA (retrained pi0.5)", [40, 26, 57, 21], 36.0)]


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


def episodes(path):
    return {(r["suite"], r["task_id"], r["episode"]): r for r in
            (json.loads(l) for l in (ROOT / path / "episodes.jsonl").read_text().splitlines())}


def training_sets():
    runs = sorted(glob("runs/suite-*/successes", root_dir=ROOT)) + ["runs/scene-dycors-spatial1-fresh/successes"]
    return [str(Path(r).parent).replace("\\", "/") for r in runs if any((ROOT / r).glob("*.npz"))]


def frame_stride(train_runs, ram_gb, minimum):
    """Keep observations every k steps so the training images fit in ram_gb (two 256x256x3 views per kept step)."""
    import numpy as np
    steps = sum(len(np.load(f)["action"]) for run in train_runs for f in (ROOT / run / "successes").glob("*.npz"))
    need = steps * 2 * 256 * 256 * 3 / 2 ** 30
    stride = max(minimum, int(np.ceil(need / ram_gb)))
    log(f"{steps:,} training steps recorded; images need {need:.1f} GiB at stride 1 -> stride {stride}")
    return stride


def report(tag, train_runs, meta):
    plain, upd = episodes(PLAIN), episodes(f"runs/{tag}-eval")
    keys = sorted(k for k in upd if k in plain)
    found = collections.Counter()
    for run in train_runs:
        for f in (ROOT / run / "successes").glob("*.npz"):
            proto = json.loads((ROOT / run / "protocol.json").read_text())
            found[(proto["suite"], proto["task"])] += 1
    lines = [f"# Search-then-distill on LIBERO-PRO Position ({tag})", "",
             f"Full action-expert training ({meta['trainable_parameters']:,} parameters) on {meta['train_episodes']} "
             f"successful episodes that per-scene DYCORS found on fresh layouts drawn by each task's own placement "
             "sampler; no official scene was searched or trained on. Test: the published protocol on all 40 tasks x 50 "
             "official scenes, the same seeds as the plain run; no steering at test time.", "",
             "| Suite | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |", "|---|---:|---:|---:|---:|---:|"]
    per_suite = {}
    for suite in SUITES:
        ks = [k for k in keys if k[0] == suite]
        b, u = sum(plain[k]["success"] for k in ks), sum(upd[k]["success"] for k in ks)
        r = sum(1 for k in ks if upd[k]["success"] and not plain[k]["success"])
        x = sum(1 for k in ks if plain[k]["success"] and not upd[k]["success"])
        per_suite[suite] = (100 * b / max(len(ks), 1), 100 * u / max(len(ks), 1))
        lines.append(f"| {NAMES[suite]} | {b}/{len(ks)} | {u}/{len(ks)} | {r} | {x} | {sign_p(r, x):.4f} |")
    b, u = sum(plain[k]["success"] for k in keys), sum(upd[k]["success"] for k in keys)
    r = sum(1 for k in keys if upd[k]["success"] and not plain[k]["success"])
    x = sum(1 for k in keys if plain[k]["success"] and not upd[k]["success"])
    lines.append(f"| **All 40 tasks** | {b}/{len(keys)} ({100 * b / len(keys):.1f}%) | **{u}/{len(keys)} "
                 f"({100 * u / len(keys):.1f}%)** | {r} | {x} | {sign_p(r, x):.2g} |")
    lines += ["", "## Against published models (Position, success %)", "",
              "| Model | Spatial | Object | Goal | Long | Average |", "|---|---:|---:|---:|---:|---:|"]
    for name, cols, avg in PUBLISHED:
        lines.append(f"| {name} | " + " | ".join("—" if c is None else str(c) for c in cols) + f" | {avg} |")
    lines.append("| pi0.5 official weights, our stack | " + " | ".join(f"{per_suite[s][0]:.1f}" for s in SUITES) +
                 f" | {100 * b / len(keys):.1f} |")
    lines.append("| **pi0.5 + search-then-distill (ours)** | " + " | ".join(f"{per_suite[s][1]:.1f}" for s in SUITES) +
                 f" | **{100 * u / len(keys):.1f}** |")
    lines += ["", "Published models are evaluated zero-shot; ours learned from simulator reward on fresh layouts of the "
              "same tasks (no official scene), so it belongs with reward-trained VLAs.", "",
              "## Per task", "", "| Suite | Task | Plain | Updated | Training successes found |", "|---|---:|---:|---:|---:|"]
    for suite in SUITES:
        for t in range(10):
            ks = [k for k in keys if k[0] == suite and k[1] == t]
            if ks:
                lines.append(f"| {NAMES[suite]} | {t} | {sum(plain[k]['success'] for k in ks)}/{len(ks)} | "
                             f"{sum(upd[k]['success'] for k in ks)}/{len(ks)} | {found[(suite, t)]} |")
    memory_path = ROOT / MEMORY_RUN / "episodes.jsonl"
    if memory_path.exists():
        # Same official weights: the test-time outcome-RBF memory (DYCORS / random adaptation on states 0-19,
        # deployed on states 20-39) against consolidating the searched solutions into the weights.
        arms = collections.defaultdict(dict)
        for row in map(json.loads, memory_path.read_text().splitlines()):
            if row.get("phase") == "test":
                arms[(row["suite"], row["task_id"], row["episode"])][row["method"]] = row["success"]
        ks = [k for k, v in arms.items() if {"base", "dycors-memory", "random-memory"} <= set(v) and k in upd and k in plain]
        if ks:
            def arm(m):
                return sum(arms[k][m] for k in ks)
            r3 = sum(1 for k in ks if upd[k]["success"] and not plain[k]["success"])
            x3 = sum(1 for k in ks if plain[k]["success"] and not upd[k]["success"])
            lines += ["", f"## Old memory vs new algorithm, same weights and episodes ({len(ks)} test episodes, "
                      f"{len({k[:2] for k in ks})} tasks, states 20-39)", "",
                      "| Method | Successes | Change vs its plain run |", "|---|---:|---:|",
                      f"| Plain pi0.5 (memory run) | {arm('base')} | - |",
                      f"| Test-time outcome-RBF memory, DYCORS-chosen x | {arm('dycors-memory')} | "
                      f"{100 * (arm('dycors-memory') - arm('base')) / len(ks):+.1f} pp |",
                      f"| Test-time outcome-RBF memory, random-chosen x | {arm('random-memory')} | "
                      f"{100 * (arm('random-memory') - arm('base')) / len(ks):+.1f} pp |",
                      f"| Plain pi0.5 (official protocol) | {sum(plain[k]['success'] for k in ks)} | - |",
                      f"| **Search-then-distill** | **{sum(upd[k]['success'] for k in ks)}** | "
                      f"**{100 * (sum(upd[k]['success'] for k in ks) - sum(plain[k]['success'] for k in ks)) / len(ks):+.1f} pp** "
                      f"({r3} rescued / {x3} broken, p = {sign_p(r3, x3):.2g}) |"]
    fresh = ROOT / f"runs/{tag}-fresh-test/episodes.jsonl"
    if fresh.exists() and (ROOT / PLAIN_FRESH / "episodes.jsonl").exists():
        def first(path):
            return {r["scene"]: r["success"] for r in map(json.loads, Path(path).read_text().splitlines()) if r["attempt"] == 0}
        pf, uf = first(ROOT / PLAIN_FRESH / "episodes.jsonl"), first(fresh)
        sc = sorted(set(pf) & set(uf))
        r2 = sum(1 for s in sc if uf[s] and not pf[s])
        x2 = sum(1 for s in sc if pf[s] and not uf[s])
        lines += ["", "## Spatial task 1, 100 untouched fresh test layouts (one try each, same per-scene noise)", "",
                  f"Plain {sum(pf[s] for s in sc)}/{len(sc)}, updated {sum(uf[s] for s in sc)}/{len(sc)}; "
                  f"rescued {r2}, broken {x2}, sign test p = {sign_p(r2, x2):.4f}."]
    (ROOT / f"runs/{tag}-report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def official_eval(suites, port, tag):
    run(SIM_PY, ["official_protocol.py", "--suites", *suites, "--episodes", *map(str, range(50)), "--replan", "5",
                 "--seed", "7", "--port", str(port), "--output", f"runs/{tag}-eval"], f"{tag}-eval.log")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def pc2_eval_start(a, tag):
    """Copies the trained expert to PC2 (checked by SHA-256) and starts PC2's share of the evaluation."""
    import pc2_coordinator as pc2
    rel = f"{Path(a.output).as_posix()}/expert.safetensors"
    pc2.remote(f"New-Item -ItemType Directory -Force '{pc2.R2}\\{Path(a.output)}' | Out-Null", check=True)
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", str(ROOT / rel), f"pc2:{pc2.R2_SCP}/{rel}"],
                   check=True, timeout=7200)
    here = sha256(ROOT / rel)
    there = pc2.remote(f"(Get-FileHash '{pc2.R2}\\{Path(rel)}' -Algorithm SHA256).Hash").lower()
    if here != there:
        raise RuntimeError(f"expert weights differ on PC2 ({there[:12]} vs {here[:12]})")
    pc2.launch(f"eval-{tag}", rf".venv-policy\Scripts\python.exe -u suite_queue.py --eval-worker --pc2-suites "
                              rf"{' '.join(a.pc2_suites)} --port {a.port} --output {a.output} > {tag}-eval-pc2.log 2>&1")
    log(f"PC2 evaluating {' '.join(a.pc2_suites)} (expert sha256 {here[:12]})")


def pc2_eval_collect(a, tag):
    """Waits for PC2 while it makes progress, then appends its episodes to runs/<tag>-eval/episodes.jsonl."""
    import pc2_coordinator as pc2
    last, changed = None, time.time()
    while pc2.task_state(f"eval-{tag}") == "Running":
        status = pc2.remote(f"Get-Content -Raw '{pc2.R2}\\runs\\{tag}-eval\\status.json' -ErrorAction SilentlyContinue")
        if status != last:
            last, changed = status, time.time()
        elif time.time() - changed > 900:
            log("PC2 evaluation made no progress for 15 min; stopping it and finishing here")
            pc2.kill_tree("--eval-worker")
            break
        time.sleep(60)
    incoming = ROOT / "pc2-incoming" / f"{tag}-eval-episodes.jsonl"
    incoming.parent.mkdir(exist_ok=True)
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/runs/{tag}-eval/episodes.jsonl",
                    str(incoming)], timeout=600)
    path = ROOT / f"runs/{tag}-eval/episodes.jsonl"
    subprocess.run([pc2.SCP, "-q", "-o", "BatchMode=yes", f"pc2:{pc2.R2_SCP}/runs/{tag}-eval/protocol.json",
                    str(path.with_name("protocol-pc2.json"))], timeout=600)  # PC2's server metadata, for the record
    key = lambda r: (r["suite"], r["task_id"], r["episode"])
    have = {key(json.loads(l)) for l in path.read_text().splitlines()} if path.exists() else set()
    new = [l for l in (incoming.read_text().splitlines() if incoming.exists() else [])
           if json.loads(l)["suite"] in a.pc2_suites and key(json.loads(l)) not in have]
    with path.open("a", encoding="utf-8") as f:
        f.writelines(l + "\n" for l in new)
    log(f"merged {len(new)} episodes evaluated on PC2")


def eval_worker(a, tag):
    """PC2 side of --pc2-suites: serve the copied expert and evaluate those suites."""
    server = serve(str(ROOT / a.output / "expert.safetensors"), a.port, f"policy-server-{tag}.log")
    try:
        official_eval(a.pc2_suites, a.port, tag)
    finally:
        server.terminate()
        server.wait(timeout=60)
    log("PC2 evaluation finished")


def main(a):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the log is a file; Windows defaults to cp1252
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if a.eval_worker:
        return eval_worker(a, Path(a.output).name)
    if a.wait_pid:
        log(f"waiting for pid {a.wait_pid}")
        wait_pid(a.wait_pid)
        time.sleep(60)
    tag = Path(a.output).name
    train_runs = training_sets()
    log(f"training sets ({len(train_runs)}): {' '.join(train_runs)}")
    if not a.skip_train:
        stride = frame_stride(train_runs, a.ram_gb, a.frame_stride)
        run(POLICY_PY, ["finetune_expert.py", "--mode", "full-expert", "--runs", *train_runs, "--frame-stride",
                        str(stride), "--lr", str(a.lr), "--warmup", str(a.warmup), "--steps", str(a.steps),
                        "--log-every", "50", "--eval-every", "500", "--output", a.output], f"{tag}.log")
        log("training done")
        time.sleep(60)
    pc2_job = None
    if a.pc2_suites:  # copy the weights and start PC2 while the local server loads
        pc2_job = {"ok": False}

        def start():
            try:
                pc2_eval_start(a, tag)
                pc2_job["ok"] = True
            except Exception as exc:
                log(f"PC2 evaluation did not start ({exc!r}); every suite is evaluated here")
        pc2_job["thread"] = threading.Thread(target=start, daemon=True)
        pc2_job["thread"].start()
    server = serve(str(ROOT / a.output / "expert.safetensors"), a.port, f"policy-server-{tag}.log")
    try:
        if pc2_job:
            official_eval([s for s in SUITES if s not in a.pc2_suites], a.port, tag)
            pc2_job["thread"].join()
            if pc2_job["ok"]:
                try:
                    pc2_eval_collect(a, tag)
                except Exception as exc:
                    log(f"collecting PC2's episodes failed ({exc!r}); the missing ones run here")
        official_eval(SUITES, a.port, tag)  # covers all four suites: runs whatever is still missing, writes the report
        log("official-scene evaluation done")
        run(SIM_PY, ["scene_dycors.py", "--suite", "libero_spatial_swap", "--task", "1", "--scene-file",
                     "scenes/libero_spatial_swap-1-fresh.npz", "--scenes", *[str(1300 + k) for k in range(100)],
                     "--budget", "1", "--target", "1", "--replan", "5", "--seed", "7", "--port", str(a.port),
                     "--output", f"runs/{tag}-fresh-test"], f"{tag}-fresh-test.log")
    finally:
        server.terminate()
        server.wait(timeout=60)
    report(tag, train_runs, json.loads((ROOT / a.output / "meta.json").read_text()))
    log("suite queue finished")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait-pid", type=int, default=0)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--frame-stride", type=int, default=4, help="minimum stride; raised to fit --ram-gb")
    p.add_argument("--ram-gb", type=float, default=13.0, help="RAM budget for training images")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--output", default="runs/ft-pro-position-full")
    p.add_argument("--pc2-suites", nargs="+", choices=SUITES, default=None,
                   help="evaluate these suites on the second PC (see the module docstring)")
    p.add_argument("--eval-worker", action="store_true", help="PC2 side of --pc2-suites (started automatically)")
    main(p.parse_args())
