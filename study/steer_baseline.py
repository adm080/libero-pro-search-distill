"""Frozen Pi0.5 on LIBERO-PRO suites (no steering): success profile per task.

Writes one JSON line per episode plus a compressed record of first-query policy
features (the memory's context key) for every episode.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool, activate
from steer_episodes import PolicyClient, run_episodes


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    activate("libero_pro")
    from libero.libero import benchmark
    jobs = []
    for suite_name in args.suites:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[suite_name]()
        for task_id in range(suite.n_tasks):
            for episode in args.episodes:
                jobs.append({"suite": suite_name, "task_id": task_id, "episode": episode,
                             "attempt": 0, "method": "base", "decision": {}})
    done = set()
    rows_path = out / "episodes.jsonl"
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["suite"], r["task_id"], r["episode"]))
    jobs = [j for j in jobs if (j["suite"], j["task_id"], j["episode"]) not in done]
    print(json.dumps({"jobs": len(jobs), "already_done": len(done)}), flush=True)
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    t0 = time.perf_counter()
    try:
        for offset in range(0, len(jobs), args.batch_size * 4):
            chunk = jobs[offset:offset + args.batch_size * 4]
            records = run_episodes(pool, client, chunk, seed=args.seed)
            with rows_path.open("a", encoding="utf-8") as f:
                for r in records:
                    feats = r.pop("first_features")
                    np.save(out / f"features-{r['suite']}-{r['task_id']:02d}-{r['episode']:03d}.npy", feats)
                    f.write(json.dumps(r) + "\n")
            n = offset + len(chunk)
            print(json.dumps({"done": n, "total": len(jobs), "batch_successes": sum(r["success"] for r in records),
                              "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["libero_spatial_swap", "libero_object_swap",
                                                   "libero_goal_swap", "libero_10_swap"])
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--output", default="runs/pro-swap-base")
    main(p.parse_args())
