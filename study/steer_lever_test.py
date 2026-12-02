"""Which lever can flip failures? Random decisions per lever family on failing tasks.

Diagnostic for choosing the decision space before the registered night run; its
episodes use starting states (indices 45-49) that the night run never evaluates.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool
from steer_episodes import PolicyClient, run_episodes, outcome_score, decode, lever_dim


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.base)]
    by_task = {}
    for r in rows:
        by_task.setdefault((r["suite"], r["task_id"]), []).append(r["success"])
    failing = [k for k, v in sorted(by_task.items()) if np.mean(v) <= args.max_base_rate]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(failing)
    failing = sorted(failing[:args.tasks])
    print(json.dumps({"failing_tasks_used": failing}), flush=True)
    jobs = []
    for suite, task in failing:
        for episode in args.episodes:
            jobs.append({"suite": suite, "task_id": task, "episode": episode, "attempt": 0,
                         "lever": "none", "u": [], "decision": {"client_noise": True}})
            for lever in args.levers:
                for k in range(args.samples):
                    u = rng.uniform(-1, 1, lever_dim(lever))
                    jobs.append({"suite": suite, "task_id": task, "episode": episode, "attempt": k + 1,
                                 "lever": lever, "u": u.tolist(), "decision": decode(lever, u)})
    # Keep suites together so batch lengths match.
    jobs.sort(key=lambda j: (j["suite"], j["task_id"], j["episode"]))
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    t0 = time.perf_counter()
    path = out / "episodes.jsonl"
    try:
        for offset in range(0, len(jobs), args.batch_size * 2):
            records = run_episodes(pool, client, jobs[offset:offset + args.batch_size * 2])
            with path.open("a", encoding="utf-8") as f:
                for r in records:
                    r.pop("first_features")
                    r["score"] = outcome_score(r)
                    f.write(json.dumps(r) + "\n")
            print(json.dumps({"done": offset + len(records), "total": len(jobs),
                              "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    finally:
        pool.close()
    rows = [json.loads(l) for l in open(path)]
    table = {}
    for r in rows:
        table.setdefault((r["suite"], r["task_id"], r["lever"]), []).append((r["success"], r["score"]))
    for k, v in sorted(table.items()):
        print(k, f"{sum(s for s, _ in v)}/{len(v)}", "mean score", round(float(np.mean([s for _, s in v])), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="runs/pro-swap-base/episodes.jsonl")
    p.add_argument("--max-base-rate", type=float, default=0.34)
    p.add_argument("--tasks", type=int, default=10)
    p.add_argument("--episodes", type=int, nargs="+", default=[45])
    p.add_argument("--levers", nargs="+", default=["motion", "noise"])
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--output", default="runs/lever-test")
    main(p.parse_args())
