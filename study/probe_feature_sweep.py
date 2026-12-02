"""Context-encoder fitting data for a policy server: first-frame vision features, no episodes run.

Writes features-<suite>-<task>-<state>.npy plus episodes.jsonl rows (suite, task_id,
episode, first_state) in the layout steer_study.py's --encoder-features expects.
Only adaptation starting states should be probed.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from steer_sim import SimulationPool, activate
from steer_episodes import PolicyClient, probe_features


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    activate("libero_pro")
    from libero.libero import benchmark
    jobs = []
    for suite_name in args.suites:
        with contextlib.redirect_stdout(io.StringIO()):
            n = benchmark.get_benchmark_dict()[suite_name]().n_tasks
        for t in range(n):
            for e in args.episodes:
                jobs.append({"suite": suite_name, "task_id": t, "episode": e, "attempt": 0})
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    try:
        probes = probe_features(pool, client, jobs, args.seed)
    finally:
        pool.close()
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for job, p in zip(jobs, probes):
            np.save(out / f"features-{job['suite']}-{job['task_id']:02d}-{job['episode']:03d}.npy", p["features"])
            f.write(json.dumps({**job, "first_state": np.asarray(p["state"]).tolist(), "task": p["task"],
                                "instruction": p["instruction"]}) + "\n")
    (out / "completion.json").write_text(json.dumps({"probes": len(jobs), "server": client.metadata.get("repo")}))
    print(json.dumps({"probes": len(jobs), "output": str(out)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["libero_spatial_swap", "libero_object_swap",
                                                   "libero_goal_swap", "libero_10_swap"])
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--output", required=True)
    main(p.parse_args())
