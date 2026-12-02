"""Lever probe: does shifting the perceived end-effector position move Pi0.5's behaviour?

Diagnostic only. The oracle shift uses privileged object displacements between the
original LIBERO scene and the LIBERO-PRO swap scene; no study method receives them.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool, activate
from steer_episodes import PolicyClient, run_episodes, outcome_score


def task_names(kind, suites):
    activate(kind)
    from libero.libero import benchmark
    out = {}
    for s in suites:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[s]()
        out[s] = [t.name for t in suite.tasks]
    return out


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    suites = [args.suite, args.suite + "_swap"]
    names = task_names("libero_pro", suites)
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    log = open(out / "probe.jsonl", "a", encoding="utf-8")
    try:
        jobs = []
        for swap_id in args.tasks:
            name = names[suites[1]][swap_id]
            original_id = names[suites[0]].index(name)
            probe = pool.call("prepare", {0: ({"suite": suites[0], "task_id": original_id, "episode": 0}, 7),
                                          1: ({"suite": suites[1], "task_id": swap_id, "episode": 0}, 7)})
            before, after = probe[0]["objects"], probe[1]["objects"]
            interest = list(after)
            disp = {k: (np.asarray(after[k]) - np.asarray(before[k])).tolist() for k in interest if k in before}
            print(json.dumps({"task": name, "swap_id": swap_id, "original_id": original_id,
                              "instruction": probe[1]["instruction"], "displacement": disp}), flush=True)
            pick = np.asarray(disp.get(interest[0], [0, 0, 0])) if interest else np.zeros(3)
            place = np.asarray(disp.get(interest[1], [0, 0, 0])) if len(interest) > 1 else np.zeros(3)
            pick[2] = place[2] = 0.0
            variants = {"base": {}, "oracle_shift": {"state_open": -pick, "state_closed": -place},
                        "oracle_shift_place_only": {"state_closed": -place},
                        "oracle_shift_pick_only": {"state_open": -pick}}
            for label in args.variants:
                for episode in range(args.episodes):
                    jobs.append({"suite": suites[1], "task_id": swap_id, "episode": episode, "attempt": 0,
                                 "variant": label, "decision": variants[label]})
        t0 = time.perf_counter()
        records = run_episodes(pool, client, jobs, log=lambda r: (log.write(json.dumps(r) + "\n"), log.flush()))
        summary = {}
        for r in records:
            key = f"{r['task_id']}/{r['variant']}"
            summary.setdefault(key, []).append((r["success"], round(outcome_score(r), 3)))
        for k, v in sorted(summary.items()):
            print(k, sum(s for s, _ in v), "/", len(v), [s for _, s in v], flush=True)
        print("seconds", time.perf_counter() - t0, "episodes", len(records), flush=True)
    finally:
        pool.close()
        log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--variants", nargs="+", default=["base", "oracle_shift"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--output", default="runs/steer-probe")
    main(p.parse_args())
