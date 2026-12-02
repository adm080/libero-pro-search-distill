"""Check whether renderer reuse preserves benchmark observations and dynamics.

This diagnostic does not modify the registered evaluation. It replays recorded
actions under the upstream hard-reset and soft-reset options, comparing every
RGB observation and complete simulator state after every step.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
from benchmark_runtime import ROOT, SUITES, activate_benchmark, create_env, policy_observation


def digest(env, obs):
    h = hashlib.sha256()
    h.update(np.asarray(env.get_sim_state()).tobytes())
    for name, value in sorted(policy_observation(obs).items()):
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def main(args):
    activate_benchmark("libero")
    from libero.libero import benchmark
    evidence = []
    for name in SUITES:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name]()
        for task in (range(suite.n_tasks) if args.all_tasks else [0]):
            record = np.load(ROOT / f"runs/libero-baseline-40task-smoke/{name}-task{task:02d}-episode000.npz")
            modes = {}
            for hard in [True, False]:
                np.random.seed(7)
                random.seed(7)
                env, _ = create_env(suite, task, 7)
                env.env.hard_reset = hard
                initial = suite.get_task_init_states(task)
                traces, times = [], []
                try:
                    for episode in [0, 1, 0]:
                        np.random.seed(7)
                        random.seed(7)
                        env.seed(7)
                        start = time.perf_counter()
                        env.reset()
                        obs = env.set_init_state(initial[episode])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.] * 6 + [-1.])
                        times.append(time.perf_counter()-start)
                        trace = [(digest(env, obs), False)]
                        for action in record["actions"]:
                            obs, _, done, _ = env.step(action.tolist())
                            trace.append((digest(env, obs), bool(done)))
                        traces.append(trace)
                finally:
                    env.close()
                modes[hard] = {"traces": traces, "reset_seconds": times}
            row = {"suite": name, "task_id": task, "episodes": 3,
                   "identical_observations_and_states": modes[True]["traces"] == modes[False]["traces"],
                   "hard_reset_seconds": modes[True]["reset_seconds"], "soft_reset_seconds": modes[False]["reset_seconds"],
                   "checked_step_observations": sum(len(t) for t in modes[True]["traces"])}
            evidence.append(row)
            print(json.dumps(row), flush=True)
            (ROOT / "evidence/reset-equivalence.json").write_text(json.dumps(evidence, indent=2))
            if not row["identical_observations_and_states"]:
                raise RuntimeError("Soft reset is not equivalent; keep official hard reset")
    print("COMPLETE", len(evidence), "tasks", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all-tasks", action="store_true")
    main(p.parse_args())
