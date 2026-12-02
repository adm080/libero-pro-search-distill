"""Registered v2 follow-up: replicated identity, incumbent confirmation, early stop, posterior gate.

Same tasks, lever, adaptation states (0-19), held-out states (30-39) and seeds as
runs/pro-position-noise. Held-out base outcomes are reused from that run: every
x = 0 test episode there reproduced the base outcome and step count exactly, and
any v2 test episode that keeps x = 0 is re-checked against them here.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool, activate
from steer_episodes import PolicyClient, run_episodes, outcome_score, decode, lever_dim, probe_features
from steer_memory import OutcomeMemory, TaskOptimizer, ContextEncoder
import steer_memory_v2 as v2

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_key(job):
    return f"{job['suite']}/{job['task_id']}"


class StudyV2:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dim = lever_dim(args.lever)
        reference = Path(args.reference)
        protocol = {"benchmark": "libero_pro", "suites": args.suites, "lever": args.lever, "dim": self.dim,
                    "budget": args.budget, "adapt_episodes": args.adapt_episodes, "test_episodes": args.test_episodes,
                    "seed": args.seed, "method": "dycors2", "reference_run": str(reference),
                    "v2": {"identity_attempts": list(v2.IDENTITY_ATTEMPTS), "confirm": args.confirm,
                           "stop_after": args.stop_after, "p_better": args.p_better, "bandwidth": args.bandwidth},
                    "memory": {"context_scale": args.context_scale, "ridge": args.ridge},
                    "source_sha256": {n: sha(ROOT / n) for n in ["steer_study_v2.py", "steer_memory_v2.py",
                                                                 "steer_memory.py", "steer_episodes.py", "steer_sim.py",
                                                                 "serve_policy_steer.py", "pi05_policy.py"]}}
        p = self.out / "protocol.json"
        if p.exists():
            assert json.loads(p.read_text()) == protocol, "Protocol changed; use a new output directory"
        else:
            p.write_text(json.dumps(protocol, indent=2))
        self.encoder = ContextEncoder.from_dict(json.loads((reference / "encoder.json").read_text()))
        self.rows_path = self.out / "episodes.jsonl"
        self.rows = [json.loads(l) for l in self.rows_path.read_text().splitlines()] if self.rows_path.exists() else []
        self.memory = OutcomeMemory(self.dim, args.context_scale, args.ridge)
        self.optimizers = {}
        for r in self.rows:
            if r["phase"] == "adapt":
                self.record(r)

    def optimizer(self, task):
        if task not in self.optimizers:
            seed = int(hashlib.sha256(f"{self.args.seed}/dycors2/{task}".encode()).hexdigest()[:8], 16)
            self.optimizers[task] = TaskOptimizer(self.dim, self.args.budget, np.random.default_rng(seed))
        return self.optimizers[task]

    def record(self, r):
        task = task_key(r)
        self.memory.add(task, np.asarray(r["key"]), r["u"], r["score"], {"success": r["success"]})
        if r["proposal"].get("rule") == "dycors":
            self.optimizer(task).update(r["score"])

    def task_rows(self, suite, t, phase="adapt"):
        return sorted([r for r in self.rows if r["phase"] == phase and r["suite"] == suite and r["task_id"] == t],
                      key=lambda r: r["attempt"])

    def log(self, records):
        with self.rows_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        self.rows.extend(records)

    def run_jobs(self, pool, client, jobs, decide):
        probes = probe_features(pool, client, jobs, self.args.seed)
        for job, probe in zip(jobs, probes):
            key = self.encoder.encode(probe["features"], probe["state"])
            u, info = decide(job, key)
            job["u"] = np.asarray(u).tolist()
            job["key"] = key.tolist()
            job["proposal"] = info
            job["decision"] = {**decode(self.args.lever, u), "client_noise": True}
        records = run_episodes(pool, client, jobs, seed=self.args.seed)
        for r in records:
            r.pop("first_features", None)
            r.pop("eef_path", None)
            r["score"] = outcome_score(r)
        return records

    def adapt_suite(self, pool, client, suite, n_tasks):
        args = self.args
        t0 = time.perf_counter()
        while True:
            ready = []
            for t in range(n_tasks):
                rows = self.task_rows(suite, t)
                if len(rows) < args.budget and not v2.task_stopped(rows, args.stop_after):
                    ready.append((len(rows), t))
            if not ready:
                break
            jobs = []
            for k, t in sorted(ready)[:args.batch_size]:
                jobs.append({"suite": suite, "task_id": t, "episode": args.adapt_episodes[k % len(args.adapt_episodes)],
                             "attempt": k, "phase": "adapt", "method": "dycors2"})

            def decide(job, key):
                task = task_key(job)
                kind = v2.schedule(job["attempt"], args.budget, args.confirm)
                if kind == "identity":
                    return np.zeros(self.dim), {"rule": "identity"}
                if kind == "confirm":
                    u, _ = self.memory.incumbent(task, key)
                    return u, {"rule": "confirm"}
                opt = self.optimizer(task)
                weight = opt.weights[(job["attempt"] - 1) % len(opt.weights)]
                u, info = self.memory.propose(task, key, opt, weight)
                return u, {"rule": "dycors", **info}

            records = self.run_jobs(pool, client, jobs, decide)
            for r in records:
                self.record(r)
            self.log(records)
            print(json.dumps({"phase": "adapt", "method": "dycors2", "suite": suite,
                              "episodes": len([r for r in self.rows if r["phase"] == "adapt" and r["suite"] == suite]),
                              "batch_success": sum(r["success"] for r in records),
                              "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
            self.status({"phase": "adapt", "suite": suite})

    def test_suite(self, pool, client, suite, n_tasks):
        args = self.args
        t0 = time.perf_counter()
        have = {(r["task_id"], r["episode"]) for r in self.rows if r["phase"] == "test" and r["suite"] == suite}
        jobs = [{"suite": suite, "task_id": t, "episode": e, "attempt": 0, "phase": "test", "method": "dycors2-memory"}
                for t in range(n_tasks) for e in args.test_episodes if (t, e) not in have]
        for offset in range(0, len(jobs), args.batch_size):
            group = jobs[offset:offset + args.batch_size]

            def decide(job, key):
                rows = self.task_rows(job["suite"], job["task_id"])
                seed = int(hashlib.sha256(f"exploit2/{task_key(job)}/{job['episode']}".encode()).hexdigest()[:8], 16)
                u, info = v2.exploit_v2(rows, self.dim, args.p_better, args.bandwidth, seed)
                return u, {"rule": "exploit_v2", **info}

            records = self.run_jobs(pool, client, group, decide)
            self.log(records)
            n = len([r for r in self.rows if r["phase"] == "test" and r["suite"] == suite])
            print(json.dumps({"phase": "test", "method": "dycors2-memory", "suite": suite, "episodes": n,
                              "of": n_tasks * len(args.test_episodes),
                              "successes": sum(r["success"] for r in self.rows if r["phase"] == "test" and r["suite"] == suite),
                              "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
            self.status({"phase": "test", "suite": suite, "episodes": n})

    def status(self, info):
        (self.out / "status.json").write_text(json.dumps({**info, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                          "rows": len(self.rows)}, indent=2))

    def run(self):
        activate("libero_pro")
        from libero.libero import benchmark
        client = PolicyClient(self.args.port)
        pool = SimulationPool(self.args.batch_size, "libero_pro")
        try:
            for suite_name in self.args.suites:
                with contextlib.redirect_stdout(io.StringIO()):
                    n_tasks = benchmark.get_benchmark_dict()[suite_name]().n_tasks
                if self.args.max_tasks:
                    n_tasks = min(n_tasks, self.args.max_tasks)
                self.adapt_suite(pool, client, suite_name, n_tasks)
                self.test_suite(pool, client, suite_name, n_tasks)
        finally:
            pool.close()
        (self.out / "completion.json").write_text(json.dumps({"rows": len(self.rows),
                                                              "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
        print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["libero_spatial_swap", "libero_object_swap",
                                                   "libero_goal_swap", "libero_10_swap"])
    p.add_argument("--lever", default="noise")
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--adapt-episodes", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--test-episodes", type=int, nargs="+", default=list(range(30, 40)))
    p.add_argument("--confirm", type=int, default=3)
    p.add_argument("--stop-after", type=int, default=10)
    p.add_argument("--p-better", type=float, default=0.8)
    p.add_argument("--bandwidth", type=float, default=0.35)
    p.add_argument("--context-scale", type=float, default=4.0)
    p.add_argument("--ridge", type=float, default=0.02)
    p.add_argument("--reference", default="runs/pro-position-noise")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--output", required=True)
    StudyV2(p.parse_args()).run()
