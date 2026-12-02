"""Registered night study: outcome memory + DYCORS steering of frozen Pi0.5 on LIBERO-PRO.

Phases, per suite, all resumable from runs/<study>/episodes.jsonl:
  adapt/dycors   per task, `budget` episodes on adaptation starting states; decisions by
                 contextual DYCORS on the outcome memory (first decision is x = 0)
  adapt/random   same budget and states; decisions uniform in the box (first is x = 0)
  test/*         held-out starting states, identical seeds for every arm:
                 base (x = 0), dycors-memory (frozen, exploit), random-memory (frozen,
                 exploit with the same surface), residual (the earlier demo-residual RBF)
No test outcome is ever added to a memory. Configuration is frozen in protocol.json.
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

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_key(job):
    return f"{job['suite']}/{job['task_id']}"


class Study:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dim = lever_dim(args.lever)
        protocol = {"benchmark": "libero_pro", "suites": args.suites, "lever": args.lever, "dim": self.dim,
                    "budget": args.budget, "adapt_episodes": args.adapt_episodes,
                    "test_episodes": args.test_episodes, "seed": args.seed, "methods_test": args.test_methods,
                    "methods_adapt": args.adapt_methods, "instruction_source": args.instruction_source,
                    "replan": args.replan,
                    "memory": {"context_scale": args.context_scale, "ridge": args.ridge, "encoder_rank": args.rank,
                               "dycors": {"sigma_init": 0.2, "tau_success": 3, "tau_fail": max(5, self.dim),
                                          "weights": [0.3, 0.5, 0.8, 0.95], "candidates": min(100 * self.dim, 2000)},
                               "exploit": {"margin": 0.05, "local_sigma": 0.15, "trust": "0.5 x median pair distance"}},
                    "outcome_score": "1 if success else 0.5*goal_fraction + 0.3*exp(-d/0.08)*(1-goal_fraction)",
                    "noise": "client-side per-query seeded N(0,I) for every arm; noise lever mixes fixed directions",
                    "encoder_source": args.encoder_features,
                    "source_sha256": {n: sha(ROOT / n) for n in ["steer_study.py", "steer_memory.py", "steer_episodes.py",
                                                                 "steer_sim.py", "serve_policy_steer.py", "pi05_policy.py",
                                                                 "rbf_memory.py"]}}
        p = self.out / "protocol.json"
        if p.exists():
            old = json.loads(p.read_text())
            assert old == protocol, "Protocol changed; use a new output directory"
        else:
            p.write_text(json.dumps(protocol, indent=2))
        self.rows_path = self.out / "episodes.jsonl"
        self.rows = [json.loads(l) for l in self.rows_path.read_text().splitlines()] if self.rows_path.exists() else []
        self.encoder = self.fit_encoder()
        self.memories = {m: OutcomeMemory(self.dim, args.context_scale, args.ridge) for m in ["dycors", "random"]}
        self.optimizers = {}
        self.rng = np.random.default_rng(args.seed)
        for r in self.rows:  # replay
            if r["phase"] == "adapt":
                self.record_adapt(r, replay=True)

    def fit_encoder(self):
        path = self.out / "encoder.json"
        if path.exists():
            return ContextEncoder.from_dict(json.loads(path.read_text()))
        src = Path(self.args.encoder_features)
        rows = [json.loads(l) for l in (src / "episodes.jsonl").read_text().splitlines()]
        feats, states = [], []
        for r in rows:
            f = src / f"features-{r['suite']}-{r['task_id']:02d}-{r['episode']:03d}.npy"
            if f.exists() and r["episode"] in self.args.adapt_episodes:
                feats.append(np.load(f))
                states.append(r["first_state"])
        encoder = ContextEncoder(self.args.rank).fit(np.stack(feats), np.stack(states))
        path.write_text(json.dumps(encoder.to_dict()))
        return encoder

    def optimizer(self, method, task):
        key = (method, task)
        if key not in self.optimizers:
            seed = int(hashlib.sha256(f"{self.args.seed}/{method}/{task}".encode()).hexdigest()[:8], 16)
            self.optimizers[key] = TaskOptimizer(self.dim, self.args.budget, np.random.default_rng(seed))
        return self.optimizers[key]

    def record_adapt(self, r, replay=False):
        method, task = r["method"], task_key(r)
        key = np.asarray(r["key"])
        self.memories[method].add(task, key, r["u"], r["score"], {"success": r["success"], "episode": r["episode"]})
        if method == "dycors":
            self.optimizer(method, task).update(r["score"])

    def log(self, records):
        with self.rows_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        self.rows.extend(records)

    def done(self, phase, method, suite, task_id=None):
        return [r for r in self.rows if r["phase"] == phase and r["method"] == method and r["suite"] == suite
                and (task_id is None or r["task_id"] == task_id)]

    def run_jobs(self, pool, client, jobs, decide):
        """decide(job, probe) -> (u, info). Probes contexts first, then runs episodes."""
        probes = probe_features(pool, client, jobs, self.args.seed)
        for job, probe in zip(jobs, probes):
            key = self.encoder.encode(probe["features"], probe["state"])
            u, info = decide(job, key)
            job["u"] = np.asarray(u).tolist()
            job["key"] = key.tolist()
            job["proposal"] = info
            if job["method"] == "residual":
                job["decision"] = {"client_noise": True, "residual": True}
            else:
                job["decision"] = {**decode(self.args.lever, u), "client_noise": True}
        records = run_episodes(pool, client, jobs, seed=self.args.seed, replan=self.args.replan)
        out = []
        for r in records:
            r.pop("first_features", None)
            r.pop("eef_path", None)
            r["score"] = outcome_score(r)
            out.append(r)
        return out

    def adapt_suite(self, pool, client, suite, n_tasks):
        args = self.args
        for method in args.adapt_methods:
            t0 = time.perf_counter()
            while True:
                counts = {t: len(self.done("adapt", method, suite, t)) for t in range(n_tasks)}
                ready = [t for t in sorted(range(n_tasks), key=lambda t: (counts[t], t)) if counts[t] < args.budget]
                if not ready:
                    break
                batch_tasks = ready[:args.batch_size]
                jobs = []
                for t in batch_tasks:
                    k = counts[t]
                    episode = args.adapt_episodes[k % len(args.adapt_episodes)]
                    jobs.append({"suite": suite, "task_id": t, "episode": episode, "attempt": k,
                                 "phase": "adapt", "method": method, "instruction_source": args.instruction_source})

                def decide(job, key, method=method):
                    task = task_key(job)
                    if job["attempt"] == 0:
                        return np.zeros(self.dim), {"rule": "identity_first"}
                    if method == "random":
                        seed = int(hashlib.sha256(f"{args.seed}/random/{task}/{job['attempt']}".encode()).hexdigest()[:8], 16)
                        return np.random.default_rng(seed).uniform(-1, 1, self.dim), {"rule": "uniform"}
                    opt = self.optimizer(method, task)
                    weight = opt.weights[(job["attempt"] - 1) % len(opt.weights)]
                    u, info = self.memories[method].propose(task, key, opt, weight)
                    return u, {"rule": "dycors", **info}

                records = self.run_jobs(pool, client, jobs, decide)
                for r in records:
                    self.record_adapt(r)
                self.log(records)
                total = sum(len(self.done("adapt", method, suite, t)) for t in range(n_tasks))
                print(json.dumps({"phase": "adapt", "method": method, "suite": suite, "episodes": total,
                                  "of": n_tasks * args.budget, "batch_success": sum(r["success"] for r in records),
                                  "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
                self.status({"phase": "adapt", "method": method, "suite": suite, "episodes": total})
            self.memories[method].save(self.out / f"memory-{method}.jsonl")

    def test_suite(self, pool, client, suite, n_tasks):
        args = self.args
        for method in args.test_methods:
            t0 = time.perf_counter()
            have = {(r["task_id"], r["episode"]) for r in self.done("test", method, suite)}
            jobs = [{"suite": suite, "task_id": t, "episode": e, "attempt": 0, "phase": "test", "method": method,
                     "instruction_source": args.instruction_source}
                    for t in range(n_tasks) for e in args.test_episodes if (t, e) not in have]
            for offset in range(0, len(jobs), args.batch_size):
                group = jobs[offset:offset + args.batch_size]

                def decide(job, key, method=method):
                    if method in ("base", "residual"):
                        return np.zeros(self.dim), {"rule": method}
                    memory = self.memories[method.replace("-memory", "")]
                    seed = int(hashlib.sha256(f"exploit/{method}/{task_key(job)}/{job['episode']}".encode()).hexdigest()[:8], 16)
                    u, info = memory.exploit(task_key(job), key, np.random.default_rng(seed))
                    return u, {"rule": "exploit", **info}

                records = self.run_jobs(pool, client, group, decide)
                self.log(records)
                n = len(self.done("test", method, suite))
                print(json.dumps({"phase": "test", "method": method, "suite": suite, "episodes": n,
                                  "of": n_tasks * len(args.test_episodes),
                                  "successes": sum(r["success"] for r in self.done("test", method, suite)),
                                  "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
                self.status({"phase": "test", "method": method, "suite": suite, "episodes": n})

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
    p.add_argument("--lever", default="motion")
    p.add_argument("--budget", type=int, default=24)
    p.add_argument("--adapt-episodes", type=int, nargs="+", default=list(range(24)))
    p.add_argument("--test-episodes", type=int, nargs="+", default=list(range(30, 40)))
    p.add_argument("--test-methods", nargs="+", default=["base", "dycors-memory", "random-memory", "residual"])
    p.add_argument("--adapt-methods", nargs="+", default=["dycors", "random"])
    p.add_argument("--instruction-source", choices=["registry", "bddl"], default="registry")
    p.add_argument("--replan", type=int, default=10, help="actions executed per policy query (official protocol: 5)")
    p.add_argument("--context-scale", type=float, default=4.0)
    p.add_argument("--ridge", type=float, default=0.02)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--encoder-features", default="runs/pro-swap-base")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--max-tasks", type=int, default=0, help="smoke tests only")
    p.add_argument("--output", required=True)
    Study(p.parse_args()).run()
