"""Batched policy evaluation on unchanged official tasks and initial states.

Each episode has an isolated simulator RNG stream. Completed episodes and
protocol hashes make long runs restartable without selecting favorable trials.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import imageio.v2 as imageio

from benchmark_runtime import ROOT, MAX_STEPS, activate_benchmark, create_env, policy_observation
from policy_client import PolicyClient
from rbf_memory import RBFMemory
from run_benchmark import sample_seed


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observation_sha(obs):
    return hashlib.sha256(b"".join(np.ascontiguousarray(obs[k]).tobytes()
                                   for k in ["image", "wrist_image", "state"])).hexdigest()


class Slot:
    def __init__(self):
        self.env = None
        self.key = None

    def prepare(self, suite, job, seed):
        key = job["suite"], job["task_id"]
        if key != self.key:
            self.close()
            np.random.seed(seed)
            random.seed(seed)
            self.env, self.task = create_env(suite, job["task_id"], seed)
            self.initial_states = suite.get_task_init_states(job["task_id"])
            self.key = key
        # Reset the stream per official initial state so paired methods see the
        # same scene and sensor-noise stream, independent of earlier outcomes.
        self.env.seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.env.reset()
        self.initial = np.asarray(self.initial_states[job["episode"]])
        self.obs = self.env.set_init_state(self.initial)
        for _ in range(10):
            self.obs, _, _, _ = self.env.step([0.] * 6 + [-1.])
        self.np_state, self.py_state = np.random.get_state(), random.getstate()
        self.initial_observation_sha = observation_sha(policy_observation(self.obs))
        self.job = job
        self.states, self.actions, self.rewards = [], [], []
        self.features, self.base_chunks, self.used_chunks = [], [], []
        self.query_seconds, self.query_steps, self.memory_log, self.frames = [], [], [], []
        self.done = False
        self.started = time.perf_counter()

    def step(self, action):
        np.random.set_state(self.np_state)
        random.setstate(self.py_state)
        self.obs, reward, self.done, _ = self.env.step(action.tolist())
        self.np_state, self.py_state = np.random.get_state(), random.getstate()
        self.rewards.append(reward)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(args):
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    activate_benchmark(plan["benchmark"])
    from libero.libero import benchmark
    client = PolicyClient(args.port)
    memory = RBFMemory(args.memory, args.method) if args.method != "base" else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=args.resume)
    protocol = {"plan": plan, "plan_sha256": sha(plan_path), "method": args.method,
                "memory_manifest_sha256": memory.hash if memory else None,
                "memory_config": memory.config if memory else None,
                "batch_size": args.batch_size, "seed": args.seed, "replan_steps": 10,
                "settle_steps": 10, "max_steps": MAX_STEPS,
                "simulator_seed": "reset NumPy / Python / env seed per episode to the declared evaluation seed",
                "batching": "constant batch shape, completed slots padded; separate seeded noise per active example",
                "language": "unchanged upstream task.language, including upstream Plus variant suffixes",
                "success": "unmodified env.step done / BDDL predicates",
                "model": {k: v for k, v in client.metadata.items() if k not in {"status", "load_seconds"}},
                "source_revisions": json.loads((ROOT / "source-revisions.json").read_text()),
                "source_sha256": {p.name: sha(p) for p in [Path(__file__), ROOT / "benchmark_runtime.py",
                                                         ROOT / "rbf_memory.py", ROOT / "policy_client.py"]}}
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Resume protocol changed"
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    rows_path = out / "episodes.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()] if rows_path.exists() else []
    completed = {(r["suite"], r["task_id"], r["episode"]) for r in rows}
    assert len(completed) == len(rows)
    jobs = [j for j in plan["jobs"] if (j["suite"], j["task_id"], j["episode"]) not in completed]
    suites = {}
    for name in sorted({j["suite"] for j in jobs}):
        with contextlib.redirect_stdout(io.StringIO()):
            suites[name] = benchmark.get_benchmark_dict()[name]()
    slots = [Slot() for _ in range(args.batch_size)]
    started = time.perf_counter()
    try:
        for offset in range(0, len(jobs), args.batch_size):
            group = jobs[offset:offset+args.batch_size]
            for slot, job in zip(slots, group):
                slot.prepare(suites[job["suite"]], job, args.seed)
            for step in range(0, max(MAX_STEPS[j["suite"]] for j in group), 10):
                active = [i for i, job in enumerate(group) if not slots[i].done and step < MAX_STEPS[job["suite"]]]
                if not active:
                    break
                observed = {i: policy_observation(slots[i].obs) for i in active}
                batch = {k: np.stack([observed.get(i, observed[active[0]])[k] for i in range(args.batch_size)])
                         for k in ["image", "wrist_image", "state"]}
                prompts = [slots[i].task.language if i in active else slots[active[0]].task.language
                           for i in range(args.batch_size)]
                seeds = [sample_seed(args.seed, slots[i].job["suite"], slots[i].job["task_id"],
                                     slots[i].job["episode"], step) if i in active else 0
                         for i in range(args.batch_size)]
                prediction = client.infer(batch, prompts, seeds)
                for i in active:
                    slot = slots[i]
                    chunk = prediction["actions"][i]
                    meta = {"gate": 0., "distance": None, "correction_norm": 0.}
                    if memory:
                        chunk, meta = memory.apply(chunk, prediction["features"][i], observed[i]["state"], prompts[i])
                    slot.chunk = chunk
                    slot.query_steps.append(step)
                    slot.features.append(prediction["features"][i])
                    slot.base_chunks.append(prediction["actions"][i])
                    slot.used_chunks.append(chunk)
                    slot.query_seconds.append(float(prediction["inference_seconds"]))
                    slot.memory_log.append(meta)
                for tick in range(10):
                    for i in active:
                        slot = slots[i]
                        if slot.done or step+tick >= MAX_STEPS[slot.job["suite"]]:
                            continue
                        obs = policy_observation(slot.obs)
                        slot.states.append(obs["state"])
                        if slot.job["episode"] < args.video_episodes:
                            slot.frames.append(np.concatenate([obs["image"], obs["wrist_image"]], axis=1))
                        action = slot.chunk[tick]
                        slot.actions.append(action)
                        slot.step(action)
            for slot, job in zip(slots, group):
                dest = out / f"{job['suite']}-task{job['task_id']:04d}-episode{job['episode']:03d}"
                np.savez_compressed(str(dest) + ".npz", states=slot.states, actions=slot.actions,
                                    rewards=slot.rewards, query_steps=slot.query_steps,
                                    context_features=slot.features, base_chunks=slot.base_chunks,
                                    used_chunks=slot.used_chunks, query_seconds=slot.query_seconds,
                                    initial_state=slot.initial, success=slot.done)
                if slot.frames:
                    imageio.mimsave(str(dest) + ".mp4", slot.frames, fps=20, macro_block_size=16)
                (Path(str(dest) + "-memory.json")).write_text(json.dumps(slot.memory_log))
                row = {**job, "task": slot.task.name, "instruction": slot.task.language,
                       "seed": args.seed, "method": args.method, "success": bool(slot.done),
                       "steps": len(slot.actions), "queries": len(slot.features),
                       "seconds_in_batch": time.perf_counter()-slot.started,
                       "initial_observation_sha256": slot.initial_observation_sha,
                       "initial_state_sha256": hashlib.sha256(slot.initial.tobytes()).hexdigest(),
                       "trajectory": dest.name + ".npz",
                       "mean_gate": float(np.mean([x["gate"] for x in slot.memory_log])),
                       "mean_correction_norm": float(np.mean([x["correction_norm"] for x in slot.memory_log]))}
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                rows.append(row)
                print(json.dumps({"completed": len(rows), "total": len(plan["jobs"]), **row}), flush=True)
            progress = {"episodes": len(rows), "total": len(plan["jobs"]), "successes": sum(r["success"] for r in rows),
                        "seconds_this_session": time.perf_counter()-started}
            (out / "progress.json").write_text(json.dumps(progress, indent=2))
    finally:
        for slot in slots:
            slot.close()
    assert len(rows) == len(plan["jobs"])
    result = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
              "success_rate": float(np.mean([r["success"] for r in rows])),
              "seconds_this_session": time.perf_counter()-started, "protocol_sha256": sha(protocol_path)}
    (out / "completion.json").write_text(json.dumps(result, indent=2))
    print("COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["base", "nearest", "rbf"], default="base")
    parser.add_argument("--memory", default="memory/rbf-v1")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--video-episodes", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
