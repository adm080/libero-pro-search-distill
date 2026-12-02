"""Official LIBERO tasks/states/success checks with a frozen pretrained policy."""
import argparse
from collections import deque
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import imageio.v2 as imageio

from benchmark_runtime import ROOT, SUITES, MAX_STEPS, activate_benchmark, create_env, policy_observation
from policy_client import PolicyClient


def sample_seed(seed, suite, task, episode, step):
    value = f"{seed}/{suite}/{task}/{episode}/{step}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "little") % (2**63 - 1)


def run(args):
    activate_benchmark(args.benchmark)
    from libero.libero import benchmark
    client = PolicyClient(args.port)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    protocol = {"benchmark": args.benchmark, "suites": args.suites, "task_ids": args.task_ids,
                "trials_per_task": args.trials, "seed": args.seed, "method": "frozen_pi05",
                "max_steps": MAX_STEPS, "settle_steps": 10, "replan_steps": 10,
                "observations": "two 256px RGB views, 8D proprioception, language instruction",
                "success": "unmodified LIBERO env.step done / BDDL predicates",
                "initial_states": "official suite.get_task_init_states, indices 0 through trials-1",
                "sampling": "per-query hash seed with independent GPU noise generator per example",
                "model": client.metadata,
                "source_revisions": json.loads((ROOT / "source-revisions.json").read_text()),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in ROOT.glob("*.py")}}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    rows = []
    start = time.perf_counter()
    for name in args.suites:
        suite = benchmark.get_benchmark_dict()[name]()
        ids = range(suite.n_tasks) if args.task_ids is None else args.task_ids
        for task_id in ids:
            env, task = create_env(suite, task_id, args.seed)
            initial_states = suite.get_task_init_states(task_id)
            assert args.trials <= len(initial_states)
            try:
                for episode in range(args.trials):
                    t0 = time.perf_counter()
                    dest = out / f"{name}-task{task_id:02d}-episode{episode:03d}"
                    env.reset()
                    obs = env.set_init_state(initial_states[episode])
                    for _ in range(10):
                        obs, reward, done, info = env.step([0.] * 6 + [-1.])
                    plan = deque()
                    states, actions, rewards, query_steps, features, chunks, query_seconds = [], [], [], [], [], [], []
                    frames = []
                    done = False
                    for step in range(MAX_STEPS[name]):
                        current = policy_observation(obs)
                        states.append(current["state"])
                        if episode < args.video_episodes:
                            frames.append(np.concatenate([current["image"], current["wrist_image"]], axis=1))
                        if not plan:
                            pred = client.infer(current, task.language,
                                                sample_seed(args.seed, name, task_id, episode, step))
                            plan.extend(pred["actions"][0, :10])
                            query_steps.append(step)
                            features.append(pred["features"][0])
                            chunks.append(pred["actions"][0])
                            query_seconds.append(float(pred["inference_seconds"]))
                        action = plan.popleft()
                        actions.append(action)
                        obs, reward, done, info = env.step(action.tolist())
                        rewards.append(reward)
                        if done:
                            break
                    np.savez_compressed(str(dest) + ".npz", states=np.asarray(states), actions=np.asarray(actions),
                                        rewards=np.asarray(rewards), query_steps=np.asarray(query_steps),
                                        context_features=np.asarray(features), base_chunks=np.asarray(chunks),
                                        query_seconds=np.asarray(query_seconds), initial_state=initial_states[episode],
                                        success=bool(done))
                    if frames:
                        imageio.mimsave(str(dest) + ".mp4", frames, fps=20, macro_block_size=16)
                    row = {"suite": name, "task_id": task_id, "task": task.name, "episode": episode,
                           "seed": args.seed, "success": bool(done), "steps": len(actions),
                           "queries": len(features), "seconds": time.perf_counter() - t0,
                           "mean_query_seconds": float(np.mean(query_seconds)),
                           "trajectory": dest.name + ".npz"}
                    rows.append(row)
                    with (out / "episodes.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
            finally:
                env.close()
    result = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
              "success_rate": float(np.mean([r["success"] for r in rows])),
              "seconds": time.perf_counter() - start}
    (out / "completion.json").write_text(json.dumps(result, indent=2))
    print("COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--benchmark", choices=["libero", "libero_plus"], default="libero")
    parser.add_argument("--suites", nargs="+", default=SUITES)
    parser.add_argument("--task-ids", type=int, nargs="+")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--video-episodes", type=int, default=1)
    run(parser.parse_args())
