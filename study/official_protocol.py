"""Plain pi0.5 on LIBERO-PRO with the published evaluation protocol.

Matches openpi's examples/libero/main.py as used by LIBERO-PRO: 10 settle steps,
replan every 5 executed actions, step limits 220/280/300/520, 50 starting states per
task, seed 7, prompt = task.language (the registry's filename-derived instruction).
Resumable: one JSON line per finished episode.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool, activate, max_steps
from steer_episodes import PolicyClient, query_seed


def run_batch(pool, client, group, seed, replan):
    prepared = pool.call("prepare", {i: (j, seed) for i, j in enumerate(group)})
    obs = {i: r["observation"] for i, r in prepared.items()}
    done = {i: False for i in prepared}
    steps = {i: 0 for i in prepared}
    limit = {i: max_steps(j["suite"]) for i, j in enumerate(group)}
    size = len(pool.connections)
    for step in range(0, max(limit.values()), replan):
        active = [i for i in prepared if not done[i] and step < limit[i]]
        if not active:
            break
        fill = active[0]
        batch = {k: np.stack([obs[i if i in active else fill][k] for i in range(size)])
                 for k in ["image", "wrist_image", "state"]}
        prompts = [prepared[i if i in active else fill]["instruction"] for i in range(size)]
        seeds = [query_seed(seed, group[i], step) if i in active else 0 for i in range(size)]
        pred = client.infer(batch, prompts, seeds)
        for tick in range(replan):
            moving = [i for i in active if not done[i] and step + tick < limit[i]]
            if not moving:
                break
            results = pool.call("step", {i: pred["actions"][i][tick] for i in moving})
            for i, result in results.items():
                obs[i] = result["observation"]
                done[i] = result["success"]
                steps[i] += 1
    return [{**{k: v for k, v in job.items()}, "task": prepared[i]["task"], "instruction": prepared[i]["instruction"],
             "success": bool(done[i]), "steps": steps[i],
             "initial_observation_sha256": prepared[i]["initial_observation_sha256"]}
            for i, job in enumerate(group)]


def report(out, published):
    rows = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines()]
    suites = sorted({r["suite"] for r in rows})
    lines = [f"# Official-protocol pi0.5 on LIBERO-PRO ({out.name})", "",
             "Physical Intelligence's pi05_libero weights (PyTorch conversion), quantile normalization with openpi's "
             "statistics, 5 actions per replan, 50 starting states per task, filename-derived instruction, seed 7.", "",
             "| Suite | Successes | Rate | Published pi0.5 |", "|---|---:|---:|---:|"]
    for s in suites + ["overall"]:
        rs = [r for r in rows if s == "overall" or r["suite"] == s]
        key = next((k for k in published if s.startswith(k)), None)
        pub = (f"{100 * np.mean([published[k] for k in published]):.1f}%" if s == "overall"
               else (f"{100 * published[key]:.0f}%" if key else "-"))
        lines.append(f"| {s} | {sum(r['success'] for r in rows if s == 'overall' or r['suite'] == s)}/{len(rs)} | "
                     f"{100 * np.mean([r['success'] for r in rs]):.1f}% | {pub} |")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    activate("libero_pro")
    from libero.libero import benchmark
    jobs = []
    for suite_name in args.suites:
        with contextlib.redirect_stdout(io.StringIO()):
            n = benchmark.get_benchmark_dict()[suite_name]().n_tasks
        for t in (args.task_ids if args.task_ids else range(min(n, args.max_tasks or n))):
            for e in args.episodes:
                jobs.append({"suite": suite_name, "task_id": t, "episode": e, "attempt": 0,
                             "instruction_source": args.instruction_source})
    path = out / "episodes.jsonl"
    done = ({(r["suite"], r["task_id"], r["episode"]) for r in (json.loads(l) for l in path.read_text().splitlines())}
            if path.exists() else set())
    todo = [j for j in jobs if (j["suite"], j["task_id"], j["episode"]) not in done]
    (out / "protocol.json").write_text(json.dumps({"suites": args.suites, "episodes": args.episodes, "replan": args.replan,
                                                    "seed": args.seed, "instruction_source": args.instruction_source,
                                                    "server": PolicyClient(args.port).metadata}, indent=2))
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    started = time.perf_counter()
    try:
        for offset in range(0, len(todo), args.batch_size):
            group = pool.arrange(todo[offset:offset + args.batch_size])
            records = run_batch(pool, client, group, args.seed, args.replan)
            with path.open("a", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            n_done = len(done) + offset + len(records)
            print(json.dumps({"done": n_done, "of": len(jobs), "batch_successes": sum(r["success"] for r in records),
                              "seconds": round(time.perf_counter() - started, 1)}), flush=True)
            (out / "status.json").write_text(json.dumps({"done": n_done, "of": len(jobs)}))
    finally:
        pool.close()
    published = {"libero_spatial": .20, "libero_object": .17, "libero_goal": .38, "libero_10": .08}
    if all("_task" in s for s in args.suites):
        published = {"libero_spatial": .01, "libero_object": .01, "libero_goal": .00, "libero_10": .01}
    report(out, published)
    (out / "completion.json").write_text(json.dumps({"episodes": len(path.read_text().splitlines())}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", default=["libero_spatial_swap", "libero_object_swap",
                                                   "libero_goal_swap", "libero_10_swap"])
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(50)))
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--instruction-source", choices=["registry", "bddl"], default="registry")
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--task-ids", type=int, nargs="*", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--output", required=True)
    main(p.parse_args())
