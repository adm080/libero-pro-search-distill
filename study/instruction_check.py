"""Which instruction explains LIBERO-PRO's ~0% Task column?

Re-runs the base arm of runs/pro-task-noise on the same starting states, seeds and
noise, changing only the instruction: the registry's filename-derived (original)
instruction instead of the Task BDDL's own instruction. Paired by episode.
Resumable: episodes are appended as they finish.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from steer_sim import SimulationPool
from steer_episodes import PolicyClient, run_episodes, decode


def load_base(reference):
    ref = [json.loads(l) for l in (Path(reference) / "episodes.jsonl").read_text().splitlines()]
    return {(r["suite"], r["task_id"], r["episode"]): r for r in ref if r["phase"] == "test" and r["method"] == "base"}


def write_report(out, base, only_solved=False):
    records = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines()]
    rows = []
    for r in records:
        b = base[(r["suite"], r["task_id"], r["episode"])]
        rows.append((r["suite"], b["success"], r["success"], b["instruction"], r["instruction"],
                     b["initial_observation_sha256"] == r["initial_observation_sha256"]))
    lines = ["# Instruction check on LIBERO-PRO Task suites", "",
             "Same starting states, seeds and noise as the base arm of `runs/pro-task-noise`; only the instruction differs."
             + (" Restricted to tasks where the BDDL-instruction base succeeded at least once on held-out states."
                if only_solved else ""), "",
             "| Suite | Task-BDDL instruction (new task) | Filename-derived instruction (original task) |", "|---|---:|---:|"]
    for s in sorted({x[0] for x in rows}) + ["overall"]:
        rs = [x for x in rows if s == "overall" or x[0] == s]
        lines.append(f"| {s} | {sum(x[1] for x in rs)}/{len(rs)} | {sum(x[2] for x in rs)}/{len(rs)} |")
    lines += ["", f"Starting observations identical in {sum(x[5] for x in rows)}/{len(rows)} pairs.", "",
              "Example instruction pairs (BDDL -> original):"]
    seen = set()
    for x in rows:
        if x[0] not in seen:
            seen.add(x[0])
            lines.append(f"- {x[0]}: \"{x[3]}\" -> \"{x[4]}\"")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main(args):
    base = load_base(args.reference)
    solved = {(s, t) for (s, t, e), r in base.items() if r["success"]}
    jobs = [{"suite": s, "task_id": t, "episode": e, "attempt": 0, "phase": "test", "method": "base-registry-instruction",
             "instruction_source": "registry", "decision": {**decode("noise", np.zeros(8)), "client_noise": True}}
            for (s, t, e) in sorted(base) if e in args.episodes and (not args.only_solved or (s, t) in solved)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = ({(r["suite"], r["task_id"], r["episode"]) for r in (json.loads(l) for l in path.read_text().splitlines())}
            if path.exists() else set())
    todo = [j for j in jobs if (j["suite"], j["task_id"], j["episode"]) not in done]
    print(json.dumps({"jobs": len(jobs), "remaining": len(todo)}), flush=True)
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    try:
        for offset in range(0, len(todo), args.batch_size):
            batch = run_episodes(pool, client, todo[offset:offset + args.batch_size])
            with path.open("a", encoding="utf-8") as f:
                for r in batch:
                    r.pop("first_features", None)
                    r.pop("eef_path", None)
                    f.write(json.dumps(r) + "\n")
            print(json.dumps({"done": len(done) + offset + len(batch), "of": len(jobs),
                              "successes": sum(r["success"] for r in batch)}), flush=True)
    finally:
        pool.close()
    write_report(out, base, args.only_solved)
    (out / "completion.json").write_text(json.dumps({"episodes": len(path.read_text().splitlines())}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", default="runs/pro-task-noise")
    p.add_argument("--episodes", type=int, nargs="+", default=[30, 31])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--only-solved", action="store_true",
                   help="only tasks where the BDDL-instruction base succeeded at least once on held-out states")
    p.add_argument("--output", default="runs/pro-task-instruction-check")
    main(p.parse_args())
