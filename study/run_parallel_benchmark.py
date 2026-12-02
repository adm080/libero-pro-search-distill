"""Community benchmark runner with four independent simulator workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import imageio.v2 as imageio

from benchmark_runtime import ROOT, MAX_STEPS
from benchmark_workers import SimulationPool
from policy_client import PolicyClient
from rbf_memory import RBFMemory
from run_benchmark import sample_seed


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    plan_path, out = Path(args.plan), Path(args.output)
    plan = json.loads(plan_path.read_text())
    client = PolicyClient(args.port)
    memory = RBFMemory(args.memory, args.method) if args.method != "base" else None
    out.mkdir(parents=True, exist_ok=args.resume)
    protocol = {"plan": plan, "plan_sha256": sha(plan_path), "method": args.method,
                "memory_manifest_sha256": memory.hash if memory else None,
                "memory_config": memory.config if memory else None,
                "batch_size": args.batch_size, "seed": args.seed, "replan_steps": 10,
                "settle_steps": 10, "max_steps": MAX_STEPS,
                "simulation": "independent spawned processes, unchanged upstream hard reset and physics",
                "simulator_seed": "reset NumPy / Python / env seed per episode to the declared evaluation seed",
                "batching": "constant batch shape, completed slots padded; separate seeded noise per example",
                "language": "unchanged upstream task.language, including upstream Plus variant suffixes",
                "success": "unmodified env.step done / BDDL predicates",
                "model": {k:v for k,v in client.metadata.items() if k not in {"status", "load_seconds"}},
                "source_revisions": json.loads((ROOT/"source-revisions.json").read_text()),
                "source_sha256": {n: sha(ROOT/n) for n in ["run_parallel_benchmark.py", "benchmark_workers.py",
                    "run_batched_benchmark.py", "run_benchmark.py", "benchmark_runtime.py", "rbf_memory.py",
                    "policy_client.py", "pi05_policy.py", "serve_policy.py"]}}
    p = out / "protocol.json"
    if p.exists():
        assert json.loads(p.read_text()) == protocol, "Resume protocol changed"
    else:
        p.write_text(json.dumps(protocol, indent=2))
    rows_path = out/"episodes.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()] if rows_path.exists() else []
    completed = {(r["suite"],r["task_id"],r["episode"]) for r in rows}
    assert len(completed) == len(rows)
    jobs = [j for j in plan["jobs"] if (j["suite"],j["task_id"],j["episode"]) not in completed]
    pool = SimulationPool(args.batch_size, plan["benchmark"])
    started = time.perf_counter()
    try:
        for offset in range(0, len(jobs), args.batch_size):
            group = jobs[offset:offset+args.batch_size]
            prepared = pool.call("prepare", {i:(j,args.seed) for i,j in enumerate(group)})
            observed = {i:r["observation"] for i,r in prepared.items()}
            traces = {i:{k:[] for k in ["states","actions","rewards","features","base_chunks","used_chunks",
                                        "query_steps","query_seconds","memory_log","frames"]} for i in prepared}
            success = {i:False for i in prepared}
            batch_started = time.perf_counter()
            for step in range(0, max(MAX_STEPS[j["suite"]] for j in group), 10):
                active = [i for i,j in enumerate(group) if not success[i] and step < MAX_STEPS[j["suite"]]]
                if not active:
                    break
                batch = {k:np.stack([observed[i if i in active else active[0]][k] for i in range(args.batch_size)])
                         for k in ["image","wrist_image","state"]}
                prompts = [prepared[i if i in active else active[0]]["instruction"] for i in range(args.batch_size)]
                seeds = [sample_seed(args.seed,group[i]["suite"],group[i]["task_id"],group[i]["episode"],step)
                         if i in active else 0 for i in range(args.batch_size)]
                pred = client.infer(batch, prompts, seeds)
                chunks = {}
                for i in active:
                    chunk = pred["actions"][i]
                    meta = {"gate":0.,"distance":None,"correction_norm":0.}
                    if memory:
                        chunk,meta = memory.apply(chunk,pred["features"][i],observed[i]["state"],prompts[i])
                    chunks[i]=chunk
                    trace=traces[i]
                    for key,value in [("features",pred["features"][i]),("base_chunks",pred["actions"][i]),
                                      ("used_chunks",chunk),("query_steps",step),
                                      ("query_seconds",float(pred["inference_seconds"])),("memory_log",meta)]:
                        trace[key].append(value)
                for tick in range(10):
                    moving=[i for i in active if not success[i] and step+tick < MAX_STEPS[group[i]["suite"]]]
                    for i in moving:
                        traces[i]["states"].append(observed[i]["state"])
                        traces[i]["actions"].append(chunks[i][tick])
                        if group[i]["episode"] < args.video_episodes:
                            traces[i]["frames"].append(np.concatenate([observed[i]["image"],observed[i]["wrist_image"]],axis=1))
                    results=pool.call("step",{i:chunks[i][tick] for i in moving})
                    for i,result in results.items():
                        observed[i]=result["observation"]
                        success[i]=result["success"]
                        traces[i]["rewards"].append(result["reward"])
            for i,job in enumerate(group):
                trace=traces[i]
                dest=out/f"{job['suite']}-task{job['task_id']:04d}-episode{job['episode']:03d}"
                np.savez_compressed(str(dest)+".npz", **{k:np.asarray(trace[k]) for k in
                    ["states","actions","rewards","base_chunks","used_chunks","query_steps","query_seconds"]},
                    context_features=np.asarray(trace["features"]),initial_state=prepared[i]["initial_state"],success=success[i])
                if trace["frames"]:
                    imageio.mimsave(str(dest)+".mp4",trace["frames"],fps=20,macro_block_size=16)
                Path(str(dest)+"-memory.json").write_text(json.dumps(trace["memory_log"]))
                row={**job,"task":prepared[i]["task"],"instruction":prepared[i]["instruction"],"seed":args.seed,
                     "method":args.method,"success":success[i],"steps":len(trace["actions"]),"queries":len(trace["features"]),
                     "seconds_in_batch":time.perf_counter()-batch_started,
                     "initial_observation_sha256":prepared[i]["initial_observation_sha256"],
                     "initial_state_sha256":hashlib.sha256(prepared[i]["initial_state"].tobytes()).hexdigest(),
                     "trajectory":dest.name+".npz","mean_gate":float(np.mean([m["gate"] for m in trace["memory_log"]])),
                     "mean_correction_norm":float(np.mean([m["correction_norm"] for m in trace["memory_log"]]))}
                with rows_path.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(row)+"\n")
                rows.append(row)
                print(json.dumps({"completed":len(rows),"total":len(plan["jobs"]),**row}),flush=True)
            (out/"progress.json").write_text(json.dumps({"episodes":len(rows),"total":len(plan["jobs"]),
                "successes":sum(r["success"] for r in rows),"seconds_this_session":time.perf_counter()-started},indent=2))
    finally:
        pool.close()
    assert len(rows)==len(plan["jobs"])
    result={"episodes":len(rows),"successes":sum(r["success"] for r in rows),
            "success_rate":float(np.mean([r["success"] for r in rows])),
            "seconds_this_session":time.perf_counter()-started,"protocol_sha256":sha(p)}
    (out/"completion.json").write_text(json.dumps(result,indent=2))
    print("COMPLETE "+json.dumps(result),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--method",choices=["base","nearest","rbf"],default="base")
    parser.add_argument("--memory",default="memory/rbf-v1")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--video-episodes",type=int,default=0)
    parser.add_argument("--resume",action="store_true")
    main(parser.parse_args())
