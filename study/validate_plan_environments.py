"""Check every selected variant's assets, reset and cameras without a policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from benchmark_workers import SimulationPool


def main(args):
    plan = json.loads(Path(args.plan).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    pool = SimulationPool(args.workers, plan["benchmark"])
    rows = []
    started = time.perf_counter()
    try:
        for offset in range(0, len(plan["jobs"]), args.workers):
            group = plan["jobs"][offset:offset+args.workers]
            result = pool.call("prepare", {i:(job,7) for i,job in enumerate(group)})
            for i, job in enumerate(group):
                obs = result[i]["observation"]
                for key in ["image", "wrist_image"]:
                    assert obs[key].shape == (256,256,3) and obs[key].dtype == np.uint8
                assert obs["state"].shape == (8,) and np.isfinite(obs["state"]).all()
                rows.append({**job, "task":result[i]["task"],
                             "initial_observation_sha256":result[i]["initial_observation_sha256"]})
            (out/"progress.json").write_text(json.dumps({"checked":len(rows),"total":len(plan["jobs"]),
                "seconds":time.perf_counter()-started},indent=2))
            print(json.dumps({"checked":len(rows),"total":len(plan["jobs"]),"seconds":time.perf_counter()-started}),flush=True)
    finally:
        pool.close()
    (out/"completion.json").write_text(json.dumps({"plan_sha256":hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),
        "checked":len(rows),"rows":rows,"seconds":time.perf_counter()-started},indent=2))
    print("COMPLETE",len(rows),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args())
