"""Register all task/initial-state choices before observing policy results."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

from benchmark_runtime import ROOT, SUITES, activate_benchmark


def main(args):
    vendor = activate_benchmark(args.benchmark)
    from libero.libero import benchmark
    jobs = []
    for name in SUITES:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name]()
        if args.benchmark == "libero":
            selected = [(i, None, None) for i in range(suite.n_tasks)]
        else:
            classification = json.loads((vendor / "libero/libero/benchmark/task_classification.json").read_text())
            indices = {t.name: i for i, t in enumerate(suite.tasks)}
            grouped = {}
            for record in classification[name]:
                grouped.setdefault(record["category"], []).append(record)
            selected = []
            for category, records in sorted(grouped.items()):
                records.sort(key=lambda r: hashlib.sha256(("20261018/" + r["name"]).encode()).hexdigest())
                if args.per_category:
                    records = records[:args.per_category]
                selected.extend((indices[r["name"]], category, r["difficulty_level"]) for r in records)
        for task, category, difficulty in selected:
            for episode in range(args.trials if args.benchmark == "libero" else 1):
                jobs.append({"suite": name, "task_id": task, "episode": episode,
                             "category": category, "difficulty": difficulty})
    plan = {"benchmark": args.benchmark, "trials_per_task": args.trials if args.benchmark == "libero" else 1,
            "subset_per_category_per_suite": args.per_category if args.benchmark == "libero_plus" else None,
            "selection": "all standard tasks; Plus variants ordered by fixed name hash before inference",
            "suites": SUITES, "jobs": jobs}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    print(json.dumps({"file": str(out), "episodes": len(jobs), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["libero", "libero_plus"], default="libero")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--per-category", type=int, default=0)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
