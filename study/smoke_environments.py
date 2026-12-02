"""Instantiate official tasks, load official states, and verify rendered observations."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time

from benchmark_runtime import ROOT, SUITES, activate_benchmark, create_env, policy_observation


def main(args):
    vendor = activate_benchmark(args.benchmark)
    import numpy as np
    from PIL import Image
    from libero.libero import benchmark
    out = ROOT / "evidence" / args.benchmark
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.suites:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name]()
        ids = range(suite.n_tasks) if args.all_tasks else [0]
        categories = {}
        if args.category_samples:
            assert args.benchmark == "libero_plus"
            classification = json.loads((vendor / "libero/libero/benchmark/task_classification.json").read_text())
            by_name = {task.name: i for i, task in enumerate(suite.tasks)}
            chosen = {}
            for record in classification[name]:
                chosen.setdefault(record["category"], by_name[record["name"]])
            categories = {index: category for category, index in chosen.items()}
            ids = list(categories)
        for task_id in ids:
            start = time.perf_counter()
            env, task = create_env(suite, task_id)
            try:
                initial = suite.get_task_init_states(task_id)
                env.reset()
                obs = env.set_init_state(initial[0])
                for _ in range(10):
                    obs, reward, done, info = env.step([0.] * 6 + [-1.])
                data = policy_observation(obs)
                assert data["image"].shape == (256, 256, 3)
                assert data["wrist_image"].shape == (256, 256, 3)
                assert data["image"].std() > 5 and data["wrist_image"].std() > 5
                assert data["state"].shape == (8,) and np.isfinite(data["state"]).all()
                row = {"suite": name, "task_id": task_id, "task": task.name,
                       "category": categories.get(task_id),
                       "instruction": task.language, "initial_states": len(initial),
                       "state_sha256": hashlib.sha256(np.asarray(initial[0]).tobytes()).hexdigest(),
                       "seconds": time.perf_counter() - start,
                       "image_std": float(data["image"].std()), "success_after_noop": bool(done)}
                if task_id == 0 or args.category_samples:
                    label = name + ("-" + categories[task_id].lower().replace(" ", "-") if args.category_samples else "")
                    np.savez_compressed(out / f"{label}-observation.npz", **data, prompt=task.language)
                    Image.fromarray(np.concatenate([data["image"], data["wrist_image"]], axis=1)).save(out / f"{label}.png")
                rows.append(row)
                print(json.dumps(row), flush=True)
                filename = "environment-categories.json" if args.category_samples else "environment-smoke.json"
                (out / filename).write_text(json.dumps({"vendor": str(vendor), "tasks": rows}, indent=2))
            finally:
                env.close()
    print(f"COMPLETE: {len(rows)} official tasks initialized, stepped, and rendered", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["libero", "libero_plus"], default="libero")
    parser.add_argument("--suites", nargs="+", default=SUITES)
    parser.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--category-samples", action="store_true")
    main(parser.parse_args())
