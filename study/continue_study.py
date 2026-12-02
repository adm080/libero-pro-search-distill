"""Complete the finite registered study, stopping visibly on any failed stage.

The model server, demonstration extraction and base LIBERO evaluation have
already been started. This supervisor waits for those artifacts, fits memory,
then runs all prespecified comparisons. No hyperparameters use test results.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parent
POLICY = ROOT / ".venv-policy/Scripts/python.exe"
SIM = ROOT / ".venv-sim/Scripts/python.exe"
STATUS = ROOT / "study-status.json"


def status(stage, **kwargs):
    payload = {"stage": stage, "updated_unix": time.time(), **kwargs}
    STATUS.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload), flush=True)


def wait_artifact(path, stage, progress_path):
    status(stage, waiting_for=str(path.relative_to(ROOT)))
    last_change = time.monotonic()
    previous = None
    while not path.exists():
        with urllib.request.urlopen("http://127.0.0.1:8765", timeout=10) as response:
            assert response.status == 200
        current = progress_path.stat().st_mtime if progress_path.exists() else None
        if current != previous:
            previous = current
            last_change = time.monotonic()
        if time.monotonic() - last_change > 900:
            raise RuntimeError(f"No progress for 15 minutes while waiting for {path}")
        time.sleep(10)


def run(stage, executable, arguments, log):
    status(stage, command=[str(executable), *arguments], log=log)
    with (ROOT / log).open("w", encoding="utf-8") as f:
        result = subprocess.run([str(executable), *arguments], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{stage} failed with exit code {result.returncode}; see {log}")


def main():
    wait_artifact(ROOT / "memory/demo-features/completion.json", "extracting_demonstrations",
                  ROOT / "build-memory-features.log")
    if not (ROOT / "memory/rbf-v1/offline-test.json").exists():
        run("fitting_memory", POLICY, ["-u", "fit_memory.py"], "fit-memory.log")
    if not (ROOT / "memory/nearest-positive-v1/manifest.json").exists():
        run("freezing_positive_nearest_ablation", POLICY, ["-u", "make_nearest_ablation.py"], "nearest-ablation.log")
    smoke_runs = []
    for method in ["base", "rbf", "nearest"]:
        directory = f"runs/memory-integration-{method}-8"
        if not (ROOT / directory / "completion.json").exists():
            command = ["-u", "run_parallel_benchmark.py", "--plan", "plans/memory-integration-8.json",
                       "--method", method, "--output", directory]
            if (ROOT / directory).exists():
                command.append("--resume")
            run(f"checking_memory_robot_{method}", SIM, command, f"memory-integration-{method}-8.log")
        smoke_runs.append(directory)
    run("summarizing_memory_integration", POLICY,
        ["summarize_results.py", *smoke_runs, "--output", "evidence/memory-integration/results"],
        "summarize-memory-integration.log")
    positive = "runs/memory-nearest-positive-integration-8"
    if not (ROOT / positive / "completion.json").exists():
        command = ["-u", "run_parallel_benchmark.py", "--plan", "plans/memory-integration-8.json",
                   "--method", "nearest", "--memory", "memory/nearest-positive-v1", "--output", positive]
        if (ROOT / positive).exists():
            command.append("--resume")
        run("checking_positive_nearest_ablation", SIM, command, "memory-nearest-positive-integration-8.log")
    run("summarizing_positive_integration", POLICY,
        ["summarize_results.py", smoke_runs[0], smoke_runs[1], positive,
         "--output", "evidence/memory-integration/positive-ablation-results"],
        "summarize-positive-integration.log")
    wait_artifact(ROOT / "runs/libero-base-parallel-2000/completion.json", "evaluating_base_libero",
                  ROOT / "runs/libero-base-parallel-2000/progress.json")
    completed = ["runs/libero-base-parallel-2000"]
    comparisons = [("libero", "rbf", "2000"), ("libero", "nearest", "2000"),
                   ("libero-plus", "base", "280"), ("libero-plus", "rbf", "280"),
                   ("libero-plus", "nearest", "280")]
    for benchmark, method, n in comparisons:
        directory = f"runs/{benchmark}-{method}-{n}"
        command = ["-u", "run_parallel_benchmark.py", "--plan", f"plans/{benchmark}-{n}.json",
                   "--method", method, "--output", directory]
        if method == "nearest":
            command += ["--memory", "memory/nearest-positive-v1"]
        if not (ROOT / directory / "completion.json").exists():
            if (ROOT / directory).exists():
                command.append("--resume")
            run(f"evaluating_{benchmark}_{method}", SIM, command, f"{benchmark}-{method}-{n}.log")
        completed.append(directory)
        run("summarizing", POLICY, ["summarize_results.py", *completed], "summarize-results.log")
    status("complete", completed_runs=completed, report="reports/benchmark-results.md")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        sys.exit(1)
