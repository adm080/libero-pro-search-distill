"""Summarize completed preregistered runs, including paired uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load_run(path):
    path = Path(path)
    if not (path / "completion.json").exists():
        raise ValueError(f"Run is incomplete: {path}")
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    protocol = json.loads((path / "protocol.json").read_text())
    assert len(rows) == len(protocol["plan"]["jobs"])
    return rows, protocol


def wilson(successes, n):
    p = successes / n
    z = 1.959963984540054
    center = (p + z*z/(2*n)) / (1+z*z/n)
    width = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1+z*z/n)
    return [float(center-width), float(center+width)]


def family_names():
    p = ROOT / "evidence/libero/environment-smoke.json"
    return [r["task"] for r in json.loads(p.read_text())["tasks"]]


def cluster(row, families):
    matches = [f for f in families if row["task"].startswith(f)]
    return row["suite"], max(matches, key=len) if matches else row["task"]


def paired(base, method, families):
    key = lambda r: (r["suite"], r["task_id"], r["episode"], r["seed"])
    b = {key(r): r for r in base}
    m = {key(r): r for r in method}
    assert b.keys() == m.keys(), "Different evaluation episodes"
    groups, wins, losses, mismatches = defaultdict(list), 0, 0, 0
    for k, row in b.items():
        other = m[k]
        mismatches += row["initial_observation_sha256"] != other["initial_observation_sha256"]
        assert row["initial_state_sha256"] == other["initial_state_sha256"]
        d = int(other["success"]) - int(row["success"])
        groups[cluster(row, families)].append(d)
        wins += d == 1
        losses += d == -1
    # Resample complete original-task families, preserving correlated variants.
    counts = np.asarray([len(v) for v in groups.values()])
    totals = np.asarray([sum(v) for v in groups.values()])
    rng = np.random.default_rng(20261018)
    ix = rng.integers(0, len(counts), size=(10000, len(counts)))
    boot = totals[ix].sum(axis=1) / counts[ix].sum(axis=1)
    return {"episodes": len(b), "rescued": wins, "regressed": losses,
            "success_rate_difference": float((wins-losses)/len(b)),
            "task_cluster_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
            "clusters": len(counts), "initial_observation_mismatches": int(mismatches),
            "paired_visual_observations_identical": mismatches == 0}


def main(args):
    runs = {}
    report = {"runs": {}, "paired_comparisons": {}}
    for name in args.runs:
        rows, protocol = load_run(name)
        benchmark, method = protocol["plan"]["benchmark"], protocol["method"]
        runs[(benchmark, method)] = rows, protocol
        counts = defaultdict(list)
        for r in rows:
            counts[r["suite"]].append(r["success"])
            if r.get("category"):
                counts[r["category"]].append(r["success"])
        report["runs"][benchmark + "/" + method] = {
            "path": str(Path(name).resolve()), "episodes": len(rows),
            "plan_label": protocol["plan"].get("label", "registered benchmark evaluation"),
            "memory_config": protocol.get("memory_config"),
            "successes": sum(r["success"] for r in rows),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "by_group": {g: {"episodes": len(v), "successes": sum(v), "success_rate": float(np.mean(v)),
                              "descriptive_binomial_wilson_95ci": wilson(sum(v), len(v))} for g, v in counts.items()},
            "mean_memory_gate": float(np.mean([r["mean_gate"] for r in rows])),
            "mean_correction_norm": float(np.mean([r["mean_correction_norm"] for r in rows]))}
    families = family_names()
    for (benchmark, method), (rows, protocol) in runs.items():
        if method == "base" or (benchmark, "base") not in runs:
            continue
        base, base_protocol = runs[(benchmark, "base")]
        for field in ["plan_sha256", "batch_size", "seed", "max_steps", "replan_steps", "model", "source_sha256"]:
            assert protocol[field] == base_protocol[field], f"Unmatched protocol: {field}"
        report["paired_comparisons"][benchmark + "/" + method] = paired(base, rows, families)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2))
    text = ["# Pretrained policy and RBF memory results", "", "Only completed evaluation runs appear below.", "",
            "| Benchmark / method | Successes | Success rate |", "|---|---:|---:|"]
    if any("integration" in r["plan_label"] for r in report["runs"].values()):
        text[3:3] = ["**Small integration check only. These rates are not benchmark estimates.**", ""]
    for key, result in report["runs"].items():
        text.append(f"| {key} | {result['successes']}/{result['episodes']} | {100*result['success_rate']:.2f}% |")
    if any((r["memory_config"] or {}).get("ablation") for r in report["runs"].values()):
        text += ["", "Nearest-neighbor results here use the separately frozen positive-strength ablation, selected using validation data only. The unrestricted selector chose zero correction (base-policy fallback)."]
    text += ["", "Paired changes use the same official initial states and per-query noise seeds. Confidence intervals resample complete original-task families (10,000 bootstrap draws).", ""]
    for key, result in report["paired_comparisons"].items():
        lo, hi = result["task_cluster_bootstrap_95ci"]
        text.append(f"- {key}: {100*result['success_rate_difference']:+.2f} percentage points "
                    f"(95% task-cluster bootstrap CI {100*lo:+.2f} to {100*hi:+.2f}); "
                    f"{result['rescued']} rescued, {result['regressed']} regressed; "
                    f"{result['initial_observation_mismatches']} starting-observation mismatches.")
    text += ["", "LIBERO-Plus is a prespecified 280-variant stratified sample, not its complete 10,030-variant leaderboard. "
             "This is one evaluation seed; no state-of-the-art or statistically reliable improvement claim follows from a point estimate alone.", ""]
    dest.with_suffix(".md").write_text("\n".join(text))
    print(json.dumps({k: {f: v[f] for f in ['episodes','successes','success_rate']} for k,v in report['runs'].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="reports/benchmark-results")
    main(parser.parse_args())
