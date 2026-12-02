"""Score knob_bench.py trials by how fast they find valuable success data.

usage: knob_report.py <trial dir>   writes <trial dir>/report.md and refreshes <parent>/summary.md over every trial
                                    folder next to it (night_supervisor calls this after each stage)

Valuable = clean (no ejection; knob_bench already scores those as failures) and distinct: a success counts as new
only if its end-effector path differs from every earlier success of the trial by at least 2 cm RMS (paths resampled
to 20 points over normalized time). A search that keeps re-finding one success is not finding new training data.
1 cm and 4 cm thresholds are reported too, so the conclusion does not hinge on the threshold. Speed is measured
two ways: per 1,000 evaluations and per hour of wall-clock (the sum of the trial's round times on its PC).
"""
import json
import sys
from pathlib import Path

import numpy as np

THRESHOLDS = (0.01, 0.02, 0.04)
MARKS = (100, 250, 500, 1000)


def resample_path(path, n=20):
    p = np.asarray(path, dtype=np.float64)
    if len(p) == 1:
        return np.repeat(p, n, axis=0)
    t, s = np.linspace(0, 1, len(p)), np.linspace(0, 1, n)
    return np.stack([np.interp(s, t, p[:, k]) for k in range(3)], axis=1)


def distinct_count(paths, threshold):
    kept = []
    for p in paths:
        q = resample_path(p)
        if all(np.sqrt(((q - k) ** 2).sum(1).mean()) >= threshold for k in kept):
            kept.append(q)
    return len(kept)


def label(protocol):
    if protocol["method"] == "branch":
        name = "async resample" if protocol["p_fresh"] >= 1 else f"branch p_fresh={protocol['p_fresh']}"
        return name + ("" if protocol["temperature"] == 1.0 else f" s={protocol['temperature']}")
    if protocol["method"] == "resample":
        return "resample" + ("" if protocol["temperature"] == 1.0 else f" s={protocol['temperature']}")
    temp = " + temperature" if protocol["temperature"] == "knob" else (
        "" if protocol["temperature"] == 1.0 else f" s={protocol['temperature']}")
    stream = f" (stream {protocol['stream']})" if protocol.get("stream") else ""
    objective = "" if protocol.get("objective", "progress") == "progress" else f" {protocol['objective']}"
    basis = "" if protocol.get("basis_per_restart", True) else " same basis"
    blocks = f"x{protocol['phase_blocks']} phases" if protocol.get("phase_blocks", 1) > 1 else ""
    basis += f", restarts >= {protocol['min_restart_evals']}" if protocol.get("min_restart_evals") else ""
    return f"{protocol['method']}-{protocol['dirs']}{blocks}{temp}{objective}{basis}{stream}"


def score_trial(folder):
    folder = Path(folder)
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = [json.loads(l) for l in (folder / "episodes.jsonl").read_text().splitlines()] if \
        (folder / "episodes.jsonl").exists() else []
    rows.sort(key=lambda r: r["attempt"])
    if rows and "elapsed" in rows[-1]:  # branch_search: asynchronous rollouts, wall-clock since the start
        hours = max(r["elapsed"] for r in rows) / 3600
    else:
        seconds = {}
        for r in rows:
            seconds[r["round"]] = r.get("round_seconds", 0.0)
        hours = sum(seconds.values()) / 3600
    wins = [r for r in rows if r["success"]]
    paths = [r["eef_path"] for r in wins]
    first = next((r["attempt"] + 1 for r in rows if r["success"]), None)
    best, curve = -np.inf, {}
    for r in rows:
        best = max(best, r["score"])
        if r["attempt"] + 1 in MARKS:
            curve[r["attempt"] + 1] = round(best, 3)
    distinct = {t: distinct_count(paths, t) for t in THRESHOLDS}
    n = len(rows)
    return {"trial": folder.name, "scene": protocol["scene"], "arm": label(protocol), "evaluations": n,
            "complete": (folder / "completion.json").exists(), "hours": round(hours, 2), "successes": len(wins),
            "distinct": distinct, "first_success": first, "ejections": sum(bool(r.get("ejected")) for r in rows),
            "sim_steps": int(sum(r["steps"] for r in rows)), "best_score": round(best, 3) if rows else None,
            "best_curve": curve, "restarts": max([r["restart"] for r in rows], default=0),
            "distinct_per_1000": round(1000 * distinct[0.02] / n, 1) if n else None,
            "distinct_per_hour": round(distinct[0.02] / hours, 1) if hours else None}


def table(results):
    lines = ["| Scene | Arm | Evals | Hours | Successes | Distinct (1 / 2 / 4 cm) | Distinct per 1,000 | Distinct per hour "
             "| First success | Best score at 100 / 250 / 500 / 1000 | Restarts |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|"]
    for s in sorted(results, key=lambda s: (s["scene"], s["arm"])):
        d = s["distinct"]
        curve = " / ".join(str(s["best_curve"].get(m, s["best_curve"].get(str(m), "-"))) for m in MARKS)
        lines.append(f"| {s['scene']} | {s['arm']}{'' if s['complete'] else ' (running)'} | {s['evaluations']} | "
                     f"{s['hours']} | {s['successes']} | {d[0.01]} / {d[0.02]} / {d[0.04]} | {s['distinct_per_1000']} | "
                     f"{s['distinct_per_hour']} | {s['first_success'] or '-'} | {curve} | {s['restarts']} |")
    return lines


def main(trial):
    trial = Path(trial)
    if (trial / "protocol.json").exists():  # the probe stage has none: only the summary is refreshed
        one = score_trial(trial)
        (trial / "report.md").write_text("\n".join([f"# Knob trial {one['trial']}", ""] + table([one])) + "\n",
                                         encoding="utf-8")
    results = [score_trial(f) for f in sorted(trial.parent.iterdir()) if (f / "protocol.json").exists()]
    lines = ["# Knob benchmark summary", "",
             "Valuable success data per unit of compute. Distinct = end-effector path at least 2 cm RMS from every "
             "earlier success of the trial (1 and 4 cm shown too); ejections never count. Hours = the trial's own "
             "round times on its PC.", ""] + table(results)
    (trial.parent / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (trial.parent / "summary.json").write_text(json.dumps(results, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
