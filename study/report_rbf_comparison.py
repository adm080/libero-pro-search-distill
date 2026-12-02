"""Read-only matched comparison; snapshots partial runs without changing evaluation."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from summarize_results import family_names, paired

ROOT = Path(__file__).resolve().parent


def read_snapshot(directory):
    raw = (directory / "episodes.jsonl").read_bytes()
    # An active writer may have an incomplete last line. Use committed lines only.
    raw = raw[:raw.rfind(b"\n") + 1]
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    protocol = json.loads((directory / "protocol.json").read_text())
    return rows, protocol, hashlib.sha256(raw).hexdigest()


def key(row):
    return row["suite"], row["task_id"], row["episode"], row["seed"]


def main():
    base_dir = ROOT / "runs/libero-base-parallel-2000"
    rbf_dir = ROOT / "runs/libero-rbf-2000"
    base, bp, bsha = read_snapshot(base_dir)
    rbf, rp, rsha = read_snapshot(rbf_dir)
    fields = ["plan_sha256", "batch_size", "seed", "max_steps", "replan_steps",
              "settle_steps", "model", "source_sha256", "source_revisions"]
    for field in fields:
        assert bp[field] == rp[field], f"Unmatched protocol: {field}"
    assert bp["method"] == "base" and rp["method"] == "rbf"
    bm, rm = {key(r): r for r in base}, {key(r): r for r in rbf}
    assert len(bm) == len(base) and len(rm) == len(rbf)
    assert rm and rm.keys() <= bm.keys()
    matched_base = [bm[key(r)] for r in rbf]
    total = len(rp["plan"]["jobs"])
    complete = len(rbf) == total and (rbf_dir / "completion.json").exists()
    if complete:
        completion = json.loads((rbf_dir / "completion.json").read_text())
        assert completion["episodes"] == len(rbf)
        assert completion["successes"] == sum(r["success"] for r in rbf)
    groups = defaultdict(lambda: {"episodes": 0, "base_successes": 0,
                                  "rbf_successes": 0, "rescued": 0, "regressed": 0})
    mismatches = []
    for b, r in zip(matched_base, rbf):
        assert b["initial_state_sha256"] == r["initial_state_sha256"]
        if b["initial_observation_sha256"] != r["initial_observation_sha256"]:
            mismatches.append({"key": key(r), "instruction": r["instruction"],
                               "base_success": b["success"], "rbf_success": r["success"]})
        for group in [r["suite"], "Overall"]:
            g = groups[group]
            g["episodes"] += 1
            g["base_successes"] += int(b["success"])
            g["rbf_successes"] += int(r["success"])
            g["rescued"] += int(r["success"] and not b["success"])
            g["regressed"] += int(b["success"] and not r["success"])
    for g in groups.values():
        g["base_rate"] = g["base_successes"] / g["episodes"]
        g["rbf_rate"] = g["rbf_successes"] / g["episodes"]
        g["difference_pp"] = 100 * (g["rbf_rate"] - g["base_rate"])
    stats = paired(matched_base, rbf, family_names())
    exact = [(b, r) for b, r in zip(matched_base, rbf)
             if b["initial_observation_sha256"] == r["initial_observation_sha256"]]
    sensitivity = paired([b for b, r in exact], [r for b, r in exact], family_names())
    now = datetime.now(timezone.utc)
    folder = ROOT / "reports" / ("rbf-comparison-" + now.strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    report = {"created_utc": now.isoformat(), "complete": complete,
              "paired_episodes": len(rbf), "planned_episodes": total,
              "groups": dict(groups), "paired": stats,
              "initial_observation_mismatches": mismatches,
              "exact_observation_sensitivity": sensitivity,
              "verified_protocol_fields": fields, "memory_config": rp["memory_config"],
              "source_log_sha256": {"base_snapshot": bsha, "rbf_snapshot": rsha},
              "source_directories": {"base": str(base_dir), "rbf": str(rbf_dir)}}
    (folder / "comparison.json").write_text(json.dumps(report, indent=2))
    for name, rows in [("matched-base", matched_base), ("matched-rbf", rbf)]:
        (folder / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    names = {"libero_spatial": "Spatial", "libero_object": "Object",
             "libero_goal": "Goal", "libero_10": "Long / multiple steps", "Overall": "Overall"}
    text = ["# Baseline and RBF memory: matched robot trials", "",
            f"Snapshot: {now.isoformat()}. **{'Complete' if complete else 'Preliminary'}:** "
            f"{len(rbf):,}/{total:,} paired trials. Base weights and RBF configuration are frozen.", "",
            "| Task suite | Trials | Baseline success | RBF success | Change (percentage points) |",
            "|---|---:|---:|---:|---:|"]
    for name in names:
        if name not in groups:
            continue
        g = groups[name]
        text.append(f"| {names[name]} | {g['episodes']} | {g['base_successes']}/{g['episodes']} "
                    f"({100*g['base_rate']:.2f}%) | {g['rbf_successes']}/{g['episodes']} "
                    f"({100*g['rbf_rate']:.2f}%) | {g['difference_pp']:+.2f} |")
    lo, hi = stats["task_cluster_bootstrap_95ci"]
    text += ["", f"RBF rescued {stats['rescued']} baseline failures and regressed on "
             f"{stats['regressed']} baseline successes.", "",
             f"Paired change: {100*stats['success_rate_difference']:+.2f} percentage points; "
             f"95% task-cluster bootstrap interval {100*lo:+.2f} to {100*hi:+.2f} "
             "(10,000 resamples of original task families).", "",
             "This is one evaluation seed. An interval containing zero does not establish a reliable gain. "
             "LIBERO-Plus context-shift results are separate and are not included here.", ""]
    if not complete:
        text += ["This is a descriptive interim snapshot. Only trials completed by both methods are "
                 "compared; the remaining registered trials continue unchanged. Repeated interim "
                 "intervals are not sequentially adjusted significance tests.", ""]
    text += [f"All {len(rbf):,} official initial-state hashes match. "
             f"{len(mismatches)} combined starting-observation hash differs. "
             "The hash includes both RGB views and proprioception; the discrepancy's cause is not established.", "",
             f"Excluding those discrepancies leaves {sensitivity['episodes']:,} pairs and a change of "
             f"{100*sensitivity['success_rate_difference']:+.2f} percentage points. "
             "All trials remain in the primary result; this is a sensitivity check.", "",
             "Matched episode records and machine-readable statistics are saved beside this report.", ""]
    (folder / "comparison.md").write_text("\n".join(text), encoding="utf-8")
    print(json.dumps({"report": str(folder / "comparison.md"), "complete": complete,
                      "groups": dict(groups), "paired": stats, "mismatches": mismatches}, indent=2))


if __name__ == "__main__":
    main()
