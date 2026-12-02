"""Report for the v2 follow-up, paired with the reference run's held-out arms."""
import argparse
import json
from pathlib import Path

import numpy as np

from report_steer_study import bootstrap_diff, PUBLISHED_POSITION, base_suite


def main(args):
    run, ref = Path(args.run), Path(args.reference)
    rows = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines()]
    refrows = [json.loads(l) for l in (ref / "episodes.jsonl").read_text().splitlines()]
    test = [r for r in rows if r["phase"] == "test"]
    adapt = [r for r in rows if r["phase"] == "adapt"]
    reftest = [r for r in refrows if r["phase"] == "test"]
    suites = [s for s in json.loads((run / "protocol.json").read_text())["suites"] if any(r["suite"] == s for r in test)]
    key = lambda r: (r["suite"], r["task_id"], r["episode"])
    v2 = {key(r): r for r in test}
    arms = {m: {key(r): r for r in reftest if r["method"] == m} for m in ["base", "dycors-memory", "random-memory", "residual"]}
    lines = ["# v2 outcome memory on LIBERO-PRO Position (replicated identity, confirmation, early stop, posterior gate)", "",
             f"Run `{run.name}`, paired with `{ref.name}` (same held-out starting states 30-39 and seeds). "
             "Only episodes present in both runs are compared.", "",
             "| Suite | base | v1 dycors-memory | v1 random-memory | v1 residual | **v2 dycors2-memory** | published pi0.5 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    table = {}
    for s in suites + ["overall"]:
        ks = [k for k in v2 if (s == "overall" or k[0] == s) and k in arms["base"]]
        cells = []
        for m in ["base", "dycors-memory", "random-memory", "residual"]:
            k_ok = sum(arms[m][k]["success"] for k in ks if k in arms[m])
            cells.append(f"{k_ok}/{len(ks)}")
        k2 = sum(v2[k]["success"] for k in ks)
        cells.append(f"**{k2}/{len(ks)}**")
        pub = (np.mean([PUBLISHED_POSITION['pi0.5'][base_suite(x)] for x in suites]) if s == "overall"
               else PUBLISHED_POSITION["pi0.5"][base_suite(s)])
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {100 * pub:.0f}% |")
        table[s] = {"episodes": len(ks), "v2": k2, **{m: sum(arms[m][k]["success"] for k in ks if k in arms[m])
                                                       for m in arms}}
    lines += ["", "## Paired change versus base", "", "| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |",
              "|---|---:|---|---:|---:|"]
    paired = {}
    for name, source in [("v2 dycors2-memory", v2), ("v1 dycors-memory", arms["dycors-memory"]),
                         ("v1 random-memory", arms["random-memory"])]:
        pairs, rescued, regressed = {}, 0, 0
        for k in v2:
            if k in arms["base"] and k in source:
                b, a = arms["base"][k]["success"], source[k]["success"]
                pairs.setdefault(k[:2], []).append((float(b), float(a)))
                rescued += (not b) and a
                regressed += b and not a
        if pairs:
            point, ci = bootstrap_diff(pairs)
            paired[name] = {"diff": point, "ci95": ci, "rescued": rescued, "regressed": regressed}
            lines.append(f"| {name} | {100 * point:+.1f} | {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f} | {rescued} | {regressed} |")
    zero = [k for k, r in v2.items() if np.allclose(r["u"], 0) and k in arms["base"]]
    same = sum(v2[k]["success"] == arms["base"][k]["success"] and v2[k]["steps"] == arms["base"][k]["steps"] for k in zero)
    gates = {}
    for r in test:
        g = r["proposal"].get("gate")
        gates[g] = gates.get(g, 0) + 1
    spent = {s: len([r for r in adapt if r["suite"] == s]) for s in suites}
    lines += ["", "## Checks and cost", "",
              f"- Determinism: {same}/{len(zero)} v2 test episodes that kept x = 0 reproduced the reference base outcome and step count.",
              f"- Deployment gate: {json.dumps(gates)}.",
              f"- Adaptation episodes spent per suite (v1 spent 200 per suite and arm): {json.dumps(spent)}.",
              "", "Registered before any v2 outcome; base outcomes reused from the reference run (see protocol.json)."]
    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (run / "report.json").write_text(json.dumps({"table": table, "paired": paired, "gates": gates,
                                                 "determinism": [same, len(zero)], "adapt_spent": spent}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--reference", default="runs/pro-position-noise")
    main(p.parse_args())
