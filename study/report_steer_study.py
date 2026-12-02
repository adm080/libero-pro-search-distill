"""Report for the steering study: held-out success per arm, paired changes, adaptation curves."""
import argparse
import json
from pathlib import Path

import numpy as np

PUBLISHED_POSITION = {  # LIBERO-PRO README, "Pos" columns (normalized success)
    "pi0.5": {"libero_goal": .38, "libero_spatial": .20, "libero_10": .08, "libero_object": .17},
    "pi0": {"libero_goal": 0, "libero_spatial": 0, "libero_10": 0, "libero_object": 0},
    "OpenVLA": {"libero_goal": 0, "libero_spatial": 0, "libero_10": 0, "libero_object": 0},
    "MolmoAct": {"libero_goal": 0, "libero_spatial": 0, "libero_10": 0, "libero_object": .06},
    "NORA": {"libero_goal": 0, "libero_spatial": 0, "libero_10": 0, "libero_object": 0},
    "x-VLA": {"libero_goal": .01, "libero_spatial": 0, "libero_10": 0, "libero_object": .02},
}
PUBLISHED_TASK = {"pi0.5": {"libero_goal": 0, "libero_spatial": .01, "libero_10": .01, "libero_object": .01}}


def base_suite(s):
    for b in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        if s.startswith(b):
            return b
    return s


def bootstrap_diff(pairs, draws=10000, seed=0):
    """pairs: {task: [(a, b), ...]}; resample tasks; returns mean diff b-a and 95% CI."""
    rng = np.random.default_rng(seed)
    tasks = list(pairs)
    diffs = np.array([np.mean([b - a for a, b in pairs[t]]) for t in tasks])
    weights = np.array([len(pairs[t]) for t in tasks], dtype=float)
    point = float(np.sum(diffs * weights) / weights.sum())
    samples = []
    for _ in range(draws):
        ix = rng.integers(0, len(tasks), len(tasks))
        samples.append(np.sum(diffs[ix] * weights[ix]) / weights[ix].sum())
    return point, [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


ARM_COLORS = {"base": "#8a8985", "dycors-memory": "#2a78d6", "random-memory": "#eb6834", "residual": "#1baf7a"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def plot(run, test, adapt, methods, suites, published):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # report still works without figures
        print("no figures:", exc)
        return []
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE})
    files = []
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    labels = [s.replace("libero_", "").replace("_swap", "").replace("_task", "") for s in suites] + ["overall"]
    width = 0.8 / max(len(methods), 1)
    for j, m in enumerate(methods):
        rates = []
        for s in suites + ["overall"]:
            rs = [r for r in test if r["method"] == m and (s == "overall" or r["suite"] == s)]
            rates.append(100 * np.mean([r["success"] for r in rs]) if rs else np.nan)
        xs = np.arange(len(labels)) + (j - (len(methods) - 1) / 2) * width
        ax.bar(xs, rates, width * 0.92, color=ARM_COLORS.get(m, "#6250d6"), label=m, zorder=2)
    if published:
        for i, s in enumerate(suites):
            v = published.get(base_suite(s))
            if v is not None:
                ax.hlines(100 * v, i - 0.42, i + 0.42, colors=INK, linestyles=(0, (3, 2)), linewidth=1.2, zorder=3)
        v = np.mean([published[base_suite(s)] for s in suites if base_suite(s) in published])
        ax.hlines(100 * v, len(suites) - 0.42, len(suites) + 0.42, colors=INK, linestyles=(0, (3, 2)),
                  linewidth=1.2, zorder=3, label="published π0.5 (LIBERO-PRO)")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("held-out success (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=9, labelcolor=INK2, loc="upper right")
    ax.set_title("Frozen π0.5 on LIBERO-PRO: first-attempt success on held-out starting states", color=INK, fontsize=11)
    fig.tight_layout()
    path = run / "heldout-success.png"
    fig.savefig(path)
    plt.close(fig)
    files.append(path.name)
    arms = sorted({r["method"] for r in adapt})
    if arms:
        fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
        for m in arms:
            rs = [r for r in adapt if r["method"] == m]
            attempts = sorted({r["attempt"] for r in rs})
            # Fraction of tasks solved at least once within the first k attempts.
            tasks = sorted({(r["suite"], r["task_id"]) for r in rs})
            first = {}
            for r in rs:
                if r["success"]:
                    t = (r["suite"], r["task_id"])
                    first[t] = min(first.get(t, 10**9), r["attempt"])
            ys = [100 * sum(1 for t in tasks if first.get(t, 10**9) <= k) / len(tasks) for k in attempts]
            color = ARM_COLORS.get(m + "-memory", "#6250d6")
            ax.plot([k + 1 for k in attempts], ys, color=color, linewidth=2, label=m, zorder=3)
            ax.annotate(m, (attempts[-1] + 1, ys[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK2, fontsize=9, va="center")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("adaptation attempts per task (attempt 1 is the unmodified policy)")
        ax.set_ylabel("tasks solved at least once (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
        ax.set_title("Search efficiency during adaptation", color=INK, fontsize=11)
        fig.tight_layout()
        path = run / "adaptation-curve.png"
        fig.savefig(path)
        plt.close(fig)
        files.append(path.name)
    return files


def main(args):
    run = Path(args.run)
    rows = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines()]
    protocol = json.loads((run / "protocol.json").read_text())
    test = [r for r in rows if r["phase"] == "test"]
    adapt = [r for r in rows if r["phase"] == "adapt"]
    methods = [m for m in protocol["methods_test"] if any(r["method"] == m for r in test)]
    suites = [s for s in protocol["suites"] if any(r["suite"] == s for r in test)]
    lines = [f"# Steering frozen pi0.5 on LIBERO-PRO ({protocol['lever']} lever)", "",
             f"Run: `{run.name}`. Adaptation budget {protocol['budget']} episodes per task on starting states "
             f"{protocol['adapt_episodes'][0]}-{protocol['adapt_episodes'][-1]}; held-out test on states "
             f"{protocol['test_episodes'][0]}-{protocol['test_episodes'][-1]}, identical seeds for every arm.", ""]
    table = {}
    lines += ["## Held-out success (first attempt, frozen memory)", "",
              "| Suite | " + " | ".join(methods) + " | published pi0.5 |",
              "|---|" + "---:|" * (len(methods) + 1)]
    for s in suites + ["overall"]:
        cells = []
        for m in methods:
            rs = [r for r in test if r["method"] == m and (s == "overall" or r["suite"] == s)]
            if rs:
                k = sum(r["success"] for r in rs)
                cells.append(f"{k}/{len(rs)} ({100 * k / len(rs):.1f}%)")
                table.setdefault(s, {})[m] = {"successes": k, "episodes": len(rs)}
            else:
                cells.append("-")
        pub = PUBLISHED_POSITION["pi0.5"] if "swap" in (suites[0] if suites else "") else PUBLISHED_TASK["pi0.5"]
        ref = f"{100 * np.mean([pub[base_suite(x)] for x in suites]):.1f}%" if s == "overall" else f"{100 * pub.get(base_suite(s), float('nan')):.0f}%"
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {ref} |")
    lines += ["", "Published pi0.5 numbers are the LIBERO-PRO README's (all initial states, its own evaluation stack); "
              "our base arm is the same checkpoint family run here, on the held-out subset.", ""]
    paired = {}
    base = {(r["suite"], r["task_id"], r["episode"]): r["success"] for r in test if r["method"] == "base"}
    lines += ["## Paired change versus base (same starting states and seeds)", "",
              "| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |", "|---|---:|---|---:|---:|"]
    for m in methods:
        if m == "base":
            continue
        pairs, rescued, regressed = {}, 0, 0
        for r in test:
            if r["method"] != m:
                continue
            k = (r["suite"], r["task_id"], r["episode"])
            if k in base:
                pairs.setdefault((r["suite"], r["task_id"]), []).append((float(base[k]), float(r["success"])))
                rescued += (not base[k]) and r["success"]
                regressed += base[k] and not r["success"]
        if pairs:
            point, ci = bootstrap_diff(pairs)
            paired[m] = {"diff": point, "ci95": ci, "rescued": rescued, "regressed": regressed,
                         "tasks": len(pairs), "episodes": sum(len(v) for v in pairs.values())}
            lines.append(f"| {m} | {100 * point:+.1f} | {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f} | {rescued} | {regressed} |")
    lines += ["", "## Adaptation phase (episodes on adaptation states)", "",
              "| Arm | Suite | Successes | Tasks with >=1 success |", "|---|---|---:|---:|"]
    curves = {}
    for m in sorted({r["method"] for r in adapt}):
        for s in suites:
            rs = [r for r in adapt if r["method"] == m and r["suite"] == s]
            if not rs:
                continue
            solved = len({r["task_id"] for r in rs if r["success"]})
            lines.append(f"| {m} | {s} | {sum(r['success'] for r in rs)}/{len(rs)} | {solved}/{len({r['task_id'] for r in rs})} |")
            by_attempt = {}
            for r in rs:
                by_attempt.setdefault(r["attempt"], []).append(r["success"])
            curves.setdefault(m, {})[s] = {int(a): float(np.mean(v)) for a, v in sorted(by_attempt.items())}
    gates = {}
    for m in methods:
        rs = [r for r in test if r["method"] == m and r.get("proposal", {}).get("gate")]
        if rs:
            gates[m] = {g: sum(r["proposal"]["gate"] == g for r in rs) for g in {r["proposal"]["gate"] for r in rs}}
    if gates:
        lines += ["", "## Deployment gate (test)", ""] + [f"- {m}: {json.dumps(g)}" for m, g in gates.items()]
    task_rows = sorted({(r["suite"], r["task_id"]) for r in test})
    if task_rows:
        adapt_arms = sorted({r["method"] for r in adapt})
        lines += ["", "## Per task", "",
                  "| Suite | Task | Instruction | " + " | ".join(f"{m} (test)" for m in methods) + " | "
                  + " | ".join(f"{m} (adapt)" for m in adapt_arms) + " |",
                  "|---|---:|---|" + "---:|" * (len(methods) + len(adapt_arms))]
        for s, t in task_rows:
            rs = [r for r in test if r["suite"] == s and r["task_id"] == t]
            cells = []
            for m in methods:
                mm = [r["success"] for r in rs if r["method"] == m]
                cells.append(f"{sum(mm)}/{len(mm)}" if mm else "-")
            for m in adapt_arms:
                mm = [r["success"] for r in adapt if r["method"] == m and r["suite"] == s and r["task_id"] == t]
                cells.append(f"{sum(mm)}/{len(mm)}" if mm else "-")
            name = rs[0]["instruction"][:60]
            lines.append(f"| {s.replace('libero_', '')} | {t} | {name} | " + " | ".join(cells) + " |")
    is_position = bool(suites) and all("swap" in s for s in suites)
    figures = plot(run, test, adapt, methods, suites, PUBLISHED_POSITION["pi0.5"] if is_position else PUBLISHED_TASK["pi0.5"])
    if figures:
        lines += ["", "## Figures", ""] + [f"![{f}]({f})" for f in figures]
    lines += ["", "One evaluation seed; held-out starting states only. Memory never sees test outcomes."]
    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (run / "report.json").write_text(json.dumps({"table": table, "paired": paired, "adaptation_curves": curves,
                                                 "gates": gates, "published": PUBLISHED_POSITION}, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    main(p.parse_args())
