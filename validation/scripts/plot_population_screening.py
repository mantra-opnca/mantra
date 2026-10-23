#!/usr/bin/env python3
"""Figures of the population screening campaign (issue #50).

`population-screening-progress`: what each policy version gained on the same fits (its missed
limits, its recoveries against its false certainties over every cell, and where its misses are).
`population-screening`: per scenario, the main policy's recovery and false certainty against the
information level, beside the previous main policy and `objective_only/1`, with the preregistered
floor and ceiling.

    python3 validation/scripts/plot_population_screening.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402

OBJECTIVE = "objective_only/1"
RANK = "condition_eigenvalue_only/1"


def versions(study):
    """The geometric versions the report ran, oldest first."""
    names = [p for p in study["protocol"]["policies"] if p.startswith("population_screening_policy/")]
    return sorted(names, key=lambda p: int(p.rsplit("/", 1)[1]))


def version_colors(names):
    """One hue, light to dark from the oldest version to the main one (their order is the point)."""
    ramp = LinearSegmentedColormap.from_list("versions", ["#1e4f66", ds.BLUE])
    return {name: ramp(i / max(len(names) - 1, 1)) for i, name in enumerate(names)}


def short(policy):
    if policy == OBJECTIVE:
        return "objective only"
    if policy == RANK:
        return "rank only"
    return f"v{policy.rsplit('/', 1)[1]}"


def totals(study, policy, name):
    return sum(c["policies"][policy][name]["count"] for s in study["scenarios"] for c in s["cells"])


def save(fig, layer, stem, mode):
    for ext in ("png", "svg"):
        path = asset_path(layer / "assets", stem, ext, mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130 if ext == "png" else None)
        print(f"wrote {path}")


def progress_figure(study, layer, mode):
    geometric = versions(study)
    colors = {**version_colors(geometric), OBJECTIVE: ds.ORANGE, RANK: ds.PURPLE}
    order = geometric + [p for p in (OBJECTIVE, RANK) if p in study["protocol"]["policies"]]
    missed = {p: [l for l in study["limits"] if l["policy"] == p and not l["met"]] for p in order}
    n_limits = sum(1 for l in study["limits"] if l["policy"] == order[0])
    fig, (bars, trade, where) = plt.subplots(1, 3, figsize=(17.5, 5.6), constrained_layout=True,
                                             gridspec_kw={"width_ratios": [1, 1.3, 1.5]})

    y = np.arange(len(order))[::-1]
    counts = [len(missed[p]) for p in order]
    bars.barh(y, counts, color=[colors[p] for p in order], height=0.62)
    for yy, count in zip(y, counts):
        bars.text(count + 0.3, yy, str(count), va="center", color=ds.TEXT_LIGHT, fontsize=9)
    bars.set_yticks(y)
    bars.set_yticklabels([short(p).replace(" only", "\nonly") for p in order])
    bars.set_xlabel(f"limits missed (of {n_limits})")
    bars.set_title("Missed limits on this run", fontsize=10)
    bars.set_xlim(0, max(counts) * 1.18 + 1)

    recovery = {p: totals(study, p, "recovery") for p in order}
    false_certainty = {p: max(totals(study, p, "false_certainty"), 0.5) for p in order}
    for a, b in zip(geometric, geometric[1:]):
        trade.annotate("", xy=(recovery[b], false_certainty[b]), xytext=(recovery[a], false_certainty[a]),
                       arrowprops={"arrowstyle": "->", "color": ds.TEXT_MUTED, "lw": 1.0})
    for p in order:
        trade.scatter(recovery[p], false_certainty[p], s=70, color=colors[p], edgecolor=ds.BG_DARK,
                      linewidth=2, zorder=3, marker="o" if p in geometric else "s")
        trade.annotate(short(p), (recovery[p], false_certainty[p]), xytext=(7, 4), textcoords="offset points",
                       color=ds.TEXT_LIGHT, fontsize=9)
    cells = sum(len(c["replicates"]) for s in study["scenarios"] for c in s["cells"])
    trade.set_yscale("log")
    trade.set_xlabel(f"recoveries (of {cells:,} cell-replicates)")
    trade.set_ylabel("false certainties (log scale)")
    trade.set_title("Recovery against false certainty, every cell", fontsize=10)

    scenarios = [s["id"] for s in study["scenarios"]
                 if any(l["scenario"] == s["id"] for p in order for l in missed[p])]
    grid = np.array([[sum(1 for l in missed[p] if l["scenario"] == s) for p in order] for s in scenarios])
    ramp = LinearSegmentedColormap.from_list("misses", [ds.BG_CARD, ds.PINK])
    where.imshow(grid, cmap=ramp, vmin=0, vmax=max(grid.max(), 1), aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j]:
                where.text(j, i, str(grid[i, j]), ha="center", va="center", color=ds.TEXT_LIGHT, fontsize=8)
    where.set_xticks(range(len(order)))
    where.set_xticklabels([short(p) for p in order], rotation=30, ha="right")
    where.set_yticks(range(len(scenarios)))
    where.set_yticklabels(scenarios, fontsize=8)
    where.set_title("Limits missed, by scenario", fontsize=10)
    where.grid(False)
    fig.suptitle(f"Population screening, {study['mode']} tier: every policy on the same fits", fontsize=11)
    save(fig, layer, "population-screening-progress", mode)


def scenario_figure(study, layer, mode):
    geometric = versions(study)
    main = geometric[-1]
    previous = geometric[-2] if len(geometric) > 1 else None
    shown = [(main, f"{short(main)} (main)", ds.BLUE, 2.0), (OBJECTIVE, "objective only", ds.ORANGE, 1.4)]
    if previous:
        shown.insert(1, (previous, short(previous), ds.TEXT_MUTED, 1.2))
    scenarios = study["scenarios"]
    columns = 6
    rows = -(-len(scenarios) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 2.7 * rows + 0.8), constrained_layout=True,
                             squeeze=False, sharey=True)
    for k, scenario in enumerate(scenarios):
        axis = axes[k // columns][k % columns]
        cells = scenario["cells"]
        x = np.arange(len(cells))
        for policy, _, color, width in reversed(shown):  # the main policy on top
            for metric, style in (("recovery", "-"), ("false_certainty", "--")):
                axis.plot(x, [c["policies"][policy][metric]["rate"] for c in cells], style, color=color,
                          linewidth=width, marker="o" if metric == "recovery" else None, markersize=3)
        for name, threshold in scenario["limits_declared"].items():
            if name.startswith("recovery_floor") or name == "false_certainty_ceiling":
                axis.axhline(threshold, color=ds.TEXT_MUTED, linestyle=":", linewidth=0.8)
        axis.set_title(scenario["id"], fontsize=8.5)
        axis.set_xticks(x)
        axis.set_xticklabels([f"{c['information']['subjects']}x{c['information']['samples']}" for c in cells],
                             fontsize=7)
        axis.set_ylim(-0.04, 1.04)
    for k in range(len(scenarios), rows * columns):
        axes[k // columns][k % columns].set_visible(False)
    handles = [plt.Line2D([], [], color=color, linewidth=width, label=label) for _, label, color, width in shown]
    handles += [plt.Line2D([], [], color=ds.TEXT_LIGHT, linestyle="-", marker="o", markersize=3, label="recovery"),
                plt.Line2D([], [], color=ds.TEXT_LIGHT, linestyle="--", label="false certainty"),
                plt.Line2D([], [], color=ds.TEXT_MUTED, linestyle=":", label="preregistered floor / ceiling")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle(f"Population screening, {study['mode']} tier: rates over planned replicates by information level",
                 fontsize=11)
    save(fig, layer, "population-screening", mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    ds.use()
    progress_figure(study, layer, args.mode)
    scenario_figure(study, layer, args.mode)


if __name__ == "__main__":
    main()
