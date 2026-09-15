#!/usr/bin/env python3
"""Every-dose Ka IOV on the large-scale cohort (K = 181) for issue #52 Stage 2.

Usage: plot_iov_large_scale_ka.py ROOT --mode smoke|full

Reads validation/iov/reports/large_scale_ka_{mode}.json.

Outputs (each .png and .svg) under validation/iov/assets/:
- smoke: large-scale-ka-smoke.png       per-subject wall time and laplace_nll − joint_laplace
- full:  large-scale-ka-cost.png        per-subject wall time by study and strategy
         large-scale-ka-calibration.png lookahead-1 and full-width estimates vs the actual block
                                        error, with the 0.01-nat tolerance
         large-scale-ka-information.png Ka information relative to 1/π² across every occasion
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
IOV = ROOT / "validation" / "iov"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads((IOV / "reports" / f"large_scale_ka_{args.mode}.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"

# Same categorical assignments as plot_iov_composed_latent_treatment.py where strategies overlap.
STRATEGIES = [
    ("joint_laplace", "joint_laplace", "#3987e5"),
    ("structural_marginalization", "structural_marginalization", "#d95926"),
    ("block_elimination", "block (arrow)", "#c98500"),
    ("block_elimination_jacobian", "block (Jacobian)", "#e8b84a"),
    ("composed_joint", "composed, full-width carrier", "#7c8aa5"),
    ("composed_lookahead_check", "composed, lookahead check (arrow)", "#5bb8d4"),
    ("composed_lookahead_check_jacobian", "composed, lookahead check (Jacobian)", "#199e70"),
    ("composed_full_width_check", "composed, full-width check", "#e0559b"),
]
VARIANTS = [("as_is", "checked-in data (no IOV)", "o"), ("resimulated", "resimulated (π = 0.3)", "^")]
STUDIES = ["STUDY1", "STUDY2", "STUDY3"]
NATS_TOLERANCE = report["settings"]["nats_tolerance"]

plt.rcParams.update(
    {
        "figure.facecolor": BG_PAGE,
        "axes.facecolor": BG_CARD,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "grid.color": GRID,
        "legend.facecolor": BG_CARD,
        "legend.edgecolor": GRID,
    }
)


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(True, linewidth=0.6, alpha=0.6)


def record(case, strategy):
    return next((r for r in case.get("records", []) if r["strategy"] == strategy), None)


def smoke():
    cases = [
        (variant, case)
        for variant, _, _ in VARIANTS
        for case in report["variants"][variant]["cases"]
    ]
    fig, (time_ax, delta_ax) = plt.subplots(1, 2, figsize=(13, 5.8))
    width = 0.8 / len(STRATEGIES)
    for s, (key, label, color) in enumerate(STRATEGIES):
        xs, times, deltas, xd = [], [], [], []
        for i, (_, case) in enumerate(cases):
            r = record(case, key)
            if r is None or "laplace_nll" not in r:
                continue
            x = i + (s - len(STRATEGIES) / 2 + 0.5) * width
            xs.append(x)
            times.append(r["wall_time_ms"])
            if key != "joint_laplace":
                xd.append(x)
                deltas.append(r["delta_vs_joint"])
        time_ax.bar(xs, times, width, color=color, label=label)
        delta_ax.bar(xd, deltas, width, color=color)
    labels = [f"{c['subject']}\n{c['study'].title()}\n{v.replace('_', ' ')}" for v, c in cases]
    for ax in (time_ax, delta_ax):
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels(labels, fontsize=8)
    time_ax.set_yscale("log")
    style(time_ax, "", "wall time per subject (ms, log)", "Cost at K = 181")
    delta_ax.axhline(0, color=MUTED, linewidth=0.8)
    for bound in (NATS_TOLERANCE, -NATS_TOLERANCE):
        delta_ax.axhline(bound, color=MUTED, linewidth=0.8, linestyle=":")
    style(delta_ax, "", "laplace_nll − joint_laplace (nats)", "Accuracy against joint_laplace")
    handles, names = time_ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=8)
    fig.subplots_adjust(bottom=0.27)
    save(fig, "large-scale-ka-smoke")


def full():
    # Cost by study and strategy.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, (variant, vlabel, _) in zip(axes, VARIANTS):
        cases = report["variants"][variant]["cases"]
        positions, data, colors = [], [], []
        for st, study in enumerate(STUDIES):
            for s, (key, _, color) in enumerate(STRATEGIES):
                values = [
                    r["wall_time_ms"]
                    for c in cases
                    if c["study"] == study
                    for r in [record(c, key)]
                    if r is not None and "wall_time_ms" in r
                ]
                if not values:
                    continue
                positions.append(st * (len(STRATEGIES) + 1) + s)
                data.append(values)
                colors.append(color)
        parts = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True, showfliers=True)
        for patch, color in zip(parts["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor(GRID)
        for element in ("whiskers", "caps", "medians"):
            for line in parts[element]:
                line.set_color(TEXT if element == "medians" else MUTED)
        for flier, color in zip(parts["fliers"], colors):
            flier.set_markeredgecolor(color)
            flier.set_markersize(3)
        ax.set_xticks([st * (len(STRATEGIES) + 1) + len(STRATEGIES) / 2 - 0.5 for st in range(3)])
        ax.set_xticklabels(["Study 1 (rich)", "Study 2 (troughs)", "Study 3 (sparse)"])
        ax.set_yscale("log")
        style(ax, "", "wall time per subject (ms, log; parallel load)", vlabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in STRATEGIES]
    fig.legend(handles, [label for _, label, _ in STRATEGIES], loc="lower center", ncol=4, fontsize=8)
    fig.subplots_adjust(bottom=0.22)
    save(fig, "large-scale-ka-cost")

    # Check calibration, on a fixed window: points beyond it are counted in each legend entry.
    lo, hi = -0.035, 0.055
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (check, title) in zip(
        axes,
        [
            ("composed_lookahead_check_jacobian", "lookahead-1 estimate (Jacobian direction)"),
            ("composed_full_width_check", "full-width estimate (arrow direction)"),
        ],
    ):
        for (variant, vlabel, marker), color in zip(VARIANTS, ["#5bb8d4", "#c98500"]):
            xs, ys, outside = [], [], 0
            for case in report["variants"][variant]["cases"]:
                point = next((p for p in case.get("calibration", []) if p["strategy"] == check), None)
                if point is None or point["estimate"] is None or point["block_error_nats"] is None:
                    continue
                x, y = point["block_error_nats"], point["estimate"]["estimated_nats_error"]
                if lo <= x <= hi and lo <= y <= hi:
                    xs.append(x)
                    ys.append(y)
                else:
                    outside += 1
            ax.scatter(xs, ys, s=14, marker=marker, color=color, alpha=0.75,
                       label=f"{vlabel} ({len(xs)}; {outside} beyond axes)")
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.8)
        for bound in (NATS_TOLERANCE, -NATS_TOLERANCE):
            ax.axvline(bound, color=MUTED, linewidth=0.8, linestyle=":")
            ax.axhline(bound, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        style(ax, "actual block error: block − screened joint (nats)", "estimated error (nats)", title)
        ax.legend(fontsize=8, loc="upper left")
    save(fig, "large-scale-ka-calibration")

    # Relative information.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    floor = 1e-12
    bins = [10 ** (e / 4) for e in range(-48, 9)]
    for variant, vlabel, _ in VARIANTS:
        values = [
            max(v, floor)
            for case in report["variants"][variant]["cases"]
            for v in (case.get("relative_information") or {}).get("values", [])
        ]
        ax.hist(values, bins=[floor / 2] + bins, histtype="step", linewidth=1.4, label=f"{vlabel} ({len(values)} occasions)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(report["settings"]["relative_information_threshold"], color=MUTED, linestyle=":", linewidth=0.8)
    style(ax, "truncated-pass Ka information / (1/π²)  (values below 1e-12 at the left edge)", "occasions",
          "Ka information per occasion, trimmed subjects")
    ax.legend(fontsize=8)
    save(fig, "large-scale-ka-information")


smoke() if args.mode == "smoke" else full()
