#!/usr/bin/env python3
"""Figures of `validation/laplace_information/` (issue #53) from `reports/study[_smoke].json`, or
from `reports/pilot.json` with `--phase pilot`, in the dashboard palette.

    python3 validation/scripts/plot_laplace_information.py [ROOT] --mode smoke|full [--phase pilot]

- `information`: each cell's range of relative eigenvalues, the observed information at the fits
  beside the expected information and the fitter's metric at the truth, with the class limits;
- `consequences`: the standard-error ratio of every parameter, and the bias the Laplace score's
  mean implies;
- `prediction`: the per-subject gain `mantra laplace-adequacy` predicts against the factor found.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402
import laplace_information_common as common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--phase", choices=["pilot"])
args = parser.parse_args()
DIR = Path(args.root).resolve() / "validation/laplace_information"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(evidence_tier.report_path(
    DIR / "reports", "pilot" if args.phase else "study", args.mode).read_text())
LIMITS = common.load_protocol(DIR)["limits"]
CELLS = report["cells"]
NAMES = list(CELLS)
ROWS = np.arange(len(NAMES))
style.use()


def save(figure, stem):
    figure.savefig(evidence_tier.asset_path(
        ASSETS, ("pilot_" if args.phase else "") + stem, "png", args.mode), dpi=140)
    plt.close(figure)


def log_axis(axis, ticks):
    axis.set_xscale("log")
    axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
    axis.minorticks_off()
    axis.grid(axis="x")


def limits_on(axis):
    axis.axvline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    for name, line in (("supported", "--"), ("degraded", ":")):
        for at in (LIMITS[name], 1.0 / LIMITS[name]):
            axis.axvline(at, color=style.TEXT_MUTED, linewidth=0.9, linestyle=line)


def information():
    figure, axis = plt.subplots(figsize=(10, 1.8 + 0.62 * len(NAMES)), constrained_layout=True)
    low, high = 0.4, 2.5
    for row, name in zip(ROWS, NAMES):
        cell = CELLS[name]
        fitted, expected, metric = cell["fitted"], cell["expected"], cell["metric"]
        spans = []
        if "factor" in fitted:
            spans.append((style.TEAL, -0.22, fitted["smallest_relative_eigenvalue"]["min"],
                          fitted["largest_relative_eigenvalue"]["max"],
                          fitted["smallest_relative_eigenvalue"]["median"],
                          fitted["largest_relative_eigenvalue"]["median"]))
        if "smallest" in expected:
            ends = expected["smallest"], expected["largest"]
            spans.append((style.ORANGE, 0.0, ends[0]["value"], ends[1]["value"],
                          ends[0]["value"], ends[1]["value"]))
        if metric and metric["smallest"]:
            spans.append((style.PURPLE, 0.22, metric["smallest"]["min"], metric["largest"]["max"],
                          metric["smallest"]["median"], metric["largest"]["median"]))
        for color, shift, least, most, inner_low, inner_high in spans:
            at = row + shift
            axis.plot([max(least, low), min(most, high)], [at, at], color=color, linewidth=1.2, alpha=0.6)
            axis.plot([max(inner_low, low), min(inner_high, high)], [at, at], color=color, linewidth=5,
                      solid_capstyle="butt")
            for value, edge, marker in ((least, low, "<"), (most, high, ">")):
                if value < low or value > high:
                    axis.plot(edge, at, marker=marker, color=color, markersize=7, clip_on=False)
        undecided = fitted["planned"] - len(fitted.get("factors", []))
        if undecided:
            axis.annotate(f"{undecided} of {fitted['planned']} fits\nnot compared", (high, row - 0.12),
                          xytext=(12, 0), textcoords="offset points", ha="left", va="center",
                          color=style.TEXT_MUTED, fontsize=8, annotation_clip=False)
    limits_on(axis)
    log_axis(axis, [0.4, 0.5, 0.67, 0.8, 0.91, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5])
    axis.set_xlim(low, high)
    axis.set_yticks(ROWS, [f"{n}\n{CELLS[n]['regime']}" for n in NAMES], fontsize=8)
    axis.set_ylim(len(NAMES) - 0.5, -0.5)
    axis.set_xlabel("information relative to the exact marginal's, over every direction (arrow: beyond the axis)")
    axis.set_title("How far the Laplace information is from the exact one")
    handles = [Line2D([], [], color=style.TEAL, linewidth=5, label="observed Hessian, at the Laplace fits"),
               Line2D([], [], color=style.ORANGE, linewidth=5, label="expected, E[ss'] at the truth"),
               Line2D([], [], color=style.PURPLE, linewidth=5, label="the fitter's metric, at the truth"),
               Line2D([], [], color=style.TEXT_LIGHT, linewidth=1.2, label="thin: range over data sets; thick: medians"),
               Line2D([], [], color=style.TEXT_MUTED, linestyle="--", label=f"supported limit ({LIMITS['supported']:g})"),
               Line2D([], [], color=style.TEXT_MUTED, linestyle=":", label=f"degraded limit ({LIMITS['degraded']:g})")]
    figure.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=8)
    save(figure, "information")



def kind(parameter):
    """The role of a coordinate by its name, for the colours."""
    if "omega" in parameter:
        return 2
    if "pi_" in parameter:
        return 3
    return 1 if "SIGMA" in parameter else 0


def consequences():
    labels = ["structural", "residual SD", "effects' covariance", "occasion variance"]
    colors = [style.TEAL, style.ORANGE, style.PURPLE, style.BLUE]
    figure, axes = plt.subplots(1, 2, figsize=(12, 1.6 + 0.5 * len(NAMES)), sharey=True,
                                constrained_layout=True)
    for row, name in zip(ROWS, NAMES):
        cell = CELLS[name]
        parameters = cell["parameters"]
        offsets = np.linspace(-0.3, 0.3, len(parameters))
        for index, (parameter, offset) in enumerate(zip(parameters, offsets)):
            color = colors[kind(parameter)]
            if "factor" in cell["fitted"]:
                entry = cell["fitted"]["standard_error_ratio"][index]
                axes[0].plot([entry["min"], entry["max"]], [row + offset] * 2, color=color, linewidth=1.2)
                axes[0].plot(entry["median"], row + offset, "o", color=color, markersize=4)
            if "bias" in cell["expected"]:
                entry = cell["expected"]["bias"][index]
                axes[1].errorbar(entry["value"], row + offset, xerr=1.96 * entry["error"], fmt="o",
                                 color=color, markersize=4, linewidth=1.2)
    log_axis(axes[0], [0.33, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0])
    axes[0].axvline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    axes[0].set_xlabel("Laplace SE over the exact one (median and range over fits)")
    axes[0].set_title("Standard errors at the Laplace fits")
    axes[1].axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    axes[1].grid(axis="x")
    axes[1].set_xlabel("implied bias, in SEs of one data set (95% Monte Carlo interval)")
    axes[1].set_title("What the Laplace score's mean does to the estimate")
    axes[0].set_yticks(ROWS, NAMES)
    axes[0].set_ylim(len(NAMES) - 0.5, -0.5)
    figure.legend(handles=[Line2D([], [], marker="o", color=c, label=l) for c, l in zip(colors, labels)],
                  loc="outside lower center", ncols=4, fontsize=8)
    save(figure, "consequences")


def prediction():
    figure, axis = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    markers = "osD^vP*Xhp<"
    # One colour and one marker per cell: the shared series has five colours, these cells eight.
    colors = [*style.SERIES, "#facc15", "#4ade80", "#f87171", "#e2e8f0"]
    shown = [name for name in NAMES if CELLS[name]["adequacy"] and name != "linear"]
    for index, name in enumerate(shown):
        rows = CELLS[name]["adequacy"]
        axis.scatter([r["mean_absolute_gain"] for r in rows], [r["factor"] - 1.0 for r in rows],
                     marker=markers[index % len(markers)], color=colors[index % len(colors)],
                     s=26, alpha=0.8, label=name)
    axis.set_xscale("log")
    axis.set_yscale("log")
    for name, line in (("supported", "--"), ("degraded", ":")):
        axis.axhline(LIMITS[name] - 1.0, color=style.TEXT_MUTED, linestyle=line, linewidth=0.9,
                     label=f"{name} limit")
    axis.grid()
    axis.set_xlabel("mean absolute log-marginal gain predicted per subject (the 1/n term of laplace-adequacy)")
    axis.set_ylabel("largest factor between the informations, less 1")
    axis.set_title("Does the per-subject prediction say how far the information is?")
    axis.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(figure, "prediction")


information()
consequences()
prediction()
