#!/usr/bin/env python3
"""Composed latent-treatment figures for issue #52 Stage 2.

Reads validation/iov/reports/composed_latent_treatment_evidence.json.

Outputs (each .png and .svg) under validation/iov/assets/:
- composed-oral-ka.png           cost and accuracy vs K on the every-dose oral Ka regimen
- composed-calibration.png       normalized dropped sensitivity vs actual block error, and what
                                 each fallback tolerance would do
- composed-threshold.png         relative-information screening on the K=30 subjects
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
IOV = ROOT / "validation" / "iov"
REPORTS = IOV / "reports"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

report = json.loads((REPORTS / "composed_latent_treatment_evidence.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"

# Same categorical assignments as plot_iov_latent_treatments.py.
STRATEGIES = [
    ("joint_laplace", "joint_laplace", "#3987e5", "o"),
    ("structural_marginalization", "structural_marginalization", "#d95926", "s"),
    ("block_elimination", "block_elimination", "#c98500", "D"),
    ("composed", "composed (tolerance 0.01)", "#9b7bf0", "X"),
    ("composed_no_fallback", "composed (no fallback)", "#199e70", "^"),
]
FAMILIES = [
    ("oral_ka_every_dose", "oral, every-dose Ka IOV", "#9b7bf0", "X"),
    ("iv_clearance_spacing", "IV CL, occasion spacing", "#c98500", "D"),
    ("iv_clearance_carry_over_gap", "IV CL, carry-over gap, off-profile data", "#d95926", "s"),
]
DESIGN_STYLE = {"rich": "-", "sparse": "--"}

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


def entry(case, strategy):
    return next(s for s in case["strategies"] if s["strategy"] == strategy)


# --- Figure 1: oral Ka regimen cost and accuracy ---------------------------------------------
cases = report["oral_ka_regimen"]["cases"]
fig, (time_ax, error_ax) = plt.subplots(1, 2, figsize=(11.5, 4.6))
for design, linestyle in DESIGN_STYLE.items():
    subset = [case for case in cases if case["design"] == design]
    ks = [case["occasions"] for case in subset]
    for key, label, color, marker in STRATEGIES:
        times = [entry(case, key).get("wall_time_ms") for case in subset]
        time_ax.plot(ks, times, linestyle=linestyle, color=color, marker=marker, markersize=5,
                     linewidth=1.6, label=f"{label} ({design})")
        if key == "joint_laplace":
            continue
        errors = [max(abs(entry(case, key).get("delta_vs_joint", float("nan"))), 1e-6)
                  for case in subset]
        error_ax.plot(ks, errors, linestyle=linestyle, color=color, marker=marker, markersize=5,
                      linewidth=1.6)
time_ax.set_xscale("log", base=2)
time_ax.set_yscale("log")
style(time_ax, "occasions K (log₂)", "wall time per subject (ms, log)",
      "Cost (solid rich, dashed sparse)")
error_ax.set_xscale("log", base=2)
error_ax.set_yscale("log")
style(error_ax, "occasions K (log₂)", "|laplace_nll − joint_laplace| (nats, log; floor 1e-6)",
      "Accuracy against joint_laplace")
handles, labels = time_ax.get_legend_handles_labels()
keep = [i for i, label in enumerate(labels) if label.endswith("(rich)")]
fig.legend([handles[i] for i in keep], [labels[i].replace(" (rich)", "") for i in keep],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04), labelcolor=TEXT)
fig.suptitle("Every-dose oral Ka IOV, one-compartment, q = 3, r = 1", color=TEXT, fontsize=11,
             y=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.86))
save(fig, "composed-oral-ka")

# --- Figure 2: diagnostic calibration ---------------------------------------------------------
section = report["diagnostic_calibration"]
fig, (scatter_ax, sweep_ax) = plt.subplots(1, 2, figsize=(11.5, 4.6),
                                           gridspec_kw={"width_ratios": [3, 2]})
for family, label, color, marker in FAMILIES:
    points = [p for p in section["points"] if p["family"] == family and p["block_converged"]]
    scatter_ax.scatter([max(p["max_normalized_dropped_carry_over_sensitivity"], 1e-5) for p in points],
                       [max(p["abs_block_error_nats"], 1e-6) for p in points],
                       color=color, marker=marker, s=40, label=label, zorder=3)
tolerance = report["settings"]["normalized_dropped_sensitivity_tolerance"]
scatter_ax.axvline(tolerance, color=MUTED, linestyle="--", linewidth=1)
scatter_ax.text(tolerance * 1.15, 2e-6, f"tolerance {tolerance}", color=MUTED, fontsize=9)
scatter_ax.set_xscale("log")
scatter_ax.set_yscale("log")
style(scatter_ax, "max normalized dropped sensitivity (log; floor 1e-5)",
      "|block_elimination − joint_laplace| (nats, log)", "The diagnostic vs the error it stands for")
scatter_ax.legend(loc="upper left", frameon=True, labelcolor=TEXT, fontsize=9)
sweep = section["tolerance_sweep"]
tolerances = [row["tolerance"] for row in sweep]
sweep_ax.plot(tolerances, [row["kept_block"] for row in sweep], "o-", color="#3987e5", linewidth=2,
              label="block results kept")
sweep_ax.plot(tolerances, [row["fell_back_despite_error_below_0_01_nats"] for row in sweep], "s--",
              color="#d95926", linewidth=2, label="fell back although < 0.01 nats")
sweep_ax.set_xscale("log")
style(sweep_ax, "fallback tolerance (log)", f"cases (of {sweep[0]['converged_cases']})",
      "What each tolerance would do")
worst_ax = sweep_ax.twinx()
worst_ax.plot(tolerances, [row["worst_kept_abs_error_nats"] for row in sweep], "^:", color="#9b7bf0",
              linewidth=2, label="worst kept error (nats, right)")
worst_ax.set_ylabel("worst kept error (nats)", color=TEXT)
worst_ax.tick_params(colors=MUTED)
lines = sweep_ax.get_legend_handles_labels()
lines2 = worst_ax.get_legend_handles_labels()
sweep_ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper left", frameon=True,
                labelcolor=TEXT, fontsize=8)
fig.tight_layout()
save(fig, "composed-calibration")

# --- Figure 3: relative-information threshold ---------------------------------------------------
fig, (count_ax, delta_ax) = plt.subplots(1, 2, figsize=(11.0, 4.2))
for sweep in report["threshold_sweep"]:
    rows = [row for row in sweep["cases"] if "error" not in row["result"]]
    thresholds = [max(row["threshold"], 1e-4) for row in rows]
    linestyle = DESIGN_STYLE[sweep["design"]]
    count_ax.plot(thresholds, [row["result"]["shrunk_count"] for row in rows], marker="^",
                  linestyle=linestyle, color="#199e70", linewidth=2, label=sweep["design"])
    delta_ax.plot(thresholds, [row["result"]["delta_vs_joint"] for row in rows], marker="^",
                  linestyle=linestyle, color="#199e70", linewidth=2, label=sweep["design"])
count_ax.set_xscale("log")
style(count_ax, "relative-information threshold (log; 0 plotted at 1e-4)",
      "kappa coordinates shrunk (of 30)", "What screening removes")
count_ax.legend(frameon=True, labelcolor=TEXT)
delta_ax.set_xscale("log")
delta_ax.set_yscale("symlog", linthresh=1e-3)
style(delta_ax, "relative-information threshold (log)", "laplace_nll − joint_laplace (nats, symlog)",
      "What it costs (block carrier, no fallback)")
fig.suptitle("Screening on information / prior precision, every-dose oral Ka, K = 30", color=TEXT,
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "composed-threshold")

print("wrote composed latent-treatment figures to", ASSETS)
