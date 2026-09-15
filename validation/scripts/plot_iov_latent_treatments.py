#!/usr/bin/env python3
"""Cross-strategy RQ1 figures for issue #52 Stage 2 (all five latent treatments and their composition).

Reads validation/iov/reports/latent_treatment_comparison.json.

Outputs (each .png and .svg) under validation/iov/assets/:
- latent-treatment-carry-over.png   error vs the 3D oracle as the carry-over gap grows
- latent-treatment-spacing.png      difference from joint_laplace as occasions move apart
- latent-treatment-pi.png           error vs the 3D oracle as pi grows
- latent-treatment-shrink-threshold.png  shrink_to_prior_mean screening vs threshold
- latent-treatment-cost.png         wall time and dual width vs number of occasions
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

report = json.loads((REPORTS / "latent_treatment_comparison.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"

# Fixed categorical order (dark steps), validated on BG_CARD; markers are the secondary encoding.
STRATEGIES = [
    ("joint_laplace", "joint_laplace", "#3987e5", "o"),
    ("structural_marginalization", "structural_marginalization", "#d95926", "s"),
    ("shrink_to_prior_mean", "shrink_to_prior_mean", "#199e70", "^"),
    ("block_elimination", "block_elimination", "#c98500", "D"),
    ("linearized_kappa_fo", "linearized_kappa (FO)", "#d55181", "v"),
    ("linearized_kappa_foce", "linearized_kappa (FOCE)", "#008300", "P"),
    ("composed", "composed (structural → shrink → block, fallback)", "#9b7bf0", "X"),
]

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


def by_strategy(case, key):
    return {entry["strategy"]: entry.get(key) for entry in case["strategies"]}


def plot_series(ax, xs, cases, value_of, skip=()):
    for key, label, color, marker in STRATEGIES:
        if key in skip:
            continue
        ys = [value_of(case, key) for case in cases]
        # joint_laplace is drawn first and larger: strategies that make no reduction on a design
        # coincide with it exactly, and its ring stays visible around their smaller markers.
        reference = key == "joint_laplace"
        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            markersize=10 if reference else 5,
            linewidth=3.5 if reference else 1.6,
            zorder=1 if reference else 2,
            label=label,
        )


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(True, linewidth=0.6, alpha=0.6)


def shared_legend(fig, ax, columns=3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=columns,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        labelcolor=TEXT,
    )


def zero_line(ax):
    ax.axhline(0.0, color=MUTED, linewidth=1, alpha=0.7)


# --- Figure 1: carry-over gap --------------------------------------------------------------
section = report["carry_over_gap"]
cases = section["cases"]
gaps = [case["gap_hours"] for case in cases]
fig, (ax, info_ax) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [2, 1]})
plot_series(
    ax,
    gaps,
    cases,
    lambda case, key: by_strategy(case, "laplace_nll")[key] - case["oracle_nll"],
)
zero_line(ax)
style(ax, "gap between the unsampled and the sampled dose (h)", "laplace_nll − oracle (nats)",
      "Accuracy vs the 3D quadrature oracle (K=2, group 0 carry-over only)")
information = [
    next(s for s in case["strategies"] if s["strategy"] == "shrink_to_prior_mean")[
        "data_information_diagonal"
    ][1]
    for case in cases
]
info_ax.semilogy(gaps, information, color="#3987e5", marker="o", linewidth=2)
info_ax.axhline(report["model"]["shrink_threshold"], color=MUTED, linestyle="--", linewidth=1)
info_ax.text(gaps[0], report["model"]["shrink_threshold"] * 1.3, "shrink threshold", color=MUTED,
             fontsize=9)
style(info_ax, "gap (h)", "data information of κ₀ at 0", "What group 0's data can say")
shared_legend(fig, ax)
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "latent-treatment-carry-over")

# --- Figure 2: occasion spacing -------------------------------------------------------------
section = report["occasion_spacing"]
cases = section["cases"]
spacing = [case["spacing_hours"] for case in cases]
fig, (ax, drop_ax) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [2, 1]})
plot_series(
    ax,
    spacing,
    cases,
    lambda case, key: by_strategy(case, "laplace_nll")[key] - case["reference_nll"],
)
zero_line(ax)
ax.set_xscale("log")
style(ax, "hours between occasions (log)", "laplace_nll − joint_laplace (nats)",
      "Difference from joint_laplace (K=3, every occasion sampled)")
dropped = [
    by_strategy(case, "max_dropped_carry_over_sensitivity")["block_elimination"] for case in cases
]
drop_ax.loglog(spacing, [max(d, 1e-16) for d in dropped], color="#c98500", marker="D", linewidth=2)
style(drop_ax, "hours between occasions (log)", "dropped ‖∂state/∂κ_prev‖ (mg)",
      "block_elimination's truncation")
shared_legend(fig, ax)
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "latent-treatment-spacing")

# --- Figure 3: pi sweep ----------------------------------------------------------------------
cases = report["pi_sweep"]["cases"]
pis = [case["pi"] for case in cases]
fig, ax = plt.subplots(figsize=(8.0, 4.6))
plot_series(ax, pis, cases, lambda case, key: by_strategy(case, "laplace_nll")[key] - case["oracle_nll"])
zero_line(ax)
style(ax, "π (between-occasion SD of log CL)", "laplace_nll − oracle (nats)",
      "Accuracy vs the 3D quadrature oracle as π grows (K=2)")
shared_legend(fig, ax, columns=2)
fig.tight_layout(rect=(0, 0, 1, 0.84))
save(fig, "latent-treatment-pi")

# --- Figure 4: shrink threshold --------------------------------------------------------------
section = report["shrink_threshold"]
cases = [case for case in section["cases"] if "error" not in case]
thresholds = [max(case["threshold"], 1e-3) for case in cases]
fig, (count_ax, delta_ax) = plt.subplots(1, 2, figsize=(11.0, 4.2))
count_ax.step(thresholds, [case["shrunk_count"] for case in cases], where="post", color="#199e70",
              linewidth=2)
count_ax.plot(thresholds, [case["shrunk_count"] for case in cases], "^", color="#199e70",
              markersize=6)
count_ax.set_xscale("log")
style(count_ax, "identifiability threshold (log; 0 plotted at 1e-3)", "kappa coordinates shrunk (of 10)",
      "What screening removes")
delta_ax.plot(thresholds, [case["delta_vs_joint_laplace"] for case in cases], "^-", color="#199e70",
              linewidth=2, markersize=6)
delta_ax.set_xscale("log")
delta_ax.set_yscale("symlog", linthresh=1e-3)
style(delta_ax, "identifiability threshold (log)", "laplace_nll − joint_laplace (nats, symlog)",
      "What it costs in accuracy")
fig.suptitle("shrink_to_prior_mean on a sparse 10-dose regimen (4 sampled occasions)", color=TEXT,
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "latent-treatment-shrink-threshold")

# --- Figure 5: cost vs K ----------------------------------------------------------------------
cases = report["cost_vs_occasions"]["cases"]
ks = [case["occasions"] for case in cases]
fig, (time_ax, width_ax) = plt.subplots(1, 2, figsize=(11.5, 4.4))
plot_series(time_ax, ks, cases, lambda case, key: by_strategy(case, "wall_time_us")[key] / 1000.0)
time_ax.set_xscale("log", base=2)
time_ax.set_yscale("log")
style(time_ax, "occasions K (log₂)", "wall time per subject (ms, log; min of 3)",
      "Cost per subject evaluation")
plot_series(width_ax, ks, cases, lambda case, key: by_strategy(case, "dual_width")[key])
width_ax.set_xscale("log", base=2)
width_ax.set_yscale("log", base=2)
style(width_ax, "occasions K (log₂)", "second-order dual width (log₂)",
      "Sensitivity width the pass propagates")
shared_legend(fig, time_ax)
fig.tight_layout(rect=(0, 0, 1, 0.88))
save(fig, "latent-treatment-cost")

print("wrote latent-treatment figures to", ASSETS)
