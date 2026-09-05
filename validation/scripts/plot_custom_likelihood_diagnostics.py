#!/usr/bin/env python3
"""Create the diagnostic plots (PNG & SVG) for validation/custom_likelihood/.

Generates:
  1. custom-likelihood-step-size-error-grid.png / .svg:
     Log-log step-size error grids for record derivatives (orders 1..4) and
     subject conditional-mode gradient/Hessian, demonstrating O(h^2) convergence.
  2. custom-likelihood-accuracy-performance.png / .svg:
     Oracle accuracy across likelihood formulations (Poisson, Negative Binomial,
     Bernoulli Logit, Exponential TTE) and performance benchmarks (AD vs FD).
"""

import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
CL_DIR = ROOT / "validation" / "custom_likelihood"
REPORTS_DIR = CL_DIR / "reports"
ASSETS_DIR = CL_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Styling
plt.style.use("dark_background")
BG_DARK = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
BLUE = "#38bdf8"
PINK = "#f472b6"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

# ---------------------------------------------------------------------------
# 1. Step-size error grid
# ---------------------------------------------------------------------------
grid_file = REPORTS_DIR / "custom_likelihood_step_size_grid.json"
if grid_file.exists():
    grid_data = json.loads(grid_file.read_text())
    rec_rows = grid_data["record_higher_order"]["rows"]
    rec_steps = [r["step"] for r in rec_rows]
    d1_err = [r["d1_abs_error"] for r in rec_rows]
    d2_err = [r["d2_abs_error"] for r in rec_rows]
    d3_err = [r["d3_abs_error"] for r in rec_rows]
    d4_err = [r["d4_abs_error"] for r in rec_rows]

    sub_rows = grid_data["subject_conditional_mode"]["rows"]
    sub_steps = [r["step"] for r in sub_rows]
    grad_err = [r["gradient_max_abs_error"] for r in sub_rows]
    hess_err = [r["hessian_max_abs_error"] for r in sub_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=BG_DARK)
    fig.suptitle(
        "MANTRA Custom Likelihood: Step-Size Convergence & Derivative Closure",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.98,
    )

    # Panel 1: Record derivatives
    ax1.set_facecolor(BG_CARD)
    ax1.set_title("Record-Level Higher-Order Derivatives (Poisson)", fontsize=11, color=TEXT_LIGHT, pad=10)
    ax1.plot(rec_steps, d1_err, color=TEAL, marker="o", markersize=5, linewidth=1.8, label="d1 error (1st order)")
    ax1.plot(rec_steps, d2_err, color=ORANGE, marker="s", markersize=5, linewidth=1.8, label="d2 error (2nd order)")
    ax1.plot(rec_steps, d3_err, color=PURPLE, marker="^", markersize=5, linewidth=1.8, label="d3 error (3rd order)")
    ax1.plot(rec_steps, d4_err, color=PINK, marker="d", markersize=5, linewidth=1.8, label="d4 error (4th order)")

    ax1.axhline(1e-16, color=TEXT_MUTED, linestyle="--", linewidth=1, alpha=0.5)
    ax1.text(rec_steps[0], 2e-16, "machine precision (AD reference)", color=TEXT_MUTED, fontsize=8)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.invert_xaxis()
    ax1.set_xlabel("Finite-difference step (h)", color=TEXT_MUTED, fontsize=9.5)
    ax1.set_ylabel("Max absolute error vs Exact AD", color=TEXT_MUTED, fontsize=9.5)
    ax1.grid(True, which="both", color=GRID_COLOR, linestyle="-", linewidth=0.5)
    ax1.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
    for spine in ax1.spines.values():
        spine.set_color(BORDER_CARD)
    ax1.tick_params(colors=TEXT_MUTED)

    # Panel 2: Subject conditional-mode gradient & Hessian
    ax2.set_facecolor(BG_CARD)
    ax2.set_title("Subject Conditional-Mode (one_compartment_poisson)", fontsize=11, color=TEXT_LIGHT, pad=10)
    ax2.plot(sub_steps, grad_err, color=TEAL, marker="o", markersize=5, linewidth=1.8, label="Gradient error")
    ax2.plot(sub_steps, hess_err, color=ORANGE, marker="s", markersize=5, linewidth=1.8, label="Hessian error")

    # Reference O(h^2) slope
    ref_h = np.array([1e-2, 1e-4])
    ref_y = 1e0 * (ref_h / 1e-2)**2
    ax2.plot(ref_h, ref_y, color=BLUE, linestyle=":", linewidth=1.5, label="Ideal O(h²) slope")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.invert_xaxis()
    ax2.set_xlabel("Finite-difference step (h)", color=TEXT_MUTED, fontsize=9.5)
    ax2.set_ylabel("Max absolute error vs Exact AD", color=TEXT_MUTED, fontsize=9.5)
    ax2.grid(True, which="both", color=GRID_COLOR, linestyle="-", linewidth=0.5)
    ax2.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color(BORDER_CARD)
    ax2.tick_params(colors=TEXT_MUTED)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(ASSETS_DIR / "custom-likelihood-step-size-error-grid.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(ASSETS_DIR / "custom-likelihood-step-size-error-grid.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved step-size error grid plots")

# ---------------------------------------------------------------------------
# 2. Accuracy & Performance Summary
# ---------------------------------------------------------------------------
oracle_file = REPORTS_DIR / "custom_likelihood_oracle_validation.json"
bench_file = REPORTS_DIR / "custom_likelihood_benchmark.json"

if oracle_file.exists() and bench_file.exists():
    oracle_data = json.loads(oracle_file.read_text())
    bench_data = json.loads(bench_file.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor=BG_DARK)
    fig.suptitle(
        "MANTRA Custom Likelihood: Validation Accuracy & Execution Performance",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.98,
    )

    # Panel 1: Accuracy across formulations
    ax1.set_facecolor(BG_CARD)
    ax1.set_title("AD Error vs Independent Analytical Oracles (Machine Precision)", fontsize=11, color=TEXT_LIGHT, pad=10)

    categories = [
        "Poisson\n(Count)",
        "Negative Binomial\n(Overdispersed)",
        "Bernoulli Logit\n(Binary)",
        "Exponential TTE\n(Event)",
        "Exponential TTE\n(Censored)",
    ]
    # Ensure non-zero for log plot
    errors = [
        max(oracle_data["poisson"]["max_abs_error_analytical"], 1e-18),
        max(oracle_data["negative_binomial"]["max_abs_error_analytical"], 1e-18),
        max(oracle_data["bernoulli_logit"]["max_abs_error_analytical"], 1e-18),
        max(oracle_data["exponential_tte"]["uncensored_max_abs_error_analytical"], 1e-18),
        max(oracle_data["exponential_tte"]["censored_max_abs_error_analytical"], 1e-18),
    ]

    bars = ax1.bar(categories, errors, color=[TEAL, ORANGE, PURPLE, BLUE, PINK], width=0.55, edgecolor=BORDER_CARD)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-20, 1e-8)
    ax1.axhline(1e-12, color=TEXT_MUTED, linestyle="--", linewidth=1, alpha=0.7)
    ax1.text(0, 2e-12, "Tolerance threshold (1e-12)", color=TEXT_MUTED, fontsize=8)
    ax1.set_ylabel("Max Absolute Derivative Error", color=TEXT_MUTED, fontsize=9.5)
    ax1.grid(True, axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.5)
    for spine in ax1.spines.values():
        spine.set_color(BORDER_CARD)
    ax1.tick_params(colors=TEXT_MUTED)

    # Value labels
    for bar, val in zip(bars, errors):
        y_pos = bar.get_height() * 2.5
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.1e}", ha="center", va="bottom", color=TEXT_LIGHT, fontsize=8)

    # Panel 2: Performance benchmarks
    ax2.set_facecolor(BG_CARD)
    ax2.set_title("Execution Throughput & Latency (AD vs FD)", fontsize=11, color=TEXT_LIGHT, pad=10)

    # Microbenchmarks
    rec_bench = bench_data["record_microbenchmark"]
    perf_labels = ["Scalar NLL", "2nd-Order AD\n(d1, d2)", "4th-Order AD\n(d1..d4)"]
    ns_evals = [
        rec_bench["scalar_ns_per_eval"],
        rec_bench["second_order_ns_per_eval"],
        rec_bench["higher_order_ns_per_eval"],
    ]
    evals_sec_m = [1000.0 / ns for ns in ns_evals]

    bars2 = ax2.bar(perf_labels, evals_sec_m, color=[TEAL, BLUE, PURPLE], width=0.45, edgecolor=BORDER_CARD)
    ax2.set_ylabel("Throughput (Million Evaluations / Second)", color=TEXT_MUTED, fontsize=9.5)
    ax2.grid(True, axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.5)
    for spine in ax2.spines.values():
        spine.set_color(BORDER_CARD)
    ax2.tick_params(colors=TEXT_MUTED)

    for bar, val, ns in zip(bars2, evals_sec_m, ns_evals):
        y_pos = bar.get_height() + 0.15
        ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:.2f} M/s\n({ns:.0f} ns)", ha="center", va="bottom", color=TEXT_LIGHT, fontsize=8)

    # Text box for subject-level speedup
    subj_bench = bench_data["subject_gradient_hessian"]
    speedup = subj_bench["speedup_ratio"]
    ad_us = subj_bench["exact_ad_us_per_eval"]
    fd_us = subj_bench["finite_difference_us_per_eval"]
    box_text = (
        f"Subject Conditional-Mode Solve:\n"
        f"• Exact AD:  {ad_us:.1f} µs/eval\n"
        f"• Central FD: {fd_us:.1f} µs/eval\n"
        f"• Speedup:   {speedup:.2f}x faster + exact"
    )
    ax2.text(
        0.95,
        0.88,
        box_text,
        transform=ax2.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG_DARK, edgecolor=BORDER_CARD),
        color=TEXT_LIGHT,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(ASSETS_DIR / "custom-likelihood-accuracy-performance.png", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(ASSETS_DIR / "custom-likelihood-accuracy-performance.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved accuracy & performance plots")
