#!/usr/bin/env python3
"""Create parameter domain diagnostic PNGs and SVGs for validation/parameter_domains/."""

import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DOMAINS_DIR = ROOT / "validation" / "parameter_domains"
REPORTS_DIR = DOMAINS_DIR / "reports"
ASSETS_DIR = DOMAINS_DIR / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORTS_DIR / "parameter_domain_step_size_grid.json"
if not REPORT_PATH.exists():
    print(f"Report {REPORT_PATH} not found. Run cargo run --release -p mantra-engine --example parameter_domain_step_size_grid first.")
    sys.exit(1)

report = json.loads(REPORT_PATH.read_text())

# Styling matching repository standard dark theme
plt.style.use("dark_background")
BG_PAGE = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#38bdf8"
RED = "#f87171"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

# ==============================================================================
# Figure 1: Derivative Convergence & Step-Size Error Grid (Orders 1..=4)
# ==============================================================================
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_PAGE)
fig1.suptitle("Bounded Parameter Domain: Exact Derivatives vs. Finite-Difference Oracle",
              fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig1.text(0.5, 0.93,
          "Exact forward-mode scaled-logit derivatives (orders 1–4) eliminate finite-difference truncation and subtractive cancellation",
          ha="center", fontsize=9.5, color=TEXT_MUTED)

# Panel 1: Canonical fixture Ka in (0.01, 10.0) at Ka = 1.2
canon = report["canonical_fixture"]
steps = [r["step"] for r in canon["step_size_grid"]]
d1_err = [max(r["d1_error"], 1e-16) for r in canon["step_size_grid"]]
d2_err = [max(r["d2_error"], 1e-16) for r in canon["step_size_grid"]]
d3_err = [max(r["d3_error"], 1e-16) for r in canon["step_size_grid"]]
d4_err = [max(r["d4_error"], 1e-16) for r in canon["step_size_grid"]]

ax1.set_facecolor(BG_CARD)
ax1.set_title(f"Canonical Fixture: Ka ∈ ({canon['domain']['lower']}, {canon['domain']['upper']}) at Ka = {canon['nominal_value']}",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

ax1.plot(steps, d1_err, color=TEAL, marker="o", markersize=5, linewidth=2, label="1st order d1 (velocity)")
ax1.plot(steps, d2_err, color=ORANGE, marker="s", markersize=5, linewidth=2, label="2nd order d2 (curvature)")
ax1.plot(steps, d3_err, color=PURPLE, marker="^", markersize=5, linewidth=2, label="3rd order d3 (tensor)")
ax1.plot(steps, d4_err, color=CYAN, marker="d", markersize=5, linewidth=2, label="4th order d4 (closure)")

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.invert_xaxis()
ax1.set_xlabel("finite-difference step size (h)", color=TEXT_MUTED, fontsize=10)
ax1.set_ylabel("absolute error vs. exact derivative", color=TEXT_MUTED, fontsize=10)
ax1.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.6)
ax1.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
for spine in ax1.spines.values():
    spine.set_color(BORDER_CARD)
ax1.tick_params(colors=TEXT_MUTED)

# Panel 2: Unit interval fixture (0.0, 1.0) at p = 0.65
unit = report["unit_interval_fixture"]
unit_steps = [r["step"] for r in unit["step_size_grid"]]
unit_d1_err = [max(r["d1_error"], 1e-16) for r in unit["step_size_grid"]]
unit_d2_err = [max(r["d2_error"], 1e-16) for r in unit["step_size_grid"]]
unit_d3_err = [max(r["d3_error"], 1e-16) for r in unit["step_size_grid"]]
unit_d4_err = [max(r["d4_error"], 1e-16) for r in unit["step_size_grid"]]

ax2.set_facecolor(BG_CARD)
ax2.set_title(f"Unit Interval Fixture: F1 ∈ ({unit['domain']['lower']}, {unit['domain']['upper']}) at F1 = {unit['nominal_value']}",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

ax2.plot(unit_steps, unit_d1_err, color=TEAL, marker="o", markersize=5, linewidth=2, label="1st order d1")
ax2.plot(unit_steps, unit_d2_err, color=ORANGE, marker="s", markersize=5, linewidth=2, label="2nd order d2")
ax2.plot(unit_steps, unit_d3_err, color=PURPLE, marker="^", markersize=5, linewidth=2, label="3rd order d3")
ax2.plot(unit_steps, unit_d4_err, color=CYAN, marker="d", markersize=5, linewidth=2, label="4th order d4")

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.invert_xaxis()
ax2.set_xlabel("finite-difference step size (h)", color=TEXT_MUTED, fontsize=10)
ax2.set_ylabel("absolute error vs. exact derivative", color=TEXT_MUTED, fontsize=10)
ax2.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.6)
ax2.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
for spine in ax2.spines.values():
    spine.set_color(BORDER_CARD)
ax2.tick_params(colors=TEXT_MUTED)

plt.tight_layout(rect=[0, 0.03, 1, 0.92])
fig1.savefig(ASSETS_DIR / "parameter-domains-convergence.svg", bbox_inches="tight", facecolor=fig1.get_facecolor())
fig1.savefig(ASSETS_DIR / "parameter-domains-convergence.png", dpi=200, bbox_inches="tight", facecolor=fig1.get_facecolor())
plt.close(fig1)

# ==============================================================================
# Figure 2: Manifold Retraction & Uncertainty Sampling Boundary Preservation
# ==============================================================================
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_PAGE)
fig2.suptitle("Bounded Parameter Chart: Smooth Retraction & Guaranteed Boundary Containment",
              fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig2.text(0.5, 0.93,
          "Scaled-logit coordinate chart maps ℝ onto (lower, upper) bijectively with natural boundary Jacobian vanishing",
          ha="center", fontsize=9.5, color=TEXT_MUTED)

# Panel 1: Retraction mapping p(theta)
lower = canon["domain"]["lower"]
upper = canon["domain"]["upper"]
theta_grid = np.linspace(-8, 8, 400)
p_grid = lower + (upper - lower) / (1.0 + np.exp(-theta_grid))
d1_grid = (p_grid - lower) * (upper - p_grid) / (upper - lower)

ax3.set_facecolor(BG_CARD)
ax3.set_title("Retraction Map p(θ) & Boundary Asymptotics", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

# Prohibited zones
ax3.axhspan(-1.0, lower, color=RED, alpha=0.15, label="Prohibited (p ≤ lower)")
ax3.axhspan(upper, upper + 2.0, color=RED, alpha=0.15, label="Prohibited (p ≥ upper)")
ax3.axhline(lower, color=RED, linestyle="--", linewidth=1.2, alpha=0.7)
ax3.axhline(upper, color=RED, linestyle="--", linewidth=1.2, alpha=0.7)

ax3.plot(theta_grid, p_grid, color=TEAL, linewidth=2.5, label="Retraction p(θ)")
ax3.plot(theta_grid, d1_grid, color=ORANGE, linestyle=":", linewidth=2, label="Jacobian dp/dθ (delta-method SE)")

# Nominal Ka point
nom_theta = canon["chart_coordinate"]
nom_p = canon["nominal_value"]
ax3.plot(nom_theta, nom_p, marker="*", markersize=12, color="#fef08a", zorder=5, label=f"Nominal Ka = {nom_p} (θ = {nom_theta:.2f})")

ax3.set_xlim(-8, 8)
ax3.set_ylim(-0.5, 11.0)
ax3.set_xlabel("unconstrained coordinate (θ ∈ ℝ)", color=TEXT_MUTED, fontsize=10)
ax3.set_ylabel("natural parameter value (p)", color=TEXT_MUTED, fontsize=10)
ax3.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.6)
ax3.legend(loc="center left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
for spine in ax3.spines.values():
    spine.set_color(BORDER_CARD)
ax3.tick_params(colors=TEXT_MUTED)

# Panel 2: Uncertainty sampling distribution (N = 10,000)
sampling = report["uncertainty_sampling"]
hist = sampling["histogram"]
bin_edges = np.array(hist["bin_edges"])
counts = np.array(hist["counts"])
bin_widths = bin_edges[1:] - bin_edges[:-1]
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

ax4.set_facecolor(BG_CARD)
ax4.set_title(f"Uncertainty Draws: N = {sampling['n_samples']:,} (100% Boundary Preserved)",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

ax4.axvspan(-1.0, lower, color=RED, alpha=0.15, label="Prohibited zone")
ax4.axvspan(upper, upper + 2.0, color=RED, alpha=0.15)
ax4.axvline(lower, color=RED, linestyle="--", linewidth=1.2, alpha=0.7)
ax4.axvline(upper, color=RED, linestyle="--", linewidth=1.2, alpha=0.7)

# Bar chart for histogram
ax4.bar(bin_centers, counts, width=bin_widths * 0.9, color=CYAN, alpha=0.7, edgecolor=BORDER_CARD, label="Replicate draws")

# Quantile vertical lines
ax4.axvline(sampling["median_p"], color=TEAL, linewidth=2, linestyle="-", label=f"Median: {sampling['median_p']:.2f}")
ax4.axvline(sampling["q025"], color=ORANGE, linewidth=1.5, linestyle="--", label=f"2.5% CI: {sampling['q025']:.2f}")
ax4.axvline(sampling["q975"], color=ORANGE, linewidth=1.5, linestyle="--", label=f"97.5% CI: {sampling['q975']:.2f}")

ax4.set_xlim(-0.5, 10.5)
ax4.set_xlabel("parameter value in natural units (Ka)", color=TEXT_MUTED, fontsize=10)
ax4.set_ylabel("replicate draw count", color=TEXT_MUTED, fontsize=10)
ax4.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.6)
ax4.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)
for spine in ax4.spines.values():
    spine.set_color(BORDER_CARD)
ax4.tick_params(colors=TEXT_MUTED)

# Annotations showing min/max strictly within interior
ax4.text(0.05, 0.45,
         f"Boundary Breaches: {sampling['boundary_breaches']}\n"
         f"Min draw: {sampling['min_p']:.4f} > {lower}\n"
         f"Max draw: {sampling['max_p']:.4f} < {upper}\n"
         f"Chart spread: σ_θ = {sampling['sigma_theta']:.1f}",
         transform=ax4.transAxes,
         bbox=dict(boxstyle="round,pad=0.5", facecolor=BG_CARD, edgecolor=TEAL, alpha=0.9),
         color=TEXT_LIGHT, fontsize=8.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.92])
fig2.savefig(ASSETS_DIR / "parameter-domains-replicate-bounds.svg", bbox_inches="tight", facecolor=fig2.get_facecolor())
fig2.savefig(ASSETS_DIR / "parameter-domains-replicate-bounds.png", dpi=200, bbox_inches="tight", facecolor=fig2.get_facecolor())
plt.close(fig2)

print(f"Generated parameter domain validation diagnostics in {ASSETS_DIR}")
