#!/usr/bin/env python3
"""Diagnostic plots for validation/solver-spike/ (issue #4's diffsol vs.
pharmsol time-box).

Three figures, matching the dark-theme convention in
plot_derivative_diagnostics.py:
  1. diffsol vs. pharmsol tolerance-convergence, for the two fixtures where
     both candidates provide a tolerance sweep (pharmsol's `analytical!`
     fixtures bypass ODE solving entirely, so no sweep applies to them).
  2. diffsol-only tolerance convergence for four representative analytical
     fixtures, showing the mechanism generalizes across fixture shapes.
  3. Bolus-fixture sensitivity comparison: adjoint vs. forward-chain-rule vs.
     finite-difference gradients, per parameter.

Not wired into `just validation` — this is a one-time comparison (the
pharmsol harness that produced half the input JSON was deliberately never
committed; see validation/solver-spike/README.md). Re-run manually with
`just validation-solver-spike-plots` against the checked-in JSON if it's
ever hand-edited.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SPIKE_DIR = ROOT / "validation" / "solver-spike"
REPORTS_DIR = SPIKE_DIR / "reports"
ASSETS_DIR = SPIKE_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("dark_background")
BG_CARD = "#111827"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"


def load(name):
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


def style_axis(ax):
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, which="both", color=GRID_COLOR, linewidth=0.6, alpha=0.7)


# ---------------------------------------------------------------------------
# 1. diffsol vs. pharmsol tolerance convergence (the two fixtures both cover)
# ---------------------------------------------------------------------------
compare_fixtures = ["one_compartment_infusion_with_stop", "stiff_linear_turnover"]
fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="#0b1020")
fig1.suptitle("diffsol vs. pharmsol: Tolerance Convergence", fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.99)
fig1.text(0.5, 0.90, "State max-abs-error vs. the independent closed-form oracle", ha="center", fontsize=9.5, color=TEXT_MUTED)

for ax, fixture in zip(axes1, compare_fixtures):
    style_axis(ax)
    diffsol_report = load(f"diffsol_{fixture}.json")
    pharmsol_report = load(f"pharmsol_{fixture}.json")
    if diffsol_report:
        grid = diffsol_report["tolerance_grid"]
        rtols = [r["rtol"] for r in grid if r["error"] is None]
        errs = [r["state_max_abs_error"] for r in grid if r["error"] is None]
        ax.plot(rtols, errs, color=TEAL, marker="o", markersize=5, linewidth=2, label="diffsol")
    if pharmsol_report and pharmsol_report.get("tolerance_sweep_applicable"):
        grid = pharmsol_report["tolerance_grid"]
        rtols = [r["rtol"] for r in grid]
        errs = [r["state_max_abs_error"] for r in grid]
        ax.plot(rtols, errs, color=ORANGE, marker="s", markersize=5, linewidth=2, linestyle="--", label="pharmsol")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("rtol = atol", color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel("state max abs error", color=TEXT_MUTED, fontsize=9)
    ax.set_title(fixture, color=TEXT_LIGHT, fontsize=10)
    ax.legend(fontsize=8, facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

fig1.tight_layout(rect=[0, 0, 1, 0.86])
fig1.savefig(ASSETS_DIR / "diffsol-vs-pharmsol-convergence.png", dpi=150, facecolor=fig1.get_facecolor())
plt.close(fig1)

# ---------------------------------------------------------------------------
# 2. diffsol-only convergence across four representative fixtures
# ---------------------------------------------------------------------------
diffsol_only = [
    "one_compartment_iv_bolus",
    "one_compartment_oral",
    "two_compartment_iv_bolus",
    "two_compartment_oral",
]
fig2, axes2 = plt.subplots(2, 2, figsize=(10, 8), facecolor="#0b1020")
fig2.suptitle("diffsol Tolerance Convergence Across Fixture Shapes", fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig2.text(0.5, 0.935, "State max-abs-error vs. rtol=atol; independent closed-form oracle", ha="center", fontsize=9.5, color=TEXT_MUTED)

for ax, fixture in zip(axes2.flat, diffsol_only):
    style_axis(ax)
    report = load(f"diffsol_{fixture}.json")
    grid = report["tolerance_grid"]
    rtols = [r["rtol"] for r in grid if r["error"] is None]
    errs = [r["state_max_abs_error"] for r in grid if r["error"] is None]
    ax.plot(rtols, errs, color=TEAL, marker="o", markersize=4, linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_title(fixture, color=TEXT_LIGHT, fontsize=9.5)
    ax.set_xlabel("rtol = atol", color=TEXT_MUTED, fontsize=8)
    ax.set_ylabel("state max abs error", color=TEXT_MUTED, fontsize=8)

fig2.tight_layout(rect=[0, 0, 1, 0.9])
fig2.savefig(ASSETS_DIR / "diffsol-convergence-by-fixture.png", dpi=150, facecolor=fig2.get_facecolor())
plt.close(fig2)

# ---------------------------------------------------------------------------
# 3. Bolus-fixture sensitivity comparison: adjoint vs. forward-chain-rule vs. FD
# ---------------------------------------------------------------------------
bolus = load("diffsol_one_compartment_iv_bolus.json")
adj = bolus["adjoint_vs_forward_vs_finite_difference"]
params = list(adj["adjoint_gradient"].keys())
adjoint_vals = [adj["adjoint_gradient"][p] for p in params]
forward_vals = [adj["forward_chain_rule_gradient"][p] for p in params]
fd_vals = [adj["finite_difference_gradient"][p] for p in params]

fig3, ax3 = plt.subplots(figsize=(8, 5), facecolor="#0b1020")
style_axis(ax3)
fig3.suptitle("Bolus Fixture: dJ/dp via Three Independent Methods", fontsize=13, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig3.text(0.5, 0.905, "J = sum of squared residuals against a fixed synthetic target", ha="center", fontsize=9, color=TEXT_MUTED)

x = range(len(params))
width = 0.25
ax3.bar([i - width for i in x], adjoint_vals, width=width, color=TEAL, label="diffsol adjoint")
ax3.bar(list(x), forward_vals, width=width, color=ORANGE, label="forward sens. x chain rule")
ax3.bar([i + width for i in x], fd_vals, width=width, color=PURPLE, label="central finite difference")
ax3.set_xticks(list(x))
ax3.set_xticklabels(params, color=TEXT_LIGHT)
ax3.set_ylabel("dJ/dp", color=TEXT_MUTED, fontsize=9)
ax3.legend(fontsize=8, facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
ax3.axhline(0, color=TEXT_MUTED, linewidth=0.8)

fig3.tight_layout(rect=[0, 0, 1, 0.88])
fig3.savefig(ASSETS_DIR / "bolus-adjoint-vs-forward-vs-fd.png", dpi=150, facecolor=fig3.get_facecolor())
plt.close(fig3)

print(f"wrote {ASSETS_DIR / 'diffsol-vs-pharmsol-convergence.png'}")
print(f"wrote {ASSETS_DIR / 'diffsol-convergence-by-fixture.png'}")
print(f"wrote {ASSETS_DIR / 'bolus-adjoint-vs-forward-vs-fd.png'}")
