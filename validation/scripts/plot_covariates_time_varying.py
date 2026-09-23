#!/usr/bin/env python3
"""Dashboard for the issue #60 Stage 2 time-varying (series-backed) declared covariate example.

A: the oracle trajectory check — the correct segmented `one_compartment_linear` curve (WT changes
once, at the series-declared breakpoint) against the "naive" curve produced when the event
document only ever declares the baseline value, both run through the real `mantra` CLI.
A2: the same two curves' percent difference from the hand closed-form oracle over time — the
correct curve tracks zero throughout; the naive curve is exact only before the breakpoint and
diverges (a real, growing error, not noise) afterward.

B: cross-kernel consistency — `one_compartment_linear`, `mammillary_linear` (negligible
peripheral) and `generic_ode` all fed the identical series-declared scenario, log-scale relative
error against the same closed-form oracle.

C: recovery — `THETA_ALLO`'s fitted point + 95% CI (series-aware fit) against the naive-baseline
fit's point estimate and the generative truth.

D1/D2: recovery — final objective (NLL) and fitted omega(ETA_CL), series-aware vs. naive-baseline,
against truth.
"""
import json
import math
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dashboard_style as ds

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "covariates_time_varying"
REPORTS = BASE / "reports"
ASSETS = BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

oracle = json.loads((REPORTS / "oracle_check.json").read_text())
fit_series = json.loads((REPORTS / "fit_series_aware.json").read_text())
fit_naive = json.loads((REPORTS / "fit_naive_baseline.json").read_text())

TRUTH_THETA_ALLO = 0.75
TRUTH_OMEGA = 0.09

ds.use()

fig = plt.figure(figsize=(13, 12))
gs = fig.add_gridspec(3, 2, height_ratios=[2.6, 1.0, 1.6], hspace=0.55, wspace=0.32)
ax_a = fig.add_subplot(gs[0, 0])
ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a)
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 1])
ax_d1 = fig.add_subplot(gs[2, 0])
ax_d2 = fig.add_subplot(gs[2, 1])
fig.suptitle(
    "Issue #60 Stage 2: time-varying (series-backed) declared covariate",
    fontsize=13, fontweight="bold", color=ds.TEXT_LIGHT,
)

# Panel A: oracle trajectory, correct (segmented) vs. naive (baseline-frozen), production CLI output.
oracle_curve = oracle["oracle_curve"]
correct_curve = oracle["kernel_curves"]["one_compartment_linear"]
naive_curve = oracle["naive_curve"]
times = [p["time"] for p in oracle_curve]
ax_a.set_title(
    f"A. Oracle check: WT {oracle['wt1']:.0f}→{oracle['wt2']:.1f} kg at "
    f"t={oracle['t_break']:.1f}h (production CLI output)",
    fontsize=11, fontweight="bold", color=ds.TEXT_LIGHT,
)
ax_a.plot(times, [p["value"] for p in oracle_curve], color=ds.TEXT_MUTED, lw=3.2, alpha=0.5, label="Hand closed-form oracle")
ax_a.plot(times, [p["value"] for p in correct_curve], color=ds.TEAL, lw=1.6, ls="--", label="mantra simulate (series declared, correct)")
ax_a.plot(times, [p["value"] for p in naive_curve], color=ds.ORANGE, lw=1.6, ls="--", label="mantra simulate (naive baseline-only)")
ax_a.axvline(oracle["t_break"], color=ds.PURPLE, lw=1.3, ls=":", label="Series-declared breakpoint")
ax_a.set_ylabel("Central concentration", color=ds.TEXT_LIGHT)
ax_a.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_a.tick_params(labelbottom=False)
ax_a.legend(loc="upper right", fontsize=8, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel A2: percent difference from the same oracle, correct vs. naive -- makes the naive curve's
# post-breakpoint divergence visible as a real, growing error rather than a barely-visible offset
# on panel A's own linear-concentration scale.
correct_pct = [100.0 * (c["value"] - o["value"]) / o["value"] for c, o in zip(correct_curve, oracle_curve)]
naive_pct = [100.0 * (n["value"] - o["value"]) / o["value"] for n, o in zip(naive_curve, oracle_curve)]
ax_a2.axhline(0.0, color=ds.TEXT_MUTED, lw=1.0)
ax_a2.plot(times, correct_pct, color=ds.TEAL, lw=1.8, label="Correct (series declared)")
ax_a2.plot(times, naive_pct, color=ds.ORANGE, lw=1.8, label="Naive (baseline-only)")
ax_a2.axvline(oracle["t_break"], color=ds.PURPLE, lw=1.3, ls=":")
ax_a2.set_xlabel("Time (h)", color=ds.TEXT_LIGHT)
ax_a2.set_ylabel("% diff. vs.\noracle", color=ds.TEXT_LIGHT, fontsize=9)
ax_a2.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_a2.legend(loc="lower left", fontsize=7.5, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel B: cross-kernel consistency, log-scale relative error vs. the same closed-form oracle.
kernels = ["one_compartment_linear", "mammillary_linear", "generic_ode"]
labels = ["one_compartment\n_linear", "mammillary_linear\n(negligible periph.)", "generic_ode\n(diffsol)"]
errs = [max(oracle["max_relative_error"][k], 1e-17) for k in kernels]
ax_b.set_title("B. Cross-kernel consistency vs. oracle (log scale)", fontsize=11, fontweight="bold", color=ds.TEXT_LIGHT)
x = range(len(kernels))
ax_b.bar(list(x), [math.log10(e) for e in errs], width=0.5, color=[ds.TEAL, ds.BLUE, ds.PINK])
for i, e in enumerate(errs):
    ax_b.text(i, math.log10(e) + 0.5, f"{e:.1e}", ha="center", fontsize=8, color=ds.TEXT_LIGHT)
ax_b.set_xticks(list(x))
ax_b.set_xticklabels(labels, fontsize=8, color=ds.TEXT_MUTED)
ax_b.set_ylabel("log10(max rel. error)", color=ds.TEXT_LIGHT)
ax_b.set_ylim(-16, 2)
ax_b.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")

# Panel C: recovery, THETA_ALLO point + 95% CI.
theta_series = next(
    s for s in fit_series["uncertainty"]["parameter_summaries"]
    if s["descriptor"]["parameter"] == "THETA_ALLO"
)
theta_est = theta_series["natural"]["estimate"]
theta_lo = theta_series["natural"]["quantiles"][0]["value"]
theta_hi = theta_series["natural"]["quantiles"][2]["value"]
theta_naive = next(p["value"] for p in fit_naive["model"]["parameters"] if p["id"] == "THETA_ALLO")

ax_c.set_title("C. Recovery: THETA_ALLO", fontsize=11, fontweight="bold", color=ds.TEXT_LIGHT)
ax_c.errorbar([0], [theta_est], yerr=[[theta_est - theta_lo], [theta_hi - theta_est]], fmt="o", color=ds.TEAL, capsize=6, markersize=9, label="Series-aware (95% CI)")
ax_c.scatter([1], [theta_naive], color=ds.ORANGE, s=80, marker="x", label="Naive baseline-only")
ax_c.axhline(TRUTH_THETA_ALLO, color=ds.TEXT_MUTED, lw=1.5, ls="--", label="Truth (0.75)")
ax_c.set_xlim(-0.6, 1.6)
ax_c.set_xticks([0, 1])
ax_c.set_xticklabels(["series-\naware", "naive"], color=ds.TEXT_MUTED, fontsize=8)
ax_c.set_ylabel("THETA_ALLO", color=ds.TEXT_LIGHT)
ax_c.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")
ax_c.legend(loc="lower center", fontsize=7, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel D1/D2: recovery, objective and omega(ETA_CL), as two plain bar charts (no twin axes).
obj_series = fit_series["iterations"][-1]["objective"]
obj_naive = fit_naive["iterations"][-1]["objective"]
omega_series = fit_series["model"]["random_effects"][0]["covariance"][0][0]
omega_naive = fit_naive["model"]["random_effects"][0]["covariance"][0][0]

ax_d1.set_title("D1. Final objective (NLL)", fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT)
ax_d1.bar([0, 1], [obj_series, obj_naive], width=0.5, color=[ds.TEAL, ds.ORANGE])
for i, v in enumerate([obj_series, obj_naive]):
    ax_d1.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8.5, color=ds.TEXT_LIGHT)
ax_d1.set_xticks([0, 1])
ax_d1.set_xticklabels(["series-aware", "naive baseline-only"], color=ds.TEXT_MUTED, fontsize=8.5)
ax_d1.set_ylabel("Objective (final NLL)", color=ds.TEXT_LIGHT)
ax_d1.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")

ax_d2.set_title("D2. Fitted omega(ETA_CL) vs. truth", fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT)
ax_d2.bar([0, 1], [omega_series, omega_naive], width=0.5, color=[ds.TEAL, ds.ORANGE])
for i, v in enumerate([omega_series, omega_naive]):
    ax_d2.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=8.5, color=ds.TEXT_LIGHT)
ax_d2.axhline(TRUTH_OMEGA, color=ds.TEXT_MUTED, lw=1.5, ls="--")
ax_d2.text(1.45, TRUTH_OMEGA, f"truth ({TRUTH_OMEGA})", ha="right", va="bottom", fontsize=8, color=ds.TEXT_MUTED)
ax_d2.set_xlim(-0.6, 1.6)
ax_d2.set_xticks([0, 1])
ax_d2.set_xticklabels(["series-aware", "naive baseline-only"], color=ds.TEXT_MUTED, fontsize=8.5)
ax_d2.set_ylabel("omega(ETA_CL)", color=ds.TEXT_LIGHT)
ax_d2.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")

plt.tight_layout(rect=[0, 0, 1, 0.96])
png = ASSETS / "covariates-time-varying.png"
svg = ASSETS / "covariates-time-varying.svg"
fig.savefig(png, dpi=200, facecolor=ds.BG_DARK)
fig.savefig(svg, facecolor=ds.BG_DARK)
plt.close(fig)
print(f"Saved {png} and {svg}")
