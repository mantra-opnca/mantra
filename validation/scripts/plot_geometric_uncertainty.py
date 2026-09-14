#!/usr/bin/env python3
"""Render single-pass geometric uncertainty and secondary SIR diagnostics."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


args = sys.argv[1:]
ROOT = Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
MODE = "full"
if "--mode" in args:
    MODE = args[args.index("--mode") + 1]
if MODE not in ("smoke", "full"):
    print(f"Error: unknown --mode {MODE!r} (expected 'smoke' or 'full')", file=sys.stderr)
    sys.exit(1)

REPORT_NAME = "draws.json" if MODE == "full" else "draws_smoke.json"
ORACLE_NAME = "external_oracle.json" if MODE == "full" else "external_oracle_smoke.json"
REPORT = json.loads((ROOT / "validation/geometric_uncertainty/reports" / REPORT_NAME).read_text())
ORACLE = json.loads((ROOT / "validation/geometric_uncertainty/reports" / ORACLE_NAME).read_text())
ASSETS = ROOT / "validation/geometric_uncertainty/assets"
ASSETS.mkdir(parents=True, exist_ok=True)
ASSET_SUFFIX = "" if MODE == "full" else "-smoke"

method_labels = {
    "current_dense_fixed_diagonal_variance_blocks": "Block covariance",
    "full_observed_hessian_affine_retraction": "Observed affine",
    "expected_block_product_affine_retraction": "Expected affine",
    "expected_block_product_connection_corrected": "Expected connection",
}
method_colors = {
    "current_dense_fixed_diagonal_variance_blocks": "#f59e0b",
    "full_observed_hessian_affine_retraction": "#38bdf8",
    "expected_block_product_affine_retraction": "#22c55e",
    "expected_block_product_connection_corrected": "#a78bfa",
}
def quantile_curve(values):
    ordered = np.sort(np.asarray(values, dtype=float))
    return np.arange(1, len(ordered) + 1) / len(ordered), ordered


plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.patch.set_facecolor("#0f172a")
for axis in axes.flat:
    axis.set_facecolor("#111827")
    axis.grid(color="#334155", alpha=0.35)

for axis, fixture in zip(axes[0], REPORT["fixtures"]):
    dimension = fixture["dimension"]
    grid = np.linspace(0.001, 0.995, 400)
    axis.plot(grid, stats.chi2.ppf(grid, dimension), "--", color="#f8fafc", linewidth=2, label=f"χ²({dimension})")
    conventional = next(arm for arm in fixture["sir_arms"] if arm["arm"] == "current_block_covariance")
    x_values, y_values = quantile_curve(conventional["iterations"][-1]["conventional_sir_measure"]["resampled_d_ofv"])
    axis.step(x_values, y_values, where="post", color="#ef4444", linewidth=2, label="Conventional SIR")
    for method in fixture["methods"]:
        x_values, y_values = quantile_curve([draw["d_ofv"] for draw in method["draws"]])
        axis.step(x_values, y_values, where="post", color=method_colors[method["method"]], alpha=0.9, label=method_labels[method["method"]])
    chart = "Positive chart" if fixture["fixture"].startswith("positive") else "Mixed real/bounded chart"
    axis.set(title=f"{chart}: single-pass dOFV", xlabel="Cumulative probability", ylabel="dOFV = 2 ΔNLL", xlim=(0, 1), ylim=(0, stats.chi2.ppf(0.995, dimension)))
    axis.legend(frameon=False, fontsize=7, loc="upper left")

ax = axes[1, 0]
width = 0.32
x_positions = np.arange(3)
for fixture_index, fixture in enumerate(REPORT["fixtures"]):
    oracle_fixture = ORACLE["fixtures"][fixture_index]
    # Primary diagnostic: empirical chi-square df ratio k-hat/D for each arm (iteration 2)
    dimension = fixture["dimension"]
    values = []
    for arm in fixture["sir_arms"]:
        final_it = arm["iterations"][-1]
        d_ofv = np.asarray(final_it["conventional_sir_measure"]["resampled_d_ofv"], dtype=float)
        values.append(float(np.mean(d_ofv)) / dimension)
    offset = (-0.5 if fixture_index == 0 else 0.5) * width
    bars = ax.bar(x_positions + offset, values, width=width,
                  color=["#f59e0b", "#38bdf8", "#22c55e"],
                  alpha=0.65 if fixture_index == 0 else 1.0,
                  hatch="//" if fixture_index == 0 else None,
                  label="Positive" if fixture_index == 0 else "Mixed")
    ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
ax.axhline(1.0, color="#f8fafc", linewidth=1.2, linestyle="--", label="χ²(D) expectation")
ax.set_xticks(x_positions, ["Block", "Observed\ngeometry", "Expected\ngeometry"])
ax.set(title=r"SIR empirical df ratio  $\hat{k}/D$  (iter 2, primary diagnostic)",
       ylabel=r"$\hat{k}/D = \overline{d\mathrm{OFV}_\mathrm{resample}} \;/\; D$",
       ylim=(0, 1.15))
ax.legend(frameon=False)

ax = axes[1, 1]
x_positions = np.arange(5)
colors = ["#ef4444", "#f59e0b", "#38bdf8", "#22c55e", "#a78bfa"]
for fixture_index, fixture in enumerate(ORACLE["fixtures"]):
    conventional = next(
        arm for arm in fixture["sir_arms"] if arm["arm"] == "current_block_covariance"
    )
    values = [
        conventional["final_sir_resample_d_ofv_cdf_adequacy"]["percent_of_quantile_ordinates_at_or_below_chi_square"],
        *[
            entry["percent_of_quantile_ordinates_at_or_below_chi_square"]
            for entry in fixture["method_summaries"]
        ],
    ]
    offset = (-0.5 if fixture_index == 0 else 0.5) * width
    bars = ax.bar(x_positions + offset, values, width=width, color=colors, alpha=0.65 if fixture_index == 0 else 1.0, hatch="//" if fixture_index == 0 else None, label="Positive" if fixture_index == 0 else "Mixed")
    ax.bar_label(bars, fmt="%.0f%%", fontsize=7, padding=2)
ax.set_xticks(x_positions, ["SIR", "Block", "Observed", "Expected\naffine", "Expected\nconnection"])
ax.tick_params(axis="x", labelsize=8)
ax.set(title="dOFV quantile ordinates at/below χ²", ylabel="Quantile ordinates (%)", ylim=(0, 110))
ax.legend(frameon=False)

fig.suptitle("MANTRA issue #39 · Single-pass geometry-first uncertainty", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
for suffix in ("svg", "png"):
    fig.savefig(ASSETS / f"geometric-uncertainty-diagnostics{ASSET_SUFFIX}.{suffix}", dpi=180, bbox_inches="tight")
print(f"wrote geometric uncertainty diagnostics to {ASSETS}")
