#!/usr/bin/env python3
"""Plot exact-adjoint equivalence, cost, and validation-only unroll convergence.

`--mode full` reads `reports/analytical_benchmark.json` (ten repeats, on demand) and writes
`assets/adjoint-laplace-evidence.{png,svg}`; `--mode smoke` (two repeats, `just validation`) reads
and writes only the smoke-marked `..._smoke.json` / `...-smoke.{png,svg}` (`evidence_tier.py`,
issue #273).
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
LAYER = ROOT / "validation" / "adjoint_laplace"
REPORT = evidence_tier.report_path(LAYER / "reports", "analytical_benchmark", args.mode)
GEOMETRY_REPORT = LAYER / "reports" / "oral_ebe_sensitivity_geometry.json"
ASSETS = LAYER / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

data = json.loads(REPORT.read_text())
if data["mode"] != args.mode:
    sys.exit(f"{REPORT} says mode {data['mode']!r}, expected {args.mode!r}")
geometry = json.loads(GEOMETRY_REPORT.read_text())["ebe_sensitivity"]
unroll = data["validation_only_full_unroll"]["iteration_grid"]

plt.style.use("dark_background")
background = "#0b1020"
panel = "#111827"
border = "#334155"
text = "#f8fafc"
muted = "#a7b3c7"
teal = "#2dd4bf"
orange = "#fb923c"
purple = "#c084fc"

fig, axes_grid = plt.subplots(2, 2, figsize=(12.5, 9), facecolor=background)
axes = axes_grid.ravel()
fig.suptitle(
    "Exact Implicit-Adjoint Gradient: Equivalence, Cost, and Unroll Convergence",
    color=text,
    fontsize=14,
    fontweight="bold",
)

ax = axes[0]
ax.set_facecolor(panel)
methods = ["Full IFT\ngradient + Hessian", "Implicit adjoint\ngradient only"]
times = [
    data["full_ift_gradient_hessian_mean_ms"],
    data["implicit_adjoint_gradient_mean_ms"],
]
bars = ax.bar(methods, times, color=[orange, teal], width=0.58)
for bar, value in zip(bars, times):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value * 1.025,
        f"{value:.1f} ms",
        ha="center",
        va="bottom",
        color=text,
        fontsize=10,
    )
ax.text(
    0.5,
    0.78,
    f"{data['gradient_speedup']:.2f}× fixture speedup",
    transform=ax.transAxes,
    ha="center",
    color=muted,
)
ax.set_ylim(0, max(times) * 1.15)
ax.set_ylabel("Mean wall time per population evaluation (ms)", color=muted)
ax.set_title("Gradient request cost", color=text, fontweight="bold")

ax = axes[1]
ax.set_facecolor(panel)
labels = ["gradient\ndifference", "adjoint-solve\nresidual"]
values = [
    data["max_abs_gradient_difference"],
    data["max_adjoint_solve_relative_residual"],
]
bars = ax.bar(labels, values, color=[purple, teal], width=0.58)
ax.set_yscale("log")
ax.set_ylim(1e-17, 1e-13)
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value * 1.5,
        f"{value:.2e}",
        ha="center",
        va="bottom",
        color=text,
        fontsize=9,
    )
ax.set_ylabel("Absolute or relative discrepancy (log scale)", color=muted)
ax.set_title("Numerical equivalence", color=text, fontweight="bold")

ax = axes[2]
ax.set_facecolor(panel)
steps = [row["newton_steps"] for row in unroll]
errors = [max(row["absolute_error_vs_implicit"], 1e-18) for row in unroll]
residuals = [max(row["mode_stationarity_residual"], 1e-18) for row in unroll]
ax.plot(steps, errors, color=orange, marker="o", linewidth=2, label="gradient error vs implicit")
ax.plot(steps, residuals, color=teal, marker="s", linewidth=2, label="mode stationarity residual")
ax.set_yscale("log")
ax.set_xticks(steps)
ax.set_xlabel("Frozen Newton iteration count", color=muted)
ax.set_ylabel("Discrepancy (log scale)", color=muted)
ax.set_title("Validation-only unroll path", color=text, fontweight="bold")
ax.legend(facecolor=panel, edgecolor=border, fontsize=8)

ax = axes[3]
ax.set_facecolor(panel)
norm_labels = ["exact full", "STOP", "EBE correction"]
norms = [
    geometry["full_dual_metric_norm"],
    geometry["stop_dual_metric_norm"],
    geometry["correction_dual_metric_norm"],
]
bars = ax.bar(norm_labels, norms, color=[purple, orange, teal], width=0.58)
for bar, value in zip(bars, norms):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + max(norms) * 0.025,
        f"{value:.3f}",
        ha="center",
        color=text,
        fontsize=9,
    )
ax.text(
    0.5,
    0.95,
    f"correction/full = {geometry['correction_to_full_ratio']:.2f}; "
    f"cos(full, STOP) = {geometry['full_stop_dual_metric_cosine']:.3f}",
    transform=ax.transAxes,
    ha="center",
    color=muted,
    fontsize=9,
)
ax.set_ylim(0, max(norms) * 1.25)
ax.set_ylabel("Covector norm under declared dual metric", color=muted)
ax.set_title("Information-geometric STOP diagnostic", color=text, fontweight="bold")

for ax in axes:
    ax.grid(True, axis="y", color=border, linewidth=0.6, alpha=0.7)
    ax.tick_params(colors=muted)
    for spine in ax.spines.values():
        spine.set_color(border)

fig.text(
    0.5,
    0.015,
    "Oral analytical fixture, 2 subjects, joint derivative dimension 8; timing is fixture evidence.",
    ha="center",
    color=muted,
    fontsize=9,
)
plt.tight_layout(rect=(0, 0.035, 1, 0.94))

for suffix in ("png", "svg"):
    output = evidence_tier.asset_path(ASSETS, "adjoint-laplace-evidence", suffix, args.mode)
    fig.savefig(output, dpi=200 if suffix == "png" else None, bbox_inches="tight", facecolor=background)
    if suffix == "svg":
        output.write_bytes(
            ("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n").encode()
        )
    print(f"Generated {output}")
plt.close(fig)

figure_name = evidence_tier.asset_name("adjoint-laplace-evidence", "png", args.mode)
block = f"""![Four-panel evidence: runtime, numerical equivalence, unrolled-Newton convergence, and the information-geometric STOP diagnostic](assets/{figure_name})

Timings are the mean of {data['repeats']} release-mode population evaluations (`{args.mode}` tier).

| Quantity | Full IFT gradient + Hessian | Implicit-adjoint gradient | Comparison |
|---|---:|---:|---:|
| Mean population evaluation | {data['full_ift_gradient_hessian_mean_ms']:.3g} ms | {data['implicit_adjoint_gradient_mean_ms']:.3g} ms | {data['gradient_speedup']:.1f}x faster |
| Highest required order | 4 | 3 | fourth-order tensor avoided |
| Canonical highest-order scalars at joint dimension {data['joint_derivative_dimension']} | {data['canonical_third_order_scalars']} third + {data['canonical_fourth_order_scalars_avoided']} fourth | {data['canonical_third_order_scalars']} third | {data['highest_derivative_storage_ratio_full_over_adjoint']:.2f}x ratio |
| Maximum absolute gradient difference | — | — | `{data['max_abs_gradient_difference']:.2e}` |
| Maximum adjoint-solve relative residual | — | `{data['max_adjoint_solve_relative_residual']:.2e}` | near machine precision |"""
readme = evidence_tier.splice_readme_blocks(
    LAYER, args.mode, {"benchmark": block},
    title="Exact implicit-adjoint Laplace gradient: benchmark", full_recipe="adjoint-laplace-benchmark-full",
)
print(f"Generated {readme}")
