#!/usr/bin/env python3
"""Generate diagnostic visualization for Issue #83:
IFT population Laplace log-determinant tensor contraction optimization.

Plots:
1. Execution time comparison (Legacy vs. Optimized) across random effect dimensions q in [1, 2, 3, 4, 5, 6, 8]
2. Contraction speedup factor and machine-precision numerical equivalence

Emits:
- validation/derivatives/assets/ift_tensor_contraction_optimization.png
- validation/derivatives/assets/ift_tensor_contraction_optimization.svg
"""

import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DERIV_DIR = ROOT / "validation" / "derivatives"
REPORTS_DIR = DERIV_DIR / "reports"
ASSETS_DIR = DERIV_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Styling matching MANTRA dark theme
plt.style.use("dark_background")
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a855f7"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

bench_path = REPORTS_DIR / "ift_tensor_contraction_benchmark.json"
if not bench_path.exists():
    print(f"Error: {bench_path} does not exist", file=sys.stderr)
    sys.exit(1)

data = json.loads(bench_path.read_text())
rows = data["rows"]

qs = [r["q"] for r in rows]
dim_omegas = [r["dim_omega"] for r in rows]
theta_dims = [r["theta_dim"] for r in rows]
opt_times = [r.get("matrix_calculus_contraction_ms", r.get("optimized_contraction_ms")) for r in rows]
leg_times = [r.get("coordinate_contraction_ms", r.get("legacy_contraction_ms")) for r in rows]
speedups = [r["contraction_speedup_ratio"] for r in rows]
max_diffs = [r["max_difference"] for r in rows]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0b1020")
fig.suptitle(
    "Issue #83: IFT Laplace Log-Det Hessian Contraction Optimization",
    fontsize=14,
    fontweight="bold",
    color=TEXT_LIGHT,
    y=0.98,
)
fig.text(
    0.5,
    0.92,
    "Coordinate-free algebraic matrix calculus vs. coordinate-level tensor contractions",
    ha="center",
    fontsize=10,
    color=TEXT_MUTED,
)

# Panel 1: Execution Time (Log Scale)
ax1.set_facecolor(BG_CARD)
ax1.plot(qs, leg_times, color=ORANGE, marker="s", markersize=6, linewidth=2, label="Coordinate Contraction O(q¹⁰)")
ax1.plot(qs, opt_times, color=TEAL, marker="o", markersize=6, linewidth=2, label="Algebraic Matrix Calculus O(q⁴)")

ax1.set_yscale("log")
ax1.set_xlabel("Random Effect Dimension (q)", color=TEXT_MUTED, fontsize=10)
ax1.set_ylabel("Contraction Time per Subject (ms, log scale)", color=TEXT_MUTED, fontsize=10)
ax1.set_title("Scaling with Random Effect Dimension", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax1.grid(True, which="both", color=GRID_COLOR, linestyle="-", linewidth=0.6)
ax1.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=9)
ax1.set_xticks(qs)
ax1.set_xticklabels([f"q={q}\n(d_Ω={d})" for q, d in zip(qs, dim_omegas)])

for spine in ax1.spines.values():
    spine.set_color(BORDER_CARD)
ax1.tick_params(colors=TEXT_MUTED)

# Panel 2: Speedup Factor & Equivalence
ax2.set_facecolor(BG_CARD)
bars = ax2.bar(
    [str(q) for q in qs],
    speedups,
    color=TEAL,
    edgecolor=BORDER_CARD,
    width=0.55,
    alpha=0.85,
    label="Speedup Ratio (Coordinate / Matrix Calculus)",
)

# Add values above bars
for bar, sp, diff in zip(bars, speedups, max_diffs):
    yval = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0,
        yval + (max(speedups) * 0.02),
        f"{sp:.1f}x\n(ε≤{diff:.1e})",
        ha="center",
        va="bottom",
        fontsize=8,
        color=TEXT_LIGHT,
        fontweight="bold",
    )

ax2.set_xlabel("Random Effect Dimension (q)", color=TEXT_MUTED, fontsize=10)
ax2.set_ylabel("Contraction Speedup Factor (x)", color=TEXT_MUTED, fontsize=10)
ax2.set_title("Matrix Calculus Speedup & Equivalence", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax2.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.6, axis="y")
ax2.set_ylim(0, max(speedups) * 1.25)

for spine in ax2.spines.values():
    spine.set_color(BORDER_CARD)
ax2.tick_params(colors=TEXT_MUTED)

plt.tight_layout()
plt.subplots_adjust(top=0.85)

png_path = ASSETS_DIR / "ift_tensor_contraction_optimization.png"
svg_path = ASSETS_DIR / "ift_tensor_contraction_optimization.svg"
fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

print(f"Generated {png_path}")
print(f"Generated {svg_path}")
