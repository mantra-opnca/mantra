#!/usr/bin/env python3
"""Create publication-quality vector and raster scaling diagnostics for validation/optimizer_scaling/."""

import json
import math
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

args = sys.argv[1:]
ROOT = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
MODE = "full"
if "--mode" in args:
    MODE = args[args.index("--mode") + 1]
if MODE not in ("smoke", "full"):
    print(f"Error: unknown --mode {MODE!r} (expected 'smoke' or 'full')", file=sys.stderr)
    sys.exit(1)

SCALING_DIR = ROOT / "validation" / "optimizer_scaling"
REPORTS_DIR = SCALING_DIR / "reports"
ASSETS_DIR = SCALING_DIR / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_NAME = "optimizer_scaling_benchmark.json" if MODE == "full" else "optimizer_scaling_benchmark_smoke.json"
REPORT_PATH = REPORTS_DIR / REPORT_NAME
if not REPORT_PATH.exists():
    print(f"Report {REPORT_PATH} not found. Run cargo run --release -p mantra-fit --example optimizer_scaling_benchmark first.")
    sys.exit(1)

report = json.loads(REPORT_PATH.read_text())
tiers = report["tiers"]

# Dark theme styling matching repository standard
plt.style.use("dark_background")
BG_PAGE = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#38bdf8"
PINK = "#ec4899"
RED = "#f87171"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GREEN = "#4ade80"
GRID_COLOR = "#1e293b"

COLOR_MAP = {
    "natural-gradient": TEAL,
    "fisher": PURPLE,
    "bfgs": CYAN,
    "lbfgs": ORANGE,
    "rbfgs": PINK,
    "rtr": GREEN,
    "euclidean": RED,
}

LABEL_MAP = {
    "natural-gradient": "Natural Gradient (Manifold)",
    "fisher": "Fisher Scoring (REML)",
    "bfgs": "BFGS (Powell)",
    "lbfgs": "L-BFGS (m=10)",
    "rbfgs": "Riemannian BFGS",
    "rtr": "Riemannian Trust-Region",
    "euclidean": "Steepest Descent",
}

MARKER_MAP = {
    "natural-gradient": "o",
    "fisher": "s",
    "bfgs": "^",
    "lbfgs": "D",
    "rbfgs": "v",
    "rtr": "P",
    "euclidean": "X",
}

dims = [t["dimension"]["d_total"] for t in tiers]
opt_names = list(COLOR_MAP.keys())
# Arms the report carries but this figure does not draw are named, not silently skipped.
unplotted = sorted({o["optimizer"] for t in tiers for o in t["optimizers"]} - set(opt_names))
if unplotted:
    print(f"Not drawn in the scaling dashboard: {', '.join(unplotted)}")

# Extract data series per optimizer
step_times = {opt: [] for opt in opt_names}
total_times = {opt: [] for opt in opt_names}
delta_nlls = {opt: [] for opt in opt_names}
recovery_errs = {opt: [] for opt in opt_names}

for tier in tiers:
    dim = tier["dimension"]["d_total"]
    tier_opts = {o["optimizer"]: o for o in tier["optimizers"]}
    for opt in opt_names:
        if opt in tier_opts:
            entry = tier_opts[opt]
            step_times[opt].append(entry.get("avg_step_time_ms", 0.0))
            total_times[opt].append(entry.get("wall_clock_ms", 0.0))
            delta_nlls[opt].append(max(entry.get("delta_nll", 0.0), 0.0))
            recovery_errs[opt].append(entry.get("mean_parameter_rel_error_pct", 0.0))
        else:
            step_times[opt].append(0.0)
            total_times[opt].append(0.0)
            delta_nlls[opt].append(0.0)
            recovery_errs[opt].append(0.0)

# Create a 2x2 dashboard figure
fig, axs = plt.subplots(2, 2, figsize=(16, 12), facecolor=BG_PAGE)
fig.suptitle(
    f"MANTRA Population Optimizer Parameter Dimension Scaling (Issue #75)\n"
    f"1- to 4-Compartment Mammillary Extravascular Models (D = {', '.join(str(d) for d in dims)} Manifold Coordinates)",
    fontsize=16,
    fontweight="bold",
    color=TEXT_LIGHT,
    y=0.98,
)

for ax in axs.flat:
    ax.set_facecolor(BG_CARD)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=10)
    ax.grid(True, linestyle="--", alpha=0.3, color=GRID_COLOR)

# -------------------------------------------------------------
# Panel 1: Per-Iteration Step Time Scaling (Log-Log)
# -------------------------------------------------------------
ax1 = axs[0, 0]
for opt in opt_names:
    y_vals = step_times[opt]
    if any(y > 0 for y in y_vals):
        ax1.plot(
            dims,
            y_vals,
            marker=MARKER_MAP[opt],
            markersize=7,
            linewidth=2,
            color=COLOR_MAP[opt],
            label=LABEL_MAP[opt],
        )

# Reference asymptotic slope dashed lines
d_ref = np.array(dims, dtype=float)
# O(D) reference normalized at D=11 L-BFGS
if step_times["lbfgs"][0] > 0:
    ref_od = step_times["lbfgs"][0] * (d_ref / d_ref[0])
    ax1.plot(d_ref, ref_od, "--", color="#64748b", alpha=0.7, label="O(D) linear slope")
# O(D^2) reference
if step_times["bfgs"][0] > 0:
    ref_od2 = step_times["bfgs"][0] * (d_ref / d_ref[0]) ** 2
    ax1.plot(d_ref, ref_od2, ":", color="#94a3b8", alpha=0.7, label="O(D²) quadratic slope")

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xticks(dims)
ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax1.set_xlabel("Parameter Manifold Dimension (D = p + q(q+1)/2 + r)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax1.set_ylabel("Per-Iteration Step Time (ms, log scale)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax1.set_title("A. Per-Iteration Step Time Scaling vs Dimension D", color=TEXT_LIGHT, fontsize=12, fontweight="bold", pad=10)
ax1.legend(loc="upper left", facecolor=BG_PAGE, edgecolor=BORDER_CARD, fontsize=9)

# -------------------------------------------------------------
# Panel 2: Total Optimization Wall-Clock Time
# -------------------------------------------------------------
ax2 = axs[0, 1]
x_indices = np.arange(len(dims))
bar_width = 0.11
for i, opt in enumerate(opt_names):
    offset = (i - len(opt_names) / 2) * bar_width + bar_width / 2
    ax2.bar(
        x_indices + offset,
        total_times[opt],
        width=bar_width,
        color=COLOR_MAP[opt],
        edgecolor=BORDER_CARD,
        label=LABEL_MAP[opt],
        alpha=0.85,
    )

ax2.set_xticks(x_indices)
ax2.set_xticklabels([f"Tier {t['tier']}\n(D={d})" for t, d in zip(tiers, dims)], color=TEXT_LIGHT, fontsize=10)
ax2.set_xlabel("Parameter Tier", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax2.set_ylabel("Total Wall-Clock Time (ms)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax2.set_title("B. Total Optimization Wall-Clock Time", color=TEXT_LIGHT, fontsize=12, fontweight="bold", pad=10)
ax2.legend(loc="upper left", facecolor=BG_PAGE, edgecolor=BORDER_CARD, fontsize=9)

# -------------------------------------------------------------
# Panel 3: Monotonic Objective Reduction (Delta NLL)
# -------------------------------------------------------------
ax3 = axs[1, 0]
for opt in opt_names:
    y_vals = delta_nlls[opt]
    ax3.plot(
        dims,
        y_vals,
        marker=MARKER_MAP[opt],
        markersize=7,
        linewidth=2,
        color=COLOR_MAP[opt],
        label=LABEL_MAP[opt],
    )

ax3.set_xticks(dims)
ax3.set_xlabel("Parameter Manifold Dimension (D)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax3.set_ylabel("Objective Reduction ΔNLL = L(0) - L(final)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax3.set_title("C. Likelihood Decrease Across Dimensions", color=TEXT_LIGHT, fontsize=12, fontweight="bold", pad=10)
ax3.legend(loc="upper left", facecolor=BG_PAGE, edgecolor=BORDER_CARD, fontsize=9)

# -------------------------------------------------------------
# Panel 4: Parameter Recovery Error (% RSE)
# -------------------------------------------------------------
ax4 = axs[1, 1]
for opt in opt_names:
    y_vals = recovery_errs[opt]
    ax4.plot(
        dims,
        y_vals,
        marker=MARKER_MAP[opt],
        markersize=7,
        linewidth=2,
        color=COLOR_MAP[opt],
        label=LABEL_MAP[opt],
    )

ax4.set_xticks(dims)
ax4.set_xlabel("Parameter Manifold Dimension (D)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax4.set_ylabel("Mean Parameter Relative Error (%)", color=TEXT_LIGHT, fontsize=11, fontweight="bold")
ax4.set_title("D. Mean Parameter Recovery Error vs Ground Truth", color=TEXT_LIGHT, fontsize=12, fontweight="bold", pad=10)
ax4.legend(loc="upper right", facecolor=BG_PAGE, edgecolor=BORDER_CARD, fontsize=9)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

asset_stem = "optimizer_scaling_dashboard" if MODE == "full" else "optimizer_scaling_dashboard_smoke"
svg_path = ASSETS_DIR / f"{asset_stem}.svg"
png_path = ASSETS_DIR / f"{asset_stem}.png"

plt.savefig(svg_path, format="svg", bbox_inches="tight")
plt.savefig(png_path, format="png", dpi=200, bbox_inches="tight")
plt.close()

print(f"Generated scaling visualization assets:")
print(f"  {svg_path}")
print(f"  {png_path}")
