#!/usr/bin/env python3
"""Create optimizer comparison diagnostic PNGs and SVGs for validation/optimizers/."""

import json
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

OPTIMIZERS_DIR = ROOT / "validation" / "optimizers"
REPORTS_DIR = OPTIMIZERS_DIR / "reports"
ASSETS_DIR = OPTIMIZERS_DIR / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_NAME = "optimizer_ablation_benchmark.json" if MODE == "full" else "optimizer_ablation_benchmark_smoke.json"
REPORT_PATH = REPORTS_DIR / REPORT_NAME
if not REPORT_PATH.exists():
    print(f"Report {REPORT_PATH} not found. Run cargo run --release -p mantra-fit --example optimizer_ablation_benchmark first.")
    sys.exit(1)

report = json.loads(REPORT_PATH.read_text())
results = report["results"]

# Styling matching repository standard dark theme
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
    "bfgs": "BFGS (Quasi-Newton, Powell)",
    "lbfgs": "L-BFGS (m=10, Powell)",
    "rbfgs": "Riemannian BFGS (Isometric Transport)",
    "rtr": "Riemannian Trust Region (Steihaug-Toint)",
    "euclidean": "Steepest Descent (Euclidean)",
}

LINESTYLE_MAP = {
    "natural-gradient": "-",
    "fisher": "-",
    "bfgs": "-",
    "lbfgs": "--",
    "rbfgs": "-.",
    "rtr": "-",
    "euclidean": ":",
}

# Find minimum objective across all runs as reference f*
valid_objs = []
for res in results:
    if "iterations" in res and res["iterations"]:
        valid_objs.extend([it["objective"] for it in res["iterations"]])
min_obj = min(valid_objs) if valid_objs else 0.0

# ==============================================================================
# Figure 1: Objective Convergence and Gradient Norm Profiles
# ==============================================================================
fig1, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 11), facecolor=BG_PAGE)
fig1.suptitle("Population NLME Optimizer Comparison: Riemannian vs. Quasi-Newton vs. Euclidean",
              fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig1.text(0.5, 0.94,
          "Benchmark on simple_population fixture: 8 subjects, 72 observations, dense Omega (3x3), 3 fixed effects",
          ha="center", fontsize=10, color=TEXT_MUTED)

for ax in (ax1, ax2, ax3, ax4):
    ax.set_facecolor(BG_CARD)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)

# Panel 1: Objective NLL vs Iteration
ax1.set_title("Objective Function (Laplace NLL) vs. Iteration", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
for res in results:
    opt = res["optimizer"]
    color = COLOR_MAP.get(opt, "#ffffff")
    style = LINESTYLE_MAP.get(opt, "-")
    label = LABEL_MAP.get(opt, opt)
    if "iterations" in res and res["iterations"]:
        iters = [it["iteration"] for it in res["iterations"]]
        objs = [it["objective"] for it in res["iterations"]]
        marker = "o" if res.get("converged", False) else "x"
        ax1.plot(iters, objs, style, color=color, linewidth=2.0, label=label)
        ax1.scatter([iters[-1]], [objs[-1]], color=color, s=50, marker=marker, zorder=5)
ax1.set_xlabel("Iteration Index", fontsize=10, color=TEXT_LIGHT)
ax1.set_ylabel("Laplace NLL", fontsize=10, color=TEXT_LIGHT)
ax1.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

# Panel 2: Log Excess Objective (f(x) - f*) vs Iteration
ax2.set_title("Log10 Excess Objective (f(x) - f* + 1e-6)", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
for res in results:
    opt = res["optimizer"]
    color = COLOR_MAP.get(opt, "#ffffff")
    style = LINESTYLE_MAP.get(opt, "-")
    label = LABEL_MAP.get(opt, opt)
    if "iterations" in res and res["iterations"]:
        iters = [it["iteration"] for it in res["iterations"]]
        excess = [np.log10(max(it["objective"] - min_obj + 1e-6, 1e-6)) for it in res["iterations"]]
        ax2.plot(iters, excess, style, color=color, linewidth=2.0, label=label)
ax2.set_xlabel("Iteration Index", fontsize=10, color=TEXT_LIGHT)
ax2.set_ylabel("log10(NLL - NLL_min + 1e-6)", fontsize=10, color=TEXT_LIGHT)
ax2.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

# Panel 3: Gradient Norm ||∇f|| vs Iteration (Log scale)
ax3.set_title("Gradient Euclidean Norm ||∇f||_2 (Log Scale)", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
for res in results:
    opt = res["optimizer"]
    color = COLOR_MAP.get(opt, "#ffffff")
    style = LINESTYLE_MAP.get(opt, "-")
    label = LABEL_MAP.get(opt, opt)
    if "iterations" in res and res["iterations"]:
        iters = [it["iteration"] for it in res["iterations"]]
        norms = [max(it["gradient_norm"], 1e-12) for it in res["iterations"]]
        ax3.semilogy(iters, norms, style, color=color, linewidth=2.0, label=label)
ax3.set_xlabel("Iteration Index", fontsize=10, color=TEXT_LIGHT)
ax3.set_ylabel("||∇f||_2", fontsize=10, color=TEXT_LIGHT)
ax3.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

# Panel 4: Objective vs Cumulative Wall-Clock Time
ax4.set_title("Laplace NLL vs. Cumulative Wall-Clock Time (s)", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
for res in results:
    opt = res["optimizer"]
    color = COLOR_MAP.get(opt, "#ffffff")
    style = LINESTYLE_MAP.get(opt, "-")
    label = LABEL_MAP.get(opt, opt)
    if "iterations" in res and res["iterations"] and "wall_clock_ms" in res:
        total_time_s = res["wall_clock_ms"] / 1000.0
        n_iters = len(res["iterations"])
        times = np.linspace(0.0, total_time_s, n_iters)
        objs = [it["objective"] for it in res["iterations"]]
        ax4.plot(times, objs, style, color=color, linewidth=2.0, label=label)
        ax4.scatter([times[-1]], [objs[-1]], color=color, s=50, zorder=5)
ax4.set_xlabel("Elapsed Time (seconds)", fontsize=10, color=TEXT_LIGHT)
ax4.set_ylabel("Laplace NLL", fontsize=10, color=TEXT_LIGHT)
ax4.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.93])
convergence_stem = "optimizer-convergence" if MODE == "full" else "optimizer-convergence-smoke"
fig1.savefig(ASSETS_DIR / f"{convergence_stem}.png", dpi=200, facecolor=BG_PAGE)
fig1.savefig(ASSETS_DIR / f"{convergence_stem}.svg", facecolor=BG_PAGE)
plt.close(fig1)

# ==============================================================================
# Figure 2: Step Size Trajectories and Parameter Recovery Errors
# ==============================================================================
fig2, (ax_step, ax_err) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_PAGE)
fig2.suptitle("Optimizer Step Sizing and Parameter Recovery Accuracy",
              fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)

for ax in (ax_step, ax_err):
    ax.set_facecolor(BG_CARD)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)

# Subplot 1: Step size profile alpha_k
ax_step.set_title("Line Search Step Size α vs. Iteration", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
for res in results:
    opt = res["optimizer"]
    color = COLOR_MAP.get(opt, "#ffffff")
    style = LINESTYLE_MAP.get(opt, "-")
    label = LABEL_MAP.get(opt, opt)
    if "iterations" in res and res["iterations"]:
        iters = [it["iteration"] for it in res["iterations"]]
        steps = [it["step"] for it in res["iterations"]]
        ax_step.plot(iters, steps, style, color=color, linewidth=2.0, label=label)
ax_step.set_xlabel("Iteration Index", fontsize=10, color=TEXT_LIGHT)
ax_step.set_ylabel("Step Size α", fontsize=10, color=TEXT_LIGHT)
ax_step.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

# Subplot 2: Parameter Recovery Errors (%)
ax_err.set_title("Parameter Estimation Error vs. Ground Truth (%)", fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
bar_opts = [r for r in results if "parameter_relative_error_pct" in r and r["parameter_relative_error_pct"]]
if bar_opts:
    param_keys = ["CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP"]
    n_params = len(param_keys)
    n_opts = len(bar_opts)
    x = np.arange(n_params)
    width = 0.8 / n_opts

    for idx, r in enumerate(bar_opts):
        opt = r["optimizer"]
        color = COLOR_MAP.get(opt, "#ffffff")
        label = LABEL_MAP.get(opt, opt)
        errs = [r["parameter_relative_error_pct"].get(k, 0.0) for k in param_keys]
        ax_err.bar(x + idx * width - 0.4 + width / 2, errs, width, label=label, color=color, alpha=0.85)

    ax_err.set_xticks(x)
    ax_err.set_xticklabels(param_keys, color=TEXT_LIGHT, fontsize=10)
    ax_err.set_ylabel("Relative Error (%)", fontsize=10, color=TEXT_LIGHT)
    ax_err.legend(loc="upper right", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.93])
step_profile_stem = "optimizer-step-profile" if MODE == "full" else "optimizer-step-profile-smoke"
fig2.savefig(ASSETS_DIR / f"{step_profile_stem}.png", dpi=200, facecolor=BG_PAGE)
fig2.savefig(ASSETS_DIR / f"{step_profile_stem}.svg", facecolor=BG_PAGE)
plt.close(fig2)

print(f"Generated optimizer validation diagnostics in {ASSETS_DIR}")
