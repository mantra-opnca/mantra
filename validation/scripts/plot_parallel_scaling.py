#!/usr/bin/env python3
"""
Generates publication-quality SVG visual and tabular assets for the validation/parallel layer.
Reads: validation/parallel/reports/parallel_scaling_report.json
Outputs:
  - validation/parallel/assets/strong_scaling_speedup.svg
  - validation/parallel/assets/parallel_efficiency.svg
  - validation/parallel/assets/optimizer_parallel_speedup.svg
  - validation/parallel/assets/robustness_objective_trajectories.svg
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    root = Path(__file__).resolve().parent.parent.parent
    report_path = root / "validation/parallel/reports/parallel_scaling_report.json"
    assets_dir = root / "validation/parallel/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if not report_path.exists():
        print(f"Report not found at {report_path}")
        return

    with open(report_path) as f:
        data = json.load(f)

    # Style configuration
    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans, Helvetica, Arial',
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
    })

    # 1. Strong Scaling Speedup Curve
    scaling = data.get("scaling_sweep", [])
    if scaling:
        threads = [x["threads"] for x in scaling]
        eval_speedups = [x["evaluation_speedup"] for x in scaling]
        closure_speedups = [x["closure_speedup"] for x in scaling]

        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.plot(threads, threads, 'k--', linewidth=1.5, label='Ideal Linear Speedup ($y = x$)', alpha=0.7)
        ax.plot(threads, closure_speedups, 'o-', color='#1f77b4', linewidth=2.5, markersize=8, label='Exact 4th-Order Closure (Hessian/IFT)')
        ax.plot(threads, eval_speedups, 's-', color='#2ca02c', linewidth=2.5, markersize=8, label='Population Evaluation (MAP Solves)')

        ax.set_xlabel('CPU Threads / Cores')
        ax.set_ylabel('Speedup Factor ($T_1 / T_N$)')
        ax.set_title('Strong Scaling Speedup on 300-Subject Multidose Cohort (56,401 events)')
        ax.set_xticks(threads)
        ax.legend(loc='upper left', frameon=True)
        ax.set_xlim(0.5, max(threads) + 0.5)
        ax.set_ylim(0.5, max(threads) + 1.0)

        # Annotate points
        for t, s in zip(threads, closure_speedups):
            ax.annotate(f"{s:.1f}x", (t, s), textcoords="offset points", xytext=(0, 8), ha='center', fontweight='bold', color='#1f77b4')

        fig.tight_layout()
        speedup_fig = assets_dir / "strong_scaling_speedup.svg"
        fig.savefig(speedup_fig, format='svg')
        plt.close(fig)
        print(f"Wrote {speedup_fig}")

    # 2. Parallel Efficiency Plot
    if scaling:
        fig, ax = plt.subplots(figsize=(8, 5))
        closure_eff = [x["closure_efficiency_pct"] for x in scaling]
        eval_eff = [x["evaluation_efficiency_pct"] for x in scaling]

        ax.axhline(100, color='gray', linestyle='--', linewidth=1.2, alpha=0.6, label='100% Ideal Efficiency')
        ax.plot(threads, closure_eff, 'o-', color='#1f77b4', linewidth=2.5, markersize=8, label='Exact 4th-Order Closure Efficiency')
        ax.plot(threads, eval_eff, 's-', color='#2ca02c', linewidth=2.5, markersize=8, label='Population Evaluation Efficiency')

        ax.set_xlabel('CPU Threads / Cores')
        ax.set_ylabel('Parallel Efficiency (%)')
        ax.set_title('Parallel Efficiency ($E_N = \\text{Speedup} / N \\times 100\\%$)')
        ax.set_xticks(threads)
        ax.set_ylim(40, 110)
        ax.legend(loc='lower left', frameon=True)

        for t, e in zip(threads, closure_eff):
            ax.annotate(f"{e:.1f}%", (t, e), textcoords="offset points", xytext=(0, -15), ha='center', fontweight='bold', color='#1f77b4')

        fig.tight_layout()
        eff_fig = assets_dir / "parallel_efficiency.svg"
        fig.savefig(eff_fig, format='svg')
        plt.close(fig)
        print(f"Wrote {eff_fig}")

    # 3. Optimizer Multi-Core vs Single-Core Speedup
    opt_scaling = data.get("optimizer_scaling", [])
    if opt_scaling:
        optimizers = [x["optimizer"] for x in opt_scaling]
        seq_times = [x["single_core_wall_clock_s"] for x in opt_scaling]
        par_times = [x["parallel_wall_clock_s"] for x in opt_scaling]
        speedups = [x["parallel_speedup"] for x in opt_scaling]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

        y_pos = np.arange(len(optimizers))
        bar_height = 0.35

        ax1.barh(y_pos + bar_height/2, seq_times, bar_height, label='Single-Core (1 Thread)', color='#d62728', alpha=0.85)
        ax1.barh(y_pos - bar_height/2, par_times, bar_height, label=f'Multi-Core ({opt_scaling[0].get("parallel_threads", 14)} Threads)', color='#1f77b4', alpha=0.85)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(optimizers)
        ax1.invert_yaxis()
        ax1.set_xlabel('Wall-Clock Time per Step (seconds)')
        ax1.set_title('Wall-Clock Execution Time per Step')
        ax1.legend(loc='lower right', frameon=True)

        # Speedups bar chart
        bars = ax2.barh(y_pos, speedups, 0.5, color='#2ca02c', alpha=0.85)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([])
        ax2.invert_yaxis()
        ax2.set_xlabel('Parallel Speedup Factor ($T_{\\text{single}} / T_{\\text{parallel}}$)')
        ax2.set_title('Parallel Speedup Across All 7 Optimizers')
        ax2.set_xlim(0, max(speedups) * 1.25)

        for bar, s in zip(bars, speedups):
            ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2, f"{s:.1f}x", va='center', fontweight='bold')

        fig.tight_layout()
        opt_fig = assets_dir / "optimizer_parallel_speedup.svg"
        fig.savefig(opt_fig, format='svg')
        plt.close(fig)
        print(f"Wrote {opt_fig}")

    # 4. Robustness Objective Trajectories
    regimes = data.get("robustness_regimes", [])
    if regimes:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for regime, color in zip(regimes, colors):
            name = regime["regime"]
            iters = regime.get("iterations", [])
            if iters:
                it_nums = [x["iteration"] for x in iters]
                init_obj = iters[0]["objective"]
                delta_nlls = [init_obj - x["objective"] for x in iters]
                ax.plot(it_nums, delta_nlls, 'o-', color=color, linewidth=2, label=f"{name} (ΔNLL: {regime['objective_reduction']:.1f})")

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Objective Reduction $\\Delta$NLL ($f(x_0) - f(x_k)$)')
        ax.set_title('Natural Gradient Objective Reduction from 5 Wrong Initial Regimes')
        ax.legend(loc='center right', frameon=True)

        fig.tight_layout()
        reg_fig = assets_dir / "robustness_objective_trajectories.svg"
        fig.savefig(reg_fig, format='svg')
        plt.close(fig)
        print(f"Wrote {reg_fig}")

    print("All visual assets generated successfully.")

if __name__ == "__main__":
    main()
