#!/usr/bin/env python3
"""
Generates line plots for issue #128 round 2's independent state-count x parameter-count sweep --
the actual line-plot-over-dimension round 1's own plot script's docstring named as Round 2's job,
once a synthetic fixture family existed to sweep against.

Reads: validation/directional_sensitivity_spike/reports/directional_sensitivity_dimension_sweep.json
Outputs:
  - validation/directional_sensitivity_spike/assets/dimension_sweep_states_axis.svg
  - validation/directional_sensitivity_spike/assets/dimension_sweep_dimension_axis.svg
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent.parent.parent
    report_path = (
        root
        / "validation/directional_sensitivity_spike/reports/directional_sensitivity_dimension_sweep.json"
    )
    assets_dir = root / "validation/directional_sensitivity_spike/assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if not report_path.exists():
        print(f"Report not found at {report_path}")
        return

    with open(report_path) as f:
        data = json.load(f)

    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans, Helvetica, Arial",
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    states_axis = sorted(data["states_axis_fixed_dimension"], key=lambda p: p["n_states"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        [p["n_states"] for p in states_axis],
        [p["wall_time_ratio"] for p in states_axis],
        marker="o",
        color="#4C72B0",
    )
    ax.set_xlabel("n_states (dimension fixed at 5)")
    ax.set_ylabel("directional (k=1) / dense wall-time ratio")
    ax.set_title("Issue #128 round 2: wall-time ratio vs. state count, dimension held fixed")
    fig.tight_layout()
    out_path = assets_dir / "dimension_sweep_states_axis.svg"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")

    dimension_axis = sorted(data["dimension_axis_fixed_n_states"], key=lambda p: p["dimension"])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        [p["dimension"] for p in dimension_axis],
        [p["wall_time_ratio"] for p in dimension_axis],
        marker="o",
        color="#DD8452",
    )
    ax.set_yscale("log")
    ax.set_xlabel("dimension (n_states fixed at 3)")
    ax.set_ylabel("directional (k=1) / dense wall-time ratio (log scale)")
    ax.set_title(
        "Issue #128 round 2: wall-time ratio vs. dimension, n_states held fixed\n"
        "(the crossover-point measurement round 1 could not build)"
    )
    fig.tight_layout()
    out_path = assets_dir / "dimension_sweep_dimension_axis.svg"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
