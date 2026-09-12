#!/usr/bin/env python3
"""
Generates a wall-time-ratio bar chart for issue #128 round 2's stiffness/event-density grid.

Reads: validation/directional_sensitivity_spike/reports/directional_sensitivity_stiffness_event_density.json
Outputs:
  - validation/directional_sensitivity_spike/assets/stiffness_event_density_ratio.svg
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
        / "validation/directional_sensitivity_spike/reports/directional_sensitivity_stiffness_event_density.json"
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

    points = data["points"]
    labels = [f"stiff={p['stiff']}\n{p['dosing']} dosing" for p in points]
    ratios = [p["wall_time_ratio"] for p in points]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(range(len(points)), ratios, color="#4C72B0")
    ax.set_ylabel("directional (k=1) / dense wall-time ratio")
    ax.set_title("Issue #128 round 2: wall-time ratio across the stiff x event-density grid")
    ax.set_xticks(range(len(points)))
    ax.set_xticklabels(labels)

    for i, ratio in enumerate(ratios):
        ax.annotate(f"{ratio:.3f}", (i, ratio + 0.005), ha="center", fontsize=9)

    fig.tight_layout()
    out_path = assets_dir / "stiffness_event_density_ratio.svg"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
