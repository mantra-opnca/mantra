#!/usr/bin/env python3
"""
Generates a wall-time-ratio bar chart for issue #128 round 1's directional-sensitivity benchmark.
Reads: validation/directional_sensitivity_spike/reports/directional_sensitivity_benchmark.json
Outputs:
  - validation/directional_sensitivity_spike/assets/wall_time_ratio.svg

Round 1 measured three existing fixtures at their own fixed joint dimension, not an independent
state/parameter-count sweep (see the benchmark harness's module doc), so this is a bar chart per
fixture rather than the line-plot-over-dimension a true sweep would produce -- Round 2's job once a
synthetic fixture family exists.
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
        / "validation/directional_sensitivity_spike/reports/directional_sensitivity_benchmark.json"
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

    results = data["results"]
    labels = [f"{r['fixture']}\n(dim={r['dimension']}, n={r['n_states']})" for r in results]
    dense_us = [r["dense"]["mean_wall_time_us"] for r in results]
    directional_us = [r["directional_k1"]["mean_wall_time_us"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(results))
    width = 0.35
    ax.bar([i - width / 2 for i in x], dense_us, width, label="dense (bdf_sens)", color="#4C72B0")
    ax.bar(
        [i + width / 2 for i in x],
        directional_us,
        width,
        label="directional (k=1)",
        color="#DD8452",
    )
    ax.set_yscale("log")
    ax.set_ylabel("mean wall time per solve (µs, log scale)")
    ax.set_title("Issue #128 round 1: dense vs. directional (k=1) sensitivity solve cost")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend()

    for i, r in enumerate(results):
        ax.annotate(
            f"{r['wall_time_ratio']:.2f}x",
            (i, max(dense_us[i], directional_us[i]) * 1.15),
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    out_path = assets_dir / "wall_time_ratio.svg"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
