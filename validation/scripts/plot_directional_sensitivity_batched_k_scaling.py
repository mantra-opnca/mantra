#!/usr/bin/env python3
"""
Generates a wall-time-vs-k line plot for issue #128 round 2's batched-direction benchmark.

Reads: validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark.json
Outputs:
  - validation/directional_sensitivity_spike/assets/batched_k_scaling.svg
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
        / "validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark.json"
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

    points = sorted(data["points"], key=lambda p: p["k"])
    ks = [p["k"] for p in points]
    batched = [p["batched_wall_time_us"] for p in points]
    separate = [p["k_separate_solves_wall_time_us"] for p in points]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ks, batched, marker="o", label="batched (one augmented solve)", color="#4C72B0")
    ax.plot(ks, separate, marker="o", label="k separate k=1 solves (summed)", color="#DD8452")
    ax.axhline(
        data["dense_anchor"]["wall_time_us"],
        linestyle="--",
        color="#55A868",
        label=f"dense (k={data['dimension']} anchor)",
    )
    ax.set_xlabel("k (directions per solve)")
    ax.set_ylabel("wall time (µs)")
    ax.set_title(
        f"Issue #128 round 2: batched vs. k separate directional solves\n"
        f"(n_states={data['n_states']}, dimension={data['dimension']})"
    )
    ax.legend()

    for p in points:
        ax.annotate(
            f"{p['speedup']:.2f}x",
            (p["k"], p["k_separate_solves_wall_time_us"] * 1.05),
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    out_path = assets_dir / "batched_k_scaling.svg"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
