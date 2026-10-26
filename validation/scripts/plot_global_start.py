#!/usr/bin/env python3
"""Figure of the population searches' study (issue #306): each run's best value on the analytic
surfaces by algorithm, and on S3 each search's best candidate beside the objective its `rtr`
polish reached, against the reference minimum.

    python3 validation/scripts/plot_global_start.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "global_start"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())

    ds.use()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)

    ax = axes[0]
    rows = study["analytic"]
    labels = []
    for k, row in enumerate(rows):
        best = np.array([max(r["best"], 1e-12) for r in row["runs"]])
        color = ds.SERIES[0] if row["algorithm"].startswith("cma") else ds.SERIES[1]
        jitter = np.linspace(-0.15, 0.15, len(best)) if len(best) > 1 else np.zeros(1)
        ax.scatter(k + jitter, best, color=color, s=22, zorder=3)
        labels.append(f"{row['surface']}\n{row['algorithm']}")
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("best value of each run (floored at 1e-12)")
    ax.set_title("Analytic surfaces: each seeded run")

    ax = axes[1]
    s3 = study["s3"]
    arms = s3["arms"]
    x = np.arange(len(arms))
    ax.bar(x - 0.18, [a["search_best"] for a in arms], width=0.36, color=ds.SERIES[2], label="search's best candidate")
    ax.bar(x + 0.18, [a["objective"] for a in arms], width=0.36, color=ds.SERIES[0], label="after the rtr polish")
    ax.axhline(s3["reference_objective"], color=ds.TEXT_MUTED, linestyle="--", linewidth=1, label="reference minimum")
    ax.set_xticks(x)
    ax.set_xticklabels([a["optimizer"] for a in arms])
    low = min(min(a["search_best"], a["objective"]) for a in arms)
    high = max(max(a["search_best"], a["objective"]) for a in arms)
    ax.set_ylim(low - 0.1 * (high - low) - 1, high + 0.1 * (high - low) + 1)
    ax.set_ylabel("LaplaceContinuous objective")
    ax.set_title("S3 (exchange-symmetric flip-flop)")
    ax.legend(fontsize=8)

    for ext in ("svg", "png"):
        path = asset_path(layer / "assets", "global-start", ext, args.mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
