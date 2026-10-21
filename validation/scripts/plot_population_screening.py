#!/usr/bin/env python3
"""Figure of the population screening campaign (issue #50): per scenario, the recovery and
false-certainty rates of the three policies against the information level, with their Wilson
intervals, and the indeterminate rate.

    python3 validation/scripts/plot_population_screening.py [ROOT] --mode smoke|full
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

POLICY_STYLE = {
    "population_screening_policy/1": ("geometric v1", ds.TEAL),
    "population_screening_policy/2": ("geometric v2 (main)", ds.BLUE),
    "objective_only/1": ("objective only", ds.ORANGE),
    "condition_eigenvalue_only/1": ("rank only", ds.PURPLE),
}


def policies(study):
    """The policies the report ran, in the protocol's order, with a label and a colour each."""
    return {name: POLICY_STYLE.get(name, (name, ds.PINK)) for name in study["protocol"]["policies"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    scenarios = study["scenarios"]

    ds.use()
    fig, axes = plt.subplots(3, len(scenarios), figsize=(3.6 * len(scenarios), 9.5), constrained_layout=True,
                             squeeze=False)
    for column, scenario in enumerate(scenarios):
        cells = scenario["cells"]
        labels = [f"{c['information']['subjects']}x{c['information']['samples']}" for c in cells]
        x = np.arange(len(cells))
        for row, metric in enumerate(("recovery", "false_certainty", "geometrically_indeterminate")):
            axis = axes[row][column]
            styles = policies(study)
            spread = 0.72 / max(len(styles), 1)
            for offset, (policy, (label, color)) in enumerate(styles.items()):
                rates = [c["policies"][policy][metric] for c in cells]
                y = np.array([r["rate"] for r in rates])
                low = np.array([r["wilson_low"] for r in rates])
                high = np.array([r["wilson_high"] for r in rates])
                xs = x + (offset - (len(styles) - 1) / 2) * spread
                axis.errorbar(xs, y, yerr=[y - low, high - y], fmt="o-", color=color, label=label, capsize=3)
            axis.set_xticks(x)
            axis.set_xticklabels(labels)
            axis.set_ylim(-0.05, 1.05)
            axis.set_ylabel(metric.replace("_", " "))
            if row == 0:
                axis.set_title(scenario["id"], fontsize=10)
            if row == 0 and column == 0:
                axis.legend(fontsize=8)
            for name, threshold in scenario["limits_declared"].items():
                if (metric == "recovery" and name.startswith("recovery_floor")) or \
                   (metric == "false_certainty" and name == "false_certainty_ceiling") or \
                   (metric == "geometrically_indeterminate" and name.startswith("false_indeterminacy")):
                    axis.axhline(threshold, color=ds.TEXT_MUTED, linestyle="--", linewidth=0.8)
    fig.suptitle(f"Population screening campaign, {study['mode']} tier: rates over planned replicates "
                 f"with Wilson 95% intervals (dashed: preregistered limits)", fontsize=11)
    for ext in ("png", "svg"):
        path = asset_path(layer / "assets", "population-screening", ext, args.mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130 if ext == "png" else None)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
