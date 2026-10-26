#!/usr/bin/env python3
"""Figure of the saddle-reset study (issue #286): the S3 objective along the audit's witness with
the quadratic model the observed Hessian gives, each optimizer's objective trace from the saddle
with and without the escape, and the analytic chain's resets.

    python3 validation/scripts/plot_saddle_reset.py [ROOT] --mode smoke|full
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

OPTIMIZER_COLORS = ds.SERIES + [ds.TEXT_LIGHT, ds.TEXT_MUTED]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "saddle_reset"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    s3 = study["s3"]

    comparison = None
    if args.mode == "full":
        comparison = json.loads((layer / "reports" / "comparison.json").read_text())

    ds.use()
    columns = 4 if comparison else 3
    fig, axes = plt.subplots(1, columns, figsize=(5.5 * columns, 5.0), constrained_layout=True)

    # The objective along the witness, and the model -1/2 lambda s^2 from the observed Hessian.
    axis = axes[0]
    curvature = s3["curvature_check"]
    steps = np.array([p["step"] for p in curvature["profile"]])
    objective = np.array([p["objective"] for p in curvature["profile"]])
    centre = curvature["centre"]
    axis.plot(steps, objective - centre, color=ds.TEAL, lw=2, label="objective (evaluations only)")
    model = 0.5 * curvature["witness_curvature"] * steps**2
    axis.plot(steps, model, color=ds.ORANGE, lw=1.5, ls="--",
              label=f"quadratic model, lambda = {curvature['witness_curvature']:.1f}")
    axis.axhline(0.0, color=ds.TEXT_MUTED, lw=0.8)
    axis.set_ylim(min(objective - centre) * 1.1, max(5.0, 0.2 * abs(min(objective - centre))))
    axis.set_xlabel("step along the witness (unit-reference metric units)")
    axis.set_ylabel("objective - objective at the saddle (NLL)")
    axis.set_title("S3: the saddle the convergence test accepts")
    axis.legend(loc="lower center", fontsize=8)

    # Objective traces from the saddle, with and without the escape.
    axis = axes[1]
    reference = s3["best_reference_objective"]
    for color, escape in zip(OPTIMIZER_COLORS, s3["escapes"]):
        trace = np.array(escape["with_escape"]["trace"]) - reference
        iterations = np.arange(1, len(trace) + 1)
        axis.plot(iterations, np.maximum(trace, 1e-9), color=color, lw=1.5, label=escape["optimizer"])
        without = np.array(escape["without_audit"]["trace"]) - reference
        axis.scatter([len(without)], [max(without[-1], 1e-9)], color=color, marker="x", s=40)
    axis.set_yscale("log")
    axis.set_xscale("log")
    axis.set_xlabel("iteration (one budget over every episode)")
    axis.set_ylabel("objective - reference minimum (NLL)")
    axis.set_title("S3 from the saddle: x = stop without the audit")
    axis.legend(fontsize=7, ncol=2)

    # The chain: one reset per negative direction, most negative first.
    axis = axes[2]
    chain = [record for record in study["analytic"] if record["case"] == "chain"]
    for color, record in zip(ds.SERIES, chain):
        audits = record["saddle_audit"]["audits"]
        values = [audit["objective"] for audit in audits] + [record["final_value"]]
        axis.plot(range(len(values)), values, color=color, marker="o", lw=1.5,
                  label=f"{record['run']} ({record['saddle_audit']['resets_accepted']} accepted)")
    axis.axhline(-3.5, color=ds.TEXT_MUTED, lw=0.8, ls=":", label="minimum -3.5")
    axis.set_xlabel("audit")
    axis.set_ylabel("objective at the audit")
    axis.set_title("Analytic chain: repeated resets, one budget")
    axis.legend(fontsize=8)

    if comparison:
        # Success fraction (Wilson 95% interval) per arm, for each case, start and optimizer.
        axis = axes[3]
        arms = comparison["preregistration"]["arms"]
        groups = []
        for case in comparison["cases"]:
            for stratum in ("constructed", "natural"):
                for optimizer in case["optimizers"]:
                    groups.append((case["case"], stratum, optimizer, case["summary"]))
        width = 0.8 / len(groups)
        for g, (case_name, stratum, optimizer, summary) in enumerate(groups):
            color = ds.SERIES[g % len(ds.SERIES)]
            for a, arm in enumerate(arms):
                row = next(r for r in summary if r["stratum"] == stratum and r["optimizer"] == optimizer
                           and r["arm"] == arm)
                fraction = row["successes"] / max(row["runs"], 1)
                low, high = row["success_interval"]
                x = a - 0.4 + width * (g + 0.5)
                axis.bar(x, fraction, width=width * 0.9, color=color,
                         label=f"{case_name} {stratum} {optimizer}" if a == 0 else None)
                axis.plot([x, x], [low, high], color=ds.TEXT_LIGHT, lw=0.8)
        axis.set_xticks(range(len(arms)))
        axis.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("runs that reached a reference twin")
        axis.set_title("Equal 200-iteration budget, every failure counted")
        axis.legend(fontsize=7)

    for ext in ("png", "svg"):
        path = asset_path(layer / "assets", "saddle-reset", ext, args.mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
