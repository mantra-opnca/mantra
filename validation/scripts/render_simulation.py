#!/usr/bin/env python3
"""Render the statistical recovery matrix and the replicate counts of `validation/simulation/README.md`
from `reports/simulation_summary.json` (written by `plot_simulation_diagnostics.py` in `just
validation`; issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_simulation.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The tolerances `plot_simulation_diagnostics.py` applies to set `moments_recovered`; the renderer
# repeats them only to refuse a page whose summary says otherwise.
ETA_MEAN_TOLERANCE = 0.15
RESIDUAL_VARIANCE_TOLERANCE = 0.25
ETA = ["CL", "V", "Ka"]


def recovery_block(summary):
    means = summary["empirical_mean_eta"]
    residual_mean = summary["standardized_residual_mean"]
    residual_variance = summary["standardized_residual_variance"]
    recovered = all(abs(m) < ETA_MEAN_TOLERANCE for m in means) and (
        abs(residual_variance - 1.0) < RESIDUAL_VARIANCE_TOLERANCE
    )
    if recovered != summary["moments_recovered"]:
        raise SystemExit("simulation_summary.json: moments_recovered disagrees with its own moments")
    status = "PASS" if recovered else "**FAIL**"
    rows = []
    for name, target, empirical in zip(ETA, summary["theoretical_mean_eta"], means):
        rows.append(
            [f"$\\mathbb{{E}}[\\eta_{{\\text{{{name}}}}}]$", f"{target:.3f}", f"{empirical:+.4f}",
             f"{status} (|mean| < {ETA_MEAN_TOLERANCE})"]
        )
    for i, name in enumerate(ETA):
        target = summary["theoretical_omega"][i][i]
        empirical = summary["empirical_omega"][i][i]
        rows.append(
            [f"$\\text{{Var}}(\\eta_{{\\text{{{name}}}}})$", f"{target:.4f}", f"{empirical:.4f}",
             f"{100 * (empirical - target) / target:+.2f}%"]
        )
    rows.append(["Standardized residual mean", "0.000", f"{residual_mean:+.3f}", f"{status} (unbiased noise)"])
    rows.append(
        ["Standardized residual variance", "1.000", f"{residual_variance:.3f}",
         f"{100 * (residual_variance - 1):+.2f}% ({status} within {RESIDUAL_VARIANCE_TOLERANCE})"]
    )
    return table(
        ["Parameter / quantity", "Target", f"Empirical ({summary['rng_algorithm']})",
         "Relative error / verification status"],
        ["---", "---:", "---:", ":---:"],
        rows,
    )


def counts_block(summary):
    return (
        f"The recovery matrix is computed from {summary['replicates']} replicates "
        f"({summary['unique_subject_replicates']} unique subject-replicates, seed {summary['seed']}, "
        f"{summary['rng_algorithm']}) and {summary['standardized_residual_count']} standardized residuals."
    )


def uncertainty_block(summary):
    section = summary["parameter_uncertainty"]
    return (
        f"The parameter-uncertainty section of the summary covers {section['replicates']} replicates "
        f"drawn for {', '.join(f'`{n}`' for n in section['fixed_effect_names'])}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "simulation"
    summary = json.loads((layer / "reports" / "simulation_summary.json").read_text())
    render(
        layer / "README.md",
        {
            "sim-recovery": recovery_block(summary),
            "sim-counts": counts_block(summary),
            "sim-uncertainty": uncertainty_block(summary),
        },
        args.check,
        "python3 validation/scripts/render_simulation.py",
    )


if __name__ == "__main__":
    main()
