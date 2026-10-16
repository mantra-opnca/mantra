#!/usr/bin/env python3
"""Render the basic one-compartment case's recovery table and fit summary into
`validation/basic/README.md` from `reports/simple_parameter_recovery.json` and
`reports/simple_population_fit.json` (issue #174). `--check` writes nothing and fails when the page
is out of date.

    python3 validation/scripts/render_basic.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

UNITS = {
    "CL": "CL (L/h)",
    "V": "V (L)",
    "Ka": "Ka (1/h)",
    "SIGMA_ADD": "SIGMA_ADD (mg/L)",
    "SIGMA_PROP": "SIGMA_PROP (unitless)",
}


def number(value, residual):
    return f"{value:.4f}" if residual else f"{value:.3f}"


def recovery_block(recovery):
    rows = []
    for item in recovery["parameters"]:
        residual = item["parameter"].startswith("SIGMA")
        rse = item["relative_standard_error_percent"]
        rows.append(
            [
                UNITS.get(item["parameter"], item["parameter"]),
                f"{item['truth']:.3f}",
                number(item["estimate"], residual),
                number(item["standard_error"], residual),
                "n/a" if rse is None else f"{rse:.2f}%",
            ]
        )
    return table(
        ["Parameter", "Ground truth", "Estimate", "SE", "RSE"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


def summary_block(fit):
    evaluation = fit["population_evaluation"]
    iterations = len(fit["iterations"])
    boundary = fit["boundary_diagnostics"]
    verdict = "met its convergence criterion" if fit["converged"] else "did **not** converge"
    return (
        f"The fit {verdict} in {iterations} outer iterations, had "
        f"`{evaluation['failed_subjects']} / {evaluation['total_subjects']}` conditional eta-mode "
        f"failures, and had "
        + ("no fitted-point boundary diagnostics." if not boundary else f"{len(boundary)} fitted-point boundary diagnostics.")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "basic"
    recovery = json.loads((layer / "reports" / "simple_parameter_recovery.json").read_text())
    fit = json.loads((layer / "reports" / "simple_population_fit.json").read_text())
    render(
        layer / "README.md",
        {"recovery": recovery_block(recovery), "fit-summary": summary_block(fit)},
        args.check,
        "python3 validation/scripts/render_basic.py",
    )


if __name__ == "__main__":
    main()
