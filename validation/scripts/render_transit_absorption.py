#!/usr/bin/env python3
"""Render the transit-absorption oracle tables of `validation/transit_absorption/README.md` from the
four `reports/*transit*.json` oracle reports (issue #174). The population-recovery block is owned by
`verify_transit_population_recovery.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_transit_absorption.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def span(report):
    return f"{report['dose_count']} doses / {report['rows'][-1]['time']:g} h"


def closed_form_block(fixed, savic):
    rows = [
        ["`one_compartment_transit_fixed_n`", "1-comp, fixed $N=3.0$", span(fixed), "Matrix Expm + Adaptive Simpson",
         sci(fixed["state_max_abs_error"]), sci(fixed["state_max_rel_error"])],
        ["`two_compartment_transit_savic`", "2-comp, Savic $N=2.5$", span(savic), "Adaptive Simpson",
         sci(savic["state_max_abs_error"]), sci(savic["state_max_rel_error"])],
    ]
    return table(
        ["Fixture", "Structure", "Doses / Span", "Oracles", "Max Abs Error", "Max Rel Error"],
        ["---", "---", "---", "---", "---:", "---:"],
        rows,
    )


def closed_form_reading(fixed, savic):
    worst = max(fixed["state_max_abs_error"], savic["state_max_abs_error"])
    return (
        f"Both fixtures agree with their oracles to within {worst:.1e} (absolute) at every observation, including late "
        "steady state."
    )


def generic_ode_block(linear, nonlinear):
    rows = [
        ["`generic_ode_transit_fixed_n`", "`generic_ode`, linear 1-comp elimination, fixed $N=3.0$", span(linear),
         "`transit_absorption_linear`'s own matrix-expm + quadrature oracles", sci(linear["state_max_abs_error"]),
         sci(linear["state_max_rel_error"])],
        ["`generic_ode_transit_savic_nonlinear`", "`generic_ode`, **nonlinear** Michaelis-Menten elimination, Savic $N=2.5$",
         span(nonlinear), "Independent RK4", sci(nonlinear["state_max_abs_error"]), sci(nonlinear["state_max_rel_error"])],
    ]
    return table(
        ["Fixture", "Structure", "Doses / Span", "Oracle", "Max Abs Error", "Max Rel Error"],
        ["---", "---", "---", "---", "---:", "---:"],
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "transit_absorption"
    load = lambda name: json.loads((layer / "reports" / f"{name}.json").read_text())  # noqa: E731
    fixed, savic = load("one_compartment_transit_fixed_n"), load("two_compartment_transit_savic")
    linear, nonlinear = load("generic_ode_transit_fixed_n"), load("generic_ode_transit_savic_nonlinear")
    render(
        layer / "README.md",
        {
            "closed-form-oracles": closed_form_block(fixed, savic),
            "closed-form-reading": closed_form_reading(fixed, savic),
            "generic-ode-oracles": generic_ode_block(linear, nonlinear),
        },
        args.check,
        "python3 validation/scripts/render_transit_absorption.py .",
    )


if __name__ == "__main__":
    main()
