#!/usr/bin/env python3
"""Render the oracle-error-by-factor table of `validation/generic_ode_speed/README.md` section 6.4 from
`reports/deriv_atol_oracle_error.json` (issue #174; the study is issue #256, gate C).

The report is written by `generic_ode_error_by_derivative_atol_factor` in
`crates/mantra-engine/tests/initial_state_error_table.rs` (`just generic-ode-deriv-atol-oracle`). What the
page says about the table is asserted here, so a rerun that moves it fails instead of leaving the page
stale: the landed factor is inside the bounds, the largest factor is not, 300 is inside with less margin,
and the error grows by about a factor of ten from factor 1 to the largest factor in every order,
including the value.

`--check` writes nothing and fails when the page is not what the committed report renders to.

    python3 validation/scripts/render_generic_ode_deriv_atol_oracle.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = Path("validation/generic_ode_speed")
ORDERS = ("value", "gradient", "hessian", "third")


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def tolerance_label(deriv_atol):
    mantissa, exponent = f"{deriv_atol:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def verdict(row, bounds):
    over = [order for order in ORDERS if row["scaled_error"][order] > bounds[order]]
    if over:
        return f"**no: {', '.join(over)} over the bound**"
    return f"yes, margin {math.floor(row['margin'] * 10) / 10:.1f}x"


def check_claims(report):
    rows = {row["factor"]: row for row in report["rows"]}
    default = rows[report["default_factor"]]
    if not default["inside_bounds"]:
        raise SystemExit("the landed factor is outside the oracle bounds")
    if 300.0 in rows and not rows[300.0]["inside_bounds"]:
        raise SystemExit("factor 300 is outside the oracle bounds; the page says it fits")
    if 300.0 in rows and not rows[300.0]["margin"] < default["margin"]:
        raise SystemExit("factor 300 has no smaller margin than the landed factor")
    largest = rows[max(rows)]
    if largest["inside_bounds"]:
        raise SystemExit("the largest factor is inside the bounds; the page says it is not")
    smallest = rows[min(rows)]
    for order in ORDERS:
        growth = largest["scaled_error"][order] / smallest["scaled_error"][order]
        if not 5.0 <= growth <= 20.0:
            raise SystemExit(f"{order} error grows {growth:.1f}x, not about 10x, over the factors")
    previous = None
    for factor in sorted(rows):
        errors = [rows[factor]["scaled_error"][order] for order in ORDERS]
        if previous and any(now < before for now, before in zip(errors, previous)):
            raise SystemExit(f"the error does not grow smoothly at factor {factor:g}")
        previous = errors


def error_block(report):
    check_claims(report)
    bounds = report["bounds"]
    rows = []
    for row in sorted(report["rows"], key=lambda row: row["factor"]):
        factor, landed = row["factor"], row["factor"] == report["default_factor"]
        label = f"{factor:g} ({tolerance_label(row['deriv_atol'])}"
        label += ", landed)" if landed else ", every earlier build)" if factor == 1 else ")"
        cells = [f"**{label}**" if landed else label]
        cells += [sci(row["scaled_error"][order]) for order in ORDERS]
        cells.append(verdict(row, bounds))
        rows.append(cells)
    rows.append(["bound"] + [sci(bounds[order]) for order in ORDERS] + [""])
    return table(
        ["factor (derivative atol)", "value", "gradient", "Hessian", "third", "inside the bounds?"],
        ["---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads((root / LAYER / "reports" / "deriv_atol_oracle_error.json").read_text())
    render(
        root / LAYER / "README.md",
        {"deriv-atol-oracle": error_block(report)},
        args.check,
        "python3 validation/scripts/render_generic_ode_deriv_atol_oracle.py",
    )


if __name__ == "__main__":
    main()
