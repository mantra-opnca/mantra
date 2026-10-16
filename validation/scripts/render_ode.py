#!/usr/bin/env python3
"""Render the per-observation-time oracle-comparison tables of `validation/ode/README.md`, and the
range each states, from `reports/two_compartment_iv_bolus{,_second_order,_higher_order}.json` and
`reports/one_compartment_michaelis_menten{,_second_order}.json` (issue #174). `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_ode.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# block name -> (report stem, [(column header, row field)])
BLOCKS = {
    "linear-first-order": ("two_compartment_iv_bolus",
                           [("state abs error", "state_abs_error"),
                            ("sensitivity max abs error", "sensitivity_max_abs_error")]),
    "linear-second-order": ("two_compartment_iv_bolus_second_order",
                            [("gradient max abs error", "gradient_max_abs_error"),
                             ("Hessian max abs error", "hessian_max_abs_error")]),
    "linear-higher-order": ("two_compartment_iv_bolus_higher_order",
                            [("d3 max abs error", "d3_max_abs_error"),
                             ("d4 max abs error", "d4_max_abs_error")]),
    "mm-first-order": ("one_compartment_michaelis_menten",
                       [("state abs error", "state_abs_error"),
                        ("sensitivity max abs error", "sensitivity_max_abs_error")]),
    "mm-second-order": ("one_compartment_michaelis_menten_second_order",
                        [("gradient max abs error", "gradient_max_abs_error"),
                         ("Hessian max abs error", "hessian_max_abs_error")]),
}


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def time(value):
    return f"{value:g}"


def block(report, columns):
    rows = report["rows"]
    body = table(["t"] + [header for header, _ in columns], ["---:"] * (len(columns) + 1),
                 [[time(row["time"])] + [sci(row[field]) for _, field in columns] for row in rows])
    ranges = []
    for header, field in columns:
        values = [row[field] for row in rows]
        ranges.append(f"{header.replace(' max abs error', '').replace(' abs error', '')} {sci(min(values))} to {sci(max(values))}")
    return f"{body}\n\nAcross the observation times the errors range over: {'; '.join(ranges)}."


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "ode"
    blocks = {}
    for name, (stem, columns) in BLOCKS.items():
        report = json.loads((layer / "reports" / f"{stem}.json").read_text())
        blocks[name] = block(report, columns)
    render(layer / "README.md", blocks, args.check, "python3 validation/scripts/render_ode.py")


if __name__ == "__main__":
    main()
