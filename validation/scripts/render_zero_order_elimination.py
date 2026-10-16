#!/usr/bin/env python3
"""Render the oracle-comparison tables of `validation/zero_order_elimination/README.md` from
`reports/one_compartment_zero_order_elimination_multi_dose{,_second_order}.json` (issue #174), and
fail when the page's "exact to the bit" reading of them no longer holds. `--check` writes nothing
and fails when the page is out of date.

    python3 validation/scripts/render_zero_order_elimination.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def error_table(rows):
    for label, value in rows:
        if value != 0:
            raise SystemExit(f"zero_order_elimination: the README says {label} is exact to the bit; the report has {value:.3e}")
    return table(["", "max abs error"], ["---", "---:"], [[label, f"{value:g}"] for label, value in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "zero_order_elimination"
    stem = "one_compartment_zero_order_elimination_multi_dose"
    first = json.loads((layer / "reports" / f"{stem}.json").read_text())
    second = json.loads((layer / "reports" / f"{stem}_second_order.json").read_text())
    render(
        layer / "README.md",
        {
            "first-order": error_table([
                ("state (full two-dose trajectory, including revival)", first["state_max_abs_error"]),
                ("sensitivity (first segment)", first["sensitivity_max_abs_error"]),
            ]),
            "second-order": error_table([
                ("gradient", second["gradient_max_abs_error"]),
                ("Hessian", second["hessian_max_abs_error"]),
            ]),
        },
        args.check,
        "python3 validation/scripts/render_zero_order_elimination.py",
    )


if __name__ == "__main__":
    main()
