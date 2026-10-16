#!/usr/bin/env python3
"""Render the oracle-comparison tables of `validation/michaelis_menten/README.md` from
`reports/one_compartment_michaelis_menten_multi_dose{,_second_order}.json` (issue #174), and fail
when the page's "machine precision" reading of them no longer holds. `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_michaelis_menten.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The page says both comparisons "land at machine precision".
MACHINE_PRECISION = 1e-13


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def error_table(rows):
    for label, value in rows:
        if value > MACHINE_PRECISION:
            raise SystemExit(f"michaelis_menten: the README says {label} is at machine precision; the report has {value:.3e}")
    return table(["", "max abs error"], ["---", "---:"], [[label, sci(value)] for label, value in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "michaelis_menten"
    stem = "one_compartment_michaelis_menten_multi_dose"
    first = json.loads((layer / "reports" / f"{stem}.json").read_text())
    second = json.loads((layer / "reports" / f"{stem}_second_order.json").read_text())
    render(
        layer / "README.md",
        {
            "first-order": error_table([
                ("state (full two-dose trajectory)", first["state_max_abs_error"]),
                ("sensitivity (first segment)", first["sensitivity_max_abs_error"]),
            ]),
            "second-order": error_table([
                ("gradient", second["gradient_max_abs_error"]),
                ("Hessian", second["hessian_max_abs_error"]),
            ]),
        },
        args.check,
        "python3 validation/scripts/render_michaelis_menten.py",
    )


if __name__ == "__main__":
    main()
