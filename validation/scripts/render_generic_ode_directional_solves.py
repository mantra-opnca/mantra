#!/usr/bin/env python3
"""Render the directional-solve counts of `validation/generic_ode_speed/README.md` section 6.4 from
`reports/directional_solves.json` (issue #174; the study is issue #256, gate C).

The report is written by `generic_ode_directional_solves.py` (`just generic-ode-directional-solves`). The page
says that eight fits (two cases, `rtr` and `lbfgs`, with and without the uncertainty step) made no
`directional` and no `conditional_mode_directional` solves while the second- and higher-order solves ran;
that is asserted here, so a rerun that reaches those solves fails instead of leaving the page stale.

`--check` writes nothing and fails when the page is not what the committed report renders to.

    python3 validation/scripts/render_generic_ode_directional_solves.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = Path("validation/generic_ode_speed")
DIRECTIONAL = ("directional", "conditional_mode_directional")


def check_claims(report):
    rows = report["rows"]
    if len(rows) != 8:
        raise SystemExit(f"expected eight runs, found {len(rows)}")
    for row in rows:
        solves = row["solves"]
        if any(solves[order] for order in DIRECTIONAL):
            raise SystemExit(f"{row['case']} {row['optimizer']}: a directional solve ran ({solves})")
        if not solves["second"]:
            raise SystemExit(f"{row['case']} {row['optimizer']}: the second-order solves did not run ({solves})")
    if not sum(row["solves"]["higher"] for row in rows):
        raise SystemExit("no run made a higher-order solve; the page says they ran")


def solves_block(report):
    check_claims(report)
    rows = [
        [
            row["case"],
            row["optimizer"],
            "fit and uncertainty" if row["uncertainty"] else "fit only",
            f"{row['solves']['second']:,}",
            f"{row['solves']['higher']:,}",
            f"{row['solves']['directional']:,}",
            f"{row['solves']['conditional_mode_directional']:,}",
        ]
        for row in report["rows"]
    ]
    return table(
        ["case", "optimizer", "run", "second-order solves", "higher-order solves", "directional solves", "conditional-mode directional solves"],
        ["---", "---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads((root / LAYER / "reports" / "directional_solves.json").read_text())
    render(
        root / LAYER / "README.md",
        {"directional-solves": solves_block(report)},
        args.check,
        "python3 validation/scripts/render_generic_ode_directional_solves.py",
    )


if __name__ == "__main__":
    main()
