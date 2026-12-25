#!/usr/bin/env python3
"""Render `validation/krylov_stage_solves/README.md`'s table from its report and hold the page's
statements to it (issue #165). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_krylov_stage_solves.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_krylov_stage_solves.py"
KINDS = ("none", "diagonal", "tridiagonal")


def cells(rows):
    """The three preconditioners' ratios by problem, size, stiffness and residual."""
    held = {}
    for row in rows:
        key = (row["problem"], row["states"], row["h_times_largest"], row["relative_residual"])
        held.setdefault(key, {})[row["preconditioner"]] = row
    return held


def verify(held):
    """What the page says in words."""
    def ratios(problem, states=lambda n: True, **fixed):
        return [row["krylov_over_direct"] for (name, n, stiffness, residual), kinds in held.items()
                for row in kinds.values()
                if name == problem and states(n) and row["krylov_over_direct"] is not None
                and fixed.get("stiffness", stiffness) == stiffness
                and fixed.get("residual", residual) == residual]
    assert all(row["iterations"] == 1 for key, kinds in held.items() if key[0] == "field"
               for row in [kinds["tridiagonal"]])
    assert min(ratios("field")) > 3.5
    assert min(ratios("network", lambda n: n <= 32)) > 1.5
    assert min(ratios("network", lambda n: n == 64)) > 0.95
    assert max(ratios("network", lambda n: n == 512)) < 0.7
    stiff = ratios("network", lambda n: n == 128, stiffness=1e4)
    assert min(stiff) > 1.0


def number(row):
    ratio = row["krylov_over_direct"]
    return "not reached" if ratio is None else f"{ratio:.3g} ({row['iterations']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = args.root / "validation/krylov_stage_solves"
    held = cells(json.loads((folder / "reports/krylov_stage_solves.json").read_text())["rows"])
    verify(held)
    rows = [[name, states, f"{stiffness:g}", f"{residual:g}", *(number(kinds[k]) for k in KINDS)]
            for (name, states, stiffness, residual), kinds in held.items()]
    text = table(["problem", "states", "h times the largest entry", "relative residual",
                  "no preconditioner", "diagonal", "tridiagonal"],
                 [":---"] + ["---:"] * 6, rows)
    render(folder / "README.md", {"operations": text}, args.check, COMMAND)


if __name__ == "__main__":
    main()
