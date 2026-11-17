#!/usr/bin/env python3
"""Render the "Reading the numbers" paragraph of `validation/state_dependent_dosing/README.md` from the
scenario reports under `reports/` (issue #174). The evidence block above it is owned by
`plot_state_dependent_dosing.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_state_dependent_dosing.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402


def scenarios(reports):
    found = []
    for path in sorted(reports.glob("*.json")):
        document = json.loads(path.read_text())
        if isinstance(document, dict) and "engine" in document and "oracle" in document:
            found.append(document)
    return found


def worst(scenario):
    return max(abs(a - b) for a, b in zip(scenario["engine"], scenario["oracle"]))


def reading_block(reports):
    rows = scenarios(reports)
    solver = [s for s in rows if "diffsol" in s["kernel"] or "diffsol" in s["name"] or s["name"].endswith("generic_ode")]
    quadrature = [s for s in rows if s["name"] in ("transit_continuous_n", "transit_savic")]
    closed = [s for s in rows if s not in solver and s not in quadrature]
    largest = max((row for s in solver for row in s["sensitivities"]),
                  key=lambda row: row["max_abs_deviation"])
    others = {row["finite_difference_step"] for s in closed for row in s["sensitivities"]}
    by = {s["name"]: s for s in rows}
    zero = by["zero_order"]
    deviation = largest["max_abs_deviation"]
    names = ", ".join(f"`{s['name']}` {worst(s):.1e} mg" for s in solver)
    return (
        f"Reading the numbers: the closed-form, matrix-exponential and RK4 comparisons agree with their oracles to within "
        f"{max(worst(s) for s in closed):.1e} (largest absolute error over {len(closed)} scenarios), and the two scenarios "
        f"read through a quadrature oracle to within {max(worst(s) for s in quadrature):.1e}. The `generic_ode` residuals "
        f"({names}) are the diffsol BDF solver tolerance, not the dose logic, and their sensitivity deviation (up to "
        f"{deviation:.1e}) is dominated by the coarser finite-difference step of the scenario that sets it "
        f"({largest['finite_difference_step']:g}, against as little as {min(others):g} for the closed forms) "
        "needed to stay above solver noise. The zero-order scenario's maximum error is "
        f"{worst(zero):.1e} because both sides use the exact clamped depletion."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "state_dependent_dosing"
    render(
        layer / "README.md",
        {"reading": reading_block(layer / "reports")},
        args.check,
        "python3 validation/scripts/render_state_dependent_dosing.py .",
    )


if __name__ == "__main__":
    main()
