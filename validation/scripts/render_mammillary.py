#!/usr/bin/env python3
"""Render the analytical `mammillary_linear` kernel's oracle tables into
`validation/mammillary/README.md` from its committed reports (issue #174): state and first-order
sensitivities per fixture, the joint second-order and the full third-/fourth-order comparison, the
legacy depot-graph fixtures, and the error ranges the prose states. The matrix-exponential backend
section is owned by `mammillary_matrix_exponential_evidence.py`. `--check` writes nothing and fails
when the page is out of date.

    python3 validation/scripts/render_mammillary.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

STATE_FIXTURES = {
    "state-two-compartment": ("mammillary_two_compartment.json", "2nd segment"),
    "state-three-compartment": ("mammillary_three_compartment.json", "infusion stopped"),
    "state-four-compartment": ("mammillary_four_compartment_extravascular.json", "2nd segment"),
}


def error(value):
    return "0.0" if value == 0 else f"{value:.1e}"


def time(value):
    return f"{value:g}"


def state_block(report, note):
    rows = []
    noted = False
    for row in report["rows"]:
        sensitivity = row["sensitivity_max_abs_error"]
        if sensitivity is None:
            cell = "—" if noted else f"— ({note})"
            noted = True
        else:
            cell = error(sensitivity)
        rows.append([time(row["time"]), error(row["state_abs_error"]), cell])
    return table(["t", "state abs error", "sensitivity max abs error"], ["---:", "---:", "---:"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "mammillary"
    reports = layer / "reports"

    def load(name):
        return json.loads((reports / name).read_text())

    blocks = {}
    first_order = []
    for name, (file, note) in STATE_FIXTURES.items():
        report = load(file)
        first_order.append(report)
        blocks[name] = state_block(report, note)

    errors = [
        value
        for report in first_order
        for row in report["rows"]
        for value in (row["state_abs_error"], row["sensitivity_max_abs_error"])
        if value
    ]
    blocks["first-order-range"] = (
        f"Errors land at machine precision (between {min(errors):.1e} and {max(errors):.1e}, zero aside) across all three "
        "fixtures, every observation, both\n"
        "in state (full multi-dose trajectories) and first-order `[fixed_log; eta]` sensitivities, tighter\n"
        "than [`validation/ode/`](../ode/README.md)'s diffsol-backed comparison, since this\n"
        "kernel is a closed-form evaluation with no adaptive-solver tolerance in the loop at all."
    )

    second = load("mammillary_three_compartment_second_order.json")
    blocks["second-order"] = table(
        ["t", "gradient max abs error", "Hessian max abs error"],
        ["---:", "---:", "---:"],
        [[time(r["time"]), error(r["gradient_abs_error"]), error(r["hessian_abs_error"])] for r in second["rows"]],
    )

    higher = load("mammillary_four_compartment_extravascular_higher_order.json")
    blocks["higher-order"] = table(
        ["t", "d3 max abs error", "d4 max abs error"],
        ["---:", "---:", "---:"],
        [[time(r["time"]), error(r["d3_max_abs_error"]), error(r["d4_max_abs_error"])] for r in higher["rows"]],
    )

    dual = load("mammillary_dual_absorption.json")
    multi = load("mammillary_multi_depot_absorption.json")
    blocks["dual-absorption"] = table(
        ["", "max abs error"],
        ["---", "---:"],
        [
            ["state (full trajectory)", error(dual["state_max_abs_error"])],
            ["sensitivity (first segment)", error(dual["sensitivity_max_abs_error"])],
        ],
    )
    blocks["multi-depot"] = table(
        ["", "max abs error"], ["---", "---:"], [["state (full trajectory)", error(multi["state_max_abs_error"])]]
    )

    every = [(f"the {Path(r['fixture'].split(' ')[0]).name.split('.')[0]} state", r["state_max_abs_error"]) for r in first_order + [dual, multi]]
    every += [("a first-order sensitivity", r["sensitivity_max_abs_error"]) for r in first_order + [dual]]
    every += [
        ("the second-order gradient", second["gradient_max_abs_error"]),
        ("the Hessian", second["hessian_max_abs_error"]),
        ("the third order", higher["d3_max_abs_error"]),
        ("the fourth order", higher["d4_max_abs_error"]),
    ]
    worst = max(every, key=lambda item: item[1])
    blocks["all-orders-range"] = (
        f"Errors stay at or below {worst[1]:.1e} ({worst[0]}, the largest) across every validated order and fixture; see\n"
        "`assets/mammillary-error-by-order.svg` below for all five orders side by side on one log-scale\n"
        "axis, and `assets/mammillary-state-error.svg` for state error across each fixture's full multi-dose\n"
        "trajectory."
    )

    render(layer / "README.md", blocks, args.check, "python3 validation/scripts/render_mammillary.py .")


if __name__ == "__main__":
    main()
