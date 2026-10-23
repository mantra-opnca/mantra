#!/usr/bin/env python3
"""Render the tables of `validation/design_constraints/README.md` from `reports/comparison.json`
(issue #49), failing when a statement of the page no longer holds: every scenario's selected design
feasible, within 1e-6 of the oracle's value (never above it by more than rounding) and 1e-4 h of its
times, the pressed constraints exactly those the oracle's optimum lies on, and the grid stage at the
exhaustive grid optimum. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_constraints.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

DESCRIPTIONS = {
    "windows": "one window per sample, three of them pressed",
    "spacing": "minimum spacing 4 h",
    "fixed": "s2 fixed at 2 h",
    "optional_over_budget": "optional s5, budget 100 (24 x 4 samples = 96 fits; 5 = 120 does not)",
    "optional_within_budget": "optional s5, budget 130 (all five fit)",
    "disjoint_windows": "s4 in (10, 13) or (20, 23)",
    "grid": "clinical grid of 14 times",
}
EXPECTED_PRESSING = {
    "windows": {"window_start:s1", "window_end:s3", "window_end:s4"},
    "spacing": {"spacing:s1..s2"},
    "disjoint_windows": {"window_start:s4"},
}


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_constraints: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_constraints"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows = []
    for name, e in c.items():
        if e["feasibility_problems"]:
            fail(f"{name}: {e['feasibility_problems']}")
        if not (-1e-9 <= e["value_gap"] <= 1e-6) or e["max_abs_time_difference"] > 1e-4:
            fail(f"{name}: value gap {e['value_gap']:.2e}, times {e['max_abs_time_difference']:.2e}")
        if set(e["pressing"]) != EXPECTED_PRESSING.get(name, set()):
            fail(f"{name}: pressing {e['pressing']}")
        times = ", ".join(f"{k} {v:.4f}" for k, v in sorted(e["selected_times"].items()))
        branches = ", ".join(f"`{b['id']}`" + ("" if b["best_value"] is not None else " (infeasible)") for b in e["branches"])
        rows.append([f"`{name}`", DESCRIPTIONS[name], branches, f"`{e['selected_branch']}`", times,
                     f"{e['oracle_value']:.6f}", sci(e["value_gap"]), sci(e["max_abs_time_difference"]),
                     ", ".join(f"`{p}`" for p in e["pressing"]) or "none"])
    scenarios = table(["scenario", "constraints", "branches searched", "selected branch", "selected times (h)",
                       "oracle value", "oracle - mantra", "times: max abs. difference", "pressed constraints"],
                      ["---", "---", "---", "---", "---", "---:", "---:", "---:", "---"], rows)
    g = c["grid"]["grid"]
    if abs(g["selected_value"] - c["grid"]["oracle_value"]) > 1e-9:
        fail("the grid stage is not at the exhaustive grid optimum")
    grid = table(["", "value"], ["---", "---:"], [
        ["continuous optimum", f"{g['continuous_value']:.6f}"],
        ["nearest grid design", f"{g['nearest_value']:.6f}"],
        [f"grid stage ({g['evaluations']} evaluations)", f"{g['selected_value']:.6f}"],
        [f"exhaustive grid optimum ({g['oracle_combinations']} combinations, oracle)", f"{c['grid']['oracle_value']:.6f}"],
    ])
    render(layer / "README.md", {"scenarios": scenarios, "grid": grid}, args.check,
           "python3 validation/scripts/render_design_constraints.py")


if __name__ == "__main__":
    main()
