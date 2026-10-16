#!/usr/bin/env python3
"""Render the correctness gate and the cost comparison of `validation/ode_fit_cost/README.md` from
`reports/ode_fit_cost_comparison.json` (issue #174), including what the cost ratio says. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_ode_fit_cost.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# Below this ratio of generic_ode to analytical fit wall time the page calls the two "about the
# same cost"; above it, the integrator's cost gap is present on this fixture.
SAME_COST_RATIO = 2.0


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{'1' if mantissa == '1.0' else mantissa}e{int(exponent)}"


def gate_block(report):
    gate = report["correctness_gate"]
    tol = gate["solver_tolerance"]
    rel, grad = gate["objective_relative_difference"], gate["gradient_max_absolute_difference"]
    verdict = "passes" if gate["passes_solver_tolerance"] else "**fails**"
    margin = min(math.log10(tol / rel), math.log10(tol / grad)) if rel > 0 and grad > 0 else None
    text = (f"Measured: objective relative difference {sci(rel)}, gradient max absolute difference "
            f"{sci(grad)} over the {gate['gradient_dimension']} coordinates; the gate (`{sci(tol)}`) {verdict}")
    if gate["passes_solver_tolerance"] and margin is not None and margin >= 2:
        text += (f", with both differences at least {math.floor(margin)} orders of magnitude inside it — the two "
                 "representations track each other far more closely than the gate requires.")
    else:
        text += "."
    return text


def cost_block(report):
    fits = {fit["representation"]: fit for fit in report["fit_cost"]}
    rows = []
    for name in ("analytical", "generic_ode"):
        fit = fits[name]
        rows.append([f"`{name}`", fit["outer_iterations"], "yes" if fit["converged"] else "no",
                     f"{fit['wall_time_ms']:.1f}", f"{fit['final_objective']:.6f}"])
    ratio = fits["generic_ode"]["wall_time_ms"] / fits["analytical"]["wall_time_ms"]
    body = table(["representation", "outer iterations", "converged", "wall time (ms)", "final objective"],
                 ["---", "---:", "---", "---:", "---:"], rows)
    if ratio < SAME_COST_RATIO:
        reading = (f"The integrator-backed `generic_ode` fit takes {ratio:.2f}x the closed-form fit's wall time: on "
                   "this minimal, non-stiff, single-eta fixture the two representations cost about the same, so the "
                   "per-iteration gap issue #112 measured is not present here.")
    else:
        reading = (f"The integrator-backed `generic_ode` fit takes {ratio:.1f}x the closed-form fit's wall time: the "
                   "gap issue #112 measured is present even on this minimal, non-stiff, single-eta fixture.")
    return f"{body}\n\n{reading}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "ode_fit_cost"
    report = json.loads((layer / "reports" / "ode_fit_cost_comparison.json").read_text())
    render(layer / "README.md", {"gate": gate_block(report), "cost": cost_block(report)}, args.check,
           "python3 validation/scripts/render_ode_fit_cost.py")


if __name__ == "__main__":
    main()
