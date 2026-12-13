#!/usr/bin/env python3
"""Render the conventional trust region's tables (issue #413) into its README.

The generated blocks of the hand-written `validation/conventional_trust_region/README.md`, from
`reports/oracle.json` (the independent replay of the analytic traces) and `reports/population.json`
(the population fits). `--check` writes nothing and fails when the page differs from what the
reports render.

    python3 validation/scripts/render_conventional_trust_region.py [ROOT] --mode full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, rendered_readme  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "The conventional trust region, a declared step for rtr (issue #413)"
FULL_RECIPE = "conventional-trust-region"


def number(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if 1e-3 <= magnitude < 1e5:
        return f"{value:.{digits}g}"
    return f"{value:.{digits - 1}e}"


def oracle_block(oracle):
    rows = []
    for check in oracle["checks"]:
        worst = check["worst_relative"]
        kinds = ", ".join(f"{kind} {count}" for kind, count in check["kinds"].items() if count)
        rows.append([
            f"`{check['problem']}`",
            check["iterations"],
            check["accepted"],
            kinds,
            number(worst["step"]),
            number(worst["ratio"]),
            number(worst["radius"]),
            number(worst["measure"]),
            number(check["distance_to_optimum"]),
            "yes" if check["passed"] else "no",
        ])
    return table(
        ["Problem", "Iterations", "Accepted", "Proposals taken", "Step", "Ratio", "Radius",
         "Stop measure", "Distance to the optimum", "Passed"],
        ["---", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def population_block(population):
    rows = []
    for case in population["cases"]:
        riemannian, conventional = case["riemannian"], case["conventional"]
        rows.append([
            f"`{case['case']}`",
            case["coordinates"],
            number(riemannian["objective"], 10),
            f"{riemannian['iterations']} ({'converged' if riemannian['converged'] else 'not converged'})",
            f"{conventional['iterations']} ({'converged' if conventional['converged'] else 'not converged'})",
            number(case["objective_gap"]),
            f"{number(case['largest_chart_difference'])} (`{case['largest_chart_difference_on']}`)",
            len(conventional["at_declared_bound"]),
        ])
    return table(
        ["Plan", "Coordinates", "rtr objective", "rtr iterations", "Conventional iterations",
         "Objective, conventional less rtr", "Largest chart difference", "Named at a side"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---", "---:"],
        rows,
    )


def binding_block(population):
    b = population["binding_side"]
    rows = [[
        f"`{b['coordinate']}`",
        number(b["start"], 6),
        number(b["unconstrained_optimum"], 6),
        number(b["side"], 6),
        number(b["held_at"], 6),
        number(b["distance_inside"]),
        number(b["objective_above_unconstrained"]),
        "yes" if b["converged"] else "no",
        len(b["at_declared_bound"]),
    ]]
    return table(
        ["Coordinate", "Start", "rtr's optimum", "Declared side", "Held at", "Inside the side by",
         "Objective above rtr's", "Converged", "Lines `estimate_at_declared_bound`"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---:"],
        rows,
    )


def threads_block(population):
    rows = [[entry["threads"], f"`{entry['sha256'][:16]}`"]
            for entry in population["thread_invariance"]]
    return table(["Threads", "SHA-256 of the fit result (first 16)"], ["---:", "---"], rows)


def blocks(oracle, population):
    return {
        "oracle": oracle_block(oracle),
        "population": population_block(population),
        "binding": binding_block(population),
        "threads": threads_block(population),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.mode != "full":
        print("the conventional trust region's study has one tier, full", file=sys.stderr)
        return 1
    layer = Path(args.root) / "validation" / "conventional_trust_region"
    oracle = json.loads((layer / "reports" / "oracle.json").read_text())
    population = json.loads((layer / "reports" / "population.json").read_text())
    path, text = rendered_readme(layer, args.mode, blocks(oracle, population), TITLE, FULL_RECIPE)
    if args.check:
        if not path.exists() or path.read_text() != text:
            print(f"{path} is not what its reports render; run without --check", file=sys.stderr)
            return 1
        print(f"{path} matches its reports")
        return 0
    path.write_bytes(text.encode())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
