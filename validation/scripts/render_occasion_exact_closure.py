#!/usr/bin/env python3
"""Render the exact occasion closure study's tables (issue #293, milestone M1) into its README.

Every table is read from `reports/occasion_exact_closure.json`; the timings in its `cost` section
are machine fields and are not rendered. `--check` writes nothing and fails when the page differs
from what the report renders.

    python3 validation/scripts/render_occasion_exact_closure.py [ROOT] --mode full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, check_readme_blocks, rendered_readme  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "The exact occasion Laplace closure (issue #293, milestone M1)"
RECIPE = "occasion-exact-closure"


def sci(value):
    return f"{value:.1e}"


def blocks(report):
    accuracy = table(
        ["Case", "Subjects", "Exact closure", "Default (linearized-mode finite difference)"],
        ["---", "---:", "---:", "---:"],
        [[row["case"], row["subjects"], sci(row["errors"]["exact"]),
          sci(row["errors"]["linearized_mode_finite_difference"])] for row in report["accuracy"]],
    )
    pivots = table(
        ["Block", "Last pivot", "Exact closure", "Default (linearized-mode finite difference)"],
        ["---", "---:", "---:", "---:"],
        [[row["block"], sci(row["pivot"]), sci(row["errors"]["exact"]),
          sci(row["errors"]["linearized_mode_finite_difference"])] for row in report["pivot_sweep"]],
    )
    hessian = table(
        ["Block", "Last pivot", "Exact Laplace Hessian", "Default conditional-term Hessian (held factor)"],
        ["---", "---:", "---:", "---:"],
        [[row["block"], sci(row["pivot"]), sci(row["exact_laplace_hessian"]),
          sci(row["held_factor_conditional_hessian"])] for row in report["hessian_sweep"]],
    )
    size = table(
        ["Occasions", "Latent width", "Entries of one fourth-order carrier"],
        ["---:", "---:", "---:"],
        [[row["occasions"], row["latent_width"], row["fourth_order_carrier_entries"]]
         for row in report["cost"]],
    )
    fit_rows = []
    for row in report["fits"]:
        for arm in ("secant", "exact"):
            fit = row["arms"][arm]
            fit_rows.append([
                row["occasions"], arm, f"{fit['objective']:.10f}", "yes" if fit["converged"] else "**no**",
                fit["outer_iterations"], fit["objective_evaluations"], fit["closure_evaluations"],
                fit["inner_newton_iterations"],
            ])
    fits = table(
        ["Occasions", "Log-determinant curvature", "Objective", "Converged", "Outer iterations",
         "Objective evaluations", "Closure evaluations", "Inner Newton iterations"],
        ["---:", "---", "---:", "---", "---:", "---:", "---:", "---:"],
        fit_rows,
    )
    return {"accuracy": accuracy, "pivots": pivots, "hessian": hessian, "size": size, "fits": fits}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.mode != "full":
        raise SystemExit("this study has one tier, full")
    layer = Path(args.root) / "validation/occasion_exact_closure"
    report = json.loads((layer / "reports/occasion_exact_closure.json").read_text())
    rendered = blocks(report)
    if args.check:
        check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE, Path(__file__).name)
        return
    path, text = rendered_readme(layer, args.mode, rendered, TITLE, RECIPE)
    path.write_bytes(text.encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
