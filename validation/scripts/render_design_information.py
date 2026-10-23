#!/usr/bin/env python3
"""Render the tables of `validation/design_information/README.md` from
`reports/comparison.json` (issue #49), failing when a statement of the page no longer holds:
the FO information within 1e-12 and its time derivative within 1e-10 of the oracle, the FO
information of the linear mixed model within 1e-12 of its exact marginal information, and both
Laplace forms within 4 Monte Carlo standard errors of it. `--check` writes nothing and fails when the
page is out of date.

    python3 validation/scripts/render_design_information.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

INFORMATION_BOUND = 1e-12
DERIVATIVE_BOUND = 1e-10
Z_BOUND = 4.0


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_information: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_information"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows = []
    for key, entry in c["first_order"].items():
        case, variant = key.split("/")
        derivative = c["time_derivatives"][key]
        if entry["max_relative_difference"] > INFORMATION_BOUND:
            fail(f"{key} information differs from the oracle by {entry['max_relative_difference']:.2e}")
        if derivative["max_relative_difference"] > DERIVATIVE_BOUND:
            fail(f"{key} time derivative differs by {derivative['max_relative_difference']:.2e}")
        rows.append([f"`{case}`", f"`{variant}`", str(entry["dimension"]), sci(entry["max_relative_difference"]),
                     str(len(derivative["checks"])), sci(derivative["max_relative_difference"])])
    first_order = table(["fixture", "variant", "coordinates", "information: max rel. difference",
                         "samples", "d ln det F / dt: max rel. difference"],
                        ["---", "---", "---:", "---:", "---:", "---:"], rows)
    exact = c["lmm_exact"]
    for k, v in exact.items():
        if v > INFORMATION_BOUND:
            fail(f"lmm {k} = {v:.2e}")
    lmm_exact = table(["variant", "max rel. difference to the exact information"], ["---", "---:"],
                      [["`full`", sci(exact["first_order_full_vs_exact"])],
                       ["`block_diagonal`", sci(exact["first_order_block_diagonal_vs_exact"])]])
    lmm = c["laplace"]["lmm"]
    rows = []
    for form in ["score_outer_product", "expected_observed_hessian"]:
        f = lmm[form]
        if f["max_abs_z"] > Z_BOUND:
            fail(f"lmm Laplace {form} max |z| {f['max_abs_z']:.2f}")
        det = f["deterministic_max_relative_difference"]
        if det is not None and det > INFORMATION_BOUND * 100:
            fail(f"lmm Laplace {form} deterministic cells differ by {det:.2e}")
        rows.append([f"`{form}`", str(lmm["virtual_subjects_per_subject"]), str(len(f["z_scores"])),
                     f"{f['max_abs_z']:.2f}", str(f["deterministic_cells"]), "-" if det is None else sci(det)])
    laplace_lmm = table(["form", "virtual subjects per subject", "cells with MC error", "max abs z",
                         "cells without MC error", "their max rel. difference"],
                        ["---", "---:", "---:", "---:", "---:", "---:"], rows)
    oral = c["laplace"]["oral_combined"]
    rows = []
    for i, label in enumerate(oral["parameters"]):
        rows.append([f"`{label}`", f"{oral['score_outer_product']['diagonal_relative_to_first_order'][i]:.3f}",
                     f"{oral['expected_observed_hessian']['diagonal_relative_to_first_order'][i]:.3f}"])
    laplace_oral = table(["coordinate", "E[s s^T] / FO", "E[H] / FO"], ["---", "---:", "---:"], rows)
    render(layer / "README.md",
           {"first-order": first_order, "lmm-exact": lmm_exact, "laplace-lmm": laplace_lmm,
            "laplace-oral": laplace_oral},
           args.check, "python3 validation/scripts/render_design_information.py")


if __name__ == "__main__":
    main()
