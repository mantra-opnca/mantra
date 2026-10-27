#!/usr/bin/env python3
"""Render the tables of `validation/first_order_gaussian/README.md` from `reports/comparison.json`
(issue #305), failing when a statement of the page no longer holds: the value within 1e-12 of the
oracle (relative), the score and the Fisher within 1e-10 in Fisher standard deviations, the oracle's
two scores within 1e-12 of each other, and mantra's score at the oracle's linear-mixed-model optimum
within 1e-8 Fisher standard deviations of zero. `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_first_order_gaussian.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

VALUE_BOUND = 1e-12
SCORE_BOUND = 1e-10
FISHER_BOUND = 1e-10
ORACLE_SCORES_BOUND = 1e-12
OPTIMUM_SCORE_BOUND = 1e-8


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"first_order_gaussian: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "first_order_gaussian"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows = []
    for case, e in c["cases"].items():
        checks = [
            ("value", e["value_relative_difference"], VALUE_BOUND),
            ("score", e["score_difference_in_fisher_sd"], SCORE_BOUND),
            ("Fisher", e["fisher_difference_in_fisher_sd"], FISHER_BOUND),
            ("oracle scores", e["oracle_finite_difference_vs_closed_form_score_in_fisher_sd"], ORACLE_SCORES_BOUND),
        ]
        for what, got, bound in checks:
            if got > bound:
                fail(f"{case} {what} differs by {got:.2e} (bound {bound:.0e})")
        sizes = e["records_per_subject"]
        rows.append([f"`{case}`", str(e["subjects"]), f"{sizes[0]}-{sizes[-1]}", str(e["coordinates"]),
                     f"{e['fisher_condition_number']:.1f}", sci(e["value_relative_difference"]),
                     sci(e["score_difference_in_fisher_sd"]), sci(e["fisher_difference_in_fisher_sd"]),
                     sci(e["oracle_finite_difference_vs_closed_form_score_in_fisher_sd"])])
    oracle = table(["fixture", "subjects", "records per subject", "coordinates", "scaled Fisher condition",
                    "value: rel. difference", "score: difference / sd", "Fisher: difference / sd",
                    "oracle FD vs closed-form score / sd"],
                   ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    o = c["lmm_optimum"]
    if o["score_norm_in_fisher_sd"] > OPTIMUM_SCORE_BOUND:
        fail(f"mantra's score at the oracle optimum is {o['score_norm_in_fisher_sd']:.2e} sd")
    optimum = table(["quantity", "value"], ["---", "---:"], [
        ["value: rel. difference to the oracle", sci(o["value_relative_difference"])],
        ["score: difference to the oracle / sd", sci(o["score_difference_in_fisher_sd"])],
        ["mantra's score at the optimum / sd (largest)", sci(o["score_norm_in_fisher_sd"])],
    ])
    render(layer / "README.md", {"oracle": oracle, "optimum": optimum}, args.check,
           "python3 validation/scripts/render_first_order_gaussian.py")


if __name__ == "__main__":
    main()
