#!/usr/bin/env python3
"""Render the tables of `validation/design_worlds/README.md` from `reports/comparison.json`
(issue #49), failing when a statement of the page no longer holds: every rule's baseline value within
1e-9 of the oracle's and its time gradient within 1e-8 relative; the smooth rules' optima within 1e-8 of
the oracle's value and 1e-5 h of its times; minimax and CVaR within their surrogates' bounds (and never
above the oracle's optimum by more than rounding), with mantra's CVaR value re-evaluated by the oracle;
the references within 1e-8. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_worlds.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

DESCRIPTIONS = {
    "local": "D at the local point",
    "bayesian_expected_utility": "mean of D over 9 Gauss-Hermite worlds",
    "bayesian_criterion_of_expected_information": "D of the mean information over the same 9 worlds (evaluated as one)",
    "robust_minimax_efficiency": "worst D-efficiency over 3 Ka scenarios",
    "robust_cvar": "CVaR of D, worst 25% of the 9 worlds",
    "compound": "0.5 ln Eff_D + 0.5 ln Eff_c(log CL)",
}


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_worlds: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_worlds"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows, ref_rows = [], []
    for name, e in c.items():
        if e["baseline_value_difference"] > 1e-9:
            fail(f"{name}: baseline value differs by {e['baseline_value_difference']:.2e}")
        if "max_abs_gradient_difference" in e and e["max_abs_gradient_difference"] > 1e-8 * max(1.0, e["max_abs_gradient"]):
            fail(f"{name}: baseline gradient differs by {e['max_abs_gradient_difference']:.2e}")
        bound = e.get("surrogate_bound")
        if bound is None:
            if abs(e["value_gap"]) > 1e-8 or e["max_abs_time_difference"] > 1e-5:
                fail(f"{name}: optimum gap {e['value_gap']:.2e}, times {e['max_abs_time_difference']:.2e}")
        elif not (-1e-9 <= e["value_gap"] <= bound):
            fail(f"{name}: gap {e['value_gap']:.2e} outside [0, {bound:.2e}]")
        if "surrogate_value_difference" in e and e["surrogate_value_difference"] > 1e-9:
            fail(f"{name}: the surrogate's baseline value differs by {e['surrogate_value_difference']:.2e}")
        if name == "robust_cvar" and e["selected_value_difference"] > 1e-9:
            fail("the oracle's CVaR of mantra's design differs from mantra's")
        times = ", ".join(f"{t:.4f}" for t in e["selected_times"])
        rows.append([f"`{name}`", DESCRIPTIONS[name], str(e["worlds"]), sci(e["baseline_value_difference"]),
                     sci(e["max_abs_gradient_difference"]) if "max_abs_gradient_difference" in e else "",
                     times, f"{e['oracle_value']:.6f}", sci(e["value_gap"]),
                     sci(bound) if bound is not None else "", sci(e["max_abs_time_difference"])])
        if "references" in e:
            if e["max_abs_reference_difference"] > 1e-8:
                fail(f"{name}: references differ by {e['max_abs_reference_difference']:.2e}")
            for k, v in e["oracle_references"].items():
                ref_rows.append([f"`{name}`", f"`{k}`", f"{e['references'][k]:.9f}", f"{v:.9f}"])
    rules = table(["rule", "criterion", "worlds", "baseline value: abs. difference", "baseline gradient: max abs. difference",
                   "selected times (h)", "oracle optimum", "oracle - mantra", "surrogate bound", "times: max abs. difference"],
                  ["---", "---", "---:", "---:", "---:", "---", "---:", "---:", "---:", "---:"], rows)
    references = table(["rule", "reference", "mantra", "oracle"], ["---", "---", "---:", "---:"], ref_rows)
    render(layer / "README.md", {"rules": rules, "references": references}, args.check,
           "python3 validation/scripts/render_design_worlds.py")


if __name__ == "__main__":
    main()
