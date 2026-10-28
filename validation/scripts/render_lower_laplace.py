#!/usr/bin/env python3
"""Render the tables of `validation/lower_laplace/README.md` from `reports/lower_laplace_evidence.json`
(issue #222), failing when a statement of the page no longer holds:

- every exact derivative within 1e-6 relative of central differences;
- every subject term within 1e-6 nats of the independent reference, and every wrong variant more
  than 1e-3 nats away;
- the four objectives within 1e-9 relative on the linear mixed model, and the expected curvature
  apart from Laplace by more than 1e-3 on the proportional fixture;
- every routed optimizer converged, its gradient under 1e-3 and the Laplace gradient more than 20
  times larger;
- every estimate converged, and the conditional law and the expected-curvature term at the same
  optimum on this additive fixture.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_lower_laplace.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

DERIVATIVE_BOUND = 1e-6
REFERENCE_BOUND = 1e-6
VARIANT_FLOOR = 1e-3
LINEAR_BOUND = 1e-9
SEPARATION_FLOOR = 1e-3
GRADIENT_BOUND = 1e-3
LAPLACE_RATIO = 20.0

SHORT = {
    "LaplaceContinuous": "Laplace",
    "LaplaceExpectedCurvatureContinuous": "expected-curvature Laplace",
    "FirstOrderConditionalGaussianContinuous": "conditional FO law",
    "FirstOrderGaussianContinuous": "FO law",
}


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"lower_laplace: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "lower_laplace"
    r = json.loads((layer / "reports" / "lower_laplace_evidence.json").read_text())

    rows = []
    for d in r["derivatives"]:
        if d["max_relative_error"] > DERIVATIVE_BOUND:
            fail(f"{d['case']} {d['quantity']} differs by {d['max_relative_error']:.2e}")
        rows.append([f"`{d['case']}`", SHORT[d["objective"]], d["quantity"], str(d["coordinates"]),
                     sci(d["max_relative_error"])])
    derivatives = table(["fixture", "objective", "quantity", "coordinates", "worst relative error"],
                        ["---", "---", "---", "---:", "---:"], rows)

    rows = []
    for objective in ("LaplaceExpectedCurvatureContinuous", "FirstOrderConditionalGaussianContinuous"):
        sub = [x for x in r["reference"] if x["objective"] == objective]
        worst = max(abs(x["production"] - x["reference"]) for x in sub)
        if worst > REFERENCE_BOUND:
            fail(f"{objective} is {worst:.2e} nats from the reference")
        names = sorted({n for x in sub for n in x["variants"]})
        for name in names:
            closest = min(abs(x["production"] - x["variants"][name]) for x in sub)
            if closest < VARIANT_FLOOR:
                fail(f"{objective}: the '{name}' variant is within {closest:.2e} nats")
            rows.append([SHORT[objective], str(len(sub)), sci(worst), name, sci(closest)])
    reference = table(["objective", "subjects", "worst difference to the reference (nats)", "wrong variant",
                       "closest that variant comes (nats)"], ["---", "---:", "---:", "---", "---:"], rows)

    rows = []
    for entry in r["objectives_at_point"]:
        v = entry["values"]
        if entry["case"] == "lmm":
            spread = max(v.values()) - min(v.values())
            if spread > LINEAR_BOUND * abs(v["LaplaceContinuous"]):
                fail(f"the four objectives differ by {spread:.2e} on the linear mixed model")
        if entry["case"] == "proportional":
            gap = abs(v["LaplaceContinuous"] - v["LaplaceExpectedCurvatureContinuous"])
            if gap < SEPARATION_FLOOR:
                fail(f"the expected curvature is within {gap:.2e} of Laplace on the proportional fixture")
        rows.append([f"`{entry['case']}`", *[f"{v[k]:.6f}" for k in SHORT]])
    objectives = table(["fixture", *SHORT.values()], ["---", "---:", "---:", "---:", "---:"], rows)

    rows = []
    for o in r["optimizers"]:
        g, gl = o["expected_curvature_gradient_norm"], o["laplace_gradient_norm"]
        if not o["converged"] or g > GRADIENT_BOUND or gl < LAPLACE_RATIO * g:
            fail(f"{o['optimizer']}: converged {o['converged']}, |g| {g:.2e}, |g_laplace| {gl:.2e}")
        rows.append([f"`{o['optimizer']}`", str(o["iterations"]), f"{o['objective']:.6f}", sci(g), sci(gl)])
    optimizers = table(["optimizer", "iterations", "objective", "|gradient| of the fitted objective",
                        "|gradient| of LaplaceContinuous"], ["---", "---:", "---:", "---:", "---:"], rows)

    rows = []
    by_name = {e["objective"]: e for e in r["estimates"]}
    for e in r["estimates"]:
        if not e["converged"]:
            fail(f"the {e['objective']} fit did not converge")
        for p in e["parameters"]:
            se = p["standard_error"]
            rows.append([SHORT[e["objective"]], f"`{e['optimizer']}`", p["parameter"], f"{p['estimate']:.4f}",
                         "n/a" if se is None else f"{se:.4f}"])
    a = by_name["FirstOrderConditionalGaussianContinuous"]
    b = by_name["LaplaceExpectedCurvatureContinuous"]
    for pa, pb in zip(a["parameters"], b["parameters"]):
        if abs(pa["estimate"] - pb["estimate"]) > 1e-3 * max(1.0, abs(pb["estimate"])):
            fail(f"{pa['parameter']}: the conditional law and the expected curvature disagree on this additive fixture")
    estimates = table(["objective", "optimizer", "parameter", "estimate", "standard error"],
                      ["---", "---", "---", "---:", "---:"], rows)

    render(layer / "README.md", {"derivatives": derivatives, "reference": reference, "objectives": objectives,
                                 "optimizers": optimizers, "estimates": estimates}, args.check,
           "python3 validation/scripts/render_lower_laplace.py")


if __name__ == "__main__":
    main()
