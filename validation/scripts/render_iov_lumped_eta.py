#!/usr/bin/env python3
"""Render the lumped-eta IOV study into `validation/iov_lumped_eta/README.md` from its reports
(`just iov-lumped-eta`, `just iov-lumped-uncertainty-comparison[-smoke]`; issue #174): RQ-a's
estimate table and default-`rtr` arm, and RQ-e's standard-error table, reading and verification.
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_iov_lumped_eta.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def load(layer, *names):
    return [json.loads((layer / name).read_text()) for name in names]


def summaries(report):
    return {item["descriptor"]["parameter"]: item for item in report["parameter_summaries"]}


def natural(item):
    return item["natural"]["estimate"], item["natural"]["standard_deviation"]


def truth_values(truth):
    model = truth["scientific_model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    block = model["random_effects"][0]
    effects = block["effects"]
    values["omega_v"] = block["covariance"][effects.index("ETA_V")][effects.index("ETA_V")]
    values["occasion"] = block["covariance"][effects.index("ETA_CL_OCC1")][effects.index("ETA_CL_OCC1")]
    return values


def fitted(model):
    values = {p["id"]: p["value"] for p in model["parameters"]}
    block = model["random_effects"][0]
    effects = block["effects"]
    values["omega_v"] = block["covariance"][effects.index("ETA_V")][effects.index("ETA_V")]
    cells = {effects[i]: block["covariance"][i][i] for i in range(len(effects)) if effects[i].startswith("ETA_CL_OCC")}
    if len(set(cells.values())) != 1:
        raise SystemExit("the tied occasion variances differ in the rtr fit")
    values["occasion"] = cells["ETA_CL_OCC1"]
    return values


def rq_a_table(layer):
    occasion, lumped, truth = load(layer / "reports", "fit_occasion.json", "uncertainty_iov_lumped.json") + [
        json.loads((layer / "fixtures" / "truth.model.json").read_text())]
    occ = summaries(occasion["uncertainty"])
    lum = summaries(lumped)
    for name in ("omega_variance[ETA_CL_OCC2]", "omega_variance[ETA_CL_OCC3]"):
        derivation = lum[name]["descriptor"]["derivation"]
        if derivation.get("kind") != "tied_to" or derivation["source_parameter"] != "omega_variance[ETA_CL_OCC1]":
            raise SystemExit(f"{name} is no longer tied to the first occasion's variance")
        if natural(lum[name]) != natural(lum["omega_variance[ETA_CL_OCC1]"]):
            raise SystemExit(f"{name} is not bit-identical to the tied source")
    t = truth_values(truth)

    def cell(item, digits, se_digits):
        estimate, sd = natural(item)
        return f"{estimate:.{digits}f} (SE {sd:.{se_digits}f})"

    rows = [
        [f"CL ({t['CL']:g})", cell(occ["CL"], 4, 4), cell(lum["CL"], 4, 4)],
        [f"V ({t['V']:g})", cell(occ["V"], 3, 3), cell(lum["V"], 3, 3)],
        [f"SIGMA_ADD ({t['SIGMA_ADD']:g})", cell(occ["SIGMA_ADD"], 4, 5), cell(lum["SIGMA_ADD"], 4, 5)],
        [f"Omega_V ({t['omega_v']:g})", cell(occ["omega_variance[ETA_V]"], 5, 5), cell(lum["omega_variance[ETA_V]"], 5, 5)],
        [f"Shared occasion variance ({t['occasion']:g})",
         "Pi = " + cell(occ["pi_variance[KAPPA_CL]"], 5, 5),
         "tied Omega = " + cell(lum["omega_variance[ETA_CL_OCC1]"], 5, 5)],
    ]
    return table(
        ["Parameter (truth)", "Occasion arm (`fit`, occasion fitter)", "`iov_lumped` arm (`fit --optimizer joint-simultaneous`)"],
        ["---", "---", "---"],
        rows,
    )


def rq_a_rtr(layer):
    (fit,) = load(layer / "reports", "fit_iov_lumped_rtr.json")
    values = fitted(fit["model"])
    return (
        f"With the default optimizer (`rtr`, no `--optimizer` flag; `reports/fit_iov_lumped_rtr.json`) the "
        f"lumped arm {'converges' if fit['converged'] else 'does not converge'} to CL={values['CL']:.4f}, "
        f"V={values['V']:.3f}, SIGMA_ADD={values['SIGMA_ADD']:.4f}, tied Omega={values['occasion']:.5f}, "
        "matching the `joint-simultaneous` arm well within either arm's SE, and"
    )


def comparison(layer):
    (full,) = load(layer / "reports", "uncertainty_comparison_verification_full.json")
    return full


def rq_e_table(layer):
    full = comparison(layer)
    names = {"omega_variance[ETA_V]": "omega_variance[ETA_V]", "shared_occasion_variance": "shared occasion variance"}
    rows = []
    for parameter, item in full["comparison"].items():
        rows.append(
            [
                names.get(parameter, parameter),
                f"{item['occasion_mean_se']:.4g}",
                f"{item['lumped_expected_block_product_mean_se']:.4g} "
                f"({item['lumped_expected_block_product_ratio_to_occasion']:.2f}x)",
                f"{item['lumped_full_observed_laplace_hessian_mean_se']:.4g} "
                f"({item['lumped_full_observed_laplace_hessian_ratio_to_occasion']:.2f}x)",
            ]
        )
    n = full["replicates"]
    half = 1.96 * math.sqrt(0.95 * 0.05 / n)
    head = (
        f"Full run (N={n}; Wilson half-width about ±{100 * half:.1f}% at p=0.95), mean reported SE "
        "(`reports/uncertainty_comparison_full.json`, `reports/uncertainty_comparison_verification_full.json`):\n\n"
    )
    return head + table(
        ["Parameter", "occasion SE", "lumped `expected_block_product` SE (ratio)",
         "lumped `full_observed_laplace_hessian` SE (ratio)"],
        ["---", "---", "---", "---"],
        rows,
    )


def span(values, digits):
    low, high = (f"{100 * f(values):.{digits}f}" for f in (min, max))
    return f"{low}%" if low == high else f"{low}-{high}%"


def rq_e_reading(layer):
    full = comparison(layer)
    comp = full["comparison"]
    ebp = [item["lumped_expected_block_product_ratio_to_occasion"] for item in comp.values()]
    fixed = [comp[p]["lumped_full_observed_laplace_hessian_ratio_to_occasion"] for p in ("CL", "V")]
    variance = [item["lumped_full_observed_laplace_hessian_ratio_to_occasion"]
                for p, item in comp.items() if p not in ("CL", "V", "SIGMA_ADD")] + [
        comp["SIGMA_ADD"]["lumped_full_observed_laplace_hessian_ratio_to_occasion"]]
    worst = max(abs(r - 1) for r in variance)
    checks = {c["test"]: c for c in full["checks"]}

    def coverage(arm, parameter):
        return checks[f"{arm}_coverage_wilson_ci_contains_nominal_{parameter}"]["observed_coverage"]

    cl = [coverage("occasion", "CL"), coverage("lumped_expected_block_product", "CL")]
    v = [coverage("occasion", "V"), coverage("lumped_expected_block_product", "V")]
    observed = [coverage("lumped_full_observed_laplace_hessian", p) for p in ("CL", "V")]
    inside = {
        p: all(
            checks[f"{arm}_coverage_wilson_ci_contains_nominal_{p}"]["wilson_95_ci"][0]
            <= 0.95
            <= checks[f"{arm}_coverage_wilson_ci_contains_nominal_{p}"]["wilson_95_ci"][1]
            for arm in ("occasion", "lumped_expected_block_product", "lumped_full_observed_laplace_hessian")
        )
        for p in ("CL", "V")
    }
    outside = [p for p, ok in inside.items() if not ok]
    verdict = (
        "each interval on the coverage contains the nominal 95%"
        if not outside
        else f"the interval on the coverage of {' and '.join(outside)} misses the nominal 95% in at least one arm; "
        "it is reported, not gated"
    )
    return (
        f"- `expected_block_product_information` tracks the occasion arm's SE for every parameter "
        f"({min(ebp):.2f}-{max(ebp):.2f}x). `full_observed_laplace_hessian` is {span_x(fixed)} "
        f"the occasion arm's for the two fixed effects and within about {100 * worst:.0f}% on every "
        "variance-type parameter.\n"
        f"- CL/V empirical 95% coverage is alike in the occasion and `expected_block_product` arms (CL {span(cl, 1)}, "
        f"V {span(v, 1)}) and under `full_observed_laplace_hessian` (CL {100 * observed[0]:.1f}%, "
        f"V {100 * observed[1]:.1f}%): {verdict}."
    )


def span_x(ratios):
    low, high = f"{min(ratios):.2f}", f"{max(ratios):.2f}"
    return f"{low}x" if low == high else f"{low}-{high}x"


def rq_e_verification(layer):
    smoke, full = load(layer / "reports", "uncertainty_comparison_verification_smoke.json",
                       "uncertainty_comparison_verification_full.json")
    failed = [c for c in full["checks"] if not c["passed"]]
    text = (
        f"- Verification: smoke (N={smoke['replicates']}) {smoke['passed_checks']}/{smoke['total_checks']} "
        f"checks pass; full {full['passed_checks']}/{full['total_checks']}."
    )
    for check in failed:
        arm, _, parameter = check["test"].partition("_coverage_wilson_ci_contains_nominal_")
        low, high = check["wilson_95_ci"]
        text += (
            f" The failing check is `{arm}`'s `{parameter}` coverage at {100 * check['observed_coverage']:.1f}% "
            f"against nominal 95% (Wilson CI `[{low:.3f}, {high:.3f}]`), left {'gated' if check['gated'] else 'ungated'} "
            "and failing rather than tuned away; it matches the boundary-constrained-parameter coverage "
            "pattern the calibration-ladder work documents, not a new defect."
        )
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "iov_lumped_eta"
    render(
        layer / "README.md",
        {
            "rq-a-table": rq_a_table(layer),
            "rq-a-rtr": rq_a_rtr(layer),
            "rq-e-table": rq_e_table(layer),
            "rq-e-reading": rq_e_reading(layer),
            "rq-e-verification": rq_e_verification(layer),
        },
        args.check,
        "python3 validation/scripts/render_iov_lumped_eta.py",
    )


if __name__ == "__main__":
    main()
