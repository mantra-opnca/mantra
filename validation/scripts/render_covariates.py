#!/usr/bin/env python3
"""Render the time-invariant covariate worked example into `validation/covariates/README.md` from
`reports/fit_covariate.json`, `reports/fit_naive.json` and the truth fixture (issue #174). The
directions the prose states (the covariate fit is lower, the naive variance is inflated, the CI
contains the truth) are asserted. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_covariates.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def require(condition, claim):
    if not condition:
        raise SystemExit(f"validation/covariates/README.md states {claim}, which its reports no longer support")


def parameters(model):
    return {p["id"]: p["value"] for p in model["parameters"]}


def omega(model):
    return model["random_effects"][0]["covariance"][0][0]


def plain(value):
    text = f"{value:g}"
    return text if "." in text else f"{text}.0"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "covariates"
    truth_model = json.loads((layer / "fixtures" / "truth.model.json").read_text())["scientific_model"]
    covariate = json.loads((layer / "reports" / "fit_covariate.json").read_text())
    naive = json.loads((layer / "reports" / "fit_naive.json").read_text())
    truth, fit, base = parameters(truth_model), parameters(covariate["model"]), parameters(naive["model"])
    allo = next(s for s in covariate["uncertainty"]["parameter_summaries"] if s["descriptor"]["parameter"] == "THETA_ALLO")
    quantiles = {q["probability"]: q["value"] for q in allo["natural"]["quantiles"]}
    low, high = quantiles[0.025], quantiles[0.975]
    ci = f"[{low:.3f}, {high:.3f}]"

    require(covariate["converged"] and naive["converged"], "both fits converged")
    require(len(covariate["iterations"]) == len(naive["iterations"]), "both fits took the same number of iterations")
    require(low <= truth["THETA_ALLO"] <= high, "the 95% CI contains the truth")
    require(covariate["objective"] < naive["objective"], "the covariate model fits better")
    require(omega(naive["model"]) > omega(truth_model), "the naive omega(ETA_CL) is inflated")
    require(naive["objective"] > 2 * covariate["objective"], "the naive objective is more than twice the covariate model's")
    require(allo["relative_standard_error_percent"] is None, "THETA_ALLO's percent RSE is null")

    rows = [["objective (final NLL)", "—", f"**{covariate['objective']:.6f}**", f"{naive['objective']:.6f}"]]
    for name in ["CL", "V", "THETA_ALLO", "SIGMA_ADD", "SIGMA_PROP"]:
        if name == "THETA_ALLO":
            rows.append([f"`{name}`", plain(truth[name]), f"**{fit[name]:.6f}** (95% CI {ci}, see below)", "*(not a parameter)*"])
        else:
            rows.append([f"`{name}`", plain(truth[name]), f"{fit[name]:.6f}", f"{base[name]:.6f}"])
    rows.append(["ω(ETA_CL)", plain(omega(truth_model)), f"**{omega(covariate['model']):.6f}**", f"{omega(naive['model']):.6f}"])

    def change(value, reference):
        return 100 * (value / reference - 1)

    blocks = {
        "iterations": (
            "Both `initial_covariate.model.json` (reads `covariate(\"WT\")`, same shape as `truth.model.json`)\n"
            "and `initial_naive.model.json` (the covariate term dropped from `CL_i` entirely —\n"
            "`CL_i = CL_pop * exp(eta_CL)`, no `THETA_ALLO` parameter at all) start from the same perturbed\n"
            "point and fit the *same* simulated data (`mantra fit ... --optimizer rtr`, "
            f"both converged in {len(covariate['iterations'])}\niterations)."
        ),
        "comparison": table(
            ["Quantity", "truth", "covariate model (`fit_covariate.json`)", "naive model (`fit_naive.json`)"],
            ["---", "---:", "---:", "---:"],
            rows,
        ),
        "comparison-prose": (
            "The covariate model recovers `THETA_ALLO` to within its own sampling uncertainty (point estimate\n"
            f"{abs(change(fit['THETA_ALLO'], truth['THETA_ALLO'])):.0f}% {'below' if fit['THETA_ALLO'] < truth['THETA_ALLO'] else 'above'}"
            " the generative truth at this one 60-subject realization, but the 95% CI comfortably\n"
            f"contains {plain(truth['THETA_ALLO'])}) and leaves ω(ETA_CL) close to truth"
            f" (`{change(omega(covariate['model']), omega(truth_model)):+.1f}%`). The naive model — having nowhere to\n"
            "put the weight-driven part of each subject's true clearance once the covariate term is gone —\n"
            "absorbs it into `ETA_CL`'s estimated variance instead: `ω(ETA_CL)` is inflated"
            f" **{change(omega(naive['model']), omega(truth_model)):+.0f}%** relative to\n"
            "truth, and the final objective is more than **twice** the covariate model's"
            f" ({naive['objective']:.2f} vs. {covariate['objective']:.2f}) on the\nidentical data. "
            "`CL`/`V`/residual-error estimates stay similar between the two fits because neither\n"
            "of those is where the covariate's information was going. This is exactly `validation/\n"
            "parameter_holding/README.md`'s \"independently reduced model\" oracle logic, applied to a covariate\n"
            "term instead of a held parameter: dropping a structural term from the grammar is a different,\n"
            "strictly worse-fitting model whenever the dropped term explained real between-subject variation,\n"
            "which is the measurable evidence that the covariate leaf is doing real work, not merely round-\n"
            "tripping through the grammar and data layers unused."
        ),
        "uncertainty": (
            "`mantra fit ... --uncertainty-draws 200` on the covariate model\n"
            "(`fit_covariate.json`, generated with uncertainty enabled — see \"Reproducing\" below) produces a\n"
            "full `ParameterUncertaintyReport`. `THETA_ALLO`\n"
            "declares `domain: real` (`chart: identity_euclidean`), so its relative-standard-error percentage is\n"
            "correctly reported as `null`/`omitted_for_non_ratio_coupled_or_undefined_quantity` (a percent RSE\n"
            "is only meaningful on a ratio scale) — but its coordinate standard deviation is a real number\n"
            f"(`{allo['coordinate']['standard_deviation']:.4f}`) derived exactly like every other parameter's, giving the 95% CI `{ci}` quoted\nabove."
        ),
    }
    render(layer / "README.md", blocks, args.check, "python3 validation/scripts/render_covariates.py .")


if __name__ == "__main__":
    main()
