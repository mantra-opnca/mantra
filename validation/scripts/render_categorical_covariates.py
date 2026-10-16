#!/usr/bin/env python3
"""Render the four recovery tables and the numbers their prose reads in
`validation/categorical_covariates/README.md` from the committed fit reports and truth models
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_categorical_covariates.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


class Layer:
    def __init__(self, root):
        self.dir = Path(root) / "validation" / "categorical_covariates"

    def fit(self, name):
        return json.loads((self.dir / "reports" / f"fit_{name}.json").read_text())

    def truth(self, name):
        model = json.loads((self.dir / "fixtures" / f"truth_{name}.model.json").read_text())["scientific_model"]
        values = {p["id"]: p["value"] for p in model["parameters"]}
        values["omega"] = model["random_effects"][0]["covariance"][0][0]
        return values

    def events(self, name):
        return json.loads((self.dir / "fixtures" / f"population_{name}.events.json").read_text())["records"]


def value(fit, name):
    for p in fit["model"]["parameters"]:
        if p["id"] == name:
            return p["value"]
    return None


def omega(fit):
    return fit["model"]["random_effects"][0]["covariance"][0][0]


def summary(fit, name):
    if fit["uncertainty"] is None:
        return None
    for s in fit["uncertainty"]["parameter_summaries"]:
        if s["descriptor"]["parameter"] == name:
            return s
    return None


def interval(fit, name):
    s = summary(fit, name)
    if s is None:
        return None
    quantiles = {q["probability"]: q["value"] for q in s["natural"]["quantiles"]}
    return quantiles[0.025], quantiles[0.975], s["relative_standard_error_percent"]


def number(x):
    if x is None:
        return "*(not a parameter)*"
    return f"{x:.1e}".replace("e-0", "e-") if abs(x) < 1e-3 else f"{x:.4f}"


def with_interval(fit, name, bold=False):
    x = value(fit, name)
    if x is None:
        return "*(not a parameter)*"
    text = f"{x:.4f}"
    if bold:
        text = f"**{text}**"
    ci = interval(fit, name)
    if ci is not None:
        text += f" (95% CI [{ci[0]:.3f}, {ci[1]:.3f}], RSE {ci[2]:.1f}%)"
    return text


def truth_text(x):
    return f"{x:g}"


def parameter_rows(truth, fits, names, bold=(), intervals=()):
    rows = []
    for name in names:
        cells = []
        for index, fit in enumerate(fits):
            first = index == 0
            if name in intervals:
                cells.append(with_interval(fit, name, bold=first and name in bold))
            else:
                x = value(fit, name)
                text = number(x)
                if x is not None and first and name in bold:
                    text = f"**{text}**"
                if name == "SIGMA_PROP" and x is not None and x < 1e-3:
                    text += " (boundary)"
                cells.append(text)
        rows.append([f"`{name}`", truth_text(truth[name]), *cells])
    return rows


def omega_row(truth, fits, bold_first=False):
    cells = [number(omega(f)) for f in fits]
    if bold_first:
        cells[0] = f"**{cells[0]}**"
    return ["ω(ETA_CL)", truth_text(truth["omega"]), *cells]


def story1(layer):
    cat, naive, truth = layer.fit("sex_categorical_ocl"), layer.fit("sex_naive_ocl"), layer.truth("sex")
    rows = [["objective (final NLL)", "—", f"**{cat['objective']:.4f}**", f"{naive['objective']:.4f}"]]
    rows += parameter_rows(truth, [cat, naive], ["CL", "V", "SEX_MALE_FACTOR", "SIGMA_ADD", "SIGMA_PROP"],
                           bold=("SEX_MALE_FACTOR",), intervals=("SEX_MALE_FACTOR",))
    rows.append(omega_row(truth, [cat, naive], bold_first=True))
    return table(["Quantity", "truth", "categorical model", "naive model"], ["---", "---:", "---:", "---:"], rows)


def story1_reading(layer):
    cat, naive, truth = layer.fit("sex_categorical_ocl"), layer.fit("sex_naive_ocl"), layer.truth("sex")
    sexes = [r["value"] for r in layer.events("sex") if r["kind"] == "covariate_value" and r["covariate"] == "SEX"]
    female = sexes.count("F") / len(sexes)
    ci = interval(cat, "SEX_MALE_FACTOR")
    contains = "a 95% CI containing" if ci[0] <= truth["SEX_MALE_FACTOR"] <= ci[1] else "a 95% CI **not** containing"
    both = "both converged" if cat["converged"] and naive["converged"] else "**not both converged**"
    return (
        f"Both fits are `mantra fit ... --optimizer rtr` ({both}). The categorical model recovers `SEX_MALE_FACTOR` with "
        f"{contains} the generative truth ({truth['SEX_MALE_FACTOR']:g}), and leaves ω(ETA_CL) closer to truth "
        f"({100 * (omega(cat) / truth['omega'] - 1):+.0f}% vs. the naive model's {100 * (omega(naive) / truth['omega'] - 1):+.0f}%). "
        "The naive model, with nowhere to put the sex-driven part of each subject's clearance, absorbs it into pooled `CL` "
        f"({value(naive, 'CL'):.2f} vs. truth {truth['CL']:g}: {100 * female:.0f}% of this population is female at "
        f"`SEX_MALE_FACTOR = 1.0` and {100 * (1 - female):.0f}% male at `{truth['SEX_MALE_FACTOR']:g}`, so the pooled `CL` "
        "sits between the two, biased by the sample's sex mix) and into inflated `ETA_CL` variance, with a final objective "
        f"**{naive['objective'] - cat['objective']:.1f} NLL units worse** on identical data. This is "
        "`validation/covariates/README.md`'s \"independently reduced model\" oracle logic applied to a *categorical* term."
    )


def story2(layer):
    aware, naive, truth = layer.fit("marker_aware"), layer.fit("marker_naive"), layer.truth("marker")

    def converged(fit):
        n = len(fit["iterations"])
        return f"yes ({n} iterations)" if fit["converged"] else f"**no** (stopped at {n})"

    rows = [
        ["objective (final NLL)", "—", f"**{aware['objective']:.4f}**", f"{naive['objective']:.4f}"],
        ["converged", "—", converged(aware), converged(naive)],
    ]
    rows += parameter_rows(truth, [aware, naive], ["CL", "V", "ADA_CL_FACTOR", "SIGMA_ADD", "SIGMA_PROP"],
                           bold=("ADA_CL_FACTOR",), intervals=("CL", "ADA_CL_FACTOR"))
    rows.append(omega_row(truth, [aware, naive]))
    return table(["Quantity", "truth", "marker-aware model", "naive model"], ["---", "---:", "---:", "---:"], rows)


def story2_reading(layer):
    aware, naive, truth = layer.fit("marker_aware"), layer.fit("marker_naive"), layer.truth("marker")
    inside = []
    for name in ("ADA_CL_FACTOR", "CL"):
        ci = interval(aware, name)
        inside.append(ci[0] <= truth[name] <= ci[1])
    cis = "contain" if all(inside) else "do **not** all contain"
    verdict = "converges cleanly" if aware["converged"] else "does **not** converge"
    naive_verdict = (
        f"**never reaches a converged optimum** in {len(naive['iterations'])} iterations (vs. the aware model's "
        f"{len(aware['iterations'])})" if not naive["converged"] else f"converges in {len(naive['iterations'])} iterations"
    )
    return (
        f"The marker-aware model's 95% CIs {cis} the generative `ADA_CL_FACTOR` ({truth['ADA_CL_FACTOR']:g}) and `CL` "
        f"({truth['CL']:g}), and it {verdict}. The naive model, which drops the `has_covariate_occurred` term and the "
        "clearance-increase mechanism, has no structural place for a seroconverting subject's mid-record clearance shift: "
        f"it drives `SIGMA_PROP` to a numerical boundary ({number(value(naive, 'SIGMA_PROP'))}, forcing `SIGMA_ADD` to explain a "
        f"systematic pattern that is not additive noise) and {naive_verdict}. That is a more decisive signal than "
        "Story 1's: the naive model cannot represent the data well enough to settle anywhere."
    )


def story3(layer):
    forward, backward, truth = layer.fit("form_step_forward"), layer.fit("form_step_backward"), layer.truth("form")
    rows = [["objective (final NLL)", "—", f"**{forward['objective']:.4f}**", f"{backward['objective']:.4f}"]]
    rows += parameter_rows(truth, [forward, backward], ["CL", "V", "FORM_B_FACTOR", "SIGMA_ADD", "SIGMA_PROP"],
                           bold=("FORM_B_FACTOR",), intervals=("CL", "FORM_B_FACTOR"))
    rows.append(omega_row(truth, [forward, backward]))
    return table(["Quantity", "truth", "`step_forward` (correct)", "`step_backward` (wrong direction)"],
                 ["---", "---:", "---:", "---:"], rows)


def story3_reading(layer):
    forward, backward, truth = layer.fit("form_step_forward"), layer.fit("form_step_backward"), layer.truth("form")
    f_ci, b_ci = interval(forward, "FORM_B_FACTOR"), interval(backward, "FORM_B_FACTOR")
    straddles = b_ci[0] < 1.0 < b_ci[1]
    return (
        f"The correctly declared `step_forward` fit recovers `FORM_B_FACTOR` with a tight 95% CI containing the generative "
        f"truth ({truth['FORM_B_FACTOR']:g}, RSE {f_ci[2]:.1f}%). The `step_backward` fit on the same data does not just "
        f"estimate it less precisely: its 95% CI (`[{b_ci[0]:.3f}, {b_ci[1]:.3f}]`) "
        f"{'**straddles 1.0**, so it fails to detect that FORM affects clearance at all' if straddles else 'does not straddle 1.0'}, "
        "because misdeclaring the imputation direction relabels every switcher's early, still-\"A\" observations as \"B\", "
        "averaging the switch's effect away. The undetected shift leaks into `SIGMA_ADD` "
        f"(inflated {value(backward, 'SIGMA_ADD') / value(forward, 'SIGMA_ADD'):.1f}x, {value(backward, 'SIGMA_ADD'):.3f} vs. truth "
        f"{truth['SIGMA_ADD']:g}, the same \"absorb unmodeled structure into residual noise\" signature as Stories 1 and 2's "
        f"naive controls), into a much worse objective (**+{backward['objective'] - forward['objective']:.1f} NLL units**), and "
        f"into `CL`, biased high ({value(backward, 'CL'):.2f} vs. truth {truth['CL']:g}) to compensate. "
        "`docs/model-ir.md`'s worked example shows the wire format is legal; this shows getting the imputation wrong on real "
        "data is not a cosmetic difference."
    )


def generic_ode(layer):
    ode_cat, ode_naive = layer.fit("sex_categorical_generic_ode"), layer.fit("sex_naive_generic_ode")
    ocl = layer.fit("sex_categorical_ocl")
    truth = layer.truth("sex_generic_ode")

    def converged(fit):
        return f"{'yes' if fit['converged'] else '**no**'} ({len(fit['iterations'])} iterations)"

    rows = [["converged", "—", converged(ode_cat), converged(ode_naive), converged(ocl)]]
    for name in ("CL", "V"):
        rows.append([f"`{name}`", truth_text(truth[name]), *[number(value(f, name)) for f in (ode_cat, ode_naive, ocl)]])
    rows.append(["`SEX_MALE_FACTOR`", truth_text(truth["SEX_MALE_FACTOR"]), with_interval(ode_cat, "SEX_MALE_FACTOR", bold=True),
                 "*(not a parameter)*", with_interval(ocl, "SEX_MALE_FACTOR")])
    rows.append(["ω(ETA_CL)", truth_text(truth["omega"]), f"**{number(omega(ode_cat))}**", number(omega(ode_naive)), number(omega(ocl))])
    return table(
        ["Quantity", "truth", "`generic_ode` categorical", "`generic_ode` naive", "(for reference) `one_compartment_linear` categorical"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


def generic_ode_reading(layer):
    ode_cat, ode_naive = layer.fit("sex_categorical_generic_ode"), layer.fit("sex_naive_generic_ode")
    ocl, ocl_naive = layer.fit("sex_categorical_ocl"), layer.fit("sex_naive_ocl")
    est = abs(value(ode_cat, "SEX_MALE_FACTOR") / value(ocl, "SEX_MALE_FACTOR") - 1)
    lo = abs(interval(ode_cat, "SEX_MALE_FACTOR")[0] / interval(ocl, "SEX_MALE_FACTOR")[0] - 1)
    hi = abs(interval(ode_cat, "SEX_MALE_FACTOR")[1] / interval(ocl, "SEX_MALE_FACTOR")[1] - 1)
    om = abs(omega(ode_cat) / omega(ocl) - 1)
    return (
        f"`SEX_MALE_FACTOR`'s estimate, 95% CI and RSE match the `one_compartment_linear` fit (the estimate to a relative "
        f"{est:.0e}, the interval ends to {max(lo, hi):.0e}), and ω(ETA_CL) agrees to a relative {om:.0e}: the same statistical "
        "inference through an entirely different lowering and solver path (`categorical_covariate_equals` + numerical ODE "
        "integration vs. `categorical_select` substitution + a closed-form formula), which is the cross-kernel consistency "
        "evidence this capability needs. `CL`/`V` individually differ between the two kernels' fits "
        f"({value(ode_cat, 'CL'):.2f}/{value(ode_cat, 'V'):.2f} vs. {value(ocl, 'CL'):.2f}/{value(ocl, 'V'):.2f}) because "
        "`generic_ode`'s residual error is fit on the amount scale (`SIGMA_ADD` in mg, not mg/L), a different, non-comparable "
        "parameterization of the same noise, not a disagreement about the dynamics; the ratio-scale, kernel-independent "
        "quantities (`SEX_MALE_FACTOR`, ω(ETA_CL)) that characterize the *mechanism* agree. The naive `generic_ode` control "
        f"shows the same failure as Story 1's naive control: ω(ETA_CL) inflated ({omega(ode_naive):.3f}, against the "
        f"closed-form naive fit's {omega(ocl_naive):.3f}) to absorb the sex effect it has no term for."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Layer(args.root)
    render(
        layer.dir / "README.md",
        {
            "story1": story1(layer),
            "story1-reading": story1_reading(layer),
            "story2": story2(layer),
            "story2-reading": story2_reading(layer),
            "story3": story3(layer),
            "story3-reading": story3_reading(layer),
            "generic-ode": generic_ode(layer),
            "generic-ode-reading": generic_ode_reading(layer),
        },
        args.check,
        "python3 validation/scripts/render_categorical_covariates.py .",
    )


if __name__ == "__main__":
    main()
