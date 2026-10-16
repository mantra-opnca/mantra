#!/usr/bin/env python3
"""Render the numbers of `validation/geometric_uncertainty/README.md` from its reports (issues #107,
#174).

Reads `reports/draws.json` (full study), `reports/draws_smoke.json` (smoke slice design only),
`reports/external_oracle.json`, `reports/positive_fit.json`, `reports/mixed_domain_fit.json` and the
generating model `fixtures/truth.model.json`. `--check` writes nothing and fails when the page is out
of date.

    python3 validation/scripts/render_geometric_uncertainty.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

CHART = {
    "positive_only_well_characterized_oral": "Positive",
    "mixed_real_bounded_well_characterized_oral": "Real/bounded",
}
METHOD = {
    "current_dense_fixed_diagonal_variance_blocks": "Block covariance",
    "full_observed_hessian_affine_retraction": "Full observed affine",
    "expected_block_product_affine_retraction": "Expected-product affine",
    "expected_block_product_connection_corrected": "Expected-product connection",
}
ARM = {
    "current_block_covariance": "Block covariance",
    "full_observed_hessian": "Full observed geometry",
    "expected_block_product": "Expected-product geometry",
}
MIXED = "mixed_real_bounded_well_characterized_oral"
POSITIVE = "positive_only_well_characterized_oral"
FULL = "full_observed_hessian_affine_retraction"
BLOCK = "current_dense_fixed_diagonal_variance_blocks"
EXPECTED = ("expected_block_product_affine_retraction", "expected_block_product_connection_corrected")


def tick(ok):
    return "✅" if ok else "❌"


def span(values, digits=2, suffix=""):
    a, b = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return f"{a}{suffix}" if a == b else f"{a}{suffix}–{b}{suffix}"


def sci(x):
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def pct1(x):
    return f"{x:.1f}%"


def pct(x):
    """One decimal, without a trailing `.0`."""
    return f"{x:.1f}".removesuffix(".0") + "%"


class Study:
    def __init__(self, layer):
        reports = layer / "reports"
        self.draws = json.loads((reports / "draws.json").read_text())
        self.smoke = json.loads((reports / "draws_smoke.json").read_text())
        self.oracle = json.loads((reports / "external_oracle.json").read_text())
        self.fits = [json.loads((reports / f"{n}.json").read_text()) for n in ("positive_fit", "mixed_domain_fit")]
        self.truth = json.loads((layer / "fixtures" / "truth.model.json").read_text())["scientific_model"]
        self.fixtures = {f["fixture"]: f for f in self.draws["fixtures"]}
        self.ofixtures = {f["fixture"]: f for f in self.oracle["fixtures"]}
        self.findings = {f["fixture"]: f for f in self.oracle["comparative_findings"]}
        self.order = [f["fixture"] for f in self.draws["fixtures"]]
        chi = {q["probability"]: q["chi_square"] for q in self.oracle["fixtures"][0]["method_summaries"][0]["quantiles"]}
        self.chi975 = chi[0.975]

    def summary(self, fixture, method):
        return next(m for m in self.ofixtures[fixture]["method_summaries"] if m["method"] == method)

    def oarm(self, fixture, arm):
        return next(a for a in self.ofixtures[fixture]["sir_arms"] if a["arm"] == arm)

    def darm(self, fixture, arm):
        return next(a for a in self.fixtures[fixture]["sir_arms"] if a["arm"] == arm)

    def final_it(self, fixture, arm):
        return self.oarm(fixture, arm)["iterations"][-1]

    def resample(self, fixture, arm):
        return np.asarray(self.darm(fixture, arm)["iterations"][-1]["conventional_sir_measure"]["resampled_d_ofv"], dtype=float)

    def dimension(self):
        dims = {f["dimension"] for f in self.draws["fixtures"]}
        assert len(dims) == 1
        return dims.pop()


def scope_block(s):
    full, smoke = s.draws, s.smoke

    def sched(x):
        return "+".join(f"({c},{r})" for c, r in x["sir_schedule"])

    return (
        f"Issue #168: the {full['draw_count']}-draw / {sched(full)}-SIR-schedule study above is the on-demand full\n"
        "study (`just geometric-uncertainty-full`), not what runs every commit. `just validation` runs a\n"
        f"reduced {smoke['draw_count']}-draw / {sched(smoke)} smoke slice inline instead (same {len(smoke['sir_schedule'])}-iteration SIR structure\n"
        "and resample ratios), written to `reports/draws_smoke.json` and plotted to\n"
        "`assets/geometric-uncertainty-diagnostics-smoke.svg` — the observations and images below describe\n"
        "the full study only."
    )


def headline_block(s):
    d = s.dimension()
    singles = [s.summary(f, m) for f in s.order for m in METHOD]
    all_met = all(m["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"] for m in singles)
    expected = [s.summary(f, m)["percent_of_quantile_ordinates_at_or_below_chi_square"] for f in s.order for m in EXPECTED]
    mixed_full = s.summary(MIXED, FULL)["percent_of_quantile_ordinates_at_or_below_chi_square"]
    mixed_block = s.summary(MIXED, BLOCK)["percent_of_quantile_ordinates_at_or_below_chi_square"]
    mixed_sir = s.final_it(MIXED, "current_block_covariance")["sir_resample_d_ofv_cdf_adequacy"]["percent_of_quantile_ordinates_at_or_below_chi_square"]
    full_ratio = [s.final_it(f, "full_observed_hessian")["empirical_df_ratio"] for f in s.order]
    arms_ok = all(
        s.final_it(f, a["arm"])["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]
        for f in s.order
        for a in s.ofixtures[f]["sir_arms"]
    )
    last = len(s.draws["sir_schedule"])
    met = "meet" if all_met else "do **not** all meet"
    expected_text = (
        f"place {pct(expected[0])} of their evaluated quantile\nordinates at or below $\\chi^2_{d}$ in both charts"
        if len(set(expected)) == 1
        else f"place {span(expected, 1, '%')} of their evaluated quantile\nordinates at or below $\\chi^2_{d}$ across the two charts"
    )
    return (
        f"First, they produce useful uncertainty draws and summaries in one pass. "
        f"All geometric dOFV\nquantile curves {met} the at-or-below-$\\chi^2_{d}$ rule within the declared sampling allowance. The\n"
        f"expected-product affine and connection constructions {expected_text}. In the mixed real/bounded chart, the full-observed\n"
        f"affine construction places {pct(mixed_full)} below (and block covariance places {pct(mixed_block)}), accurately matching the\n"
        f"$\\chi^2_{d}$ expectation in the central region while remaining within the finite-sample boundary\n"
        f"allowance at the tails, compared with {pct(mixed_sir)} for the conventional SIR final resample.\n"
        "These are unweighted one-pass results: they require neither importance weighting nor resampling.\n"
        "\n"
        "Second, full-observed geometry is a competitive SIR initializer after the single matched update.\n"
        f"At iteration {last} the empirical df ratio $\\hat{{k}}/D$ for the full-observed arm is {span(full_ratio)} across both\n"
        "charts, and "
        + ("every arm retains an adequate resampled dOFV curve." if arms_ok else "**not** every arm retains an adequate resampled dOFV curve.")
    )


def qualification_block(s):
    fx = s.fixtures[POSITIVE]
    q = fx["qualification"]
    d = s.dimension()
    subjects = fx["subjects"]
    truth = {p["id"]: p["value"] for p in s.truth["parameters"]}
    roles = {p["id"]: p["role"] for p in s.truth["parameters"]}
    effects = s.truth["random_effects"][0]["effects"]
    omega = s.truth["random_effects"][0]["covariance"]
    values = dict(zip((p["parameter"] for p in fx["parameter_descriptors"]), fx["base_natural_values"]))

    def err(name, true):
        return abs(values[name] / true - 1.0) * 100.0

    fixed = [err(n, v) for n, v in truth.items() if roles[n] == "structural"]
    residual = [(n, err(n, v)) for n, v in truth.items() if roles[n] == "residual"]
    variances = [err(f"omega_variance[{e}]", omega[i][i]) for i, e in enumerate(effects)]
    shrink = [v for _, v in q["eta_sd_shrinkage_percent"]]
    iterations = [f["iterations"][-1]["iteration"] for f in s.fits]
    objectives = [f["objective"] for f in s.fits]
    gap = abs(objectives[0] - objectives[1])
    converged = all(f["converged"] for f in s.fits)
    iters = f"{iterations[0]}" if len(set(iterations)) == 1 else " and ".join(map(str, iterations))
    residual_text = " and ".join(f"`{n}` {e:.1f}%" for n, e in residual)
    boundary = "no" if not q["boundary_diagnostics"] else f"{len(q['boundary_diagnostics'])}"
    failed = q["failed_subjects"]
    return (
        f"The validation uses {subjects} subjects, two doses, 12 rich samples per subject, and a $2\\times 2$ block IIV\n"
        f"covariance on CL and V ({q['free_omega_terms']} free Omega parameters: variance of $\\eta_\\mathrm{{CL}}$, covariance of\n"
        "$\\eta_\\mathrm{CL}$ and $\\eta_\\mathrm{V}$, and variance of $\\eta_\\mathrm{V}$). The total estimated\n"
        f"parameter dimension is $D={d}$ ({len(fixed)} fixed/structural, {len(residual)} residual error parameters, and {q['free_omega_terms']} Omega terms).\n"
        f"The population provides {q['subjects_per_free_omega_term']:g} subjects per free Omega term, exceeding the "
        f"$\\ge {q['minimum_subjects_per_free_omega_term']}$ qualification rule.\n"
        "The positive-only and mixed real/bounded parameterizations fit the same simulated observations with\n"
        f"`LaplaceContinuous`; both {'converged' if converged else 'did **not** both converge'} in {iters} Riemannian trust-region "
        f"iterations to objectives that differ by\n${sci(gap)}$ (the oracle requires at most $10^{{-6}}$).\n"
        "\n"
        f"The fitted fixed effects' largest relative error against their generating values is {max(fixed):.1f}%, the\n"
        f"residual parameters' errors are {residual_text}, the diagonal Omega variances'\n"
        f"{variances[0]:.1f}% and {variances[1]:.1f}%; "
        "empirical eta SD shrinkages are "
        f"${shrink[0]:.2f}\\%$ and ${shrink[1]:.2f}\\%$, and "
        + (f"all {subjects}\nsubjects evaluate" if failed == 0 else f"{subjects - failed} of {subjects}\nsubjects evaluate")
        + f" without a failure, with {boundary} fitted-point boundary diagnostic. The harness refuses to run\n"
        "if there are fewer than ten subjects per free Omega term, absolute empirical eta SD shrinkage exceeds\n"
        "20%, any subject fails, or the fit has a boundary diagnostic. The independent oracle additionally\n"
        "gates parameter recovery (20% for fixed and residual parameters, 30% for Omega variances, 0.025\n"
        "absolute for the Omega covariance)."
    )


def primary_rows(s):
    d = s.dimension()
    rows = []
    for f in s.order:
        it = s.final_it(f, "current_block_covariance")
        adequacy = it["sir_resample_d_ofv_cdf_adequacy"]
        n = s.darm(f, "current_block_covariance")["iterations"][-1]["resamples"]
        k = it["mean_resampled_d_ofv"]
        rows.append(
            [
                CHART[f],
                f"**SIR final resample** (iter {it['iteration']}, n={n})",
                f"**{k:.2f}**",
                f"**{k / d:.2f}**",
                pct1(adequacy["percent_of_quantile_ordinates_at_or_below_chi_square"]),
                tick(adequacy["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]),
            ]
        )
        for method, label in METHOD.items():
            m = s.summary(f, method)
            rows.append(
                [
                    CHART[f],
                    f"{label} (n={m['count']})",
                    f"{m['mean_d_ofv']:.2f}",
                    f"{m['mean_d_ofv'] / d:.2f}",
                    pct1(m["percent_of_quantile_ordinates_at_or_below_chi_square"]),
                    tick(m["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]),
                ]
            )
    return table(
        ["chart", "method", "$\\hat{k}$ (mean dOFV)", "$\\hat{k}/D$", f"ordinates at/below $\\chi^2_{d}$", "dOFV rule met"],
        ["---", "---", "---:", "---:", "---:", ":---:"],
        rows,
    )


def primary_prose(s):
    d = s.dimension()
    near = [s.summary(f, m) for f in s.order for m in (BLOCK, FULL)]
    exp = [s.summary(f, m) for f in s.order for m in EXPECTED]
    k_near = [m["mean_d_ofv"] for m in near]
    k_exp = [m["mean_d_ofv"] for m in exp]
    p_near = [m["percent_of_quantile_ordinates_at_or_below_chi_square"] for m in near]
    p_exp = [m["percent_of_quantile_ordinates_at_or_below_chi_square"] for m in exp]
    all_met = all(
        s.summary(f, m)["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"] for f in s.order for m in METHOD
    )
    return (
        "With the 2-IIV block covariance model, single-pass Block covariance and Full observed affine\n"
        f"produce $\\hat{{k}} \\approx {span(k_near, 1)}$ ($\\hat{{k}}/D \\approx {span([k / d for k in k_near])}$), matching the theoretical\n"
        f"$\\chi^2_{d}$ expectation closely. Their quantile curves sit along and slightly above the reference\n"
        f"in the central region ({span(p_near, 0, '%')} ordinates below $\\chi^2_{d}$), which is typical of un-inflated\n"
        "covariance proposals before iterative resampling. Expected-product geometry yields conservative draws\n"
        f"($\\hat{{k}} \\approx {span(k_exp, 1)}$, {span(p_exp, 0, '%')} ordinates below $\\chi^2_{d}$). "
        + ("All single-pass methods meet the\none-sided DKW adequacy threshold." if all_met else "**Not** every single-pass method meets the\none-sided DKW adequacy threshold.")
    )


def ka_block(s):
    fx = s.fixtures[MIXED]
    method = next(m for m in fx["methods"] if m["method"] == FULL)
    ka = next(p for p in method["parameter_summaries"] if p["parameter"] == "Ka")
    desc = next(p for p in fx["parameter_descriptors"] if p["parameter"] == "Ka")
    log_cl = next(p for p in method["parameter_summaries"] if p["parameter"] == "LOG_CL")
    rse_note = (
        "In the mixed chart, `LOG_CL` has no percent RSE because it is a real\nlog-parameter."
        if log_cl["relative_standard_error_percent"] is None
        else f"In the mixed chart, `LOG_CL` reports a percent RSE ({log_cl['relative_standard_error_percent']:.2f}%)."
    )
    return (
        "Every method also emits parameter-level uncertainty metrics: coordinate and natural-scale standard\n"
        "deviations, natural medians and 95% intervals, eligible percent RSEs, boundary distances, failures,\n"
        f"and chart/metric provenance. {rse_note} Under the full-observed affine method, bounded\n"
        f"$Ka\\in({desc['lower_bound']:g},{desc['upper_bound']:g})$ has natural-scale median {ka['natural_median']:.4f} and 95% interval\n"
        f"[{ka['natural_quantile_025']:.4f}, {ka['natural_quantile_975']:.4f}]; its scaled-logit coordinate SD is "
        f"{ka['coordinate_standard_deviation']:.4f} and natural SD is {ka['natural_standard_deviation']:.4f}. Percent RSE is\n"
        "reported only for natural ratio-scale quantities and omitted for real, bounded, and covariance\n"
        "quantities."
    )


def boxcox_block(s):
    counts = []
    for f in s.order:
        for arm in s.fixtures[f]["sir_arms"]:
            for it in arm["iterations"]:
                lams = it["box_cox_for_next_iteration"]
                counts.append(sum(1 for b in lams if b["lambda"] is not None and abs(b["lambda"] - 1.0) > 1e-9))
    d = s.dimension()
    lo, hi = min(counts), max(counts)
    return (
        f"In both validated charts, Box-Cox fitted {lo}–{hi} of {d} parameters with a non-identity $\\lambda$ after each\n"
        "iteration (a parameter with no fitted $\\lambda$ is untransformed), confirming the resampled distributions are\n"
        "meaningfully non-Gaussian and the transformation is active."
    )


def ess_fractions(s, arms):
    return [it["conventional_effective_sample_size_fraction"] * 100 for f in s.order for a in arms for it in s.oarm(f, a)["iterations"]]


def diagnostics_block(s):
    d = s.dimension()
    near = ess_fractions(s, ("current_block_covariance", "full_observed_hessian"))
    return (
        "Two diagnostics are tracked per iteration and defined here for reference:\n"
        "\n"
        "- **Empirical chi-square degrees of freedom** $\\hat{k}$: the moment-matching estimate of the\n"
        "  chi-square degrees of freedom in the resampled dOFV distribution, computed as\n"
        "  $\\hat{k} = \\overline{d\\text{OFV}_\\text{resample}}$ (since $E[\\chi^2(k)] = k$). For an adequate\n"
        f"  result $\\hat{{k}}$ should be close to $D$, the total number of estimated parameters (here $D={d}$). This is\n"
        "  the primary PsN SIR output: a value well below $D$ indicates the resample is concentrated near the\n"
        "  MLE (under-dispersion); a value well above $D$ would indicate spurious outliers.\n"
        "- **Effective sample size** $\\mathrm{ESS} = 1 / \\sum_i \\tilde{w}_i^2$ where $\\tilde{w}_i$ are\n"
        "  the normalised importance weights. ESS summarises proposal efficiency on a scale of 1\n"
        "  (all weight on one candidate) to $N$ (uniform weights, proposal = target). It is a secondary\n"
        f"  metric: in this $D={d}$ correlated IIV fixture, ESS/N for the block-covariance and full-observed arms is\n"
        f"  {span(near, 1, '%')} over both iterations and charts."
    )


def cdf_block(s):
    def excess(f, arm):
        return s.final_it(f, arm)["sir_resample_d_ofv_cdf_adequacy"]["maximum_chi_square_cdf_excess_over_empirical"]

    def ok(arm):
        return all(
            it["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]
            for f in s.order
            for it in s.oarm(f, arm)["iterations"]
        )

    allowance = {round(s.final_it(f, a)["sir_resample_d_ofv_cdf_adequacy"]["one_sided_99pct_dkw_allowance"], 3) for f in s.order for a in ARM}
    assert len(allowance) == 1
    last = len(s.draws["sir_schedule"])
    exp_k = [s.final_it(f, "expected_block_product")["mean_resampled_d_ofv"] for f in s.order]
    block_ok, full_ok = ok("current_block_covariance"), ok("full_observed_hessian")
    exp_final_ok = all(
        s.final_it(f, "expected_block_product")["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]
        for f in s.order
    )
    e = {a: [excess(f, a) for f in s.order] for a in ARM}
    return (
        "The conventional block-covariance SIR resample "
        + ("satisfies" if block_ok else "does **not** satisfy")
        + " the dOFV-quantile rule on both iterations\n"
        f"for both charts. At iteration {last} the maximum chi-square-CDF excess over the empirical CDF is {e['current_block_covariance'][0]:.4f}\n"
        f"and {e['current_block_covariance'][1]:.4f}, respectively, against a {allowance.pop():.3f} allowance. The full-observed arm "
        + ("also satisfies" if full_ok else "does **not** satisfy")
        + " the rule\n"
        f"on both charts (excess {e['full_observed_hessian'][0]:.4f} and {e['full_observed_hessian'][1]:.4f}). The expected-product arm "
        + ("satisfies" if exp_final_ok else "does **not** satisfy")
        + " it on both charts\n"
        f"after Box-Cox adaptation (excess {e['expected_block_product'][0]:.4f} and {e['expected_block_product'][1]:.4f}), but its $\\hat{{k}}$ is consistently lower\n"
        f"({span(exp_k)}), indicating a more concentrated resample."
    )


def sir_rows(s):
    d = s.dimension()
    rows = []
    for f in s.order:
        ratios = {a: s.final_it(f, a)["empirical_df_ratio"] for a in ARM}
        best = min(ratios, key=lambda a: abs(ratios[a] - 1.0))
        for arm, label in ARM.items():
            it = s.final_it(f, arm)
            k = it["mean_resampled_d_ofv"]
            p975 = float(np.percentile(s.resample(f, arm), 97.5)) / s.chi975
            bold = (lambda x: f"**{x}**") if arm == best else (lambda x: x)
            rows.append(
                [
                    CHART[f],
                    label,
                    bold(f"{k:.2f}"),
                    bold(f"{k / d:.2f}"),
                    f"{p975:.3f}",
                    tick(it["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]),
                ]
            )
    last = len(s.draws["sir_schedule"])
    return table(
        ["chart", "SIR initializer", f"iter {last} $\\hat{{k}}$", "$\\hat{k}/D$", f"dOFV p97.5 / $\\chi^2_{{{d},\\,0.975}}$", "adequate"],
        ["---", "---", "---:", "---:", "---:", ":---:"],
        rows,
    )


def sir_prose(s):
    d = s.dimension()
    p975 = [float(np.percentile(s.resample(f, a), 97.5)) / s.chi975 for f in s.order for a in ARM]
    adequate = all(
        s.final_it(f, a)["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]
        for f in s.order
        for a in ARM
    )
    exp_ratio = [s.final_it(f, "expected_block_product")["empirical_df_ratio"] for f in s.order]
    exp_ok = all(
        s.final_it(f, "expected_block_product")["sir_resample_d_ofv_cdf_adequacy"]["d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"]
        for f in s.order
    )
    last = len(s.draws["sir_schedule"])
    near = [s.final_it(f, a)["conventional_effective_sample_size_fraction"] * 100 for f in s.order for a in ("current_block_covariance", "full_observed_hessian")]
    expected = [s.final_it(f, "expected_block_product")["conventional_effective_sample_size_fraction"] * 100 for f in s.order]
    below = all(p < 1.0 for p in p975)
    return (
        f"The p97.5 column is the ratio of the empirical 97.5th percentile to the chi-squared({d}) 97.5th\n"
        f"percentile ({s.chi975:.2f}). "
        + (
            "All values are below 1, confirming the resampled distribution is slightly\n"
            "left-shifted — the resample draws are modestly concentrated near the MLE"
            if below
            else f"The values span {span(p975, 3)}"
        )
        + " — and "
        + ("all" if adequate else "**not** all")
        + " `sir_result_cdf_adequacy`\n"
        "gates pass (Kolmogorov–Smirnov excess $\\le$ DKW allowance).\n"
        "\n"
        f"The expected-product arm's lower $\\hat{{k}}/D$ ({span(exp_ratio)}) is an efficiency deficit, not an adequacy\n"
        "failure. Its `sir_result_cdf_adequacy` "
        + ("passes in both charts." if exp_ok else "does **not** pass in both charts.")
        + "\n"
        "\n"
        f"At iteration {last}, ESS/N for the block-covariance and full-observed arms is {span(near, 1, '%')}, and for the\n"
        f"expected-product arm {span(expected, 1, '%')}. ESS is reported in the machine-readable report and oracle for transparency."
    )


def comparator_block(s):
    last = s.darm(POSITIVE, "current_block_covariance")["iterations"][-1]
    return (
        "The comparator (SIR) is the final resample of block-covariance-initialized SIR at iteration "
        f"{last['iteration']}\n(n={last['resamples']}); the geometric methods are single-pass first draws (n={s.draws['draw_count']})."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "geometric_uncertainty"
    s = Study(layer)
    render(
        layer / "README.md",
        {
            "study-scope": scope_block(s),
            "draw-count": f"Four methods receive the same {s.draws['draw_count']} keyed standard-normal vectors:",
            "comparator": comparator_block(s),
            "headline": headline_block(s),
            "qualification": qualification_block(s),
            "primary-table": primary_rows(s),
            "primary-prose": primary_prose(s),
            "parameter-metrics": ka_block(s),
            "box-cox": boxcox_block(s),
            "diagnostics": diagnostics_block(s),
            "cdf-excess": cdf_block(s),
            "sir-table": sir_rows(s),
            "sir-prose": sir_prose(s),
        },
        args.check,
        "python3 validation/scripts/render_geometric_uncertainty.py .",
    )


if __name__ == "__main__":
    main()
