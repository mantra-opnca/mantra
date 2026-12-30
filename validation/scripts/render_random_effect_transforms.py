#!/usr/bin/env python3
"""Render the measured numbers of the random-effect-transform pages from their reports (issue #174):

- `validation/random_effect_transforms/README.md` from `reports/scipy_oracle_comparison.json` and
  `reports/truth_recovery_summary.json` (and the identity fit's result for its stopping gradient);
- `validation/random_effect_transforms/kappa/README.md` from `kappa/reports/truth_recovery_summary.json`
  and the declared-shash occasion fit's iteration trace;
- `validation/random_effect_transforms/heavy_tail_inner/README.md` from
  `reports/heavy_tail_inner_spike_a9dbb1ca.json` (the run before the damped-Newton fix, sections 6
  and 7) and `reports/heavy_tail_inner_spike.json` (the run after it, section 8);
- `validation/random_effect_transforms/metric_degeneracy/README.md` from
  `reports/transform_metric_degeneracy_spike_6264ff64.json` (the run the decisions were taken on,
  sections 3 to 5), `reports/transform_metric_degeneracy_spike_issue278.json` (the same grid on the
  current tree, section 6) and `reports/sufficient_decrease_grid.json` (section 6.4).

Where a sentence states a qualitative premise a report also settles (every identity control passes
a Gaussianity score, `Auto` reproduces the conditional Gauss-Newton rows, ...), the renderer asserts
it, so a rerun that breaks it fails the render instead of leaving the page describing an older run.
`--check` writes nothing and fails when a page is out of date.

    python3 validation/scripts/render_random_effect_transforms.py [ROOT] [--check]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_random_effect_transforms.py"

# The offset the oracle verifier probes either side of each admissibility bound
# (`PROBE_OFFSET` in verify_random_effect_transforms_oracle.py).
PROBE_OFFSET = 1e-2


# --------------------------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------------------------


def load(path):
    return json.loads(Path(path).read_text())


def sci(value, digits=1):
    """`5.9e-2` style (no zero padded exponent)."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def num(value, digits=2):
    return f"{value:.{digits}f}"


def pct(value, digits=1):
    return f"{value * 100:+.{digits}f}%"


def pvalue(p):
    return sci(p, 2) if p < 0.05 else num(p, 2)


def pivot(value):
    if value == 0:
        return "0"
    return num(value, 2) if value >= 0.1 else sci(value)


def tick(text, converged, bold_converged=True):
    return f"**{text}**" if converged and bold_converged else text


def require(condition, message):
    if not condition:
        raise SystemExit(f"{message}; the page's prose no longer matches its report")


def span(values, fmt):
    lo, hi = min(values), max(values)
    return fmt(lo) if lo == hi else f"{fmt(lo)}-{fmt(hi)}"


def orders(value):
    return math.floor(math.log10(value))


# --------------------------------------------------------------------------------------------
# random_effect_transforms/README.md
# --------------------------------------------------------------------------------------------

SCENARIOS = [
    ("shash_skew_and_kurtosis", "shash_skew_and_kurtosis"),
    ("shash_kurtosis_only", "shash_kurtosis_only"),
    ("shash_skew_only", "shash_skew_only"),
]


def truth_cl(recovery):
    """The common generating CL, from the shash fit's median-CL truth."""
    scenario = recovery["scenarios"]["shash_skew_and_kurtosis"]
    generator = scenario["truth_generator"]
    shift = math.sinh(generator["epsilon"] / generator["delta"])
    return scenario["declared_fits"]["shash"]["median_cl"]["truth"] / math.exp(shift)


def generator_median(recovery, scenario):
    generator = recovery["scenarios"][scenario]["truth_generator"]
    return truth_cl(recovery) * math.exp(math.sinh(generator["epsilon"] / generator["delta"]))


def top_blocks(layer):
    oracle = load(layer / "reports" / "scipy_oracle_comparison.json")
    recovery = load(layer / "reports" / "truth_recovery_summary.json")
    identity_fit = load(layer / "reports" / "shash_kurtosis_only.identity.fit_result.json")
    require(oracle["status"] == "PASSED_ALL_ORACLES", "the oracle comparison did not pass")
    require(recovery["status"] == "PASSED", "the truth-recovery study did not pass")
    require(
        all(fit["converged"] for s in recovery["scenarios"].values() for fit in s["declared_fits"].values()),
        "a declared fit no longer converges under the default rtr",
    )
    require(
        sum(1 for s in recovery["scenarios"].values() for _ in s["declared_fits"]) == 4,
        "the number of declared fits changed",
    )

    errors = oracle["max_abs_error_by_transform"]
    errors_table = table(
        ["Transform", "Max |oracle − production|"],
        ["---", "---"],
        [[f"`{kind}`", "`0.0`" if value == 0 else f"`{sci(value)}`"] for kind, value in errors.items()],
    )
    require(max(errors.values()) < 1e-11, "an oracle error is above double-precision noise")
    oracle_rows = f"Over the grid's {oracle['grid_rows_checked']} rows:\n\n{errors_table}"

    probes = oracle["box_cox_switch_probe_derivatives"]
    span_lambda = max(float(k) for k in probes) / min(float(k) for k in probes)
    admissible = [e for e in oracle["shape_admissibility"] if e["checked"] and e["lower_bound"] is not None]
    require(all(e["not_increasing_below"] for e in admissible), "an admissibility bound is not tight")
    by_shape = {(e["transform"], e["shape"]): e for e in oracle["shape_admissibility"]}
    df, h = by_shape[("heavy_tail_t_dist", "df")], by_shape[("tukey_gh", "h")]
    checks = (
        f"- **Identity checks:** `shash` at `epsilon=0, delta=1`, `box_cox` at `lambda=0`, and `tukey_gh` at\n"
        f"  `g=0, h=0` each reduce to `z` to within `{sci(oracle['max_identity_check_error'])}`.\n"
        f"- **Continuity:** `box_cox`'s derivative is continuous across its switch boundary. The\n"
        f"  central-difference probe's max adjacent difference is `{sci(oracle['max_box_cox_derivative_jump_across_switch'])}` "
        f"over a `{span_lambda:.0f}x` span in `lambda`,\n"
        f"  i.e. smooth, not a discontinuity.\n"
        f"- **Admissibility bounds (issue #190):** every bound `compile()` enforces on a shape parameter is\n"
        f"  tight ({len(admissible)} of them probed). The transform is increasing just above the bound and not\n"
        f"  just below it (e.g. `df` {df['lower_bound'] + PROBE_OFFSET:g}/{df['lower_bound'] - PROBE_OFFSET:g}, "
        f"`h` {h['lower_bound']:g}/{h['lower_bound'] - PROBE_OFFSET:g})."
    )

    # 3.1: the Gaussianity table.
    rows = []
    declared_count = 0
    declared_kinds = set()
    for key, label in SCENARIOS:
        scenario = recovery["scenarios"][key]
        ident = scenario["identity_model"]["shash_diagnostic"]
        require(ident["score_rejects_gaussian"], f"{key}: the identity fit no longer rejects Gaussianity")
        cells = []
        for kind, fit in scenario["declared_fits"].items():
            diagnostic = fit["shash_diagnostic"]
            require(not diagnostic["score_rejects_gaussian"], f"{key}/{kind}: the declared fit still rejects Gaussianity")
            declared_count += 1
            declared_kinds.add(kind)
            cells.append(f"`{kind}`: **no**, `p = {pvalue(diagnostic['score_p_value'])}`")
        rows.append([f"`{label}`", f"**yes**, `p = {pvalue(ident['score_p_value'])}`", " · ".join(cells)])
    gaussianity = table(
        ["Scenario", "Identity: rejects Gaussianity?", "Declared kind(s): rejects Gaussianity?"],
        ["---", "---", "---"],
        rows,
    )
    decisive = (
        f"This is the decisive result, holding across every scenario and every one of the {len(declared_kinds)} "
        f"declared-fit kinds that produced a report:"
    )

    # 3.2: CL recovery.
    cl_true = truth_cl(recovery)
    cl_rows = []
    medians = {}
    for key, label in SCENARIOS:
        scenario = recovery["scenarios"][key]
        medians[key] = generator_median(recovery, key)
        for kind, fit in scenario["declared_fits"].items():
            fitted = fit["cl_fitted"]
            short = label.replace("shash_", "")
            if kind == "shash":
                median = fit["median_cl"]
                signed = (median["fitted"] - median["truth"]) / median["truth"]
                require(abs(abs(signed) - median["relative_error"]) < 1e-9, "median CL error disagrees with its report")
                cl_rows.append([f"`{short}` / `shash`", num(fitted), pct(fitted / cl_true - 1), "-"])
                cl_rows.append(
                    [
                        f"`{short}` / `shash`, **median CL** (`CL*exp(sinh(epsilon/delta))`)",
                        num(median["fitted"]),
                        "-",
                        f"**{pct(signed)}** (truth {num(median['truth'])})",
                    ]
                )
            else:
                versus = (fitted - medians[key]) / medians[key]
                bold = abs(fitted / cl_true - 1) > 0.25
                cl_rows.append(
                    [
                        f"`{short}` / `{kind}`",
                        num(fitted),
                        pct(fitted / cl_true - 1),
                        (f"**{pct(versus)}**" if bold else pct(versus)) + f" (truth {num(medians[key])})",
                    ]
                )
    cl_table = table(
        ["Scenario / kind", "`CL` fitted", f"Relative error vs `CL = {cl_true:g}`", "Relative error vs generator median CL"],
        ["---", "---", "---", "---"],
        cl_rows,
    )
    tukey = recovery["scenarios"]["shash_skew_and_kurtosis"]["declared_fits"]["tukey_g_h"]["cl_fitted"]
    boxcox = recovery["scenarios"]["shash_skew_only"]["declared_fits"]["box_cox"]["cl_fitted"]
    shash = recovery["scenarios"]["shash_skew_and_kurtosis"]["declared_fits"]["shash"]
    median_prose = (
        f"Every generator here is `shash`, whose median shift is `sinh(epsilon/delta)`, so the population's\n"
        f"median CL is `{cl_true:g}·exp(sinh(epsilon/delta))` ({num(medians['shash_skew_and_kurtosis'])}, "
        f"{num(medians['shash_kurtosis_only'])}, {num(medians['shash_skew_only'])} for the three scenarios), not `CL = {cl_true:g}`.\n"
        f"A fitted `shash` model reports that median through `CL*exp(sinh(epsilon/delta))` (its identifiable\n"
        f"combination; `CL` and `epsilon` individually trade off along a ridge, hence `CL`'s "
        f"`{pct(shash['cl_fitted'] / cl_true - 1)}`). The\n"
        f"other three kinds satisfy `T(0) = 0` and are monotone at their fitted shapes, so the median of\n"
        f"`CL_i = CL·exp(T(z))` is `CL` itself: their fitted `CL` *is* their median-CL estimate and should be\n"
        f"compared with the generator's median, not with `{cl_true:g}`. Read that way (last column), the large\n"
        f"`tukey_g_h`/`box_cox` \"errors\" are the cross-family fit placing the median where the\n"
        f"skewed generator put it (`{pct((tukey - medians['shash_skew_and_kurtosis']) / medians['shash_skew_and_kurtosis'])}`, "
        f"`{pct((boxcox - medians['shash_skew_only']) / medians['shash_skew_only'])}`)."
    )

    # RQ4 / posthoc / identity stopping gradient.
    df_fit = recovery["scenarios"]["shash_kurtosis_only"]["declared_fits"]["heavy_tail_t_dist"]["shape_recovery"]["df"]
    tukey_fit = recovery["scenarios"]["shash_skew_and_kurtosis"]["declared_fits"]["tukey_g_h"]
    rq4_df = f"With that domain the `heavy_tail_t_dist` fit returns `df = {num(df_fit)}`."
    rq4_h = (
        f"On the\n`nonnegative` square chart (`h = theta^2`, `h = 0` at a finite coordinate) the fit returns to\n"
        f"the interior optimum `h = {tukey_fit['shape_recovery']['h']:.4f}`, objective `{num(tukey_fit['objective'])}`."
    )
    classification = recovery["scenarios"]["shash_skew_and_kurtosis"]["identity_model"]["shash_diagnostic"][
        "diagnostic_classification"
    ]
    epsilon = re.search(r"epsilon=([0-9.]+)", classification)
    require(epsilon is not None, "the identity diagnostic no longer names an epsilon")
    posthoc = f"*also* recovers `epsilon≈{epsilon.group(1)}` (truth `{recovery['scenarios']['shash_skew_and_kurtosis']['truth_generator']['epsilon']:g}`)"

    last = identity_fit["iterations"][-1]
    require(identity_fit["converged"] is False, "the kurtosis-only identity fit now converges")
    identity_stop = (
        f"The `shash_kurtosis_only` identity fit now stops unconverged at gradient norm `{sci(last['gradient_norm'])}` "
        f"(objective `{num(identity_fit['objective'])}`)."
    )
    return {
        "oracle-rows": oracle_rows,
        "oracle-checks": checks,
        "gaussianity": gaussianity,
        "gaussianity-count": decisive,
        "cl-recovery": cl_table,
        "median-prose": median_prose,
        "rq4-df": rq4_df,
        "rq4-h": rq4_h,
        "posthoc": posthoc,
        "identity-stop": identity_stop,
    }


# --------------------------------------------------------------------------------------------
# kappa/README.md
# --------------------------------------------------------------------------------------------


def kappa_blocks(layer):
    reports = layer / "kappa" / "reports"
    summary = load(reports / "truth_recovery_summary.json")
    trace = load(reports / "fit_occasion_declared_shash.json")["iterations"]
    truth, arms = summary["truth"], summary["arms"]
    generator, median = truth["generator"], truth["median_cl"]
    identity, shash, tukey, lumped = (
        arms["identity"],
        arms["declared_shash"],
        arms["declared_tukey_g_h"],
        arms["lumped_declared_shash"],
    )

    design = (
        f"**Design.** One-compartment IV bolus, {truth['subject_count']} subjects x {truth['occasions_per_subject']} "
        f"dose-triggered occasions, 6 samples each,\n"
        f"`CL_i = CL exp(T(KAPPA_CL))`, `V_i = V exp(ETA_V)`. Raw `KAPPA_CL ~ N(0, {truth['pi_cl']:g})`, generated in Python\n"
        f"(`mantra simulate --with-variability` cannot reach an occasion model, and a Python generator is\n"
        f"independent of the Rust path under test) through `shash` with `epsilon = {generator['epsilon']:g}`, "
        f"`delta = {generator['delta']:g}`. The\n"
        f"generator's population median CL is `{truth['truth']['CL']:g} exp(sinh({generator['epsilon']:g}/{generator['delta']:g})) = "
        f"{num(median)}`. Every fit starts away from truth."
    )

    def p_text(arm):
        return pvalue(arm["kappa_shash_score_p_value"])

    identity_epsilon = re.search(r"epsilon=([0-9.]+)", identity["kappa_shash_classification"]).group(1)
    require(identity["kappa_shash_score_p_value"] < 0.05, "the identity kappa EBEs no longer reject Gaussianity")
    for arm in (shash, tukey):
        require(arm["kappa_shash_score_p_value"] > 0.05, "a declared kappa fit still rejects Gaussianity")
    require(identity["converged"] and tukey["converged"] and lumped["converged"], "an arm that converged no longer does")
    require(shash["converged"], "the occasion shash fit no longer converges")

    def median_cell(arm, label=""):
        return f"{num(arm['median_cl'] if 'median_cl' in arm else arm['parameters']['CL'])} (`{label}{pct((arm['median_cl'] if 'median_cl' in arm else arm['parameters']['CL']) / median - 1)}`)"

    arm_rows = [
        [
            "identity, `fit` (occasion fitter)",
            f"`{num(identity['objective'])}`",
            f"yes ({identity['iterations']} it)",
            f"**`{p_text(identity)}`** (rejects; skew, `epsilon = {identity_epsilon}`)",
            f"{num(identity['parameters']['CL'])} (`CL`; `{pct(identity['parameters']['CL'] / median - 1)}`)",
        ],
        [
            "shash, `fit` (occasion fitter)",
            f"`{num(shash['objective'])}`",
            f"yes ({shash['iterations']} it)",
            f"`{p_text(shash)}`",
            median_cell(shash),
        ],
        [
            "tukey_g_h, `fit` (occasion fitter)",
            f"`{num(tukey['objective'])}`",
            f"yes ({tukey['iterations']} it)",
            f"`{p_text(tukey)}`",
            median_cell(tukey),
        ],
        [
            "shash on `iov_lumped` group etas, `fit --optimizer rtr`",
            f"`{num(lumped['objective'])}`",
            f"yes ({lumped['iterations']} it)",
            "(not an occasion report)",
            median_cell(lumped),
        ],
    ]
    arms_table = table(
        ["Arm", "Objective", "Converged", "kappa-EBE SHASH score `p`", f"Median CL (truth {num(median)})"],
        ["---", "---:", "---", "---", "---"],
        arm_rows,
    )

    findings = (
        f"- **Absorption.** The identity fit leaves skew and heavy tails in the raw kappa EBEs; both declared\n"
        f"  transforms return them to Gaussian, including the cross-family `tukey_g_h`. Objective improves by\n"
        f"  `{num(shash['objective_improvement_over_identity'], 1)}` nats (`shash`) and "
        f"`{num(tukey['objective_improvement_over_identity'], 1)}` nats (`tukey_g_h`) with two extra parameters.\n"
        f"- **Independent check.** `mantra diagnostics --enable-shash` on each fitted model gives the same\n"
        f"  side of the threshold (`{sci(identity['cli_diagnostics_score_p_value'], 2)}`, "
        f"`{num(shash['cli_diagnostics_score_p_value'], 3)}`, `{num(tukey['cli_diagnostics_score_p_value'], 3)}`); "
        f"it is a separate CLI evaluation, not the fit's\n"
        f"  embedded report.\n"
        f"- **Cross-representation.** The `iov_lumped` fit recovers `epsilon = {lumped['parameters']['KAPPA_CL_EPSILON']:.3f}`, "
        f"`delta = {lumped['parameters']['KAPPA_CL_DELTA']:.3f}`\n"
        f"  (truth `{generator['epsilon']:g}`, `{generator['delta']:g}`). The occasion shash fit lies within "
        f"`{sci(abs(shash['objective'] - lumped['objective']), 1)}` nat of it in objective and within\n"
        f"  `{abs(shash['median_cl'] / lumped['median_cl'] - 1) * 100:.1f}%` in median CL."
    )
    require(identity["cli_diagnostics_score_p_value"] < 0.05, "the CLI diagnostic no longer rejects the identity fit")
    require(
        shash["cli_diagnostics_score_p_value"] > 0.05 and tukey["cli_diagnostics_score_p_value"] > 0.05,
        "the CLI diagnostic rejects a declared fit",
    )

    def sd(arm, key):
        return arm["uncertainty"]["natural_standard_deviations"][key]

    sd_rows = [
        ["`CL`", num(sd(identity, "CL"), 3), num(sd(shash, "CL"), 3), num(sd(tukey, "CL"), 3)],
        ["`V`", num(sd(identity, "V"), 3), num(sd(shash, "V"), 3), num(sd(tukey, "V"), 3)],
        ["shape 1 (`epsilon` / `g`)", "", num(sd(shash, "KAPPA_CL_EPSILON"), 3), num(sd(tukey, "KAPPA_CL_G"), 3)],
        ["shape 2 (`delta` / `h`)", "", num(sd(shash, "KAPPA_CL_DELTA"), 3), num(sd(tukey, "KAPPA_CL_H"), 3)],
        [
            "`Pi`",
            num(sd(identity, "pi_variance[KAPPA_CL]"), 3),
            num(sd(shash, "pi_variance[KAPPA_CL]"), 3),
            num(sd(tukey, "pi_variance[KAPPA_CL]"), 3),
        ],
    ]
    sd_table = table(
        ["Parameter", "identity", "shash (occasion)", "tukey_g_h (occasion)"],
        ["---", "---:", "---:", "---:"],
        sd_rows,
    )
    unqualified = []
    for name, arm in (("identity", identity), ("shash", shash), ("tukey_g_h", tukey)):
        stopped = arm["stopped_at_objective_resolution"]
        require(
            arm["uncertainty"]["status"] == ("warning" if stopped else "ok")
            and arm["uncertainty"]["qualified"] is not stopped,
            "an arm's uncertainty status is not the one its stop gives (issues #390, #408)",
        )
        if stopped:
            unqualified.append(name)
    status_prose = (
        "Every arm reports `status = ok`."
        if not unqualified else
        f"An arm that met its gradient tolerance reports `status = ok`; {', '.join(f'`{name}`' for name in unqualified)} "
        f"reports `warning`,\nbecause its fit ended where a fresh evaluation of its point moved the objective by more than the next\n"
        f"step was predicted to gain (issue #408), which its one boundary diagnostic states."
    )
    for arm in (identity, shash, tukey):
        require(
            arm["uncertainty"]["fixed_block"] == "linearized_marginal_at_conditional_modes",
            "an arm uses another fixed block than the page describes (issue #330)",
        )
    pi_prose = (
        f"`Pi` SDs are conditional on a raw-latent `Pi` that itself changes with the transform "
        f"(`{num(identity['pi'], 2)}`\nidentity, `{num(shash['pi'], 2)}` shash, `{num(tukey['pi'], 2)}` tukey)"
        f", so they are not comparable across arms."
    )

    certified = [name for name, arm in (("identity", identity), ("shash", shash), ("tukey_g_h", tukey))
                 if arm["final_gradient_norm"] < 1e-5]
    open_finding = (
        f"The occasion shash fit converges in {shash['iterations']} iterations (gradient "
        f"`{sci(shash['final_gradient_norm'], 1)}`), within `{sci(abs(shash['objective'] - lumped['objective']), 1)}` nat of the "
        f"`iov_lumped` fit\nof the same model, which converges in {lumped['iterations']}."
    )
    require(trace[-1]["gradient_norm"] == shash["final_gradient_norm"], "the summary's shash gradient is not its fit's")
    open_tail = (
        f"`tukey_g_h` (no `T(0)` shift) converges in {tukey['iterations']} iterations."
    )
    plateau = (
        "Every occasion arm meets the primary `1e-5` gradient certificate."
        if len(certified) == 3 else
        f"Only {', '.join(f'`{c}`' for c in certified) or 'no occasion arm'} meet the primary `1e-5` gradient certificate; "
        f"the others stop on the objective-plateau rule (`plateau_gradient_multiplier`)."
    )
    return {
        "design": design,
        "arms": arms_table,
        "findings": findings,
        "uncertainty-sd": sd_table,
        "pi-prose": pi_prose,
        "status-prose": status_prose,
        "open-finding": open_finding,
        "open-tail": open_tail,
        "plateau": plateau,
    }


# --------------------------------------------------------------------------------------------
# heavy_tail_inner/README.md
# --------------------------------------------------------------------------------------------

NU_CELLS = ["-0.5", "-0.25", "0", "0.1", "0.2", "0.36", "0.5", "0.75", "1", "1.5", "2"]
OPTIMIZERS = ("damped_newton", "fisher_scoring", "trust_region")
CANDIDATES = ["htt", "htt_floor_1e-2", "htt_floor_1e-1", "htt_smooth", "shash_symmetric"]


def cells(census, dataset, candidate):
    return [census[dataset][candidate][f"nu={nu}"] for nu in NU_CELLS]


def failures(census, dataset, candidate, optimizer):
    return [cell[optimizer]["failed_subjects"] for cell in cells(census, dataset, candidate)]


def total_failures(census, dataset, optimizer):
    return sum(sum(failures(census, dataset, c, optimizer)) for c in census[dataset])


def shape_text(value):
    if value >= 1e5:
        return sci(value)
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.3g}" if value < 10 else f"{value:.1f}"


def fit_cell(dataset_fits, candidate, best_objective):
    runs = dataset_fits[candidate]
    first, second = runs["damped_newton"], runs["fisher_scoring"]
    key = "ETA_CL_DF" if candidate == "t_dist" else "ETA_CL_NU"
    name = "df" if candidate == "t_dist" else "nu"
    same = abs(first["objective"] - second["objective"]) < 0.0125 and first["converged"] == second["converged"]

    def mark(run):
        return "✓" if run["converged"] else "✗"

    def objective(run):
        text = num(run["objective"])
        return f"**{text}**" if abs(run["objective"] - best_objective) < 0.0125 else text

    if same:
        a, b = first["parameters"][key], second["parameters"][key]
        shown = shape_text(a) if abs(a / b - 1) < 0.01 else f"{shape_text(a)} / {shape_text(b)}"
        arrow = "→ " if a > 100 and candidate != "shash_symmetric" else ""
        return f"{objective(first)} {mark(first)} (`{name}` {arrow}{shown})"
    values = f"{shape_text(first['parameters'][key])} / {shape_text(second['parameters'][key])}"
    return f"{objective(first)} {mark(first)} / {objective(second)} {mark(second)} (`{name}` {values})"


def heavy_tail_inner_blocks(layer):
    reports = layer / "heavy_tail_inner" / "reports"
    pre = load(reports / "heavy_tail_inner_spike_a9dbb1ca.json")
    post = load(reports / "heavy_tail_inner_spike.json")
    census, fits, accuracy = pre["census"], pre["fits"], pre["laplace_accuracy"]
    kurtosis, p36, p15 = "shash_kurtosis_only", "htt_nu_0p36", "htt_nu_1p5"

    # Section 1: the symptoms the #110 study showed, as far as this report holds them.
    base_nu = accuracy[kurtosis]["base_nu"]
    htt_fit = fits[kurtosis]["htt"]["damped_newton"]
    require(0 < base_nu < 1, "the fitted nu left the non-C2 range")
    require(htt_fit["converged"], "the damped-Newton htt fit no longer converges on the kurtosis data")
    real_nu = load(layer / "metric_degeneracy" / "reports" / "transform_metric_degeneracy_spike_6264ff64.json")["optimizer_grid"][
        "shash_kurtosis_only.declared_heavy_tail"
    ]["rtr/conditional-gauss-newton"]
    require(
        not real_nu["converged"] and real_nu["objective"] < htt_fit["objective"],
        "the real-nu heavy_tail fit no longer stops unconverged at a lower objective",
    )
    symptoms = (
        f"- Unconverged mode searches and hard Laplace log-det positive-definiteness failures at the start\n"
        f"  point ([`metric_degeneracy/README.md`](../metric_degeneracy/README.md), the `heavy_tail` section).\n"
        f"- A fresh per-subject solve at the fitted point (`nu = {num(base_nu, 3)}`) fails for some subjects, so\n"
        f"  `mantra diagnostics` cannot report.\n"
        f"- The fit is path-sensitive: the `real`-`nu` fit stops unconverged at a lower objective than the\n"
        f"  `greater_than` chart's \"converged\" `{num(htt_fit['objective'])}` (the `real` fit is in the\n"
        f"  [metric spike](../metric_degeneracy/README.md))."
    )

    # 6.1
    dn = [failures(census, kurtosis, c, "damped_newton") for c in CANDIDATES]
    every = [v for row in dn for v in row]
    require(min(every) > 0, "damped_newton converges some candidate/nu cell on the kurtosis data")
    identity = census[kurtosis]["htt"]["nu=0"]["damped_newton"]
    fs_fail = [(c, nu) for c in CANDIDATES for nu in NU_CELLS if census[kurtosis][c][f"nu={nu}"]["fisher_scoring"]["failed_subjects"]]
    require(fs_fail == [("htt", "-0.5")], "fisher_scoring's failures moved")
    at_fit = census[kurtosis]["htt"]["nu=0.36"]["fisher_scoring"]["objective"]
    tr_high = [
        census[kurtosis][c][f"nu={nu}"]["trust_region"]["failed_subjects"]
        for c in ("htt", "htt_floor_1e-2", "htt_floor_1e-1")
        for nu in ("1", "1.5", "2")
    ]
    require(
        all(
            census[kurtosis][c][f"nu={nu}"]["trust_region"]["failed_subjects"]
            == census[kurtosis][c][f"nu={nu}"]["fisher_scoring"]["failed_subjects"]
            for c in CANDIDATES
            for nu in NU_CELLS
            if float(nu) <= 0.75
        ),
        "trust_region no longer matches fisher_scoring at nu <= 0.75 on the kurtosis data",
    )
    require(
        all(
            census[kurtosis][c][f"nu={nu}"]["trust_region"]["failed_subjects"] == 0
            for c in ("htt_smooth", "shash_symmetric")
            for nu in NU_CELLS
        ),
        "trust_region fails a smooth candidate",
    )
    nonzero = [v for v in tr_high if v]
    others = ("htt_smooth", "shash_symmetric", "t_dist")
    fresh_other = [
        fits[kurtosis][c][o]["fresh_solve_at_fitted_point"]["damped_newton"]["failed_subjects"] for c in others for o in OPTIMIZERS[:2]
    ]
    require(
        all(fits[kurtosis][c][o]["fresh_solve_at_fitted_point"]["fisher_scoring"]["failed_subjects"] == 0 for c in others for o in OPTIMIZERS[:2]),
        "fisher_scoring's fresh solve fails at a fitted point",
    )
    accuracy_cells = [v for c in ("htt", "htt_smooth", "shash_symmetric") for v in accuracy[kurtosis][c].values()]
    medians = [v["median_abs_error"] for v in accuracy_cells]
    maxima = [v["max_abs_error"] for v in accuracy_cells]
    resolution = [
        (row["oracle_resolution_shift"], row["laplace_minus_oracle"])
        for row in accuracy[kurtosis]["htt"]["nu=1.5"]["rows"]
        if "oracle_resolution_shift" in row
    ]
    example = max(resolution, key=lambda pair: abs(pair[0]))
    base_point = (
        f"The #110 `heavy_tail` fit put a large raw `ETA_CL` variance on this dataset (`z·|z|^0.368` compresses near zero,\n"
        f"so the raw latent spreads out). At that point:\n"
        f"- **`damped_newton`**, cold with no retry, fails {min(every)}-{max(every)} of 150 subjects for *every* candidate at every `nu`. "
        f"That includes the identity (`nu = 0`, {identity['failed_subjects']} failures, all {identity['unconverged_subjects']} of them "
        f"unconverged mode searches) and both smooth candidates.\n"
        f"- **`fisher_scoring`** converges all 150 at every `nu` except `htt` at `nu = -0.5` (1 failure). The objectives are consistent "
        f"(e.g. `htt` at the fitted `nu`: `{num(at_fit)}`, against the fit's `{num(htt_fit['objective'])}`).\n"
        f"- **`trust_region`** matches `fisher_scoring` for `nu ≤ 0.75`, but fails {min(nonzero)}-{max(nonzero)} subjects at `nu ≥ 1` "
        f"(for `htt` and both floor variants)."
    )
    fresh = (
        f"So the fresh-solve failures that blocked `mantra diagnostics` in the #110 study are a damped-Newton failure, not a "
        f"`heavy_tail`-specific one. The same fresh solve fails {min(fresh_other)}-{max(fresh_other)} subjects under `damped_newton` for "
        f"`htt_smooth`, `shash_symmetric` *and* `t_dist` fitted points, and 0 under `fisher_scoring`."
    )
    quadrature = (
        f"The large `|laplace − oracle|` maxima on this dataset (up to ~{max(maxima):.0f}) are **quadrature-resolution artefacts**. "
        f"Doubling the panels moves the oracle by about the size of the \"error\" (e.g. `{example[0]:.0f}` against `{example[1]:.0f}`) "
        f"at the base point's large variance. Only the medians ({num(min(medians))}-{num(max(medians))}, similar across candidates) are usable here."
    )

    # 6.2
    labels = {
        "htt": "`htt` (the composed form with floor `1e-6`)",
        "htt_floor_1e-2": "`htt_floor_1e-2`",
        "htt_floor_1e-1": "`htt_floor_1e-1`",
        "htt_smooth": "`htt_smooth`",
        "shash_symmetric": "`shash_symmetric`",
    }
    rows = [[labels[c]] + [str(v) for v in failures(census, p36, c, "damped_newton")] for c in labels]
    census_table = table(["`htt_nu_0p36`"] + NU_CELLS, ["---"] + ["---:"] * len(NU_CELLS), rows)
    htt_other = [v for o in OPTIMIZERS[1:] for v in failures(census, p36, "htt", o)]
    census_note = (
        f"`fisher_scoring`/`trust_region` are ≤ {max(htt_other)} in every `htt` cell and 0 in "
        f"{sum(1 for v in htt_other if v == 0)} of {len(htt_other)}."
    )
    k15 = failures(census, p15, "htt", "damped_newton")
    smooth15 = failures(census, p15, "htt_smooth", "damped_newton")
    pattern = (
        f"`htt_nu_1p5` shows the same pattern (`htt`: {k15[NU_CELLS.index('0')]} at `nu = 0`, "
        f"{k15[NU_CELLS.index('0.5')]}/{k15[NU_CELLS.index('0.75')]} at 0.5/0.75, {k15[NU_CELLS.index('1.5')]} at ≥ 1.5; "
        f"`htt_smooth`: {max(smooth15)} everywhere)."
    )
    require(k15[NU_CELLS.index("0")] == 0 and max(smooth15) == 0, "the htt_nu_1p5 census no longer shows the pattern")

    # 6.3
    silent15 = census[p15]["htt"]["nu=1.5"]["fisher_scoring"]
    silent1 = census[p15]["htt"]["nu=1"]["fisher_scoring"]
    stuck = accuracy[p36]["htt"]["nu=1.5"]
    require(silent15["failed_subjects"] == 0 and silent15["unconverged_subjects"] == 0, "the nu=1.5 modes no longer all converge")
    require(
        max(abs(r["mode_eta_cl"]) for r in stuck["rows"]) < 1e-3 and all(r["converged"] for r in stuck["rows"]),
        "the nu=1.5 modes left zero",
    )
    silent = (
        f"On `htt_nu_1p5`, *at its own generating truth* (`nu = 1.5`), a cold `fisher_scoring` evaluation reports every mode converged "
        f"at a median `|ETA_CL|` of `{sci(silent15['median_abs_eta_cl_converged'])}` with objective **`{num(silent15['objective'], 1)}`**. "
        f"At `nu = 1` it gives `{num(silent1['objective'], 1)}`. On `htt_nu_0p36`, all {len(stuck['rows'])} accuracy subjects at `nu = 1.5` sit at "
        f"`|ETA_CL| < 1e-3`, \"converged\", and their Laplace NLL exceeds the oracle by **{stuck['sum_laplace_minus_oracle']:.0f} nats** in total."
    )

    # 6.4
    all_shifts = [
        abs(r["oracle_resolution_shift"])
        for c in ("htt", "htt_smooth", "shash_symmetric")
        for v in accuracy[p36][c].values()
        for r in v["rows"]
        if "oracle_resolution_shift" in r
    ]
    accuracy_rows = []
    for nu in ("0.2", "0.36", "0.75", "1.5"):
        row = [nu]
        for c in ("htt", "htt_smooth", "shash_symmetric"):
            v = accuracy[p36][c][f"nu={nu}"]
            if v["median_abs_error"] > 1:
                cell = f"**{num(v['median_abs_error'], 1)} / {v['max_abs_error']:.0f}** (all modes stuck at 0)"
            else:
                cell = f"{num(v['median_abs_error'], 3)} / {num(v['max_abs_error'], 3 if v['max_abs_error'] < 0.1 else 2)}"
            row.append(cell)
        accuracy_rows.append(row)
    accuracy_table = table(["`nu`", "`htt`", "`htt_smooth`", "`shash_symmetric`"], ["---", "---", "---", "---"], accuracy_rows)
    accuracy_lead = (
        f"The oracle moves ≤ {num(max(all_shifts))} when its resolution is doubled. Each cell is median / max `|laplace − oracle|` over "
        f"{len(accuracy[p36]['subjects'])} subjects:"
    )

    # 6.5
    fit_rows = []
    for dataset, label in (
        (kurtosis, "`shash_kurtosis_only`"),
        (p36, "`htt_nu_0p36` (true `nu` 0.36)"),
        (p15, "`htt_nu_1p5` (true `nu` 1.5)"),
    ):
        best = min(run["objective"] for cand in fits[dataset].values() for run in cand.values() if run["converged"])
        fit_rows.append([label] + [fit_cell(fits[dataset], c, best) for c in ("htt", "htt_smooth", "shash_symmetric", "t_dist")])
    fits_table = table(
        ["dataset", "`htt` (dn / fs)", "`htt_smooth`", "`shash_symmetric`", "`t_dist`"],
        ["---", "---", "---", "---", "---"],
        fit_rows,
    )
    for c in ("htt_smooth", "shash_symmetric"):
        for ds in (kurtosis, p36, p15):
            a, b = fits[ds][c]["damped_newton"], fits[ds][c]["fisher_scoring"]
            require(abs(a["objective"] - b["objective"]) < 0.0125, f"{ds}/{c}: the two eta optimizers no longer agree on the objective")
    require(not any(fits[ds]["htt"][o]["converged"] for ds in (p36, p15) for o in OPTIMIZERS[:2]), "htt converges on its own family")

    def gap(dataset, other):
        return [
            fits[dataset]["htt"][o]["objective"] - fits[dataset][other][q]["objective"]
            for o in OPTIMIZERS[:2]
            for q in OPTIMIZERS[:2]
        ]

    gaps36 = gap(p36, "htt_smooth") + gap(p36, "t_dist")
    gaps15 = gap(p15, "htt_smooth") + gap(p15, "t_dist")
    htt15 = [fits[p15]["htt"][o]["parameters"]["ETA_CL_NU"] for o in OPTIMIZERS[:2]]
    smooth_range = max(
        max(c["damped_newton"]["objective"] for c in cells(census, ds, "htt_smooth"))
        - min(c["damped_newton"]["objective"] for c in cells(census, ds, "htt_smooth"))
        for ds in (p36, p15)
    )
    runaway = (
        fits[p15]["htt_smooth"]["damped_newton"]["parameters"]["ETA_CL_NU"],
        fits[p15]["shash_symmetric"]["damped_newton"]["parameters"]["ETA_CL_NU"],
    )
    df15 = fits[p15]["t_dist"]["damped_newton"]["parameters"]["ETA_CL_DF"]
    require(
        fits[p15]["t_dist"]["damped_newton"]["objective"] == min(run["objective"] for cand in fits[p15].values() for run in cand.values()),
        "t_dist no longer reaches the best htt_nu_1p5 objective",
    )
    fit_bullets = (
        f"- **`heavy_tail` cannot fit its own family.** It fails to converge on both heavy_tail-generated datasets and ends "
        f"{min(gaps36):.0f}-{max(gaps36):.0f} nats (`nu_0p36`) and {min(gaps15):.0f}-{max(gaps15):.0f} nats (`nu_1p5`) worse than `htt_smooth` and `t_dist`. "
        f"On `htt_nu_1p5` it cannot pass `nu ≈ {num(min(htt15), 1)}`: §6.3 puts the silent zero-mode collapse right behind `nu = 1`.\n"
        f"- **The naive smooth candidates are not scale-equivariant, and that surfaced here.**\n"
        f"  - `heavy_tail` satisfies `T(ωz) = ω^(1+nu)·T(z)`, so its shape does not depend on ω.\n"
        f"  - `z·(1+z²)^(nu/2)` and `sinh((1+nu)·asinh z)` are near-identity for `|z| ≪ 1` in *raw* eta units. With ω = 0.3 their tail "
        f"parameter barely moves the likelihood (the census objective for `htt_smooth` changes by at most {smooth_range:.0f} nats across the whole `nu` grid).\n"
        f"  - `nu` then trades off against ω. On strongly heavy-tailed data (`htt_nu_1p5`) both fits run off along that ridge "
        f"(`nu → {shape_text(runaway[0])}`, `{shape_text(runaway[1])}`).\n"
        f"  - The same scale-dependence is present in the declared `shash` transform, which acts on the raw latent.\n"
        f"- **`t_dist`** reaches the best `htt_nu_1p5` objective, but `df` runs to its monotonicity bound (`{num(df15, 3)}`, RQ4's `df > 1/4`). "
        f"There the truncated Cornish-Fisher polynomial is far outside its accurate range."
    )

    # 6.6 scorecard numbers
    dn_generated = [v for ds in (p36, p15) for v in failures(census, ds, "htt_smooth", "damped_newton")]
    sym_generated = [v for ds in (p36, p15) for v in failures(census, ds, "shash_symmetric", "damped_newton")]
    smooth_fresh = [
        fits[kurtosis][c][o]["fresh_solve_at_fitted_point"]["damped_newton"]["failed_subjects"]
        for c in ("htt_smooth", "shash_symmetric")
        for o in OPTIMIZERS[:2]
    ]
    scorecard = (
        f"1. **Held, with a qualification.** `htt` counts are ~0 at `nu = 0`, rise through `0 < nu < 1`, are present for `nu < 0`, "
        f"and are low at `nu ≥ 1`. `htt_composed_1e-6` reproduced `htt` in the first run (History). But the low `nu ≥ 1` counts are silent "
        f"wrong modes (§6.3), which the prediction did not foresee.\n"
        f"2. **Held for `htt_smooth`** (0 failures everywhere under `fisher_scoring`/`trust_region`, ≤ {max(dn_generated)} under `damped_newton` "
        f"on the generated data). **Partly failed for `shash_symmetric`** (`damped_newton` failures rise with `nu`, up to {max(sym_generated)}).\n"
        f"3. **Held.** Larger floors cut failures but do not remove them, and at `c = 0.1` the floor linearizes a large part of the ω = 0.3 mass.\n"
        f"4. **Failed.** The eta optimizer is the dominant factor. `fisher_scoring`/`trust_region` remove essentially all failures, hard ones "
        f"included, for every candidate. `damped_newton` fails broadly on the `shash_kurtosis_only` base point even for the identity.\n"
        f"5. **Held on `htt_nu_0p36`; untestable on `shash_kurtosis_only`** (oracle unresolved at the base point's variance, few near-zero modes).\n"
        f"6. **Mixed.**\n"
        f"   - Held: the smooth candidates converge on `shash_kurtosis_only` to better objectives than `htt`.\n"
        f"   - Failed: their fitted points are not diagnosable under the default `damped_newton` fresh solve "
        f"({min(smooth_fresh)}-{max(smooth_fresh)} failures; 0 under `fisher_scoring`).\n"
        f"   - Held: `htt` fails on its own family.\n"
        f"   - Unanticipated: the smooth candidates' `nu`/ω ridge on strongly heavy-tailed data."
    )

    # 8. after the fix
    pc, qc = pre["census"], post["census"]
    cells_count = sum(len(pc[kurtosis][c]) for c in pc[kurtosis])
    for ds in pc:
        for c in pc[ds]:
            for nu in pc[ds][c]:
                for o in OPTIMIZERS[1:]:
                    a, b = pc[ds][c][nu][o], qc[ds][c][nu][o]
                    require(
                        a["failed_subjects"] == b["failed_subjects"]
                        and abs(a["objective"] - b["objective"]) <= 1e-6 * max(1.0, abs(a["objective"])),
                        "a fisher_scoring or trust_region census cell moved across the fix",
                    )
    post_fits = post["fits"]
    pre_fresh = [
        fits[kurtosis][c][o]["fresh_solve_at_fitted_point"]["damped_newton"]["failed_subjects"] for c in fits[kurtosis] for o in OPTIMIZERS[:2]
    ]
    post_fresh = [
        post_fits[kurtosis][c][o]["fresh_solve_at_fitted_point"]["damped_newton"]["failed_subjects"]
        for c in post_fits[kurtosis]
        for o in OPTIMIZERS[:2]
    ]
    require(max(post_fresh) == 0, "a damped-Newton fresh solve still fails at a fitted point on the kurtosis data")
    smooth_post = [
        post_fits[p15][c][o]["fresh_solve_at_fitted_point"] for c in ("htt_smooth", "shash_symmetric") for o in OPTIMIZERS[:2]
    ]
    fs_post = [s["fisher_scoring"]["failed_subjects"] for s in smooth_post]
    dn_post = [s["damped_newton"]["failed_subjects"] for s in smooth_post]
    htt_post = post_fits[kurtosis]["htt"]["damped_newton"]
    require(not htt_post["converged"], "the post-fix damped-Newton htt fit converges")
    after = (
        f"- **Census.** `damped_newton` failed-subject totals over the {cells_count} (candidate, `nu`) cells fell from "
        f"{total_failures(pc, kurtosis, 'damped_newton')} / {total_failures(pc, p36, 'damped_newton')} / {total_failures(pc, p15, 'damped_newton')} to "
        f"{total_failures(qc, kurtosis, 'damped_newton')} / {total_failures(qc, p36, 'damped_newton')} / {total_failures(qc, p15, 'damped_newton')} "
        f"on `shash_kurtosis_only` / `htt_nu_0p36` / `htt_nu_1p5`. `fisher_scoring` and `trust_region` cells are unchanged.\n"
        f"- **Fresh solve at the fitted point.** Under `damped_newton`, failures on `shash_kurtosis_only` are 0 for every candidate "
        f"(were {min(pre_fresh)}-{max(pre_fresh)}), so the fresh-solve failures that blocked `mantra diagnostics` in #110 were this ratchet, not "
        f"`heavy_tail`. On `htt_nu_1p5` the smooth candidates still fail {min(fs_post)}-{max(fs_post)} subjects under `fisher_scoring`'s fresh solve and "
        f"{min(dn_post)}-{max(dn_post)} under `damped_newton`."
    )
    after_fits = (
        f"- **`htt` fits** remain path-sensitive (the `shash_kurtosis_only` `damped_newton` fit now ends at `{num(htt_post['objective'])}`, "
        f"unconverged, against `{num(htt_fit['objective'])}`, converged); `htt` was removed at the §7 gate."
    )
    return {
        "symptoms": symptoms,
        "base-point": base_point,
        "fresh-solve": fresh,
        "quadrature": quadrature,
        "census-table": census_table,
        "census-note": census_note,
        "census-pattern": pattern,
        "silent-modes": silent,
        "accuracy-lead": accuracy_lead,
        "accuracy-table": accuracy_table,
        "fits-table": fits_table,
        "fits-bullets": fit_bullets,
        "scorecard": scorecard,
        "after-fix": after,
        "after-fits": after_fits,
    }


# --------------------------------------------------------------------------------------------
# metric_degeneracy/README.md
# --------------------------------------------------------------------------------------------

SHASH, TUKEY, HEAVY_TAIL, T_DIST, BOX_COX = (
    "shash_skew_and_kurtosis.declared_shash",
    "shash_skew_and_kurtosis.declared_tukey_g_h",
    "shash_kurtosis_only.declared_heavy_tail",
    "shash_kurtosis_only.declared_heavy_tail_t_dist",
    "shash_skew_only.declared_box_cox",
)
DECLARED = [(SHASH, "shash"), (TUKEY, "tukey_g_h"), (HEAVY_TAIL, "heavy_tail"), (T_DIST, "heavy_tail_t_dist"), (BOX_COX, "box_cox")]
IDENTITY = ["shash_kurtosis_only.identity", "shash_skew_and_kurtosis.identity", "shash_skew_only.identity"]
REGRESSION = [
    "tier1_1cmt_add",
    "tier2_1cmt_comb",
    "tier3_1cmt_full_iiv",
    "tier4_2cmt_mammillary",
    "tier5_3cmt_mammillary",
    "simple_population",
    "mixed_domain_chart",
]
FISHER_GROUP = ("rtr", "rbfgs", "natural-gradient", "fisher")
LINE_SEARCH = ("rbfgs", "natural-gradient", "fisher")


def grid_cell(report, fixture, key, bold=True, iterations=False):
    run = report["optimizer_grid"][fixture][key]
    if "error" in run:
        return "refused"
    text = num(run["objective"])
    text = f"**{text}**" if run["converged"] and bold else text
    if iterations:
        text += f" ({run['iterations']})"
    if run["accepted_steps"] == 0:
        text += " ‡"
    return text


def auto_equals_conditional(report, fixtures, optimizers=FISHER_GROUP):
    for fixture in fixtures:
        grid = report["optimizer_grid"][fixture]
        for optimizer in optimizers:
            auto, cond = grid.get(f"{optimizer}/auto"), grid.get(f"{optimizer}/conditional-gauss-newton")
            if auto is None or cond is None:
                continue
            require(
                auto["objective"] == cond["objective"] and auto["iterations"] == cond["iterations"],
                f"{fixture}/{optimizer}: Auto no longer reproduces the conditional Gauss-Newton fit",
            )


def metric_degeneracy_blocks(layer):
    reports = layer / "metric_degeneracy" / "reports"
    old = load(reports / "transform_metric_degeneracy_spike_6264ff64.json")
    cur = load(reports / "transform_metric_degeneracy_spike_issue278.json")
    decrease = load(reports / "sufficient_decrease_grid.json")

    # ---------------------------------------------------------------- 3.1
    metrics = old["start_point_metrics"]
    floor = old["auto_pivot_floor"]
    rank_rows = []
    for fixture, kind in DECLARED:
        eta0, cond = metrics[fixture]["eta_zero_expected_fim"], metrics[fixture]["conditional_gauss_newton_at_modes"]
        require(eta0["min_correlation_pivot"] == 0 and eta0["auto_would_switch"], f"{kind}: the eta=0 block is no longer singular")
        require(not cond["auto_would_switch"], f"{kind}: conditional Gauss-Newton is no longer full rank")
        zero_diagonal = any(d == 0 for d in eta0["diagonal"])
        mark = " †" if kind == "heavy_tail_t_dist" else ""
        rank_rows.append(
            [
                f"`declared_{kind}`",
                f"**0**{' (zero diagonal)' if zero_diagonal else ''} / {num(eta0['natural_gradient_shape_share'])}",
                f"{pivot(cond['min_correlation_pivot'])} / {num(cond['natural_gradient_shape_share'])}{mark}",
            ]
        )

    def pivot_span(group, key):
        values = [metrics[f][key]["min_correlation_pivot"] for f in group]
        return values

    identity_eta0 = pivot_span(IDENTITY, "eta_zero_expected_fim")
    identity_cond = pivot_span(IDENTITY, "conditional_gauss_newton_at_modes")
    regression_eta0 = pivot_span(REGRESSION, "eta_zero_expected_fim")
    regression_cond = pivot_span(REGRESSION, "conditional_gauss_newton_at_modes")
    smallest = REGRESSION[regression_eta0.index(min(regression_eta0))]
    require(smallest == "tier5_3cmt_mammillary", "the smallest regression pivot is no longer tier 5's")
    for fixture in IDENTITY + REGRESSION:
        for key in ("eta_zero_expected_fim", "conditional_gauss_newton_at_modes"):
            require(not metrics[fixture][key]["auto_would_switch"], f"Auto would switch on {fixture}")
    rank_rows.append(
        [
            f"{len(IDENTITY)} identity controls",
            span(identity_eta0, pivot),
            span(identity_cond, lambda v: pivot(v)).replace("-", "–"),
        ]
    )
    rank_rows.append(
        [
            "regression: `optimizer_scaling` tiers 1–5, `simple_population`, `mixed_domain_chart`",
            f"{pivot(min(regression_eta0))} (tier 5) – {pivot(max(regression_eta0))}",
            f"{pivot(min(regression_cond))} – {pivot(max(regression_cond))}",
        ]
    )
    rank_table = table(
        ["fixture", "eta=0 FIM: min pivot / shape share", "conditional GN at modes: min pivot / shape share"],
        ["---", "---", "---"],
        rank_rows,
    )
    rank_prose = (
        f"The smallest regression-set pivot (tier 5's 3-compartment mammillary block, `{sci(min(regression_eta0))}`) sits "
        f"{orders(min(regression_eta0) / floor)} orders of magnitude above `Auto`'s floor (`{floor:g}`), and `Auto` does not switch on any "
        f"identity control or regression fixture."
    )

    # ---------------------------------------------------------------- 3.2
    keys = [
        ("`rtr` / eta-zero (default)", "rtr/eta-zero", False),
        ("`rtr` fallback fraction, default", "fallback", False),
        ("`rbfgs` / eta-zero", "rbfgs/eta-zero", False),
        ("`natural-gradient` / eta-zero", "natural-gradient/eta-zero", False),
        ("`fisher` / eta-zero", "fisher/eta-zero", False),
        ("`bfgs`", "bfgs/no-fixed-block", False),
        ("`lbfgs`", "lbfgs/no-fixed-block", False),
        ("`euclidean`", "euclidean/no-fixed-block", False),
        ("`joint-simultaneous`", "joint-simultaneous/no-fixed-block", False),
        ("**`rtr` / conditional GN**", "rtr/conditional-gauss-newton", False),
        ("**`rbfgs` / conditional GN**", "rbfgs/conditional-gauss-newton", False),
        ("`natural-gradient` / conditional GN", "natural-gradient/conditional-gauss-newton", False),
        ("`fisher` / conditional GN", "fisher/conditional-gauss-newton", False),
    ]
    grid_rows = []
    for label, key, _ in keys:
        if key == "fallback":
            grid_rows.append([label] + [num(old["optimizer_grid"][f]["rtr/eta-zero"]["curvature_fallback_fraction"]) for f, _ in DECLARED])
        else:
            grid_rows.append([label] + [grid_cell(old, f, key) for f, _ in DECLARED])
    grid_table = table(
        ["optimizer / fixed block"] + [f"`{kind}`" for _, kind in DECLARED], ["---"] * (len(DECLARED) + 1), grid_rows
    )
    auto_equals_conditional(old, [f for f, _ in DECLARED])
    starts = {}
    for fixture, kind in DECLARED:
        for key in ("rbfgs/eta-zero", "natural-gradient/eta-zero", "fisher/eta-zero"):
            run = old["optimizer_grid"][fixture][key]
            if run["accepted_steps"] == 0:
                starts[kind] = run["objective"]
                break
    start_text = ", ".join(f"{kind} `{num(v)}`" for kind, v in starts.items())
    grid_lead = (
        f"Objectives (lower is better) from the identical perturbed start; **bold** = converged. Start objectives "
        f"(the ‡ cells' value, available where an optimizer took no step): {start_text}."
    )
    zero_step = {
        optimizer: sorted(
            kind for fixture, kind in DECLARED if old["optimizer_grid"][fixture][f"{optimizer}/eta-zero"]["accepted_steps"] == 0
        )
        for optimizer in LINE_SEARCH
    }
    require(
        zero_step["rbfgs"] == sorted(["tukey_g_h", "heavy_tail", "heavy_tail_t_dist"])
        and zero_step["natural-gradient"] == sorted(["tukey_g_h", "heavy_tail", "heavy_tail_t_dist", "box_cox"])
        and zero_step["fisher"] == zero_step["natural-gradient"],
        "the set of fits that take no accepted step under the eta=0 block changed",
    )
    rtr_eta0 = old["optimizer_grid"][SHASH]["rtr/eta-zero"]

    four = [SHASH, TUKEY, T_DIST, BOX_COX]
    rtr_cond = [old["optimizer_grid"][f]["rtr/conditional-gauss-newton"] for f in four]
    lbfgs = [old["optimizer_grid"][f]["lbfgs/no-fixed-block"] for f in four]
    rbfgs_cond = [old["optimizer_grid"][f]["rbfgs/conditional-gauss-newton"] for f in four]
    require(all(r["converged"] for r in rtr_cond) and all(r["converged"] for r in rbfgs_cond), "a conditional GN fit no longer converges")
    gap = max(abs(a["objective"] - b["objective"]) for a, b in zip(rtr_cond, lbfgs))
    seconds = lambda runs: span([r["wall_seconds"] for r in runs], lambda v: f"{v:.0f}")  # noqa: E731
    params = old["optimizer_grid"][SHASH]["rtr/conditional-gauss-newton"]["parameters"]
    shash_runs = [old["optimizer_grid"][SHASH][k] for k in ("rtr/conditional-gauss-newton", "rbfgs/conditional-gauss-newton", "lbfgs/no-fixed-block")]
    require(max(r["objective"] for r in shash_runs) - min(r["objective"] for r in shash_runs) < 1e-5, "shash's three best fits no longer agree")
    lbfgs_shash = old["optimizer_grid"][SHASH]["lbfgs/no-fixed-block"]
    ngc = old["optimizer_grid"]
    for fixture, _ in DECLARED:
        for optimizer in ("natural-gradient", "fisher"):
            require(not ngc[fixture][f"{optimizer}/conditional-gauss-newton"]["converged"], f"{optimizer} + conditional GN now converges")
    require(not old["optimizer_grid"][BOX_COX]["natural-gradient/eta-zero"]["converged"], "unexpected convergence")
    require(old["optimizer_grid"][BOX_COX]["rbfgs/eta-zero"]["converged"], "rbfgs/eta-zero no longer converges on box_cox")
    require(
        not any(old["optimizer_grid"][f]["rbfgs/eta-zero"]["converged"] for f in (SHASH, TUKEY, HEAVY_TAIL, T_DIST)),
        "rbfgs/eta-zero now converges where the page says it does not",
    )
    grid_bullets = (
        f"- **The Fisher-metric group fails on these models under the default block**, and the failure is worse than #190 recorded: "
        f"`rbfgs`/`natural-gradient`/`fisher` take *zero* accepted steps on `tukey_g_h`, `heavy_tail`, and `heavy_tail_t_dist` "
        f"(and `natural-gradient`/`fisher` on `box_cox` too) — a ~`1e6` shape-dominated direction fails every backtracking trial.\n"
        f"- **`rtr` + conditional GN reaches the best Euclidean objective to ~{sci(gap, 0)} at the same parameter values, converged, on "
        f"shash/tukey_g_h/heavy_tail_t_dist/box_cox** — in {span([r['iterations'] for r in rtr_cond], str)} iterations "
        f"({seconds(rtr_cond)} s) against `lbfgs`'s {span([r['iterations'] for r in lbfgs], str)} ({seconds(lbfgs)} s). "
        f"`rbfgs` + conditional GN does the same in {span([r['iterations'] for r in rbfgs_cond], str)}.\n"
        f"- **The shash \"ridge\" reading in #190 was the optimizer, not the likelihood**: `rtr`'s `{num(rtr_eta0['objective'])}` vs "
        f"`lbfgs`'s `{num(lbfgs_shash['objective'])}` was `rtr` stalling ({rtr_eta0['accepted_steps']} of {rtr_eta0['iterations']} steps accepted, "
        f"trust region collapsing); with an informative metric `rtr`, `rbfgs`, and `lbfgs` all reach `{num(lbfgs_shash['objective'])}` at the same "
        f"`CL = {params['CL']:.3f}, epsilon = {params['ETA_CL_EPSILON']:.3f}, delta = {params['ETA_CL_DELTA']:.3f}`. "
        f"(`CL`'s own truth-recovery error in `../README.md` §3.2 is a separate question about the *data*, unaffected by this.)\n"
        f"- **Exception 1 — shash does not trip the fallback** (fraction `{num(rtr_eta0['curvature_fallback_fraction'])}`, contrary to #190's "
        f"\"fallback throughout\" for every kind): `shash`'s eta=0 block is rank-deficient through *collinearity*, not a zero diagonal, so "
        f"`assemble_metric`'s relative ridge (`1e-6·|G_ii|`) leaves the null direction far above `1e-6` and `χ` stays below the `1e6` ceiling. "
        f"`rtr` still stalls, through ordinary trust-region collapse on a badly shaped ball.\n"
        f"- **Exception 2 — `rbfgs` with the default block converges on `box_cox`**: its secant update learns the missing curvature from the "
        f"gradient differences. It does not do so on the other four.\n"
        f"- `natural-gradient`/`fisher` improve dramatically with conditional GN but remain first-order line-search methods that do not converge "
        f"in {old['max_iterations']} iterations; `natural-gradient` + conditional GN drove `heavy_tail_t_dist`'s real-domain `df` to "
        f"`{sci(ngc[T_DIST]['natural-gradient/conditional-gauss-newton']['parameters']['ETA_CL_DF'])}` (RQ4)."
    )
    require(rtr_eta0["curvature_fallback_fraction"] == 0, "shash now trips the curvature fallback")

    # ---------------------------------------------------------------- 3.3 - 3.5
    joint_tukey = old["optimizer_grid"][TUKEY]["joint-simultaneous/no-fixed-block"]
    require(old["optimizer_grid"][BOX_COX]["joint-simultaneous/no-fixed-block"]["converged"], "joint-simultaneous no longer converges on box_cox")
    require(not any(old["optimizer_grid"][f]["joint-simultaneous/no-fixed-block"]["converged"] for f in (SHASH, TUKEY, HEAVY_TAIL, T_DIST)), "joint-simultaneous now converges")
    joint = (
        f"On the other four it stops early or runs out its budget: on `tukey_g_h` only {joint_tukey['accepted_steps']} of "
        f"{joint_tukey['iterations']} iterations are accepted, with {joint_tukey['failed_subjects']} of 150 subjects' conditional modes "
        f"unconverged at its final point. The kurtosis-only identity model's cold start already has "
        f"{metrics['shash_kurtosis_only.identity']['start_failed_subjects']} failed or unconverged mode searches."
    )
    heavy_start = metrics[HEAVY_TAIL]
    heavy_cond = old["optimizer_grid"][HEAVY_TAIL]["rtr/conditional-gauss-newton"]
    heavy_lbfgs = old["optimizer_grid"][HEAVY_TAIL]["lbfgs/no-fixed-block"]
    require(heavy_cond["objective"] < min(old["optimizer_grid"][HEAVY_TAIL][k]["objective"] for k in ("lbfgs/no-fixed-block", "bfgs/no-fixed-block", "euclidean/no-fixed-block")), "rtr + conditional GN is no longer the best heavy_tail fit")
    require(not heavy_cond["converged"], "the heavy_tail rtr fit now converges")
    heavy = (
        f"At `heavy_tail`'s start (`nu = 0.3`) a cold population evaluation has {heavy_start['start_failed_subjects']} of 150 subjects failed or "
        f"unconverged. With conditional GN, `rtr` reaches `{num(heavy_cond['objective'])}` — *better* than every Euclidean optimizer "
        f"(`lbfgs` `{num(heavy_lbfgs['objective'])}`) — but still does not converge in {old['max_iterations']} iterations "
        f"({heavy_cond['accepted_steps']} of {heavy_cond['iterations']} steps accepted). The metric fix removes the "
        f"`{num(old['optimizer_grid'][HEAVY_TAIL]['rtr/eta-zero']['objective'])}` pathology; the non-C² inner problem "
        f"(`z·|z|^nu` has unbounded second derivative at `z = 0` for `0 < nu < 1`) remains."
    )
    invariance = old["auto_bitwise_invariance"]
    for name, item in invariance.items():
        require(
            item["objectives_bitwise_equal"] and item["models_equal"] and item["traces_equal"] and not item["auto_switched"],
            f"{name}: Auto is no longer bitwise identical to the default",
        )
    for fixture in IDENTITY:
        grid = old["optimizer_grid"][fixture]
        require(grid["rtr/eta-zero"]["objective"] == grid["rtr/auto"]["objective"], f"{fixture}: Auto and eta-zero rtr differ")
    bitwise = (
        f"`rtr` default vs `rtr` + `Auto` on `tier1_1cmt_add`, `simple_population`, and `mixed_domain_chart`: identical objectives (to the bit), "
        f"models, and iteration traces, no switch. The three identity-control `rtr` fits in §3.2 are likewise identical."
    )
    tukey_h = [
        run["parameters"]["ETA_CL_H"]
        for run in old["optimizer_grid"][TUKEY].values()
        if "ETA_CL_H" in run["parameters"] and run["parameters"]["ETA_CL_H"] < 0
    ]
    require(tukey_h, "tukey_g_h's h no longer goes negative in the recorded grid")
    rq4 = (
        f"- **RQ4 — shape-parameter domains: resolved (2026-09-18).** This spike's fixtures declared `nu`\n"
        f"  and `h` `real` and `df` `positive`. `df` reached "
        f"`{num(old['optimizer_grid'][T_DIST]['rtr/eta-zero']['parameters']['ETA_CL_DF'])}` (default-metric `rtr`, just above the\n"
        f"  Cornish-Fisher polynomial's monotonicity threshold `df = 1/4`) and "
        f"`{sci(old['optimizer_grid'][T_DIST]['natural-gradient/conditional-gauss-newton']['parameters']['ETA_CL_DF'])}`\n"
        f"  (`natural-gradient` + conditional GN), and `tukey_g_h`'s `h` went negative "
        f"(`{num(min(tukey_h))}`, non-monotone for\n"
        f"  any `h < 0`). `compile()` now requires every shape parameter's domain to lie inside the set on\n"
        f"  which its transform is monotone in `z`: `h >= 0`, `df > 1/4` (and `nu > -1`, moot since RQ3 removed `heavy_tail`). "
        f"Two new grammar\n"
        f"  pieces support this. `greater_than {{lower}}` is a shifted-log domain. Structural `nonnegative`\n"
        f"  is now allowed, on a square chart, so the legitimate `h = 0` sits at a finite coordinate. "
        f"See `../README.md` §3.2 and\n"
        f"  `docs/model-ir.md`. `df -> inf` is the Gaussian limit and stays reachable; it is an\n"
        f"  identifiability boundary, not a validity violation. This report is left as recorded, with the\n"
        f"  old domains."
    )

    # ---------------------------------------------------------------- 6
    cur_metrics = cur["start_point_metrics"]
    kinds_cur = [(SHASH, "shash"), (TUKEY, "tukey_g_h"), (T_DIST, "heavy_tail_t_dist"), (BOX_COX, "box_cox")]
    for fixture, kind in kinds_cur:
        eta0 = cur_metrics[fixture]["eta_zero_expected_fim"]
        require(eta0["min_correlation_pivot"] == 0 and eta0["auto_would_switch"], f"{kind}: the eta=0 block is no longer singular on the current tree")
    for fixture in IDENTITY + REGRESSION:
        require(
            not cur_metrics[fixture]["eta_zero_expected_fim"]["auto_would_switch"]
            and not cur_metrics[fixture]["conditional_gauss_newton_at_modes"]["auto_would_switch"],
            f"Auto would switch on {fixture} on the current tree",
        )
    cond_pivots = {kind: cur_metrics[f]["conditional_gauss_newton_at_modes"]["min_correlation_pivot"] for f, kind in kinds_cur}
    cur_identity = [cur_metrics[f]["eta_zero_expected_fim"]["min_correlation_pivot"] for f in IDENTITY]
    cur_regression = [cur_metrics[f]["eta_zero_expected_fim"]["min_correlation_pivot"] for f in REGRESSION]
    current_rank = (
        f"Unchanged in kind: the eta=0 block's smallest correlation pivot is `0` for all {len(kinds_cur)} declared kinds and `Auto` switches "
        f"on each; conditional Gauss-Newton at the modes has pivots `{sci(cond_pivots['shash'])}` (`shash`), `{sci(cond_pivots['tukey_g_h'])}` "
        f"(`tukey_g_h`), `{sci(cond_pivots['heavy_tail_t_dist'])}` (`heavy_tail_t_dist`) and `{sci(cond_pivots['box_cox'])}` (`box_cox`). "
        f"The identity controls (`{span(cur_identity, pivot)}`) and the regression set (`{sci(min(cur_regression))}` for tier 5, up to "
        f"`{pivot(max(cur_regression))}`) do not switch."
    )

    refused = [
        (f, kind, o)
        for f, kind in kinds_cur
        for o in LINE_SEARCH + ("rtr",)
        if "error" in cur["optimizer_grid"][f][f"{o}/eta-zero"]
    ]
    refused_kinds = sorted({kind for _, kind, _ in refused})
    require(refused_kinds == ["box_cox", "tukey_g_h"] and len(refused) == 8, "the set of refused eta-zero fits changed")
    require(
        all("carries no information on" in cur["optimizer_grid"][f][f"{o}/eta-zero"]["error"] for f, _, o in refused),
        "a refusal no longer names the blind coordinate",
    )
    cur_keys = [
        ("`rtr` / eta-zero", "rtr/eta-zero"),
        ("`rtr` fallback fraction, eta-zero", "fallback"),
        ("`rbfgs` / eta-zero", "rbfgs/eta-zero"),
        ("`natural-gradient` / eta-zero", "natural-gradient/eta-zero"),
        ("`fisher` / eta-zero", "fisher/eta-zero"),
        ("`bfgs`", "bfgs/no-fixed-block"),
        ("`lbfgs`", "lbfgs/no-fixed-block"),
        ("`euclidean`", "euclidean/no-fixed-block"),
        ("`joint-simultaneous`", "joint-simultaneous/no-fixed-block"),
        ("**`rtr` / conditional GN**", "rtr/conditional-gauss-newton"),
        ("`rbfgs` / conditional GN", "rbfgs/conditional-gauss-newton"),
        ("`natural-gradient` / conditional GN", "natural-gradient/conditional-gauss-newton"),
        ("`fisher` / conditional GN", "fisher/conditional-gauss-newton"),
    ]
    cur_rows = []
    for label, key in cur_keys:
        if key == "fallback":
            row = []
            for f, _ in kinds_cur:
                run = cur["optimizer_grid"][f]["rtr/eta-zero"]
                row.append("refused" if "error" in run else num(run["curvature_fallback_fraction"]))
            cur_rows.append([label] + row)
        else:
            cur_rows.append([label] + [grid_cell(cur, f, key, iterations=True) for f, _ in kinds_cur])
    cur_table = table(
        ["optimizer / fixed block"] + [f"`{kind}`" for _, kind in kinds_cur], ["---"] * (len(kinds_cur) + 1), cur_rows
    )
    auto_equals_conditional(cur, [f for f, _ in kinds_cur])
    control_rows = []
    for fixture in ("shash_kurtosis_only.identity", "shash_skew_and_kurtosis.identity", "shash_skew_only.identity"):
        grid = cur["optimizer_grid"][fixture]
        eta0, auto = grid["rtr/eta-zero"], grid["rtr/auto"]
        require(eta0["objective"] == auto["objective"] and eta0["iterations"] == auto["iterations"], f"{fixture}: rtr under eta-zero and Auto differ")
        control_rows.append(f"`{num(eta0['objective'])}` in {eta0['iterations']} iterations")
    for name, item in cur["auto_bitwise_invariance"].items():
        require(
            item["objectives_bitwise_equal"] and item["models_equal"] and item["traces_equal"] and not item["auto_switched"],
            f"{name}: Auto is no longer bitwise identical on the current tree",
        )
    cur_after = (
        f"`Auto` reproduces the `conditional GN` row for every optimizer and fixture, objective and iteration count, as it did when recorded. "
        f"On the three identity controls `rtr` under `eta-zero` and under `Auto` are the same fit ({', '.join(control_rows)}), and on "
        f"`tier1_1cmt_add`, `simple_population` and `mixed_domain_chart` they agree bit for bit in objective, model and trace, with no switch."
    )

    cg = cur["optimizer_grid"]
    rtr_auto = [cg[f]["rtr/auto"] for f, _ in kinds_cur]
    best_other = [
        min(cg[f][k]["objective"] for k in ("bfgs/no-fixed-block", "lbfgs/no-fixed-block", "euclidean/no-fixed-block") if k in cg[f])
        for f, _ in kinds_cur
    ]
    require(all(r["converged"] for r in rtr_auto), "the default no longer converges on all four kinds")
    require(all(r["objective"] <= best + 1e-5 for r, best in zip(rtr_auto, best_other)), "the default no longer reaches the best objective")
    require(all(cg[f]["rbfgs/auto"]["converged"] for f, _ in kinds_cur), "rbfgs with an informative metric no longer converges on all four")
    shash_eta0 = {o: cg[SHASH][f"{o}/eta-zero"] for o in ("rtr", "rbfgs")}
    require(all(abs(r["objective"] - old["optimizer_grid"][SHASH]["lbfgs/no-fixed-block"]["objective"]) < 1e-4 for r in shash_eta0.values()), "shash eta-zero no longer reaches the optimum")
    require(shash_eta0["rtr"]["converged"] and not shash_eta0["rbfgs"]["converged"], "shash eta-zero convergence flags changed")
    nat_t = cg[T_DIST]["natural-gradient/auto"]
    require(
        all(not cg[f][f"{o}/auto"]["converged"] for f, _ in kinds_cur for o in ("natural-gradient", "fisher")),
        "natural-gradient or fisher now converges",
    )
    require(abs(nat_t["parameters"]["ETA_CL_DF"] - 0.25) < 1e-6, "natural-gradient's df is no longer on its bound")
    cur_bullets = (
        f"- **The decision of §5 stands on the current tree.** The default (`rtr` with `Auto`) converges on all four kinds in "
        f"{span([r['iterations'] for r in rtr_auto], str).replace('-', ' to ')} iterations, at the best objective any optimizer reaches, and "
        f"`rbfgs` with an informative metric converges on all four as well.\n"
        f"- **`shash` under `eta-zero` now runs to the optimum** for `rtr` and `rbfgs` (`{num(shash_eta0['rtr']['objective'])}`, where the "
        f"record has `rtr` stalled at `{num(rtr_eta0['objective'])}`); `rbfgs` gets there in {shash_eta0['rbfgs']['iterations']} iterations "
        f"and its line search then finds no further step, so it does not report convergence. Its block is collinear, not zero, so it was never "
        f"the fallback storm; which of the changes since the record did this was not isolated.\n"
        f"- `natural-gradient` and `fisher` remain first-order line-search methods that do not converge in {cur['max_iterations']} iterations "
        f"on any kind, at about the objectives the record has. On `heavy_tail_t_dist` `natural-gradient` stops after {nat_t['iterations']} "
        f"iterations at `{num(nat_t['objective'])}` with `df` on its bound of `1/4`; it stopped on that bound before issue #278 as well "
        f"(History)."
    )

    # ---------------------------------------------------------------- 6.4
    rows_by = {(r["kind"], r["optimizer"], r["armijo_c1"]): r for r in decrease["rows"]}
    c1s = [1e-4, 1e-3, 1e-2, 0.1]
    require(decrease["fixed_effect_metric"] == "auto", "the sufficient-decrease grid is no longer under Auto")
    for optimizer in ("rbfgs", "fisher", "natural-gradient", "bfgs", "lbfgs", "euclidean"):
        pass
    old_rbfgs, old_fisher = (old["optimizer_grid"][T_DIST][f"{o}/conditional-gauss-newton"] for o in ("rbfgs", "fisher"))
    new_rbfgs, new_fisher = (rows_by[("heavy_tail_t_dist", o, 1e-4)] for o in ("rbfgs", "fisher"))
    default_rbfgs = rows_by[("heavy_tail_t_dist", "rbfgs", 1e-2)]
    require(abs(default_rbfgs["objective"] - cg[T_DIST]["rbfgs/auto"]["objective"]) < 1e-6, "the grid's default row disagrees with the current-tree grid")
    decrease_lead = (
        f"The `heavy_tail_t_dist` column above is with the default Armijo constant at `1e-2`. With the textbook `1e-4` that every line-search "
        f"optimizer ran until this issue, the same grid has `rbfgs` / conditional GN stopped after {new_rbfgs['iterations']} iterations at "
        f"`{num(new_rbfgs['objective'])}` and `fisher` / conditional GN after {new_fisher['iterations']} at `{num(new_fisher['objective'])}`, where "
        f"the record (with `df` on a plain log chart) has them at `{num(old_rbfgs['objective'])}` and `{num(old_fisher['objective'])}`."
    )
    decrease_rows = []
    for optimizer in ("rbfgs", "fisher", "natural-gradient", "bfgs", "lbfgs", "euclidean"):
        decrease_rows.append(
            [f"`{optimizer}`"]
            + [
                f"{'*' if rows_by[('heavy_tail_t_dist', optimizer, c)]['converged'] else ''}{num(rows_by[('heavy_tail_t_dist', optimizer, c)]['objective'])} "
                f"({rows_by[('heavy_tail_t_dist', optimizer, c)]['iterations']})"
                for c in c1s
            ]
        )
    decrease_table = table(
        ["`heavy_tail_t_dist`", "`1e-4`", "`1e-3`", "`1e-2` (default)", "`0.1`"], ["---"] * 5, decrease_rows
    )

    def classify(kind, optimizer, a, b):
        x, y = rows_by[(kind, optimizer, a)], rows_by[(kind, optimizer, b)]
        if x["converged"] != y["converged"] or x["iterations"] != y["iterations"] or abs(x["objective"] - y["objective"]) > 0.5:
            return "material"
        return "digits" if abs(x["objective"] - y["objective"]) > 5e-3 else None

    others = ("shash", "tukey_g_h", "box_cox")
    optimizers = ("bfgs", "lbfgs", "rbfgs", "fisher", "natural-gradient", "euclidean")

    def changed(a, b):
        return {
            (kind, o): classify(kind, o, a, b) for kind in others for o in optimizers if classify(kind, o, a, b)
        }

    c3 = changed(1e-4, 1e-3)
    c2 = changed(1e-4, 1e-2)
    c1 = changed(1e-2, 0.1)
    require(c3 == {("box_cox", "euclidean"): "digits"}, "1e-3 now changes something else on the other three fixtures")
    require(
        {k for k, v in c2.items() if v == "material"} == {("tukey_g_h", "bfgs")}
        and {k[1] for k, v in c2.items() if v == "digits"} <= {"euclidean", "natural-gradient"},
        "1e-2 now changes something else on the other three fixtures",
    )
    bfgs_t = (rows_by[("tukey_g_h", "bfgs", 1e-4)], rows_by[("tukey_g_h", "bfgs", 1e-2)], rows_by[("tukey_g_h", "bfgs", 0.1)])
    require(bfgs_t[0]["converged"] and bfgs_t[1]["converged"] and not bfgs_t[2]["converged"], "bfgs on tukey_g_h changed its convergence pattern")
    lost = lambda kind, o: rows_by[(kind, o, 1e-2)]["converged"] and not rows_by[(kind, o, 0.1)]["converged"]  # noqa: E731
    require(lost("shash", "bfgs") and lost("tukey_g_h", "lbfgs"), "the quasi-Newton optimizers no longer lose convergence at 0.1")
    capped = rows_by[("heavy_tail_t_dist", "lbfgs", 0.1)]
    require(capped["iterations"] == decrease["max_iterations"] and rows_by[("heavy_tail_t_dist", "lbfgs", 1e-2)]["iterations"] < decrease["max_iterations"], "lbfgs on heavy_tail_t_dist no longer hits the cap at 0.1")
    decrease_others = (
        f"On the other three fixtures `1e-3` changes only the Euclidean descent on `box_cox`, in its last digits, and `1e-2` changes only "
        f"`bfgs` on `tukey_g_h` ({bfgs_t[1]['iterations']} iterations for {bfgs_t[0]['iterations']}, the same optimum) and the first-order "
        f"descents (`natural-gradient`, `euclidean`) in their last digits. `0.1` is too strict for the quasi-Newton optimizers: `bfgs` on "
        f"`tukey_g_h` stops after {bfgs_t[2]['iterations']} iterations at `{num(bfgs_t[2]['objective'])}` where it converged at "
        f"`{num(bfgs_t[0]['objective'])}`, `bfgs` loses its convergence flag on `shash`, and `lbfgs` loses it on `tukey_g_h` and reaches the "
        f"{decrease['max_iterations']}-iteration cap on `heavy_tail_t_dist`."
    )
    return {
        "rank-table": rank_table,
        "rank-prose": rank_prose,
        "grid-lead": grid_lead,
        "grid-table": grid_table,
        "grid-bullets": grid_bullets,
        "joint": joint,
        "heavy": heavy,
        "bitwise": bitwise,
        "rq4": rq4,
        "current-rank": current_rank,
        "current-table": cur_table,
        "current-after": cur_after,
        "current-bullets": cur_bullets,
        "decrease-lead": decrease_lead,
        "decrease-table": decrease_table,
        "decrease-others": decrease_others,
    }


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "random_effect_transforms"
    pages = [
        (layer / "README.md", top_blocks),
        (layer / "kappa" / "README.md", kappa_blocks),
        (layer / "heavy_tail_inner" / "README.md", heavy_tail_inner_blocks),
        (layer / "metric_degeneracy" / "README.md", metric_degeneracy_blocks),
    ]
    for path, blocks in pages:
        render(path, blocks(layer), args.check, COMMAND)


if __name__ == "__main__":
    main()
