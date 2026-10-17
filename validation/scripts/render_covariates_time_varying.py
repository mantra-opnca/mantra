#!/usr/bin/env python3
"""Render the time-varying covariate study's numbers into
`validation/covariates_time_varying/README.md` from its committed reports and truth fixtures
(issue #174): the Stage 2 oracle and recovery, the Stage 3 imputation oracle and recovery, and the
Stage 4 `generic_ode` evaluation and recovery. The directions the prose states (which fit is
lower, which way the naive variance moves, which imputation fits best) are asserted here, so a
rerun that reverses one fails instead of rendering under contradicting prose. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_covariates_time_varying.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_covariates_time_varying.py ."


def require(condition, claim):
    if not condition:
        raise SystemExit(f"validation/covariates_time_varying/README.md states {claim}, which its reports no longer support")


def parameters(model):
    return {p["id"]: p["value"] for p in model["parameters"]}


def omega(model):
    return model["random_effects"][0]["covariance"][0][0]


def curve(points):
    return {p["time"]: p["value"] for p in points}


def max_relative(curve_a, oracle):
    return max(abs(curve_a[t] - oracle[t]) / abs(oracle[t]) for t in oracle)


def quantile(summary, probability):
    return next(q["value"] for q in summary["quantiles"] if q["probability"] == probability)


def plain(value):
    text = f"{value:g}"
    return text if "." in text or "e" in text else f"{text}.0"


def hours(value):
    return f"{plain(value)}h"


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "covariates_time_varying"

    def load(name):
        return json.loads((layer / name).read_text())

    blocks = {}

    # A. Oracle check.
    oracle = load("reports/oracle_check.json")
    blocks["oracle-design"] = (
        f"`generate_fixture.py` simulates one subject (IV bolus, dose {oracle['dose']:g}) whose weight changes once, from "
        f"{oracle['wt1']:g} kg to {oracle['wt2']:.1f} kg, at `t_break = {hours(oracle['t_break'])}`, through **three** structural "
        "kernels expressing the\n"
        "identical `CL_i(WT)` scaling: `one_compartment_linear`, `mammillary_linear` (with an\n"
        "astronomically small second peripheral compartment — `mammillary_linear` rejects a model with\n"
        "none — numerically indistinguishable from the pure one-compartment case), and `generic_ode`\n"
        "(`dCentral/dt = -(CL_i/V_i) * Central`, solved by diffsol). All three are checked against the\n"
        "same hand-derived piecewise closed form the spike used\n"
        "(`y(t) = dose/V * exp(-(CL(WT)/V) * t)` before `t_break`, re-seeded with `CL(WT2)` after)."
    )
    labels = {
        "one_compartment_linear": "`one_compartment_linear`",
        "mammillary_linear": "`mammillary_linear` (negligible second peripheral)",
        "generic_ode": "`generic_ode` (affine in its state: matrix-exponential backend, issue #139)",
    }
    blocks["oracle"] = table(
        ["Kernel", "Max relative error vs. closed-form oracle"],
        ["---", "---:"],
        [[label, f"{oracle['max_relative_error'][kernel]:.1e}"] for kernel, label in labels.items()],
    )
    step_oracle = curve(oracle["oracle_curve"])
    naive = curve(oracle["naive_curve"])
    end = max(step_oracle)
    naive_end = abs(naive[end] - step_oracle[end]) / step_oracle[end]
    require(oracle["naive_min_relative_error_vs_oracle"] == 0.0, "the naive curve is exact before t_break")
    blocks["naive-error"] = (
        "A fourth run repeats the exact same scenario but with the event document declaring `WT` as a\n"
        "**time-invariant** covariate holding only the baseline value (70 kg) — the naive mistake of\n"
        "capturing a covariate's baseline and never updating it. Panel A2 below shows that this naive\n"
        "curve is *exact* before `t_break` (nothing has changed yet) and diverges afterward, reaching a\n"
        f"**{100 * naive_end:.1f}% relative error by t={end:g}h** — a real, structural error, not noise, and a negative control in\n"
        "the same spirit as the spike's own \"monolithic-wrong\" check, now exercised through the production\n"
        "compile → bind → simulate path instead of a hand-rolled example binary."
    )
    blocks["naive-error-results"] = (
        "- **A / A2**: the segmented (series-declared) trajectory matches the closed-form oracle to\n"
        "  floating-point precision throughout; the naive (baseline-only) trajectory is exact before the\n"
        f"  breakpoint and grows to a {100 * naive_end:.0f}% error by the end of the window."
    )

    # B/C/D. Recovery.
    truth = load("fixtures/truth.model.json")["scientific_model"]
    aware = load("reports/fit_series_aware.json")
    baseline = load("reports/fit_naive_baseline.json")
    require(aware["converged"] and baseline["converged"], "both recovery fits converged")
    t, a, b = parameters(truth), parameters(aware["model"]), parameters(baseline["model"])
    allo = next(s for s in aware["uncertainty"]["parameter_summaries"] if s["descriptor"]["parameter"] == "THETA_ALLO")
    low, high = quantile(allo["natural"], 0.025), quantile(allo["natural"], 0.975)
    require(low <= t["THETA_ALLO"] <= high, "the series-aware 95% CI contains the truth")
    rows = [["objective (final NLL)", "—", f"**{aware['objective']:.6f}**", f"{baseline['objective']:.6f}"]]
    for name in ["CL", "V", "THETA_ALLO", "SIGMA_ADD", "SIGMA_PROP"]:
        if name == "THETA_ALLO":
            rows.append(
                [f"`{name}`", plain(t[name]), f"**{a[name]:.6f}** (95% CI [{low:.3f}, {high:.3f}])", f"{b[name]:.6f} *(point only)*"]
            )
        else:
            rows.append([f"`{name}`", plain(t[name]), f"{a[name]:.6f}", f"{b[name]:.6f}"])
    rows.append(["ω(ETA_CL)", plain(omega(truth)), f"{omega(aware['model']):.6f}", f"{omega(baseline['model']):.6f}"])
    blocks["recovery"] = table(
        ["Quantity", "truth", "series-aware fit", "naive baseline-only fit"], ["---", "---:", "---:", "---:"], rows
    )
    require(aware["objective"] < baseline["objective"], "the series-aware objective is lower")
    require(b["THETA_ALLO"] < t["THETA_ALLO"], "the naive THETA_ALLO is biased toward zero")
    require(omega(baseline["model"]) < omega(truth), "the naive omega(ETA_CL) is deflated")
    blocks["recovery-reading"] = (
        "The series-aware fit recovers `THETA_ALLO` within its own sampling uncertainty (95% CI comfortably\n"
        f"contains {t['THETA_ALLO']:g}) and its objective is measurably better — "
        f"**{100 * (baseline['objective'] - aware['objective']) / baseline['objective']:.0f}% lower NLL** on the identical\n"
        "data — than the naive fit, which only ever sees each subject's baseline weight. The naive fit's\n"
        f"`THETA_ALLO` is biased toward zero ({b['THETA_ALLO']:.3f} vs. {t['THETA_ALLO']:g}, since a stale covariate value carries less of\n"
        "the true concentration-vs-weight signal than the correctly time-updated one) and its `omega(ETA_CL)`\n"
        f"is correspondingly deflated ({100 * (omega(baseline['model']) / omega(truth) - 1):+.1f}% vs. truth) rather than inflated, the opposite direction from\n"
        "Stage 1's dropped-term naive control — expected, since here the covariate term is *present* but\n"
        "*wrong* for roughly the back half of every subject's profile, not *absent*: the model still\n"
        "explains some of the weight effect (via the frozen baseline value, which is correlated with the\n"
        "true weight), it just explains it worse, and what's left over doesn't systematically load onto one\n"
        "random effect the way *removing* a term does. The controlled comparison — same model file, same\n"
        "simulated data, only the event document's covariate-vs-series declaration differs — isolates that\n"
        "effect to the data-declaration choice alone."
    )
    blocks["recovery-sd"] = (
        "`THETA_ALLO` declares `domain: real` (`chart: identity_euclidean`), so its relative-standard-error\n"
        "percentage is `null`/`omitted_for_non_ratio_coupled_or_undefined_quantity` by design (only\n"
        "meaningful on a ratio scale); its coordinate standard deviation "
        f"(`{allo['coordinate']['standard_deviation']:.3f}`) is a real number computed\n"
        "exactly like every other parameter's, giving the CI quoted above."
    )

    # Stage 3 oracle.
    stage3 = load("reports/stage3_oracle_check.json")
    back, smooth, log = stage3["step_backward"], stage3["smooth"], stage3["smooth_log"]
    gap = back["leading_gap"]
    require(gap["step_forward_failed"] and gap["step_backward_relative_error"] == 0.0, "the leading gap fails step_forward and step_backward resolves it exactly")
    smooth_oracle = curve(smooth["oracle_curve"])
    step_vs_smooth = max_relative(step_oracle, smooth_oracle)
    closed, ode = smooth["one_compartment_linear_max_relative_error"], smooth["generic_ode_max_relative_error"]
    blocks["stage3-oracle"] = (
        f"**Oracle (panels A–D).** A `step_backward` scenario — `WT` declared {back['wt1']:g}→{back['wt2']:g}→"
        f"{back['wt3']:.1f} kg at t={hours(back['t1'])}/{hours(back['t2'])} —\n"
        f"matches its own hand closed form to floating-point precision (max relative error `{sci(back['max_relative_error'])}`, panel\n"
        f"A/C); a **leading-gap** case (`WT` declared only at t={hours(gap['declared_at'])}, queried at t={hours(gap['query_time'])}) makes `step_forward`\n"
        "fail outright (`\"unresolved fixed parameter or covariate WT\"`) while `step_backward` resolves it\n"
        "exactly (panel D). A `smooth` scenario, run against *the exact same, unmodified*\n"
        "`oracle_series.events.json` Stage 2's own oracle uses — only the model's own declared `imputation`\n"
        "differs — matches the exact power-linear closed form (derived in `generate_fixture.py`'s\n"
        f"`value_at_smooth`, not a numerically-integrated approximation) to `{sci(closed)}` relative error for\n"
        f"`one_compartment_linear`'s event-resampled approximation and `{sci(ode)}` for `generic_ode`'s true\n"
        f"continuous evaluation — {math.floor(math.log10(closed / ode))} orders of magnitude tighter, quantifying exactly what the closed-form\n"
        "kernels' approximation costs (panel C). Panel B/B2 overlay the identical event document read by the\n"
        "`step_forward`-default model instead (Stage 2's own curve): the naive step misspecifies the\n"
        f"continuously-varying process by up to **{100 * step_vs_smooth:.1f}%**, while the `smooth` approximation tracks the true\n"
        f"curve to within `{100 * closed:.2f}%` throughout — a real, quantified difference, not a cosmetic one, isolated\n"
        "entirely to the model's own declared imputation."
    )
    require(log["negative_control_rejects_non_positive_declared_value"]["rejected"], "the log curve rejects a non-positive point")
    blocks["stage3-log"] = (
        "**Curve toggle (panels B2/C).** The same two declared points, `smooth`'s `log` curve instead of the\n"
        "`linear` default, checked against its own independent closed-form oracle (`value_at_smooth_log`,\n"
        "derived from the observation that a geometrically-interpolated covariate makes `k(t) = (CL/V)*(WT(t)/70)^theta`\n"
        "a pure exponential of time, not the power-of-a-linear-function form `linear`'s own oracle needs):\n"
        f"`{sci(log['one_compartment_linear_max_relative_error'])}` relative error for `one_compartment_linear`'s event-resampled"
        f" approximation and `{sci(log['generic_ode_max_relative_error'])}` for\n`generic_ode`'s true continuous evaluation — a"
        f" similarly many-orders-of-magnitude gap to `linear`'s\nown (`{sci(closed)}` vs. `{sci(ode)}`), confirming the approximation cost is a property of the closed-form\n"
        "kernel, not the curve shape.\n"
        "Panel B2 overlays the `log`-curve oracle against the `linear`-curve oracle directly: the two curves\n"
        f"diverge by up to `{100 * log['max_relative_difference_from_linear_curve']:.2f}%` between the shared endpoints (t=0, t=T_BREAK) — nonzero and structurally\n"
        "where expected (both curves agree exactly *at* the endpoints, by construction), confirming `curve` is\n"
        "live grammar, not dead. A negative control run against a one-off event document whose only declared\n"
        "`WT` occurrence is negative confirms `log` rejects it outright at simulate time\n"
        "(`\"not strictly positive\"` in the CLI's stderr) rather than propagating a `NaN`."
    )

    # Stage 3 recovery.
    truth_smooth = parameters(load("fixtures/truth_smooth.model.json")["scientific_model"])
    fits = {name: load(f"reports/fit_{name}.json") for name in ["step_forward", "step_backward", "smooth"]}
    require(all(f["converged"] for f in fits.values()), "the three imputation fits converged")
    best = min(fits, key=lambda name: fits[name]["objective"])
    require(best == "smooth", "smooth achieves the lowest objective")
    blocks["stage3-recovery"] = table(
        ["Imputation", "objective (final NLL)", f"`THETA_ALLO` (truth {truth_smooth['THETA_ALLO']:g})"],
        ["---", "---:", "---:"],
        [
            [f"`{name}`", f"**{fit['objective']:.3f}**" if name == best else f"{fit['objective']:.3f}", f"{parameters(fit['model'])['THETA_ALLO']:.3f}"]
            for name, fit in fits.items()
        ],
    )
    forward_allo = parameters(fits["step_forward"]["model"])["THETA_ALLO"]
    backward_allo = parameters(fits["step_backward"]["model"])["THETA_ALLO"]
    smooth_allo = parameters(fits["smooth"]["model"])["THETA_ALLO"]
    require(f"{backward_allo:.3f}" == f"{smooth_allo:.3f}", "step_backward and smooth give THETA_ALLO the same value to three decimals")
    closest = min(fits, key=lambda name: abs(parameters(fits[name]["model"])["THETA_ALLO"] - truth_smooth["THETA_ALLO"]))
    require(closest == "step_forward", "the worse-fitting step_forward lands closest to the truth")
    blocks["stage3-same-allo"] = (
        "`smooth` achieves the lowest objective, as expected: it is the only declared imputation that\n"
        "matches the data-generating process's own continuous shape. `step_forward` and `step_backward` are\n"
        "each a *different* piecewise misspecification of the same continuous truth — neither is\n"
        "\"more correct\" than the other in general (see `SeriesImputation`'s own doc comment). The objective\n"
        "column is the primary reading here: `THETA_ALLO`'s own point estimate can land closer to truth by\n"
        f"chance under a worse-fitting model (the worse-fitting `step_forward` lands closest, at `{forward_allo:.3f}`, while "
        "`step_backward` and\n"
        f"`smooth` give it the *same* value to three decimals, `{smooth_allo:.3f}`, and differ materially in objective), so it is "
        "secondary, corroborating\n"
        "evidence at best, not the comparison's own criterion."
    )

    # Stage 4 evaluation and recovery.
    evaluation = load("reports/evaluate_population_generic_ode_damped_newton.json")
    subjects = evaluation["subjects"]
    stalled = [s for s in subjects if not s["converged"]]
    converged = len(subjects) - len(stalled)
    require(evaluation["failed_subjects"] == len(stalled), "the unconverged subjects are the report's failed subjects")
    if stalled:
        reading = (
            f"all {evaluation['evaluated_subjects']} of {evaluation['total_subjects']} subjects evaluate, {converged} clear the strict"
            f" `1e-5` gradient-norm\nconvergence tolerance outright and the remaining {len(stalled)} (the report's `failed_subjects`,"
            f" status `{evaluation['status']}`) plateau at a gradient norm of\n`{sci(min(s['gradient_norm'] for s in stalled))}`–"
            f"`{sci(max(s['gradient_norm'] for s in stalled))}` (iterations {min(s['iterations'] for s in stalled)}–"
            f"{max(s['iterations'] for s in stalled)}, well under the 200-iteration budget)"
            ' — the same "eta/objective have already\n'
            "stopped moving at floating-point precision but the formal tolerance takes longer to clear\" creep\n"
            "`RuntimePolicy::default()`'s own doc comment already documents as a known, benign optimizer\n"
            "characteristic, not a new defect. "
        )
    else:
        reading = (
            f"all {evaluation['evaluated_subjects']} of {evaluation['total_subjects']} subjects evaluate and every one clears the strict"
            f" `1e-5` gradient-norm\nconvergence tolerance (status `{evaluation['status']}`, `failed_subjects` {evaluation['failed_subjects']}). "
        )
    blocks["stage4-evaluation"] = (
        "**Stage 4 (issue #215): `generic_ode`'s `DampedNewton`/joint-higher-order drivers.** The three\n"
        "recoveries above all use `one_compartment_linear`'s closed-form kernel, which never exercises the\n"
        "`DampedNewton`/joint-higher-order gap issue #215 closed — `one_compartment_linear` resamples the\n"
        "interpolated value at each event time rather than integrating it, so it never needed\n"
        "`SecondOrderDual`/`HigherOrderDual` support for `Smooth` at all. A dedicated 60-subject population\n"
        "is instead simulated directly from a **`generic_ode`** `smooth`-imputed truth model\n"
        "(`truth_generic_ode_smooth.model.json`, same weights/breakpoints, `generic_ode`'s own raw-amount\n"
        "prediction convention rather than concentration) and evaluated end to end via\n"
        "`mantra evaluate-population` under `RuntimePolicy::default()` — i.e. `DampedNewton`, exactly the\n"
        "driver this issue fixes, computing each subject's conditional mode *and* the Laplace\n"
        "log-determinant's Hessian. Before issue #215 this failed outright at the first subject\n"
        "(`Unsupported`); afterward, "
        + reading
        + "A perturbed-start `mantra fit` *recovery* check — the gap issue\n"
        '#217 closed — follows it; see "What this does and does not cover" below.'
    )
    truth_ode = parameters(load("fixtures/truth_generic_ode_smooth.model.json")["scientific_model"])
    newton = load("reports/fit_generic_ode_smooth_damped_newton.json")
    scoring = load("reports/fit_generic_ode_smooth_fisher_scoring.json")
    require(newton["converged"] and scoring["converged"], "both generic_ode recovery fits converge")
    require(f"{newton['objective']:.2f}" == f"{scoring['objective']:.2f}", "both eta optimizers land on the same objective")
    n = parameters(newton["model"])
    blocks["stage4-recovery"] = (
        "**Stage 4 recovery (issue #217).** From a perturbed `INITIAL`/`OMEGA_INITIAL` start (never the\n"
        "truth values), `mantra fit` against the identical simulated observations converges under both\n"
        "`--eta-optimizer damped-newton` (`mantra fit`'s default) and `--eta-optimizer fisher-scoring`,\n"
        f"landing on the same objective (`{newton['objective']:.2f}`) from both, and recovers `THETA_ALLO` to within"
        f" `{100 * abs(n['THETA_ALLO'] / truth_ode['THETA_ALLO'] - 1):.1f}%` of\nits truth value (`{n['THETA_ALLO']:.4f}` vs."
        f" `{truth_ode['THETA_ALLO']:g}`). `CL`/`V` individually land off their truth values (`{n['CL']:.2f}`\nvs."
        f" `{truth_ode['CL']:.1f}`, `{n['V']:.2f}` vs. `{truth_ode['V']:.1f}`): `generic_ode_package` predicts a raw compartment "
        "*amount*, not a\n"
        "concentration, so `CL` and `V` enter only through the ratio `CL_i/V_i` and are not separately\n"
        "identifiable from this single-compartment IV-bolus oracle model — a property of the cross-kernel\n"
        "oracle construction, not a `mantra fit` defect (the `one_compartment_linear` recoveries above,\n"
        "built for concentration-scale recovery specifically, do recover `CL`/`V` individually; see their\n"
        "own numbers earlier in this section)."
    )

    render(layer / "README.md", blocks, args.check, COMMAND)


if __name__ == "__main__":
    main()
