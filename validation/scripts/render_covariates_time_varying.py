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
        f"(IV bolus, dose {oracle['dose']:g}) whose weight changes once, from {oracle['wt1']:g} kg to"
        f" {oracle['wt2']:.1f} kg, at `t_break = {hours(oracle['t_break'])}`"
    )
    labels = {
        "one_compartment_linear": "`one_compartment_linear`",
        "mammillary_linear": "`mammillary_linear` (negligible second peripheral)",
        "generic_ode": "`generic_ode` (diffsol, adaptive step)",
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
    blocks["naive-error"] = f"**{100 * naive_end:.1f}% relative error by t={end:g}h**"
    blocks["naive-error-results"] = f"grows to a {100 * naive_end:.0f}% error by the end of the window"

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
    blocks["recovery-nll"] = f"**{100 * (baseline['objective'] - aware['objective']) / baseline['objective']:.0f}% lower NLL**"
    blocks["recovery-naive-allo"] = f"({b['THETA_ALLO']:.3f} vs. {t['THETA_ALLO']:g}"
    blocks["recovery-naive-omega"] = f"({100 * (omega(baseline['model']) / omega(truth) - 1):+.1f}% vs. truth)"
    blocks["recovery-sd"] = f"(`{allo['coordinate']['standard_deviation']:.3f}`)"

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
        f"`{sci(log['one_compartment_linear_max_relative_error'])}` relative error for `one_compartment_linear`'s event-resampled"
        f" approximation and `{sci(log['generic_ode_max_relative_error'])}` for\n`generic_ode`'s true continuous evaluation — a"
        f" similarly many-orders-of-magnitude gap to `linear`'s\nown (`{sci(closed)}` vs. `{sci(ode)}`)"
    )
    blocks["stage3-log-difference"] = f"`{100 * log['max_relative_difference_from_linear_curve']:.2f}%`"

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
        f"(the worse-fitting `step_forward` lands closest, at `{forward_allo:.3f}`, while `step_backward` and\n`smooth`"
        f" give it the *same* value to three decimals, `{smooth_allo:.3f}`, and differ materially in objective)"
    )

    # Stage 4 evaluation and recovery.
    evaluation = load("reports/evaluate_population_generic_ode_damped_newton.json")
    subjects = evaluation["subjects"]
    stalled = [s for s in subjects if not s["converged"]]
    converged = len(subjects) - len(stalled)
    require(evaluation["failed_subjects"] == len(stalled), "the unconverged subjects are the report's failed subjects")
    blocks["stage4-evaluation"] = (
        f"all {evaluation['evaluated_subjects']} of {evaluation['total_subjects']} subjects evaluate, {converged} clear the strict"
        f" `1e-5` gradient-norm\nconvergence tolerance outright and the remaining {len(stalled)} (the report's `failed_subjects`,"
        f" status `{evaluation['status']}`) plateau at a gradient norm of\n`{sci(min(s['gradient_norm'] for s in stalled))}`–"
        f"`{sci(max(s['gradient_norm'] for s in stalled))}` (iterations {min(s['iterations'] for s in stalled)}–"
        f"{max(s['iterations'] for s in stalled)}, well under the 200-iteration budget)"
    )
    truth_ode = parameters(load("fixtures/truth_generic_ode_smooth.model.json")["scientific_model"])
    newton = load("reports/fit_generic_ode_smooth_damped_newton.json")
    scoring = load("reports/fit_generic_ode_smooth_fisher_scoring.json")
    require(newton["converged"] and scoring["converged"], "both generic_ode recovery fits converge")
    require(f"{newton['objective']:.2f}" == f"{scoring['objective']:.2f}", "both eta optimizers land on the same objective")
    n = parameters(newton["model"])
    blocks["stage4-recovery"] = (
        f"landing on the same objective (`{newton['objective']:.2f}`) from both, and recovers `THETA_ALLO` to within"
        f" `{100 * abs(n['THETA_ALLO'] / truth_ode['THETA_ALLO'] - 1):.1f}%` of\nits truth value (`{n['THETA_ALLO']:.4f}` vs."
        f" `{truth_ode['THETA_ALLO']:g}`). `CL`/`V` individually land off their truth values (`{n['CL']:.2f}`\nvs."
        f" `{truth_ode['CL']:.1f}`, `{n['V']:.2f}` vs. `{truth_ode['V']:.1f}`)"
    )

    render(layer / "README.md", blocks, args.check, COMMAND)


if __name__ == "__main__":
    main()
