#!/usr/bin/env python3
"""Render the expression-logit section of validation/hidden_markov_likelihoods/README.md (issue #385)
from its report, failing when a statement of the section no longer holds.

    python3 validation/scripts/render_hidden_markov_logits.py [ROOT] [--check]

Reads `validation/hidden_markov_likelihoods/reports/expression_logits.json` (written by the
`hidden_markov_logit_evidence` example). The oracle is independent of the production path: each
subject's NLL is recomputed here from the closed-form baseline `Rate(t)` and the logit computed by
hand from the parameter values, by a forward recursion in log space written for this script (NumPy
and `scipy.stats.poisson`), where the production path holds the logit as a constant state of the
subject's ODE, carries it on the record and runs the engine's generic forward recursion.

Write mode also draws `assets/hidden-markov-expression-logits.{png,svg}`.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/hidden_markov_likelihoods")
REPORT = LAYER / "reports/expression_logits.json"
RENDERER = "render_hidden_markov_logits.py"
# Criteria stated before the run.
VALUE_TOLERANCE = 1e-8  # relative, against the oracle's NLL
RECOVERY_TOLERANCE = {"TCB": 0.35, "BETA": 0.5}  # absolute, logit scale
CONTROL_NATS = 5.0
ANCHOR = "prior_floored"  # the grid anchor the study declares (issue #403)
MIN_CONVERGED = 4  # of the five data sets; a fit that did not converge must name its cause (#404)


def fail(message):
    raise SystemExit(f"hidden-Markov expression logits: {message}")


def oracle_nll(model, subject):
    truth = model["truth"]
    eta_r0, eta_t = subject["eta"]
    r0 = truth["R0"] * math.exp(eta_r0)
    weeks = np.arange(1, len(subject["counts"]) + 1, dtype=float)
    rate = truth["RINF"] + (r0 - truth["RINF"]) * np.exp(-truth["K"] * weeks)
    logit_cb = truth["TCB"] + truth["BETA"] * subject["trt"] + eta_t
    log_initial = np.array([0.0, model["pi"]])
    log_initial -= logsumexp(log_initial)
    log_transition = np.array([[0.0, logit_cb], [truth["T_BC"], 0.0]])
    log_transition -= logsumexp(log_transition, axis=1, keepdims=True)
    counts = np.array(subject["counts"])
    log_emission = np.stack([poisson.logpmf(counts, rate),
                             poisson.logpmf(counts, rate + truth["BURST"])], axis=1)
    alpha = log_initial + log_emission[0]
    for t in range(1, len(counts)):
        alpha = logsumexp(alpha[:, None] + log_transition, axis=0) + log_emission[t]
    return -float(logsumexp(alpha))


def lower_mode_resumes(fit):
    """How many times the fit resumed from lower modes its closing evaluation found (#385)."""
    for line in fit["audit"]["boundary_diagnostics"]:
        found = re.match(r"lower_mode_resume: .* resumed (\d+) time", line)
        if found:
            return int(found.group(1))
    return 0


def analyse(report):
    model = report["model"]
    errors = []
    for subject in report["values"]["subjects"]:
        expected = oracle_nll(model, subject)
        errors.append(abs(subject["nll"] - expected) / max(1.0, abs(expected)))
    worst = max(errors)
    if worst > VALUE_TOLERANCE:
        fail(f"an NLL departs from the oracle by {worst:.2e} (criterion {VALUE_TOLERANCE:g})")
    recovery = report["recovery"]
    truth = recovery["truth"]
    if recovery.get("anchor") != ANCHOR:
        fail(f"the recovery fits declare the grid anchor {recovery.get('anchor')!r}, "
             f"the README's prose {ANCHOR!r}")
    converged = [fit for fit in recovery["fits"] if fit["converged"]]
    if len(converged) < MIN_CONVERGED:
        fail(f"{len(converged)} of {len(recovery['fits'])} {recovery['objective_name']} fits "
             f"converged (criterion: at least {MIN_CONVERGED})")
    for fit in recovery["fits"]:
        seed = fit["seed"]
        if not fit["converged"]:
            # A fit that did not converge stays in the table and names the subject it stalled
            # beside: one with two conditional modes, or a nearly singular conditional Hessian.
            if not (fit["audit"]["start_dependent_modes"] or fit["audit"]["flagged"]):
                fail(f"seed {seed}: the fit did not converge and names no subject it stalled beside")
            continue
        if "Monte Carlo score outer product" not in fit["metric"]:
            fail(f"seed {seed}: the fit's metric is {fit['metric']!r}")
        if fit["objective"] > fit["objective_at_truth"]:
            fail(f"seed {seed}: the fit's objective is above the truth's")
        for name, tolerance in RECOVERY_TOLERANCE.items():
            if abs(fit["estimates"][name] - truth[name]) > tolerance:
                fail(f"seed {seed}: {name} estimated {fit['estimates'][name]:.3f}, truth "
                     f"{truth[name]}, criterion ±{tolerance}")
        if fit["control"]["objective"] - fit["objective"] < CONTROL_NATS:
            fail(f"seed {seed}: the control without BETA is only "
                 f"{fit['control']['objective'] - fit['objective']:.2f} nats worse")
    laplace = recovery["laplace"]
    if laplace["converged"]:
        fail("the LaplaceContinuous arm converged, while the README's prose says it stops short; "
             "update the prose")
    for name, tolerance in RECOVERY_TOLERANCE.items():
        if abs(laplace["estimates"][name] - truth[name]) > tolerance:
            fail(f"the LaplaceContinuous arm's {name} is outside the truth's neighbourhood the "
                 "README's prose states")
    return {"worst": worst, "n": len(errors)}


def g(value, spec=".3g"):
    return format(value, spec)


def block(report, a):
    model = report["model"]
    recovery = report["recovery"]
    truth = recovery["truth"]
    fits = recovery["fits"]
    values = table(
        ["check", "result", "criterion"], ["---", "--:", "--:"],
        [[f"largest relative NLL error over {a['n']} subjects", f"{a['worst']:.1e}",
          f"below {VALUE_TOLERANCE:g}"]])
    rows = []
    converged = [f for f in fits if f["converged"]]
    for name in ["TCB", "BETA", "R0", "K", "RINF", "BURST", "T_BC"]:
        estimates = [f["estimates"][name] for f in converged]
        criterion = f"±{RECOVERY_TOLERANCE[name]:g}" if name in RECOVERY_TOLERANCE else "—"
        rows.append([f"`{name}`", g(truth[name]), g(recovery["start"][name]),
                     g(float(np.median(estimates))), f"{g(min(estimates))} to {g(max(estimates))}",
                     criterion])
    omegas = [f["omega_t"] for f in converged]
    rows.append(["Var(`ETA_T`)", g(model["omega_t"]), "", g(float(np.median(omegas))),
                 f"{g(min(omegas))} to {g(max(omegas))}", "—"])
    estimates_table = table(
        ["parameter", "truth", "start", "median estimate (converged fits)", "range", "criterion"],
        ["---", "--:", "--:", "--:", "---", "--:"], rows)
    fit_rows = [[str(f["seed"]), str(f["cluster_records"]), "yes" if f["converged"] else "no",
                 str(f["iterations"]), f"{f['final_gradient_norm']:.1e}",
                 str(lower_mode_resumes(f)),
                 f"{f['objective'] - f['objective_at_truth']:+.2f}",
                 f"{f['control']['objective'] - f['objective']:.1f}",
                 ", ".join(f["audit"]["flagged"]) or "—"] for f in fits]
    fit_table = table(
        ["seed", "records in `cluster`", "converged", "iterations", "final gradient norm",
         "resumed from lower modes", "objective minus objective at the truth",
         "control without `BETA` minus fit (nats)", "subjects the audit flags"],
        ["--:", "--:", ":-:", "--:", "--:", "--:", "--:", "--:", "---"], fit_rows)
    laplace = recovery["laplace"]
    named = laplace["audit"]["flagged"]
    two_modes = laplace["audit"]["start_dependent_modes"]
    laplace_table = table(
        ["objective", "converged", "iterations", "last refusal", "`TCB`", "`BETA`",
         "objective minus objective at the truth", "nearly singular subjects",
         "subjects with two modes"],
        [":--", ":-:", "--:", ":--", "--:", "--:", "--:", "--:", "--:"],
        [[f"`{laplace['objective_name']}`", "yes" if laplace["converged"] else "no",
          str(laplace["iterations"]), f"`{laplace['last_rejection']}`"
          if laplace["last_rejection"] else "—",
          g(laplace["estimates"]["TCB"]), g(laplace["estimates"]["BETA"]),
          f"{laplace['objective'] - laplace['objective_at_truth']:+.2f}",
          str(len(named)), str(len(two_modes))]])
    if laplace["converged"]:
        laplace_sentence = (
            f"The same data set (seed {laplace['seed']}) fitted on `LaplaceContinuous`, the default "
            "objective, also converged.")
    else:
        laplace_sentence = (
            f"The same data set (seed {laplace['seed']}) fitted on `LaplaceContinuous`, the default "
            "objective, reaches the same neighbourhood but does not converge: "
            + ("`rtr` stops when its trust region collapses"
               if recovery.get("optimizer", "rtr") == "rtr"
               else f"`{recovery['optimizer']}`'s line search stops")
            + " on steps the Laplace surface does not predict, and the fit's "
            "conditional-Hessian audit names the subjects whose conditional distribution of the "
            "logit effect is nearly singular or has two modes. A random effect on a transition logit "
            "of a 26-step chain is informed by a handful of switches per subject, so those "
            "conditional distributions are far from Gaussian and the Laplace term is rough where "
            "they change; the quadrature does not have that roughness. This is a finding about the "
            "approximation on this model, not a defect of the logit's derivatives, which the tests "
            "hold to central differences on every path.")
    return "\n".join([
        "### Values against an independent forward recursion",
        "",
        f"The model is the seizure chain above with `{model['logit']}`; `TCB` and `BETA` are "
        "real-domain fixed effects, `TRT` a time-invariant covariate and `ETA_T` a random effect in "
        "the subject block beside `ETA_R0`. For each of "
        f"{a['n']} simulated subjects, at a random-effect vector of its own, the production "
        "observation NLL is recomputed here from the closed-form baseline "
        f"`{model['baseline']}` and the hand-computed logit, by a forward recursion written for "
        "the renderer (NumPy and SciPy's Poisson mass).",
        "",
        values,
        "",
        "### Recovery",
        "",
        f"{len(fits)} data sets of {recovery['subjects']} subjects (half treated, a count every "
        f"week for {recovery['weeks']} weeks), each fitted with "
        + ("the default `rtr`" if recovery.get("optimizer", "rtr") == "rtr"
           else f"`{recovery['optimizer']}` (not the default `rtr`; see above)")
        + f" with a budget of {recovery.get('max_iterations', 120)} iterations, on the Monte "
        f"Carlo score metric, on `{recovery['objective_name']}` with "
        f"{recovery['nodes_per_dimension']} nodes per dimension on the `{recovery['anchor']}` grid "
        "anchor and a declared conditional-mode "
        f"tolerance of `{recovery['eta_tolerance']:g}`, from a start with no treatment "
        "effect and the intercept moved off. Convergence is a criterion. "
        "The control fits the same data without the `BETA * TRT` term. The criteria are on the "
        "two logit coordinates the issue adds; the variance of `ETA_T` is reported, not held to a "
        "criterion (26 binary-like steps per subject inform it weakly).",
        "",
        estimates_table,
        "",
        fit_table,
        "",
        laplace_sentence,
        "",
        laplace_table,
        "",
        "![Recovery of the logit coordinates](assets/hidden-markov-expression-logits.png)",
    ])


def figure(root, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    recovery = report["recovery"]
    truth = recovery["truth"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = ["TCB", "BETA"]
    for i, name in enumerate(names):
        tolerance = RECOVERY_TOLERANCE[name]
        ax.plot([truth[name] - tolerance, truth[name] + tolerance], [i, i], color=ds.TEXT_MUTED,
                linewidth=6, alpha=0.3, solid_capstyle="butt", label="criterion" if i == 0 else None)
        ax.scatter([f["estimates"][name] for f in recovery["fits"]], [i] * len(recovery["fits"]),
                   color=ds.ORANGE, zorder=3,
                   label=f"{recovery['nodes_per_dimension']}-node AGQ estimate per data set"
                   if i == 0 else None)
        ax.scatter([recovery["laplace"]["estimates"][name]], [i - 0.12], marker="s",
                   facecolors="none", edgecolors=ds.BLUE, zorder=3,
                   label="LaplaceContinuous, first data set (not converged)"
                   if i == 0 and not recovery["laplace"]["converged"] else
                   ("LaplaceContinuous, first data set" if i == 0 else None))
        ax.scatter([recovery["start"][name]], [i], marker="x", color=ds.PURPLE, zorder=3,
                   label="start" if i == 0 else None)
        ax.scatter([truth[name]], [i], marker="|", s=300, color=ds.TEAL, zorder=4,
                   label="truth" if i == 0 else None)
    ax.set_yticks(range(len(names)), ["TCB (intercept)", "BETA (treatment)"])
    ax.set_xlabel("logit of P(calm -> cluster)")
    ax.set_title("Recovery of the transition logit's coordinates with "
                 f"{recovery.get('optimizer', 'rtr')}")
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(True, axis="x")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(root / LAYER / "assets" / f"hidden-markov-expression-logits.{ext}",
                    dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads((root / REPORT).read_text())
    a = analyse(report)
    blocks = {"expression_logits": block(report, a)}
    layer = root / LAYER
    if args.check:
        check_readme_blocks(layer, "full", blocks, None, None, RENDERER)
        return
    splice_readme_blocks(layer, "full", blocks, None, None)
    figure(root, report)


if __name__ == "__main__":
    main()
