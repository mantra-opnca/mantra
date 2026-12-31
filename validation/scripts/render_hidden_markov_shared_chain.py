#!/usr/bin/env python3
"""Render the shared-chain section of validation/hidden_markov_likelihoods/README.md (issue #386)
from its report, failing when a statement of the section no longer holds.

    python3 validation/scripts/render_hidden_markov_shared_chain.py [ROOT] [--check]

Reads `validation/hidden_markov_likelihoods/reports/shared_chain.json` (written by the
`hidden_markov_shared_chain_evidence` example). The oracle is independent of the production path:
each subject's NLL is recomputed here from the parameter values by a forward recursion over visits
written for this script, a visit holding both outcomes scored by SciPy's bivariate normal density
(`scipy.stats.multivariate_normal`), where the production path adds a closed-form correction to the
two members' normal terms inside the engine's generic forward recursion.

Write mode also draws `assets/hidden-markov-shared-chain.{png,svg}`.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/hidden_markov_likelihoods")
REPORT = LAYER / "reports/shared_chain.json"
RENDERER = "render_hidden_markov_shared_chain.py"
# Criteria stated before the run (the per-parameter ones are in the report, from the study's
# support module).
VALUE_TOLERANCE = 1e-8  # relative, against the oracle's NLL
CONTROL_NATS = 10.0
MIN_CONVERGED = 3  # of the five data sets; a fit that did not converge must name its cause (#404)
ORDER = ["SLP", "TRE", "SHIFT_F", "SHIFT_P", "RHO_R", "RHO_E", "SIG_F", "SIG_P", "PI_E", "T_ER",
         "FEV1R", "PROR"]


def fail(message):
    raise SystemExit(f"hidden-Markov shared chain: {message}")


def oracle_nll(truth, subject):
    eta_f, eta_p = subject["eta"]
    mean = {"FEV1": truth["FEV1R"] * math.exp(eta_f), "PRO": truth["PROR"] + eta_p}
    shift = {"FEV1": [0.0, truth["SHIFT_F"]], "PRO": [0.0, truth["SHIFT_P"]]}
    sd = {"FEV1": truth["SIG_F"], "PRO": truth["SIG_P"]}
    rho = [truth["RHO_R"], truth["RHO_E"]]
    visits = {}
    for time, endpoint, value in subject["records"]:
        visits.setdefault(time, {})[endpoint] = value
    times = sorted(visits)

    def log_emission(visit, state):
        if len(visit) == 2:
            mu = [mean["FEV1"] + shift["FEV1"][state], mean["PRO"] + shift["PRO"][state]]
            c = rho[state] * sd["FEV1"] * sd["PRO"]
            cov = [[sd["FEV1"] ** 2, c], [c, sd["PRO"] ** 2]]
            return multivariate_normal.logpdf([visit["FEV1"], visit["PRO"]], mean=mu, cov=cov)
        (endpoint, value), = visit.items()
        return norm.logpdf(value, mean[endpoint] + shift[endpoint][state], sd[endpoint])

    log_initial = np.array([0.0, truth["PI_E"]])
    log_initial -= logsumexp(log_initial)
    log_transition = np.array([[0.0, truth["TRE"] - truth["SLP"] * subject["trt"]],
                               [truth["T_ER"], 0.0]])
    log_transition -= logsumexp(log_transition, axis=1, keepdims=True)
    emissions = np.array([[log_emission(visits[t], k) for k in range(2)] for t in times])
    alpha = log_initial + emissions[0]
    for step in range(1, len(times)):
        alpha = logsumexp(alpha[:, None] + log_transition, axis=0) + emissions[step]
    return -float(logsumexp(alpha)), len(times), sum(len(v) == 1 for v in visits.values())


def analyse(report):
    truth = report["model"]["truth"]
    errors = []
    single = 0
    for subject in report["values"]["subjects"]:
        expected, _, one = oracle_nll(truth, subject)
        single += one
        errors.append(abs(subject["nll"] - expected) / max(1.0, abs(expected)))
    worst = max(errors)
    if worst > VALUE_TOLERANCE:
        fail(f"an NLL departs from the oracle by {worst:.2e} (criterion {VALUE_TOLERANCE:g})")
    if single == 0:
        fail("no visit of the value subjects holds one member")
    recovery = report["recovery"]
    converged = [fit for fit in recovery["fits"] if fit["converged"]]
    if len(converged) < MIN_CONVERGED:
        fail(f"{len(converged)} of {len(recovery['fits'])} {recovery['objective_name']} fits "
             f"converged (criterion: at least {MIN_CONVERGED})")
    for fit in recovery["fits"]:
        seed = fit["seed"]
        if not fit["converged"]:
            # A fit that did not converge stays in the table and names the subjects it stalled
            # beside: conditional modes its searches disagree on, or a nearly singular Hessian.
            audit = fit["audit"]
            named = audit["start_dependent_modes"] or audit["flagged"] or any(
                line.startswith("not converged: at the fitted point the conditional-mode searches")
                for line in audit["boundary_diagnostics"])
            if not named:
                fail(f"seed {seed}: the fit did not converge and names no subject it stalled beside")
            continue
        if "Monte Carlo score outer product" not in fit["metric"]:
            fail(f"seed {seed}: the fit's metric is {fit['metric']!r}")
        if fit["objective"] > fit["objective_at_truth"]:
            fail(f"seed {seed}: the fit's objective is above the truth's")
        for name, tolerance in recovery["criteria"].items():
            if abs(fit["estimates"][name] - recovery["truth"][name]) > tolerance:
                fail(f"seed {seed}: {name} estimated {fit['estimates'][name]:.3f}, truth "
                     f"{recovery['truth'][name]}, criterion ±{tolerance}")
        if fit["control"]["objective"] - fit["objective"] < CONTROL_NATS:
            fail(f"seed {seed}: independent emissions are only "
                 f"{fit['control']['objective'] - fit['objective']:.2f} nats worse")
    return {"worst": worst, "n": len(errors), "single": single}


def g(value, spec=".3g"):
    return format(value, spec)


def block(report, a):
    model = report["model"]
    recovery = report["recovery"]
    truth = recovery["truth"]
    criteria = recovery["criteria"]
    fits = recovery["fits"]
    values = table(
        ["check", "result", "criterion"], ["---", "--:", "--:"],
        [[f"largest relative NLL error over {a['n']} subjects", "below 1e-12" if a["worst"] < 1e-12 else f"{a['worst']:.1e}",
          f"below {VALUE_TOLERANCE:g}"],
         ["visits holding one member", str(a["single"]), "at least one"]])
    rows = []
    for name in ORDER:
        estimates = [f["estimates"][name] for f in fits if f["converged"]]
        criterion = f"±{criteria[name]:g}" if name in criteria else "—"
        rows.append([f"`{name}`", g(truth[name]), g(recovery["start"][name]),
                     g(float(np.median(estimates))), f"{g(min(estimates))} to {g(max(estimates))}",
                     criterion])
    estimates_table = table(
        ["parameter", "truth", "start", "median estimate (converged fits)", "range", "criterion"],
        ["---", "--:", "--:", "--:", "---", "--:"], rows)
    fit_rows = [[str(f["seed"]), str(f["exacerbation_visits"]),
                 "yes" if f["converged"] else "no", str(f["iterations"]),
                 f"{f['objective'] - f['objective_at_truth']:+.2f}",
                 f"{f['control']['objective'] - f['objective']:.1f}",
                 str(len(f["audit"]["flagged"]))] for f in fits]
    fit_table = table(
        ["seed", "visits in `exacerbation`", "converged", "iterations",
         "objective minus objective at the truth",
         "independent emissions minus fit (nats)", "subjects the audit flags"],
        ["--:", "--:", ":-:", "--:", "--:", "--:", "--:"], fit_rows)
    return "\n".join([
        "### Values against an independent forward recursion over visits",
        "",
        "FEV1 and a patient-reported outcome (PRO) are members of one chain `copd`, so each weekly "
        "visit is one step and its state shifts both. FEV1's remission mean is "
        f"`{model['fev1'].split(',')[0]}`, PRO's `{model['pro'].split(',')[0]}`; within a state the "
        "two are bivariate normal with correlation `RHO_R` (remission) or `RHO_E` (exacerbation), "
        f"and `{model['logit']}` (an expression logit, issue #385). For each of {a['n']} simulated "
        "subjects, with every fifth PRO and every seventh FEV1 record missing (a visit then holds "
        "one member, which keeps its normal margin), at a random-effect vector of its own, the "
        "production observation NLL is recomputed here by a forward recursion over visits written "
        "for the renderer, with SciPy's bivariate normal density for a visit holding both.",
        "",
        values,
        "",
        "### Recovery through the default optimizer",
        "",
        f"{len(fits)} data sets of {recovery['subjects']} subjects (half treated, both outcomes "
        f"every week for {recovery['weeks']} weeks), each fitted with the default `rtr` on the "
        f"Monte Carlo score metric, on `{recovery['objective_name']}`, from a start with no "
        "treatment effect, no correlation and every other coordinate moved off. Convergence is a "
        "criterion. The control fits the same data with the same chain and independent emissions. "
        "The values follow Brekkan et al. (2019); the random effects are on the two remission "
        "means, where the Laplace approximation is at home (a random effect on the transition "
        "logit is issue #385's study above).",
        "",
        estimates_table,
        "",
        fit_table,
        "",
        "![Recovery of the shared chain's coordinates](assets/hidden-markov-shared-chain.png)",
    ])


def figure(root, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    recovery = report["recovery"]
    truth = recovery["truth"]
    names = list(recovery["criteria"])
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, name in enumerate(names):
        tolerance = recovery["criteria"][name]
        ax.plot([-1, 1], [i, i], color=ds.TEXT_MUTED, linewidth=6, alpha=0.3,
                solid_capstyle="butt", label="criterion" if i == 0 else None)
        for converged, style in ((True, {"color": ds.ORANGE}),
                                 (False, {"facecolors": "none", "edgecolors": ds.ORANGE})):
            scaled = [(f["estimates"][name] - truth[name]) / tolerance
                      for f in recovery["fits"] if f["converged"] == converged]
            label = "estimate, converged fit" if converged else "estimate, fit not converged"
            ax.scatter(scaled, [i] * len(scaled), zorder=3, linewidths=1.5, **style,
                       label=label if i == 0 and scaled else None)
    ax.axvline(0.0, color=ds.TEAL, linewidth=1.5, label="truth")
    ax.set_yticks(range(len(names)),
                  [f"{n} (±{recovery['criteria'][n]:g})" for n in names])
    ax.set_xlabel("estimate minus truth, in units of the criterion")
    ax.set_title("Recovery of the shared chain with rtr on LaplaceContinuous")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(True, axis="x")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(root / LAYER / "assets" / f"hidden-markov-shared-chain.{ext}",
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
    blocks = {"shared_chain": block(report, a)}
    layer = root / LAYER
    if args.check:
        check_readme_blocks(layer, "full", blocks, None, None, RENDERER)
        return
    splice_readme_blocks(layer, "full", blocks, None, None)
    figure(root, report)


if __name__ == "__main__":
    main()
