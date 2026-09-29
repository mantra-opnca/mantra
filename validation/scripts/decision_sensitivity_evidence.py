#!/usr/bin/env python3
"""Decision-sensitivity validation (issue #66, stage 3).

`python3 validation/scripts/decision_sensitivity_evidence.py .` authors the requests, runs every
point through the real `mantra design --sensitivities` CLI, checks each criterion gradient against
an independent closed-form reference (one-compartment first-order absorption written here, no
MANTRA code or shared algorithm), checks that nonsmooth criteria and near-collisions are refused
rather than smoothed, draws the figure and regenerates validation/decision_sensitivity/README.md.
Exits non-zero on any disagreement. Needs the release binary ($MANTRA_BIN or
./target/release/mantra).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]
BASE_DOSE = 100.0
TOL = 2e-5  # the engine's adaptive quadrature is requested at 1e-6 relative


def params(wt):
    return 4.0 * (wt / 70.0) ** 0.75, 20.0 * wt / 70.0, 1.2


def cum_auc(t, wt):
    """AUC of unit dose over [0, t]."""
    if t <= 0:
        return 0.0
    cl, v, ka = params(wt)
    k = cl / v
    return ka / (v * (ka - k)) * ((1 - math.exp(-k * t)) / k - (1 - math.exp(-ka * t)) / ka)


def conc(t, wt):
    if t <= 0:
        return 0.0
    cl, v, ka = params(wt)
    k = cl / v
    return ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def rmse(errors):
    return math.sqrt(sum(e * e for e in errors) / len(errors))


WINDOW = {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0}, "event_side": "after"}


def metric(kind):
    return {"target": {"endpoint": "DV"}, "trajectory": WINDOW, "metric": {"kind": kind}}


def auc_loss(target):
    return {"id": "auc_loss", "role": "objective",
            "statistic": {"kind": "target_loss", "metric": metric("integral"), "error": "log_ratio",
                          "target": target, "reduction": "rmse"}}


def request(decision, criteria):
    return {"schema_version": "mantra.decision-request/v1alpha1", "decisions": [decision],
            "criteria": criteria, "strategy": {"kind": "optimize"}}


def decision(kind, lower, upper, unit, policy=None):
    d = {"id": "d", "kind": kind, "selector": {"kind": "all_doses"},
         "domain": {"kind": "continuous", "lower": lower, "upper": upper}, "unit": unit}
    if policy:
        d["policy"] = policy
    return d


def run(root, name, req, point):
    fx = root / "validation/decision_sensitivity/fixtures"
    (fx / f"{name}.decision-request.json").write_text(json.dumps(req, indent=2) + "\n")
    (fx / f"{name}.point.json").write_text(json.dumps({"d": point}) + "\n")
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    out = root / f"validation/decision_sensitivity/reports/{name}.json"
    src = "validation/decision/fixtures"
    subprocess.run([binary, "design", f"{src}/decision_oral.model.json", f"{src}/decision_oral.events.json",
                    str(fx / f"{name}.decision-request.json"), "--sensitivities", "--point",
                    str(fx / f"{name}.point.json"), "--output", str(out)], check=True, cwd=root)
    return json.loads(out.read_text())


def unit_sum(wt, lag=0.0, tau=12.0):
    return cum_auc(24.0 - lag, wt) + cum_auc(24.0 - tau - lag, wt)


def case_amount(root, dose):
    target = 40.0
    report = run(root, f"amount_{dose:g}", request(decision("event_amount", 10.0, 500.0, "mg"), [auc_loss(target)]), [dose])
    errors = [math.log(dose * unit_sum(w) / target) for w in WTS]
    loss = rmse(errors)
    grad = sum(errors) / len(errors) / (loss * dose)
    return report, loss, [grad]


def case_policy(root, a, b, ref=40.0):
    target = 40.0
    policy = {"kind": "linear", "covariate": "WT", "reference": ref}
    report = run(root, f"policy_{a:g}_{b:g}", request(decision("event_amount", 1.0, 500.0, "mg", policy), [auc_loss(target)]), [a, b])
    doses = [a + b * (w - ref) for w in WTS]
    errors = [math.log(d * unit_sum(w) / target) for d, w in zip(doses, WTS)]
    loss = rmse(errors)
    n = len(WTS)
    ga = sum(e / d for e, d in zip(errors, doses)) / (n * loss)
    gb = sum(e * (w - ref) / d for e, d, w in zip(errors, doses, WTS)) / (n * loss)
    return report, loss, [ga, gb]


def case_interval(root, tau):
    target = 40.0
    report = run(root, f"interval_{tau:g}", request(decision("dose_interval", 2.0, 23.0, "h"), [auc_loss(target)]), [tau])
    aucs = [BASE_DOSE * unit_sum(w, tau=tau) for w in WTS]
    errors = [math.log(a / target) for a in aucs]
    loss = rmse(errors)
    grad = sum(e * (-BASE_DOSE * conc(24.0 - tau, w)) / a for e, w, a in zip(errors, WTS, aucs)) / (len(WTS) * loss)
    return report, loss, [grad]


def case_lag(root, lag):
    target = 40.0
    report = run(root, f"lag_{lag:g}", request(decision("event_lag", 0.0, 6.0, "h"), [auc_loss(target)]), [lag])
    aucs = [BASE_DOSE * unit_sum(w, lag=lag) for w in WTS]
    errors = [math.log(a / target) for a in aucs]
    loss = rmse(errors)
    grad = sum(e * (-BASE_DOSE * (conc(24.0 - lag, w) + conc(12.0 - lag, w))) / a
               for e, w, a in zip(errors, WTS, aucs)) / (len(WTS) * loss)
    return report, loss, [grad]


def check(report, loss, grads):
    c = report["criteria"][0]
    ok = c["status"] == "differentiable" and abs(c["value"] - loss) <= 1e-5 * max(1.0, abs(loss))
    rel = [abs(g - w) / max(abs(w), 1e-12) for g, w in zip(c["gradient"], grads)]
    return {"value": c["value"], "loss": loss, "engine": c["gradient"], "oracle": grads,
            "rel_error": max(rel), "ok": ok and max(rel) <= TOL}


def refusals(root):
    rows = []
    # attainment is an indicator rate
    attain = {"id": "attain", "role": "report",
              "statistic": {"kind": "attainment", "conditions": [
                  {"metric": metric("maximum"), "relation": ">=", "value": 5.0}]}}
    req = request(decision("event_amount", 10.0, 500.0, "mg"), [auc_loss(40.0), attain])
    report = run(root, "refuse_attainment", req, [100.0])
    c = report["criteria"][1]
    rows.append(("attainment rate", c["status"], c.get("reason", ""), c["status"] == "non_differentiable"))
    # a near-collision of the moved second dose with the first
    report = run(root, "refuse_near_collision",
                 request(decision("dose_interval", 1e-12, 23.0, "h"), [auc_loss(40.0)]), [1e-9])
    c = report["criteria"][0]
    rows.append(("near-collision (interval 1e-9 h)", c["status"],
                 f"{len(report['topology'])} finding(s); gap {report['topology'][0]['gap']:.1e}" if report["topology"] else "",
                 c["status"] == "non_differentiable" and bool(report["topology"])))
    # a time of maximum has no first-order derivative here
    tmax = {"id": "tmax", "role": "objective", "direction": "minimize",
            "statistic": {"kind": "metric_summary", "metric": {**metric("integral"), "metric": {"kind": "time_of_maximum", "tie": "first"}},
                          "summary": "mean"}}
    report = run(root, "refuse_time_of_maximum", request(decision("event_amount", 10.0, 500.0, "mg"), [tmax]), [100.0])
    c = report["criteria"][0]
    rows.append(("time of maximum", c["status"], c.get("reason", ""), c["status"] == "non_differentiable"))
    return rows


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main(root):
    root = Path(root).resolve()
    style.use()
    cases = []
    for dose in (25.0, 60.0, 150.0, 300.0):
        cases.append(("event_amount (shared)", f"D = {dose:g} mg", *case_amount(root, dose)))
    for a, b in ((100.0, 2.0), (60.0, 1.5)):
        cases.append(("event_amount, linear WT policy", f"(a, b) = ({a:g}, {b:g})", *case_policy(root, a, b)))
    for tau in (6.0, 9.0, 16.0):
        cases.append(("dose_interval", f"tau = {tau:g} h", *case_interval(root, tau)))
    for lag in (0.25, 1.0, 3.0):
        cases.append(("event_lag", f"lag = {lag:g} h", *case_lag(root, lag)))
    results = [(k, p, check(r, l, g)) for k, p, r, l, g in cases]
    rows = [[k, p, f"{c['value']:.6g}", ", ".join(f"{g:.6g}" for g in c["engine"]),
             ", ".join(f"{g:.6g}" for g in c["oracle"]), f"{c['rel_error']:.1e}", "yes" if c["ok"] else "**NO**"]
            for k, p, c in results]
    refused = refusals(root)
    failures = [f"{k} {p}: relative error {c['rel_error']:.2e}" for k, p, c in results if not c["ok"]]
    failures += [f"{name} was not refused" for name, _, _, ok in refused if not ok]

    fig, ax = plt.subplots(figsize=(7.5, 4))
    groups = {}
    for k, p, c in results:
        groups.setdefault(k, []).append(max(c["rel_error"], 1e-16))
    for i, (k, errs) in enumerate(groups.items()):
        ax.scatter([i] * len(errs), errs, s=45, zorder=3, color=style.SERIES[i % len(style.SERIES)])
    ax.axhline(TOL, color=style.ORANGE, ls="--", lw=1, label=f"tolerance {TOL:g}")
    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([k.replace(", ", ",\n").replace(" (", "\n(") for k in groups], fontsize=7)
    ax.set_ylabel("relative error, gradient vs closed form")
    ax.set_title("Decision-gradient error against the independent reference")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision_sensitivity/assets/gradient_error.png", dpi=140)
    plt.close(fig)

    readme = f"""# Decision sensitivities (issue #66, stage 3)

Generated by `just decision-sensitivity` (`validation/scripts/decision_sensitivity_evidence.py`).
Do not edit by hand.

A decision is *chosen*, not fitted, so its coordinates form an analysis-only block
`[model; latent; decision]` that never enters the model hash. `mantra design --sensitivities`
resolves the request at a point, seeds each bound dose field with the explicit chain-rule gradient
from the coordinates (`DecisionSeedLayout`), and lets the kernels' own event-boundary machinery
(issue #99) carry it: a moved bolus time contributes a jump term, a moved infusion its constant
forcing derivative, a moved nominal time the total-derivative correction `(f- - f+) t'`. Metric
gradients are the linear/implicit-function rules documented in
`crates/mantra-engine/src/derived_metrics/sensitivity.rs`; criterion gradients apply the chain rule
of the declared statistic to each realisation, so it is `E[loss(metric_i)]` that is differentiated,
never the loss of a mean curve.

## Reference

Twelve children (weights {WTS[0]:g}-{WTS[-1]:g} kg), the typical one-compartment first-order
absorption model of `validation/decision/`, two doses of {BASE_DOSE:g} mg 12 h apart, AUC(0-24 h)
against a target on the log-ratio scale reduced by RMSE. The reference below is a closed form
written independently of MANTRA (`cum_auc`, `conc`, and the derivative of the RMSE by the chain
rule). Requested quadrature tolerance is 1e-6, so agreement is required to {TOL:g}.

{md_table(["decision", "point", "criterion", "MANTRA gradient", "closed-form gradient", "max rel. error", "agrees"], rows)}

![gradient error](assets/gradient_error.png)

## Refusals (never smoothed, never a chosen branch)

{md_table(["criterion / situation", "status", "reason", "refused"], [[n, s, r, "yes" if ok else "**NO**"] for n, s, r, ok in refused])}

## Kernel-level evidence

`crates/mantra-engine/tests/decision_sensitivity.rs` and `decision_sensitivity_fd.rs` check the
metric gradients on the analytical one-compartment, mammillary, Michaelis-Menten, zero-order,
transit, matrix-exponential and `generic_ode` kernels against central differences of the *event
document* (the decision perturbed in the data, the metric recomputed through the unseeded path):
bolus amount, nominal time, lag, and - on the kernels that execute finite infusions - infusion
amount, duration and rate. `crates/mantra-design/tests/sensitivity.rs` covers the amount/rate/
duration consistency rule, the covariate policy chain rule and the near-collision certificate.

Known limits, all explicit refusals: threshold durations and the time of an extremum have no
gradient; a zero-order-elimination trajectory has a dose-dependent depletion kink, so the gradient
quadrature of its AUC does not converge and is reported as not differentiable; `observed_outcome`
trajectories, periodic regimens and `ode_output_integral` have no gradient path; absorption-model
`mammillary_linear` dosing is not yet decision-seeded.
"""
    (root / "validation/decision_sensitivity/README.md").write_text(readme)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print(f"{len(results)} gradient checks and {len(refused)} refusals passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
