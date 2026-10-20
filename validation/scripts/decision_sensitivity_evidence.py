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
import numpy as np
from scipy.optimize import brentq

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


def run(root, name, req, point, events="decision_oral.events.json"):
    fx = root / "validation/decision_sensitivity/fixtures"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(req, indent=2) + "\n").encode())
    (fx / f"{name}.point.json").write_bytes((json.dumps({"d": point}) + "\n").encode())
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    out = root / f"validation/decision_sensitivity/reports/{name}.json"
    src = "validation/decision/fixtures"
    events_path = f"{src}/{events}" if events == "decision_oral.events.json" else f"validation/decision_sensitivity/fixtures/{events}"
    subprocess.run([binary, "design", f"{src}/decision_oral.model.json", events_path,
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


DUR_THRESHOLD = 1.5  # mg/L: entered and left inside the window for every child


def unit_curve(t, wt, tau):
    """Concentration, first and second time derivatives of a unit dose at 0 plus one at tau."""
    cl, v, ka = params(wt)
    k = cl / v
    scale = ka / (v * (ka - k))

    def one(x, order):
        if x <= 0:
            return 0.0
        return scale * ((-k) ** order * math.exp(-k * x) - (-ka) ** order * math.exp(-ka * x))

    return tuple(one(t, o) + one(t - tau, o) for o in (0, 1, 2))


def region_roots(wt, dose, tau):
    """Roots of dose*u(t) - threshold on (0, 24) with the sign of the crossing, by bracketed
    root finding on a fine grid (no MANTRA code)."""
    grid = np.linspace(1e-6, 24.0, 24001)
    f = [dose * unit_curve(t, wt, tau)[0] - DUR_THRESHOLD for t in grid]
    roots = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], f[:-1], f[1:]):
        if fa * fb < 0:
            roots.append((brentq(lambda t: dose * unit_curve(t, wt, tau)[0] - DUR_THRESHOLD, a, b, xtol=1e-13),
                          fb > 0))
    return roots


def duration_above(wt, dose, tau):
    """Time above the threshold in [0, 24] (the trajectory starts below it)."""
    roots = region_roots(wt, dose, tau)
    total = 0.0
    for i, (t, rising) in enumerate(roots):
        total += (24.0 - t) if rising and i == len(roots) - 1 else 0.0
        if not rising:
            total += t - roots[i - 1][0]
    return total


def duration_gradients(wt, dose, tau):
    """d duration / d dose and / d tau by the implicit-function rule at every root:
    a rising root adds -dt_c, a falling root adds +dt_c, with dt_c = -(dC/dx)/(dC/dt)."""
    d_dose = d_tau = 0.0
    for t, rising in region_roots(wt, dose, tau):
        c, c1, _ = unit_curve(t, wt, tau)
        cl, v, ka = params(wt)
        k = cl / v
        scale = ka / (v * (ka - k))
        x = t - tau
        dc_dtau = 0.0 if x <= 0 else -scale * (-k * math.exp(-k * x) + ka * math.exp(-ka * x))
        sign = -1.0 if rising else 1.0
        d_dose += sign * -c / (dose * c1)
        d_tau += sign * -(dose * dc_dtau) / (dose * c1)
    return d_dose, d_tau


def duration_criterion():
    return {"id": "hours_above", "role": "objective", "direction": "minimize",
            "statistic": {"kind": "metric_summary", "summary": "mean",
                          "metric": {**metric("integral"),
                                     "metric": {"kind": "duration_above", "threshold": DUR_THRESHOLD,
                                                "boundary": "strict"}}}}


def case_duration_amount(root, dose):
    report = run(root, f"duration_amount_{dose:g}",
                 request(decision("event_amount", 10.0, 500.0, "mg"), [duration_criterion()]), [dose])
    tau = 12.0
    value = sum(duration_above(w, dose, tau) for w in WTS) / len(WTS)
    return report, value, [sum(duration_gradients(w, dose, tau)[0] for w in WTS) / len(WTS)]


def case_duration_interval(root, tau):
    report = run(root, f"duration_interval_{tau:g}",
                 request(decision("dose_interval", 2.0, 23.0, "h"), [duration_criterion()]), [tau])
    value = sum(duration_above(w, BASE_DOSE, tau) for w in WTS) / len(WTS)
    return report, value, [sum(duration_gradients(w, BASE_DOSE, tau)[1] for w in WTS) / len(WTS)]


def tmax_of(wt, tau):
    """Time of the global maximum on [0, 24] and its interior stationarity, by root finding on the
    derivative of the closed-form curve."""
    grid = np.linspace(1e-6, 24.0, 24001)
    values = [unit_curve(t, wt, tau)[0] for t in grid]
    i = int(np.argmax(values))
    return brentq(lambda t: unit_curve(t, wt, tau)[1], grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], xtol=1e-13)


def case_tmax_interval(root, tau):
    """Mean time of maximum against the dose interval: d t*/d tau = u''(t*-tau)/(u''(t*)+u''(t*-tau))
    from differentiating the stationarity condition C'(t*) = 0 (a second-derivative rule the engine
    estimates from an interpolant, so this is the independent check of that estimate)."""
    tmax = {"id": "tmax", "role": "objective", "direction": "minimize",
            "statistic": {"kind": "metric_summary", "summary": "mean",
                          "metric": {**metric("integral"), "metric": {"kind": "time_of_maximum", "tie": "first"}}}}
    report = run(root, f"tmax_interval_{tau:g}", request(decision("dose_interval", 2.0, 23.0, "h"), [tmax]), [tau])
    value = grad = 0.0
    for w in WTS:
        t = tmax_of(w, tau)
        cl, v, ka = params(w)
        k = cl / v
        scale = ka / (v * (ka - k))
        u2 = lambda x: scale * (k * k * math.exp(-k * x) - ka * ka * math.exp(-ka * x)) if x > 0 else 0.0
        value += t
        grad += u2(t - tau) / (u2(t) + u2(t - tau))
    return report, value / len(WTS), [grad / len(WTS)]


REGIMEN_EVENTS = "regimen.events.json"
REGIMEN_WINDOW = 12.0


def write_regimen_events(root):
    """The decision_oral scenario with its dose records removed: a regimen replaces the dosing."""
    src = json.loads((root / "validation/decision/fixtures/decision_oral.events.json").read_text())
    src["records"] = [r for r in src["records"] if r["kind"] != "dose"]
    (root / "validation/decision_sensitivity/fixtures" / REGIMEN_EVENTS).write_bytes((json.dumps(src, indent=2) + "\n").encode())


def regimen(amount, period):
    return {"cycle": [{"kind": "dose", "offset": 0.0, "administration": "extravascular", "amount": amount}],
            "period": period,
            "burn_in": {"kind": "periodic_convergence", "absolute_tolerance": 1e-12,
                        "relative_tolerance": 1e-12, "consecutive_cycles": 2, "maximum_cycles": 400}}


def regimen_loss(reg):
    window = {"kind": "continuous_prediction", "window": {"start": 0.0, "end": REGIMEN_WINDOW},
              "event_side": "after", "end_event_side": "before"}
    return {"id": "auc_loss", "role": "objective",
            "statistic": {"kind": "target_loss",
                          "metric": {"target": {"endpoint": "DV"}, "trajectory": window,
                                     "metric": {"kind": "integral"}, "regimen": reg},
                          "error": "log_ratio", "target": 40.0, "reduction": "rmse"}}


def steady_auc(wt, tau, window):
    """Steady-state AUC over [0, window] of a unit dose repeated every tau, and its tau-derivative:
    the two exponentials of first-order absorption sum to geometric series in tau."""
    cl, v, ka = params(wt)
    k = cl / v
    scale = ka / (v * (ka - k))

    def part(rate):
        decay = math.exp(-rate * tau)
        num = 1.0 - math.exp(-rate * window)
        return num / (rate * (1.0 - decay)), -num * decay / (1.0 - decay) ** 2

    (e, de), (a, da) = part(k), part(ka)
    return scale * (e - a), scale * (de - da)


def rmse_gradient(aucs):
    errors = [math.log(a / 40.0) for a, _ in aucs]
    loss = rmse(errors)
    return loss, sum(e * da / a for e, (a, da) in zip(errors, aucs)) / (len(aucs) * loss)


def case_regimen_amount(root, dose):
    report = run(root, f"regimen_amount_{dose:g}",
                 request({**decision("event_amount", 10.0, 500.0, "mg"), "selector": {"kind": "regimen_action", "index": 0}},
                         [regimen_loss(regimen(100.0, 12.0))]), [dose], REGIMEN_EVENTS)
    loss, grad = rmse_gradient([(dose / params(w)[0], 1.0 / params(w)[0]) for w in WTS])
    return report, loss, [grad]


def case_regimen_period(root, tau):
    dose = 100.0
    report = run(root, f"regimen_period_{tau:g}",
                 request({**decision("dose_interval", 6.0, 24.0, "h"), "selector": {"kind": "regimen_period"}},
                         [regimen_loss(regimen(dose, 12.0))]), [tau], REGIMEN_EVENTS)
    loss, grad = rmse_gradient([tuple(dose * x for x in steady_auc(w, tau, REGIMEN_WINDOW)) for w in WTS])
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
    # the time of a *sampled* extremum is piecewise constant in the decision
    sampled = {"kind": "sampled_prediction", "times": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 13.0, 16.0, 24.0],
               "interpolation": "linear_trapezoid", "event_side": "after"}
    tmax = {"id": "tmax", "role": "objective", "direction": "minimize",
            "statistic": {"kind": "metric_summary",
                          "metric": {"target": {"endpoint": "DV"}, "trajectory": sampled,
                                     "metric": {"kind": "time_of_maximum", "tie": "first"}},
                          "summary": "mean"}}
    report = run(root, "refuse_sampled_time_of_maximum", request(decision("event_amount", 10.0, 500.0, "mg"), [tmax]), [100.0])
    c = report["criteria"][0]
    rows.append(("time of maximum, sampled schedule", c["status"], c.get("reason", ""), c["status"] == "non_differentiable"))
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
    for dose in (60.0, 150.0):
        cases.append(("mean hours above threshold, event_amount", f"D = {dose:g} mg", *case_duration_amount(root, dose)))
    for tau in (9.0, 12.0):
        cases.append(("mean hours above threshold, dose_interval", f"tau = {tau:g} h", *case_duration_interval(root, tau)))
    for tau in (9.0, 12.0):
        cases.append(("mean time of maximum, dose_interval", f"tau = {tau:g} h", *case_tmax_interval(root, tau)))
    write_regimen_events(root)
    for dose in (60.0, 150.0):
        cases.append(("steady-state regimen amount", f"D = {dose:g} mg", *case_regimen_amount(root, dose)))
    for tau in (8.0, 10.0, 16.0):
        cases.append(("steady-state regimen period", f"tau = {tau:g} h", *case_regimen_period(root, tau)))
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

A decision can also bind into a periodic **regimen** (`regimen_action`, `regimen_period`
selectors), whose cycle replaces the scenario's dosing: `event_amount`/`event_time`/`event_lag`/
`infusion_rate`/`infusion_duration` write a field of one cycle action and `dose_interval` writes the
period, one shared value for the whole population. Every metric is read in the analysed cycle's own
frame, so the earlier cycles' doses move by `(k - analysed)` times the period's gradient while the
analysed cycle's actions move only by their own; under `periodic_convergence` the gradient is taken
from the first cycle where it is itself periodic under the burn-in's tolerances, and refused if it
never is. The rows "steady-state regimen amount/period" check this against the closed-form
steady-state AUC (a sum of geometric series in the period), with the analysed window a fixed 12 h.

Threshold durations and the time of a continuous-trajectory extremum are differentiable where
their local rule holds: a duration moves by the time-gradient of each crossing of the threshold
(`-dt_c` entering the region, `+dt_c` leaving it, the same implicit-function rule as a first
crossing; a jump across a moving event moves with that event), and the time of an interior
stationary extremum by `-(d(dy/dt)/d delta)/(d2y/dt2)`, whose two time derivatives come from a
degree-4 interpolant whose spacing is halved until successive estimates agree. Refused: a
crossing on a window edge, a run of samples on the threshold, coincident moving events at a
jump crossing, an extremum sitting on an event or window edge (a boundary value, as an IV bolus
peak is) and a sampled-schedule extremum time.

Also refused: a sampled or observed sample sitting on an event a decision moves (the sample flips between the states before and after the event, so its value is not continuous in the decision). The sampled `linear_up_log_down` integral is differentiated with the exact partials of its log mean (checked against central differences in `decision_sensitivity_fd.rs`).

Known limits, all explicit refusals: a zero-order-elimination trajectory has a dose-dependent depletion kink, so the gradient
quadrature of its AUC does not converge and is reported as not differentiable;
`ode_output_integral` changes only the quadrature of an integral's value; its decision gradient is the adaptive quadrature of each gradient component. A transit-dosed `generic_ode` carries the decision
through its dose history's time-varying input-rate forcing (checked against central differences of
the document in `decision_sensitivity_fd.rs`; moving a dose time or lag needs shape `n >= 2`). An `observed_outcome` trajectory is differentiated
pathwise at fixed noise draws (Gaussian-family and lognormal errors; checked against central
differences of the document on the same stream in `decision_sensitivity_fd.rs`); censoring and
discrete residual families are refused.
"""
    (root / "validation/decision_sensitivity/README.md").write_bytes(readme.encode())
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print(f"{len(results)} gradient checks and {len(refused)} refusals passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
