#!/usr/bin/env python3
"""Geometry-aware decision optimization validation (issue #66, stage 4).

`python3 validation/scripts/decision_optimize_evidence.py .` runs every case through the real
`mantra design` CLI (strategy `optimize`/`scan`) and checks it against references written here with
no MANTRA code: a closed form for the shared target-matching dose, a Nelder-Mead search of the
independent objective for a two-coefficient weight policy, the closed-form cap of a Cmax constraint,
and a dense scan. It records iteration counts per named metric (a measurement, not a claim of
superiority), the active bound/constraint reports and the nonsmooth refusal, then regenerates
validation/decision_optimize/README.md. Exits non-zero on any disagreement.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]
TARGET = 40.0


def params(wt):
    return 4.0 * (wt / 70.0) ** 0.75, 20.0 * wt / 70.0, 1.2


def conc_unit(t, wt, tau=12.0):
    """Unit-dose concentration at t with doses at 0 and tau."""
    cl, v, ka = params(wt)
    k = cl / v
    f = lambda s: 0.0 if s <= 0 else ka / (v * (ka - k)) * (math.exp(-k * s) - math.exp(-ka * s))
    return f(t) + f(t - tau)


def cum_auc(t, wt):
    if t <= 0:
        return 0.0
    cl, v, ka = params(wt)
    k = cl / v
    return ka / (v * (ka - k)) * ((1 - math.exp(-k * t)) / k - (1 - math.exp(-ka * t)) / ka)


def unit_auc(wt):
    return cum_auc(24.0, wt) + cum_auc(12.0, wt)


def loss(doses, reduction="rmse"):
    e = [math.log(d * unit_auc(w) / TARGET) for d, w in zip(doses, WTS)]
    mse = sum(x * x for x in e) / len(e)
    return math.sqrt(mse) if reduction == "rmse" else mse


def metric(kind):
    return {"target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
            "metric": {"kind": kind}}


def auc_loss(reduction):
    return {"id": "auc", "role": "objective",
            "statistic": {"kind": "target_loss", "metric": metric("integral"), "error": "log_ratio",
                          "target": TARGET, "reduction": reduction}}


def decision(lower, upper, initial=None, policy=None):
    domain = {"kind": "continuous", "lower": lower, "upper": upper}
    if initial is not None:
        domain["initial"] = initial
    d = {"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"}, "domain": domain, "unit": "mg"}
    if policy:
        d["policy"] = policy
    return d


def request(dec, criteria, strategy):
    return {"schema_version": "mantra.decision-request/v1alpha1", "decisions": [dec], "criteria": criteria,
            "strategy": strategy}


def run(root, name, req):
    fx = root / "validation/decision_optimize/fixtures"
    (fx / f"{name}.decision-request.json").write_bytes((json.dumps(req, indent=2) + "\n").encode())
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    out = root / f"validation/decision_optimize/reports/{name}.json"
    src = "validation/decision/fixtures"
    subprocess.run([binary, "design", f"{src}/decision_oral.model.json", f"{src}/decision_oral.events.json",
                    str(fx / f"{name}.decision-request.json"), "--output", str(out)], check=True, cwd=root)
    return json.loads(out.read_text())


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


METRICS = ["euclidean_chart", "target_jacobian_pullback", "objective_gauss_newton"]


def main(root):
    root = Path(root).resolve()
    style.use()
    failures = []
    mean_log = sum(math.log(unit_auc(w)) for w in WTS) / len(WTS)
    closed = math.exp(math.log(TARGET) - mean_log)

    # A. shared dose: closed form, every metric and reduction
    rows_a, iters = [], {}
    for reduction in ("rmse", "mean_squared_error"):
        for m in METRICS:
            rep = run(root, f"shared_{reduction}_{m}", request(decision(5.0, 500.0, 20.0), [auc_loss(reduction)],
                                                               {"kind": "optimize", "metric": {"kind": m}}))
            s = rep["optimization"]["starts"][0]
            dose = s["final_point"]["dose"][0]
            err = abs(dose - closed) / closed
            ok = s["converged"] and err < 1e-5
            iters[(reduction, m)] = len(s["iterations"])
            rows_a.append([reduction, m, f"{dose:.8g}", f"{closed:.8g}", f"{err:.1e}", len(s["iterations"]), s["evaluations"], "yes" if ok else "**NO**"])
            if not ok:
                failures.append(f"shared {reduction} {m}: {dose} vs {closed}")

    # B. two-coefficient weight policy vs an independent Nelder-Mead search
    ref = 40.0
    policy = {"kind": "linear", "covariate": "WT", "reference": ref}
    starts = [{"dose": [100.0, 0.5]}]
    obj = lambda p: loss([p[0] + p[1] * (w - ref) for w in WTS]) if all(p[0] + p[1] * (w - ref) > 0 for w in WTS) else 1e9
    nm = minimize(obj, [100.0, 0.5], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000})
    rows_b = []
    for m in METRICS:
        rep = run(root, f"policy_{m}", request(decision(1.0, 500.0, policy=policy), [auc_loss("rmse")],
                                                {"kind": "optimize", "metric": {"kind": m}, "starts": starts, "max_iterations": 200}))
        s = rep["optimization"]["starts"][0]
        val = s["cost"]
        ok = s["converged"] and abs(val - nm.fun) < 1e-7 * max(1.0, nm.fun)
        rows_b.append([m, ", ".join(f"{x:.5g}" for x in s["final_point"]["dose"]), f"{val:.9g}",
                       ", ".join(f"{x:.5g}" for x in nm.x), f"{nm.fun:.9g}", len(s["iterations"]), "yes" if ok else "**NO**"])
        if not ok:
            failures.append(f"policy {m}: cost {val} vs Nelder-Mead {nm.fun} ({s['reason']})")

    # C. hard constraint: cap of the mean-of-children Cmax
    cap = 3.0
    cmax_unit = [minimize_scalar(lambda t: -conc_unit(t, w), bounds=(0.0, 24.0), method="bounded", options={"xatol": 1e-10}) for w in WTS]
    unit_max = max(-r.fun for r in cmax_unit)
    d_cap = cap / unit_max
    d_expected = min(closed, d_cap)
    cap_c = {"id": "cmax_cap", "role": "hard_constraint", "relation": "<=", "bound": cap,
             "statistic": {"kind": "metric_summary", "summary": "maximum", "metric": metric("maximum")}}
    rep = run(root, "constrained", request(decision(0.5, 500.0, 1.0), [auc_loss("rmse"), cap_c], {"kind": "optimize"}))
    s = rep["optimization"]["starts"][0]
    dose_c = s["final_point"]["dose"][0]
    margin = rep["candidates"][s["candidate"]]["criteria"][1]["margin"]
    ok_c = (s["constraint_limited"] and 0 <= margin < 1e-3 * cap and abs(dose_c - d_cap) / d_cap < 1e-3
            and dose_c < closed)
    if not ok_c:
        failures.append(f"constrained: dose {dose_c}, cap dose {d_cap}, margin {margin}, limited {s['constraint_limited']}")

    # D. domain bound active
    rep = run(root, "bound", request(decision(5.0, 20.0, 10.0), [auc_loss("rmse")], {"kind": "optimize"}))
    sb = rep["optimization"]["starts"][0]
    ok_d = len(sb["active_bounds"]) == 1 and sb["active_bounds"][0]["bound"] == "upper" and sb["active_bounds"][0]["gradient"] < 0
    if not ok_d:
        failures.append(f"bound: {sb['active_bounds']}")

    # E. scan comparator
    rep = run(root, "scan_check", request(decision(5.0, 500.0, 20.0), [auc_loss("rmse")],
                                          {"kind": "optimize", "verify_scan": {"points_per_axis": 200}}))
    chk = rep["optimization"]["scan_check"]
    opt_cost = rep["optimization"]["starts"][0]["cost"]
    ok_e = chk["optimum_at_least_as_good"] and abs(opt_cost - loss([closed] * len(WTS))) < 1e-8
    if not ok_e:
        failures.append(f"scan check: {chk}")

    # F. nonsmooth objective
    tmax = {"id": "tmax", "role": "objective", "direction": "minimize",
            "statistic": {"kind": "metric_summary", "summary": "mean",
                          "metric": {"target": {"endpoint": "DV"},
                                     "trajectory": {"kind": "sampled_prediction",
                                                    "times": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 13.0, 16.0, 24.0],
                                                    "interpolation": "linear_trapezoid", "event_side": "after"},
                                     "metric": {"kind": "time_of_maximum", "tie": "first"}}}}
    rep = run(root, "nonsmooth", request(decision(5.0, 500.0, 20.0), [tmax], {"kind": "optimize"}))
    sf = rep["optimization"]["starts"][0]
    ok_f = sf["reason"] == "not_differentiable" and not sf["converged"]
    if not ok_f:
        failures.append(f"nonsmooth: {sf['reason']}")

    # Figure: loss curve, scan points, optimum, cap
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    grid = np.geomspace(5, 500, 400)
    ax[0].plot(grid, [loss([d] * len(WTS)) for d in grid], color=style.TEXT_MUTED, lw=1.2, label="independent loss(D)")
    ax[0].axvline(closed, color=style.TEAL, lw=1.2, label=f"closed-form optimum {closed:.2f} mg")
    ax[0].axvline(d_cap, color=style.ORANGE, ls="--", lw=1.2, label=f"Cmax cap {d_cap:.2f} mg")
    ax[0].scatter([dose_c], [loss([dose_c] * len(WTS))], color=style.PINK, zorder=3, label="constrained MANTRA optimum")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("shared dose (mg)")
    ax[0].set_ylabel("RMSE of log(AUC / target)")
    ax[0].set_title("Optimum, cap and the independent loss")
    ax[0].grid(True)
    ax[0].legend(fontsize=7)
    width = 0.35
    for i, reduction in enumerate(("rmse", "mean_squared_error")):
        ax[1].bar(np.arange(3) + i * width, [iters[(reduction, m)] for m in METRICS], width, label=reduction, color=style.SERIES[i])
    ax[1].set_xticks(np.arange(3) + width / 2)
    ax[1].set_xticklabels([m.replace("_", "\n") for m in METRICS], fontsize=7)
    ax[1].set_ylabel("trust-region iterations")
    ax[1].set_title("Iterations by named metric (measurement)")
    ax[1].grid(True, axis="y")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "validation/decision_optimize/assets/optimization.png", dpi=140)
    plt.close(fig)

    readme = f"""# Geometry-aware decision optimization (issue #66, stage 4)

Generated by `just decision-optimize` (`validation/scripts/decision_optimize_evidence.py`). Do not
edit by hand.

`strategy: optimize` builds a product manifold from the declared continuous domains (a logit chart
per bounded coordinate, a real chart per covariate-policy coefficient), takes the certified decision
gradient of stage 3, and runs the objective-generic Riemannian trust region of
`crates/mantra-fit/src/rtr_core.rs` (the *same* Steihaug-Toint tCG, agreement ratio, radius rule and
plateau rule the population fitter uses; the fitter itself is untouched). The trust-region metric is
named by construction (`euclidean_chart`, `target_jacobian_pullback`, `objective_gauss_newton`); none
is "the FIM": a decision is chosen, not estimated. A hard constraint is a trial-acceptance condition,
never a hidden penalty; a nonsmooth criterion stops the run with `not_differentiable`.

The reference is the same twelve-child one-compartment scenario as `validation/decision/`, two doses
12 h apart, AUC(0-24 h) against a target of {TARGET:g} on the log-ratio scale.

## A. Shared dose against the closed form

Minimising the RMSE (or mean square) of `ln(D A_i / T)` over a shared `D` has the closed form
`ln D* = ln T - mean(ln A_i)`, `A_i` the unit-dose AUC of child `i`, computed independently here.

{md_table(["reduction", "metric", "MANTRA dose (mg)", "closed form (mg)", "rel. error", "iterations", "evaluations", "agrees"], rows_a)}

The iteration counts are a measurement on a one-dimensional problem, where the metric only rescales
the trust radius; they are not a claim that one metric is better.

## B. Weight policy `a + b (WT - {ref:g})` against an independent search

Two coefficients (a real chart), start `(100, 0.5)`. The reference is SciPy's Nelder-Mead on the
independent objective, so no algorithm is shared.

{md_table(["metric", "MANTRA (a, b)", "MANTRA loss", "Nelder-Mead (a, b)", "Nelder-Mead loss", "iterations", "agrees"], rows_b)}

## C. A hard constraint

Objective as above with `max-over-children Cmax <= {cap:g}` declared a hard constraint. The cap on a shared dose is `{cap:g} / max_i(Cmax_i per mg)` =
{d_cap:.6g} mg (per-mg Cmax found by an independent bounded scalar search), below the unconstrained
optimum {closed:.6g} mg, so the constrained answer sits on the cap.

{md_table(["quantity", "MANTRA", "reference"], [["dose (mg)", f"{dose_c:.6g}", f"{d_cap:.6g} (cap)"], ["margin to the cap", f"{margin:.3e}", ">= 0"], ["stopped constraint-limited", s["constraint_limited"], "true"], ["active constraints reported", ", ".join(s["active_constraints"]) or "none within 1e-6", "cmax_cap"]])}

## D. A domain bound

Domain capped at 20 mg while the target needs {closed:.1f} mg: the optimum is the upper bound and the
report carries the natural-gradient KKT sign - `{json.dumps(sb["active_bounds"])}`.

## E. Scan comparator

A 200-point scan of the same box through the ordinary value-only candidate evaluator; the optimizer's
cost {opt_cost:.10g} is no worse than the best scan point ({chk["best_scan_cost"]:.10g}), and equals the
closed-form loss to 1e-8.

## F. Refusal

A `time_of_maximum` objective on a sampled schedule (piecewise constant in the decision) has no first-order gradient; the run stops with reason
`{sf["reason"]}` (`{sf["detail"]}`) instead of smoothing or picking a branch.

![optimization](assets/optimization.png)
"""
    (root / "validation/decision_optimize/README.md").write_bytes(readme.encode())
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print("decision optimization evidence agrees with every independent reference")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
