#!/usr/bin/env python3
"""Independent analytical reference for the sampling-design slice (issue #45).

Shares no code with mantra: the sensitivities are symbolic (sympy) derivatives of the closed-form
concentration, the FIM is assembled here as N * sum_i J_i J_i^T / sigma^2 over the *log* fixed
effects (the chart mantra's IndividualExpectedFimAtEtaZero declares), and the D-optimum is found
with scipy over a plain ordered-times parameterization (no ordered-simplex chart).

Writes validation/design_sampling/reports/oracle.json.
"""
import json, math, pathlib, sys
import numpy as np
import sympy as sp
from scipy.optimize import minimize

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
fx = ROOT / "validation/design_sampling/fixtures"
N, DOSE, SIGMA, T_MAX = 24, 100.0, 0.25, 24.0
CL0, V0, KA0 = 4.0, 20.0, 1.2

t, lcl, lv, lka = sp.symbols("t lcl lv lka", real=True)
CL, V, KA = sp.exp(lcl), sp.exp(lv), sp.exp(lka)
K = CL / V
conc = {
    "oral": DOSE * KA / (V * (KA - K)) * (sp.exp(-K * t) - sp.exp(-KA * t)),
    "iv_bolus": DOSE / V * sp.exp(-K * t),
}
pars = {"oral": [lcl, lv, lka], "iv_bolus": [lcl, lv]}
point = {lcl: math.log(CL0), lv: math.log(V0), lka: math.log(KA0)}
jac = {m: sp.lambdify([t, *pars[m]], [sp.diff(conc[m], p) for p in pars[m]], "numpy") for m in conc}
pred = {m: sp.lambdify([t, *pars[m]], conc[m], "numpy") for m in conc}
pt = {m: [point[p] for p in pars[m]] for m in conc}


def fim(model, times):
    rows = np.array([jac[model](ti, *pt[model]) for ti in times], dtype=float)
    return N * rows.T @ rows / SIGMA**2


djac = {m: sp.lambdify([t, *pars[m]], [sp.diff(conc[m], p, t) for p in pars[m]], "numpy") for m in conc}


def analytic_gradient(model, times):
    """d log det G / d t_j = tr(G^-1 dG/dt_j), dG/dt_j = N/sigma^2 (J'_j J_j^T + J_j J'_j^T): exact, no differencing."""
    ginv = np.linalg.inv(fim(model, times))
    out = []
    for ti in times:
        j = np.array(jac[model](ti, *pt[model]), dtype=float)
        dj = np.array(djac[model](ti, *pt[model]), dtype=float)
        dg = N / SIGMA**2 * (np.outer(dj, j) + np.outer(j, dj))
        out.append(float(np.trace(ginv @ dg)))
    return out


def logdet(model, times):
    sign, ld = np.linalg.slogdet(fim(model, times))
    return ld if sign > 0 else -np.inf


def ordered(x):  # unconstrained -> ordered times in (0, T_MAX), via softmax increments (independent of mantra)
    z = np.append(x, 0.0)
    p = np.exp(z - z.max()); p /= p.sum()
    return np.cumsum(p)[:-1] * T_MAX


def optimum(model, k, starts=40, seed=7):
    rng = np.random.default_rng(seed)
    best, sols = None, []
    for _ in range(starts):
        x0 = rng.normal(size=k)
        r = minimize(lambda x: -logdet(model, ordered(x)), x0, method="BFGS", options={"gtol": 1e-10})
        sols.append((float(-r.fun), ordered(r.x).tolist()))
        if best is None or -r.fun > best[0]:
            best = (float(-r.fun), ordered(r.x).tolist())
    return best, sols


def grid(model, k, n):
    axis = np.linspace(T_MAX / (n + 1), T_MAX * n / (n + 1), n)
    best = (-np.inf, None)
    import itertools
    for combo in itertools.combinations(axis, k):
        v = logdet(model, combo)
        if v > best[0]:
            best = (v, list(combo))
    return best


out = {"n_subjects": N, "sigma_add": SIGMA, "t_max": T_MAX, "truth": {"CL": CL0, "V": V0, "Ka": KA0}}

# fixed-schedule FIMs, for comparison with mantra's information report
baseline = {"oral": [2.0, 6.0, 12.0], "iv_bolus": [1.0, 6.0]}
out["fixed_schedule_fim"] = {m: {"times": baseline[m], "values": fim(m, baseline[m]).tolist(),
                                 "log_det": logdet(m, baseline[m])} for m in baseline}

# oral K=3 D-optimum
(best_val, best_times), sols = optimum("oral", 3)
vals = sorted(s[0] for s in sols)
g_val, g_times = grid("oral", 3, 60)
out["oral_k3"] = {
    "optimum_times": best_times, "optimum_log_det": best_val,
    "start_values_min_max": [vals[0], vals[-1]],
    "grid_60_times": g_times, "grid_60_log_det": g_val,
    "baseline_times": baseline["oral"], "baseline_log_det": logdet("oral", baseline["oral"]),
    "d_efficiency_baseline_vs_optimum": math.exp((logdet("oral", baseline["oral"]) - best_val) / 3),
    "predicted_se_log": np.sqrt(np.diag(np.linalg.inv(fim("oral", best_times)))).tolist(),
    "predicted_se_log_baseline": np.sqrt(np.diag(np.linalg.inv(fim("oral", baseline["oral"])))).tolist(),
    "analytic_gradient_baseline": analytic_gradient("oral", baseline["oral"]),
    "analytic_gradient_optimum": analytic_gradient("oral", best_times),
    # local-optimality check: first-order condition and Hessian of the criterion at the optimum
    "gradient_at_optimum": [float((logdet("oral", np.array(best_times) + h * e) -
                                   logdet("oral", np.array(best_times) - h * e)) / (2 * h))
                            for h in [1e-5] for e in np.eye(3)],
}

# iv bolus: closed-form det and supremum. With x = (CL/V) t:  det = (N D^2/(V^2 sigma^2))^2 e^{-2(x1+x2)} (x2-x1)^2
c = (N * (DOSE / V0) ** 2 / SIGMA**2) ** 2


def iv_closed(t1, t2):
    k = CL0 / V0
    return math.log(c * math.exp(-2 * k * (t1 + t2)) * (k * (t2 - t1)) ** 2)


k = CL0 / V0
out["iv_bolus_k2"] = {
    "closed_form_log_det_baseline": iv_closed(*baseline["iv_bolus"]),
    "numeric_log_det_baseline": logdet("iv_bolus", baseline["iv_bolus"]),
    "supremum_t1": 0.0, "supremum_t2": 1.0 / k,
    "supremum_log_det": iv_closed(1e-12, 1.0 / k),
    "note": "log det is strictly decreasing in t_1, so the K=2 supremum is the boundary t_1 -> 0 (not attained on the open interval); t_2 -> V/CL",
}
p = ROOT / "validation/design_sampling/reports/oracle.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_bytes((json.dumps(out, indent=2) + "\n").encode())
print(json.dumps({k: out[k] for k in ("oral_k3", "iv_bolus_k2")}, indent=1)[:2500])

# The design request that declares this oracle's optimum as its independent reference
# (`mantra.experimental-design-request/v1alpha3`, issue #49).
SUBJECTS = [f"subject-{i}" for i in range(1, N + 1)]


def slots(times):
    return {f"slot_{i + 1}": t for i, t in enumerate(times)}


request = {
    "schema_version": "mantra.experimental-design-request/v1alpha3",
    "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                    "local_point": {"coordinates": [
                        {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                        {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                        {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
    "criterion": {"kind": "d"},
    "singularity": {"policy": "non_evaluable", "reciprocal_condition_floor": 1e-12},
    "design": {"horizon": {"start": 0.0, "end": T_MAX},
               "groups": [{"id": "all", "subjects": SUBJECTS,
                           "samples": [{"id": k, "time": t} for k, t in slots(baseline["oral"]).items()]}]},
    "search": {"starts": 8, "seed": 20260929, "max_iterations": 100, "gradient_tolerance": 1e-6,
               "start_spread": 1.0, "comparators": {"grid_points": 30, "grid_limit": 20000, "euclidean": True}},
    "references": [{"kind": "analytical",
                    "source": "validation/scripts/design_sampling_oracle.py (sympy sensitivities, scipy BFGS over softmax-ordered times)",
                    "design": {"id": "analytical_optimum",
                               "groups": [{"group": "all", "times": slots(out["oral_k3"]["optimum_times"])}]},
                    "criterion_value": out["oral_k3"]["optimum_log_det"]}],
    "simulation_estimation": {"replicates": 400, "seed": 45, "run_id": "design-sampling-v1",
                              "start_multiplier": 1.3, "max_iterations": 200, "level": 0.95},
}
(fx / "oral.design-request.json").write_bytes((json.dumps(request, indent=2) + "\n").encode())
