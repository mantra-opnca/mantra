#!/usr/bin/env python3
"""Independent oracle for the aggregation of a design criterion over worlds (issue #49).

The oral combined-error model's first-order Fisher-Rao information (`design_information_oracle.py`,
sympy jets) at each world's parameters, for a group of `N = 24` subjects with four samples in
`(0, 24)` h, and the D-criterion (or the components named below). With no code shared with mantra:

* worlds: a tensor Gauss-Hermite rule on independent normal priors on `log CL` (sd 0.3) and `log Ka`
  (sd 0.5), three nodes each, from numpy's `hermegauss` (probabilists' polynomials); and three Ka
  scenarios (`0.5x`, `1x`, `2x`) with equal weights;
* Bayesian expected utility `sum_s w_s Phi_s` and the criterion of the expected information
  `Phi(sum_s w_s G_s)`, with their time derivatives, optimized by BFGS over softmax-ordered times;
* robust minimax efficiency: each world's own D-optimum (its reference), then
  `max_xi min_s exp((Phi_s - ref_s) / p)` by SLSQP in epigraph form over the plain times;
* CVaR of the worst `alpha = 0.25` weight share of the quadrature worlds by the Rockafellar-Uryasev
  representation `max_eta eta - (1/alpha) sum_s w_s (eta - Phi_s)_+` (not a sort), optimized by SLSQP
  with an auxiliary variable per world;
* a compound criterion `0.5 ln Eff_D + 0.5 ln Eff_c` (D on everything, c on `log CL` after the Schur
  complement over the nuisance coordinates), each efficiency against its own optimum.

Writes `validation/design_worlds/reports/oracle.json`.
"""
import json
import pathlib
import sys

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_criteria_oracle as crit  # noqa: E402
import design_information_oracle as info  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_worlds/reports"
OUT.mkdir(parents=True, exist_ok=True)
N, T, K = crit.N, crit.T_MAX, 4
BASELINE = crit.BASELINE
VALUES = crit.VALUES
P = len(crit.OPERATOR_LABELS)
D_SPEC = {"chart": "operator", "treatment": "full", "interest": None, "base": "d"}
C_SPEC = {"chart": "operator", "treatment": "schur", "interest": crit.FIXED, "base": "c", "contrast": [1.0, 0.0, 0.0]}


def quadrature_worlds():
    x, w = hermegauss(3)
    w = w / w.sum()
    out = []
    for i, (xa, wa) in enumerate(zip(x, w)):
        for j, (xb, wb) in enumerate(zip(x, w)):
            out.append({"CL": float(VALUES["CL"] * np.exp(0.3 * xa)), "Ka": float(VALUES["Ka"] * np.exp(0.5 * xb)),
                        "weight": float(wa * wb)})
    return out


def scenario_worlds():
    return [{"id": f"ka_{m}", "Ka": VALUES["Ka"] * m, "weight": 1.0 / 3.0} for m in (0.5, 1.0, 2.0)]


def information(world, times, fast=True):
    point = [np.log(world.get(k, VALUES[k])) for k in ("CL", "V", "Ka")]
    rows = info.jets(crit.C, crit.E, crit.F_EXPR, point, list(times), fast=fast)
    F, dF = info.subject_terms(rows, "combined_normal", crit.SIG, crit.OMEGA, False, "full")
    return N * F, [N * d for d in dF]


def well_conditioned(F):
    eig = np.linalg.eigvalsh(0.5 * (F + F.T))
    return eig[0] > 1e-10 * eig[-1]


def softmax_times(z):
    u = np.append(z, 0.0)
    p = np.exp(u - u.max())
    p /= p.sum()
    k = len(z)
    t = np.cumsum(p[:-1]) * T
    dt = np.array([[T * sum(p[i] * ((i == j) - p[j]) for i in range(m + 1)) for j in range(k)] for m in range(k)])
    return t, dt


def bfgs(value_and_gradient, starts=8, seed=11):
    """Maximize a smooth criterion of the times over softmax-ordered times."""
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        z0 = rng.normal(0, 1.0, K) if s else np.zeros(K)

        def objective(z):
            t, dt = softmax_times(z)
            out = value_and_gradient(t)
            if out is None:
                return 1e6, np.zeros(K)
            v, g = out
            return -v, -(np.asarray(g) @ dt)

        r = minimize(objective, z0, jac=True, method="BFGS", options={"gtol": 1e-11, "maxiter": 3000})
        if best is None or r.fun < best[0]:
            best = (r.fun, softmax_times(r.x)[0].tolist())
    return {"value": -best[0], "times": best[1]}


def world_criteria(worlds, times, spec=D_SPEC):
    values, grads = [], []
    for w in worlds:
        F, dF = information(w, times)
        if not well_conditioned(F):
            return None
        v, g = crit.criterion(spec, F, dF)
        values.append(v)
        grads.append(np.asarray(g))
    return np.array(values), np.array(grads)


def expected_utility(worlds):
    weights = np.array([w["weight"] for w in worlds])

    def f(times):
        out = world_criteria(worlds, times)
        if out is None:
            return None
        v, g = out
        return float(weights @ v), weights @ g
    return f


def criterion_of_expected_information(worlds):
    weights = np.array([w["weight"] for w in worlds])

    def f(times):
        parts = [information(w, times) for w in worlds]
        F = sum(wt * p[0] for wt, p in zip(weights, parts))
        if not well_conditioned(F):
            return None
        dF = [sum(wt * p[1][k] for wt, p in zip(weights, parts)) for k in range(len(times))]
        return crit.criterion(D_SPEC, F, dF)
    return f


def epigraph(worlds, kind, alpha=None, references=None, starts=16, seed=13, seeds=()):
    """SLSQP over the plain times (bounded and ordered) with epigraph variables: minimax efficiency
    (`max s, s <= Eff_s`) or Rockafellar-Uryasev CVaR (`max eta - sum w u / alpha, u >= eta - Phi_s, u >= 0`)."""
    S = len(worlds)
    weights = np.array([w["weight"] for w in worlds])
    cache = {}

    def at(t):
        key = tuple(np.round(t, 15))
        if key not in cache:
            cache[key] = world_criteria(worlds, t)
        return cache[key]

    def utilities(t):
        out = at(t)
        if out is None:
            return np.full(S, -1e3), np.zeros((S, K))
        v, g = out
        if kind == "minimax":
            e = np.exp((v - references) / P)
            return e, e[:, None] * g / P
        return v, g

    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        # The baseline, the declared seed designs (other rules' oracle optima), then random designs.
        fixed = [BASELINE] + [list(x) for x in seeds]
        t0 = np.array(fixed[s]) if s < len(fixed) else np.sort(rng.uniform(0.1, 23.9, K))
        u0, _ = utilities(t0)
        if kind == "minimax":
            x0 = np.append(t0, u0.min() - 1e-3)
            obj = lambda x: (-x[K], np.append(np.zeros(K), -1.0))
            cons = [{"type": "ineq", "fun": lambda x: utilities(x[:K])[0] - x[K],
                     "jac": lambda x: np.hstack([utilities(x[:K])[1], -np.ones((S, 1))])}]
        else:
            eta0 = np.quantile(u0, alpha)
            x0 = np.concatenate([t0, [eta0], np.maximum(0, eta0 - u0)])

            def obj(x):
                g = np.zeros(K + 1 + S)
                g[K] = -1.0
                g[K + 1:] = weights / alpha
                return -(x[K] - weights @ x[K + 1:] / alpha), g
            cons = [{"type": "ineq", "fun": lambda x: x[K + 1:] - (x[K] - utilities(x[:K])[0]),
                     "jac": lambda x: np.hstack([utilities(x[:K])[1], -np.ones((S, 1)), np.eye(S)])},
                    {"type": "ineq", "fun": lambda x: x[K + 1:],
                     "jac": lambda x: np.hstack([np.zeros((S, K + 1)), np.eye(S)])}]
        order = {"type": "ineq", "fun": lambda x: np.diff(x[:K]) - 1e-6,
                 "jac": lambda x: np.hstack([np.diff(np.eye(K), axis=0), np.zeros((K - 1, len(x) - K))])}
        bounds = [(1e-6, T - 1e-6)] * K + [(None, None)] * (len(x0) - K)
        r = minimize(lambda x: obj(x)[0], x0, jac=lambda x: obj(x)[1], method="SLSQP", bounds=bounds,
                     constraints=cons + [order], options={"ftol": 1e-14, "maxiter": 2000})
        t = np.sort(r.x[:K])
        u, _ = utilities(t)
        value = float(u.min()) if kind == "minimax" else cvar(u, weights, alpha)
        if best is None or value > best["value"]:
            best = {"value": value, "times": t.tolist()}
    return best


def soft_minimum(values, gradients, tau):
    """`-tau ln sum exp(-x/tau)` (scipy's logsumexp) and its gradient, the softmax-weighted gradients."""
    value = -tau * logsumexp(-values / tau)
    weights = np.exp(-(values - values.min()) / tau)
    weights /= weights.sum()
    return float(value), (weights @ gradients).tolist()


def smoothed_tail(values, gradients, weights, alpha, tau):
    """Rockafellar-Uryasev with the hinge replaced by `tau ln(1 + e^(z/tau))`: the maximizing eta by
    Brent's method on `sum w sigma((eta - x)/tau) = alpha`, then the envelope-theorem gradient."""
    mass = lambda eta: weights @ expit((eta - values) / tau) - alpha
    eta = brentq(mass, values.min() - 60 * tau, values.max() + 60 * tau, xtol=1e-15, rtol=1e-15, maxiter=500)
    value = eta - weights @ (tau * np.logaddexp(0.0, (eta - values) / tau)) / alpha
    coefficients = weights * expit((eta - values) / tau) / alpha
    return float(value), (coefficients @ gradients).tolist()


def cvar(values, weights, alpha):
    """Rockafellar-Uryasev: max over eta of eta - (1/alpha) sum w (eta - v)_+, attained at a world's value."""
    return float(max(eta - weights @ np.maximum(0.0, eta - values) / alpha for eta in values))


def evaluate(name, times):
    """The oracle's own value of the rule `name` at a design found elsewhere."""
    quad, scen = quadrature_worlds(), scenario_worlds()
    if name == "robust_cvar":
        v, _ = world_criteria(quad, times)
        return cvar(v, np.array([w["weight"] for w in quad]), 0.25)
    raise ValueError(name)


def main():
    quad, scen = quadrature_worlds(), scenario_worlds()
    local = [{"weight": 1.0}]
    out = {"baseline": BASELINE, "parameters": P, "quadrature_worlds": quad, "scenario_worlds": scen, "cases": {}}

    def record(name, f, worlds_value):
        v, g = f(BASELINE)
        out["cases"][name] = {"baseline_value": float(v), "baseline_gradient": [float(x) for x in g]}
        out["cases"][name]["optimum"] = worlds_value()

    record("local", expected_utility(local), lambda: bfgs(expected_utility(local)))
    record("bayesian_expected_utility", expected_utility(quad), lambda: bfgs(expected_utility(quad)))
    record("bayesian_criterion_of_expected_information", criterion_of_expected_information(quad),
           lambda: bfgs(criterion_of_expected_information(quad)))

    # Minimax: each scenario's own D-optimum is its reference.
    refs = []
    for w in scen:
        o = bfgs(expected_utility([dict(w, weight=1.0)]))
        refs.append(o)
    references = np.array([r["value"] for r in refs])
    out["minimax_references"] = refs
    v, g = world_criteria(scen, BASELINE)
    eff = np.exp((v - references) / P)
    sv, sg = soft_minimum(eff, eff[:, None] * g / P, 0.001)
    out["cases"]["robust_minimax_efficiency"] = {
        "baseline_value": float(eff.min()), "baseline_efficiencies": eff.tolist(),
        "baseline_surrogate": {"value": sv, "gradient": sg, "temperature": 0.001},
        "optimum": epigraph(scen, "minimax", references=references,
                            seeds=[r["times"] for r in refs])}
    opt = out["cases"]["robust_minimax_efficiency"]["optimum"]
    v, _ = world_criteria(scen, opt["times"])
    opt["efficiencies"] = np.exp((v - references) / P).tolist()

    alpha = 0.25
    weights = np.array([w["weight"] for w in quad])
    v, g = world_criteria(quad, BASELINE)
    surrogate_value, surrogate_gradient = smoothed_tail(v, g, weights, alpha, 0.001)
    seeds = [out["cases"][k]["optimum"]["times"] for k in
             ("local", "bayesian_expected_utility", "bayesian_criterion_of_expected_information")]
    out["cases"]["robust_cvar"] = {"alpha": alpha, "baseline_value": cvar(v, weights, alpha),
                                   "baseline_surrogate": {"value": surrogate_value, "gradient": surrogate_gradient,
                                                          "temperature": 0.001},
                                   "baseline_world_values": v.tolist(),
                                   "optimum": epigraph(quad, "cvar", alpha=alpha, seeds=seeds)}

    # Compound: D and c on log CL, each against its own optimum.
    ref_d = bfgs(expected_utility(local))["value"]

    def c_value(times):
        F, dF = information({}, times)
        if not well_conditioned(F):
            return None
        return crit.criterion(C_SPEC, F, dF)
    ref_c = bfgs(c_value)["value"]

    def compound(times):
        F, dF = information({}, times)
        if not well_conditioned(F):
            return None
        vd, gd = crit.criterion(D_SPEC, F, dF)
        vc, gc = crit.criterion(C_SPEC, F, dF)
        value = 0.5 * (vd - ref_d) / P + 0.5 * (np.log(-ref_c) - np.log(-vc))
        gradient = 0.5 * np.asarray(gd) / P - 0.5 * np.asarray(gc) / vc
        return value, gradient
    out["compound_references"] = {"d": ref_d, "c_log_cl": ref_c}
    record("compound", compound, lambda: bfgs(compound))
    (OUT / "oracle.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print("wrote", OUT / "oracle.json")


if __name__ == "__main__":
    main()
