#!/usr/bin/env python3
"""Independent oracle for subject allocation (issue #49).

The D-criterion on the first-order Fisher-Rao information of the oral combined-error model
(`design_information_oracle.py`, sympy-exact). Three elementary designs (groups), each a fixed sample
schedule; a design allocates `N` subjects across them, `G(w) = N sum_g w_g M_g`. With no code shared with
mantra:

* the relaxed D-optimal weights by Titterington's multiplicative algorithm
  (`w_g <- w_g tr(M(w)^-1 M_g) / p`, from equal weights, to a fixed point), checked by the Kiefer-Wolfowitz
  equivalence theorem (`max_g tr(M(w)^-1 M_g) = p` at the optimum, with equality on the support);
* the same with a floor on each weight (minimum group sizes), by projected multiplicative steps on the
  floored simplex;
* every integer allocation of `N` with the minimum sizes enumerated, the best kept with its ties;
* a joint optimum of the weights and the two movable samples of each of two groups, by scipy SLSQP.

Writes `validation/design_allocation/reports/oracle.json`.
"""
import itertools
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_criteria_oracle as crit  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_allocation/reports"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {"early": [0.5, 1.0, 2.0], "middle": [2.0, 6.0, 10.0], "late": [8.0, 16.0, 24.0]}
N = 30
MIN_SIZES = {"early": 0, "middle": 0, "late": 0}
FLOORED = {"early": 0, "middle": 0, "late": 8}


def per_subject(times, fast=False):
    F, _ = crit.information(times, fast=fast)
    return F / crit.N


M = {g: per_subject(t) for g, t in GROUPS.items()}
P = next(iter(M.values())).shape[0]


def logdet(w):
    total = sum(w[g] * M[g] for g in M)
    sign, value = np.linalg.slogdet(N * total)
    return value if sign > 0 else -np.inf


def multiplicative(floors, iterations=200000, tol=1e-13):
    names = list(M)
    f = np.array([floors[g] / N for g in names])
    scale = 1.0 - f.sum()
    p = np.full(len(names), 1.0 / len(names))  # the free share, on the simplex
    for _ in range(iterations):
        w = f + scale * p
        Mi = np.linalg.inv(sum(w[k] * M[g] for k, g in enumerate(names)))
        d = np.array([np.trace(Mi @ M[g]) for g in names])
        new = p * d / (p @ d)
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    w = f + scale * p
    Mi = np.linalg.inv(sum(w[k] * M[g] for k, g in enumerate(names)))
    d = [float(np.trace(Mi @ M[g])) for g in names]
    weights = {g: float(w[k]) for k, g in enumerate(names)}
    return {"weights": weights, "value": float(logdet(weights)), "directional": dict(zip(names, d)), "p": P}


def exhaustive(floors):
    names = list(M)
    best, ties, count = None, [], 0
    for sizes in itertools.product(*[range(floors[g], N + 1) for g in names]):
        if sum(sizes) != N:
            continue
        count += 1
        w = {g: s / N for g, s in zip(names, sizes)}
        v = logdet(w)
        if best is None or v > best[0] + 1e-12 * (1 + abs(best[0])):
            best, ties = (v, list(sizes)), [list(sizes)]
        elif abs(v - best[0]) <= 1e-9 * (1 + abs(best[0])):
            ties.append(list(sizes))
    return {"sizes": dict(zip(names, best[1])), "value": float(best[0]), "ties": ties, "count": count}


def joint():
    """Two groups with three movable samples each in (0, 24), weights on the simplex: BFGS over
    softmax-ordered times and a logistic weight with the criterion's own analytic gradient."""
    T = 24.0

    def times_of(z):
        u = np.append(z, 0.0)
        p = np.exp(u - u.max())
        p /= p.sum()
        t = np.cumsum(p[:-1]) * T
        k = len(z)
        dt = np.array([[T * sum(p[i] * ((i == j) - p[j]) for i in range(m + 1)) for j in range(k)] for m in range(k)])
        return t, dt

    def objective(x):
        ta, dta = times_of(x[:3])
        tb, dtb = times_of(x[3:6])
        w = 1.0 / (1.0 + np.exp(-x[6]))
        Fa, dFa = crit.information(list(ta), fast=True)
        Fb, dFb = crit.information(list(tb), fast=True)
        Ma, Mb = Fa / crit.N, Fb / crit.N
        G = N * (w * Ma + (1 - w) * Mb)
        eig = np.linalg.eigvalsh(0.5 * (G + G.T))
        if eig[0] <= 1e-10 * eig[-1]:
            return 1e6, np.zeros(7)
        Gi = np.linalg.inv(G)
        value = np.linalg.slogdet(G)[1]
        ga = np.array([np.trace(Gi @ (N * w * d / crit.N)) for d in dFa]) @ dta
        gb = np.array([np.trace(Gi @ (N * (1 - w) * d / crit.N)) for d in dFb]) @ dtb
        gw = np.trace(Gi @ (N * (Ma - Mb))) * w * (1 - w)
        return -value, -np.concatenate([ga, gb, [gw]])

    best = None
    rng = np.random.default_rng(5)
    for k in range(8):
        x0 = np.array([-1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 0.0]) if k == 0 else rng.normal(0, 1.5, 7)
        r = minimize(objective, x0, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    ta, _ = times_of(best.x[:3])
    tb, _ = times_of(best.x[3:6])
    w = 1.0 / (1.0 + np.exp(-best.x[6]))
    # The two groups share a template and a window, so swapping their labels is the same design and
    # the optimum is attained twice; which one a start reaches is a matter of its last bits. Report it
    # with group a the smaller share.
    if w > 0.5:
        ta, tb, w = tb, ta, 1.0 - w
    return {"group_a": ta.tolist(), "group_b": tb.tolist(), "weight_a": float(w), "value": float(-best.fun)}


def main():
    out = {
        "groups": GROUPS, "total_subjects": N, "parameters": P,
        "relaxed": multiplicative(MIN_SIZES),
        "relaxed_floored": multiplicative(FLOORED), "floors": FLOORED,
        "exhaustive": exhaustive(MIN_SIZES),
        "exhaustive_floored": exhaustive(FLOORED),
        "joint": joint(),
    }
    (OUT / "oracle.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print("wrote", OUT / "oracle.json")


if __name__ == "__main__":
    main()
