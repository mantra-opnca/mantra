#!/usr/bin/env python3
"""Independent oracle for the design information operators (issue #49).

Shares no code or algorithm with mantra:

* the one-compartment oral concentration in closed form, written here, with exponential IIV on
  CL, V and Ka; the linear mixed model `y = (A + eta_A) + (B + eta_B) t`;
* every derivative the first-order (FO) law needs -- of the mean in the log fixed effects, of the
  latent Jacobian `J = df/deta` and of `J` in the fixed effects, and all of them in the observation
  time -- by sympy's symbolic differentiation (mantra uses forward-mode jets);
* its own residual variances and their derivatives, its own log-Cholesky Jacobian of Omega, and
  the Gaussian Fisher-Rao information `F = dmu' V^-1 dmu + 1/2 tr(V^-1 dV V^-1 dV)`;
* the information's derivative in one observation's time by closed-form matrix differentials
  (`d V^-1 = -V^-1 dV V^-1`), where mantra runs the information formula on dual numbers.

For the linear mixed model the FO law is the exact marginal law, so its Fisher information is
checked in closed form too, and it is the target the Laplace expected information must reach
within its Monte Carlo error.

Writes `validation/design_information/reports/oracle.json`.
"""
import json
import pathlib
import sys

import numpy as np
import sympy as sp

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
FIX = ROOT / "validation/design_information/fixtures"
OUT = ROOT / "validation/design_information/reports"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((FIX / name).read_text())


# ---------------------------------------------------------------------------------------------
# Symbolic predictions
# ---------------------------------------------------------------------------------------------

t = sp.Symbol("t", positive=True)


def oral_symbols():
    c = sp.symbols("c_CL c_V c_Ka")  # log fixed effects
    e = sp.symbols("e_CL e_V e_Ka")  # random effects
    dose = sp.Float(100.0)
    cl, v, ka = (sp.exp(c[i] + e[i]) for i in range(3))
    k = cl / v
    f = dose * ka / (v * (ka - k)) * (sp.exp(-k * t) - sp.exp(-ka * t))
    return c, e, f


def lmm_symbols():
    c = sp.symbols("c_A c_B")  # real fixed effects: the identity chart
    e = sp.symbols("e_A e_B")
    f = (c[0] + e[0]) + (c[1] + e[1]) * t
    return c, e, f


_LAMBDIFIED = {}


def _lambdified(c, e, f, module="mpmath"):
    key = (tuple(c), tuple(e), f, module)
    if key not in _LAMBDIFIED:
        args = list(c) + list(e) + [t]
        f_c = [sp.diff(f, ci) for ci in c]
        f_e = [sp.diff(f, ei) for ei in e]
        f_ce = [[sp.diff(f, ci, ei) for ei in e] for ci in c]
        exprs = {
            "f": f, "f_t": sp.diff(f, t),
            "f_c": f_c, "f_c_t": [sp.diff(x, t) for x in f_c],
            "f_e": f_e, "f_e_t": [sp.diff(x, t) for x in f_e],
            "f_ce": f_ce, "f_ce_t": [[sp.diff(x, t) for x in row] for row in f_ce],
        }
        _LAMBDIFIED[key] = {k: sp.lambdify(args, v, module) for k, v in exprs.items()}
    return _LAMBDIFIED[key]


def jets(c, e, f, values, times, fast=False):
    """mu, dmu/dc, J, dJ/dc and their time derivatives at eta = 0 for each time (sympy-exact
    expressions, evaluated in 30-digit arithmetic, or in double precision when `fast`)."""
    import mpmath

    mpmath.mp.dps = 30
    fns = _lambdified(c, e, f, "numpy" if fast else "mpmath")
    out = []
    for tt in times:
        args = list(values) + [0.0] * len(e) + [tt]
        row = {}
        for k, fn in fns.items():
            v = fn(*args)
            if isinstance(v, list):
                row[k] = [[float(x) for x in r] if isinstance(r, list) else float(r) for r in v]
            else:
                row[k] = float(v)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------
# Residual variance in the prediction and the log residual scales
# ---------------------------------------------------------------------------------------------

def residual(kind, sig):
    """(Var(f), dVar/df, d2Var/df2, [dVar/dlog s], [d2Var/dlog s df]) for f > 0 (natural scale)."""
    if kind == "combined_normal":
        a, b = sig["SIGMA_ADD"], sig["SIGMA_PROP"]
        return (lambda f: a * a + b * b * f * f, lambda f: 2 * b * b * f, lambda f: 2 * b * b,
                lambda f: [2 * a * a, 2 * b * b * f * f], lambda f: [0.0, 4 * b * b * f])
    if kind == "proportional_normal":
        b = sig["SIGMA_PROP"]
        return (lambda f: b * b * f * f, lambda f: 2 * b * b * f, lambda f: 2 * b * b,
                lambda f: [2 * b * b * f * f], lambda f: [4 * b * b * f])
    if kind == "additive_normal":
        a = sig["SIGMA_ADD"]
        return (lambda f: a * a, lambda f: 0.0, lambda f: 0.0, lambda f: [2 * a * a], lambda f: [0.0])
    if kind == "log_normal":
        s = sig["SIGMA_LOG"]
        return (lambda f: s * s, lambda f: 0.0, lambda f: 0.0, lambda f: [2 * s * s], lambda f: [0.0])
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------
# Omega's log-Cholesky chart
# ---------------------------------------------------------------------------------------------

def log_cholesky(omega):
    """The coordinates' entries (a, b), row-major lower, and dOmega/dc for each."""
    omega = np.array(omega)
    q = omega.shape[0]
    L = np.linalg.cholesky(omega)
    entries, derivs = [], []
    for a in range(q):
        for b in range(a + 1):
            dL = np.zeros((q, q))
            dL[a, b] = L[a, a] if a == b else 1.0
            entries.append((a, b))
            derivs.append(dL @ L.T + L @ dL.T)
    return entries, derivs


# ---------------------------------------------------------------------------------------------
# The FO Fisher-Rao information and its time derivative
# ---------------------------------------------------------------------------------------------

def subject_terms(rows, kind, sig, omega, log_scale, variant):
    """F and, for every record r, dF/dt_r."""
    var, dvar, d2var, dvs, dvsf = residual(kind, sig)
    p = len(rows[0]["f_c"])
    q = len(rows[0]["f_e"])
    r_count = len(dvs(1.0))
    _, domega = log_cholesky(omega)
    m = len(domega)
    d = p + r_count + m
    omega = np.array(omega)

    def law(tangent_row):
        """mu-derivs, V, dV/dtheta and the tangents of each along record `tangent_row`."""
        n = len(rows)
        D = np.zeros((n, d)); dD = np.zeros((n, d))
        J = np.zeros((n, q)); dJ = np.zeros((n, q))
        JC = np.zeros((n, p, q)); dJC = np.zeros((n, p, q))
        R = np.zeros(n); dR = np.zeros(n)
        RV = np.zeros((n, d)); dRV = np.zeros((n, d))
        for i, row in enumerate(rows):
            f, fc, fe, fce = row["f"], np.array(row["f_c"]), np.array(row["f_e"]), np.array(row["f_ce"])
            ft, fct, fet, fcet = row["f_t"], np.array(row["f_c_t"]), np.array(row["f_e_t"]), np.array(row["f_ce_t"])
            on = 1.0 if i == tangent_row else 0.0
            if log_scale:
                mu_c, mu_c_t = fc / f, (fct * f - fc * ft) / f**2
                j, j_t = fe / f, (fet * f - fe * ft) / f**2
                jc = fce / f - np.outer(fc, fe) / f**2
                # d/dt of fce/f - fc fe / f^2
                jc_t = (fcet / f - fce * ft / f**2
                        - (np.outer(fct, fe) + np.outer(fc, fet)) / f**2
                        + 2 * np.outer(fc, fe) * ft / f**3)
                rv = np.zeros(d); rv_t = np.zeros(d)
            else:
                mu_c, mu_c_t = fc, fct
                j, j_t = fe, fet
                jc, jc_t = fce, fcet
                rv = np.zeros(d); rv_t = np.zeros(d)
                rv[:p] = dvar(f) * fc
                rv_t[:p] = d2var(f) * ft * fc + dvar(f) * fct
            rv[p:p + r_count] = dvs(f)
            rv_t[p:p + r_count] = np.array(dvsf(f)) * (ft if not log_scale else 0.0)
            D[i, :p] = mu_c; dD[i, :p] = on * mu_c_t
            J[i] = j; dJ[i] = on * j_t
            JC[i] = jc; dJC[i] = on * jc_t
            R[i] = var(f); dR[i] = on * (0.0 if log_scale else dvar(f) * ft)
            RV[i] = rv; dRV[i] = on * rv_t
        V = J @ omega @ J.T + np.diag(R)
        dVt = dJ @ omega @ J.T + J @ omega @ dJ.T + np.diag(dR)
        dV, ddV = [], []
        for a in range(d):
            if a < p:
                A = JC[:, a, :] @ omega @ J.T
                dA = dJC[:, a, :] @ omega @ J.T + JC[:, a, :] @ omega @ dJ.T
                M = A + A.T + np.diag(RV[:, a]); dM = dA + dA.T + np.diag(dRV[:, a])
            elif a < p + r_count:
                M = np.diag(RV[:, a]); dM = np.diag(dRV[:, a])
            else:
                W = domega[a - p - r_count]
                M = J @ W @ J.T
                dM = dJ @ W @ J.T + J @ W @ dJ.T
            dV.append(M); ddV.append(dM)
        return D, dD, V, dVt, dV, ddV

    def fisher(D, V, dV, dD=None, dVt=None, ddV=None):
        Vi = np.linalg.inv(V)
        F = np.zeros((d, d)); dF = np.zeros((d, d))
        S = [Vi @ M for M in dV]
        if dVt is not None:
            dVi = -Vi @ dVt @ Vi
            dS = [dVi @ M + Vi @ dM for M, dM in zip(dV, ddV)]
        for a in range(d):
            for b in range(d):
                fixed = lambda x: x < p
                if variant == "block_diagonal" and fixed(a) != fixed(b):
                    continue
                F[a, b] = D[:, a] @ Vi @ D[:, b]
                if dVt is not None:
                    dF[a, b] = dD[:, a] @ Vi @ D[:, b] + D[:, a] @ dVi @ D[:, b] + D[:, a] @ Vi @ dD[:, b]
                if not (variant == "block_diagonal" and fixed(a) and fixed(b)):
                    F[a, b] += 0.5 * np.trace(S[a] @ S[b])
                    if dVt is not None:
                        dF[a, b] += 0.5 * np.trace(dS[a] @ S[b] + S[a] @ dS[b])
        return F, dF

    D, _, V, _, dV, _ = law(-1)
    F, _ = fisher(D, V, dV)
    derivatives = []
    for r in range(len(rows)):
        D, dD, V, dVt, dV, ddV = law(r)
        _, dF = fisher(D, V, dV, dD, dVt, ddV)
        derivatives.append(dF)
    return F, derivatives


def model_parts(model):
    sm = model["scientific_model"]
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    lik = sm["endpoints"][0]["likelihood"]
    kind = lik["kind"]
    sig = {p["id"]: p["value"] for p in sm["parameters"] if p["role"] == "residual"}
    omega = sm["random_effects"][0]["covariance"]
    return values, kind, sig, omega


def schedules(events):
    out = {}
    for r in events["records"]:
        if r["kind"] == "observation":
            out.setdefault(r["subject"], []).append((r["source_row"], r["time"]))
    return out


def main():
    report = {"fixtures": {}}
    for name, model_file, events_file, symbols, fixed_ids in [
        ("oral_combined", "oral_combined.model.json", "oral.events.json", oral_symbols, ["CL", "V", "Ka"]),
        ("oral_proportional", "oral_proportional.model.json", "oral.events.json", oral_symbols, ["CL", "V", "Ka"]),
        ("oral_lognormal", "oral_lognormal.model.json", "oral.events.json", oral_symbols, ["CL", "V", "Ka"]),
        ("lmm", "lmm.model.json", "lmm.events.json", lmm_symbols, ["A", "B"]),
    ]:
        model = load(model_file)
        events = load(events_file)
        values, kind, sig, omega = model_parts(model)
        c, e, f = symbols()
        log_chart = name != "lmm"
        point = [np.log(values[i]) if log_chart else values[i] for i in fixed_ids]
        entry = {"kind": kind, "variants": {}}
        for variant in ["full", "block_diagonal"]:
            total = None
            per_record = []
            for subject, rows in schedules(events).items():
                js = jets(c, e, f, point, [tt for _, tt in rows])
                F, dFs = subject_terms(js, kind, sig, omega, kind == "log_normal", variant)
                total = F if total is None else total + F
                for (row, tt), dF in zip(rows, dFs):
                    per_record.append({"subject": subject, "source_row": row, "time": tt, "values": dF.tolist()})
            entry["variants"][variant] = {"information": total.tolist(), "time_derivatives": per_record}
        if name == "lmm":
            # The exact marginal law: y_i ~ N(X beta, Z Omega Z' + s^2 I), X = Z = [1, t]; its Fisher
            # information in (A, B, log s, log-Cholesky Omega), in closed form.
            s = sig["SIGMA_ADD"]
            _, domega = log_cholesky(omega)
            total = np.zeros((2 + 1 + len(domega),) * 2)
            for subject, rows in schedules(events).items():
                X = np.array([[1.0, tt] for _, tt in rows])
                V = X @ np.array(omega) @ X.T + s * s * np.eye(len(rows))
                Vi = np.linalg.inv(V)
                dV = [None, None, 2 * s * s * np.eye(len(rows))] + [X @ W @ X.T for W in domega]
                for a in range(total.shape[0]):
                    for b in range(total.shape[0]):
                        if a < 2 and b < 2:
                            total[a, b] += X[:, a] @ Vi @ X[:, b]
                        elif a >= 2 and b >= 2:
                            total[a, b] += 0.5 * np.trace(Vi @ dV[a] @ Vi @ dV[b])
            entry["exact_marginal_information"] = total.tolist()
        report["fixtures"][name] = entry

    (OUT / "oracle.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print("wrote", OUT / "oracle.json")


if __name__ == "__main__":
    main()
