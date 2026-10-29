#!/usr/bin/env python3
"""Independent oracle for the `FirstOrderGaussianContinuous` objective (issue #305).

Shares no code or algorithm with mantra:

* every record's FO law quantities -- the mean `mu`, the latent Jacobian `J = df/deta` and the
  residual variance `Var(y | mu)` -- are sympy expressions in the chart coordinates themselves (log
  or identity per parameter domain), differentiated symbolically (mantra uses forward-mode jets and
  closed-form variance derivatives); the one-compartment oral concentration and the linear mixed
  model are written here;
* its own log-Cholesky chart of Omega (`c_aa = ln L_aa`, `c_ab = L_ab`);
* the subject negative log density `1/2 [n ln 2 pi + ln det V + r' V^-1 r]` (plus `ln y` per
  log-normal record), the closed-form score and the full Fisher information
  `dmu' V^-1 dmu + 1/2 tr(V^-1 dV V^-1 dV)` by mpmath linear algebra at 50 digits;
* the score a second time, by central differences of that negative log density at 50 digits
  (`h = 1e-20`), which shares nothing with the closed form;
* the linear mixed model's maximum-likelihood point by scipy, on this negative log density (the FO
  law of a linear model is its exact marginal law), written as
  `fixtures/lmm_optimum.model.json` for the evidence to evaluate mantra's score at;
* the occasion-level law (issue #315): each subject's concentrations written here by propagating
  its depot and central amounts through every dosing interval at that occasion's parameters (an
  occasion at every dose), symbolic in the chart coordinates, `eta` and every occasion's `kappa`;
  `V = J_eta Omega J_eta' + sum_g J_g Pi J_g' + R`, with its own log-Cholesky chart of Pi.

Writes `validation/first_order_gaussian/reports/oracle.json`.
"""
import copy
import json
import pathlib
import sys

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import minimize

mp.mp.dps = 50
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/first_order_gaussian"
FIX, OUT = DIR / "fixtures", DIR / "reports"
OUT.mkdir(parents=True, exist_ok=True)

CASES = {
    "oral_additive": ("oral_additive.model.json", "oral.events.json"),
    "oral_proportional": ("oral_proportional.model.json", "oral.events.json"),
    "oral_combined": ("oral_combined.model.json", "oral.events.json"),
    "oral_power": ("oral_power.model.json", "oral.events.json"),
    "oral_combined_sd": ("oral_combined_sd.model.json", "oral.events.json"),
    "oral_lognormal": ("oral_lognormal.model.json", "oral.events.json"),
    "oral_ill": ("oral_ill.model.json", "oral.events.json"),
    "lmm": ("lmm.model.json", "lmm.events.json"),
}

OCCASION_CASES = {
    "oral_occasion_cl": ("oral_occasion_cl.model.json", "oral_occasion.events.json"),
    "oral_occasion_ka_v": ("oral_occasion_ka_v.model.json", "oral_occasion.events.json"),
}

t = sp.Symbol("t", positive=True)


def chart(domain):
    return "identity" if domain == "real" else "log"


class Model:
    """A fixture's FO law quantities as sympy expressions in its chart coordinates."""

    def __init__(self, document):
        sm = document["scientific_model"]
        self.parameters = sm["parameters"]
        fixed = [p for p in self.parameters if p["role"] != "residual"]
        residual = [p for p in self.parameters if p["role"] == "residual"]
        self.fixed, self.residual = fixed, residual
        block = sm["random_effects"][0]
        self.omega = [[mp.mpf(x) for x in row] for row in block["covariance"]]
        self.q = len(block["effects"])
        self.labels = [("log_" if chart(p["domain"]) == "log" else "") + p["id"] for p in fixed]
        self.labels += [("log_" if chart(p["domain"]) == "log" else "") + p["id"] for p in residual]
        self.omega_entries = [(a, b) for a in range(self.q) for b in range(a + 1)]
        self.labels += [f"omega_log_cholesky_{a}_{b}" for a, b in self.omega_entries]
        cs = sp.symbols(f"c0:{len(fixed)}")
        ss = sp.symbols(f"s0:{len(residual)}")
        es = sp.symbols(f"e0:{self.q}")
        value = {}
        for p, c in zip(fixed, cs):
            value[p["id"]] = sp.exp(c) if chart(p["domain"]) == "log" else c
        for p, s in zip(residual, ss):
            value[p["id"]] = sp.exp(s) if chart(p["domain"]) == "log" else s
        likelihood = sm["endpoints"][0]["likelihood"]
        self.kind = likelihood["kind"]
        if sm["id"].endswith("lmm"):
            f = (value["A"] + es[0]) + (value["B"] + es[1]) * t
        else:
            dose = sp.Float(100.0)
            cl, v, ka = (value[n] * sp.exp(e) for n, e in zip(("CL", "V", "Ka"), es))
            k = cl / v
            f = dose * ka / (v * (ka - k)) * (sp.exp(-k * t) - sp.exp(-ka * t))
        field = lambda key: value[likelihood[key]]
        if self.kind == "additive_normal":
            var = field("sigma_add") ** 2
        elif self.kind == "proportional_normal":
            var = (field("sigma_prop") * f) ** 2
        elif self.kind == "combined_normal":
            var = field("sigma_add") ** 2 + (field("sigma_prop") * f) ** 2
        elif self.kind == "power_normal":
            var = field("sigma_prop") ** 2 * f ** (2 * field("power"))
        elif self.kind == "combined_sd_normal":
            var = (field("sigma_add") + field("sigma_prop") * f) ** 2
        elif self.kind == "log_normal":
            var = field("sigma_log") ** 2
        else:
            raise ValueError(self.kind)
        self.log_scale = self.kind == "log_normal"
        mean = sp.log(f) if self.log_scale else f
        theta = list(cs) + list(ss)
        zero = {e: 0 for e in es}
        jac = [sp.diff(mean, e) for e in es]
        exprs = {
            "mu": mean.subs(zero),
            "J": [x.subs(zero) for x in jac],
            "var": var.subs(zero),
            "dmu": [sp.diff(mean, a).subs(zero) for a in theta],
            "dJ": [[sp.diff(x, a).subs(zero) for x in jac] for a in theta],
            "dvar": [sp.diff(var, a).subs(zero) for a in theta],
        }
        args = theta + [t]
        self.functions = {k: sp.lambdify(args, v, "mpmath") for k, v in exprs.items()}
        self.n_fixed, self.n_residual = len(fixed), len(residual)

    def start(self):
        x = []
        for p in self.fixed + self.residual:
            v = mp.mpf(p["value"])
            x.append(mp.log(v) if chart(p["domain"]) == "log" else v)
        L = mp.cholesky(mp.matrix(self.omega))
        for a, b in self.omega_entries:
            x.append(mp.log(L[a, b]) if a == b else L[a, b])
        return x

    def omega_of(self, x):
        """Omega and dOmega/dc_k at the log-Cholesky coordinates in `x`."""
        q = self.q
        L = mp.zeros(q, q)
        offset = self.n_fixed + self.n_residual
        for k, (a, b) in enumerate(self.omega_entries):
            c = x[offset + k]
            L[a, b] = mp.exp(c) if a == b else c
        omega = L * L.T
        derivatives = []
        for a, b in self.omega_entries:
            dL = mp.zeros(q, q)
            dL[a, b] = L[a, a] if a == b else 1
            derivatives.append(dL * L.T + L * dL.T)
        return omega, derivatives


def log_cholesky(covariance, x, offset):
    """A covariance and its derivatives per log-Cholesky coordinate, from `x[offset:]`."""
    q = len(covariance)
    entries = [(a, b) for a in range(q) for b in range(a + 1)]
    L = mp.zeros(q, q)
    for k, (a, b) in enumerate(entries):
        c = x[offset + k]
        L[a, b] = mp.exp(c) if a == b else c
    derivatives = []
    for a, b in entries:
        dL = mp.zeros(q, q)
        dL[a, b] = L[a, a] if a == b else 1
        derivatives.append(dL * L.T + L * dL.T)
    return L * L.T, derivatives


def log_cholesky_start(covariance):
    q = len(covariance)
    L = mp.cholesky(mp.matrix([[mp.mpf(v) for v in row] for row in covariance]))
    return [mp.log(L[a, b]) if a == b else L[a, b] for a in range(q) for b in range(a + 1)]


class OccasionModel:
    """Issue #315: the oral model with an occasion at every dose, `kappa` on the named parameters."""

    TARGET = {"KAPPA_CL": "CL", "KAPPA_KA": "Ka", "KAPPA_V": "V"}

    def __init__(self, document):
        sm = document["scientific_model"]
        self.parameters = sm["parameters"]
        self.fixed = [p for p in self.parameters if p["role"] != "residual"]
        self.residual = [p for p in self.parameters if p["role"] == "residual"]
        iiv, iov = sm["random_effects"]
        self.omega, self.pi = iiv["covariance"], iov["covariance"]
        self.q, self.r = len(iiv["effects"]), len(iov["effects"])
        self.kappas = iov["effects"]
        self.labels = [("log_" if chart(p["domain"]) == "log" else "") + p["id"]
                       for p in self.fixed + self.residual]
        self.labels += [f"omega_log_cholesky_{a}_{b}" for a in range(self.q) for b in range(a + 1)]
        self.labels += [f"pi_log_cholesky_{a}_{b}" for a in range(self.r) for b in range(a + 1)]
        self.cs = sp.symbols(f"c0:{len(self.fixed)}")
        self.ss = sp.symbols(f"s0:{len(self.residual)}")
        self.es = sp.symbols(f"e0:{self.q}")
        self.likelihood = sm["endpoints"][0]["likelihood"]
        self.n_fixed, self.n_residual = len(self.fixed), len(self.residual)

    def subject(self, doses, observations):
        """Per observation: mean, latent Jacobian and variance with their theta derivatives."""
        value = {p["id"]: sp.exp(c) for p, c in zip(self.fixed, self.cs)}
        value.update({p["id"]: sp.exp(s) for p, s in zip(self.residual, self.ss)})
        K = len(doses)
        ks = [sp.symbols(f"k{g}_0:{self.r}") for g in range(K)]
        eta = dict(zip(("CL", "V", "Ka"), self.es))

        def at(g):
            out = {}
            for name in ("CL", "V", "Ka"):
                exponent = eta[name]
                for j, kappa in enumerate(self.kappas):
                    if self.TARGET[kappa] == name:
                        exponent = exponent + ks[g][j]
                out[name] = value[name] * sp.exp(exponent)
            return out

        dose = sp.Float(100.0)
        rows = []
        for time, y in observations:
            g = max(i for i, d in enumerate(doses) if d <= time)
            depot, central = sp.Integer(0), sp.Integer(0)
            for i in range(g + 1):
                depot = depot + dose
                p = at(i)
                k_el, ka = p["CL"] / p["V"], p["Ka"]
                span = (doses[i + 1] if i < g else time) - doses[i]
                tau = sp.Float(float(span))
                new_central = central * sp.exp(-k_el * tau) + depot * ka / (ka - k_el) * (
                    sp.exp(-k_el * tau) - sp.exp(-ka * tau))
                depot = depot * sp.exp(-ka * tau)
                central = new_central
            f = central / at(g)["V"]
            field = lambda key: value[self.likelihood[key]]
            kind = self.likelihood["kind"]
            if kind == "combined_normal":
                var = field("sigma_add") ** 2 + (field("sigma_prop") * f) ** 2
            elif kind == "proportional_normal":
                var = (field("sigma_prop") * f) ** 2
            else:
                raise ValueError(kind)
            latent = list(self.es) + [k for group in ks for k in group]
            zero = {e: 0 for e in latent}
            theta = list(self.cs) + list(self.ss)
            jac = [sp.diff(f, e) for e in latent]
            exprs = {
                "mu": f.subs(zero),
                "J": [x.subs(zero) for x in jac],
                "var": var.subs(zero),
                "dmu": [sp.diff(f, a).subs(zero) for a in theta],
                "dJ": [[sp.diff(x, a).subs(zero) for x in jac] for a in theta],
                "dvar": [sp.diff(var, a).subs(zero) for a in theta],
            }
            rows.append(({k: sp.lambdify(theta, v, "mpmath") for k, v in exprs.items()}, mp.mpf(y)))
        return K, rows

    def start(self):
        x = [mp.log(mp.mpf(p["value"])) for p in self.fixed + self.residual]
        return x + log_cholesky_start(self.omega) + log_cholesky_start(self.pi)

    def evaluate(self, subjects, x, derivatives=True):
        p = self.n_fixed + self.n_residual
        n_omega = self.q * (self.q + 1) // 2
        omega, domega = log_cholesky(self.omega, x, p)
        pi, dpi = log_cholesky(self.pi, x, p + n_omega)
        theta = x[:p]
        total, score, fisher = mp.mpf(0), [mp.mpf(0)] * len(x), [[mp.mpf(0)] * len(x) for _ in x]
        for K, rows in subjects:
            w = self.q + K * self.r
            prior = mp.zeros(w, w)
            for a in range(self.q):
                for b in range(self.q):
                    prior[a, b] = omega[a, b]
            for g in range(K):
                o = self.q + g * self.r
                for a in range(self.r):
                    for b in range(self.r):
                        prior[o + a, o + b] = pi[a, b]
            values = [({k: fn(*theta) for k, fn in fns.items()}, y) for fns, y in rows]
            n = len(values)
            J = mp.matrix([[v["J"][k] for k in range(w)] for v, _ in values])
            V = J * prior * J.T
            for i, (v, _) in enumerate(values):
                V[i, i] += v["var"]
            r = mp.matrix([y - v["mu"] for v, y in values])
            L = mp.cholesky(V)
            alpha = mp.cholesky_solve(V, r)
            total += mp.mpf("0.5") * (n * mp.log(2 * mp.pi) + 2 * sum(mp.log(L[i, i]) for i in range(n))
                                      + (r.T * alpha)[0])
            if not derivatives:
                continue
            dmu, dV = [], []
            for a in range(len(x)):
                if a < p:
                    dJ = mp.matrix([[v["dJ"][a][k] for k in range(w)] for v, _ in values])
                    dv = dJ * prior * J.T + J * prior * dJ.T
                    for i, (v, _) in enumerate(values):
                        dv[i, i] += v["dvar"][a]
                    dmu.append(mp.matrix([v["dmu"][a] for v, _ in values]))
                else:
                    dprior = mp.zeros(w, w)
                    c = a - p
                    if c < n_omega:
                        for i in range(self.q):
                            for j in range(self.q):
                                dprior[i, j] = domega[c][i, j]
                    else:
                        for g in range(K):
                            o = self.q + g * self.r
                            for i in range(self.r):
                                for j in range(self.r):
                                    dprior[o + i, o + j] = dpi[c - n_omega][i, j]
                    dv = J * dprior * J.T
                    dmu.append(mp.zeros(n, 1))
                dV.append(dv)
            Vinv = mp.inverse(V)
            scored = [Vinv * dv for dv in dV]
            for a in range(len(x)):
                score[a] += -(dmu[a].T * alpha)[0] + mp.mpf("0.5") * sum(scored[a][i, i] for i in range(n)) \
                    - mp.mpf("0.5") * (alpha.T * dV[a] * alpha)[0]
                for b in range(len(x)):
                    fisher[a][b] += (dmu[a].T * Vinv * dmu[b])[0] + mp.mpf("0.5") * sum(
                        (scored[a] * scored[b])[i, i] for i in range(n))
        return total, (score if derivatives else None), (fisher if derivatives else None)


def occasion_subjects(model, events):
    doses, observations = {}, {}
    for r in events["records"]:
        if r["kind"] == "dose":
            doses.setdefault(r["subject"], []).append(r["time"])
        elif r["kind"] == "observation":
            observations.setdefault(r["subject"], []).append((r["time"], r["value"]))
    return [model.subject(sorted(doses[s]), observations[s]) for s in observations]


def subjects_of(events):
    out = {}
    for r in events["records"]:
        if r["kind"] == "observation":
            out.setdefault(r["subject"], []).append((mp.mpf(r["time"]), mp.mpf(r["value"])))
    return out


def subject_terms(model, x, data, derivatives):
    theta = x[: model.n_fixed + model.n_residual]
    omega, domega = model.omega_of(x)
    n, q = len(data), model.q
    d = len(x)
    rows = [{k: fn(*theta, tt) for k, fn in model.functions.items()} for tt, _ in data]
    J = mp.matrix([[row["J"][k] for k in range(q)] for row in rows]) if n else None
    V = J * omega * J.T
    for i, row in enumerate(rows):
        V[i, i] += row["var"]
    r = mp.matrix([(mp.log(y) if model.log_scale else y) - row["mu"] for (_, y), row in zip(data, rows)])
    jacobian = sum(mp.log(y) for _, y in data) if model.log_scale else mp.mpf(0)
    L = mp.cholesky(V)
    alpha = mp.cholesky_solve(V, r)
    value = mp.mpf("0.5") * (n * mp.log(2 * mp.pi) + 2 * sum(mp.log(L[i, i]) for i in range(n))
                             + (r.T * alpha)[0]) + jacobian
    if not derivatives:
        return value, None, None
    p = model.n_fixed + model.n_residual
    dmu, dV = [], []
    for a in range(d):
        if a < p:
            dJ = mp.matrix([[row["dJ"][a][k] for k in range(q)] for row in rows])
            dv = dJ * omega * J.T + J * omega * dJ.T
            for i, row in enumerate(rows):
                dv[i, i] += row["dvar"][a]
            dmu.append(mp.matrix([row["dmu"][a] for row in rows]))
        else:
            dv = J * domega[a - p] * J.T
            dmu.append(mp.zeros(n, 1))
        dV.append(dv)
    Vinv = mp.inverse(V)
    score = []
    for a in range(d):
        s = -(dmu[a].T * alpha)[0] + mp.mpf("0.5") * sum((Vinv * dV[a])[i, i] for i in range(n)) \
            - mp.mpf("0.5") * (alpha.T * dV[a] * alpha)[0]
        score.append(s)
    scored = [Vinv * dv for dv in dV]
    fisher = [[(dmu[a].T * Vinv * dmu[b])[0]
               + mp.mpf("0.5") * sum((scored[a] * scored[b])[i, i] for i in range(n))
               for b in range(d)] for a in range(d)]
    return value, score, fisher


def evaluate(model, subjects, x, derivatives=True):
    value, score, fisher = mp.mpf(0), None, None
    for data in subjects.values():
        v, s, f = subject_terms(model, x, data, derivatives)
        value += v
        if derivatives:
            score = s if score is None else [a + b for a, b in zip(score, s)]
            fisher = f if fisher is None else [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(fisher, f)]
    return value, score, fisher


def finite_difference_score(model, subjects, x, h=mp.mpf("1e-20")):
    out = []
    for a in range(len(x)):
        up, down = list(x), list(x)
        up[a] += h
        down[a] -= h
        out.append((evaluate(model, subjects, up, False)[0] - evaluate(model, subjects, down, False)[0]) / (2 * h))
    return out


def floats(values):
    return [float(v) for v in values]


def lmm_optimum(model, subjects, x0):
    def objective(x):
        v, s, _ = evaluate(model, subjects, [mp.mpf(float(c)) for c in x])
        return float(v), np.array(floats(s))

    result = minimize(objective, np.array(floats(x0)), jac=True, method="BFGS",
                      options={"gtol": 1e-11, "maxiter": 2000})
    x = [mp.mpf(float(c)) for c in result.x]
    # Newton polish on the oracle's own Fisher (exact for the linear model's mean block).
    for _ in range(3):
        _, s, f = evaluate(model, subjects, x)
        step = mp.lu_solve(mp.matrix(f), mp.matrix(s))
        x = [c - step[i] for i, c in enumerate(x)]
    return x


def optimum_package(document, model, x):
    out = copy.deepcopy(document)
    sm = out["scientific_model"]
    params = model.fixed + model.residual
    values = {}
    for i, p in enumerate(params):
        values[p["id"]] = float(mp.exp(x[i]) if chart(p["domain"]) == "log" else x[i])
    for p in sm["parameters"]:
        p["value"] = values[p["id"]]
    omega, _ = model.omega_of(x)
    sm["random_effects"][0]["covariance"] = [[float(omega[a, b]) for b in range(model.q)] for a in range(model.q)]
    sm["id"] = sm["id"] + "-optimum"
    return out


def main():
    report = {"digits": mp.mp.dps, "cases": {}}
    for case, (model_file, events_file) in CASES.items():
        document = json.loads((FIX / model_file).read_text())
        model = Model(document)
        subjects = subjects_of(json.loads((FIX / events_file).read_text()))
        x = model.start()
        value, score, fisher = evaluate(model, subjects, x)
        fd = finite_difference_score(model, subjects, x)
        report["cases"][case] = {
            "parameters": model.labels,
            "value": float(value),
            "score": floats(score),
            "finite_difference_score": floats(fd),
            "fisher": [floats(row) for row in fisher],
            "subjects": len(subjects),
            "records_per_subject": sorted(len(v) for v in subjects.values()),
        }
        if case == "lmm":
            xo = lmm_optimum(model, subjects, x)
            vo, so, fo = evaluate(model, subjects, xo)
            package = optimum_package(document, model, xo)
            (FIX / "lmm_optimum.model.json").write_bytes((json.dumps(package, indent=2) + "\n").encode())
            report["lmm_optimum"] = {
                "coordinates": floats(xo),
                "value": float(vo),
                "score": floats(so),
                "fisher": [floats(row) for row in fo],
            }
    for case, (model_file, events_file) in OCCASION_CASES.items():
        model = OccasionModel(json.loads((FIX / model_file).read_text()))
        events = json.loads((FIX / events_file).read_text())
        subjects = occasion_subjects(model, events)
        x = model.start()
        value, score, fisher = model.evaluate(subjects, x)
        h = mp.mpf("1e-20")
        fd = []
        for a in range(len(x)):
            up, down = list(x), list(x)
            up[a] += h
            down[a] -= h
            fd.append((model.evaluate(subjects, up, False)[0] - model.evaluate(subjects, down, False)[0]) / (2 * h))
        report["cases"][case] = {
            "parameters": model.labels,
            "events": events_file,
            "value": float(value),
            "score": floats(score),
            "finite_difference_score": floats(fd),
            "fisher": [floats(row) for row in fisher],
            "subjects": len(subjects),
            "records_per_subject": sorted(len(rows) for _, rows in subjects),
            "occasions_per_subject": sorted(K for K, _ in subjects),
        }
    (OUT / "oracle.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
