#!/usr/bin/env python3
"""The independent Gaussian oracle of prior-aware design (issue #383, `validation/bayesian_design/`).

A linear model whose first-order Gaussian law is its exact law: each subject's records are
`y_ij = dose + (THETA + BETA X_i + ETA_i) t_ij + eps_ij`, `ETA_i ~ N(0, omega)`, `eps ~ N(0, s^2)`.
The Fisher information of that Gaussian law is computed here in NumPy from the design alone (the
mean block `X' V^-1 X`, the covariance block `tr(V^-1 dV V^-1 dV) / 2` on MANTRA's declared charts),
never read from MANTRA, and every prior's curvature from its declared numbers. MANTRA's design
report is then held to

* `I_L` (its `information`) against the oracle's Fisher information;
* `Q = I_L + P` (its `approximate_posterior_precision`) and the D criterion `ln det Q`;
* the Schur complement of `Q`, never the data's Schur complement plus the prior's entry;
* the zero-data limit (records at `t = 0`, where the mean carries no information): `Q`'s mean
  block is the prior's precision, and an inverse-Wishart's chart curvature is `2 psi / omega`;
* a recentred covariate: the policy-derived prior is `A m, A C A'`, and `Q` transforms as
  `A^-T Q A^-1`, the coefficient's posterior variance unchanged;
* a likelihood that identifies only `THETA + BETA` (every subject at one `X`), whose data-only
  criterion is not evaluable and whose pair is reported as the prior's split, while `Q` is;
* the Gaussian information gain `ln det (I + P^-1 F) / 2`, against MANTRA's criterion and a
  Monte Carlo estimate of `E[ln p(theta | y) - ln p(theta)]`;
* a MAP fit of simulated records: its estimate is the GLS posterior mean at its own variance
  estimates, its `posterior_local` precision's mean block is `X' V^-1 X + P`, and a contrast's
  variance follows.

Run by `bayesian_design_evidence.py`; nothing here depends on the tier.
"""
import json
import math
import subprocess
from pathlib import Path

import numpy as np

DOSE = 10.0
TRUTH = {"THETA": 1.0, "BETA": 0.5, "SIGMA_ADD": 0.5, "OMEGA": 0.09}
TIMES = [1.0, 2.0, 4.0]
CENTRE = 0.5
PRIOR_MEAN = [1.0, 0.5]
PRIOR_COV = [[0.04, 0.012], [0.012, 0.01]]
SIGMA_PRIOR_SD = 0.3
IW_DF = 10.0
TOL = 1e-9


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


def model(centred=False):
    rate_x = {"op": "covariate", "id": "X"}
    if centred:
        rate_x = {"op": "add", "args": [rate_x, {"op": "constant", "value": -CENTRE}]}
    theta = TRUTH["THETA"] + (CENTRE * TRUTH["BETA"] if centred else 0.0)
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "bayesian-design-linear" + ("-centred" if centred else ""),
            "parameters": [
                {"id": "THETA", "value": theta, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "BETA", "value": TRUTH["BETA"], "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA_ADD", "value": TRUTH["SIGMA_ADD"], "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[TRUTH["OMEGA"]]]}],
            "individual_parameters": [{"id": "R_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                {"op": "fixed", "id": "THETA"},
                {"op": "multiply", "args": [{"op": "fixed", "id": "BETA"}, rate_x]},
                {"op": "random_effect", "id": "ETA"}]}}],
            "components": [{"kind": "generic_ode", "id": "LINE", "compartments": ["X"],
                            "derivatives": [{"op": "individual", "id": "R_i"}],
                            "dosing": {"mode": "direct", "dose_compartment": "X"}}],
            "endpoints": [{"id": "Y", "component": "LINE", "prediction": {"compartment": {"id": "X"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus"],
        "extensions": {},
    }


def events(subjects, observations=None):
    """`subjects`: (id, X, times). `observations`: id -> values, else placeholders."""
    records, row = [], 0
    for sid, x, times in subjects:
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                        "kind": "covariate_value", "covariate": "X", "value": x})
        row += 1
        for k, t in enumerate(times):
            value = observations[sid][k] if observations else 1.0
            # A record at the dose's time is read after it (declared, never inferred).
            records.append({"subject": sid, "time": t, "order": 1 if t == 0.0 else None, "source_row": row,
                            "kind": "observation", "value": value})
            row += 1
    records.sort(key=lambda r: (r["subject"], r["time"], r["source_row"]))
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg"},
            "covariates": [{"id": "X", "value": {"type": "numeric", "unit": "1", "lower": -10.0, "upper": 10.0},
                            "missingness": {"policy": "forbidden"}}],
            "records": records}


def chart_mvn(mean=PRIOR_MEAN, cov=PRIOR_COV):
    return {"kind": "multivariate_normal", "parameters": ["THETA", "BETA"], "measure": "chart",
            "charts": ["identity_euclidean", "identity_euclidean"], "mean": list(mean),
            "covariance": [list(r) for r in cov]}


def prior(factors):
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


def proper_variance_factors():
    return [
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": math.log(TRUTH["SIGMA_ADD"]), "dispersion": {"sd": SIGMA_PRIOR_SD}}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA"],
         "input": {"convention": "mode", "matrix": [[TRUTH["OMEGA"]]], "df": IW_DF}},
    ]


def request(groups, prior_doc, theta, interest=None, start=0.0):
    coords = [{"target": {"kind": "parameter", "id": "THETA"}, "natural_value": theta},
              {"target": {"kind": "parameter", "id": "BETA"}, "natural_value": TRUTH["BETA"]},
              {"target": {"kind": "parameter", "id": "SIGMA_ADD"}, "natural_value": TRUTH["SIGMA_ADD"]},
              {"target": {"kind": "variance", "effect": "ETA"}, "natural_value": TRUTH["OMEGA"]}]
    r = {"schema_version": "mantra.experimental-design-request/v1alpha3",
         "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                         "local_point": {"coordinates": coords}},
         "design": {"horizon": {"start": start, "end": 8.0}, "groups": [
             {"id": g, "subjects": [subject], "size": size,
              "samples": [{"id": f"{g}_{k}", "time": t} for k, t in enumerate(times)]}
             for g, subject, size, times in groups]},
         "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1, "max_iterations": 1,
                    "gradient_tolerance": 1e-6, "start_spread": 1.0,
                    "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}}}
    if start < 0.0:
        # A sample at the dose's time is read after the dose, declared.
        r["design"]["tie_orders"] = {s["id"]: 1 for g in r["design"]["groups"] for s in g["samples"]
                                     if s["time"] == 0.0}
    if interest:
        r["parameters"] = {"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": i} for i in interest]}}
    if prior_doc is not None:
        r["analysis_prior"] = prior_doc
    return r


# ---- the oracle ---------------------------------------------------------------------------------

def fisher(groups, x_of, omega=TRUTH["OMEGA"], s=TRUTH["SIGMA_ADD"]):
    """The exact Gaussian Fisher information on (THETA, BETA, log s, log sqrt(omega))."""
    out = np.zeros((4, 4))
    for _, subject, size, times in groups:
        t = np.asarray(times, float)
        x = x_of[subject]
        design = np.column_stack([t, t * x])
        v = omega * np.outer(t, t) + s * s * np.eye(len(t))
        vi = np.linalg.inv(v)
        dv = [2 * s * s * np.eye(len(t)), 2 * omega * np.outer(t, t)]
        f = np.zeros((4, 4))
        f[:2, :2] = design.T @ vi @ design
        for a in range(2):
            for b in range(2):
                f[2 + a, 2 + b] = 0.5 * np.trace(vi @ dv[a] @ vi @ dv[b])
        out += size * f
    return out


def mean_precision(cov=PRIOR_COV):
    p = np.zeros((4, 4))
    p[:2, :2] = np.linalg.inv(np.asarray(cov))
    return p


def logdet(m):
    sign, value = np.linalg.slogdet(np.asarray(m))
    return value if sign > 0 else float("nan")


def schur_logdet(m, interest):
    m = np.asarray(m)
    nuisance = [i for i in range(len(m)) if i not in interest]
    return logdet(m) - logdet(m[np.ix_(nuisance, nuisance)])


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


class Runner:
    def __init__(self, mantra, work):
        self.mantra, self.work = str(mantra), Path(work)
        self.work.mkdir(parents=True, exist_ok=True)

    def files(self, name, model_doc, events_doc, request_doc):
        paths = {k: self.work / f"{name}.{k}.json" for k in ("model", "events", "request")}
        write(paths["model"], model_doc)
        write(paths["events"], events_doc)
        write(paths["request"], request_doc)
        return paths

    def design(self, name, model_doc, events_doc, request_doc, threads=1):
        p = self.files(name, model_doc, events_doc, request_doc)
        out = subprocess.run([self.mantra, "design-sampling", str(p["model"]), str(p["events"]), str(p["request"]),
                              "--threads", str(threads)], capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"{name}: {out.stderr.strip()[-2000:]}")
        return json.loads(out.stdout)


def check(results, name, ok, detail):
    results.append({"check": name, "passed": bool(ok), "detail": detail})


def run(mantra, work):
    runner = Runner(mantra, work)
    results, cases = [], {}
    base = [("lo", "low", 5, TIMES), ("mid", "mid", 4, TIMES), ("hi", "high", 7, TIMES)]
    template = [("low", -1.0, TIMES), ("mid", 0.5, TIMES), ("high", 1.0, TIMES)]
    x_of = {s: x for s, x, _ in template}
    m = model()
    ev = events(template)
    f = fisher(base, x_of)
    p = mean_precision()

    # A. Correlated target and nuisance prior: I_L, Q, ln det Q, the data-only criterion, the share.
    rep = runner.design("correlated", m, ev, request(base, prior([chart_mvn()]), TRUTH["THETA"]))
    world = rep["baseline"]["worlds"][0]
    info, q = np.asarray(world["information"]), np.asarray(world["approximate_posterior_precision"])
    diag = rep["analysis_prior"]["designs"][0]
    share = diag["worlds"][0]["information_share"]
    check(results, "information is the exact Gaussian Fisher information", rel(info, f) < TOL, rel(info, f))
    check(results, "Q = I_L + P", rel(q, f + p) < TOL, rel(q, f + p))
    check(results, "criterion is ln det Q", abs(rep["baseline"]["value"] - logdet(f + p)) < 1e-8,
          [rep["baseline"]["value"], logdet(f + p)])
    check(results, "data-only criterion is ln det I_L", abs(diag["criterion_data_only"] - logdet(f)) < 1e-8,
          [diag["criterion_data_only"], logdet(f)])
    trace = float(np.trace(np.linalg.solve(f + p, p)))
    total = sum(d["share"] for d in share["directions"])
    check(results, "the information share sums to tr(Q^-1 P)", abs(total - trace) < 1e-8, [total, trace])
    cases["correlated"] = {"criterion": rep["baseline"]["value"], "data_only": diag["criterion_data_only"],
                           "prior_share_trace": trace,
                           "posterior_sd": np.sqrt(np.diag(np.linalg.inv(f + p))).tolist()}

    # B. Ds for BETA, nuisance after the prior; at weaker and stronger priors.
    ds = {}
    for label, scale in (("weak", 4.0), ("moderate", 1.0), ("strong", 0.25)):
        cov = (np.asarray(PRIOR_COV) * scale).tolist()
        rep = runner.design(f"ds_{label}", m, ev, request(base, prior([chart_mvn(cov=cov)]), TRUTH["THETA"], ["BETA"]))
        want = schur_logdet(f + mean_precision(cov), [1])
        wrong = math.log(math.exp(schur_logdet(f, [1])) + mean_precision(cov)[1, 1])
        got = rep["baseline"]["value"]
        check(results, f"Ds({label}) is the Schur complement of Q", abs(got - want) < 1e-8, [got, want])
        check(results, f"Ds({label}) is not the data's Schur complement plus the prior's entry",
              abs(got - wrong) > 1e-3, [got, wrong])
        ds[label] = {"criterion": got, "oracle": want, "wrong_order": wrong,
                     "posterior_sd_beta": math.exp(-0.5 * got)}
    data_ds = schur_logdet(f, [1])
    check(results, "a stronger prior raises Ds, the data alone lowest",
          data_ds < ds["weak"]["criterion"] < ds["moderate"]["criterion"] < ds["strong"]["criterion"],
          [data_ds] + [ds[k]["criterion"] for k in ("weak", "moderate", "strong")])
    cases["ds"] = ds | {"data_only": data_ds}

    # C. The zero-data limit: records at t = 0 carry no mean or omega information.
    zero = [(g, s, n, [0.0]) for g, s, n, _ in base]
    zero_template = [(s, x, [0.0]) for s, x, _ in template]
    full_prior = prior([chart_mvn()] + proper_variance_factors())
    rep = runner.design("zero_data", m, events(zero_template), request(zero, full_prior, TRUTH["THETA"], start=-1.0))
    world = rep["baseline"]["worlds"][0]
    q = np.asarray(world["approximate_posterior_precision"])
    curvature = np.asarray(rep["analysis_prior"]["worlds"][0]["curvature"])
    iw = 2.0 * (IW_DF + 2.0) * TRUTH["OMEGA"] / TRUTH["OMEGA"]
    f0 = fisher(zero, x_of)
    check(results, "zero data: the information's mean block is zero", float(np.max(np.abs(np.asarray(world["information"])[:2, :2]))) == 0.0,
          np.asarray(world["information"])[:2, :2].tolist())
    check(results, "zero data: Q's mean block is the prior's precision", rel(q[:2, :2], p[:2, :2]) < TOL, rel(q[:2, :2], p[:2, :2]))
    check(results, "zero data: the inverse-Wishart's chart curvature is 2 psi / omega", abs(curvature[3, 3] - iw) < 1e-9 * iw,
          [float(curvature[3, 3]), iw])
    check(results, "zero data: Q's residual entry is the data's plus 1/sd^2",
          abs(q[2, 2] - (f0[2, 2] + SIGMA_PRIOR_SD ** -2)) < 1e-9 * q[2, 2], [float(q[2, 2]), f0[2, 2] + SIGMA_PRIOR_SD ** -2])
    posterior = np.linalg.inv(q)
    check(results, "zero data: the posterior of (THETA, BETA) is the prior",
          rel(posterior[:2, :2], PRIOR_COV) < 1e-9, posterior[:2, :2].tolist())
    cases["zero_data"] = {"q_mean_block": q[:2, :2].tolist(), "iw_curvature": float(curvature[3, 3]),
                          "posterior_cov_mean_block": posterior[:2, :2].tolist()}

    # D. Recentring: the policy-derived prior and Q transform by A = [[1, c], [0, 1]].
    base_prior = runner.work / "recentre.base-prior.json"
    policy = runner.work / "recentre.policy.json"
    centred_model = runner.work / "recentre.model.json"
    derived = runner.work / "recentre.derived-prior.json"
    write(base_prior, prior([chart_mvn()]))
    write(policy, {"schema_version": "mantra.prior-policy/v1alpha1", "label": "centre X at 0.5",
                   "steps": [{"kind": "recenter", "typical": "THETA", "coefficient": "BETA", "shift": CENTRE}]})
    write(centred_model, model(centred=True))
    out = subprocess.run([str(mantra), "prior", "policy", str(base_prior), "--request", str(policy),
                          "--model", str(centred_model), "--output", str(derived)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"prior policy: {out.stderr.strip()[-2000:]}")
    d = json.loads(derived.read_text())
    a = np.array([[1.0, CENTRE], [0.0, 1.0]])
    mvn = next(fct for fct in d["factors"] if fct["kind"] == "multivariate_normal")
    want_mean, want_cov = a @ np.asarray(PRIOR_MEAN), a @ np.asarray(PRIOR_COV) @ a.T
    check(results, "recentring: the derived prior is A m, A C A'",
          rel(mvn["mean"], want_mean) < 1e-12 and rel(mvn["covariance"], want_cov) < 1e-12,
          {"mean": mvn["mean"], "covariance": mvn["covariance"]})
    theta_c = TRUTH["THETA"] + CENTRE * TRUTH["BETA"]
    rep_c = runner.design("recentred", model(centred=True), ev, request(base, d, theta_c))
    q_c = np.asarray(rep_c["baseline"]["worlds"][0]["approximate_posterior_precision"])
    big_a = np.eye(4)
    big_a[:2, :2] = a
    inv_a = np.linalg.inv(big_a)
    want_q = inv_a.T @ (f + p) @ inv_a
    check(results, "recentring: Q' = A^-T Q A^-1", rel(q_c, want_q) < 1e-9, rel(q_c, want_q))
    cov, cov_c = np.linalg.inv(f + p), np.linalg.inv(q_c)
    check(results, "recentring: BETA's posterior variance is unchanged", abs(cov_c[1, 1] - cov[1, 1]) < 1e-12,
          [float(cov_c[1, 1]), float(cov[1, 1])])
    check(results, "recentring: the typical value's variance is a C a'", abs(cov_c[0, 0] - (a @ cov[:2, :2] @ a.T)[0, 0]) < 1e-12,
          [float(cov_c[0, 0]), float((a @ cov[:2, :2] @ a.T)[0, 0])])
    cases["recentred"] = {"theta_sd": [math.sqrt(cov[0, 0]), math.sqrt(cov_c[0, 0])],
                          "beta_sd": [math.sqrt(cov[1, 1]), math.sqrt(cov_c[1, 1])]}

    # E. Every subject at X = 1: the data identify THETA + BETA only. Q is rescued by the prior,
    # the data-only criterion is not evaluable and the pair is the prior's split, by name.
    flat = [("one", 1.0, TIMES)]
    one = [("g", "one", 16, TIMES)]
    rep = runner.design("rank_deficient", m, events(flat), request(one, prior([chart_mvn()]), TRUTH["THETA"]))
    f1 = fisher(one, {"one": 1.0})
    diag = rep["analysis_prior"]["designs"][0]
    split = rep["analysis_prior"].get("prior_split", [])
    q = np.asarray(rep["baseline"]["worlds"][0]["approximate_posterior_precision"])
    check(results, "rank deficient: the data's mean block has rank one", np.linalg.matrix_rank(f1[:2, :2]) == 1,
          f1[:2, :2].tolist())
    check(results, "rank deficient: the data-only criterion is not evaluable", diag.get("criterion_data_only") is None,
          diag.get("criterion_data_only"))
    check(results, "rank deficient: Q is the data's plus the prior's, and evaluable",
          rel(q, f1 + p) < TOL and rep["baseline"]["value"] is not None, rel(q, f1 + p))
    check(results, "rank deficient: the pair is reported as the prior's split",
          [(s["first"], s["second"]) for s in split] == [("THETA", "BETA")], split)
    directions = diag["worlds"][0]["information_share"]["directions"]
    top = max(d["share"] for d in directions)
    check(results, "rank deficient: one direction is the prior's alone (share 1)", abs(top - 1.0) < 1e-9, top)
    cases["rank_deficient"] = {"criterion": rep["baseline"].get("value"), "prior_split": split,
                               "shares": [d["share"] for d in directions]}

    # F. The Gaussian information gain about (THETA, BETA): from MANTRA's Ds over them, the closed
    # form and a Monte Carlo estimate of E[ln p(theta | y) - ln p(theta)].
    rep = runner.design("information_gain", m, ev, request(base, prior([chart_mvn()]), TRUTH["THETA"], ["THETA", "BETA"]))
    pm = np.linalg.inv(np.asarray(PRIOR_COV))
    closed = 0.5 * logdet(np.eye(2) + np.asarray(PRIOR_COV) @ f[:2, :2])
    from_mantra = 0.5 * (rep["baseline"]["value"] - logdet(pm))
    rng = np.random.default_rng(383)
    post_cov = np.linalg.inv(pm + f[:2, :2])
    draws, gains = 20000, []
    chol = np.linalg.cholesky(np.asarray(PRIOR_COV))
    subjects = []
    for _, subject, size, times in base:
        t = np.asarray(times)
        v = TRUTH["OMEGA"] * np.outer(t, t) + TRUTH["SIGMA_ADD"] ** 2 * np.eye(len(t))
        subjects.append((np.column_stack([t, t * x_of[subject]]), v, np.linalg.inv(v), np.linalg.cholesky(v), size))
    for _ in range(draws):
        theta = np.asarray(PRIOR_MEAN) + chol @ rng.standard_normal(2)
        rhs = pm @ np.asarray(PRIOR_MEAN)
        for xm, v, vi, lv, size in subjects:
            for _ in range(size):
                y = xm @ theta + lv @ rng.standard_normal(len(v))
                rhs = rhs + xm.T @ vi @ y
        mean = post_cov @ rhs
        r_post, r_prior = theta - mean, theta - np.asarray(PRIOR_MEAN)
        gains.append(-0.5 * logdet(post_cov) - 0.5 * r_post @ np.linalg.solve(post_cov, r_post)
                     + 0.5 * logdet(PRIOR_COV) + 0.5 * r_prior @ pm @ r_prior)
    mc, mc_se = float(np.mean(gains)), float(np.std(gains, ddof=1) / math.sqrt(draws))
    check(results, "information gain: MANTRA's criterion gives the closed form", abs(from_mantra - closed) < 1e-8,
          [from_mantra, closed])
    check(results, "information gain: the Monte Carlo estimate agrees within 4 MCSE", abs(mc - closed) < 4 * mc_se,
          [mc, mc_se, closed])
    cases["information_gain"] = {"closed_form": closed, "mantra": from_mantra, "monte_carlo": mc, "mcse": mc_se,
                                 "draws": draws}

    # G. A MAP fit of simulated records (12 subjects, X from -1 to 1): at the fit's own variance
    # estimates, the MAP of (THETA, BETA) is the GLS posterior mean, posterior_local's precision has
    # the mean block X' V^-1 X + P, and a contrast THETA + BETA x* (the typical rate at x* = 2,
    # outside the data's X) has the variance its covariance gives.
    rng = np.random.default_rng(3830)
    fit_subjects = [(f"s{i:02d}", float(x), TIMES) for i, x in enumerate(np.linspace(-1.0, 1.0, 12))]
    observations = {}
    for sid, x, times in fit_subjects:
        t = np.asarray(times)
        rate = TRUTH["THETA"] + TRUTH["BETA"] * x + rng.normal(0.0, math.sqrt(TRUTH["OMEGA"]))
        observations[sid] = (DOSE + rate * t + rng.normal(0.0, TRUTH["SIGMA_ADD"], len(t))).tolist()
    fit_dir = runner.work / "fit"
    fit_dir.mkdir(exist_ok=True)
    write(fit_dir / "model.json", m)
    write(fit_dir / "events.json", events(fit_subjects, observations))
    write(fit_dir / "prior.json", full_prior)
    out = subprocess.run([str(mantra), "fit", str(fit_dir / "model.json"), str(fit_dir / "events.json"),
                          "--population-prior", str(fit_dir / "prior.json"), "--bundle", str(fit_dir / "bundle"),
                          "--overwrite"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"fit: {out.stderr.strip()[-2000:]}")
    u = json.loads((fit_dir / "bundle" / "parameter-uncertainty.json").read_text())
    local = u["posterior_local"]
    point = u["fitted_point"]["natural_values"]
    theta_hat, s_hat, omega_hat = np.asarray(point[:2]), point[2], point[3]
    precision = np.zeros((2, 2))
    rhs = pm @ np.asarray(PRIOR_MEAN)
    for sid, x, times in fit_subjects:
        t = np.asarray(times)
        xm = np.column_stack([t, t * x])
        vi = np.linalg.inv(omega_hat * np.outer(t, t) + s_hat * s_hat * np.eye(len(t)))
        precision += xm.T @ vi @ xm
        rhs = rhs + xm.T @ vi @ (np.asarray(observations[sid]) - DOSE)
    gls = np.linalg.solve(precision + pm, rhs)
    full = np.asarray(local["metric_spectrum"]["unregularized_values"])
    covariance = np.asarray(local["coordinate_matrix_summary"]["covariance"])
    contrast = np.array([1.0, 2.0, 0.0, 0.0])
    check(results, "MAP fit: the estimate is the GLS posterior mean at its own variances", rel(theta_hat, gls) < 1e-6,
          {"map": theta_hat.tolist(), "gls": gls.tolist()})
    check(results, "MAP fit: posterior_local's mean block is X' V^-1 X + P", rel(full[:2, :2], precision + pm) < 1e-5,
          {"mantra": full[:2, :2].tolist(), "oracle": (precision + pm).tolist()})
    check(results, "MAP fit: posterior_local is qualified", local["metric_spectrum"]["outcome"] == "positive_definite",
          local["metric_spectrum"]["outcome"])
    conditional = float(contrast[:2] @ np.linalg.solve(precision + pm, contrast[:2]))
    check(results, "MAP fit: the contrast's variance is its covariance's",
          abs(float(contrast @ covariance @ contrast) - float(contrast @ np.linalg.solve(full, contrast)))
          < 1e-9 * float(contrast @ covariance @ contrast), float(contrast @ covariance @ contrast))
    cases["map_fit"] = {"map": theta_hat.tolist(), "gls_posterior_mean": gls.tolist(),
                        "contrast_x": 2.0, "contrast_sd": math.sqrt(float(contrast @ covariance @ contrast)),
                        "contrast_sd_given_variances": math.sqrt(conditional),
                        "note": "the second holds the variance parameters at their estimates; the first carries "
                                "their uncertainty through the observed metric's cross terms"}
    return {"checks": results, "cases": cases}
