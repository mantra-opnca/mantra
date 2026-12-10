"""Categorical and Kaplan-Meier VPC evidence (issue #87, validation/vpc/README.md).

Two designs, each simulated once from its model as the observed data and 200 times as the
check's replicates:

- counts: a Poisson endpoint on a one-compartment oral model (45 subjects, 25, 50 or 100 mg, seven
  samples), checked as the proportion of records with 0, 1, 2, 3 and 4 or more counts per sample
  time, and per dose group on declared edges;
  The same subjects and doses with seven sampling times each drawn uniformly from 0.25 to 24 h are
  checked binless: kernel-weighted proportions (Silverman's bandwidth) and a penalized multinomial
  logit (cubic P-splines, the smoothing parameter by AIC), overall and per dose group;
- event times: a proportional-hazards Weibull endpoint (60 subjects, 1 or 2 mg IV, one event time
  each, followed for 8 h and right-censored there), checked as Kaplan-Meier curves read every
  half hour, overall and per dose group.

Each runs against its true model and a misspecified control (counts: twice the truth's
volume; event times: Weibull shape 1 instead of 1.6). An independent pure-Python oracle forms
every proportion, curve, interval and denominator from the event documents and simulation reports
alone, and every value of each summary is compared with it within a relative `1e-12`. The penalized
logit is checked against an independent fit (scipy's B-spline design matrix, a reference-category
parametrization with the centred penalty, `trust-exact`): every fit's objective, edf, AIC and
probabilities, the chosen smoothing parameter and every interval, within `1e-7`. Three checks
declare a record selection (`select`); the oracle applies it from the request on its own and must
keep the same records, counted by the same reasons. Requests the check must refuse are run and
their messages kept. The figures are drawn with `mantra plot vpc`.

    python3 validation/scripts/vpc_discrete_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

COUNT_MODEL = "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
EVENT_MODEL = "validation/tte/fixtures/weibull_ph_right_censored.model.json"
# Issue #394: a mixture of a point mass at zero and a Poisson is a count.
ZIP_MODEL = "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json"
ZIP_EVENTS = "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json"
REPLICATES = 200
SEED = 87
TOLERANCE = 1e-12
FIT_TOLERANCE = 1e-7
COUNT_TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
COUNT_DOSES = [25.0, 50.0, 100.0]
COUNT_SUBJECTS = 45
EVENT_SUBJECTS = 60
FOLLOW_UP = 8.0
GRID = [0.5 * i for i in range(17)]


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def covariate_block(name, levels):
    return [{"id": name, "value": {"type": "categorical", "levels": levels},
             "missingness": {"policy": "forbidden"}}]


# --- Designs --------------------------------------------------------------------------------


def scattered_times(subject_index):
    """Seven sampling times per subject drawn uniformly from [0.25, 24] h (a binless design)."""
    rng = random.Random(9087 + subject_index)
    return sorted(round(rng.uniform(0.25, 24.0), 2) for _ in range(len(COUNT_TIMES)))


def count_events(values, scattered=False):
    records, row = [], 0
    for i in range(COUNT_SUBJECTS):
        s = f"c{i + 1:02d}"
        dose = COUNT_DOSES[i % 3]
        records.append({"subject": s, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": dose})
        row += 1
        records.append({"subject": s, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                        "covariate": "DOSEGRP", "value": f"{int(dose)} mg"})
        row += 1
        for t in (scattered_times(i) if scattered else COUNT_TIMES):
            records.append({"subject": s, "time": t, "order": None, "source_row": row, "kind": "observation",
                            "value": values(s, row)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "1"},
            "covariates": covariate_block("DOSEGRP", [f"{int(d)} mg" for d in COUNT_DOSES]),
            "records": records}


def event_events(values):
    records, row = [], 0
    for i in range(EVENT_SUBJECTS):
        s = f"e{i + 1:02d}"
        dose = 1.0 if i % 2 == 0 else 2.0
        records.append({"subject": s, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": dose})
        row += 1
        records.append({"subject": s, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                        "covariate": "DOSEGRP", "value": f"{int(dose)} mg"})
        row += 1
        t = values(s, row)
        if t is None:
            records.append({"subject": s, "time": 0.0, "order": 1, "source_row": row,
                            "kind": "censored_observation", "direction": "right", "uloq": FOLLOW_UP})
        else:
            records.append({"subject": s, "time": 0.0, "order": 1, "source_row": row, "kind": "observation",
                            "value": t})
        row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": covariate_block("DOSEGRP", ["1 mg", "2 mg"]),
            "records": records}


def observed(binary, model, design_fn, seed, path, scratch, transform):
    design = scratch / f"{path.stem}.design.json"
    write_json(design, design_fn(lambda s, r: 1.0))
    once = scratch / f"{path.stem}.once.json"
    run(binary, "simulate", model, str(design), "--replicates", "1", "--seed", str(seed), "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}
    write_json(path, design_fn(lambda s, r: transform(drawn[(s, r)])))
    return path


def control_model(path, source, parameter, factor):
    model = json.loads(Path(source).read_text())
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == parameter:
            p["value"] = p["value"] * factor
    model["scientific_model"]["id"] += f"_{parameter.lower()}_misspecified"
    write_json(path, model)
    return path


# --- Requests -------------------------------------------------------------------------------

KERNEL = {"kind": "binless", "grid_points": 25,
          "method": {"kind": "kernel_proportion", "bandwidth": {"kind": "silverman"}}}
LOGIT = {"kind": "binless", "grid_points": 25,
         "method": {"kind": "penalized_multinomial_logit", "coefficients": 8,
                    "lambda": {"kind": "aic", "candidates": [0.01, 0.1, 1.0, 10.0, 100.0]}}}


def categorical_request(**overrides):
    base = {"schema_version": "mantra.categorical-vpc-request/v1alpha1", "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 20}, "categories": {"kind": "counts", "maximum": 4},
            "quantile_type": "type7", "interval": 0.9, "minimum_records": 5,
            "design_assumptions": "doses and sampling as recorded; no dropout", "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


def survival_request(**overrides):
    base = {"schema_version": "mantra.survival-vpc-request/v1alpha1", "times": GRID,
            "administrative_censoring": FOLLOW_UP, "quantile_type": "type7", "interval": 0.9,
            "design_assumptions": "every subject followed for 8 h; no other dropout",
            "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


# --- The oracle -----------------------------------------------------------------------------


def q7(values, p):
    """Hyndman-Fan type 7, written out."""
    v = sorted(values)
    if not v:
        return None
    h = (len(v) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def strata_of(doc, stratify):
    out = {}
    for r in doc["records"]:
        if r["kind"] == "covariate_value" and stratify and r["covariate"] == stratify["covariate"]:
            out[r["subject"]] = f"{stratify['covariate']} = {r['value']}"
    return out


def selected(doc, req):
    """The observation-class records the request's selection keeps, as (subject, source_row), and
    the records left out by reason; None where it declares none. Written from the request, not
    the check: baseline covariates, dose number (distinct dose times at or before the record),
    then the time window."""
    sel = req.get("select")
    if not sel:
        return None, None
    covariates, doses = {}, {}
    for r in doc["records"]:
        if r["kind"] == "covariate_value":
            covariates.setdefault(r["subject"], {})[r["covariate"]] = r["value"]
        elif r["kind"] == "dose":
            doses.setdefault(r["subject"], set()).add(r["time"])
    keep, left = set(), {}
    for r in doc["records"]:
        if r["kind"] not in ("observation", "censored_observation"):
            continue
        subject = r["subject"]
        reason = None
        for c in sel.get("covariates", []):
            v = covariates[subject][c["covariate"]]
            ok = v in c["levels"] if c["kind"] == "levels" else \
                (c.get("from") is None or v >= c["from"]) and (c.get("to") is None or v < c["to"])
            if not ok:
                reason = "covariate"
                break
        times = sorted(doses.get(subject, ()))
        n = sum(1 for t in times if t <= r["time"])
        if reason is None and "doses" in sel:
            d = sel["doses"]
            ok = (n > 0 and n == len(times)) if d["kind"] == "last" else \
                (n >= d["from"] and (d.get("to") is None or n <= d["to"]))
            reason = None if ok else "dose_number"
        if reason is None and "time" in sel:
            w = sel["time"]
            x = r["time"] if w["on"]["kind"] == "time" else (None if n == 0 else r["time"] - times[n - 1])
            if x is None:
                reason = "before_first_dose"
            elif (w.get("from") is not None and x < w["from"]) or (w.get("to") is not None and x > w["to"]):
                reason = "time_window"
        if reason is None:
            keep.add((subject, r["source_row"]))
        else:
            left[reason] = left.get(reason, 0) + 1
    return keep, left


def kept_by(doc, req):
    keep, _ = selected(doc, req)
    return (lambda r: True) if keep is None else (lambda r: (r["subject"], r["source_row"]) in keep)


def simulated_map(sim):
    out = {}
    for r in sim["records"]:
        out[(r["subject"], r["source_row"], r["replicate"])] = r
    return out


def category(req, v):
    c = req["categories"]
    if c["kind"] == "counts":
        assert v >= 0 and v == int(v)
        return min(int(v), c["maximum"])
    return c["levels"].index(v)


def oracle_categorical(doc, sim, req):
    reps = sim["provenance"]["replicates"]
    s_map = simulated_map(sim)
    strata = strata_of(doc, req.get("stratify"))
    k = (req["categories"]["maximum"] + 1) if req["categories"]["kind"] == "counts" else len(req["categories"]["levels"])
    kept = kept_by(doc, req)
    recs = [r for r in doc["records"] if r["kind"] == "observation" and kept(r)]
    groups = {}
    for r in recs:
        groups.setdefault(strata.get(r["subject"], "all"), []).append(r)
    out = {}
    lo_p = (1 - req["interval"]) / 2
    for name, rs in groups.items():
        b = req["binning"]
        if b["kind"] == "distinct_x":
            xs = sorted({r["time"] for r in rs})
            bins = [[r for r in rs if r["time"] == x] for x in xs]
            bounds = [(x, x) for x in xs]
        else:
            e = b["edges"]
            bins, bounds = [], []
            for i in range(len(e) - 1):
                last = i == len(e) - 2
                bins.append([r for r in rs if e[i] <= r["time"] < e[i + 1] or (last and r["time"] == e[i + 1])])
                bounds.append((e[i], e[i + 1]))
        rows = []
        for members, (lo, hi) in zip(bins, bounds):
            n = len(members)
            counts = [0] * k
            for r in members:
                counts[category(req, r["value"])] += 1
            per = [[] for _ in range(k)]
            absent = 0
            for rep in range(reps):
                c = [0] * k
                present = 0
                for r in members:
                    s = s_map.get((r["subject"], r["source_row"], rep))
                    if s is None or s["simulated_observation"] is None or s["record_state"] != "observed":
                        absent += 1
                        continue
                    c[category(req, s["simulated_observation"])] += 1
                    present += 1
                if present >= req["minimum_records"]:
                    for j in range(k):
                        per[j].append(c[j] / present)
            rows.append({
                "lower": lo, "upper": hi, "x": q7([r["time"] for r in members], 0.5), "records": n,
                "observed_counts": counts, "absent": absent,
                "proportions": [{
                    "observed": counts[j] / n if n >= req["minimum_records"] else None,
                    "median": q7(per[j], 0.5), "lower": q7(per[j], lo_p), "upper": q7(per[j], 1 - lo_p),
                    "defined": len(per[j])} for j in range(k)],
            })
        out[name] = rows
    return out


def fold(values):
    """A left-to-right sum, as Rust's `sum` is (Python's `sum` compensates)."""
    total = 0.0
    for v in values:
        total += v
    return total


def silverman(xs):
    n = len(xs)
    mean = fold(xs) / n
    sd = math.sqrt(fold([(x - mean) * (x - mean) for x in xs]) / (n - 1))
    iqr = q7(xs, 0.75) - q7(xs, 0.25)
    spread = min(sd, iqr / 1.34) if iqr > 0 else sd
    return 0.9 * spread * n ** -0.2


def kernel_shares(values, weights, k):
    shares, total, s, s2 = [0.0] * k, 0.0, 0.0, 0.0
    for v, w in zip(values, weights):
        if v is not None:
            shares[v] += w
            total += w
            s += w
            s2 += w * w
    return [x / total for x in shares] if total > 0 else shares, (s * s / s2 if s2 > 0 else 0.0)


def logit_fit(xs, ys, k, q, lo, hi, lam):
    """The penalized multinomial logit, independently: the reference category held at zero and the
    centred penalty sum_k ||D (c_k - mean c)||^2, which is the symmetric one since neither it nor the
    likelihood moves with a shift common to every category."""
    counts = [ys.count(c) for c in range(k)]
    present = [c for c in range(k) if counts[c]]
    m = len(present)
    if m == 1:
        def prob(x):
            return [1.0 if c == present[0] else 0.0 for c in range(k)]
        return {"objective": 0.0, "nll": 0.0, "edf": 0.0, "prob": prob, "ok": True}
    dx = (hi - lo) / (q - 3)
    knots = np.array([lo + (j - 3) * dx for j in range(q + 4)])
    knots[3], knots[q] = lo, hi

    def design(x):
        return BSpline.design_matrix(np.asarray(x, dtype=float), knots, 3).toarray()

    X = design(xs)
    local = [present.index(c) for c in ys]
    Y = np.zeros((len(ys), m))
    Y[np.arange(len(ys)), local] = 1.0
    D = np.diff(np.eye(q), 2, axis=0)
    S = D.T @ D
    M = np.eye(m) - 1.0 / m

    def unpack(theta):
        C = np.zeros((m, q))
        C[: m - 1] = theta.reshape(m - 1, q)
        return C

    def parts(theta):
        C = unpack(theta)
        E = X @ C.T
        nll = float(np.sum(logsumexp(E, axis=1) - np.sum(E * Y, axis=1)))
        pen = 0.5 * lam * float(np.trace(M @ C @ S @ C.T))
        return C, E, nll, pen

    def f(theta):
        _, _, nll, pen = parts(theta)
        return nll + pen

    def grad(theta):
        C, E, _, _ = parts(theta)
        P = np.exp(E - logsumexp(E, axis=1, keepdims=True))
        return (((P - Y).T @ X) + lam * (M @ C @ S))[: m - 1].ravel()

    def information(theta):
        C, E, _, _ = parts(theta)
        P = np.exp(E - logsumexp(E, axis=1, keepdims=True))
        H = np.zeros(((m - 1) * q, (m - 1) * q))
        for a in range(m - 1):
            for b in range(m - 1):
                w = P[:, a] * ((a == b) - P[:, b])
                H[a * q:(a + 1) * q, b * q:(b + 1) * q] = X.T @ (X * w[:, None])
        return H

    def hess(theta):
        H = information(theta)
        for a in range(m - 1):
            for b in range(m - 1):
                H[a * q:(a + 1) * q, b * q:(b + 1) * q] += lam * M[a, b] * S
        return H

    res = minimize(f, np.zeros((m - 1) * q), jac=grad, hess=hess, method="trust-exact",
                   options={"gtol": 1e-10, "maxiter": 500})
    # trust-exact stops short of its own gtol where a step's predicted decrease is below rounding
    # ("a bad approximation"); the optimum is judged by the gradient reached, not by that message.
    if np.max(np.abs(grad(res.x))) > 1e-6 or np.max(np.abs(res.x)) > 1e4:
        return {"ok": False, "reason": res.message}
    C, _, nll, pen = parts(res.x)
    edf = float(np.trace(np.linalg.solve(hess(res.x), information(res.x))))

    def prob(x):
        e = design([x])[0] @ C.T
        p = np.exp(e - logsumexp(e))
        out = [0.0] * k
        for j, c in enumerate(present):
            out[c] = float(p[j])
        return out
    return {"objective": nll + pen, "nll": nll, "edf": edf, "prob": prob, "ok": True}


def oracle_binless(doc, sim, req):
    reps = sim["provenance"]["replicates"]
    s_map = simulated_map(sim)
    strata = strata_of(doc, req.get("stratify"))
    k = (req["categories"]["maximum"] + 1) if req["categories"]["kind"] == "counts" else len(req["categories"]["levels"])
    groups = {}
    kept = kept_by(doc, req)
    for r in doc["records"]:
        if r["kind"] == "observation" and kept(r):
            groups.setdefault(strata.get(r["subject"], "all"), []).append(r)
    b = req["binning"]
    method = b["method"]
    lo_p = (1 - req["interval"]) / 2
    minimum = req["minimum_records"]
    out = {}
    for name, rs in groups.items():
        xs = [r["time"] for r in rs]
        obs = [category(req, r["value"]) for r in rs]
        rep_values = []
        for rep in range(reps):
            values = []
            for r in rs:
                s = s_map.get((r["subject"], r["source_row"], rep))
                ok = s is not None and s["simulated_observation"] is not None and s["record_state"] == "observed"
                values.append(category(req, s["simulated_observation"]) if ok else None)
            rep_values.append(values)
        lo, hi = min(xs), max(xs)
        g = b["grid_points"]
        grid = [lo] if lo == hi else [lo + (hi - lo) * i / (g - 1) for i in range(g)]
        observed = [None] * len(grid)
        simulated = [[None] * len(grid) for _ in range(reps)]
        n_eff = [None] * len(grid)
        smoothing = {}
        if method["kind"] == "kernel_proportion":
            bw = method["bandwidth"]
            h = bw["h"] if bw["kind"] == "value" else silverman(xs)
            smoothing["bandwidth"] = h
            for gi, at in enumerate(grid):
                weights = [math.exp(-0.5 * ((x - at) / h) ** 2) for x in xs]
                shares, ne = kernel_shares(obs, weights, k)
                n_eff[gi] = ne
                observed[gi] = shares if ne >= minimum else None
                for rep, values in enumerate(rep_values):
                    shares, ne = kernel_shares(values, weights, k)
                    if ne >= minimum:
                        simulated[rep][gi] = shares
        else:
            q = method["coefficients"]
            lam = method["lambda"]
            candidates = [lam["lambda"]] if lam["kind"] == "value" else lam["candidates"]
            fits = [logit_fit(xs, obs, k, q, lo, hi, c) for c in candidates]
            scores = [2 * f["nll"] + 2 * f["edf"] if f["ok"] else None for f in fits]
            if lam["kind"] == "value":
                chosen = 0
            else:
                chosen = min((i for i, a in enumerate(scores) if a is not None), key=lambda i: scores[i])
            smoothing["criterion"] = [{"lambda": c, "objective": f.get("objective"), "edf": f.get("edf"),
                                       "aic": a} for c, f, a in zip(candidates, fits, scores)]
            smoothing["lambda"] = candidates[chosen]
            fit = fits[chosen]
            for gi, at in enumerate(grid):
                observed[gi] = fit["prob"](at) if fit["ok"] else None
            objectives, failed = [], []
            for rep, values in enumerate(rep_values):
                pairs = [(x, v) for x, v in zip(xs, values) if v is not None]
                if len(pairs) < minimum:
                    objectives.append(None)
                    continue
                f = logit_fit([p[0] for p in pairs], [p[1] for p in pairs], k, q, lo, hi, candidates[chosen])
                if not f["ok"]:
                    objectives.append(None)
                    failed.append(rep)
                    continue
                objectives.append(f["objective"])
                for gi, at in enumerate(grid):
                    simulated[rep][gi] = f["prob"](at)
            smoothing["replicate_objectives"] = objectives
            smoothing["failed"] = failed
        points = []
        for gi, at in enumerate(grid):
            props = []
            for c in range(k):
                per = [curve[gi][c] for curve in simulated if curve[gi] is not None]
                props.append({"observed": observed[gi][c] if observed[gi] is not None else None,
                              "median": q7(per, 0.5), "lower": q7(per, lo_p), "upper": q7(per, 1 - lo_p),
                              "defined": len(per)})
            points.append({"x": at, "effective_records": n_eff[gi], "proportions": props})
        counts = [obs.count(c) for c in range(k)]
        out[name] = {"records": len(rs), "observed_counts": counts, "points": points, "smoothing": smoothing,
                     "absent": sum(v is None for values in rep_values for v in values)}
    return out


def km(obs):
    """(steps [(t, at risk, events, S)], last) with events before censorings at one time."""
    obs = sorted(obs)
    steps, at_risk, s, i = [], len(obs), 1.0, 0
    while i < len(obs):
        t = obs[i][0]
        j = i
        d = 0
        while j < len(obs) and obs[j][0] == t:
            d += obs[j][1]
            j += 1
        if d:
            s *= 1 - d / at_risk
            steps.append((t, at_risk, d, s))
        at_risk -= j - i
        i = j
    return steps, (obs[-1][0] if obs else 0.0)


def km_at(steps, last, t):
    if t > last and not (steps and steps[-1][3] == 0.0):
        return None
    s = 1.0
    for step in steps:
        if step[0] <= t:
            s = step[3]
    return s


def oracle_survival(doc, sim, req):
    reps = sim["provenance"]["replicates"]
    s_map = simulated_map(sim)
    strata = strata_of(doc, req.get("stratify"))
    c = req.get("administrative_censoring")

    def admin(t, e):
        return (c, 0) if c is not None and t > c else (t, e)

    groups = {}
    kept = kept_by(doc, req)
    for r in doc["records"]:
        if not kept(r):
            continue
        if r["kind"] == "observation":
            groups.setdefault(strata.get(r["subject"], "all"), []).append((r, admin(r["value"], 1)))
        elif r["kind"] == "censored_observation":
            groups.setdefault(strata.get(r["subject"], "all"), []).append((r, admin(r["uloq"], 0)))
    lo_p = (1 - req["interval"]) / 2
    out = {}
    for name, members in groups.items():
        obs = [o for _, o in members]
        steps, last = km(obs)
        per = [[] for _ in req["times"]]
        absent = 0
        for rep in range(reps):
            sims = []
            for r, _ in members:
                s = s_map.get((r["subject"], r["source_row"], rep))
                if s is None:
                    absent += 1
                    continue
                v = s["simulated_observation"]
                if s["record_state"] == "censored":
                    sims.append(admin(s["uloq"], 0))
                else:
                    sims.append(admin(v, 1))
            st, la = km(sims)
            for i, t in enumerate(req["times"]):
                v = km_at(st, la, t)
                if v is not None:
                    per[i].append(v)
        out[name] = {
            "subjects": len(obs), "events": sum(e for _, e in obs), "censored": sum(1 - e for _, e in obs),
            "steps": steps, "last": last, "absent": absent,
            "points": [{"observed": km_at(steps, last, t), "at_risk": sum(1 for o in obs if o[0] >= t),
                        "median": q7(per[i], 0.5), "lower": q7(per[i], lo_p), "upper": q7(per[i], 1 - lo_p),
                        "defined": len(per[i])} for i, t in enumerate(req["times"])],
        }
    return out


# --- Comparison -----------------------------------------------------------------------------


class Compare:
    def __init__(self):
        self.compared = 0
        self.mismatches = []

    def __call__(self, what, a, b):
        self.compared += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a is not None and b is not None:
            same = abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))
        else:
            same = a == b
        if not same:
            self.mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")


def compare_categorical(summary, expected):
    c = Compare()
    c("strata", sorted(s["name"] for s in summary["strata"]), sorted(expected))
    for s in summary["strata"]:
        e = expected[s["name"]]
        c(f"{s['name']} bins", len(s["bins"]), len(e))
        for i, (b, eb) in enumerate(zip(s["bins"], e)):
            where = f"{s['name']} bin {i}"
            for field, key in (("lower", "lower"), ("upper", "upper"), ("x", "x"), ("records", "records"),
                               ("observed_counts", "observed_counts"), ("simulated_absent", "absent")):
                c(f"{where} {field}", b[field], eb[key])
            for j, (p, ep) in enumerate(zip(b["proportions"], eb["proportions"])):
                for field in ("observed", "median", "lower", "upper"):
                    c(f"{where} category {j} {field}", p.get(field), ep[field])
                c(f"{where} category {j} defined", p["defined_replicates"], ep["defined"])
    return c


def compare_binless(summary, expected, logit):
    c = Compare()
    fit = Compare()
    c("strata", sorted(s["name"] for s in summary["strata"]), sorted(expected))

    def close(what, a, b, tolerance):
        fit.compared += 1
        if a is None or b is None:
            if a is not b:
                fit.mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")
        elif abs(a - b) > tolerance * max(1.0, abs(a), abs(b)):
            fit.mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")

    # Kernel values are formed by the same arithmetic and compared to 1e-12; a logit fit is an
    # optimum reached by two optimizers and compared to FIT_TOLERANCE.
    value = (lambda w, a, b: close(w, a, b, FIT_TOLERANCE)) if logit else c
    for s in summary["strata"]:
        e = expected[s["name"]]
        b = s["binless"]
        for field, key in (("records", "records"), ("observed_counts", "observed_counts"),
                           ("simulated_absent", "absent")):
            c(f"{s['name']} {field}", b[field], e[key])
        sm, es = b["smoothing"], e["smoothing"]
        if logit:
            c(f"{s['name']} lambda", sm["lambda"], es["lambda"])
            for crit, ec in zip(sm["criterion"], es["criterion"]):
                for field in ("objective", "edf", "aic"):
                    close(f"{s['name']} lambda {crit['lambda']} {field}", crit.get(field), ec[field],
                          FIT_TOLERANCE)
            c(f"{s['name']} failed fits", [f["replicate"] for f in sm.get("failed_fits", [])], es["failed"])
            for i, (a, eo) in enumerate(zip(sm["replicate_objectives"], es["replicate_objectives"])):
                close(f"{s['name']} replicate {i} objective", a, eo, FIT_TOLERANCE)
        else:
            c(f"{s['name']} bandwidth", sm["bandwidth"], es["bandwidth"])
        c(f"{s['name']} points", len(b["points"]), len(e["points"]))
        for p, ep in zip(b["points"], e["points"]):
            where = f"{s['name']} x={p['x']:.4g}"
            c(f"{where} x", p["x"], ep["x"])
            if not logit:
                c(f"{where} effective records", p.get("effective_records"), ep["effective_records"])
            for j, (pp, epp) in enumerate(zip(p["proportions"], ep["proportions"])):
                for field in ("observed", "median", "lower", "upper"):
                    value(f"{where} category {j} {field}", pp.get(field), epp[field])
                c(f"{where} category {j} defined", pp["defined_replicates"], epp["defined"])
    c.compared += fit.compared
    c.mismatches += fit.mismatches
    return c


def compare_survival(summary, expected):
    c = Compare()
    c("strata", sorted(s["name"] for s in summary["strata"]), sorted(expected))
    for s in summary["strata"]:
        e = expected[s["name"]]
        for field in ("subjects", "events", "censored"):
            c(f"{s['name']} {field}", s[field], e[field])
        c(f"{s['name']} last", s["observed_last"], e["last"])
        c(f"{s['name']} absent", s["simulated_absent"], e["absent"])
        c(f"{s['name']} steps", len(s["observed_curve"]), len(e["steps"]))
        for i, (st, es) in enumerate(zip(s["observed_curve"], e["steps"])):
            for field, j in (("time", 0), ("at_risk", 1), ("events", 2), ("survival", 3)):
                c(f"{s['name']} step {i} {field}", st[field], es[j])
        for p, ep in zip(s["points"], e["points"]):
            where = f"{s['name']} t={p['time']}"
            for field in ("observed", "median", "lower", "upper"):
                c(f"{where} {field}", p.get(field), ep[field])
            c(f"{where} at risk", p["at_risk"], ep["at_risk"])
            c(f"{where} defined", p["defined_replicates"], ep["defined"])
    return c


def outside(summary, kind):
    """Observed values outside the simulated interval, and how many were compared."""
    out = total = 0
    for s in summary["strata"]:
        if kind == "categorical":
            at = [b["proportions"] for b in s.get("bins", [])]
            at += [p["proportions"] for p in (s.get("binless") or {}).get("points", [])]
            for proportions in at:
                for p in proportions:
                    if p.get("observed") is None or p.get("lower") is None:
                        continue
                    total += 1
                    out += not (p["lower"] <= p["observed"] <= p["upper"])
        else:
            for p in s["points"]:
                if p.get("observed") is None or p.get("lower") is None:
                    continue
                total += 1
                out += not (p["lower"] <= p["observed"] <= p["upper"])
    return out, total


# --- Main -----------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    os.chdir(args.root)
    root = Path(".")
    binary = args.binary
    layer = root / "validation" / "vpc"
    fixtures = layer / "fixtures"
    summaries = layer / "reports" / "summaries"
    checks, refusals = [], []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        counts_path = observed(binary, COUNT_MODEL, count_events, 4087, fixtures / "counts.events.json", scratch,
                               lambda v: v)
        events_path = observed(binary, EVENT_MODEL, event_events, 5087, fixtures / "event_times.events.json",
                               scratch, lambda v: None if v > FOLLOW_UP else float(f"{v:.6g}"))
        scattered_path = observed(binary, COUNT_MODEL, lambda v: count_events(v, scattered=True), 6087,
                                  fixtures / "counts_scattered.events.json", scratch, lambda v: v)
        count_control = control_model(fixtures / "counts_misspecified.model.json", COUNT_MODEL, "V", 2.0)
        event_control = control_model(fixtures / "event_times_misspecified.model.json", EVENT_MODEL, "K", 1 / 1.6)
        sims = {}
        for name, model, events in (("counts", COUNT_MODEL, counts_path), ("counts_control", count_control, counts_path),
                                    ("events", EVENT_MODEL, events_path), ("events_control", event_control, events_path),
                                    ("scattered", COUNT_MODEL, scattered_path),
                                    ("scattered_control", count_control, scattered_path),
                                    ("zero_inflated", ZIP_MODEL, ZIP_EVENTS)):
            path = scratch / f"{name}.simulation.json"
            run(binary, "simulate", str(model), str(events), "--replicates", str(REPLICATES), "--seed", str(SEED),
                "--output", str(path))
            sims[name] = json.loads(path.read_text())
        plan = [
            ("categorical_counts", "categorical", COUNT_MODEL, counts_path, "counts", categorical_request(),
             "Counts per sample time: 0, 1, 2, 3, 4 or more"),
            ("categorical_counts_stratified", "categorical", COUNT_MODEL, counts_path, "counts",
             categorical_request(binning={"kind": "edges", "edges": [0, 1.5, 6, 24], "closed": "left"},
                                 categories={"kind": "counts", "maximum": 2},
                                 stratify={"covariate": "DOSEGRP"}),
             "Declared time edges per dose group: 0, 1, 2 or more"),
            ("categorical_counts_control", "categorical", count_control, counts_path, "counts_control",
             categorical_request(), "The first check on a model with twice the truth's volume"),
            ("categorical_counts_kernel", "categorical", COUNT_MODEL, scattered_path, "scattered",
             categorical_request(binning=KERNEL), "Binless: kernel proportions, Silverman's bandwidth"),
            ("categorical_counts_kernel_control", "categorical", count_control, scattered_path, "scattered_control",
             categorical_request(binning=KERNEL), "The kernel check on the misspecified model"),
            ("categorical_counts_logit", "categorical", COUNT_MODEL, scattered_path, "scattered",
             categorical_request(binning=LOGIT),
             "Binless: penalized multinomial logit, 8 cubic P-spline coefficients, lambda by AIC"),
            ("categorical_counts_logit_stratified", "categorical", COUNT_MODEL, scattered_path, "scattered",
             categorical_request(binning=LOGIT, categories={"kind": "counts", "maximum": 2},
                                 stratify={"covariate": "DOSEGRP"}),
             "The logit per dose group: 0, 1, 2 or more"),
            ("categorical_counts_logit_control", "categorical", count_control, scattered_path, "scattered_control",
             categorical_request(binning=LOGIT), "The logit check on the misspecified model"),
            ("categorical_counts_selected", "categorical", COUNT_MODEL, counts_path, "counts",
             categorical_request(select={"covariates": [{"kind": "levels", "covariate": "DOSEGRP",
                                                         "levels": ["50 mg", "100 mg"]}],
                                         "time": {"on": {"kind": "time"}, "to": 12.0}}),
             "Declared selection: the 50 and 100 mg groups, samples to 12 h"),
            ("categorical_counts_kernel_selected", "categorical", COUNT_MODEL, scattered_path, "scattered",
             categorical_request(binning=KERNEL,
                                 select={"covariates": [{"kind": "levels", "covariate": "DOSEGRP",
                                                         "levels": ["100 mg"]}],
                                         "time": {"on": {"kind": "time_after_dose"}, "from": 1.0}}),
             "Declared selection, binless: the 100 mg group from 1 h after the dose"),
            ("survival_selected", "survival", EVENT_MODEL, events_path, "events",
             survival_request(select={"covariates": [{"kind": "levels", "covariate": "DOSEGRP", "levels": ["2 mg"]}]}),
             "Declared selection: the 2 mg group"),
            ("categorical_zero_inflated", "categorical", ZIP_MODEL, ZIP_EVENTS, "zero_inflated",
             categorical_request(),
             "A zero-inflated Poisson (a point mass at zero mixed with a Poisson): 0, 1, 2, 3, 4 or more"),
            ("survival", "survival", EVENT_MODEL, events_path, "events", survival_request(),
             "Kaplan-Meier, read every half hour to the 8 h follow-up"),
            ("survival_stratified", "survival", EVENT_MODEL, events_path, "events",
             survival_request(stratify={"covariate": "DOSEGRP"}), "The same per dose group"),
            ("survival_control", "survival", event_control, events_path, "events_control", survival_request(),
             "The first check on a Weibull shape of 1 (exponential) instead of 1.6"),
        ]
        for name, kind, model, events, sim_name, req, description in plan:
            req_path = fixtures / "requests" / f"{name}.json"
            write_json(req_path, req)
            sim_path = scratch / f"{sim_name}.simulation.json"
            out = summaries / f"{name}.json"
            run(binary, "vpc", str(model), str(events), "--simulation", str(sim_path), "--request", str(req_path),
                "--output", str(out))
            summary = json.loads(out.read_text())
            doc = json.loads(Path(events).read_text())
            if kind == "categorical" and req["binning"]["kind"] == "binless":
                cmp = compare_binless(summary, oracle_binless(doc, sims[sim_name], req),
                                      req["binning"]["method"]["kind"] == "penalized_multinomial_logit")
            elif kind == "categorical":
                cmp = compare_categorical(summary, oracle_categorical(doc, sims[sim_name], req))
            else:
                cmp = compare_survival(summary, oracle_survival(doc, sims[sim_name], req))
            keep, left = selected(doc, req)
            selection = None
            if keep is not None:
                mine = summary.get("selection") or {}
                mine_left = {x["reason"]: x["records"] for x in mine.get("left_out", [])}
                if mine.get("kept") != len(keep) or mine_left != left:
                    cmp.mismatches.append(f"selection {mine} against kept {len(keep)}, left {left}")
                selection = {"records": mine.get("records"), "kept": len(keep), "left_out": left,
                             "subjects": mine.get("subjects"), "kept_subjects": mine.get("kept_subjects")}
            out_n, total = outside(summary, kind)
            spec = scratch / f"{name}.figure.json"
            run(binary, "plot", "vpc", str(out), "--output", str(spec))
            png = layer / "assets" / f"{name}.png"
            run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(png),
                "--width", "1000", "--height", "620")
            figure = png.relative_to(layer).as_posix()
            smoothing = []
            for st in summary["strata"]:
                b = st.get("binless")
                if not b:
                    continue
                sm = b["smoothing"]
                smoothing.append({"stratum": st["name"], "method": sm["method"], "records": b["records"],
                                  "bandwidth": sm.get("bandwidth"), "lambda": sm.get("lambda"),
                                  "coefficients": sm.get("coefficients"),
                                  "criterion": [{"lambda": c["lambda"], "aic": c.get("aic"), "edf": c.get("edf")}
                                                for c in sm.get("criterion", [])],
                                  "failed_fits": len(sm.get("failed_fits", []))})
            checks.append({
                "name": name, "kind": kind, "description": description, "smoothing": smoothing,
                "selection": selection,
                "control": name.endswith("control"),
                "strata": [s["name"] for s in summary["strata"]],
                "compared": cmp.compared, "mismatch_count": len(cmp.mismatches), "mismatches": cmp.mismatches[:20],
                "outside_interval": out_n, "statistics": total, "figure": figure,
            })

        def refused(case, args, phrase):
            completed = subprocess.run([binary, *args], capture_output=True, text=True)
            message = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else ""
            message = message.replace(f"{scratch}/", "")
            refusals.append({"case": case, "refused": completed.returncode != 0, "message": message,
                             "expected_phrase": phrase, "phrase_found": phrase in message})

        def request_file(name, req):
            path = scratch / f"refusal_{name}.json"
            write_json(path, req)
            return str(path)

        counts_sim = str(scratch / "counts.simulation.json")
        events_sim = str(scratch / "events.simulation.json")
        refused("a continuous VPC of a count endpoint",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 "validation/vpc/fixtures/requests/vpc.json"],
                "a categorical check, `mantra.categorical-vpc-request/v1alpha1`")
        refused("a categorical check of event times",
                ["vpc", EVENT_MODEL, str(events_path), "--simulation", events_sim, "--request",
                 request_file("categorical_tte", categorical_request())],
                "which is not discrete")
        refused("a Kaplan-Meier check of counts",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("survival_counts", survival_request())],
                "not one of the time-to-event families")
        refused("a level the request does not declare",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("levels", categorical_request(categories={"kind": "levels", "levels": [0, 1, 2]}))],
                "none of the declared levels")
        refused("a quantile smoother in a categorical check",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("binless", categorical_request(binning={"kind": "binless", "grid_points": 10, "method": {
                     "kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}}}))],
                "unknown variant `kernel_quantile`")
        refused("a P-spline of three coefficients",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("short_basis", categorical_request(binning={"kind": "binless", "grid_points": 10, "method": {
                     "kind": "penalized_multinomial_logit", "coefficients": 3,
                     "lambda": {"kind": "value", "lambda": 1.0}}}))],
                "needs at least four")
        refused("a selection on a level no subject has",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("absent_level", categorical_request(select={"covariates": [
                     {"kind": "levels", "covariate": "DOSEGRP", "levels": ["250 mg"]}]}))],
                "no subject has `DOSEGRP` at `250 mg`")
        refused("a range on a categorical covariate",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("range_on_levels", categorical_request(select={"covariates": [
                     {"kind": "range", "covariate": "DOSEGRP", "from": 50.0}]}))],
                "is a categorical covariate: select it by levels")
        refused("a selection on the observed values",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("on_values", categorical_request(select={"value": {"from": 1}}))],
                "unknown field `value`")
        refused("a selection that leaves no record",
                ["vpc", COUNT_MODEL, str(counts_path), "--simulation", counts_sim, "--request",
                 request_file("empty_selection", categorical_request(select={
                     "time": {"on": {"kind": "time"}, "from": 100.0}}))],
                "leaves no record")
        refused("a Kaplan-Meier check selected by time",
                ["vpc", EVENT_MODEL, str(events_path), "--simulation", events_sim, "--request",
                 request_file("survival_window", survival_request(select={
                     "time": {"on": {"kind": "time"}, "to": 4.0}}))],
                "an event record's time is its outcome")
        # A hurdle of a point mass at zero and a lognormal is not a count (issue #394).
        hurdle = json.loads(Path(ZIP_MODEL).read_text())
        hurdle["scientific_model"]["endpoints"][0]["likelihood"]["components"][0] = {
            "kind": "distribution", "family": "lognormal",
            "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}}
        hurdle_path = scratch / "hurdle.model.json"
        write_json(hurdle_path, hurdle)
        hurdle_sim = scratch / "hurdle.simulation.json"
        run(binary, "simulate", str(hurdle_path), ZIP_EVENTS, "--replicates", "20", "--seed", str(SEED),
            "--output", str(hurdle_sim))
        refused("a categorical check of a mixture with a continuous component",
                ["vpc", str(hurdle_path), ZIP_EVENTS, "--simulation", str(hurdle_sim), "--request",
                 request_file("hurdle", categorical_request())],
                "a continuous component (lognormal)")
    count_doc = json.loads(counts_path.read_text())
    event_doc = json.loads(events_path.read_text())
    report = {
        "schema_version": "mantra.validation.vpc-discrete/v1",
        "counts": {"model": COUNT_MODEL, "subjects": COUNT_SUBJECTS,
                   "records": sum(r["kind"] == "observation" for r in count_doc["records"])},
        "events": {"model": EVENT_MODEL, "subjects": EVENT_SUBJECTS, "follow_up": FOLLOW_UP,
                   "censored": sum(r["kind"] == "censored_observation" for r in event_doc["records"])},
        "simulation": {"replicates": REPLICATES, "seed": SEED},
        "tolerance": TOLERANCE,
        "fit_tolerance": FIT_TOLERANCE,
        "scattered": {"subjects": COUNT_SUBJECTS, "records": sum(r["kind"] == "observation" for r in
                                                                 json.loads(scattered_path.read_text())["records"])},
        "checks": checks,
        "refusals": refusals,
    }
    evidence_provenance.stamp(report, root)
    write_json(layer / "reports" / "discrete.json", report)
    failures = [f"{c['name']}: {c['mismatch_count']} disagreements, first {c['mismatches'][:3]}"
                for c in checks if c["mismatch_count"]]
    failures += [f"refusal `{r['case']}`: {r['message'] or 'not refused'}" for r in refusals
                 if not (r["refused"] and r["phrase_found"])]
    for c in checks:
        share = c["outside_interval"] / max(c["statistics"], 1)
        if c["control"] and share < 0.25:
            failures.append(f"{c['name']}: only {c['outside_interval']} of {c['statistics']} observed values "
                            "outside the interval under the misspecified model")
        if not c["control"] and share > 0.25:
            failures.append(f"{c['name']}: {c['outside_interval']} of {c['statistics']} observed values outside "
                            "the interval under the true model")
    print(f"discrete VPC evidence: {sum(c['compared'] for c in checks):,} values against the oracle, "
          f"{sum(c['mismatch_count'] for c in checks)} disagreements; {len(refusals)} refusals")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
