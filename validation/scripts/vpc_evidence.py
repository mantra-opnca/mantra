#!/usr/bin/env python3
"""The visual predictive check evidence of issue #87 (`validation/vpc/README.md`).

Makes a population (45 subjects on 50, 100 and 200 mg, a weight covariate, eleven samples each,
values below 0.05 mg/L censored) by simulating the basic study's truth model once; fits the basic
study's initial model to it; simulates the fitted model 200 times on the design (and on a reference
dataset with every subject on 100 mg); runs `mantra vpc` for six declared checks (plain, stratified,
prediction-corrected on equal-count bins, reference-corrected with and without the variability
correction, declared edges on time after dose); and recomputes every statistic of every bin with an
independent NumPy oracle that shares no code with the Rust check: population predictions from the
one-compartment closed form at the fitted estimates, Hyndman-Fan type 7 quantiles written out, its
own binning, stratification, corrections and censoring. A control forms the simulated percentiles by
pooling every replicate's values instead of per replicate first, which the check must not match.
Three more checks declare a record selection (`select`: dose numbers, a time window, baseline
covariates) on a repeated-dose population of their own (36 subjects in three studies, 100 mg every
24 h three times), fitted and simulated like the first; the oracle applies the selection from the
request itself and must keep the same records, counted by the same reasons.
Draws the figures and renders them. Writes `validation/vpc/reports/vpc.json`, the requests and
events under `validation/vpc/fixtures/`, each summary under `validation/vpc/reports/summaries/`, the figures
under `validation/vpc/figures/` and their images under `validation/vpc/assets/`, and fails on any
claim the README makes that the run does not hold.

    python3 validation/scripts/vpc_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

TIMES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0]
DOSES = [50.0, 100.0, 200.0]
SUBJECTS = 45
LLOQ = 0.05
REPLICATES = 200
INITIAL = "validation/basic/fixtures/simple_initial.model.json"
TRUTH = "validation/basic/fixtures/simple_truth.model.json"
TOLERANCE = 1e-9


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


# --- The population -------------------------------------------------------------------------


def subject_of(i):
    return {"id": f"s{i + 1:02d}", "dose": DOSES[i % 3], "wt": 50.0 + (i * 23) % 60}


def events(values, dose_of=None):
    """An event document: per subject a dose, a weight and the eleven samples, each with the
    value `values` gives (a float, or None for below the limit)."""
    records = []
    row = 0
    for i in range(SUBJECTS):
        s = subject_of(i)
        dose = dose_of(s) if dose_of else s["dose"]
        records.append({"subject": s["id"], "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": dose})
        row += 1
        records.append({"subject": s["id"], "time": 0.0, "order": None, "source_row": row,
                        "kind": "covariate_value", "covariate": "WT", "value": s["wt"]})
        row += 1
        for t in TIMES:
            v = values(s["id"], row)
            if v is None:
                records.append({"subject": s["id"], "time": t, "order": None, "source_row": row,
                                "kind": "censored_observation", "lloq": LLOQ})
            else:
                records.append({"subject": s["id"], "time": t, "order": None, "source_row": row,
                                "kind": "observation", "value": v})
            row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    }


REPEATED_SUBJECTS = 36
REPEATED_DOSE = 100.0
REPEATED_DOSE_TIMES = [0.0, 24.0, 48.0]
REPEATED_TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.0]
STUDIES = ["S1", "S2", "S3"]


def repeated_subject_of(i):
    return {"id": f"r{i + 1:02d}", "study": STUDIES[i % 3], "wt": 50.0 + (i * 17) % 60}


def repeated_events(values):
    """The repeated-dose design of the selection checks: per subject a study, a weight, 100 mg
    every 24 h three times and seven samples after each dose."""
    records = []
    row = 0
    for i in range(REPEATED_SUBJECTS):
        s = repeated_subject_of(i)
        for covariate, value in (("STUDY", s["study"]), ("WT", s["wt"])):
            records.append({"subject": s["id"], "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": covariate, "value": value})
            row += 1
        for td in REPEATED_DOSE_TIMES:
            records.append({"subject": s["id"], "time": td, "order": 0, "source_row": row, "kind": "dose",
                            "administration": "extravascular", "amount": REPEATED_DOSE})
            row += 1
            for t in REPEATED_TIMES:
                v = values(s["id"], row)
                if v is None:
                    records.append({"subject": s["id"], "time": td + t, "order": None, "source_row": row,
                                    "kind": "censored_observation", "lloq": LLOQ})
                else:
                    records.append({"subject": s["id"], "time": td + t, "order": None, "source_row": row,
                                    "kind": "observation", "value": v})
                row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "STUDY", "value": {"type": "categorical", "levels": STUDIES},
                        "missingness": {"policy": "forbidden"}},
                       {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    }


def repeated_population(binary, root, scratch):
    design = scratch / "repeated_design.events.json"
    write_json(design, repeated_events(lambda s, r: 1.0))
    once = scratch / "repeated_truth_once.json"
    run(binary, "simulate", TRUTH, str(design), "--replicates", "1", "--seed", "3087", "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}

    def observed(subject, row):
        v = drawn[(subject, row)]
        return None if v < LLOQ else float(f"{v:.6g}")

    path = root / "validation" / "vpc" / "fixtures" / "repeated.events.json"
    write_json(path, repeated_events(observed))
    return path


def population(binary, root, scratch):
    fixtures = root / "validation" / "vpc" / "fixtures"
    design = scratch / "design.events.json"
    write_json(design, events(lambda s, r: 1.0))
    once = scratch / "truth_once.json"
    run(binary, "simulate", TRUTH, str(design), "--replicates", "1", "--seed", "2087", "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}

    def observed(subject, row):
        v = drawn[(subject, row)]
        return None if v < LLOQ else float(f"{v:.6g}")

    write_json(fixtures / "observed.events.json", events(observed))
    # The reference dataset: the same records, every subject on 100 mg.
    write_json(fixtures / "reference.events.json", events(observed, dose_of=lambda s: 100.0))
    return fixtures / "observed.events.json", fixtures / "reference.events.json"


# --- The checks -----------------------------------------------------------------------------


def request(**overrides):
    base = {
        "schema_version": "mantra.vpc-request/v1alpha1",
        "x": {"kind": "time"},
        "binning": {"kind": "distinct_x", "maximum": 20},
        "quantiles": [0.05, 0.5, 0.95],
        "quantile_type": "type7",
        "interval": 0.9,
        "correction": {"kind": "none"},
        "simulated_lloq": LLOQ,
        "minimum_records": 5,
        "design_assumptions": "dosing and sampling as recorded; no dropout; no adaptive dosing",
        "failure_policy": "keep_in_denominator",
    }
    base.update(overrides)
    return base


CHECKS = [
    ("vpc", request(), False),
    ("stratified", request(stratify={"covariate": "WT", "breaks": [70.0]}), False),
    ("pcvpc", request(binning={"kind": "equal_count", "bins": 6},
                      correction={"kind": "prediction", "lower_bound": 0.0}), False),
    ("rcvpc", request(correction={"kind": "reference", "reference_description": "every subject on 100 mg",
                                  "variability": False}), True),
    ("rcvpc_variability", request(correction={"kind": "reference",
                                              "reference_description": "every subject on 100 mg",
                                              "variability": True}), True),
    ("edges_tad", request(x={"kind": "time_after_dose"},
                          binning={"kind": "edges", "edges": [0.0, 1.0, 2.0, 4.0, 8.0, 24.0], "closed": "left"}),
     False),
    ("binless_kernel", request(binning={"kind": "binless", "grid_points": 49,
                                        "method": {"kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}}}),
     False),
    ("binless_kernel_pcvpc", request(binning={"kind": "binless", "grid_points": 49,
                                              "method": {"kind": "kernel_quantile",
                                                         "bandwidth": {"kind": "value", "h": 1.0}}},
                                     correction={"kind": "prediction", "lower_bound": 0.0}), False),
    ("binless_aqr", request(binning={"kind": "binless", "grid_points": 49,
                                     "method": {"kind": "additive_quantile_regression",
                                                "lambda": {"kind": "aic",
                                                           "candidates": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}}}),
     False),
    ("binless_aqr_stratified", request(stratify={"covariate": "WT", "breaks": [70.0]},
                                       binning={"kind": "binless", "grid_points": 49,
                                                "method": {"kind": "additive_quantile_regression",
                                                           "lambda": {"kind": "value", "lambda": 0.3}}}),
     False),
]


# The declared record selections, on the repeated-dose design.
SELECTED_CHECKS = [
    ("selected_last_dose", request(x={"kind": "time_after_dose"},
                                   binning={"kind": "edges", "edges": [0.0, 1.0, 2.0, 4.0, 8.0, 12.0],
                                            "closed": "left"},
                                   select={"doses": {"kind": "last"},
                                           "time": {"on": {"kind": "time_after_dose"}, "from": 0.0, "to": 12.0},
                                           "covariates": [{"kind": "levels", "covariate": "STUDY",
                                                           "levels": ["S1", "S2"]}]})),
    ("selected_first_dose_pcvpc", request(binning={"kind": "equal_count", "bins": 5},
                                          correction={"kind": "prediction", "lower_bound": 0.0},
                                          select={"doses": {"kind": "range", "from": 1, "to": 1},
                                                  "covariates": [{"kind": "range", "covariate": "WT",
                                                                  "from": 60.0}]})),
    ("selected_binless", request(x={"kind": "time_after_dose"},
                                 binning={"kind": "binless", "grid_points": 25,
                                          "method": {"kind": "kernel_quantile", "bandwidth": {"kind": "silverman"}}},
                                 select={"doses": {"kind": "range", "from": 2}})),
]


# --- The oracle -----------------------------------------------------------------------------


def q7(sorted_values, p):
    """Hyndman-Fan type 7 of sorted values, which may hold infinities: an order statistic is
    itself; between two values the linear interpolation, undefined where it is not finite."""
    n = len(sorted_values)
    if n == 0:
        return None
    h = (n - 1) * p
    j = int(math.floor(h))
    g = h - j
    low = sorted_values[j]
    if g == 0.0:
        return low if math.isfinite(low) else None
    high = sorted_values[min(j + 1, n - 1)]
    if not (math.isfinite(low) and math.isfinite(high)):
        return None
    return low + g * (high - low)


def pred(dose, t, cl, v, ka):
    k = cl / v
    return dose * ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def ln_sd(values):
    logs = [math.log(x) for x in values if x > 0]
    if len(logs) < 2:
        return None
    return float(np.std(np.array(logs), ddof=1))


def read_design(doc):
    """Each subject's doses as (time, amount), its baseline covariates by name, and the
    observation-class records."""
    doses, covariates, obs = {}, {}, []
    for r in doc["records"]:
        if r["kind"] == "dose":
            doses.setdefault(r["subject"], []).append((r["time"], r["amount"]))
        elif r["kind"] == "covariate_value":
            covariates.setdefault(r["subject"], {})[r["covariate"]] = r["value"]
        elif r["kind"] in ("observation", "censored_observation"):
            obs.append(r)
    return doses, covariates, obs


def pred_sum(doses, t, theta):
    """The population prediction at `t` by superposition of every dose given at or before it."""
    total = 0.0
    for td, amount in doses:
        if td <= t:
            total += pred(amount, t - td, *theta)
    return total


def dose_number(doses, t):
    """The number of distinct dose times at or before `t`, and those times ascending."""
    times = sorted(set(td for td, _ in doses))
    return sum(1 for td in times if td <= t), times


def x_of(x_spec, doses, t):
    if x_spec["kind"] == "time":
        return t
    n, times = dose_number(doses, t)
    return None if n == 0 else t - times[n - 1]


def select_records(req, doses, covariates, obs):
    """The records the request's selection keeps, in order, and the count left out by reason
    (the first failing part in the order covariate, dose number, time window)."""
    sel = req.get("select")
    if not sel:
        return obs, None
    kept, left = [], {}
    for r in obs:
        s = r["subject"]
        reason = None
        for c in sel.get("covariates", []):
            value = covariates[s][c["covariate"]]
            if c["kind"] == "levels":
                ok = value in c["levels"]
            else:
                ok = (c.get("from") is None or value >= c["from"]) and (c.get("to") is None or value < c["to"])
            if not ok:
                reason = "covariate"
                break
        n, times = dose_number(doses[s], r["time"])
        if reason is None and "doses" in sel:
            d = sel["doses"]
            ok = (n > 0 and n == len(times)) if d["kind"] == "last" else \
                (n >= d["from"] and (d.get("to") is None or n <= d["to"]))
            if not ok:
                reason = "dose_number"
        if reason is None and "time" in sel:
            w = sel["time"]
            x = x_of(w["on"], doses[s], r["time"])
            if x is None:
                reason = "before_first_dose"
            elif (w.get("from") is not None and x < w["from"]) or (w.get("to") is not None and x > w["to"]):
                reason = "time_window"
        if reason is None:
            kept.append(r)
        else:
            left[reason] = left.get(reason, 0) + 1
    return kept, left


def oracle(req, observed_doc, reference_doc, sim, reference_sim, theta):
    lloq = req.get("simulated_lloq")
    doses, covariates, obs = read_design(observed_doc)
    obs, _ = select_records(req, doses, covariates, obs)
    ref_doses = read_design(reference_doc)[0] if reference_doc is not None else {}
    sims = {}
    for r in sim["records"]:
        sims.setdefault((r["subject"], r["source_row"]), {})[r["replicate"]] = r
    ref_sims = {}
    for r in (reference_sim or {"records": []})["records"]:
        ref_sims.setdefault((r["subject"], r["source_row"]), {})[r["replicate"]] = r
    replicates = sim["provenance"]["replicates"]

    def stratum(subject):
        s = req.get("stratify")
        if not s:
            return "all"
        b = s["breaks"]
        w = covariates[subject]["WT"]
        i = sum(1 for x in b if x <= w)
        if i == 0:
            return f"WT < {b[0]:g}"
        if i == len(b):
            return f"WT >= {b[-1]:g}"
        return f"WT in [{b[i - 1]:g}, {b[i]:g})"

    def sim_state(entry):
        """A simulated value as the check reads it: ('value', x), ('below', None) or None."""
        if entry is None:
            return None
        x = entry["simulated_observation"]
        if entry["record_state"] == "censored":
            return ("below", None)
        if lloq is not None and x < lloq:
            return ("below", None)
        return ("value", x)

    correction = req["correction"]
    out = {}
    order = []
    for r in obs:
        key = stratum(r["subject"])
        if key not in out:
            out[key] = []
            order.append(key)
        out[key].append(r)
    result = {}
    for name in order:
        records = out[name]
        x_at = {(r["subject"], r["source_row"]): x_of(req["x"], doses.get(r["subject"], []), r["time"]) for r in records}
        records = [r for r in records if x_at[(r["subject"], r["source_row"])] is not None]
        xs = [x_at[(r["subject"], r["source_row"])] for r in records]
        binning = req["binning"]
        sx = sorted(xs)
        if binning["kind"] == "distinct_x":
            edges = sorted(set(xs))
            members = [[r for r, x in zip(records, xs) if x == e] for e in edges]
            bounds = [(e, e) for e in edges]
        else:
            if binning["kind"] == "edges":
                edges = binning["edges"]
            else:
                k = binning["bins"]
                edges = []
                for i in range(k + 1):
                    e = q7(sx, i / k)
                    if not edges or edges[-1] != e:
                        edges.append(e)
            members = [[] for _ in range(len(edges) - 1)]
            for r, x in zip(records, xs):
                if x < edges[0] or x > edges[-1]:
                    continue
                if x == edges[-1]:
                    members[-1].append(r)
                    continue
                b = max(i for i in range(len(edges) - 1) if edges[i] <= x)
                members[b].append(r)
            bounds = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
        bins = []
        for (lower, upper), m in zip(bounds, members):
            # An uncorrected check reads no PRED (issue #393): none is formed, and a plan without one
            # (theta None) is checked all the same.
            uncorrected = correction["kind"] == "none"
            # `theta` is the oral model's (CL, V, Ka), or a callable giving a record's declared
            # reference prediction (issue #405, `vpc_latent_evidence.py`).
            preds = {} if uncorrected else {(r["subject"], r["source_row"]): theta(r) if callable(theta)
                                            else pred_sum(doses.get(r["subject"], []), r["time"], theta)
                                            for r in m}
            pred_bin = None if uncorrected else q7(sorted(preds.values()), 0.5)
            refs = {(r["subject"], r["source_row"]): pred_sum(ref_doses[r["subject"]], r["time"], theta)
                    for r in m} if reference_doc is not None else {}

            def corrected(y, key):
                if correction["kind"] == "none":
                    return y
                if correction["kind"] == "prediction":
                    lb = correction["lower_bound"]
                    return lb + (y - lb) * (pred_bin - lb) / (preds[key] - lb)
                return y * refs[key] / preds[key]

            ratios = {}
            if correction["kind"] == "reference" and correction["variability"]:
                for r in m:
                    key = (r["subject"], r["source_row"])
                    ref_values = [s[1] for s in (sim_state(ref_sims[key].get(k)) for k in range(replicates))
                                  if s and s[0] == "value"]
                    an_values = [corrected(s[1], key)
                                 for s in (sim_state(sims[key].get(k)) for k in range(replicates))
                                 if s and s[0] == "value"]
                    a, b = ln_sd(ref_values), ln_sd(an_values)
                    if a is not None and b is not None and b > 0:
                        ratios[key] = a / b

            def adjusted(y, key):
                c = corrected(y, key)
                if key in ratios and c > 0:
                    lr = math.log(refs[key])
                    return math.exp(lr + (math.log(c) - lr) * ratios[key])
                return c

            values = []
            censored = 0
            for r in m:
                key = (r["subject"], r["source_row"])
                if r["kind"] == "observation":
                    values.append(adjusted(r["value"], key))
                else:
                    censored += 1
                    values.append(-math.inf)
            values.sort()
            observed = [None if len(values) < req["minimum_records"] else q7(values, p) for p in req["quantiles"]]
            per_q = [[] for _ in req["quantiles"]]
            pooled = [[] for _ in req["quantiles"]]
            fractions = []
            absent = 0
            for k in range(replicates):
                rv = []
                below = 0
                for r in m:
                    key = (r["subject"], r["source_row"])
                    s = sim_state(sims[key].get(k))
                    if s is None:
                        absent += 1
                    elif s[0] == "below":
                        below += 1
                        rv.append(-math.inf)
                    else:
                        rv.append(adjusted(s[1], key))
                if rv:
                    fractions.append(below / len(rv))
                rv.sort()
                for i in range(len(req["quantiles"])):
                    pooled[i].extend(rv)
                if len(rv) < req["minimum_records"]:
                    continue
                for i, p in enumerate(req["quantiles"]):
                    q = q7(rv, p)
                    if q is not None:
                        per_q[i].append(q)
            lo_p = (1 - req["interval"]) / 2
            simulated = []
            for i, p in enumerate(req["quantiles"]):
                s = sorted(per_q[i])
                simulated.append({"median": q7(s, 0.5), "lower": q7(s, lo_p), "upper": q7(s, 1 - lo_p),
                                  "defined": len(s), "pooled": q7(sorted(pooled[i]), p)})
            f = sorted(fractions)
            bins.append({
                "lower": lower, "upper": upper,
                "x": q7(sorted(x_at[(r["subject"], r["source_row"])] for r in m), 0.5),
                "records": len(m), "censored": censored, "observed": observed, "simulated": simulated,
                "fraction": None if not (censored or any(x > 0 for x in fractions)) else
                [censored / len(m), q7(f, 0.5), q7(f, lo_p), q7(f, 1 - lo_p)],
                "absent": absent,
            })
        result[name] = bins
    return result


# --- The binless oracle ---------------------------------------------------------------------

AQR_TOLERANCE = 1e-6
OBJECTIVE_TOLERANCE = 1e-7


def weighted_hazen(pairs, p):
    """The weighted type-5 quantile of (value, weight) pairs sorted by value, positive weights."""
    if not pairs:
        return None
    total = sum(w for _, w in pairs)
    positions = []
    c = 0.0
    for _, w in pairs:
        c += w
        positions.append((c - 0.5 * w) / total)

    def finite(v):
        return v if math.isfinite(v) else None
    if p <= positions[0]:
        return finite(pairs[0][0])
    if p >= positions[-1]:
        return finite(pairs[-1][0])
    for k, q in enumerate(positions):
        if abs(q - p) <= 1e-12:
            return finite(pairs[k][0])
    k = max(i for i in range(len(positions)) if positions[i] <= p)
    t = (p - positions[k]) / (positions[k + 1] - positions[k])
    lo, hi = pairs[k][0], pairs[k + 1][0]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return finite(lo + t * (hi - lo))


def weighted_pairs(values, weights):
    order = sorted((i for i, v in enumerate(values) if v is not None and weights[i] > 0),
                   key=lambda i: (values[i], i))
    return [(values[i], weights[i]) for i in order]


def kish(values, weights):
    w = [weights[i] for i, v in enumerate(values) if v is not None]
    s2 = sum(x * x for x in w)
    return sum(w) ** 2 / s2 if s2 > 0 else 0.0


def silverman(xs):
    n = len(xs)
    sd = float(np.std(np.array(xs), ddof=1))
    s = sorted(xs)
    iqr = q7(s, 0.75) - q7(s, 0.25)
    spread = min(sd, iqr / 1.34) if iqr > 0 else sd
    return 0.9 * spread * n ** -0.2


def lp_fit(xs, ys, tau, lam):
    """The penalized quantile spline as scipy's HiGHS solves the same linear program."""
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    knots = sorted(set(xs))
    m, n = len(knots), len(xs)
    index = {k: i for i, k in enumerate(knots)}
    penalties = m - 2 if lam > 0 and m > 2 else 0
    size = m + 2 * n + 2 * penalties
    c = np.zeros(size)
    c[m:m + n] = tau
    c[m + n:m + 2 * n] = 1 - tau
    c[m + 2 * n:] = 0.5 * lam  # quantreg's convention: the median check loss of each slope change
    a = lil_matrix((n + penalties, size))
    b = np.zeros(n + penalties)
    for i, (x, y) in enumerate(zip(xs, ys)):
        a[i, index[x]] = 1.0
        a[i, m + i] = 1.0
        a[i, m + n + i] = -1.0
        b[i] = y
    for j in range(penalties):
        d0, d1 = knots[j + 1] - knots[j], knots[j + 2] - knots[j + 1]
        row = n + j
        a[row, j] = 1 / d0
        a[row, j + 1] = -1 / d0 - 1 / d1
        a[row, j + 2] = 1 / d1
        a[row, m + 2 * n + j] = -1.0
        a[row, m + 2 * n + penalties + j] = 1.0
    bounds = [(None, None)] * m + [(0, None)] * (size - m)
    res = linprog(c, A_eq=a.tocsr(), b_eq=b, bounds=bounds, method="highs",
                  options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if res.status != 0:
        raise SystemExit(f"HiGHS failed: {res.message}")
    values = list(res.x[:m])
    scale = max([1.0] + [abs(y) for y in ys])
    loss = 0.0
    interpolated = 0
    for x, y in zip(xs, ys):
        r = y - values[index[x]]
        loss += tau * r if r >= 0 else (tau - 1) * r
        if abs(r) <= 1e-6 * scale:
            interpolated += 1
    return knots, values, loss, interpolated, res.fun


def lp_at(fit, x):
    knots, values = fit[0], fit[1]
    if x < knots[0] or x > knots[-1]:
        return None
    for k in range(len(knots)):
        if knots[k] == x:
            return values[k]
        if knots[k] > x:
            t = (x - knots[k - 1]) / (knots[k] - knots[k - 1])
            return values[k - 1] + t * (values[k] - values[k - 1])
    return values[-1]


def lp_aic(fit, tau, n):
    loss, edf = fit[2], fit[3]
    if loss <= 0:
        return None
    return -2 * n * (math.log(tau * (1 - tau)) - 1 - math.log(loss / n)) + 2 * edf


def oracle_binless(req, observed_doc, sim, theta):
    lloq = req.get("simulated_lloq")
    method = req["binning"]["method"]
    grid_points = req["binning"]["grid_points"]
    correction = req["correction"]
    doses, covariates, obs = read_design(observed_doc)
    obs, _ = select_records(req, doses, covariates, obs)
    obs = [r for r in obs if x_of(req["x"], doses[r["subject"]], r["time"]) is not None]
    sims = {}
    for r in sim["records"]:
        sims.setdefault((r["subject"], r["source_row"]), {})[r["replicate"]] = r
    replicates = sim["provenance"]["replicates"]
    breaks = (req.get("stratify") or {}).get("breaks")

    def stratum(subject):
        if not breaks:
            return "all"
        w = covariates[subject]["WT"]
        return f"WT < {breaks[0]:g}" if w < breaks[0] else f"WT >= {breaks[0]:g}"
    strata, order = {}, []
    for r in obs:
        k = stratum(r["subject"])
        if k not in strata:
            strata[k] = []
            order.append(k)
        strata[k].append(r)
    result = {}
    lo_p = (1 - req["interval"]) / 2
    for name in order:
        records = strata[name]
        xs = [x_of(req["x"], doses[r["subject"]], r["time"]) for r in records]
        preds = [pred_sum(doses[r["subject"]], r["time"], theta) for r in records]
        h = None
        if method["kind"] == "kernel_quantile":
            h = silverman(xs) if method["bandwidth"]["kind"] == "silverman" else method["bandwidth"]["h"]

        def weights_at(at):
            return [math.exp(-0.5 * ((x - at) / h) ** 2) for x in xs]
        median_pred = None
        if correction["kind"] == "prediction":
            median_pred = [weighted_hazen(weighted_pairs(preds, weights_at(x)), 0.5) for x in xs]

        def correct(y, i):
            if correction["kind"] == "none":
                return y
            lb = correction["lower_bound"]
            return lb + (y - lb) * (median_pred[i] - lb) / (preds[i] - lb)
        observed = [correct(r["value"], i) if r["kind"] == "observation" else -math.inf
                    for i, r in enumerate(records)]
        censored = sum(1 for r in records if r["kind"] != "observation")
        reps = []
        for k in range(replicates):
            values = []
            for i, r in enumerate(records):
                e = sims[(r["subject"], r["source_row"])].get(k)
                if e is None:
                    values.append(None)
                elif e["record_state"] == "censored" or (lloq is not None and e["simulated_observation"] < lloq):
                    values.append(-math.inf)
                else:
                    values.append(correct(e["simulated_observation"], i))
            reps.append(values)
        lo_x, hi_x = min(xs), max(xs)
        grid = [lo_x + (hi_x - lo_x) * i / (grid_points - 1) for i in range(grid_points)]
        points = []
        lambdas = []
        if method["kind"] == "kernel_quantile":
            for at in grid:
                w = weights_at(at)
                n_eff = kish(observed, w)
                pairs = weighted_pairs(observed, w)
                observed_q = [None if n_eff < req["minimum_records"] else weighted_hazen(pairs, p)
                              for p in req["quantiles"]]

                def fraction(values):
                    present = [(vv, ww) for vv, ww in zip(values, w) if vv is not None]
                    total = sum(ww for _, ww in present)
                    return sum(ww for vv, ww in present if vv == -math.inf) / total if total > 0 else None
                curves = [[] for _ in req["quantiles"]]
                fractions = []
                for values in reps:
                    f = fraction(values)
                    if f is not None:
                        fractions.append(f)
                    if kish(values, w) < req["minimum_records"]:
                        continue
                    pairs = weighted_pairs(values, w)
                    for i, p in enumerate(req["quantiles"]):
                        q = weighted_hazen(pairs, p)
                        if q is not None:
                            curves[i].append(q)
                fo = fraction(observed)
                f = sorted(fractions)
                cf = None
                if fo is not None and (censored or any(x > 0 for x in fractions)):
                    cf = [fo, q7(f, 0.5), q7(f, lo_p), q7(f, 1 - lo_p)]
                points.append({"x": at, "effective": n_eff, "observed": observed_q,
                               "simulated": [summary_of(c, lo_p) for c in curves], "fraction": cf})
        else:
            limit = lloq

            def entered(values, observed_side):
                ex, ey = [], []
                for i, vv in enumerate(values):
                    if vv is None:
                        continue
                    ex.append(xs[i])
                    if math.isfinite(vv):
                        ey.append(vv)
                    else:
                        own = records[i].get("lloq")
                        ey.append((own if own is not None else limit) if observed_side else
                                  (limit if limit is not None else own))
                return ex, ey
            ox, oy = entered(observed, True)
            observed_curves, simulated_curves, objectives = [], [], []
            for p in req["quantiles"]:
                spec = method["lambda"]
                if spec["kind"] == "value":
                    lam = spec["lambda"]
                else:
                    best = None
                    for cand in spec["candidates"]:
                        a = lp_aic(lp_fit(ox, oy, p, cand), p, len(oy))
                        if a is not None and (best is None or a < best[1]):
                            best = (cand, a)
                    lam = best[0]
                lambdas.append(lam)

                def defined(vv):
                    return None if vv is None or (censored and limit is not None and vv <= limit) else vv
                fit = lp_fit(ox, oy, p, lam)
                observed_curves.append([defined(lp_at(fit, at)) for at in grid])
                per = [[] for _ in grid]
                replicate_objectives = []
                for values in reps:
                    sx, sy = entered(values, False)
                    if len(sy) < req["minimum_records"]:
                        replicate_objectives.append(None)
                        continue
                    sf = lp_fit(sx, sy, p, lam)
                    replicate_objectives.append(sf[4])
                    for g, at in enumerate(grid):
                        vv = defined(lp_at(sf, at))
                        if vv is not None:
                            per[g].append(vv)
                simulated_curves.append(per)
                objectives.append({"observed": fit[4], "replicates": replicate_objectives})
            for g, at in enumerate(grid):
                points.append({"x": at, "effective": None,
                               "observed": [observed_curves[i][g] for i in range(len(req["quantiles"]))],
                               "simulated": [summary_of(simulated_curves[i][g], lo_p)
                                             for i in range(len(req["quantiles"]))],
                               "fraction": None})
        result[name] = {"points": points, "bandwidth": h, "lambdas": lambdas,
                        "records": len(records), "censored": censored,
                        "objectives": objectives if method["kind"] != "kernel_quantile" else None}
    return result


def summary_of(values, lo_p):
    s = sorted(values)
    return {"median": q7(s, 0.5), "lower": q7(s, lo_p), "upper": q7(s, 1 - lo_p), "defined": len(s)}


def compare_binless(summary, expected, tolerance):
    """Kernel quantiles: every statistic within `tolerance`. Quantile regression: every fit's
    minimum against HiGHS's within `OBJECTIVE_TOLERANCE` (a minimizer need not be unique, the
    minimum is), the chosen smoothing parameters exactly, and the curves' largest relative gap
    reported, not failed."""
    compared, mismatches = 0, []
    curve_gap = 0.0
    curve_differences = 0

    def same(a, b):
        if a is None or b is None:
            return a is None and b is None
        return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))
    names = [s["name"] for s in summary["strata"]]
    if names != list(expected):
        return 0, [f"strata {names} against {list(expected)}"]
    for stratum in summary["strata"]:
        e = expected[stratum["name"]]
        smoothing = stratum["smoothing"]
        pairs = [("bandwidth", smoothing.get("bandwidth"), e["bandwidth"])]
        pairs += [(f"lambda {q['probability']}", q["lambda"], lam)
                  for q, lam in zip(smoothing.get("lambdas", []), e["lambdas"])]
        if len(stratum["bins"]) != len(e["points"]):
            mismatches.append(f"{stratum['name']}: {len(stratum['bins'])} points against {len(e['points'])}")
            continue
        for b, o in zip(stratum["bins"], e["points"]):
            pairs += [("x", b["x"], o["x"]), ("records", b["records"], o["records"] if "records" in o else e["records"]),
                      ("censored", b["observed_censored"], e["censored"]),
                      ("effective", b.get("effective_records"), o["effective"])]
            for i, q in enumerate(b["observed"]):
                pairs.append((f"observed {q['probability']} at {b['x']:.3f}", q.get("value"), o["observed"][i]))
            for i, q in enumerate(b["simulated"]):
                so = o["simulated"][i]
                for key in ("median", "lower", "upper"):
                    pairs.append((f"{key} {q['probability']} at {b['x']:.3f}", q.get(key), so[key]))
                pairs.append((f"defined {q['probability']} at {b['x']:.3f}", q["defined_replicates"], so["defined"]))
            cf, of = b.get("censored_fraction"), o["fraction"]
            if (cf is None) != (of is None):
                mismatches.append(f"censored fraction at {b['x']}: {cf} against {of}")
            elif cf is not None:
                pairs += [("fraction", cf["observed"], of[0]), ("fraction median", cf["simulated_median"], of[1]),
                          ("fraction lower", cf["simulated_lower"], of[2]), ("fraction upper", cf["simulated_upper"], of[3])]
        aqr = e["objectives"] is not None
        if aqr:
            for q, o in zip(smoothing["lambdas"], e["objectives"]):
                objective_pairs = [("observed objective", q.get("observed_objective"), o["observed"])]
                mine = q.get("replicate_objectives", [])
                if len(mine) != len(o["replicates"]):
                    mismatches.append(f"{len(mine)} replicate objectives against {len(o['replicates'])}")
                objective_pairs += [(f"replicate {k} objective", a, b) for k, (a, b) in enumerate(zip(mine, o["replicates"]))]
                for what, a, b in objective_pairs:
                    compared += 1
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > OBJECTIVE_TOLERANCE * max(1.0, abs(b))):
                        mismatches.append(f"{stratum['name']} {q['probability']} {what}: {a} against {b}")
        for what, mine, theirs in pairs:
            # A curve statistic of a quantile regression depends on which minimizer the solver
            # returns: its value, whether it is defined at the censoring limit, and so how many
            # replicates define it.
            curve = aqr and what.split(" ")[0] in ("observed", "median", "lower", "upper", "defined")
            if curve:
                if mine != theirs:
                    if mine is None or theirs is None or isinstance(mine, int):
                        curve_differences += 1
                    else:
                        curve_gap = max(curve_gap, abs(mine - theirs) / max(1e-12, abs(theirs)))
                continue
            compared += 1
            if isinstance(mine, int) and not isinstance(mine, bool) and isinstance(theirs, int):
                ok = mine == theirs
            else:
                ok = same(mine, theirs)
            if not ok:
                mismatches.append(f"{stratum['name']} {what}: {mine} against {theirs}")
    aqr_any = any(e["objectives"] is not None for e in expected.values())
    return compared, mismatches, (curve_gap, curve_differences) if aqr_any else None


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def compare(summary, expected):
    """Every statistic of every bin, the check's against the oracle's: the number compared and
    the mismatches, and the largest relative gap of the pooled control."""
    compared = 0
    mismatches = []
    pooled_gap = 0.0
    names = [s["name"] for s in summary["strata"]]
    if names != list(expected):
        mismatches.append(f"strata {names} against {list(expected)}")
        return compared, mismatches, pooled_gap
    for stratum in summary["strata"]:
        theirs = expected[stratum["name"]]
        if len(stratum["bins"]) != len(theirs):
            mismatches.append(f"{stratum['name']}: {len(stratum['bins'])} bins against {len(theirs)}")
            continue
        for b, o in zip(stratum["bins"], theirs):
            pairs = [("lower", b["lower"], o["lower"]), ("upper", b["upper"], o["upper"]), ("x", b["x"], o["x"])]
            pairs += [("records", b["records"], o["records"]), ("censored", b["observed_censored"], o["censored"]),
                      ("absent", b["simulated_absent"], o["absent"])]
            for i, q in enumerate(b["observed"]):
                pairs.append((f"observed {q['probability']}", q.get("value"), o["observed"][i]))
            for i, q in enumerate(b["simulated"]):
                s = o["simulated"][i]
                pairs += [(f"median {q['probability']}", q.get("median"), s["median"]),
                          (f"lower {q['probability']}", q.get("lower"), s["lower"]),
                          (f"upper {q['probability']}", q.get("upper"), s["upper"]),
                          (f"defined {q['probability']}", q["defined_replicates"], s["defined"])]
                if q.get("median") is not None and s["pooled"] is not None:
                    gap = abs(q["median"] - s["pooled"]) / max(abs(q["median"]), 1e-12)
                    pooled_gap = max(pooled_gap, gap)
            cf, of = b.get("censored_fraction"), o["fraction"]
            if (cf is None) != (of is None):
                pairs.append(("censored fraction", cf is None, of is None))
            elif cf is not None:
                pairs += [("fraction observed", cf["observed"], of[0]), ("fraction median", cf["simulated_median"], of[1]),
                          ("fraction lower", cf["simulated_lower"], of[2]), ("fraction upper", cf["simulated_upper"], of[3])]
            for what, mine, oracles in pairs:
                compared += 1
                same = mine == oracles if isinstance(mine, (int, bool)) and not isinstance(mine, float) and isinstance(oracles, (int, bool)) else close(mine, oracles)
                if not same:
                    mismatches.append(f"{stratum['name']} [{b['lower']}, {b['upper']}] {what}: {mine} against {oracles}")
    return compared, mismatches, pooled_gap


# --- Other latent structures (issue #393) -------------------------------------------------

# An occasion-level plan: the initial model with a clearance effect drawn anew at each dose, simulated
# at its own values (no fit) on the repeated-dose design. Its population prediction is not "every
# random effect at zero" by declaration, so only an uncorrected check reads it.
OCCASION_MODEL = "validation/vpc/fixtures/occasion.model.json"
OCCASION_CHECKS = [
    ("occasion_uncorrected", request(binning={"kind": "distinct_x", "maximum": 40})),
    # Issue #405: a corrected check of the plan declares its reference, every random effect (the
    # subject's and each occasion's) at zero; the oracle forms it from the model's own values.
    ("occasion_pcvpc", request(binning={"kind": "distinct_x", "maximum": 40},
                               correction={"kind": "prediction", "lower_bound": 0.0},
                               reference_prediction={"kind": "all_effects_zero"})),
]
RESCUE_MODEL = "validation/model_events/fixtures/rescue.model.json"
RESCUE_EVENTS = "validation/model_events/fixtures/rescue.events.json"
# Each refused request: what it asks, the plan, its events, and the phrase the refusal names.
STRUCTURE_REFUSALS = [
    ("a prediction-corrected check of the occasion plan", "occasion",
     request(binning={"kind": "distinct_x", "maximum": 40}, correction={"kind": "prediction", "lower_bound": 0.0}),
     "reads the population prediction (PRED)"),
    ("time after dose on a plan with `model_events` rules", "rescue",
     request(x={"kind": "time_after_dose"}, binning={"kind": "distinct_x", "maximum": 40}),
     "`model_events` rules generate doses"),
    ("a dose-number selection on a plan with `model_events` rules", "rescue",
     request(binning={"kind": "distinct_x", "maximum": 40}, select={"doses": {"kind": "last"}}),
     "`model_events` rules generate doses"),
    # Issue #405: on a plan with rules, a reference at zero effects without the doses they generate
    # is not the plan's typical prediction.
    ("a corrected check of a plan with `model_events` rules declaring `all_effects_zero`", "rescue",
     request(binning={"kind": "distinct_x", "maximum": 40}, correction={"kind": "prediction", "lower_bound": 0.0},
             reference_prediction={"kind": "all_effects_zero"}),
     "declare `typical_with_model_events`"),
]


def occasion_model(binary, root):
    run(binary, "model", "add-occasion-effect", INITIAL, "KAPPA_CL", "CL_i", "--block", "IOV",
        "--variance", "0.04", "--trigger", "dose", "--sharing", "independent",
        "--before-first-boundary", "reject", "--require", "compiles",
        "--output", str(root / OCCASION_MODEL))


def refusal_of(binary, args):
    done = subprocess.run([binary, *args], capture_output=True, text=True)
    if done.returncode == 0:
        return None
    return done.stderr.strip().splitlines()[-1]


# --- Figures --------------------------------------------------------------------------------


FIGURES = [
    ("vpc", "vpc", ["--points"]),
    ("stratified_panels", "stratified", ["--points"]),
    ("stratified_overlay", "stratified", ["--layout", "overlay"]),
    ("pcvpc", "pcvpc", ["--points"]),
    ("rcvpc", "rcvpc_variability", ["--points"]),
    ("censored_fraction", "vpc", ["--censored-fraction"]),
    ("binless_kernel", "binless_kernel", ["--points"]),
    ("binless_aqr", "binless_aqr", ["--points"]),
    ("binless_aqr_stratified", "binless_aqr_stratified", ["--layout", "overlay"]),
    ("binless_censored_fraction", "binless_kernel", ["--censored-fraction"]),
    ("selected_last_dose", "selected_last_dose", ["--points"]),
    ("occasion_uncorrected", "occasion_uncorrected", ["--points"]),
    # Issue #395: the plain check on a log axis.
    ("vpc_log", "vpc", ["--points", "--y-scale", "log10"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "vpc"
    binary = args.binary
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        observed_path, reference_path = population(binary, root, scratch)
        fit = scratch / "fit.json"
        run(binary, "fit", INITIAL, str(observed_path), "--output", str(fit))
        fitted = json.loads(fit.read_text())
        values = {p["id"]: p["value"] for p in fitted["model"]["parameters"]}
        theta = (values["CL"], values["V"], values["Ka"])
        sim = scratch / "simulation.json"
        reference_sim = scratch / "reference_simulation.json"
        run(binary, "simulate", INITIAL, str(observed_path), "--fit", str(fit), "--replicates", str(REPLICATES),
            "--seed", "87", "--output", str(sim))
        run(binary, "simulate", INITIAL, str(reference_path), "--fit", str(fit), "--replicates", str(REPLICATES),
            "--seed", "88", "--output", str(reference_sim))
        sim_report = json.loads(sim.read_text())
        reference_report = json.loads(reference_sim.read_text())
        observed_doc = json.loads(observed_path.read_text())
        reference_doc = json.loads(reference_path.read_text())
        # The repeated-dose design of the selection checks: its own fit and simulation.
        repeated_path = repeated_population(binary, root, scratch)
        repeated_fit = scratch / "repeated_fit.json"
        run(binary, "fit", INITIAL, str(repeated_path), "--output", str(repeated_fit))
        repeated_fitted = json.loads(repeated_fit.read_text())
        repeated_values = {p["id"]: p["value"] for p in repeated_fitted["model"]["parameters"]}
        repeated_theta = (repeated_values["CL"], repeated_values["V"], repeated_values["Ka"])
        repeated_sim = scratch / "repeated_simulation.json"
        run(binary, "simulate", INITIAL, str(repeated_path), "--fit", str(repeated_fit), "--replicates",
            str(REPLICATES), "--seed", "89", "--output", str(repeated_sim))
        repeated_report = json.loads(repeated_sim.read_text())
        repeated_doc = json.loads(repeated_path.read_text())
        # The occasion plan, simulated at its own values on the repeated-dose design.
        occasion_model(binary, root)
        occasion_sim = scratch / "occasion_simulation.json"
        run(binary, "simulate", OCCASION_MODEL, str(repeated_path), "--replicates", str(REPLICATES),
            "--seed", "90", "--output", str(occasion_sim))
        occasion_report = json.loads(occasion_sim.read_text())
        single = ("single", INITIAL, observed_path, fit, sim, sim_report, observed_doc, theta)
        repeated = ("repeated", INITIAL, repeated_path, repeated_fit, repeated_sim, repeated_report, repeated_doc,
                    repeated_theta)
        # No fit: the model's own values, from which the oracle forms the declared reference of the
        # corrected check (an uncorrected check reads none).
        occasion_values = {p["id"]: p["value"]
                           for p in json.loads((root / OCCASION_MODEL).read_text())["scientific_model"]["parameters"]}
        occasion_theta = (occasion_values["CL"], occasion_values["V"], occasion_values["Ka"])
        occasion = ("occasion", OCCASION_MODEL, repeated_path, None, occasion_sim, occasion_report, repeated_doc,
                    occasion_theta)
        checks = []
        runs = [(name, req, reference, single) for name, req, reference in CHECKS]
        runs += [(name, req, False, repeated) for name, req in SELECTED_CHECKS]
        runs += [(name, req, False, occasion) for name, req in OCCASION_CHECKS]
        for name, req, reference, design in runs:
            (design_name, design_model, design_path, design_fit, design_sim, design_report, design_doc,
             design_theta) = design
            request_path = layer / "fixtures" / "requests" / f"{name}.json"
            write_json(request_path, req)
            summary_path = layer / "reports" / "summaries" / f"{name}.json"
            command = ["vpc", design_model, str(design_path.relative_to(root))]
            if design_fit is not None:
                command += ["--fit", str(design_fit)]
            command += ["--simulation", str(design_sim), "--request", str(request_path.relative_to(root)),
                        "--output", str(summary_path)]
            if reference:
                command += ["--reference-events", str(reference_path.relative_to(root)),
                            "--reference-simulation", str(reference_sim)]
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            run(binary, *command)
            summary = json.loads(summary_path.read_text())
            binless = req["binning"]["kind"] == "binless"
            if binless:
                aqr = req["binning"]["method"]["kind"] == "additive_quantile_regression"
                tolerance = AQR_TOLERANCE if aqr else TOLERANCE
                expected = oracle_binless(req, design_doc, design_report, design_theta)
                compared, mismatches, curve_gap = compare_binless(summary, expected, tolerance)
                pooled_gap = None
            else:
                curve_gap = None
                tolerance = TOLERANCE
                expected = oracle(req, design_doc, reference_doc if reference else None, design_report,
                                  reference_report if reference else None, design_theta)
                compared, mismatches, pooled_gap = compare(summary, expected)
            bins = [b for s in summary["strata"] for b in s["bins"]]
            selection = None
            if req.get("select"):
                d, c, o = read_design(design_doc)
                kept, left = select_records(req, d, c, o)
                mine = summary.get("selection") or {}
                theirs_left = sorted(left.items())
                mine_left = sorted((x["reason"], x["records"]) for x in mine.get("left_out", []))
                if mine.get("kept") != len(kept) or mine.get("records") != len(o) or mine_left != theirs_left:
                    mismatches.append(f"selection {mine} against kept {len(kept)} of {len(o)}, left {theirs_left}")
                selection = {"records": len(o), "kept": len(kept), "left_out": dict(theirs_left),
                             "subjects": mine.get("subjects"), "kept_subjects": mine.get("kept_subjects")}
            checks.append({
                "name": name,
                "design": design_name,
                "selection": selection,
                "kind": summary["kind"],
                "strata": [s["name"] for s in summary["strata"]],
                "bins": len(bins),
                "records": sum(b["records"] for b in bins),
                "censored": sum(b["observed_censored"] for b in bins),
                "undefined_observed": sum(1 for b in bins for q in b["observed"] if q.get("value") is None),
                "excluded": len(summary.get("excluded", [])),
                "compared": compared,
                "mismatches": mismatches,
                "pooled_control_largest_gap": pooled_gap,
                "tolerance": tolerance,
                "largest_curve_gap": None if curve_gap is None else curve_gap[0],
                "curve_definition_differences": None if curve_gap is None else curve_gap[1],
                "smoothing": [s.get("smoothing") for s in summary["strata"]] if binless else None,
                "request_digest": summary["request_digest"],
            })
        # What a check of another latent structure refuses, by name (issue #393).
        rescue_sim = scratch / "rescue_simulation.json"
        run(binary, "simulate", RESCUE_MODEL, RESCUE_EVENTS, "--replicates", "20", "--seed", "91",
            "--output", str(rescue_sim))
        plans = {"occasion": (OCCASION_MODEL, str(repeated_path.relative_to(root)), occasion_sim),
                 "rescue": (RESCUE_MODEL, RESCUE_EVENTS, rescue_sim)}
        refusals = []
        for k, (what, plan, req, phrase) in enumerate(STRUCTURE_REFUSALS):
            model, events_path, plan_sim = plans[plan]
            request_path = scratch / f"refusal_{k}.json"
            write_json(request_path, req)
            message = refusal_of(binary, ["vpc", model, events_path, "--simulation", str(plan_sim),
                                          "--request", str(request_path)])
            refusals.append({"request": what, "plan": plan, "refused": message is not None,
                             "names": message is not None and phrase in message, "message": message})
        figures = []
        for name, source, flags in FIGURES:
            spec = layer / "figures" / f"{name}.json"
            run(binary, "plot", "vpc", str((layer / "reports" / "summaries" / f"{source}.json").relative_to(root)),
                "--unit", "mg/L", *flags, "--output", str(spec))
            for fmt in ("svg", "png"):
                run(binary, "plot", "render", str(spec), "--format", fmt,
                    "--output", str(layer / "assets" / f"{name}.{fmt}"))
            figure = json.loads(spec.read_text())
            figures.append({"name": name, "source": source, "flags": flags, "title": figure["title"],
                            "layers": len(figure["layers"]), "notes": len(figure.get("notes", []))})
    report = {
        "schema": "mantra.validation/vpc/v1",
        "population": {"subjects": SUBJECTS, "doses": DOSES, "times": TIMES, "lloq": LLOQ,
                       "observations": sum(1 for r in observed_doc["records"] if r["kind"] == "observation"),
                       "censored": sum(1 for r in observed_doc["records"] if r["kind"] == "censored_observation")},
        "fit": {"model": INITIAL, "estimates": {k: values[k] for k in ("CL", "V", "Ka")},
                "objective": fitted["objective"], "converged": fitted["converged"]},
        "simulation": {"replicates": REPLICATES, "seed": 87, "reference_seed": 88,
                       "failures": len(sim_report.get("failures", []))},
        "repeated": {"subjects": REPEATED_SUBJECTS, "dose": REPEATED_DOSE, "dose_times": REPEATED_DOSE_TIMES,
                     "times_after_dose": REPEATED_TIMES, "studies": STUDIES,
                     "observations": sum(1 for r in repeated_doc["records"] if r["kind"] == "observation"),
                     "censored": sum(1 for r in repeated_doc["records"] if r["kind"] == "censored_observation"),
                     "estimates": {k: repeated_values[k] for k in ("CL", "V", "Ka")},
                     "objective": repeated_fitted["objective"], "converged": repeated_fitted["converged"],
                     "seed": 89, "failures": len(repeated_report.get("failures", []))},
        "tolerance": TOLERANCE,
        "occasion": {"model": OCCASION_MODEL, "events": "the repeated-dose population", "seed": 90,
                     "failures": len(occasion_report.get("failures", []))},
        "checks": checks,
        "refusals": refusals,
        "figures": figures,
    }
    evidence_provenance.stamp(report, root)
    write_json(layer / "reports" / "vpc.json", report)
    # The README's claims.
    for c in checks:
        if c["mismatches"]:
            raise SystemExit(f"{c['name']}: the check and the oracle disagree: {c['mismatches'][:5]}")
        if c["compared"] < 100:
            raise SystemExit(f"{c['name']}: only {c['compared']} statistics compared")
        if c["pooled_control_largest_gap"] is not None and c["pooled_control_largest_gap"] < 0.01:
            raise SystemExit(f"{c['name']}: the pooled control is indistinguishable from the check")
    if not any(c["censored"] for c in checks):
        raise SystemExit("no check had a censored record")
    if not fitted["converged"] or not repeated_fitted["converged"]:
        raise SystemExit("a fit did not converge")
    for r in refusals:
        if not r["names"]:
            raise SystemExit(f"{r['request']}: not refused by name: {r['message']}")
    if not any(c["design"] == "occasion" for c in checks):
        raise SystemExit("no check of the occasion plan")
    selected = [c for c in checks if c["selection"]]
    if len(selected) != len(SELECTED_CHECKS) or any(c["selection"]["kept"] >= c["selection"]["records"]
                                                    for c in selected):
        raise SystemExit("a selection check kept every record: it does not exercise the selection")


if __name__ == "__main__":
    main()
