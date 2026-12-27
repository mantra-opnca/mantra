"""Derived-metric VPC and responder evidence (issue #87, validation/vpc/README.md).

One design: 60 subjects given 50, 100 or 200 mg orally (`DOSEGRP`), a concentration `CP` and a
Poisson grade `GRADE` read at nine visits to 24 h, a biomarker `BIO` (an indirect response whose
input the concentration inhibits, with a baseline) read before the dose and at five visits, and a
dropout time `DROP` whose Weibull hazard rises with the concentration at 24 h
(`validation/vpc/fixtures/derived_endpoints.model.json`, a `generic_ode`). The observed data are one
simulation of that model: a subject's visits after its dropout are not in them, a concentration
below 0.2 mg/L is censored there, and a dropout after 24 h is right-censored at 24 h. The check's
replicates are 200 simulations of the observed design.

The checks declare their series and metrics in the derived-metric vocabulary
(`docs/derived-metrics.md`): the biomarker's change and percent change from its pre-dose visit, a
sustained fall of 25%, a responder at 8 h, the first grade of 3 or more, the first episode of a
concentration of at least 3 mg/L under hysteresis and a minimum dwell, the maximum concentration, the
time above 2 mg/L and the number of grade episodes; the dropout ends follow-up and competes. The
last three are also compared by `comparison` views (issue #486): each subject among its own
simulations and each statistic among the replicates', and Cmax by `mantra nca-check` too. Whether their
intervals hold what they claim is read from 100 further data sets of the same model (`calibration`), not
from the one observed data set, whose statistics move together. An
independent pure-Python oracle computes every metric of every observed subject and of the same
subject in each replicate from the event documents and simulation reports alone, written from the
documented rules, then every view: the change from baseline as a VPC of its quantiles, cumulative
incidence (Kaplan-Meier, Aalen-Johansen), responder shares and quantiles over subjects; each value of
each summary is compared within a relative `1e-12`, and every metric's results by status. Two
responder checks report the proportion of grades at or above each level (`statistic: at_least`),
binned and by kernel proportions. A misspecified control (twice the truth's volume) runs the main and
the responder checks. Requests the check must refuse are run and their messages kept. The figures are
drawn with `mantra plot vpc --view`.

    python3 validation/scripts/vpc_derived_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

MODEL = "validation/vpc/fixtures/derived_endpoints.model.json"
REPLICATES = int(os.environ.get("MANTRA_VPC_DERIVED_REPLICATES", "200"))
SEED = 287
OBSERVED_SEED = 7087
# The data sets the comparison intervals are calibrated on, and the mean share of their statistics that
# may leave the 90% interval: under the true model a nominal 0.10, less where counts tie (one data set's
# share has a standard deviation near 0.09, so the mean of 100 has one near 0.01); under the control, most.
CALIBRATION_SEED = 100001
CALIBRATION_DATASETS = 100
CALIBRATION_TRUE = (0.04, 0.13)
CALIBRATION_CONTROL = 0.5
TOLERANCE = 1e-12
SUBJECTS = 60
DOSES = [50.0, 100.0, 200.0]
VISITS = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
BIO_VISITS = [0.0, 2.0, 4.0, 8.0, 12.0, 24.0]
LLOQ = 0.2
FOLLOW_UP = 24.0
DROP_READ = 24.0
TIMES = [float(t) for t in range(25)]


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


# --- Design ---------------------------------------------------------------------------------


def design(draw=None):
    """The event document: the full design where `draw` is None, else the observed data from one
    simulated value per row (`draw[(subject, row)]`)."""
    records, row = [], 0
    for i in range(SUBJECTS):
        s = f"s{i + 1:02d}"
        dose = DOSES[i % 3]
        head = []
        baseline_row = row
        row += 1
        head.append({"subject": s, "time": 0.0, "order": 1, "source_row": row, "kind": "dose",
                     "administration": "iv", "amount": dose})
        row += 1
        head.append({"subject": s, "time": 0.0, "order": None, "source_row": row, "kind": "covariate_value",
                     "covariate": "DOSEGRP", "value": f"{int(dose)} mg"})
        row += 1
        drop_row = row
        row += 1
        dropout = None
        if draw is not None:
            t = draw[(s, drop_row)]
            dropout = t if t <= FOLLOW_UP else None
        visits = [(0.0, "BIO", baseline_row)]
        for t in VISITS:
            for endpoint in ("CP", "GRADE"):
                visits.append((t, endpoint, row))
                row += 1
            if t in BIO_VISITS:
                visits.append((t, "BIO", row))
                row += 1
        drop = {"subject": s, "time": DROP_READ, "order": None, "source_row": drop_row, "endpoint": "DROP"}
        if draw is None:
            drop.update(kind="observation", value=1.0)
        elif dropout is None:
            drop.update(kind="censored_observation", direction="right", uloq=FOLLOW_UP)
        else:
            drop.update(kind="observation", value=float(f"{dropout:.6g}"))
        out = head + [drop]
        for t, endpoint, r in visits:
            if dropout is not None and t > dropout:
                continue
            rec = {"subject": s, "time": t, "order": 0 if r == baseline_row else None, "source_row": r,
                   "endpoint": endpoint}
            if draw is None:
                rec.update(kind="observation", value=1.0)
            elif endpoint == "CP" and draw[(s, r)] < LLOQ:
                rec.update(kind="censored_observation", direction="left", lloq=LLOQ)
            else:
                v = draw[(s, r)]
                rec.update(kind="observation", value=v if endpoint == "GRADE" else float(f"{v:.6g}"))
            out.append(rec)
        records.extend(sorted(out, key=lambda r: (r["time"], r["order"] if r["order"] is not None else 2,
                                                  r["source_row"])))
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": "DOSEGRP", "value": {"type": "categorical",
                                                       "levels": [f"{int(d)} mg" for d in DOSES]},
                            "missingness": {"policy": "forbidden"}}],
            "records": records}


def observed(binary, path, planned, scratch):
    full = planned
    write_json(full, design())
    once = scratch / "once.json"
    run(binary, "simulate", MODEL, str(full), "--replicates", "1", "--seed", str(OBSERVED_SEED),
        "--output", str(once))
    draw = {(r["subject"], r["source_row"]): r["simulated_observation"]
            for r in json.loads(once.read_text())["records"]}
    write_json(path, design(draw))
    return path


def control_model(path):
    model = json.loads(Path(MODEL).read_text())
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == "V":
            p["value"] *= 2.0
    model["scientific_model"]["id"] += "_v_misspecified"
    write_json(path, model)
    return path


# --- Requests -------------------------------------------------------------------------------

BIO = {"endpoint": "BIO", "interpolation": "linear_trapezoid", "series": [
    {"id": "cfb", "transform": {"kind": "absolute_change_from_reference", "direction": "increase",
                                "reference": {"kind": "observed_schedule_value", "time": 0.0}}},
    {"id": "pct", "transform": {"kind": "percent_change_from_reference", "direction": "increase",
                                "reference": {"kind": "observed_schedule_value", "time": 0.0}}}],
    "metrics": [
        {"id": "fall_25", "kind": "first_sustained_attainment", "sustained_for": 4.0, "detection": "visit_time",
         "condition": {"series": "pct", "comparison": "less_than_or_equal", "threshold": -25.0}},
        {"id": "responder_8h", "kind": "condition_at_time", "time": 8.0,
         "condition": {"series": "cfb", "comparison": "less_than_or_equal", "threshold": -30.0}}]}
CP = {"endpoint": "CP", "interpolation": "linear_trapezoid", "simulated_lloq": LLOQ, "metrics": [
    {"id": "cp_episode", "kind": "episodes", "detection": "visit_time", "prevalent": "count_as_incident",
     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0},
     "events": {"exit_threshold": 2.4, "minimum_dwell": 3.0}},
    {"id": "cmax", "kind": "maximum"},
    {"id": "time_above_2", "kind": "duration_above", "threshold": 2.0, "boundary": "strict"}]}
GRADE = {"endpoint": "GRADE", "interpolation": "linear_trapezoid", "metrics": [
    {"id": "grade_3", "kind": "first_attainment", "detection": "visit_time", "prevalent": "count_as_incident",
     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
    {"id": "grade_episodes", "kind": "episode_count", "detection": "visit_time", "prevalent": "count_as_incident",
     "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}}]}
DROPOUT = {"kind": "endpoint_event_time", "endpoint": "DROP"}
INCIDENCE = {"times": TIMES, "administrative_censoring": FOLLOW_UP}
VIEWS = {
    "cfb": {"kind": "series", "name": "cfb", "endpoint": "BIO", "series": "cfb", "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 10}, "quantiles": [0.05, 0.5, 0.95],
            "minimum_records": 5},
    "fall_25": {"kind": "incidence", "name": "fall_25",
                "event": {"name": "25% fall held 4 h", "source": {"kind": "metric", "metric": "fall_25"}},
                "competing": [{"name": "dropout", "source": DROPOUT}], **INCIDENCE},
    "grade_3_or_dropout": {"kind": "incidence", "name": "grade_3_or_dropout",
                           "event": {"name": "grade 3 or dropout", "source": {"kind": "first_of", "sources": [
                               {"kind": "metric", "metric": "grade_3"}, DROPOUT]}}, **INCIDENCE},
    "cp_episode": {"kind": "incidence", "name": "cp_episode",
                   "event": {"name": "CP >= 3 episode", "source": {"kind": "metric", "metric": "cp_episode"}},
                   **INCIDENCE},
    "responder_8h": {"kind": "proportion", "name": "responder_8h", "metric": "responder_8h"},
    "cmax": {"kind": "distribution", "name": "cmax", "metric": "cmax", "quantiles": [0.1, 0.5, 0.9]},
    "time_above_2": {"kind": "distribution", "name": "time_above_2", "metric": "time_above_2",
                     "quantiles": [0.1, 0.5, 0.9]},
    "grade_episodes": {"kind": "distribution", "name": "grade_episodes", "metric": "grade_episodes",
                       "quantiles": [0.5, 0.9]},
}

# Issue #486: each subject's number among its own simulations, each statistic among the replicates'.
COMPARISON_STATISTICS = [{"kind": "quantile", "probability": 0.1}, {"kind": "quantile", "probability": 0.5},
                         {"kind": "quantile", "probability": 0.9}, {"kind": "mean"}]
COMPARISONS = [
    {"kind": "comparison", "name": "cmax_ranks", "metric": "cmax",
     "statistics": COMPARISON_STATISTICS + [{"kind": "geometric_mean"}], "minimum_subjects": 5},
    {"kind": "comparison", "name": "time_above_2_ranks", "metric": "time_above_2",
     "statistics": COMPARISON_STATISTICS + [{"kind": "geometric_mean"}], "minimum_subjects": 5},
    {"kind": "comparison", "name": "grade_episode_ranks", "metric": "grade_episodes",
     "statistics": COMPARISON_STATISTICS, "minimum_subjects": 5}]


def comparison_request(**overrides):
    return derived_request([], schema_version="mantra.derived-metric-vpc-request/v1alpha3", views=COMPARISONS,
                           **overrides)


def nca_request():
    """The comparison of Cmax by `mantra nca-check` under the rules the derived check's `cmax` reads:
    one dose, every later record, a value below the limit no value."""
    return {"schema_version": "mantra.nca-check-request/v1alpha1", "endpoint": "CP", "time": "actual",
            "profiles": {"doses": "first", "end": {"kind": "last_record"}},
            "metrics": [{"metric": "cmax", "provider": "mantra"}], "integration": "linear_trapezoid",
            "blq": {"predose": "exclude", "postdose": "exclude", "terminal": "exclude"},
            "simulated_lloq": LLOQ, "iv_bolus_c0": "none", "statistics": COMPARISONS[0]["statistics"],
            "quantile_type": "type7", "interval": 0.9, "minimum_profiles": 5,
            "design_assumptions": "visits as recorded", "failure_policy": "keep_in_denominator"}


def derived_request(names, **overrides):
    base = {"schema_version": "mantra.derived-metric-vpc-request/v1alpha1", "derived": [BIO, CP, GRADE],
            "views": [VIEWS[v] for v in names], "follow_up_ends_at": ["DROP"],
            "quantile_type": "type7", "interval": 0.9,
            "design_assumptions": "visits as recorded to each subject's dropout; dropout drawn by the model",
            "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


def responder_request(**overrides):
    base = {"schema_version": "mantra.categorical-vpc-request/v1alpha1", "endpoint": "GRADE",
            "x": {"kind": "time"}, "binning": {"kind": "distinct_x", "maximum": 20},
            "categories": {"kind": "counts", "maximum": 4}, "statistic": "at_least",
            "quantile_type": "type7", "interval": 0.9, "minimum_records": 5,
            "design_assumptions": "visits as recorded to each subject's dropout",
            "failure_policy": "keep_in_denominator"}
    base.update(overrides)
    return base


# --- The oracle: metrics on visits ----------------------------------------------------------


def q7(values, p):
    """Hyndman-Fan type 7, written out."""
    if not values:
        return None
    v = sorted(values)
    h = (len(v) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def state(value, comparison, c):
    """True, False or None (unknown) of a visit value ("known", v), ("below", l), ("above", u)."""
    kind, v = value
    above = comparison.startswith("greater")
    strict = comparison in ("greater_than", "less_than")
    if kind == "known":
        if above:
            return v > c if strict else v >= c
        return v < c if strict else v <= c
    if kind == "below":
        return (not above) if v <= c else None
    return above if v >= c else None


def series_values(visits, transform):
    """The declared series at each visit: known values, or None where not known."""
    if transform is None:
        return [v[1] if v[0] == "known" else None for _, v in visits]
    ref_time = transform["reference"]["time"]
    ref = [v for t, v in visits if t == ref_time]
    if not ref:
        raise ValueError("reference visit missing")
    if ref[0][0] != "known":
        return [None] * len(visits)
    r = ref[0][1]
    sign = 1 if transform["direction"] == "increase" else -1
    out = []
    for _, v in visits:
        if v[0] != "known":
            out.append(None)
        elif transform["kind"] == "absolute_change_from_reference":
            out.append(sign * (v[1] - r))
        else:
            out.append(100 * sign * (v[1] - r) / r)
    return out


def as_visits(times, values):
    return [(t, ("known", v) if v is not None else ("unknown", None)) for t, v in zip(times, values)]


def first_attainment(visits, comparison, c, d, prevalent="already_met"):
    """("event", t) | ("censored", t) | ("prevalent",) | ("indeterminate",), absolute times."""
    states = [state(v, comparison, c) if v[0] != "unknown" else None for _, v in visits]
    times = [t for t, _ in visits]
    for j, s in enumerate(states):
        if s is not True:
            continue
        held = True if d is None else "open"
        if d is not None:
            for k in range(j, len(states)):
                if states[k] is False:
                    held = False
                    break
                if states[k] is None:
                    return ("indeterminate",)
                if times[k] >= times[j] + d:
                    held = True
                    break
        if held == "open":
            break
        if not held:
            continue
        if j == 0:
            return ("prevalent",) if prevalent == "already_met" else ("event", times[0])
        before = [k for k in range(j) if states[k] is False]
        if not before or before[-1] + 1 < j:
            return ("indeterminate",)
        return ("event", times[j])
    if states[0] is None and True not in states:
        return ("indeterminate",)
    falses = [k for k, s in enumerate(states) if s is False]
    at = times[falses[-1]] if falses else times[0]
    if d is not None:
        at = max(min(at, times[-1] - d), times[0])
    return ("censored", at)


def episodes(visits, comparison, c, exit_, dwell, prevalent="already_met"):
    """The delimited episodes [(start, end, prevalent, ongoing, counted)], or None (unknown)."""
    entry = [state(v, comparison, c) for _, v in visits]
    keep = [state(v, comparison, exit_) for _, v in visits]
    if None in entry or None in keep:
        return None
    raw, k, last = [], 0, len(visits) - 1
    while k <= last:
        if not entry[k]:
            k += 1
            continue
        start = visits[k][0]
        m = k + 1
        while m <= last and keep[m]:
            m += 1
        end, ongoing = (visits[last][0], True) if m > last else (visits[m][0], False)
        raw.append((start, end, k == 0, ongoing))
        k = m
    out = []
    for start, end, prev, ongoing in raw:
        short = dwell is not None and end - start < dwell
        if short and not ongoing:
            continue
        counted = not (short and ongoing) and not (prev and prevalent == "already_met")
        out.append((start, end, prev, ongoing, counted))
    return out


def duration_above(samples, c):
    total = 0.0
    for (t0, y0), (t1, y1) in zip(samples, samples[1:]):
        a, b = y0 - c, y1 - c
        if a > 0 and b > 0:
            total += t1 - t0
        elif a > 0 or b > 0:
            pos = max(a, b)
            total += (t1 - t0) * pos / abs(a - b)
    return total


def metric(spec, group, visits):
    """("ok", output) or (status, None) for one metric on one subject's visits of its endpoint."""
    if not visits:
        return ("failed", None)
    kind = spec["kind"]
    series = {s["id"]: s["transform"] for s in group.get("series", [])}
    known = [(t, v[1]) for t, v in visits if v[0] == "known"]
    if kind == "maximum":
        return ("ok", max(v for _, v in known)) if len(known) >= 2 else ("empty_window", None)
    if kind == "duration_above":
        return ("ok", duration_above(known, spec["threshold"])) if len(known) >= 2 else ("empty_window", None)
    cond = spec["condition"]
    if cond.get("series"):
        vs = as_visits([t for t, _ in visits], series_values(visits, series[cond["series"]]))
    else:
        vs = visits
    cmp_, c = cond["comparison"], cond["threshold"]
    if kind == "condition_at_time":
        at = [v for t, v in vs if t == spec["time"]]
        if not at:
            return ("failed", None)
        s = state(at[0], cmp_, c) if at[0][0] != "unknown" else None
        return ("ok", {True: "true", False: "false", None: "unknown"}[s])
    prevalent = spec.get("prevalent", "already_met")
    if kind in ("first_attainment", "first_sustained_attainment"):
        return ("ok", first_attainment(vs, cmp_, c, spec.get("sustained_for"), prevalent))
    if kind in ("episodes", "episode_count"):
        ev = spec.get("events") or {}
        eps = episodes(vs, cmp_, c, ev.get("exit_threshold", c), ev.get("minimum_dwell"), prevalent)
        if eps is None:
            return ("indeterminate", None)
        if kind == "episode_count":
            return ("ok", sum(1 for e in eps if e[4]))
        return ("ok", eps)
    raise ValueError(kind)


def settled(spec, group, visits):
    cond = spec.get("condition")
    if cond is None:
        return False
    if cond.get("series"):
        return all(v[0] == "known" for _, v in visits)
    exit_ = (spec.get("events") or {}).get("exit_threshold", cond["threshold"])
    return all(state(v, cond["comparison"], cond["threshold"]) is not None
               and state(v, cond["comparison"], exit_) is not None for _, v in visits)


# --- The oracle: subjects, sides and views --------------------------------------------------


def sim_map(sim):
    return {(r["subject"], r["source_row"], r["replicate"]): r for r in sim["records"] if not r.get("grid")}


def groups_of(req):
    return {g["endpoint"]: g for g in req["derived"]}


def specs_of(req):
    return {m["id"]: (g, m) for g in req["derived"] for m in g.get("metrics", [])}


def endpoint_set(req):
    out = {g["endpoint"]: False for g in req["derived"]}

    def walk(src):
        if src["kind"] == "endpoint_event_time":
            out[src["endpoint"]] = True
        for s in src.get("sources", []):
            walk(s)
    for v in req["views"]:
        if v["kind"] == "incidence":
            for n in [v["event"]] + v.get("competing", []):
                walk(n["source"])
    for e in req.get("follow_up_ends_at", []):
        out[e] = True
    return out


def build_side(req, recs):
    """`recs` are (endpoint, time, row, value): visits {endpoint: [(t, row, value)]} and times
    {endpoint: outcome}; None where a value is absent (a failed subject simulation)."""
    eps = endpoint_set(req)
    if not recs:
        return None
    visits, times = {}, {}
    for e, t, row, v in recs:
        if v is None:
            return None
        if eps[e]:
            times[e] = v
        else:
            visits.setdefault(e, []).append((t, row, v))
    for v in visits.values():
        v.sort(key=lambda x: (x[0], x[1]))
    ends = [times[e][1] for e in req.get("follow_up_ends_at", []) if times[e][0] == "event"]
    end = min(ends) if ends else None
    cut = end is not None and any(t > end for vs in visits.values() for t, _, _ in vs)
    if end is not None:
        visits = {e: [x for x in vs if x[0] <= end] for e, vs in visits.items()}
    side = {"visits": {e: [(t, v) for t, _, v in vs] for e, vs in visits.items()},
            "rows": {e: [(t, r) for t, r, _ in vs] for e, vs in visits.items()},
            "times": times, "end": end, "cut": cut, "metrics": {}, "series": {}}
    for g in req["derived"]:
        vs = side["visits"].get(g["endpoint"], [])
        side["visits"][g["endpoint"]] = vs
        for m in g.get("metrics", []):
            side["metrics"][m["id"]] = metric(m, g, vs)
    for view in req["views"]:
        if view["kind"] != "series":
            continue
        g = groups_of(req)[view["endpoint"]]
        vs = side["visits"].get(view["endpoint"], [])
        if not vs:
            continue
        transform = {s["id"]: s["transform"] for s in g.get("series", [])}.get(view.get("series"))
        vals = series_values(vs, transform)
        side["series"][view["name"]] = [(t, r, v) for (t, r), v in zip(side["rows"][view["endpoint"]], vals)]
    return side


def event_of(req, source, side):
    if source["kind"] == "endpoint_event_time":
        return side["times"][source["endpoint"]]
    if source["kind"] == "first_of":
        return earliest([event_of(req, s, side) for s in source["sources"]])[0]
    g, spec = specs_of(req)[source["metric"]]
    visits = side["visits"][g["endpoint"]]
    if not visits and side["end"] is not None:
        return ("censored", side["end"])
    status, out = side["metrics"][source["metric"]]
    if status != "ok":
        outcome = ("indeterminate",)
    elif spec["kind"] == "episodes":
        if not out:
            outcome = ("censored", visits[-1][0])
        else:
            start, _, prev, _, counted = out[0]
            outcome = ("event", start) if counted else (("prevalent",) if prev else ("censored", start))
    else:
        outcome = out
    if outcome[0] == "censored" and side["end"] is not None and settled(spec, g, visits):
        outcome = ("censored", side["end"])
    return outcome


def earliest(outcomes):
    kinds = [o[0] for o in outcomes]
    if "prevalent" in kinds:
        return ("prevalent",), None
    if "indeterminate" in kinds:
        return ("indeterminate",), None
    events = [(o[1], i) for i, o in enumerate(outcomes) if o[0] == "event"]
    censorings = [o[1] for o in outcomes if o[0] == "censored"]
    e = min(events) if events else None
    c = min(censorings) if censorings else None
    if e and (c is None or e[0] <= c):
        return ("event", e[0]), e[1]
    return ("censored", c), None


def subject_outcome(view, side):
    named = [view["event"]] + view.get("competing", [])
    outcome, cause = earliest([event_of(REQ[0], n["source"], side) for n in named])
    c = view.get("administrative_censoring")
    if c is not None and outcome[0] in ("event", "censored") and outcome[1] > c:
        return ("censored", c), None
    return outcome, cause


REQ = [None]


def aalen_johansen(pairs, k):
    pairs = sorted(pairs, key=lambda p: p[0])
    steps, n, s, f, i = [], len(pairs), 1.0, [0.0] * k, 0
    while i < len(pairs):
        t = pairs[i][0]
        j, d = i, [0] * k
        while j < len(pairs) and pairs[j][0] == t:
            if pairs[j][1] is not None:
                d[pairs[j][1]] += 1
            j += 1
        if sum(d):
            f = [f[c] + s * d[c] / n for c in range(k)]
            s *= 1 - sum(d) / n
            steps.append((t, n, d, list(f), s))
        n -= j - i
        i = j
    return steps, (pairs[-1][0] if pairs else 0.0)


def incidence_at(steps, last, k, t):
    if t > last and not (steps and steps[-1][4] == 0.0):
        return None
    f = [0.0] * k
    for step in steps:
        if step[0] <= t:
            f = step[3]
    return f


def number(status_output, kind):
    status, out = status_output
    if status != "ok" or out is None:
        return None
    return float(out)


def oracle(doc, sim, req):
    REQ[0] = req
    reps = sim["provenance"]["replicates"]
    eps = endpoint_set(req)
    levels = {r["subject"]: r["value"] for r in doc["records"] if r["kind"] == "covariate_value"}
    keep = None
    if req.get("select"):
        allowed = req["select"]["covariates"][0]["levels"]
        keep = {s for s, v in levels.items() if v in allowed}
    subjects, recs = [], {}
    for r in doc["records"]:
        if r.get("endpoint") not in eps or (keep is not None and r["subject"] not in keep):
            continue
        if r["subject"] not in subjects:
            subjects.append(r["subject"])
        if r["kind"] in ("observation", "censored_observation"):
            recs.setdefault(r["subject"], []).append(r)

    def observed_value(r):
        if eps[r["endpoint"]]:
            return ("event", r["value"]) if r["kind"] == "observation" else ("censored", r["uloq"])
        if r["kind"] == "observation":
            return ("known", r["value"])
        return ("below", r["lloq"])

    lloq = {g["endpoint"]: g.get("simulated_lloq") for g in req["derived"]}
    by_subject = {}
    for row in sim["records"]:
        e = row.get("endpoint")
        if row.get("grid") or e not in eps or row["record_state"] not in ("observed", "censored"):
            continue
        by_subject.setdefault((row["subject"], row["replicate"]), []).append(row)

    def simulated_records(s, rep):
        out = []
        for row in by_subject.get((s, rep), []):
            e, v = row["endpoint"], row["simulated_observation"]
            if row["record_state"] == "censored":
                if row.get("uloq") is not None and v is not None and v > row["uloq"]:
                    value = ("above", row["uloq"])
                else:
                    value = ("below", row["lloq"])
            elif v is None:
                value = None
            elif lloq.get(e) is not None and v < lloq[e]:
                value = ("below", lloq[e])
            else:
                value = ("known", v)
            if value is not None and eps[e]:
                value = ("censored", value[1]) if value[0] == "above" else ("event", value[1])
            out.append((e, row["time"], row["source_row"], value))
        return out

    stratify = req.get("stratify")
    name_of = {s: (f"{stratify['covariate']} = {levels[s]}" if stratify else "all") for s in subjects}
    names = []
    for s in subjects:
        if name_of[s] not in names:
            names.append(name_of[s])
    obs = {s: build_side(req, [(r["endpoint"], r["time"], r["source_row"], observed_value(r)) for r in recs[s]])
           for s in subjects}
    sims = [{s: build_side(req, simulated_records(s, rep)) for s in subjects} for rep in range(reps)]
    lo_p = (1 - req["interval"]) / 2

    def cmp(observed, values):
        return {"observed": observed, "median": q7(values, 0.5), "lower": q7(values, lo_p),
                "upper": q7(values, 1 - lo_p), "defined": len(values)}

    statuses = {}
    for mid in specs_of(req):
        o, sm = {}, {}
        for s in subjects:
            st = obs[s]["metrics"][mid][0]
            o[st] = o.get(st, 0) + 1
        for rep_sides in sims:
            for s in subjects:
                side = rep_sides[s]
                if side is None:
                    continue
                st = side["metrics"][mid][0]
                sm[st] = sm.get(st, 0) + 1
        statuses[mid] = {"observed": o, "simulated": sm}
    views = {}
    for view in req["views"]:
        if view["kind"] == "incidence":
            k = 1 + len(view.get("competing", []))
            out = {}
            for name in names:
                members = [s for s in subjects if name_of[s] == name]

                def counts(sides):
                    c = {"subjects": 0, "events": [0] * k, "censored": 0, "prevalent": 0, "indeterminate": 0,
                         "absent": 0, "follow_up_ended": 0}
                    outs = []
                    for side in sides:
                        c["subjects"] += 1
                        if side is None:
                            c["absent"] += 1
                            outs.append((("absent",), None))
                            continue
                        o, cause = subject_outcome(view, side)
                        outs.append((o, cause))
                        if o[0] == "event":
                            c["events"][cause] += 1
                        else:
                            c[o[0]] += 1
                        c["follow_up_ended"] += side["cut"]
                    return c, outs

                def pairs(outs):
                    return [(o[1], cause if o[0] == "event" else None) for o, cause in outs
                            if o[0] in ("event", "censored")]
                oc, oo = counts([obs[s] for s in members])
                steps, last = aalen_johansen(pairs(oo), k)
                sc = {"subjects": 0, "events": [0] * k, "censored": 0, "prevalent": 0, "indeterminate": 0,
                      "absent": 0, "follow_up_ended": 0}
                per = [[[] for _ in range(k)] for _ in view["times"]]
                shares = []
                for rep_sides in sims:
                    c, outs = counts([rep_sides[s] for s in members])
                    for key in sc:
                        sc[key] = [a + b for a, b in zip(sc[key], c[key])] if key == "events" else sc[key] + c[key]
                    present = [o for o, _ in outs if o[0] != "absent"]
                    if present:
                        shares.append(sum(o[0] == "prevalent" for o in present) / len(present))
                    p = pairs(outs)
                    if not p:
                        continue
                    st, la = aalen_johansen(p, k)
                    for i, t in enumerate(view["times"]):
                        f = incidence_at(st, la, k, t)
                        if f is not None:
                            for cc in range(k):
                                per[i][cc].append(f[cc])
                op = pairs(oo)
                prevalent = None
                if oc["prevalent"] + sc["prevalent"]:
                    prevalent = cmp(oc["prevalent"] / max(oc["subjects"] - oc["absent"], 1), shares)
                out[name] = {"observed": oc, "simulated": sc, "steps": steps, "last": last, "prevalent": prevalent,
                             "points": [{"at_risk": sum(1 for t0, _ in op if t0 >= t),
                                         "causes": [cmp((incidence_at(steps, last, k, t) or [None] * k)[cc]
                                                        if op else None, per[i][cc]) for cc in range(k)]}
                                        for i, t in enumerate(view["times"])]}
            views[view["name"]] = out
        elif view["kind"] == "proportion":
            out = {}
            for name in names:
                members = [s for s in subjects if name_of[s] == name]

                def share(sides):
                    held = not_held = undecided = 0
                    for side in sides:
                        if side is None:
                            continue
                        st, o = side["metrics"][view["metric"]]
                        if st == "ok" and o == "true":
                            held += 1
                        elif st == "ok" and o == "false":
                            not_held += 1
                        else:
                            undecided += 1
                    return held, not_held, undecided
                h, n, u = share([obs[s] for s in members])
                reps_ = []
                for rep_sides in sims:
                    hh, nn, _ = share([rep_sides[s] for s in members])
                    if hh + nn:
                        reps_.append(hh / (hh + nn))
                out[name] = {"held": h, "not_held": n, "undecided": u,
                             "proportion": cmp(h / (h + n) if h + n else None, reps_)}
            views[view["name"]] = out
        elif view["kind"] == "distribution":
            out = {}
            kind = specs_of(req)[view["metric"]][1]["kind"]
            for name in names:
                members = [s for s in subjects if name_of[s] == name]

                def values(sides):
                    vals, without = [], 0
                    for side in sides:
                        if side is None:
                            continue
                        v = number(side["metrics"][view["metric"]], kind)
                        if v is None:
                            without += 1
                        else:
                            vals.append(v)
                    return sorted(vals), without
                vals, without = values([obs[s] for s in members])
                reps_ = [[] for _ in view["quantiles"]]
                for rep_sides in sims:
                    vv, _ = values([rep_sides[s] for s in members])
                    for i, p in enumerate(view["quantiles"]):
                        x = q7(vv, p)
                        if x is not None:
                            reps_[i].append(x)
                out[name] = {"values": len(vals), "without_value": without,
                             "quantiles": [cmp(q7(vals, p), reps_[i]) for i, p in enumerate(view["quantiles"])]}
            views[view["name"]] = out
        elif view["kind"] == "comparison":
            kind = specs_of(req)[view["metric"]][1]["kind"]

            def of(side):
                return None if side is None else number(side["metrics"][view["metric"]], kind)

            def among(observed, values):
                """`values` one a replicate, `None` where it has none."""
                have = [v for v in values if v is not None]
                below, tied = sum(v < observed for v in have) if observed is not None else 0, have.count(observed)
                rank = (below + tied / 2) / len(have) if observed is not None and have else None
                return dict(cmp(observed, have), tied=tied, percentile=rank)

            def reduce(values, how):
                have = [v for v in values if v is not None]
                if len(have) < view["minimum_subjects"]:
                    return None
                if how["kind"] == "quantile":
                    return q7(have, how["probability"])
                if how["kind"] == "mean":
                    return math.fsum(have) / len(have)
                if min(have) <= 0:
                    return None
                return math.exp(math.fsum(math.log(v) for v in have) / len(have))
            out = {}
            for name in names:
                members = [s for s in subjects if name_of[s] == name]
                mine = [of(obs[s]) for s in members]
                table = [[of(rep_sides[s]) for s in members] for rep_sides in sims]
                counts = [sum(v is not None for v in row) for row in table]
                statistics = []
                for how in view["statistics"]:
                    per = [reduce(row, how) for row in table]
                    statistics.append(dict(among(reduce(mine, how), per), replicates=per))
                out[name] = {
                    "attempted": len(members), "defined": sum(v is not None for v in mine),
                    "simulated_defined": sum(counts), "range": [min(counts), max(counts)],
                    "absent": sum(rep_sides[s] is None for rep_sides in sims for s in members),
                    "statistics": statistics,
                    "subjects": {s: among(mine[i], [row[i] for row in table]) for i, s in enumerate(members)}}
            views[view["name"]] = out
        else:
            out = {}
            for name in names:
                members = [s for s in subjects if name_of[s] == name]
                keys = []
                for s in members:
                    for t, r, v in obs[s]["series"].get(view["name"], []):
                        if v is not None:
                            keys.append((s, r, t, v))
                xs = sorted({t for _, _, t, _ in keys})
                bins = []
                for x in xs:
                    members_b = [(s, r, v) for s, r, t, v in keys if t == x]
                    ovals = sorted(v for _, _, v in members_b)
                    observed_q = [q7(ovals, p) if len(ovals) >= view["minimum_records"] else None
                                  for p in view["quantiles"]]
                    per = [[] for _ in view["quantiles"]]
                    for rep_sides in sims:
                        vals = []
                        for s, r, _ in members_b:
                            side = rep_sides[s]
                            if side is None:
                                continue
                            hit = [v for t, rr, v in side["series"].get(view["name"], []) if rr == r]
                            if hit and hit[0] is not None:
                                vals.append(hit[0])
                        if len(vals) < view["minimum_records"]:
                            continue
                        for i, p in enumerate(view["quantiles"]):
                            per[i].append(q7(vals, p))
                    bins.append({"x": x, "records": len(ovals),
                                 "quantiles": [cmp(observed_q[i], per[i]) for i in range(len(view["quantiles"]))]})
                out[name] = bins
            views[view["name"]] = out
    absent = sum(1 for rep_sides in sims for s in subjects if rep_sides[s] is None)
    follow = {"observed": sum(obs[s]["cut"] for s in subjects),
              "simulated": sum(rs[s]["cut"] for rs in sims for s in subjects if rs[s] is not None)}
    visits = {"observed": sum(1 for s in subjects for r in recs[s] if not eps[r["endpoint"]]),
              "simulated_first_replicate": sum(1 for s in subjects for e, *_ in simulated_records(s, 0) if not eps[e])}
    return {"views": views, "statuses": statuses, "subjects": len(subjects), "absent": absent, "follow_up": follow,
            "visits": visits}


def tail(shares):
    return [sum(shares[c:]) for c in range(1, len(shares))]


def oracle_responders(doc, sim, req):
    """Binned (distinct x) or kernel (declared bandwidth) at-least proportions of GRADE."""
    smap = sim_map(sim)
    reps = sim["provenance"]["replicates"]
    m = req["categories"]["maximum"]
    recs = [r for r in doc["records"] if r.get("endpoint") == "GRADE" and r["kind"] == "observation"]
    lo_p = (1 - req["interval"]) / 2
    minimum = req["minimum_records"]

    def cat(v):
        return min(int(v), m)

    def sim_cat(r, rep):
        row = smap.get((r["subject"], r["source_row"], rep))
        if row is None or row["simulated_observation"] is None:
            return None
        return cat(row["simulated_observation"])

    def summarize(observed_vec, replicate_vecs):
        out = []
        for c in range(m):
            values = [v[c] for v in replicate_vecs if v is not None]
            out.append({"observed": observed_vec[c] if observed_vec else None, "median": q7(values, 0.5),
                        "lower": q7(values, lo_p), "upper": q7(values, 1 - lo_p), "defined": len(values)})
        return out

    if req["binning"]["kind"] == "distinct_x":
        out = []
        for x in sorted({r["time"] for r in recs}):
            members = [r for r in recs if r["time"] == x]
            n = len(members)
            counts = [0] * (m + 1)
            for r in members:
                counts[cat(r["value"])] += 1
            observed_vec = tail([c / n for c in counts]) if n >= minimum else None
            vecs = []
            for rep in range(reps):
                cs, present = [0] * (m + 1), 0
                for r in members:
                    c = sim_cat(r, rep)
                    if c is not None:
                        cs[c] += 1
                        present += 1
                vecs.append(tail([c / present for c in cs]) if present >= minimum else None)
            out.append(summarize(observed_vec, vecs))
        return out
    h = req["binning"]["method"]["bandwidth"]["h"]
    xs = [r["time"] for r in recs]
    lo, hi = min(xs), max(xs)
    g = req["binning"]["grid_points"]
    out = []
    for at in [lo + (hi - lo) * i / (g - 1) for i in range(g)]:
        w = [math.exp(-0.5 * ((x - at) / h) ** 2) for x in xs]

        def shares(cats):
            sh, total, s2 = [0.0] * (m + 1), 0.0, 0.0
            for c, wi in zip(cats, w):
                if c is not None:
                    sh[c] += wi
                    total += wi
                    s2 += wi * wi
            n_eff = total * total / s2 if s2 > 0 else 0.0
            return ([v / total for v in sh] if total > 0 else sh), n_eff

        sh, n_eff = shares([cat(r["value"]) for r in recs])
        observed_vec = tail(sh) if n_eff >= minimum else None
        vecs = []
        for rep in range(reps):
            sh, n_eff = shares([sim_cat(r, rep) for r in recs])
            vecs.append(tail(sh) if n_eff >= minimum else None)
        out.append(summarize(observed_vec, vecs))
    return out


# --- Comparison -----------------------------------------------------------------------------


class Compare:
    def __init__(self):
        self.compared = 0
        self.mismatches = []

    def __call__(self, what, a, b):
        self.compared += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            same = abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))
        else:
            same = a == b
        if not same:
            self.mismatches.append(f"{what}: MANTRA {a!r}, oracle {b!r}")

    def stat(self, where, mine, theirs):
        for field in ("observed", "median", "lower", "upper"):
            self(f"{where} {field}", mine.get(field), theirs[field])
        self(f"{where} defined", mine["defined_replicates"], theirs["defined"])


def compare_derived(summary, expected):
    c = Compare()
    c("subjects", summary["subjects"], expected["subjects"])
    c("simulated absent", summary["simulated_absent"], expected["absent"])
    c("follow-up ended", summary["follow_up_ended"], expected["follow_up"])
    c("visits", summary["visits"], expected["visits"])
    for m in summary["metrics"]:
        e = expected["statuses"][m["metric"]]
        c(f"{m['metric']} observed statuses", m["statuses"]["observed"], e["observed"])
        c(f"{m['metric']} simulated statuses", m["statuses"]["simulated"], e["simulated"])
    for view in summary["views"]:
        e = expected["views"][view["name"]]
        name = view["name"]
        if view["kind"] == "incidence":
            c(f"{name} strata", sorted(s["name"] for s in view["strata"]), sorted(e))
            for s in view["strata"]:
                es = e[s["name"]]
                for side in ("observed", "simulated"):
                    for field in ("subjects", "censored", "prevalent", "absent", "follow_up_ended"):
                        c(f"{name} {s['name']} {side} {field}", s[side].get(field, 0), es[side][field])
                    c(f"{name} {s['name']} {side} events", s[side]["events"], es[side]["events"])
                    c(f"{name} {s['name']} {side} indeterminate", sum(s[side].get("indeterminate", {}).values()),
                      es[side]["indeterminate"])
                c(f"{name} {s['name']} last", s["observed_last"], es["last"])
                c(f"{name} {s['name']} steps", len(s["observed_curve"]), len(es["steps"]))
                for i, (st, ex) in enumerate(zip(s["observed_curve"], es["steps"])):
                    for field, j in (("time", 0), ("at_risk", 1), ("events", 2), ("event_free", 4)):
                        c(f"{name} {s['name']} step {i} {field}", st[field], ex[j])
                    for k, (a, b) in enumerate(zip(st["incidence"], ex[3])):
                        c(f"{name} {s['name']} step {i} incidence {k}", a, b)
                if es["prevalent"] is None:
                    c(f"{name} {s['name']} prevalent", s.get("prevalent"), None)
                else:
                    for field in ("observed", "median", "lower", "upper"):
                        c(f"{name} {s['name']} prevalent {field}", (s.get("prevalent") or {}).get(field),
                          es["prevalent"][field])
                for p, ep in zip(s["points"], es["points"]):
                    c(f"{name} {s['name']} t={p['time']} at risk", p["at_risk"], ep["at_risk"])
                    for k, (a, b) in enumerate(zip(p["causes"], ep["causes"])):
                        c.stat(f"{name} {s['name']} t={p['time']} cause {k}", a, b)
        elif view["kind"] == "proportion":
            for s in view["strata"]:
                es = e[s["name"]]
                for field in ("held", "not_held", "undecided"):
                    c(f"{name} {s['name']} {field}", s[field], es[field])
                c.stat(f"{name} {s['name']}", s["proportion"], es["proportion"])
        elif view["kind"] == "distribution":
            for s in view["strata"]:
                es = e[s["name"]]
                c(f"{name} {s['name']} values", s["values"], es["values"])
                c(f"{name} {s['name']} without", s["without_value"], es["without_value"])
                for q, eq in zip(s["quantiles"], es["quantiles"]):
                    c.stat(f"{name} {s['name']} p{q['p']}", q, eq)
        elif view["kind"] == "comparison":
            c(f"{name} strata", sorted(s["name"] for s in view["strata"]), sorted(e))
            for s in view["strata"]:
                es, where = e[s["name"]], f"{name} {s['name']}"
                reps = len(es["statistics"][0]["replicates"])
                c(f"{where} attempted", s["observed_attempted"], es["attempted"])
                c(f"{where} defined", s["observed_defined"], es["defined"])
                c(f"{where} undefined", sum(s["observed_undefined"].values()), es["attempted"] - es["defined"])
                c(f"{where} simulated attempted", s["simulated_attempted"], es["attempted"] * reps)
                c(f"{where} simulated defined", s["simulated_defined"], es["simulated_defined"])
                c(f"{where} simulated undefined", sum(s["simulated_undefined"].values()),
                  es["attempted"] * reps - es["simulated_defined"])
                c(f"{where} simulated absent", s["simulated_undefined"].get("simulation_absent", 0), es["absent"])
                c(f"{where} defined range", s["simulated_defined_range"], es["range"])
                pairs = [(f"{where} {t['statistic']}", t["placed"], et)
                         for t, et in zip(s["statistics"], es["statistics"])]
                pairs += [(f"{where} {u['subject']}", u["placed"], es["subjects"][u["subject"]])
                          for u in s["subjects"]]
                c(f"{where} subjects", len(s["subjects"]), len(es["subjects"]))
                for at, mine, theirs in pairs:
                    c.stat(at, mine, theirs)
                    c(f"{at} percentile", mine.get("percentile"), theirs["percentile"])
                    c(f"{at} tied", mine["tied_replicates"], theirs["tied"])
                    c(f"{at} reason", mine.get("percentile_undefined") is None, theirs["percentile"] is not None)
                for t, et in zip(s["statistics"], es["statistics"]):
                    c(f"{where} {t['statistic']} replicate ids", [r["replicate"] for r in t["replicates"]],
                      list(range(reps)))
                    for r, er in zip(t["replicates"], et["replicates"]):
                        c(f"{where} {t['statistic']} replicate {r['replicate']}", r.get("value"), er)
        else:
            vs = view["summary"]
            c(f"{name} strata", sorted(s["name"] for s in vs["strata"]), sorted(e))
            for s in vs["strata"]:
                es = e[s["name"]]
                c(f"{name} {s['name']} bins", len(s["bins"]), len(es))
                for b, eb in zip(s["bins"], es):
                    where = f"{name} {s['name']} x={b['x']}"
                    c(f"{where} records", b["records"], eb["records"])
                    for i, eq in enumerate(eb["quantiles"]):
                        ob, sq = b["observed"][i], b["simulated"][i]
                        c(f"{where} q{i} observed", ob.get("value"), eq["observed"])
                        for field in ("median", "lower", "upper"):
                            c(f"{where} q{i} {field}", sq.get(field), eq[field])
                        c(f"{where} q{i} defined", sq["defined_replicates"], eq["defined"])
    return c


def compare_responders(summary, expected):
    c = Compare()
    (stratum,) = summary["strata"]
    at = [b["proportions"] for b in stratum.get("bins", [])]
    at += [p["proportions"] for p in (stratum.get("binless") or {}).get("points", [])]
    c("positions", len(at), len(expected))
    for i, (props, exp) in enumerate(zip(at, expected)):
        for k, (a, b) in enumerate(zip(props, exp)):
            c.stat(f"position {i} >= {k + 1}", a, b)
    return c


def outside(summary, kind):
    """Observed statistics outside the simulated interval, and how many were compared (an
    incidence curve counted once per stratum and cause)."""
    out = total = 0
    stats = []
    if kind == "responders":
        for s in summary["strata"]:
            at = [b["proportions"] for b in s.get("bins", [])]
            at += [p["proportions"] for p in (s.get("binless") or {}).get("points", [])]
            stats += [(p.get("observed"), p.get("lower"), p.get("upper")) for props in at for p in props]
    else:
        for view in summary["views"]:
            if view["kind"] == "incidence":
                # A curve is one statistic: its time points are not independent. It is outside
                # where it leaves the interval at half or more of the times it is defined.
                for s in view["strata"]:
                    for k in range(len(view["causes"])):
                        points = [p["causes"][k] for p in s["points"]
                                  if p["causes"][k].get("observed") is not None and p["causes"][k].get("lower") is not None]
                        if points:
                            off = sum(not (c["lower"] <= c["observed"] <= c["upper"]) for c in points)
                            stats.append((1.0 if 2 * off >= len(points) else 0.0, 0.0, 0.0))
            elif view["kind"] == "proportion":
                stats += [(s["proportion"].get("observed"), s["proportion"].get("lower"),
                           s["proportion"].get("upper")) for s in view["strata"]]
            elif view["kind"] == "distribution":
                stats += [(q.get("observed"), q.get("lower"), q.get("upper"))
                          for s in view["strata"] for q in s["quantiles"]]
            elif view["kind"] == "comparison":
                stats += [(t["placed"].get("observed"), t["placed"].get("lower"), t["placed"].get("upper"))
                          for s in view["strata"] for t in s["statistics"]]
            else:
                for s in view["summary"]["strata"]:
                    for b in s["bins"]:
                        stats += [(o.get("value"), sq.get("lower"), sq.get("upper"))
                                  for o, sq in zip(b["observed"], b["simulated"])]
    for o, lo, hi in stats:
        if o is None or lo is None:
            continue
        total += 1
        out += not (lo <= o <= hi)
    return out, total


def calibration(binary, scratch, planned, models, committed):
    """How often the comparison views place a statistic of data drawn from the true model outside its
    interval, over `CALIBRATION_DATASETS` data sets, against each of `models` (name -> model and
    simulation). The statistics of one data set move together, so one data set says little."""
    request = scratch / "calibration.request.json"
    write_json(request, comparison_request())

    def one(seed):
        folder = scratch / f"calibration_{seed}"
        folder.mkdir()
        once, events, out = folder / "once.json", folder / "events.json", folder / "out.json"
        run(binary, "simulate", MODEL, str(planned), "--replicates", "1", "--seed", str(seed), "--output", str(once))
        write_json(events, design({(r["subject"], r["source_row"]): r["simulated_observation"]
                                   for r in json.loads(once.read_text())["records"]}))
        counts = {}
        for name, (model, simulation) in models.items():
            run(binary, "vpc", str(model), str(events), "--simulation", str(simulation),
                "--request", str(request), "--output", str(out))
            counts[name] = outside(json.loads(out.read_text()), "derived")
        shutil.rmtree(folder)
        return counts

    seeds = range(CALIBRATION_SEED, CALIBRATION_SEED + CALIBRATION_DATASETS)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(one, seeds))
    shares = {name: [r[name][0] / r[name][1] for r in results] for name in models}
    return {"first_seed": CALIBRATION_SEED, "datasets": len(results), "interval": 0.9,
            "statistics": {name: sum(r[name][1] for r in results) for name in models},
            "outside_interval": {name: sum(r[name][0] for r in results) for name in models},
            "mean_share_outside": {name: sum(shares[name]) / len(results) for name in models},
            "datasets_at_or_above_the_observed": sum(s >= committed for s in shares["truth"])}


def nca_agreement(binary, scratch, events_path, sim):
    """Cmax of the same records by the two entry points, equal bit for bit, and the counterexample:
    the 90th percentile of the replicates' values pooled is not the median of the replicates' own."""
    simulation = scratch / "observed_design.simulation.json"
    derived = comparison_request(follow_up_ends_at=[])
    derived["views"] = [COMPARISONS[0]]
    out = {}
    for command, req in (("vpc", derived), ("nca-check", nca_request())):
        path, to = scratch / f"agreement_{command}.json", scratch / f"agreement_{command}.summary.json"
        write_json(path, req)
        run(binary, command, MODEL, str(events_path), "--simulation", str(simulation), "--request", str(path),
            "--output", str(to))
        out[command] = json.loads(to.read_text())
    (stratum,) = out["vpc"]["views"][0]["strata"]
    (metric,) = out["nca-check"]["metrics"]
    subject_of = {p["id"]: p["subject"] for p in out["nca-check"]["profiles"]}
    compared, mismatches = 0, []

    def same(what, a, b):
        nonlocal compared
        compared += 1
        if a != b:
            mismatches.append(f"{what}: vpc {a!r}, nca-check {b!r}")
    same("subjects", len(stratum["subjects"]), len(metric["profiles"]))
    placed = {u["subject"]: u["placed"] for u in stratum["subjects"]}
    for p in metric["profiles"]:
        mine = placed[subject_of[p["profile"]]]
        same(f"{p['profile']} observed", mine.get("observed"), p["observed"].get("value"))
        for field in ("median", "lower", "upper", "percentile", "defined_replicates"):
            same(f"{p['profile']} {field}", mine.get(field), p.get(field))
    same("estimable", stratum["observed_defined"], metric["observed_estimable"])
    same("estimable range", stratum["simulated_defined_range"], metric["simulated_estimable_range"])
    for t, o, m in zip(stratum["statistics"], metric["observed"], metric["simulated"]):
        same(f"{t['statistic']} observed", t["placed"].get("observed"), o.get("value"))
        same(f"{t['statistic']} percentile", t["placed"].get("percentile"), m.get("observed_percentile"))
        for field in ("median", "lower", "upper", "defined_replicates"):
            same(f"{t['statistic']} {field}", t["placed"].get(field), m.get(field))
        same(f"{t['statistic']} replicates", [r.get("value") for r in t["replicates"]], m["replicate_values"])
    # Written from the simulation alone: every subject's largest value at or above the limit.
    largest = {}
    for r in sim["records"]:
        if r.get("endpoint") == "CP" and not r.get("grid") and r["simulated_observation"] is not None \
                and r["simulated_observation"] >= LLOQ and r["record_state"] in ("observed", "censored"):
            at = largest.setdefault(r["replicate"], {})
            at[r["subject"]] = max(at.get(r["subject"], 0.0), r["simulated_observation"])
    within = q7([q7(list(v.values()), 0.9) for v in largest.values()], 0.5)
    pooled = q7([x for v in largest.values() for x in v.values()], 0.9)
    reported = next(t["placed"]["median"] for t in stratum["statistics"]
                    if t["statistic"].get("probability") == 0.9)
    same("p90 median from the simulation alone", reported, within)
    return {"subjects": len(stratum["subjects"]), "compared": compared, "mismatch_count": len(mismatches),
            "mismatches": mismatches[:20], "p90_of_each_replicate_then_median": within,
            "p90_of_the_pooled_values": pooled, "pooled_median_differs": abs(within - pooled) > 1e-6 * within}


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
    all_views = list(VIEWS)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        planned = fixtures / "derived_endpoints.design.events.json"
        events_path = observed(binary, fixtures / "derived_endpoints.events.json", planned, scratch)
        control = control_model(fixtures / "derived_endpoints_misspecified.model.json")
        sims = {}
        for name, model, design_path in (("truth", MODEL, planned), ("control", control, planned),
                                         ("observed_design", MODEL, events_path),
                                         ("control_observed_design", control, events_path)):
            path = scratch / f"{name}.simulation.json"
            run(binary, "simulate", str(model), str(design_path), "--replicates", str(REPLICATES),
                "--seed", str(SEED), "--output", str(path))
            sims[name] = json.loads(path.read_text())
        plan = [
            ("derived", "derived", MODEL, "truth", derived_request(all_views),
             "Every view: change from baseline, three incidences, a responder share, three distributions"),
            ("derived_stratified", "derived", MODEL, "truth",
             derived_request(["cfb", "fall_25"], stratify={"covariate": "DOSEGRP"}),
             "The change from baseline and the competing-risk incidence per dose group"),
            ("derived_selected", "derived", MODEL, "truth",
             derived_request(["fall_25", "cmax"], select={"covariates": [
                 {"kind": "levels", "covariate": "DOSEGRP", "levels": ["100 mg", "200 mg"]}]}),
             "Declared selection: the 100 and 200 mg groups"),
            ("derived_control", "derived", control, "control", derived_request(all_views),
             "Every view on a model with twice the truth's volume"),
            ("derived_observed_design", "derived", MODEL, "observed_design", derived_request(all_views),
             "Every view with the true model simulated on the observed design, whose visits end at each "
             "observed dropout"),
            ("derived_comparison", "derived", MODEL, "truth", comparison_request(),
             "Each subject among its own simulations, and five statistics among the replicates'"),
            ("derived_comparison_stratified", "derived", MODEL, "truth",
             comparison_request(stratify={"covariate": "DOSEGRP"}), "The same per dose group"),
            ("derived_comparison_control", "derived", control, "control", comparison_request(),
             "The same on a model with twice the truth's volume"),
            ("responders", "responders", MODEL, "observed_design", responder_request(),
             "Grades at or above 1, 2, 3 and 4 at each visit time"),
            ("responders_kernel", "responders", MODEL, "observed_design",
             responder_request(binning={"kind": "binless", "grid_points": 25, "method": {
                 "kind": "kernel_proportion", "bandwidth": {"kind": "value", "h": 1.5}}}),
             "Binless: kernel proportions at or above each grade, bandwidth 1.5 h"),
            ("responders_control", "responders", control, "control_observed_design", responder_request(),
             "The responder check on the misspecified model"),
        ]
        doc = json.loads(events_path.read_text())
        for name, kind, model, sim_name, req, description in plan:
            req_path = fixtures / "requests" / f"{name}.json"
            write_json(req_path, req)
            out = summaries / f"{name}.json"
            run(binary, "vpc", str(model), str(events_path), "--simulation", str(scratch / f"{sim_name}.simulation.json"),
                "--request", str(req_path), "--output", str(out))
            summary = json.loads(out.read_text())
            if kind == "derived":
                cmp = compare_derived(summary, oracle(doc, sims[sim_name], req))
                view_names = [v["name"] for v in summary["views"]]
            else:
                cmp = compare_responders(summary, oracle_responders(doc, sims[sim_name], req))
                view_names = [None]
            out_n, total = outside(summary, kind)
            figures = []
            for view in view_names:
                stem = name if view is None or len(view_names) == 1 else f"{name}_{view}"
                if kind == "derived" and name not in ("derived", "derived_comparison") \
                        and view not in ("cfb", "fall_25", "cmax_ranks"):
                    continue
                spec = scratch / f"{stem}.figure.json"
                run(binary, "plot", "vpc", str(out), "--output", str(spec), *(["--view", view] if view else []))
                png = layer / "assets" / f"{stem}.png"
                tall = "stratify" in req and kind == "derived"
                run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(png),
                    "--width", "1000", "--height", "900" if tall else "620")
                figures.append({"view": view, "figure": png.relative_to(layer).as_posix()})
                if view and view.endswith("_ranks"):
                    run(binary, "plot", "vpc", str(out), "--output", str(spec), "--view", view, "--percentiles")
                    png = layer / "assets" / f"{stem}_percentiles.png"
                    run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(png),
                        "--width", "1000", "--height", "620")
                    figures.append({"view": f"{view}, percentiles", "figure": png.relative_to(layer).as_posix()})
            checks.append({
                "name": name, "kind": kind, "description": description,
                "views": [{"name": v["name"], "kind": v["kind"]} for v in summary.get("views", [])],
                "metrics": summary.get("metrics"), "selection": summary.get("selection"),
                "follow_up_ended": summary.get("follow_up_ended"),
                "control": name.endswith("control"),
                "comparison": name.endswith("observed_design"),
                "strata": [s["name"] for s in summary.get("strata", [])] or sorted({
                    s["name"] for v in summary.get("views", []) for s in
                    (v.get("strata") or v.get("summary", {}).get("strata", []))}),
                "compared": cmp.compared, "mismatch_count": len(cmp.mismatches), "mismatches": cmp.mismatches[:20],
                "outside_interval": out_n, "statistics": total, "figures": figures,
            })

        nca = nca_agreement(binary, scratch, events_path, sims["observed_design"])
        single = next(c for c in checks if c["name"] == "derived_comparison")
        calibrated = calibration(binary, scratch, planned,
                                 {"truth": (MODEL, scratch / "truth.simulation.json"),
                                  "control": (control, scratch / "control.simulation.json")},
                                 single["outside_interval"] / single["statistics"])

        def refused(case, req, phrase):
            path = scratch / f"refusal_{len(refusals)}.json"
            write_json(path, req)
            completed = subprocess.run(
                [binary, "vpc", MODEL, str(events_path), "--simulation",
                 str(scratch / f"{'observed_design' if 'categorical' in req['schema_version'] else 'truth'}.simulation.json"),
                 "--request", str(path)], capture_output=True, text=True)
            message = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else ""
            message = message.replace(f"{scratch}/", "")
            refusals.append({"case": case, "refused": completed.returncode != 0, "message": message,
                             "expected_phrase": phrase, "phrase_found": phrase in message})

        def with_metric(group, metric, views):
            g = dict(group, metrics=group["metrics"] + [metric])
            others = [x for x in (BIO, CP, GRADE) if x["endpoint"] != group["endpoint"]]
            return derived_request([], derived=[g] + others, views=views)

        refused("a comparison of an indicator",
                derived_request([], schema_version="mantra.derived-metric-vpc-request/v1alpha3",
                                views=[dict(COMPARISONS[0], metric="responder_8h")]),
                "an indicator a proportion")
        refused("a comparison in a v1alpha2 request",
                derived_request([], schema_version="mantra.derived-metric-vpc-request/v1alpha2",
                                views=[COMPARISONS[0]]),
                "a comparison view is a")
        refused("an incidence of an interval-detected event",
                with_metric(GRADE, {"id": "x", "kind": "first_attainment", "detection": "interval",
                                    "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
                            [{"kind": "incidence", "name": "x", "times": TIMES,
                              "event": {"name": "x", "source": {"kind": "metric", "metric": "x"}}}]),
                "needs a Turnbull estimator")
        refused("an event without a detection rule",
                with_metric(GRADE, {"id": "x", "kind": "first_attainment",
                                    "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0}},
                            [VIEWS["cmax"]]),
                "needs an explicit `detection`")
        refused("a change from the residual-free trajectory",
                derived_request(["cfb"], derived=[dict(BIO, series=[{"id": "cfb", "transform": {
                    "kind": "absolute_change_from_reference", "direction": "increase",
                    "reference": {"kind": "trajectory_value", "time": 0.0}}}], metrics=[])]),
                "a recorded visit does not have")
        refused("an incidence of a maximum",
                derived_request(["cmax"], views=[{"kind": "incidence", "name": "x",
                                                  "event": {"name": "x", "source": {"kind": "metric", "metric": "cmax"}},
                                                  "times": TIMES}]),
                "is not an event")
        refused("a distribution of an indicator",
                derived_request([], views=[{"kind": "distribution", "name": "x", "metric": "responder_8h",
                                            "quantiles": [0.5]}]),
                "is not a scalar, time, fraction or count")
        refused("a proportion of a maximum",
                derived_request([], views=[{"kind": "proportion", "name": "x", "metric": "cmax"}]),
                "is not an indicator")
        drop_metrics = {"endpoint": "DROP", "interpolation": "linear_trapezoid",
                        "metrics": [{"id": "m", "kind": "maximum"}]}
        refused("metrics on an event-time endpoint",
                derived_request(["cmax"], derived=[BIO, CP, GRADE, drop_metrics], follow_up_ends_at=[]),
                "is a time-to-event endpoint")
        refused("an endpoint read as visits and as an event time",
                derived_request(["cmax"], derived=[BIO, CP, GRADE, drop_metrics]),
                "is read both as visits")
        refused("follow-up ended by a concentration",
                derived_request(["responder_8h"], derived=[BIO, GRADE], follow_up_ends_at=["CP"]),
                "not an event time")
        refused("a selection by time window",
                derived_request(["cmax"], select={"time": {"on": {"kind": "time"}, "to": 12.0}}),
                "selects subjects by baseline covariates only")
        refused("two views of one name",
                derived_request(["cmax", "cmax"]),
                "is named twice")
        refused("at or above levels declared out of order",
                responder_request(categories={"kind": "levels", "levels": [2, 1, 0]}),
                "declare the levels ascending")
    report = {
        "schema_version": "mantra.validation.vpc-derived/v1",
        "design": {"model": MODEL, "subjects": SUBJECTS, "doses": DOSES, "visits": VISITS, "bio_visits": BIO_VISITS,
                   "lloq": LLOQ, "follow_up": FOLLOW_UP, "dropout_read_at": DROP_READ,
                   "dropouts": sum(r.get("endpoint") == "DROP" and r["kind"] == "observation" for r in doc["records"]),
                   "censored_cp": sum(r.get("endpoint") == "CP" and r["kind"] == "censored_observation"
                                      for r in doc["records"]),
                   "visit_records": sum(r.get("endpoint") in ("CP", "GRADE", "BIO") for r in doc["records"])},
        "simulation": {"replicates": REPLICATES, "seed": SEED, "observed_seed": OBSERVED_SEED},
        "tolerance": TOLERANCE,
        "checks": checks,
        "nca_agreement": nca,
        "calibration": calibrated,
        "refusals": refusals,
    }
    evidence_provenance.stamp(report, root)
    write_json(layer / "reports" / "derived.json", report)
    failures = [f"{c['name']}: {c['mismatch_count']} disagreements, first {c['mismatches'][:3]}"
                for c in checks if c["mismatch_count"]]
    if nca["mismatch_count"]:
        failures.append(f"Cmax by nca-check and by the comparison view: {nca['mismatches'][:3]}")
    if not nca["pooled_median_differs"]:
        failures.append("the counterexample does not separate the per-replicate median from the pooled one")
    failures += [f"refusal `{r['case']}`: {r['message'] or 'not refused'}" for r in refusals
                 if not (r["refused"] and r["phrase_found"])]
    low, high = CALIBRATION_TRUE
    for name, held in (("truth", low <= calibrated["mean_share_outside"]["truth"] <= high),
                       ("control", calibrated["mean_share_outside"]["control"] >= CALIBRATION_CONTROL)):
        if not held:
            failures.append(f"calibration: a mean {calibrated['mean_share_outside'][name]:.3f} of the statistics lie "
                            f"outside the interval under the {name}")
    for c in checks:
        # `derived_comparison` is held to `calibration`: its 13 statistics of one data set move together.
        if c["comparison"] or c["name"] == "derived_comparison":
            continue
        share = c["outside_interval"] / max(c["statistics"], 1)
        if c["control"] and share < 0.25:
            failures.append(f"{c['name']}: only {c['outside_interval']} of {c['statistics']} observed statistics "
                            "outside the interval under the misspecified model")
        if not c["control"] and share > 0.25:
            failures.append(f"{c['name']}: {c['outside_interval']} of {c['statistics']} observed statistics outside "
                            "the interval under the true model")
    print(f"derived-metric VPC evidence: {sum(c['compared'] for c in checks):,} values against the oracle, "
          f"{sum(c['mismatch_count'] for c in checks)} disagreements; {len(refusals)} refusals")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
