#!/usr/bin/env python3
"""Independent reference for the derived-events validation (issue #255).

`python3 validation/scripts/derived_events_oracle.py .` reads every case's report and checks it
against values computed here from closed forms with numpy/scipy (`brentq` on dense grids, `quad`,
`scipy.stats.binom`/`betabinom`, plain Monte Carlo) — no algorithm is shared with the engine —
and against the structural claims the issue makes (refusals by name, the EBE source equals the
explicit vector, bitwise thread invariance, failed and censored outcomes kept). Writes
validation/derived_events/reports/oracle_comparison.json and exits non-zero on any disagreement.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, stats

STUDY = "validation/derived_events"
DOSE, CL, V, KA = 100.0, 4.0, 20.0, 1.2
K = CL / V


# ---- closed-form trajectories ----------------------------------------------------------------

def bateman(t, cl=CL, v=V, ka=KA, dose=DOSE):
    k = cl / v
    t = np.maximum(t, 0.0)
    return dose * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def bateman_area(x, cl=CL, v=V, ka=KA, dose=DOSE):
    k = cl / v
    x = max(x, 0.0)
    return dose * ka / (v * (ka - k)) * ((1 - math.exp(-k * x)) / k - (1 - math.exp(-ka * x)) / ka)


ORAL_DOSES = [0.0, 8.0]


def oral(t):
    return sum(np.where(np.asarray(t) >= d, bateman(np.asarray(t) - d), 0.0) for d in ORAL_DOSES)


def oral_area(a, b):
    return sum(bateman_area(b - d) - bateman_area(a - d) for d in ORAL_DOSES)


IV_DOSES = [0.0, 8.0, 16.0]


def iv(t):
    t = np.asarray(t, dtype=float)
    return sum(np.where(t >= d, DOSE / V * np.exp(-K * (t - d)), 0.0) for d in IV_DOSES)


def oscillator(t):
    return 2.0 * np.sin(0.5 * np.asarray(t))


HOLDS = {
    "greater_than": np.greater,
    "greater_than_or_equal": np.greater_equal,
    "less_than": np.less,
    "less_than_or_equal": np.less_equal,
}


def level_set(f, a, b, comparison, c, jumps=(), n=200001):
    """Intervals of `[a, b]` on which `f comparison c` holds: dense scan, `brentq` at each sign
    change inside a continuous piece, piece edges at `jumps`."""
    edges = [a] + [j for j in jumps if a < j < b] + [b]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        # Evaluate the piece's own continuous function: just inside its ends.
        ts = np.linspace(lo, hi, max(2000, int(n * (hi - lo) / (b - a))))
        inner = ts.copy()
        inner[0] = lo
        inner[-1] = np.nextafter(hi, lo)
        held = HOLDS[comparison](f(inner), c)
        start = lo if held[0] else None
        for i in range(1, len(ts)):
            if held[i] != held[i - 1]:
                g = lambda t: float(f(t)) - c  # noqa: E731
                root = optimize.brentq(g, inner[i - 1], inner[i], xtol=1e-13)
                if held[i]:
                    start = root
                else:
                    out.append((start, root))
                    start = None
        if start is not None:
            out.append((start, hi))
    merged = []
    for interval in out:
        if merged and interval[0] - merged[-1][1] <= 1e-12:
            merged[-1] = (merged[-1][0], interval[1])
        else:
            merged.append(interval)
    return [m for m in merged if m[1] - m[0] > 1e-9]


def crossings(f, a, b, c, jumps=()):
    above = level_set(f, a, b, "greater_than", c, jumps)
    below = level_set(f, a, b, "less_than", c, jumps)
    out = [(s, True) for s, _ in above if any(abs(e - s) < 1e-7 for _, e in below)]
    out += [(s, False) for s, _ in below if any(abs(e - s) < 1e-7 for _, e in above)]
    return sorted(out)


# ---- comparison bookkeeping ------------------------------------------------------------------

ROWS = []


def plain(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def check(case, metric, quantity, mantra, reference, tolerance, note=""):
    mantra, reference = plain(mantra), plain(reference)
    if isinstance(reference, (bool, str, list, dict)) or reference is None:
        agrees = mantra == reference
        difference = None
    else:
        difference = abs(mantra - reference) if mantra is not None else math.inf
        agrees = difference <= tolerance
    ROWS.append({"case": case, "metric": metric, "quantity": quantity, "mantra": mantra,
                 "oracle": reference, "difference": difference, "tolerance": tolerance,
                 "agrees": bool(agrees), "note": note})


def metrics_of(report, realisation=0):
    return {m["id"]: m for m in report["results"][realisation]["metrics"]}


def output(metric):
    return metric.get("output") or {}


def event_time(metric):
    observation = output(metric).get("observation", {})
    return observation.get("state"), observation


# ---- per-oracle checks -------------------------------------------------------------------------

def averages(case, report):
    m = metrics_of(report)
    check(case, "twa", "value", m["twa"]["value"], oral_area(0, 24) / 24, 1e-7)
    for point in output(m["cum_values"])["points"]:
        t = point["time"]
        check(case, "cum_values", f"t={t:g}", point["value"], oral_area(0, t) / t, 1e-7)
    for point in output(m["avg4_values"])["points"]:
        t = point["time"]
        if t < 4.0:
            check(case, "avg4_values", f"t={t:g}", point["status"], "incomplete_window", 0)
        else:
            check(case, "avg4_values", f"t={t:g}", point["value"], oral_area(t - 4, t) / 4, 1e-7)
    for point in output(m["avg4_short_values"])["points"]:
        t = point["time"]
        a = max(t - 4.0, 0.0)
        check(case, "avg4_short_values", f"t={t:g}", point["value"], oral_area(a, t) / (t - a), 1e-7)
        check(case, "avg4_short_values", f"shortened t={t:g}", point.get("shortened", False),
              t < 4.0, 0)
    best = optimize.minimize_scalar(lambda t: -oral_area(t - 4, t) / 4, bounds=(4, 24),
                                    method="bounded", options={"xatol": 1e-10})
    grid = np.linspace(4, 24, 20001)
    best_value = max(-best.fun, max(oral_area(t - 4, t) / 4 for t in grid[::50]))
    check(case, "avg4_max", "value", m["avg4_max"]["value"], best_value, 1e-6)
    check(case, "cum_at_24", "equals twa", m["cum_at_24"]["value"], m["twa"]["value"], 1e-9)


SCHEDULE = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]


def trapezoid_average(times, values, a, b):
    """The linear interpolant's integral over `[a, b]` divided by its length."""
    xs = np.linspace(a, b, 200001)
    return float(np.trapz(np.interp(xs, times, values), xs) / (b - a))


def averages_sampled(case, report):
    m = metrics_of(report)
    values = oral(np.array(SCHEDULE))
    check(case, "twa", "value", m["twa"]["value"],
          float(np.trapz(values, SCHEDULE) / 24.0), 1e-9)
    continuous = oral_area(0, 24) / 24
    check(case, "twa", "differs from continuous", abs(m["twa"]["value"] - continuous) > 1e-3, True, 0,
          "the trapezoid of the schedule is a distinct estimand")
    for point in output(m["avg4_values"])["points"]:
        t = point["time"]
        check(case, "avg4_values", f"t={t:g}", point["value"],
              trapezoid_average(SCHEDULE, values, t - 4, t), 1e-7)
    for point in output(m["cum_values"])["points"]:
        t = point["time"]
        check(case, "cum_values", f"t={t:g}", point["value"],
              trapezoid_average(SCHEDULE, values, 0, t), 1e-7)


def baseline(case, report):
    m = metrics_of(report)
    base = float(oral(4.0))
    pct = lambda t: 100 * (base - float(oral(t))) / base  # noqa: E731
    check(case, "responder_7", "state", output(m["responder_7"])["state"],
          "true" if pct(7.0) >= 50 else "false", 0)
    check(case, "responder_7", "margin", output(m["responder_7"])["margin"], pct(7.0) - 50, 1e-9)
    check(case, "responder_24", "state", output(m["responder_24"])["state"],
          "true" if pct(24.0) >= 50 else "false", 0)
    check(case, "raw_above_50", "state", output(m["raw_above_50"])["state"],
          "true" if float(oral(24.0)) >= 50 else "false", 0,
          "the identity series against 50 answers a different question")
    first = level_set(lambda t: 100 * (base - oral(t)) / base, 4.0, 24.0,
                      "greater_than_or_equal", 50.0, jumps=[8.0])[0][0]
    state, observation = event_time(m["time_to_response"])
    check(case, "time_to_response", "state", state, "exact_event", 0)
    check(case, "time_to_response", "time since baseline", observation["time"], first - 4.0, 1e-7)
    check(case, "pct_change_7", "value", m["pct_change_7"]["value"], pct(7.0), 1e-9)
    check(case, "from_covariate_6", "value", m["from_covariate_6"]["value"],
          100 * (float(oral(6.0)) - 3.0) / 3.0, 1e-9)
    check(case, "missing_covariate", "status", m["missing_covariate"]["status"],
          "reference_missing", 0)
    points = {p["time"]: p["value"] for p in output(m["from_series"])["points"]}
    check(case, "from_series", "t=6 (REF = 2)", points[6.0], float(oral(6.0)) - 2.0, 1e-9)
    check(case, "from_series", "t=14 (REF = 1)", points[14.0], float(oral(14.0)) - 1.0, 1e-9)
    check(case, "from_zero", "status", m["from_zero"]["status"], "reference_zero", 0)


OMEGA = np.array([[0.09, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.16]])


def monte_carlo_oral(n=200000):
    rng = np.random.default_rng(20251101)
    eta = rng.multivariate_normal(np.zeros(3), OMEGA, size=n)
    cl, v, ka = CL * np.exp(eta[:, 0]), V * np.exp(eta[:, 1]), KA * np.exp(eta[:, 2])
    return cl, v, ka


def population(case, report):
    cl, v, ka = monte_carlo_oral()
    p = float(np.mean(bateman(10.0, cl, v, ka) > 0.8))
    times = np.linspace(2.0, 24.0, 4401)
    below = bateman(times[None, :], cl[:, None], v[:, None], ka[:, None]) < 0.8
    first = np.where(below.any(axis=1), times[np.argmax(below, axis=1)] - 2.0, np.inf)
    for summary in report["population_summaries"]:
        n = summary["requested"]
        if summary["metric_id"] == "above_0_8":
            indicator = summary["indicator"]
            se = math.sqrt(p * (1 - p) / n)
            check(case, f"{summary['subject']}: rate", "vs Monte Carlo", indicator["rate"], p,
                  4 * se, f"4 Monte Carlo SE ({n} draws)")
            check(case, f"{summary['subject']}: denominators", "true + false",
                  indicator["true_count"] + indicator["false_count"], n, 0)
        else:
            event = summary["event_time"]
            for row in event["event_probability"]:
                q = float(np.mean(first <= row["time"]))
                se = math.sqrt(max(q * (1 - q), 1e-12) / n)
                check(case, f"{summary['subject']}: P[T <= {row['time']:g}]", "vs Monte Carlo",
                      row["lower"], q, 4 * se + 0.005)
            restricted = np.minimum(first, event["horizon"])
            check(case, f"{summary['subject']}: restricted mean", "vs Monte Carlo",
                  event["restricted_mean"]["lower"], float(np.mean(restricted)),
                  4 * float(np.std(restricted)) / math.sqrt(n) + 0.005)
            check(case, f"{summary['subject']}: non-events kept", "events + censored",
                  sum(event["state_counts"].values()), n, 0)


def typical_indicator(case, report):
    for r, result in enumerate(report["results"]):
        m = metrics_of(report, r)
        check(case, f"{result['subject']}: above_0_8", "state", output(m["above_0_8"])["state"],
              "true" if float(bateman(10.0)) > 0.8 else "false", 0)


def event_continuous(case, report):
    m = metrics_of(report)
    above = level_set(oral, 0.0, 24.0, "greater_than", 2.0, jumps=[8.0])
    state, obs = event_time(m["first"])
    check(case, "first", "time", obs.get("time"), above[0][0], 1e-7)
    later = [s for s, _ in above if s > 6.0][0]
    check(case, "after_6", "time since 6", event_time(m["after_6"])[1].get("time"), later - 6.0, 1e-7)
    check(case, "never", "state", event_time(m["never"])[0], "right_censored", 0)
    check(case, "never", "censored at", event_time(m["never"])[1].get("time"), 24.0, 0)
    check(case, "restricted_never", "value", m["restricted_never"]["value"], 24.0, 0)
    check(case, "prevalent", "state", event_time(m["prevalent"])[0],
          "already_met_at_start" if float(oral(2.0)) > 2.0 else "?", 0)
    check(case, "prevalent_incident", "time", event_time(m["prevalent_incident"])[1].get("time"), 0.0, 0)
    first_long = [s for s, e in above if e - s >= 3.0][0]
    check(case, "sustained_3", "time", event_time(m["sustained_3"])[1].get("time"), first_long, 1e-7)
    long8 = [s for s, e in above if e - s >= 8.0]
    check(case, "sustained_8", "state", event_time(m["sustained_8"])[0],
          "right_censored" if not long8 else "exact_event", 0)
    check(case, "sustained_8", "censored at horizon - 8", event_time(m["sustained_8"])[1].get("time"),
          16.0, 0)


def visit_event(times, values, comparison, c, origin, horizon, detection):
    """The issue #255 visit rule, written out: the first qualifying visit after a non-qualifying
    one, as a visit time, an interval or an interpolated time; right-censored at the last visit."""
    idx = [i for i, t in enumerate(times) if origin <= t <= horizon]
    vs = [(times[i], values[i]) for i in idx]
    held = [bool(HOLDS[comparison](y, c)) for _, y in vs]
    if held[0]:
        return ("already_met_at_start", {})
    for j in range(1, len(vs)):
        if held[j]:
            (t0, y0), (t1, y1) = vs[j - 1], vs[j]
            if detection == "visit_time":
                return ("detected_at_visit", {"time": t1 - origin})
            if detection == "interval":
                return ("interval_censored", {"lower": t0 - origin, "upper": t1 - origin})
            return ("interpolated", {"time": t0 + (t1 - t0) * (c - y0) / (y1 - y0) - origin})
    return ("right_censored", {"time": vs[-1][0] - origin})


def event_sampled(case, report):
    detection = case.split("event_times_sampled_")[1]
    m = metrics_of(report)
    values = list(oral(np.array(SCHEDULE)))
    for metric, comparison, c, origin in [("below_1", "less_than", 1.0, 10.0),
                                          ("above_2", "greater_than", 2.0, 0.0)]:
        state, fields = visit_event(SCHEDULE, values, comparison, c, origin, 24.0, detection)
        got_state, got = event_time(m[metric])
        check(case, metric, "state", got_state, state, 0)
        for key, value in fields.items():
            check(case, metric, key, got.get(key), value, 1e-9)
    if detection == "interval":
        exact = [s for s, _ in level_set(oral, 10.0, 24.0, "less_than", 1.0, jumps=[16.0])][0] - 10.0
        lower, upper = event_time(m["below_1"])[1]["lower"], event_time(m["below_1"])[1]["upper"]
        check(case, "below_1", "the exact time lies in the interval", lower < exact <= upper, True, 0)


def blq(case, report, settled):
    results = report["results"]
    censored = sum(1 for r in results if r["metrics"][0]["certificate"].get("censored_samples", 0) > 0)
    check(case, "realisations with a sample below the LLOQ", "count > 0", censored > 0, True, 0,
          f"{censored} of {len(results)}")
    states = [event_time(r["metrics"][0])[0] for r in results]
    statuses = [r["metrics"][0]["status"] for r in results]
    check(case, "denominator", "every realisation reported", len(results), 400, 0)
    if settled:
        # LLOQ 0.3 <= threshold 0.5: a removed sample is known to qualify, so nothing is unknown.
        check(case, "unknown visit states", "none", all(s == "ok" for s in statuses), True, 0)
        check(case, "event state", "interval-censored", all(s == "interval_censored" for s in states), True, 0)
    else:
        # LLOQ 0.3 > threshold 0.2: a removed sample does not decide `< 0.2`; follow-up for the
        # event ends at the last visit known not to qualify, never at an assumed value.
        times = [event_time(r["metrics"][0])[1].get("time") for r in results]
        early = sum(1 for t in times if t is not None and t < 14.0)
        check(case, "right-censored before the horizon", "count > 0", early > 0, True, 0,
              f"{early} of {len(results)} end follow-up at an earlier known visit")
        check(case, "event state", "right-censored", all(s == "right_censored" for s in states), True, 0)


def oscillator_checks(case, report):
    m = metrics_of(report)
    found = crossings(oscillator, 0.0, 40.0, 1.0)
    check(case, "count_1", "count", output(m["count_1"])["count"], len(found), 0)
    check(case, "rising_1", "count", output(m["rising_1"])["count"], sum(1 for _, r in found if r), 0)
    check(case, "third_1", "time", m["third_1"]["time"], found[2][0], 1e-8)
    check(case, "last_1", "time", m["last_1"]["time"], found[-1][0], 1e-8)
    check(case, "touch_2", "count", output(m["touch_2"])["count"], 0, 0,
          "tangential at the amplitude: never a crossing")
    check(case, "touch_2", "tangential contacts > 0",
          m["touch_2"]["certificate"]["detection"]["tangential_contacts"] > 0, True, 0)
    check(case, "episodes_touch", "count", output(m["episodes_touch"])["count"], 0, 0)
    intervals = level_set(oscillator, 0.0, 40.0, "greater_than", 1.0)
    episodes = output(m["episodes_1"])["episodes"]
    check(case, "episodes_1", "count", len(episodes), len(intervals), 0)
    for e, (s, t) in zip(episodes, intervals):
        check(case, "episodes_1", f"episode at {s:.3f}", e["start"], s, 1e-8)
        check(case, "episodes_1", f"episode end {t:.3f}", e["end"], t, 1e-8)
    counted, last = 0, None
    for s, _ in intervals:
        if last is None or s - last >= 13.0:
            counted, last = counted + 1, s
    check(case, "episodes_refractory", "count", output(m["episodes_refractory"])["count"], counted, 0)
    excess = sum(integrate.quad(lambda t: float(oscillator(t)) - 1.0, s, e, epsabs=1e-12)[0]
                 for s, e in intervals)
    deficit = sum(integrate.quad(lambda t: 1.0 - float(oscillator(t)), s, e, epsabs=1e-12)[0]
                  for s, e in level_set(oscillator, 0.0, 40.0, "less_than", 1.0))
    check(case, "excess_1", "value", m["excess_1"]["value"], excess, 1e-6)
    check(case, "deficit_1", "value", m["deficit_1"]["value"], deficit, 1e-6)
    check(case, "fraction_1", "value", m["fraction_1"]["value"],
          sum(e - s for s, e in intervals) / 40.0, 1e-8)
    check(case, "slope_0", "value", m["slope_0"]["value"], 1.0, 1e-8)
    check(case, "max_rate", "value", m["max_rate"]["value"], 1.0, 1e-6)


def iv_checks(case, report):
    m = metrics_of(report)
    found = crossings(iv, 0.0, 24.0, 3.0, jumps=IV_DOSES)
    check(case, "count_3", "count", output(m["count_3"])["count"], len(found), 0,
          "rising crossings are jumps at the doses")
    check(case, "rising_3", "count", output(m["rising_3"])["count"], sum(1 for _, r in found if r), 0)
    intervals = level_set(iv, 0.0, 24.0, "greater_than", 3.0, jumps=IV_DOSES)
    episodes = output(m["episodes_3"])["episodes"]
    check(case, "episodes_3", "count listed", len(episodes), len(intervals), 0)
    check(case, "episodes_3", "first is prevalent, not counted",
          episodes[0]["prevalent"] and not episodes[0]["counted"], True, 0)
    excess = sum(integrate.quad(lambda t: float(iv(t)) - 3.0, s, e, epsabs=1e-12)[0]
                 for s, e in intervals)
    check(case, "excess_3", "value", m["excess_3"]["value"], excess, 1e-6)


def noisy_visits(case, report):
    times = np.arange(0, 41)
    clean = oscillator(times) > 1.0
    true_count = int(clean[0]) + int(np.sum(clean[1:] & ~clean[:-1]))
    raw, held, dwelt = [], [], []
    for result in report["results"]:
        m = {x["id"]: output(x)["count"] for x in result["metrics"]}
        raw.append(m["raw"])
        held.append(m["hysteresis"])
        dwelt.append(m["hysteresis_dwell"])
    raw, held, dwelt = map(np.array, (raw, held, dwelt))
    check(case, "hysteresis <= raw", "every realisation", bool(np.all(held <= raw)), True, 0)
    check(case, "dwell <= hysteresis", "every realisation", bool(np.all(dwelt <= held)), True, 0)
    check(case, "noise inflates the raw count", "mean raw > noise-free",
          float(raw.mean()) > true_count, True, 0, f"noise-free visit count {true_count}")
    check(case, "hysteresis is closer to the noise-free count", "",
          abs(held.mean() - true_count) < abs(raw.mean() - true_count), True, 0)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def tail(name, t, comparison, k):
    c = float(oral(t))
    law = stats.binom(10, expit(c)) if name == "binomial" else stats.betabinom(10, math.exp(c), 2.0)
    return {"greater_than_or_equal": law.sf(k - 1), "greater_than": law.sf(k),
            "less_than": law.cdf(k - 1), "less_than_or_equal": law.cdf(k)}[comparison]


def exact_tail(case, report, name):
    m = metrics_of(report)
    for metric in m.values():
        parts = metric["id"].split("_")
        t = float(parts[-1])
        k = int(parts[-3])
        comparison = "_".join(parts[1:-3])
        check(case, metric["id"], "P", metric["value"], float(tail(name, t, comparison, k)), 1e-9)
        check(case, metric["id"], "basis", output(metric).get("basis"), "exact_conditional_tail", 0)


def monte_carlo_tail(case, report, name):
    for summary in report["population_summaries"]:
        t, comparison, k = {"ge7_at_6": (6.0, "greater_than_or_equal", 7),
                            "le3_at_12": (12.0, "less_than_or_equal", 3)}[summary["metric_id"]]
        p = float(tail(name, t, comparison, k))
        n = summary["requested"]
        se = math.sqrt(p * (1 - p) / n)
        check(case, summary["metric_id"], "Monte Carlo rate vs exact", summary["indicator"]["rate"],
              p, 4 * se + 1.0 / n, f"4 SE of {n} simulated observations")


def refusal(case, report, expect):
    check(case, "refused", "exit status != 0", report["refused"], True, 0)
    check(case, "refused", "by name", expect in report["message"], True, 0, report["message"][:160])


def ebe(root, case, report):
    explicit = json.loads((root / STUDY / "reports/ebe_explicit.json").read_text())
    evaluation = json.loads((root / STUDY / "reports/ebe_evaluation.json").read_text())
    eta = next(s["eta"] for s in evaluation["subjects"] if s["subject"] == "subject-2")
    twin = next(r for r in explicit["results"] if r["subject"] == "subject-2")
    check(case, "subjects evaluated", "the named one only", [r["subject"] for r in report["results"]],
          ["subject-2"], 0)
    check(case, "metrics", "identical to the explicit vector",
          report["results"][0]["metrics"] == twin["metrics"], True, 0)
    provenance = report["provenance"]["individual_effects"]
    check(case, "provenance eta", "the evaluation's mode", provenance["eta"] == eta, True, 0)
    check(case, "provenance labels", "", provenance["eta_labels"], ["ETA_CL", "ETA_V", "ETA_KA"], 0)
    check(case, "provenance hash", "the model's", provenance["artifact_model_hash"],
          report["model_hash"], 0)


def threads(root, case, report):
    again = json.loads((root / STUDY / f"reports/{case}_threads4.json").read_text())
    check(case, "results at 1 and 4 threads", "bitwise equal", report["results"] == again["results"],
          True, 0)
    check(case, "summaries at 1 and 4 threads", "bitwise equal",
          report["population_summaries"] == again["population_summaries"], True, 0)


def decision_gradient(root, reports):
    at, up, down = (reports[f"decision_gradient_{label}"] for label in ["at", "up", "down"])
    step = 0.05
    value = lambda r, i: next(c for c in r["criteria"] if c["id"] == i)  # noqa: E731
    for identifier in ["excess", "probability", "restricted"]:
        criterion = value(at, identifier)
        fd = (value(up, identifier)["value"] - value(down, identifier)["value"]) / (2 * step)
        check("decision_gradient", identifier, "status", criterion["status"], "differentiable", 0)
        check("decision_gradient", identifier, "gradient vs central difference",
              criterion["gradient"][0], fd, 2e-3 * max(1.0, abs(fd)))
    for identifier in ["responders", "crossings", "event_by_6", "restricted_mean"]:
        criterion = value(at, identifier)
        check("decision_gradient", identifier, "status", criterion["status"], "non_differentiable", 0,
              criterion.get("reason", "")[:120])


WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]


def decision_enumerate(case, report):
    def conc(wt, dose, t):
        return bateman(t, 4.0 * (wt / 70.0) ** 0.75, 20.0 * wt / 70.0, 1.2, dose)

    for candidate in report["candidates"]:
        dose = candidate["assignment"]["d"][0]
        values = {c["id"]: c["value"] for c in candidate["criteria"]}
        fs = [lambda t, w=w: conc(w, dose, t) for w in WTS]
        responders = np.mean([float(f(6.0)) >= 2.0 for f in fs])
        check(case, f"d={dose:g} responders", "rate", values["responders"], float(responders), 1e-12)
        excess = np.mean([sum(integrate.quad(lambda t: float(f(t)) - 3.0, s, e, epsabs=1e-12)[0]
                              for s, e in level_set(f, 0.0, 12.0, "greater_than", 3.0))
                          for f in fs])
        check(case, f"d={dose:g} excess", "mean", values["excess_cap"], float(excess), 1e-5)
        counts = [len(crossings(f, 0.0, 12.0, 3.0)) for f in fs]
        check(case, f"d={dose:g} crossings", "mean count", values["crossings"], float(np.mean(counts)), 1e-12)
        times = []
        for f in fs:
            if float(f(2.0)) < 2.0:
                times.append(0.0)
                continue
            below = level_set(f, 2.0, 12.0, "less_than", 2.0)
            times.append(below[0][0] - 2.0 if below else math.inf)
        check(case, f"d={dose:g} P[T <= 4]", "", values["event_by_6"],
              float(np.mean([t <= 4.0 for t in times])), 1e-12)
        check(case, f"d={dose:g} restricted mean", "", values["restricted_mean"],
              float(np.mean([min(t, 10.0) for t in times])), 1e-6)
    feasible = [c for c in report["candidates"]
                if next(x for x in c["criteria"] if x["id"] == "excess_cap")["value"] <= 30.0]
    best = max(feasible, key=lambda c: next(x for x in c["criteria"] if x["id"] == "responders")["value"])
    selected = report["selection"]["selected"]
    check(case, "selected", "the feasible maximiser", report["candidates"][selected]["assignment"],
          best["assignment"], 0)


def main(root):
    root = Path(root)
    manifest = json.loads((root / STUDY / "fixtures/cases.json").read_text())
    reports = {c["id"]: json.loads((root / c["report_path"]).read_text()) for c in manifest["cases"]}
    for case in manifest["cases"]:
        identifier, oracle, report = case["id"], case["oracle"], reports[case["id"]]
        if oracle == "averages":
            averages(identifier, report)
        elif oracle == "averages_sampled":
            averages_sampled(identifier, report)
        elif oracle == "baseline":
            baseline(identifier, report)
        elif oracle == "population":
            population(identifier, report)
        elif oracle == "typical_indicator":
            typical_indicator(identifier, report)
        elif oracle == "event_continuous":
            event_continuous(identifier, report)
        elif oracle == "event_sampled":
            event_sampled(identifier, report)
        elif oracle.startswith("blq_"):
            blq(identifier, report, oracle == "blq_settled")
        elif oracle == "oscillator":
            oscillator_checks(identifier, report)
        elif oracle == "iv":
            iv_checks(identifier, report)
        elif oracle == "noisy_visits":
            noisy_visits(identifier, report)
        elif oracle.startswith("tail_"):
            exact_tail(identifier, report, oracle[len("tail_"):])
        elif oracle.startswith("monte_carlo_"):
            monte_carlo_tail(identifier, report, oracle[len("monte_carlo_"):])
        elif oracle == "refusal":
            refusal(identifier, report, case["expect_error"])
        elif oracle == "ebe":
            ebe(root, identifier, report)
        elif oracle == "threads":
            threads(root, identifier, report)
        elif oracle == "decision_enumerate":
            decision_enumerate(identifier, report)
    decision_gradient(root, reports)
    groups = {c["id"]: c["group"] for c in manifest["cases"]}
    groups["decision_gradient"] = "decision"
    for row in ROWS:
        row["group"] = groups[row["case"]]
    out = root / STUDY / "reports/oracle_comparison.json"
    out.write_bytes((json.dumps({"rows": ROWS}, indent=2) + "\n").encode())
    failed = [r for r in ROWS if not r["agrees"]]
    print(f"derived-events oracle: {len(ROWS) - len(failed)}/{len(ROWS)} agree")
    for row in failed:
        print("  DISAGREES", row)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
