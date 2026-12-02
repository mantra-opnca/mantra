#!/usr/bin/env python3
"""The evidence of validation/model_events (issue #194): model-triggered events against independent
closed forms.

`crates/mantra-engine/examples/model_events_evidence.rs` writes what the engine computes
(`reports/engine.json`): predictions and their `eta` derivatives on the observation grid, each
fixed-time scenario beside its explicit event table, and the refusal messages. This script computes
every expected value itself, with no MANTRA code: the closed forms of the page's systems,
differentiated to second order in `eta` by a truncated Taylor series in two variables (`Jet`). It
writes the comparison (`reports/agreement.json`), the figure and the README's generated blocks.

`--check` writes nothing: it fails if the README is not what the reports render to, or if a report
breaks a tolerance the README states.

Usage: model_events_evidence.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_platform  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/model_events")
ENGINE = LAYER / "reports" / "engine.json"
AGREEMENT = LAYER / "reports" / "agreement.json"
FIGURE = LAYER / "assets" / "model_events_timing.svg"

# Tolerances, relative to the largest |quantity| on the grid (the README states them).
TOLERANCE = {"value": 2e-6, "d1": 5e-5, "d2": 5e-4}

K0, TRES0, C0 = 0.3, 6.0, 1.0
DOSE0, RESCUE = 10.0, 5.0


class Jet:
    """A value with its gradient and Hessian in two variables (`eta_K`, `eta_T`)."""

    def __init__(self, value, grad=(0.0, 0.0), hess=((0.0, 0.0), (0.0, 0.0))):
        self.v = value
        self.g = list(grad)
        self.h = [list(row) for row in hess]

    @staticmethod
    def variable(value, index):
        grad = [0.0, 0.0]
        grad[index] = 1.0
        return Jet(value, grad)

    def _lift(self, other):
        return other if isinstance(other, Jet) else Jet(float(other))

    def __add__(self, other):
        o = self._lift(other)
        return Jet(self.v + o.v, [a + b for a, b in zip(self.g, o.g)],
                   [[self.h[i][j] + o.h[i][j] for j in range(2)] for i in range(2)])

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, [-a for a in self.g], [[-x for x in row] for row in self.h])

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) + (-self)

    def __mul__(self, other):
        o = self._lift(other)
        return Jet(self.v * o.v,
                   [self.g[i] * o.v + self.v * o.g[i] for i in range(2)],
                   [[self.h[i][j] * o.v + self.g[i] * o.g[j] + self.g[j] * o.g[i] + self.v * o.h[i][j]
                     for j in range(2)] for i in range(2)])

    __rmul__ = __mul__

    def exp(self):
        e = math.exp(self.v)
        return Jet(e, [e * a for a in self.g],
                   [[e * (self.h[i][j] + self.g[i] * self.g[j]) for j in range(2)] for i in range(2)])

    def ln(self):
        v = self.v
        return Jet(math.log(v), [a / v for a in self.g],
                   [[self.h[i][j] / v - self.g[i] * self.g[j] / (v * v) for j in range(2)]
                    for i in range(2)])


def parameters(eta, c=C0):
    ek, et = Jet.variable(eta[0], 0), Jet.variable(eta[1], 1)
    return K0 * ek.exp(), TRES0 * et.exp(), c


def rescue_closed_form(t, eta):
    """`dA/dt = -k A`, 10 at 0, 5 at `tau`: `A = 10 e^{-kt} + H(t - tau) 5 e^{-k(t - tau)}`."""
    k, tau, _ = parameters(eta)
    value = DOSE0 * (-k * t).exp()
    if t >= tau.v:
        value = value + RESCUE * (-k * (Jet(t) - tau)).exp()
    return value


def reached_closed_form(t, eta):
    """`dA/dt = -k (1 + C H(t - tau)) A`: the elimination rate doubles at the rescue dose."""
    k, tau, c = parameters(eta)
    if t < tau.v:
        return DOSE0 * (-k * t).exp()
    before = DOSE0 * (-k * tau).exp() + RESCUE
    return before * (-(k * (1.0 + c)) * (Jet(t) - tau)).exp()


LAG0, WINDOW_START, LEVEL_ABOVE = 0.5, 3.0, 5.5


def lagged_trigger_closed_form(t, eta):
    """Every dose lagged by `L = 0.5 e^{ETA_T}`; a rescue of 5 two hours after each administration:
    `A = H(t - L) 10 e^{-k(t - L)} + H(t - L - 2) 5 e^{-k(t - L - 2)}`."""
    k, _, _ = parameters(eta)
    lag = LAG0 * Jet.variable(eta[1], 1).exp()
    value = Jet(0.0)
    if t >= lag.v:
        value = value + DOSE0 * (-k * (Jet(t) - lag)).exp()
    if t >= lag.v + 2.0:
        value = value + RESCUE * (-k * (Jet(t) - lag - 2.0)).exp()
    return value


def processed_on_jump_closed_form(metric, eta):
    """The window `[3, 24]` of the rescue course: the rescue at `tau` lifts `A` from
    `10 e^{-k tau}` to `A+ = 10 e^{-k tau} + 5`, the window's maximum (its time measured from the
    window's start), and `A` stays above 5.5 mg for `ln(A+ / 5.5) / k`."""
    k, tau, _ = parameters(eta)
    after = DOSE0 * (-k * tau).exp() + RESCUE
    inverse_k = (1.0 / K0) * (-Jet.variable(eta[0], 0)).exp()
    return {
        "CMAX": after,
        "TMAX": tau - WINDOW_START,
        "TABOVE": (after * (1.0 / LEVEL_ABOVE)).ln() * inverse_k,
    }[metric]


MONITOR_K0, MONITOR_DOSE, MONITOR_STEP, MONITOR_LIMIT = 0.05, 10.0, 0.25, 10.0
MONITOR_DOSES = [12.0 * i for i in range(12)]
MONITOR_VISITS = [24.0 * i for i in range(1, 6)]


def monitored_closed_form(times, eta):
    """The monitored regimen of issue #326, written from its protocol: at each visit (before a dose
    at its time) a hold from the previous visit is lifted and the dose stepped down, then the next
    doses are held where the amount is above the limit. Returns the amount at each of `times` as a
    jet, and each visit's `(time, amount, hold, count)`."""
    k = MONITOR_K0 * Jet.variable(eta[0], 0).exp()
    given = []
    hold, count = 0.0, 0.0
    visits = []
    instants = sorted([(t, 0) for t in MONITOR_VISITS] + [(t, 1) for t in MONITOR_DOSES])

    def amount(t):
        value = Jet(0.0)
        for at, a in given:
            if at <= t:
                value = value + a * (-k * (t - at)).exp()
        return value

    for t, kind in instants:
        if kind == 0:
            a = amount(t).v
            if hold == 1.0:
                hold, count = 0.0, count + 1.0
            if hold == 0.0 and a > MONITOR_LIMIT:
                hold = 1.0
            visits.append((t, a, hold, count))
        else:
            given.append((t, MONITOR_DOSE * (1.0 - MONITOR_STEP * count) * (1.0 - hold)))
    return [amount(t) for t in times], visits


def top_up_closed_form(t, eta):
    """`5 + A/2` at `tau`, from the state just before it: `A = 10 e^{-kt} + H(t - tau) (5 + 5
    e^{-k tau}) e^{-k (t - tau)}`."""
    k, tau, _ = parameters(eta)
    value = DOSE0 * (-k * t).exp()
    if t >= tau.v:
        given = 5.0 + 0.5 * DOSE0 * (-k * tau).exp()
        value = value + given * (-k * (Jet(t) - tau)).exp()
    return value


def threshold_falling_amount(t, eta_k):
    """`dA/dt = -k A`, 100 at 0 and a 60 mg dose each time `A` falls to 20."""
    k = K0 * math.exp(eta_k)
    first = math.log(100.0 / 20.0) / k
    if t < first:
        return 100.0 * math.exp(-k * t)
    period = math.log(80.0 / 20.0) / k
    n = math.floor((t - first) / period)
    return 80.0 * math.exp(-k * (t - first - n * period))


def bateman(t, ka, ke, dose=100.0):
    return dose * ka / (ka - ke) * (math.exp(-ke * t) - math.exp(-ka * t))


def root(f, below, above):
    """The root of `f` between `below` (`f < 0`) and `above` (`f >= 0`), by bisection."""
    for _ in range(400):
        middle = 0.5 * (below + above)
        if middle in (below, above):
            break
        if f(middle) < 0.0:
            below = middle
        else:
            above = middle
    return 0.5 * (below + above)


def detection_closed_form(eta):
    """Issue #326's in-solve cases, in closed form: the rising and falling crossings of a level just
    below the depot-central course's peak, and the falling crossings of 25 mg with 6.3 mg given into
    the central compartment at 6 h."""
    ka, ke = 1.2, K0 * math.exp(eta[0])
    peak_time = math.log(ka / ke) / (ka - ke)
    level = bateman(peak_time, ka, ke) * (1.0 - 1e-5)
    close = [root(lambda t: bateman(t, ka, ke) - level, 0.0, peak_time),
             root(lambda t: level - bateman(t, ka, ke), peak_time, 20.0)]

    def lifted(t):
        return bateman(t, ka, ke) + (6.3 * math.exp(-ke * (t - 6.0)) if t >= 6.0 else 0.0)

    jump = [root(lambda t: 25.0 - lifted(t), peak_time, 5.9),
            root(lambda t: 25.0 - lifted(t), 6.0, 7.0)]
    return {"close_pair": (close, lambda t: bateman(t, ka, ke) - level, level),
            "after_jump": (jump, lambda t: lifted(t) - 25.0, 25.0)}


def threshold_rising_amount(t, eta_k):
    """The central amount of a depot-central course (100 mg into the depot, `ka = 1.2`, `ke = 0.3
    exp(eta_k)`) with 10 mg given into the central compartment each time it rises through 20."""
    ka, ke = 1.2, K0 * math.exp(eta_k)

    def central(x):
        return 100.0 * ka / (ka - ke) * (math.exp(-ke * x) - math.exp(-ka * x))

    lo, hi = 0.0, math.log(ka / ke) / (ka - ke)
    for _ in range(200):
        middle = 0.5 * (lo + hi)
        if central(middle) < 20.0:
            lo = middle
        else:
            hi = middle
    crossing = 0.5 * (lo + hi)
    value = central(t)
    if t >= crossing:
        value += 10.0 * math.exp(-ke * (t - crossing))
    return value


def central_differences(f, x, h=1e-3):
    """First and second derivatives by Richardson-extrapolated central differences."""
    def d1(step):
        return (f(x + step) - f(x - step)) / (2.0 * step)

    def d2(step):
        return (f(x + step) - 2.0 * f(x) + f(x - step)) / (step * step)

    first = (4.0 * d1(h / 2.0) - d1(h)) / 3.0
    second = (4.0 * d2(h / 2.0) - d2(h)) / 3.0
    return first, second


def threshold_firings(k, delay, hysteresis, horizon=20.0):
    """The rescue events of a falling threshold of 20 answered by 60 mg after `delay`: the crossing
    is `t_last + ln(S / 20) / k`, the amount at the rescue is `20 exp(-k delay) + 60`, and a rule
    that has fired rearms only if that is at least `20 + hysteresis` (a decay never rises again)."""
    events, at, amount = [], 0.0, 100.0
    while amount > 20.0:
        crossing = at + math.log(amount / 20.0) / k
        if crossing > horizon:
            break
        if crossing + delay <= horizon:
            events.append(crossing + delay)
        rescued = 20.0 * math.exp(-k * delay) + 60.0
        if rescued < 20.0 + hysteresis:
            break
        at, amount = crossing + delay, rescued
    return events


def piecewise_amount(t, rate_at, doses, edges):
    """`dA/dt = -r(t) A` with the rate constant between `edges`, doses `(time, amount)`: stepped
    segment by segment in closed form."""
    points = sorted({0.0, *edges, t, *(d for d, _ in doses if d <= t)})
    amount, clock = 0.0, 0.0
    for left, right in zip(points, points[1:]):
        amount += sum(a for d, a in doses if d == left)
        amount *= math.exp(-rate_at(0.5 * (left + right)) * (right - left))
        clock = right
        if right >= t:
            break
    return amount


def mtime_amount(t, eta_k):
    """The elimination rate doubles at 14.12 h: no dose, no observation there."""
    k = K0 * math.exp(eta_k)
    return piecewise_amount(
        t, lambda x: k * (1.0 + C0) if x > 14.12 else k, [(0.0, 10.0)], [14.12])


def time_plus_amount(t, eta_k):
    """The rate doubles 8.2 h after each dose and returns to `k` at the next dose."""
    k = K0 * math.exp(eta_k)

    def rate(x):
        since = x - (12.0 if x > 12.0 else 0.0)
        return k * (1.0 + C0) if since > 8.2 else k

    return piecewise_amount(t, rate, [(0.0, 10.0), (12.0, 10.0)], [8.2, 12.0, 20.2])


def decay(k, doses, t):
    """A sum of decaying doses `(time, amount)` that have occurred by `t`."""
    return sum(a * math.exp(-k * (t - td)) for td, a in doses if td <= t)


def compare_jets(engine_block, closed_form, eta):
    times = engine_block["time"]
    out = {"time": times, "value": [], "d1": [], "d2": []}
    errors = {"value": 0.0, "d1": 0.0, "d2": 0.0}
    scale = {"value": 0.0, "d1": 1e-300, "d2": 1e-300}
    for index, t in enumerate(times):
        expected = closed_form(t, eta)
        got = {
            "value": engine_block["value"][index],
            "d1": engine_block["gradient"][index][1],
            "d2": engine_block["hessian"][index][1][1],
        }
        want = {"value": expected.v, "d1": expected.g[1], "d2": expected.h[1][1]}
        for key in errors:
            scale[key] = max(scale[key], abs(want[key]))
            errors[key] = max(errors[key], abs(got[key] - want[key]))
        for key in ("value", "d1", "d2"):
            out[key].append([got[key], want[key]])
    out["max_abs_error"] = errors
    out["scale"] = scale
    out["relative_error"] = {key: errors[key] / scale[key] for key in errors}
    # The eta_K direction, too: a closed form's derivative in the rate.
    ek = max(abs(engine_block["gradient"][i][0] - closed_form(t, eta).g[0])
             for i, t in enumerate(times))
    out["d1_eta_k_max_abs_error"] = ek
    return out


def compare(engine):
    eta = engine["eta"]
    agreement = {}
    agreement["timing"] = compare_jets(engine["timing"], rescue_closed_form, eta)
    agreement["reached"] = compare_jets(engine["reached"], reached_closed_form, eta)

    for name, key, closed in (("threshold_falling", "threshold_falling", threshold_falling_amount),
                              ("threshold_rising", "threshold_rising", threshold_rising_amount)):
        block = engine[key]
        errors = {"value": 0.0, "d1": 0.0, "d2": 0.0}
        scale = {"value": 0.0, "d1": 1e-300, "d2": 1e-300}
        for index, t in enumerate(block["time"]):
            first, second = central_differences(lambda x: closed(t, x), eta[0])
            want = {"value": closed(t, eta[0]), "d1": first, "d2": second}
            got = {"value": block["value"][index], "d1": block["gradient"][index][0],
                   "d2": block["hessian"][index][0][0]}
            for field in errors:
                scale[field] = max(scale[field], abs(want[field]))
                errors[field] = max(errors[field], abs(got[field] - want[field]))
        agreement[name] = {"max_abs_error": errors, "scale": scale,
                           "relative_error": {f: errors[f] / scale[f] for f in errors}}
    for name, closed in (("mtime", mtime_amount), ("time_plus", time_plus_amount)):
        block = engine["timelines"][name]
        errors = {"value": 0.0, "d1": 0.0}
        scale = {"value": 0.0, "d1": 1e-300}
        for index, t in enumerate(block["time"]):
            first, _ = central_differences(lambda x: closed(t, x), eta[0])
            want = {"value": closed(t, eta[0]), "d1": first}
            got = {"value": block["value"][index], "d1": block["gradient"][index][0]}
            for field in errors:
                scale[field] = max(scale[field], abs(want[field]))
                errors[field] = max(errors[field], abs(got[field] - want[field]))
        agreement[name] = {"relative_error": {f: errors[f] / scale[f] for f in errors}}
    cohort = engine["timelines"]["cohort"]
    k_c = parameters(eta)[0].v
    doses = [(0.0, 100.0)] + [(48.0 + 24.0 * i, 75.0) for i in range(4)]
    closed = [decay(k_c, doses, t) for t in cohort["time"]]
    agreement["cohort"] = {
        "bitwise_equal": cohort["generated"] == cohort["explicit"],
        # Relative to the largest amount on the grid: the solver's absolute tolerance bounds what it
        # says of a tail of 1e-5.
        "max_relative_error_to_closed_form": max(
            abs(a - b) for a, b in zip(cohort["generated"], closed)) / max(closed),
    }
    located = []
    k_value = parameters(eta)[0].v
    for case in engine["threshold_located"]:
        want = threshold_firings(k_value, case["delay"], case["hysteresis"])
        got = case["times"]
        located.append({
            "delay": case["delay"], "hysteresis": case["hysteresis"],
            "engine": got, "closed_form": want,
            "same_count": len(got) == len(want),
            "max_abs_error": max((abs(a - b) for a, b in zip(got, want)), default=0.0),
        })
    agreement["threshold_located"] = located
    beside = engine["beside_dose_values"]
    agreement["lagged_trigger"] = compare_jets(beside["lagged_trigger"],
                                               lagged_trigger_closed_form, eta)
    block = beside["processed_on_jump"]
    rows = []
    for index, metric in enumerate(block["metric"]):
        want = processed_on_jump_closed_form(metric, eta)
        got = {"value": block["value"][index], "d1": block["gradient"][index][1],
               "d2": block["hessian"][index][1][1], "d1_k": block["gradient"][index][0]}
        expected = {"value": want.v, "d1": want.g[1], "d2": want.h[1][1], "d1_k": want.g[0]}
        rows.append({"metric": metric, "engine": got, "closed_form": expected,
                     "relative_error": {key: abs(got[key] - expected[key])
                                        / max(abs(expected[key]), 1.0) for key in got}})
    agreement["processed_on_jump"] = rows
    memory = engine["memory"]
    agreement["top_up"] = compare_jets(memory["top_up"], top_up_closed_form, eta)
    block = memory["monitored"]
    jets, visits = monitored_closed_form(block["time"], eta)
    errors = {"value": 0.0, "d1": 0.0, "d2": 0.0}
    scale = {"value": 0.0, "d1": 1e-300, "d2": 1e-300}
    for index, jet in enumerate(jets):
        got = {"value": block["value"][index], "d1": block["gradient"][index][0],
               "d2": block["hessian"][index][0][0]}
        want = {"value": jet.v, "d1": jet.g[0], "d2": jet.h[0][0]}
        for key in errors:
            scale[key] = max(scale[key], abs(want[key]))
            errors[key] = max(errors[key], abs(got[key] - want[key]))
    decisions = []
    previous_hold = 0.0
    for time, amount, hold, count in visits:
        traced = {g["rule"]: g for g in block["guards"] if g["time"] == time}
        margin = abs(amount - MONITOR_LIMIT) / max(abs(amount), MONITOR_LIMIT, 1.0)
        decisions.append({
            "time": time, "amount": amount, "hold": hold, "count": count,
            "resume_agrees": traced["resume"]["outcome"] == (previous_hold == 1.0),
            # The hold rule reads the register after the resume rule's set at the same visit, so
            # it fired exactly where the visit ends held.
            "hold_agrees": traced["hold"]["outcome"] == (hold == 1.0),
            "margin": traced["hold"]["margin"],
            "margin_error": abs(traced["hold"]["margin"] - margin),
        })
        previous_hold = hold
    agreement["monitored"] = {
        "relative_error": {key: errors[key] / scale[key] for key in errors},
        "visits": decisions,
        "sets": block["sets"],
    }
    detection = {}
    for name, (exact, residual, level) in detection_closed_form(eta).items():
        got = engine["threshold_detection"][name]["located"].get("times", [])
        detection[name] = {
            "engine": got, "closed_form": exact, "same_count": len(got) == len(exact),
            "max_abs_error": max((abs(a - b) for a, b in zip(got, exact)), default=0.0),
            # The closed-form amount at each located time, against the level: where the slope is
            # small (near the peak) the time is ill conditioned and this is what the solve bounds.
            "max_relative_residual": max((abs(residual(t)) / level for t in got), default=0.0),
        }
    detection["at_rounding"] = {
        "refused": engine["threshold_detection"]["at_rounding"]["located"].get("refused", "")}
    agreement["threshold_detection"] = detection

    k, _, _ = parameters(eta)
    twins = []
    for twin in engine["twins"]:
        got, explicit = twin["generated"], twin["explicit"]
        extras = {
            "chain": [(2.5, 5.0), (6.5, 2.0)],
            "each_dose": [(9.0, 4.0), (2.5, 1.0), (11.5, 1.0)],
            "series": [(2.5, 1.0), (6.5, 1.0), (10.5, 1.0)],
        }[twin["id"]]
        closed = [decay(k.v, [(0.0, DOSE0)] + extras, t) for t in observation_times(engine)]
        twins.append({
            "id": twin["id"],
            "description": twin["description"],
            "bitwise_equal": got == explicit,
            "max_relative_error_to_closed_form": max(
                abs(a - b) / abs(b) for a, b in zip(got, closed)),
        })
    agreement["twins"] = twins

    priorities = {}
    for name, block in engine["priorities"].items():
        kk = k.v
        closed = []
        for t, value in zip(block["time"], block["value"]):
            if t < 7.5:
                want = DOSE0 * math.exp(-kk * t)
            elif name == "reset_first":
                want = 20.0 * math.exp(-kk * (t - 7.5))
            else:
                want = 0.0
            closed.append(abs(value - want))
        priorities[name] = {"max_abs_error": max(closed)}
    agreement["priorities"] = priorities

    horizon = engine["beyond_horizon"]
    agreement["beyond_horizon"] = {
        "emitted": horizon["emitted"],
        "applied": horizon["applied"],
        "beyond_horizon": horizon["beyond_horizon"],
        "values_bitwise_equal_without_the_rule": horizon["values"] == horizon["without_rule"],
    }
    agreement["refusals"] = engine["refusals"]
    return agreement


def observation_times(engine):
    return engine["timing"]["time"]


def verify(engine, agreement):
    for name in ("timing", "reached"):
        for key, bound in TOLERANCE.items():
            error = agreement[name]["relative_error"][key]
            if error > bound:
                raise SystemExit(f"{name}: {key} relative error {error:.3e} breaks {bound:g}")
        if agreement[name]["d1_eta_k_max_abs_error"] > 5e-5 * max(1.0, agreement[name]["scale"]["value"]):
            raise SystemExit(f"{name}: the eta_K derivative disagrees with the closed form")
    for name in ("threshold_falling", "threshold_rising"):
        for key, bound in (("value", 1e-5), ("d1", 1e-3), ("d2", 5e-3)):
            error = agreement[name]["relative_error"][key]
            if error > bound:
                raise SystemExit(f"{name}: {key} relative error {error:.3e} breaks {bound:g}")
    for name in ("mtime", "time_plus"):
        for key, bound in (("value", 2e-6), ("d1", 1e-3)):
            if agreement[name]["relative_error"][key] > bound:
                raise SystemExit(f"{name}: {key} breaks {bound:g}")
    cohort = agreement["cohort"]
    if not cohort["bitwise_equal"] or cohort["max_relative_error_to_closed_form"] > 2e-6:
        raise SystemExit("the retimed dose series disagrees with its explicit table or closed form")
    for case in agreement["threshold_located"]:
        if not case["same_count"] or case["max_abs_error"] > 1e-7:
            raise SystemExit(f"threshold delay {case['delay']} hysteresis {case['hysteresis']}: "
                             f"{case['engine']} against {case['closed_form']}")
    for key, bound in TOLERANCE.items():
        error = agreement["lagged_trigger"]["relative_error"][key]
        if error > bound:
            raise SystemExit(f"lagged_trigger: {key} relative error {error:.3e} breaks {bound:g}")
    for row in agreement["processed_on_jump"]:
        for key, bound in (("value", TOLERANCE["value"]), ("d1", TOLERANCE["d1"]),
                           ("d2", TOLERANCE["d2"]), ("d1_k", TOLERANCE["d1"])):
            if row["relative_error"][key] > bound:
                raise SystemExit(f"processed_on_jump {row['metric']}: {key} breaks {bound:g}")
    for key, bound in TOLERANCE.items():
        for name in ("top_up", "monitored"):
            error = agreement[name]["relative_error"][key]
            if error > bound:
                raise SystemExit(f"{name}: {key} relative error {error:.3e} breaks {bound:g}")
    for visit in agreement["monitored"]["visits"]:
        if not (visit["resume_agrees"] and visit["hold_agrees"]) or visit["margin_error"] > 1e-8:
            raise SystemExit(f"the monitored regimen's decisions at {visit['time']} disagree")
    if not any(v["hold"] == 1.0 for v in agreement["monitored"]["visits"]):
        raise SystemExit("the monitored regimen never holds")
    detection = agreement["threshold_detection"]
    for name in ("close_pair", "after_jump"):
        case = detection[name]
        if not case["same_count"] or case["max_relative_residual"] > 1e-8:
            raise SystemExit(f"in-solve detection {name}: {case['engine']} against "
                             f"{case['closed_form']}")
    if detection["after_jump"]["max_abs_error"] > 1e-8:
        raise SystemExit("in-solve detection after_jump: the located times are off")
    if "touches the threshold" not in detection["at_rounding"]["refused"]:
        raise SystemExit("a turning point within rounding of the threshold was not refused")
    for twin in agreement["twins"]:
        if not twin["bitwise_equal"]:
            raise SystemExit(f"{twin['id']}: generated and explicit values differ")
        if twin["max_relative_error_to_closed_form"] > TOLERANCE["value"]:
            raise SystemExit(f"{twin['id']}: disagrees with its closed form")
    for name, block in agreement["priorities"].items():
        if block["max_abs_error"] > 1e-6:
            raise SystemExit(f"priorities {name}: disagrees with its closed form")
    horizon = agreement["beyond_horizon"]
    if not (horizon["emitted"] == 1 and horizon["beyond_horizon"] == 1 and horizon["applied"] == 0
            and horizon["values_bitwise_equal_without_the_rule"]):
        raise SystemExit("an event after the last record changed the solve")
    refusals = agreement["refusals"]
    if "whether that record sees the state" not in refusals["tie_with_record"]:
        raise SystemExit("the tie with a record is not refused by name")
    if "share priority" not in refusals["two_rules_one_priority"]:
        raise SystemExit("two rules at one time and priority are not refused by name")


def sci(x):
    return f"{x:.2e}"


def block_agreement(engine, agreement):
    rows = []
    for name, label in (("timing", "rescue dose at `TRES * exp(ETA_T)`"),
                        ("reached", "`model_event_reached` switch at the same instant")):
        rel = agreement[name]["relative_error"]
        rows.append([label, sci(rel["value"]), sci(rel["d1"]), sci(rel["d2"]),
                     sci(agreement[name]["d1_eta_k_max_abs_error"])])
    return table(
        ["scenario", "value", "d/dETA_T", "d2/dETA_T2", "d/dETA_K (abs)"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    ) + (
        "\n\nRelative to the largest magnitude on the grid; the tolerances are "
        f"{TOLERANCE['value']:g}, {TOLERANCE['d1']:g} and {TOLERANCE['d2']:g}."
    )


def block_threshold(engine, agreement):
    rows = []
    for name, label in (("threshold_falling", "a 60 mg dose each time `A` falls to 20"),
                        ("threshold_rising", "10 mg into the central compartment each time it rises through 20")):
        rel = agreement[name]["relative_error"]
        rows.append([label, sci(rel["value"]), sci(rel["d1"]), sci(rel["d2"])])
    text = table(["threshold rule", "value", "d/dETA_K", "d2/dETA_K2"],
                 ["---", "---:", "---:", "---:"], rows)
    text += (
        "\n\nRelative to the largest magnitude on the grid; the derivatives of the closed form are "
        "Richardson-extrapolated central differences. The crossing's time is `ln(5)/k` and the state "
        "just after it is 80, so `d(tau)/dETA_K = -tau`.\n\n"
    )
    cases = []
    for case in agreement["threshold_located"]:
        cases.append([f"{case['delay']:g}", f"{case['hysteresis']:g}",
                      ", ".join(f"{t:.6f}" for t in case["engine"]) or "none",
                      sci(case["max_abs_error"])])
    text += table(["rescue delay (h)", "hysteresis (mg)", "events the engine applies (h)",
                   "max abs error to closed form"], ["---:", "---:", "---", "---:"], cases)
    return text


def block_detection(engine, agreement):
    detection = agreement["threshold_detection"]
    labels = {
        "close_pair": "rising and falling crossings of a level 1e-5 below the central peak",
        "after_jump": "falling crossings of 25 mg; 6.3 mg into the central compartment at 6 h",
    }
    # What #194's scan had to resolve: the two crossings of the close pair, and the crossing after
    # the jump at 6 h.
    within = {
        "close_pair": lambda c: c[1] - c[0],
        "after_jump": lambda c: c[1] - 6.0,
    }
    rows = []
    for name, label in labels.items():
        case = detection[name]
        rows.append([label, ", ".join(f"{t:.6f}" for t in case["engine"]),
                     ", ".join(f"{t:.6f}" for t in case["closed_form"]),
                     f"{within[name](case['closed_form']):.4f}", sci(case["max_relative_residual"])])
    text = table(["case", "located (h)", "closed form (h)", "pair or jump to crossing (h)",
                  "relative residual"], ["---", "---", "---", "---:", "---:"], rows)
    text += (
        "\n\nThe old scan's cell on this 12 h course was 12/256 = 0.047 h: the close pair, and the jump "
        "and the crossing after it, each lie inside one cell. The residual is the "
        "closed-form amount at the located time against the level, relative to the level: near the "
        "peak the slope is small and the time is ill conditioned, so this, not the time, is what the "
        "solve's accuracy bounds. A level 1e-12 below the peak is refused: "
        f"\"{detection['at_rounding']['refused']}\""
    )
    return text


def block_timelines(engine, agreement):
    rows = []
    for name, label in (("mtime", "a stop at 14.12 h with no dose or observation (`mtime(14.12)`)"),
                        ("time_plus", "a stop 8.2 h after every dose (`TIME + 8.2`)")):
        rel = agreement[name]["relative_error"]
        rows.append([label, sci(rel["value"]), sci(rel["d1"])])
    text = table(["timeline", "value", "d/dETA_K"], ["---", "---:", "---:"], rows)
    cohort = agreement["cohort"]
    text += (
        "\n\nA retimed series, 75 mg from 48 h every 24 h (four doses, after a 100 mg dose at 0): "
        f"bitwise equal to its explicit event table: {'yes' if cohort['bitwise_equal'] else 'NO'}; "
        f"error to the closed form {sci(cohort['max_relative_error_to_closed_form'])}."
    )
    return text


def block_twins(engine, agreement):
    rows = [[t["id"], t["description"], "yes" if t["bitwise_equal"] else "NO",
             sci(t["max_relative_error_to_closed_form"])] for t in agreement["twins"]]
    return table(["scenario", "events", "bitwise equal to the explicit table",
                  "error to closed form"], ["---", "---", ":---:", "---:"], rows)


def block_order(engine, agreement):
    rows = [[name.replace("_", " "), sci(block["max_abs_error"])]
            for name, block in agreement["priorities"].items()]
    horizon = agreement["beyond_horizon"]
    text = table(["a reset and a 20 mg dose at 7.5 h, applied", "max abs error"], ["---", "---:"], rows)
    text += (
        f"\n\nA generated event after the last record: {horizon['emitted']} emitted, "
        f"{horizon['applied']} applied, {horizon['beyond_horizon']} beyond the horizon, and the "
        "solve is bitwise the one without the rule."
    )
    return text


def block_beside(engine, agreement):
    lagged = agreement["lagged_trigger"]["relative_error"]
    rows = [["rescue 2 h after each administration the model lags by `0.5 exp(ETA_T)`, `A` on the grid",
             sci(lagged["value"]), sci(lagged["d1"]), sci(lagged["d2"]),
             sci(agreement["lagged_trigger"]["d1_eta_k_max_abs_error"])]]
    labels = {"CMAX": "window maximum, on the generated jump",
              "TMAX": "its time, from the window's start",
              "TABOVE": "time above 5.5 mg, which the jump starts"}
    for row in agreement["processed_on_jump"]:
        error = row["relative_error"]
        rows.append([labels[row["metric"]], sci(error["value"]), sci(error["d1"]), sci(error["d2"]),
                     sci(error["d1_k"])])
    return table(
        ["scenario", "value", "d/dETA_T", "d2/dETA_T2", "d/dETA_K"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    ) + (
        "\n\nThe first row is relative to the largest magnitude on the grid (the eta_K column absolute), "
        "the others to `max(|closed form|, 1)`; the tolerances are the table above's. A read on the "
        "generated jump taken as data would give the maximum the derivative `5 k tau` "
        f"({5 * parameters(engine['eta'])[0].v * parameters(engine['eta'])[1].v:.3f}) in place of "
        f"`-10 k tau exp(-k tau)` ({processed_on_jump_closed_form('CMAX', engine['eta']).g[1]:.3f})."
    )


def block_memory(engine, agreement):
    rows = []
    for visit in agreement["monitored"]["visits"]:
        rows.append([f"{visit['time']:g}", f"{visit['amount']:.4f}",
                     "held" if visit["hold"] == 1.0 else "given", f"{visit['count']:g}",
                     f"{visit['margin']:.3f}",
                     "yes" if visit["resume_agrees"] and visit["hold_agrees"] else "no"])
    text = table(
        ["visit (h)", "amount (mg)", "next doses", "step-downs", "margin", "agrees"],
        ["---:", "---:", "---", "---:", "---:", "---"],
        rows,
    )
    monitored = agreement["monitored"]["relative_error"]
    top_up = agreement["top_up"]["relative_error"]
    text += "\n\n" + table(
        ["scenario", "value", "first derivative", "second derivative"],
        ["---", "---:", "---:", "---:"],
        [["monitored regimen, `A` on the grid, in `ETA_K`", sci(monitored["value"]),
          sci(monitored["d1"]), sci(monitored["d2"])],
         ["top-up of `5 + A/2` read before it, in `ETA_T`", sci(top_up["value"]),
          sci(top_up["d1"]), sci(top_up["d2"])]],
    )
    text += (
        "\n\nThe margin is the hold's comparison of the assessed amount with the limit, relative "
        "to its sides; one within `1e-6` that would change the decision is refused by name."
    )
    return text


def block_refusals(engine, agreement):
    rows = [[name.replace("_", " "), msg] for name, msg in agreement["refusals"].items()]
    return table(["case", "message"], ["---", "---"], rows)


BLOCKS = {
    "model-events-agreement": block_agreement,
    "model-events-timelines": block_timelines,
    "model-events-threshold": block_threshold,
    "model-events-detection": block_detection,
    "model-events-beside": block_beside,
    "model-events-memory": block_memory,
    "model-events-twins": block_twins,
    "model-events-order": block_order,
    "model-events-refusals": block_refusals,
}


def plot(root, engine, agreement):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    eta = engine["eta"]
    _, tau, _ = parameters(eta)
    fine = [0.05 + i * 0.05 for i in range(0, 400)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fine, [rescue_closed_form(t, eta).v for t in fine], color=dashboard_style.TEAL,
                 linewidth=1.6, label="closed form")
    axes[0].plot(engine["timing"]["time"], engine["timing"]["value"], "o",
                 color=dashboard_style.PURPLE, markersize=4, label="MANTRA")
    axes[0].axvline(tau.v, color=dashboard_style.ORANGE, linewidth=0.9, linestyle="--",
                    label="generated dose")
    axes[0].set_xlabel("time (h)")
    axes[0].set_ylabel("amount (mg)")
    axes[0].set_title("A rescue dose at a model-computed time", fontsize=10)
    axes[0].legend(fontsize=7)
    axes[0].grid(True)
    axes[1].plot(fine, [rescue_closed_form(t, eta).g[1] for t in fine], color=dashboard_style.TEAL,
                 linewidth=1.6, label="closed form")
    axes[1].plot(engine["timing"]["time"], [g[1] for g in engine["timing"]["gradient"]], "o",
                 color=dashboard_style.PURPLE, markersize=4, label="MANTRA")
    axes[1].axvline(tau.v, color=dashboard_style.ORANGE, linewidth=0.9, linestyle="--")
    axes[1].set_xlabel("time (h)")
    axes[1].set_ylabel("dA / dETA_T (mg)")
    axes[1].set_title("The timing derivative: zero before the dose", fontsize=10)
    axes[1].legend(fontsize=7)
    axes[1].grid(True)
    figure.tight_layout()
    path = root / FIGURE
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    engine = json.loads((root / ENGINE).read_text())
    agreement = compare(engine)
    verify(engine, agreement)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in BLOCKS.items():
        rendered = replace_block(rendered, name, block(engine, agreement), readme)
    if args.check:
        committed = json.loads((root / AGREEMENT).read_text())
        if not evidence_platform.agrees(root, committed, json.loads(json.dumps(agreement))):
            raise SystemExit(f"{AGREEMENT} is not what {ENGINE} compares to; run model_events_evidence.py")
        if not evidence_platform.agrees(root, text, rendered):
            raise SystemExit(f"{readme} is not what its reports render to; run model_events_evidence.py")
        return
    (root / AGREEMENT).write_bytes((json.dumps(agreement, indent=2) + "\n").encode())
    readme.write_bytes(rendered.encode())
    plot(root, engine, agreement)


if __name__ == "__main__":
    main()
