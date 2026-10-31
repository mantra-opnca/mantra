#!/usr/bin/env python3
"""The evidence of validation/clocks (issue #303): named clocks against independent closed forms.

`crates/mantra-engine/examples/clocks_evidence.rs` writes what the engine computes
(`reports/engine.json`): predictions and their `eta` derivatives on dense grids, the clocks a
likelihood reads at each record, and refusal messages. This script computes every expected value
itself, with no MANTRA code: the closed forms of the page's systems, differentiated to fourth order
in `eta` by truncated Taylor series (`Jet`), the wrong-clock controls, and the clock values at each
record from the definitions in `docs/model-ir.md`. It writes the comparison (`reports/agreement.json`),
the figures and the README's generated blocks.

`--check` writes nothing: it fails if the README is not what the reports render to, or if a report
breaks a tolerance the README states.

Usage: clocks_evidence.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/clocks")
ENGINE = LAYER / "reports" / "engine.json"
AGREEMENT = LAYER / "reports" / "agreement.json"
CURVES_FIGURE = LAYER / "assets" / "clocks_curves.svg"
DECLARED_FIGURE = LAYER / "assets" / "clocks_declared.svg"
ERRORS_FIGURE = LAYER / "assets" / "clocks_errors.svg"
SWITCH_FIGURE = LAYER / "assets" / "clocks_switch.svg"
PREHISTORY_FIGURE = LAYER / "assets" / "clocks_prehistory.svg"

ORDER = 4
# Tolerances, relative to the largest |amount| on the grid (the README states them).
TOLERANCE = {"value": 2e-6, "d1": 2e-5, "d2": 5e-5, "d3": 1e-4, "d4": 2e-4}
# A wrong-clock control must differ from the closed form by at least this, relative.
SEPARATION = 1e-2


class Jet:
    """A truncated Taylor series in eta: `c[n]` is the n-th coefficient, so the n-th derivative
    is `n! c[n]`."""

    def __init__(self, coefficients):
        self.c = list(coefficients) + [0.0] * (ORDER + 1 - len(coefficients))

    @staticmethod
    def constant(value):
        return Jet([value])

    @staticmethod
    def variable(value):
        return Jet([value, 1.0])

    def __add__(self, other):
        other = other if isinstance(other, Jet) else Jet.constant(other)
        return Jet([a + b for a, b in zip(self.c, other.c)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-a for a in self.c])

    def __sub__(self, other):
        return self + (-(other if isinstance(other, Jet) else Jet.constant(other)))

    def __rsub__(self, other):
        return Jet.constant(other) - self

    def __mul__(self, other):
        if not isinstance(other, Jet):
            return Jet([a * other for a in self.c])
        return Jet([sum(self.c[i] * other.c[n - i] for i in range(n + 1)) for n in range(ORDER + 1)])

    __rmul__ = __mul__

    def exp(self):
        # f' = f g' term by term: n f_n = sum_k k g_k f_{n-k}.
        out = [math.exp(self.c[0])] + [0.0] * ORDER
        for n in range(1, ORDER + 1):
            out[n] = sum(k * self.c[k] * out[n - k] for k in range(1, n + 1)) / n
        return Jet(out)

    def reciprocal(self):
        out = [1.0 / self.c[0]] + [0.0] * ORDER
        for n in range(1, ORDER + 1):
            out[n] = -sum(self.c[k] * out[n - k] for k in range(1, n + 1)) / self.c[0]
        return Jet(out)

    def derivatives(self):
        return [self.c[n] * math.factorial(n) for n in range(ORDER + 1)]


# --- The systems (docs and fixtures under validation/clocks) ------------------------------

K_SINE, AMP, W = 0.2, 0.5, math.pi / 12.0
K_DELAYED, R, C, T_SWITCH = 0.3, 5.0, 0.05, 6.0


def sine_integral(x):
    """`int_0^x (1 + a sin(w s)) ds`."""
    return x + AMP / W * (1.0 - math.cos(W * x))


def sine_literal(t, eta):
    """`dA/dt = -k (1 + a sin(w time)) A`, 100 at 0 and 12: the literal event time."""
    k = K_SINE * Jet.variable(eta).exp()
    total = Jet.constant(0.0)
    for dose in (0.0, 12.0):
        if dose <= t:
            total = total + 100.0 * (-(k * (sine_integral(t) - sine_integral(dose)))).exp()
    return total


def sine_reorigined(t, eta):
    """The wrong clock for the literal sine: each dose's own clock."""
    k = K_SINE * math.exp(eta)
    return sum(100.0 * math.exp(-k * sine_integral(t - d)) for d in (0.0, 12.0) if d <= t)


def redosed(t, eta):
    """`dA/dt = -k (1 + a sin(w time_since(last dose))) A`: the clock restarts at 12."""
    k = K_SINE * Jet.variable(eta).exp()
    total = Jet.constant(0.0)
    if t >= 0.0:
        j = sine_integral(12.0) + sine_integral(t - 12.0) if t > 12.0 else sine_integral(t)
        total = total + 100.0 * (-(k * j)).exp()
    if t >= 12.0:
        total = total + 100.0 * (-(k * sine_integral(t - 12.0))).exp()
    return total


def redosed_literal(t, eta):
    """The wrong clock for the redosed system: the literal `time` in place of the dose clock."""
    return sine_literal(t, eta).c[0]


def delayed(t, eta):
    """`dA/dt = H(time - 6) R exp(c time) - k A`, 10 at 0."""
    k = K_DELAYED * Jet.variable(eta).exp()
    amount = 10.0 * (-(k * t)).exp()
    if t > T_SWITCH:
        amount = amount + R * (k + C).reciprocal() * (
            math.exp(C * t) - (C * T_SWITCH - k * (t - T_SWITCH)).exp())
    return amount


def windowed(t, eta, windows):
    """10 at 0 and 12 and an input R on each window, eliminated at k."""
    k = K_DELAYED * Jet.variable(eta).exp()
    amount = Jet.constant(0.0)
    for dose in (0.0, 12.0):
        if dose <= t:
            amount = amount + 10.0 * (-(k * (t - dose))).exp()
    for a, b in windows:
        if t > a:
            end = min(t, b)
            amount = amount + R * k.reciprocal() * ((-(k * (t - end))).exp() - (-(k * (t - a))).exp())
    return amount


def after_dose(t, eta):
    """The input is on from 2 h after each dose until the next."""
    return windowed(t, eta, [(2.0, 12.0), (14.0, math.inf)])


def after_dose_literal(t, eta):
    """The wrong clock: the literal time, on from 2 h for good."""
    return windowed(t, eta, [(2.0, math.inf)]).c[0]


# Stage 4: `dA/dt = R exp(eta) input`, a dose of 10 at 0 and no elimination, so the amount is the
# dose plus `R exp(eta)` times the input's integral from the state start, and every derivative in
# eta is `R exp(eta)` times that integral.
PHASE_PERIOD, PHASE_ORIGIN = 6.0, 1.0
REGIMEN = [(1.0, 6.0), (14.0, 4.0)]
BIRTH = -10.0


def sawtooth_integral(t, period, origin):
    """`int frac((s - origin) / period) ds`, an antiderivative continuous across every wrap."""
    u = (t - origin) / period
    n = math.floor(u)
    f = u - n
    return period * (n + f * f) / 2.0


def cycle_integral(t, cycles):
    """`int_0^t (time within the current cycle) ds` for regimen starts `(start, period)`."""
    total = 0.0
    for index, (start, period) in enumerate(cycles):
        stop = min(cycles[index + 1][0] if index + 1 < len(cycles) else math.inf, t)
        begin = start
        while begin < stop:
            end = min(begin + period, stop)
            total += (end - begin) ** 2 / 2.0
            begin += period
    return total


def with_input(t, eta, integral):
    dose = 10.0 if t >= 0.0 else 0.0
    return dose + R * Jet.variable(eta).exp() * integral


def phase_input(t, eta):
    """`input = phase(time, period 6, origin 1)`: a sawtooth from 1 h."""
    return with_input(t, eta, sawtooth_integral(t, PHASE_PERIOD, PHASE_ORIGIN)
                      - sawtooth_integral(0.0, PHASE_PERIOD, PHASE_ORIGIN))


def phase_unwrapped(t, eta):
    """The wrong clock: the same ramp `(time - 1) / 6`, never wrapped."""
    return with_input(t, eta, (t * t / 2.0 - PHASE_ORIGIN * t) / PHASE_PERIOD).c[0]


def regimen_input(t, eta):
    """`input = c regimen_cycle_time`: cycles of 6 h from 1 h, of 4 h from 14 h."""
    return with_input(t, eta, C * cycle_integral(t, REGIMEN))


def regimen_first_start(t, eta):
    """The wrong clock: `time mod 6` from the first start, blind to the regimen's second start."""
    return with_input(t, eta, C * cycle_integral(t, REGIMEN[:1])).c[0]


def age_input(t, eta):
    """`input = c time_since(birth)`, birth and the state start at -10 h."""
    return with_input(t, eta, C * (t - BIRTH) ** 2 / 2.0)


def age_literal(t, eta):
    """The wrong clock for an age: the literal `time`."""
    return with_input(t, eta, C * (t * t - BIRTH * BIRTH) / 2.0).c[0]


# Calendar clocks: event time 0 is 2024-11-03T00:00:00Z in America/New_York, read with Python's
# zoneinfo (the machine's tz database, an implementation independent of the engine's bundled one;
# New York's 2024 rules are settled in both).
CALENDAR_ORIGIN = datetime(2024, 11, 3, tzinfo=timezone.utc)
CALENDAR_ZONE = ZoneInfo("America/New_York")


def local(t):
    return (CALENDAR_ORIGIN + timedelta(hours=t)).astimezone(CALENDAR_ZONE)


def time_of_day(t):
    clock = local(t)
    return clock.hour + clock.minute / 60.0 + clock.second / 3600.0


def calendar_changes(t0, t1):
    """Event times in `(t0, t1)` of every local midnight and every offset transition, found by
    scanning each hour and bisecting to the second."""
    out = set()
    day = local(t0).date()
    while True:
        day = day + timedelta(days=1)
        midnight = datetime(day.year, day.month, day.day, tzinfo=CALENDAR_ZONE)
        t = (midnight.astimezone(timezone.utc) - CALENDAR_ORIGIN).total_seconds() / 3600.0
        if t >= t1:
            break
        out.add(t)
    t = t0
    while t < t1:
        a, b = t, min(t + 1.0, t1)
        if local(a).utcoffset() != local(b).utcoffset():
            while b - a > 1.0 / 3600.0:
                mid = (a + b) / 2.0
                a, b = (mid, b) if local(mid).utcoffset() == local(a).utcoffset() else (a, mid)
            out.add(round(b * 3600.0) / 3600.0)
        t += 1.0
    return sorted(x for x in out if t0 < x < t1)


def piecewise_integral(t, cuts, value_at):
    """`int_0^t v(s) ds` for `v` affine with slope 1 between `cuts`, read at each piece's middle."""
    total = 0.0
    bounds = [0.0] + [c for c in cuts if c < t] + [t]
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2.0
        offset = mid - value_at(mid)
        total += (b * b - a * a) / 2.0 - offset * (b - a)
    return total


def calendar_input(t, eta):
    """`input = c calendar(time_of_day)`: civil hours, an hour repeated at the fall-back."""
    return with_input(t, eta, C * piecewise_integral(t, calendar_changes(0.0, 48.0), time_of_day))


def calendar_naive(t, eta):
    """The wrong clock: `(20 + time) mod 24`, blind to the zone's transition."""
    return with_input(t, eta, C * piecewise_integral(t, [4.0, 28.0], lambda x: (20.0 + x) % 24.0)).c[0]


# --- Stage 5: instants that move with the parameters ---------------------------------------
# `T = TLAG exp(ETA_T)`, `k = K exp(ETA_K)` at ETA_K = 0.1; the Jet's variable is ETA_T.

K_SWITCH, TLAG, ETA_K_SWITCH = 0.3, 6.0, 0.1


def switch_rates(eta_t):
    return K_SWITCH * math.exp(ETA_K_SWITCH), TLAG * Jet.variable(eta_t).exp()


def jump(t, eta_t):
    """`dA/dt = H(time - T) R exp(c time) - k A`, 10 at 0."""
    k, tau = switch_rates(eta_t)
    amount = Jet.constant(10.0 * math.exp(-k * t))
    if t >= tau.c[0]:
        amount = amount + R / (k + C) * (math.exp(C * t) - ((k + C) * tau - k * t).exp())
    return amount


def kink(t, eta_t):
    """`dA/dt = (R / TLAG) relu(time - T) - k A`, 10 at 0."""
    k, tau = switch_rates(eta_t)
    amount = Jet.constant(10.0 * math.exp(-k * t))
    if t > tau.c[0]:
        u = t - tau
        amount = amount + (R / TLAG) * (u * (1.0 / k) - (1.0 - (-k * u).exp()) * (1.0 / k ** 2))
    return amount


def lagged_dose(t, eta_t):
    """`dA/dt = -k A`, 10 at 0 applied after the lag `T`."""
    k, tau = switch_rates(eta_t)
    if t < tau.c[0]:
        return Jet.constant(0.0)
    return 10.0 * (-k * (t - tau)).exp()


SMOOTHING_WIDTH = 1.0


def smoothed_jump(t, eta_t):
    """The jump blended by the ramp `clamp((time - T) / W + 1/2, 0, 1)` over `W` = 1 h."""
    k, tau = switch_rates(eta_t)
    g = k + C
    a, b = tau - SMOOTHING_WIDTH / 2.0, tau + SMOOTHING_WIDTH / 2.0
    amount = Jet.constant(10.0 * math.exp(-k * t))
    if t > a.c[0]:
        u = Jet.constant(t) if t < b.c[0] else b
        amount = amount + (R / SMOOTHING_WIDTH) * math.exp(-k * t) * (
            ((u - a) * (1.0 / g) - 1.0 / g ** 2) * (g * u).exp() + (g * a).exp() * (1.0 / g ** 2))
    if t > b.c[0]:
        amount = amount + (R / g) * math.exp(-k * t) * (math.exp(g * t) - (g * b).exp())
    return amount


def spread_dose(t, eta_t):
    """`dA/dt = -k A`, 10 at 0 arriving as a triangle of width `W` = 1 h around its lag `T`."""
    k, tau = switch_rates(eta_t)
    w = SMOOTHING_WIDTH
    a, c, b = tau - w / 2.0, tau, tau + w / 2.0
    if t <= a.c[0]:
        return Jet.constant(0.0)

    def p(s):
        return (k * s).exp() * ((s - a) * (1.0 / k) - 1.0 / k ** 2)

    def q(s):
        return (k * s).exp() * ((b - s) * (1.0 / k) + 1.0 / k ** 2)

    integral = p(Jet.constant(t) if t < c.c[0] else c) - p(a)
    if t > c.c[0]:
        integral = integral + q(Jet.constant(t) if t < b.c[0] else b) - q(c)
    return (4.0 * 10.0 / w ** 2) * math.exp(-k * t) * integral


SWITCHES = {
    # name: (oracle, what it shows)
    "jump": (jump, "`dA/dt = H(time - T) R exp(c time) - k A`"),
    "kink": (kink, "`dA/dt = (R / TLAG) relu(time - T) - k A`"),
    "lagged_dose": (lagged_dose, "`dA/dt = -k A`, the dose's lag `T` (integrator)"),
    "lagged_dose_exponential": (lagged_dose, "the same on the matrix exponential"),
    "smoothed_jump": (smoothed_jump, "the jump with `smoothing: {width: 1 h}`"),
    "spread_dose": (spread_dose, "the lagged dose with `lag_spread: {width: 1 h}`"),
}


# --- Signed prehistory (Stage 7): a scipy forward reference -------------------------------
#
# `fixtures/prehistory.*.json`, in days: a neonate born at -60 d, where its state starts; a course
# of 100 mg at -42, -35 and -28 d, a new course at 0, 7 and 14 d; clearance matures with the
# postmenstrual age `GA + time_since(birth)`: `dA/dt = -(CL exp(eta) / V) F A`,
# `F = r^3 / (1 + r^3)`, `r = PMA / TM50`. The `eta` derivatives of orders 1-4 obey
# `S_n' = -u sum_k C(n, k) S_k` with `u = (CL exp(eta) / V) F`, since every eta derivative of `u`
# is `u`; a dose moves only the amount. Integrated by `scipy.integrate.solve_ivp` (DOP853) piece by
# piece between doses: no MANTRA code and no closed form shared with the engine.

PREHISTORY = {"CL": 1.5, "V": 10.0, "TM50": 330.0, "GA": 280.0, "BIRTH": -60.0, "END": 28.0}
PREHISTORY_DOSES = [-42.0, -35.0, -28.0, 0.0, 7.0, 14.0]
_PREHISTORY_CACHE = {}


def prehistory_solution(eta, birth, start, doses):
    """Dense pieces `(t0, t1, sol)` of the amount and its eta derivatives from `start`."""
    from scipy.integrate import solve_ivp

    key = (eta, birth, start, tuple(doses))
    if key in _PREHISTORY_CACHE:
        return _PREHISTORY_CACHE[key]
    p = PREHISTORY

    def rhs(t, y):
        r = (p["GA"] + (t - birth)) / p["TM50"]
        u = p["CL"] * math.exp(eta) / p["V"] * r ** 3 / (1.0 + r ** 3)
        return [-u * sum(math.comb(n, k) * y[k] for k in range(n + 1)) for n in range(ORDER + 1)]

    cuts = [start] + [d for d in doses if d > start] + [p["END"]]
    state = [0.0] * (ORDER + 1)
    pieces = []
    for t0, t1 in zip(cuts, cuts[1:]):
        if t0 in doses:
            state[0] += 100.0
        sol = solve_ivp(rhs, (t0, t1), state, method="DOP853", rtol=1e-12, atol=1e-12,
                        dense_output=True)
        pieces.append((t0, t1, sol.sol))
        state = list(sol.y[:, -1])
    _PREHISTORY_CACHE[key] = pieces
    return pieces


def prehistory_at(t, eta, birth, start, doses):
    # A record at a dose's instant is ordered after it, so each piece is `[t0, t1)`.
    for t0, t1, sol in prehistory_solution(eta, birth, start, doses):
        if t0 <= t < t1 or t == t1 == PREHISTORY["END"]:
            derivatives = sol(t)
            return Jet([derivatives[n] / math.factorial(n) for n in range(ORDER + 1)])
    return Jet.constant(0.0)


def prehistory(t, eta):
    return prehistory_at(t, eta, PREHISTORY["BIRTH"], PREHISTORY["BIRTH"], PREHISTORY_DOSES)


def prehistory_age_from_origin(t, eta):
    """The wrong clock: the age counted from the origin, as if the subject were born at 0."""
    return prehistory_at(t, eta, 0.0, PREHISTORY["BIRTH"], PREHISTORY_DOSES).c[0]


def prehistory_state_from_origin(t, eta):
    """The wrong timeline: the state started at the origin, the prior course never given."""
    return prehistory_at(t, eta, PREHISTORY["BIRTH"], 0.0, PREHISTORY_DOSES).c[0]


# --- The one time, execution invariance, units, trajectories (Stage 7) ---------------------

# `fixtures/one_value.*.json`: doses of `DRATE * time` at 2 and 12 h eliminated at `K exp(eta)`;
# the output `time - T` of a clock state `dT/dt = 1` started with the state; a likelihood whose
# `observed_nll` at an observation `3 t` is `0.5 (t / 1.5)^2 + ln 1.5`.
ONE_VALUE = {"K": 0.2, "DRATE": 10.0, "DOSES": [2.0, 12.0], "SIG": 1.5}


def one_value_amount(t, eta):
    k = ONE_VALUE["K"] * math.exp(eta)
    return sum(ONE_VALUE["DRATE"] * d * math.exp(-k * (t - d)) for d in ONE_VALUE["DOSES"] if d <= t)


def time_from_nll(nll):
    """The time the likelihood read, from its value."""
    sig = ONE_VALUE["SIG"]
    return sig * math.sqrt(2.0 * (nll - math.log(sig)))


def sine_segment_local(t, eta, stops):
    """The wrong clock for execution: the sine system's time counted from the last stop of the
    solve (every record and dose), the segment-local coordinate an integrator restarts from."""
    k = K_SINE * math.exp(eta)
    total = 0.0
    for d in (0.0, 12.0):
        if d > t:
            continue
        cuts = sorted({d, t, *(x for x in stops if d < x < t)})
        integral = sum((b - a) + AMP * (1.0 - math.cos(W * (b - a))) / W
                       for a, b in zip(cuts, cuts[1:]))
        total += 100.0 * math.exp(-k * integral)
    return total


def sine_read_in_minutes(t, eta):
    """The wrong unit: the sine system's clock read in minutes by dynamics written in hours."""
    k = K_SINE * math.exp(eta)
    scale = 60.0 * W
    total = 0.0
    for d in (0.0, 12.0):
        if d <= t:
            integral = (t - d) + AMP * (math.cos(scale * d) - math.cos(scale * t)) / scale
            total += 100.0 * math.exp(-k * integral)
    return total


# The trajectory model of Stage 6: `dA/dt = -K A`, the output `A / V + B time_since(last dose)`,
# 100 at 0 and 12 h, typical subject, the window 0-24 h.
TRAJECTORY = {"K": 0.2, "V": 10.0, "B": 0.05, "DOSES": [0.0, 12.0], "END": 24.0}


def trajectory_concentration(t, include_dose_at_t):
    p = TRAJECTORY
    return sum(100.0 / p["V"] * math.exp(-p["K"] * (t - d)) for d in p["DOSES"]
               if d < t or (include_dose_at_t and d == t))


def trajectory_expected():
    p = TRAJECTORY
    auc = sum(100.0 / p["V"] * (1.0 - math.exp(-p["K"] * (p["END"] - d))) / p["K"]
              for d in p["DOSES"]) + p["B"] * (0.5 * 12.0 ** 2 + 0.5 * 12.0 ** 2)
    return {"auc": auc,
            "left": trajectory_concentration(12.0, False) + p["B"] * 12.0,
            "right": trajectory_concentration(12.0, True)}


# What each metric would read with the clock on its own declared side (`after`) at a `before`
# read: the left limit then counts from the dose at 12, not from the one at 0.
TRAJECTORY_CONTROL = {"left": lambda: trajectory_concentration(12.0, False)}


SYSTEMS = {
    # name: (engine section, oracle, wrong-clock control, control's name, what it shows)
    "sine": ("literal_time", sine_literal, sine_reorigined, "time re-origined at each dose",
             "`dA/dt = -k (1 + a sin(w time)) A`"),
    "delayed": ("literal_time", delayed, None, None, "`dA/dt = H(time - 6) R exp(c time) - k A`"),
    "after_dose": ("anchored", after_dose, after_dose_literal, "the literal `time` in its place",
                   "`dA/dt = R H(time_since(last dose) - 2) - k A`"),
    "redosed": ("anchored", redosed, redosed_literal, "the literal `time` in its place",
                "`dA/dt = -k (1 + a sin(w time_since(last dose))) A`"),
    "phase_input": ("declared", phase_input, phase_unwrapped, "the same ramp never wrapped",
                    "`dA/dt = R e^eta phase(time, 6, 1)`"),
    "regimen_input": ("declared", regimen_input, regimen_first_start,
                      "`time mod 6` from the first start",
                      "`dA/dt = R e^eta c regimen_cycle_time(MAINT)`"),
    "age_input": ("declared", age_input, age_literal, "the literal `time` in its place",
                  "`dA/dt = R e^eta c time_since(first BIRTH)`"),
    "calendar_input": ("declared", calendar_input, calendar_naive,
                       "`(20 + time) mod 24`, no zone",
                       "`dA/dt = R e^eta c calendar(time_of_day)`"),
    "prehistory": ("signed", prehistory, prehistory_age_from_origin,
                   "the age counted from the origin",
                   "`dA/dt = -(CL / V) F(GA + time_since(birth)) A`, from a state start at -60 d"),
}
FIRST_FIGURE = ["sine", "delayed", "after_dose", "redosed"]
DECLARED = ["phase_input", "regimen_input", "age_input", "calendar_input"]

# The clocks at each record, from their definitions (docs/model-ir.md, "Anchored clocks");
# -1 where the clock has no anchor (the likelihood reads it through its `has_time_anchor`).
SELECTION_TIMES = [1.0, 2.0, 5.0, 12.0, 15.0]
ANCHOR_TIMES = [2.0, 5.0, 8.0, 10.0]
EXPECTED_RECORDS = {
    "since_last_dose_after": [-1, 0, 3, 0, 3],
    "since_last_dose_before": [-1, -1, 3, 10, 3],
    "until_next_dose_before": [1, 0, 7, 0, -1],
    "until_next_dose_after": [1, 10, 7, -1, -1],
    "since_first_dose": [-1, 0, 3, 10, 13],
    "since_second_dose": [-1, -1, -1, 0, 3],
    "until_second_dose": [11, 10, 7, 0, -1],
    "since_previous_record": [-1, 0, 3, 7, 3],
    "since_previous_observation": [-1, 1, 3, 7, 3],
    "since_state_start": [1, 2, 5, 12, 15],
    "dose_record": [1, 4, 7, 9],
    "dose_administration": [0.5, 3.5, 6.5, 8.5],
    "infusion_start": [0.5, 3.5, 6.5, 8.5],
    "infusion_end": [-1, 0.5, 3.5, 5.5],
    "reset_of_a": [-1, -1, 2, 1],
    "reset_of_all": [-1, -1, -1, 1],
    "marker_last": [-1, 2, 1, 3],
    "marker_first": [-1, 2, 5, 7],
    "extravascular_dose": [-1, -1, -1, -1],
}

# Stage 4: tablet doses at 0 and 8 h, a solution dose at 4 h; records off their schedule.
DECLARED_TIMES = [1.1, 2.2, 5.9, 8.0, 13.5]
EXPECTED_DECLARED = {
    # name: (what it reads, values)
    "nominal_time": ("`nominal_time`", [1.0, -1, 6.0, 8.0, 12.0]),
    "actual_time": ("`time` (the wrong clock for the schedule)", [1.1, 2.2, 5.9, 8.0, 13.5]),
    "since_tablet_dose": ("`time_since` the last dose with `formulation = tablet`",
                          [1.1, 2.2, 5.9, 0.0, 5.5]),
    "since_solution_dose": ("`time_since` the last dose with `formulation = solution`",
                            [-1, -1, 1.9, 4.0, 9.5]),
    "since_any_dose": ("`time_since` the last dose, unfiltered (the wrong clock for a tablet's)",
                       [1.1, 2.2, 1.9, 0.0, 5.5]),
    "phase_since_dose": ("`phase` (period 2, origin 0.5) of `time_since` the last dose",
                         [0.3, 0.85, 0.7, 0.75, 0.5]),
    "phase_until_dose": ("`phase` (period 2, origin 0.5) of `time_until` the next dose, `before`",
                         [0.2, 0.65, 0.8, 0.75, -1]),
}
# Doses at 0, 10, 20, 30 h; occasions open at every second dose, periods at every dose.
OCCASION_TIMES = [5.0, 15.0, 25.0, 35.0]
EXPECTED_OCCASIONS = {
    "occasion_start": [5.0, 15.0, 5.0, 15.0],
    "period_start": [5.0, 5.0, 5.0, 5.0],
}

def calendar_expected(projection, t):
    clock = local(t)
    if projection == "time_of_day":
        return time_of_day(t)
    if projection == "day_of_week":
        return clock.isoweekday()
    if projection == "day_of_year":
        return clock.timetuple().tm_yday
    return (clock.date() - date(1970, 1, 1)).days


def binding_expected(ambiguous):
    """The TIMEs the calendar CSV binds to: each reading through zoneinfo, `fold` 0 for the first
    occurrence of a repeated hour and 1 for the second; `None` for a refusal."""
    def instant(text):
        naive = datetime.strptime(text, "%Y-%m-%d %H:%M")
        first = naive.replace(tzinfo=CALENDAR_ZONE, fold=0)
        second = naive.replace(tzinfo=CALENDAR_ZONE, fold=1)
        if first.utcoffset() != second.utcoffset():
            if ambiguous == "reject":
                return None
            return first if ambiguous == "earlier" else second
        return first

    def hours(text):
        at = instant(text)
        if at is None:
            return None
        return (at.astimezone(timezone.utc) - ORIGIN_READING).total_seconds() / 3600.0

    readings = ["2024-11-02 20:00", "2024-11-03 00:30", "2024-11-03 01:30", "2024-11-03 20:00"]
    times = [hours(r) for r in readings]
    if any(t is None for t in times):
        return None
    return {"dose": times[0], "observations": times[1:], "birth": hours("2024-11-01 08:00"),
            "nominal": [hours("2024-11-03 00:00"), None, hours("2024-11-03 20:00")]}


ORIGIN_READING = datetime(2024, 11, 2, 20, 0, tzinfo=CALENDAR_ZONE).astimezone(timezone.utc)

REFUSALS = {
    # case: what the message must name
    "time since the next anchor": "selects `next`",
    "time until the last anchor": "selects `last`",
    "anchor index 0": "index 0",
    "a previous record in the dynamics": "inside generic_ode dynamics, where it has no value",
    "a clock unit that is not a time": "which is not a time",
    "an unguarded read at a record before any anchor": "at event time 1 (at an observation record)",
    "an unguarded read in the dynamics after the last anchor":
        "at event time 12 (inside generic_ode dynamics)",
    "a reset of an undeclared compartment": "compartment GUT, which the model does not declare",
    "a nominal time in the dynamics": "`nominal_time` is read inside generic_ode dynamics",
    "an unguarded nominal time at a record without one":
        "at event time 2.2 (at an observation record)",
    "a dose tag without a level": "names a dose tag without a level",
    "a phase of a phase": "a phase is of a clock, not of another phase",
    "a phase of a value that is not a clock": "`phase` takes a clock",
    "a phase period that is not positive": "a period that is not a positive number",
    "a regimen occurrence without a period": "carries no positive numeric period",
    "an occasion start without an occasion-level block":
        "declares no occasion-level random-effect block",
    "a calendar clock of a subject without a calendar origin":
        "or declare the subject's calendar_origin",
    "a switch whose instant reads the state":
        "a comparison that read a parameter, random effect, prediction or state",
    "a switch that moves with a parameter in an output":
        "a `select` in an output or likelihood compares the event time with a parameter",
    "a model-sourced infusion duration on a directly dosed generic_ode":
        "routes.iv.dose_values.duration is not supported for a directly-dosed generic_ode",
    "a moving switch at a dose time": "its derivative there is one-sided",
    "a calendar origin in a zone the bundled tz database does not have":
        "not in the bundled tz database",
}


def compare(engine):
    out = {}
    for name, (section, oracle, control, _, _) in SYSTEMS.items():
        data = engine[section][name]
        eta, times = data["eta"], data["time"]
        exact = [oracle(t, eta).derivatives() for t in times]
        scale = max(abs(row[0]) for row in exact)

        def worst(values, order):
            return max(abs(v - row[order]) for v, row in zip(values, exact)) / scale

        steppers = {
            stepper: {"value": worst(curves["value"], 0), "d1": worst(curves["d1"], 1)}
            for stepper, curves in data["steppers"].items()
        }
        higher = {f"d{n}": worst(data[f"d{n}"], n) for n in (2, 3, 4)}
        separation = None
        if control is not None:
            separation = max(abs(control(t, eta) - row[0]) for t, row in zip(times, exact)) / scale
        out[name] = {"scale": scale, "steppers": steppers, "higher": higher,
                     "control_separation": separation}
    shift = engine["origin_shift"]
    out["origin_shift"] = {
        model: max(abs(a - b) for a, b in zip(shift[model]["at_origin"], shift[model]["shifted"]))
        / max(abs(a) for a in shift[model]["at_origin"])
        for model in ("redosed", "sine")
    }
    out["records"] = {
        row["name"]: max(abs(v - e) for v, e in zip(row["values"], EXPECTED_RECORDS[row["name"]]))
        for row in engine["records"]
    }
    out["declared_records"] = {
        row["name"]: max(abs(v - e) for v, e in zip(row["values"], EXPECTED_DECLARED[row["name"]][1]))
        for row in engine["declared_records"]
    }
    out["occasion_records"] = {
        row["name"]: max(abs(v - e) for v, e in zip(row["values"], EXPECTED_OCCASIONS[row["name"]]))
        for row in engine["occasion_records"]
    }
    out["calendar_records"] = {
        row["projection"]: max(abs(v - calendar_expected(row["projection"], t)) / max(1.0, abs(v))
                               for v, t in zip(row["values"], row["times"]))
        for row in engine["calendar_records"]["records"]
    }
    binding = {}
    for entry in engine["calendar_binding"]["bindings"]:
        expected = binding_expected(entry["ambiguous"])
        if expected is None:
            binding[entry["ambiguous"]] = "refusal" in entry and "occurs twice" in entry["refusal"]
            continue
        records = entry.get("records", [])
        got = {
            "dose": [r["time"] for r in records if r["kind"] == "dose"],
            "observations": [r["time"] for r in records if r["kind"] == "observation"],
            "birth": [r["time"] for r in records if r["kind"] == "series_event"],
            "nominal": [r["nominal_time"] for r in records if r["kind"] == "observation"],
        }
        binding[entry["ambiguous"]] = (
            got["dose"] == [expected["dose"]] and got["observations"] == expected["observations"]
            and got["birth"] == [expected["birth"]] and got["nominal"] == expected["nominal"])
    out["calendar_binding"] = binding
    switch = {}
    for name, (oracle, _) in SWITCHES.items():
        data = engine["switch"][name]
        eta_t, times = data["eta"][1], data["time"]
        exact = [oracle(t, eta_t).derivatives() for t in times]
        scale = max(abs(row[0]) for row in exact)

        def worst(values, order):
            return max(abs(v - row[order]) for v, row in zip(values, exact)) / scale

        switch[name] = {
            "scale": scale,
            "steppers": {
                stepper: {"value": worst(curves["value"], 0), "d1": worst(curves["d1"], 1)}
                for stepper, curves in data["steppers"].items()
            },
            "higher": {f"d{n}": worst(data[f"d{n}"], n) for n in (2, 3, 4)},
            # The instant held as data: every derivative in ETA_T would be zero.
            "control_separation": {f"d{n}": max(abs(row[n]) for row in exact) / scale
                                   for n in (1, 2)},
        }
    out["switch"] = switch
    data = engine["signed"]["prehistory"]
    exact = [prehistory(t, data["eta"]).c[0] for t in data["time"]]
    out["prehistory"]["state_control_separation"] = max(
        abs(prehistory_state_from_origin(t, data["eta"]) - e)
        for t, e in zip(data["time"], exact)) / max(abs(e) for e in exact)
    one = engine["one_value"]
    out["one_value"] = [{
        "state_start": run["state_start"],
        "backend": run["backend"],
        "gap": max(abs(g - run["state_start"]) for g in run["gap"]),
        "amount": max(abs(a - one_value_amount(t, one["eta"]))
                      for a, t in zip(run["amount"], run["time"]))
        / max(one_value_amount(t, one["eta"]) for t in run["time"]),
        "likelihood_time": max(abs(time_from_nll(n) - t)
                               for n, t in zip(run["observed_nll"], run["time"])),
    } for run in one["runs"]]
    invariance = []
    for case in engine["invariance"]:
        scale = max(abs(v) for v in case["value"])
        scale_d1 = max(abs(v) for v in case["d1"])
        for variant in case["variants"]:
            invariance.append({
                "system": case["system"],
                "change": variant["change"],
                "clock_stops": [case["clock_stops"], variant["clock_stops"]],
                "records": [case["records"], variant["records"]],
                "value": max(abs(a - b) for a, b in zip(variant["value"], case["value"])) / scale,
                "d1": max(abs(a - b) for a, b in zip(variant["d1"], case["d1"])) / scale_d1,
            })
    sine = next(c for c in engine["invariance"] if c["system"] == "sine")
    stops = next(v for v in sine["variants"] if v["change"] == "40 more records")["record_times"]
    exact = [sine_literal(t, sine["eta"]).c[0] for t in sine["time"]]
    out["invariance"] = {
        "changes": invariance,
        "segment_local_control": max(abs(sine_segment_local(t, sine["eta"], stops) - e)
                                     for t, e in zip(sine["time"], exact))
        / max(abs(e) for e in exact),
    }
    units = engine["units"]
    native = units["native_hours"]

    def change(run):
        return (None if "refusal" in run else
                max(abs(a - b) for a, b in zip(run["value"], native["value"]))
                / max(abs(b) for b in native["value"]))

    exact = [sine_literal(t, units["eta"]).c[0] for t in native["time"]]
    out["units"] = {
        "native": max(abs(a - e) for a, e in zip(native["value"], exact)) / max(exact),
        "converted_to_hours": change(units["converted_to_hours"]),
        "times_equal": units["converted_to_hours"].get("time") == native["time"],
        "kept_in_minutes_refused": "a clock is never converted at run time"
        in units["kept_in_minutes"].get("refusal", ""),
        "model_in_minutes": change(units["model_in_minutes"]),
        "minutes_as_hours_control": max(abs(sine_read_in_minutes(t, units["eta"]) - e)
                                        for t, e in zip(native["time"], exact)) / max(exact),
    }
    expected = trajectory_expected()
    out["trajectory"] = {
        backend: {metric: {"error": abs(m["value"] - expected[metric]) / abs(expected[metric]),
                           "status": m["status"]}
                  for metric, m in metrics.items()}
        for backend, metrics in engine["trajectory"].items()
    }
    out["trajectory"]["control"] = {
        metric: abs(control() - expected[metric]) / abs(expected[metric])
        for metric, control in TRAJECTORY_CONTROL.items()
    }
    out["refusals"] = {row["case"]: REFUSALS[row["case"]] in row["message"]
                       for row in engine["refusals"]}
    return out


def verify(engine, agreement):
    failures = []
    for name in SYSTEMS:
        result = agreement[name]
        for stepper, errors in result["steppers"].items():
            for key, error in errors.items():
                if error > TOLERANCE[key]:
                    failures.append(f"{name} {stepper} {key}: {error:.2e}")
        for key, error in result["higher"].items():
            if error > TOLERANCE[key]:
                failures.append(f"{name} {key}: {error:.2e}")
        if result["control_separation"] is not None and result["control_separation"] < SEPARATION:
            failures.append(f"{name}: the wrong-clock control does not separate")
    for name in SWITCHES:
        result = agreement["switch"][name]
        for stepper, errors in result["steppers"].items():
            for key, error in errors.items():
                if error > TOLERANCE[key]:
                    failures.append(f"switch {name} {stepper} {key}: {error:.2e}")
        for key, error in result["higher"].items():
            if error > TOLERANCE[key]:
                failures.append(f"switch {name} {key}: {error:.2e}")
        if min(result["control_separation"].values()) < SEPARATION:
            failures.append(f"switch {name}: holding the instant as data does not separate")
    if agreement["origin_shift"]["redosed"] > 1e-10:
        failures.append("an anchored clock moved with the origin")
    if agreement["origin_shift"]["sine"] < SEPARATION:
        failures.append("the literal time did not move with the origin")
    for name, error in agreement["records"].items():
        if error > 1e-12:
            failures.append(f"record clock {name}: {error}")
    if set(agreement["records"]) != set(EXPECTED_RECORDS):
        failures.append("the record clocks are not the expected set")
    for name, error in {**agreement["declared_records"], **agreement["occasion_records"]}.items():
        if error > 1e-12:
            failures.append(f"record clock {name}: {error}")
    if (set(agreement["declared_records"]) != set(EXPECTED_DECLARED)
            or set(agreement["occasion_records"]) != set(EXPECTED_OCCASIONS)):
        failures.append("the declared record clocks are not the expected set")
    for projection, error in agreement["calendar_records"].items():
        if error > 1e-12:
            failures.append(f"calendar {projection}: {error}")
    if set(agreement["calendar_records"]) != {"time_of_day", "day_of_week", "day_of_year",
                                              "date_ordinal"}:
        failures.append("the calendar projections are not the expected set")
    for rule, agrees in agreement["calendar_binding"].items():
        if not agrees:
            failures.append(f"the calendar binding under `ambiguous: {rule}` disagrees with zoneinfo")
    if set(agreement["calendar_binding"]) != {"earlier", "later", "reject"}:
        failures.append("the calendar bindings are not the expected set")
    for case, named in agreement["refusals"].items():
        if not named:
            failures.append(f"refusal `{case}` does not name its reason")
    if set(agreement["refusals"]) != set(REFUSALS):
        failures.append("the refusals are not the expected set")
    if agreement["prehistory"]["state_control_separation"] < SEPARATION:
        failures.append("prehistory: starting the state at the origin does not separate")
    for run in agreement["one_value"]:
        where = f"one value from {run['state_start']:g} on {run['backend']}"
        if run["gap"] > 1e-9:
            failures.append(f"{where}: `time - T` is not the state start ({run['gap']:.2e})")
        if run["amount"] > TOLERANCE["value"]:
            failures.append(f"{where}: the dose value read a wrong time ({run['amount']:.2e})")
        if run["likelihood_time"] > 1e-12:
            failures.append(f"{where}: the likelihood read a wrong time ({run['likelihood_time']:.2e})")
    if len(agreement["one_value"]) != 4:
        failures.append("the one-value runs are not the expected set")
    for row in agreement["invariance"]["changes"]:
        where = f"invariance {row['system']}, {row['change']}"
        bound = 1e-12 if "(matrix exponential)" in row["change"] else 1.0
        if row["value"] > min(bound, TOLERANCE["value"]) or row["d1"] > min(bound, TOLERANCE["d1"]):
            failures.append(f"{where}: {row['value']:.2e} / {row['d1']:.2e}")
        if "inert clock" in row["change"] and row["clock_stops"][1] <= row["clock_stops"][0]:
            failures.append(f"{where}: the inert clock added no stop")
        if "more records" in row["change"] and row["records"][1] <= row["records"][0]:
            failures.append(f"{where}: no record was added")
    if agreement["invariance"]["segment_local_control"] < SEPARATION:
        failures.append("invariance: the segment-local clock does not separate")
    units = agreement["units"]
    if units["native"] > TOLERANCE["value"]:
        failures.append(f"units: the native run is off the closed form ({units['native']:.2e})")
    if not units["times_equal"] or units["converted_to_hours"] is None \
            or units["converted_to_hours"] > 1e-12:
        failures.append("units: the binding's conversion to hours does not give the native run")
    if not units["kept_in_minutes_refused"]:
        failures.append("units: events in minutes are not refused for a clock in hours")
    if units["model_in_minutes"] is None or units["model_in_minutes"] > TOLERANCE["value"]:
        failures.append("units: the model re-declared in minutes does not give the native run")
    if units["minutes_as_hours_control"] < SEPARATION:
        failures.append("units: a clock read in the wrong unit does not separate")
    for backend, bound in (("matrix_exponential", 1e-9), ("integrator", 1e-5)):
        for metric, result in agreement["trajectory"][backend].items():
            if result["status"] != "ok" or result["error"] > bound:
                failures.append(f"trajectory {backend} {metric}: {result}")
    if min(agreement["trajectory"]["control"].values()) < SEPARATION:
        failures.append("trajectory: the clock on its own side does not separate")
    if failures:
        raise SystemExit("validation/clocks:\n  " + "\n  ".join(failures))


def sci(value):
    return "—" if value is None else f"{value:.1e}"


def agreement_block(engine, agreement):
    rows = []
    for name, (_, _, _, control_name, system) in SYSTEMS.items():
        result = agreement[name]
        steppers = result["steppers"]
        rows.append([
            f"`{name}`", system,
            " / ".join(sci(steppers[s]["value"]) for s in ("bdf", "tsit45", "rodas4", "rodas4_jet")),
            " / ".join(sci(steppers[s]["d1"]) for s in ("bdf", "tsit45", "rodas4", "rodas4_jet")),
            " / ".join(sci(result["higher"][f"d{n}"]) for n in (2, 3, 4)),
            "—" if control_name is None else f"{control_name}: {sci(result['control_separation'])}",
        ])
    return table(
        ["System", "Dynamics", "Value (bdf / tsit45 / rodas4 / rodas4_jet)",
         "d/d eta (same)", "d2, d3, d4", "Wrong-clock control, distance"],
        ["---", "---", "---:", "---:", "---:", "---"],
        rows,
    )


def switch_block(engine, agreement):
    rows = []
    for name, (_, system) in SWITCHES.items():
        result = agreement["switch"][name]
        steppers = result["steppers"]
        rows.append([
            f"`{name}`", system,
            " / ".join(sci(steppers[s]["value"]) for s in ("bdf", "tsit45", "rodas4", "rodas4_jet")),
            " / ".join(sci(steppers[s]["d1"]) for s in ("bdf", "tsit45", "rodas4", "rodas4_jet")),
            " / ".join(sci(result["higher"][f"d{n}"]) for n in (2, 3, 4)),
            " / ".join(sci(result["control_separation"][f"d{n}"]) for n in (1, 2)),
        ])
    return table(
        ["System", "Dynamics", "Value (bdf / tsit45 / rodas4 / rodas4_jet)",
         "d/d ETA_T (same)", "d2, d3, d4", "Instant held as data: d1 / d2 distance"],
        ["---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def shift_block(engine, agreement):
    shift = engine["origin_shift"]["shift"]
    return table(
        ["Model", f"Largest change, every record and the state start moved {shift:g} h"],
        ["---", "---:"],
        [["`redosed` (reads only `time_since`)", sci(agreement["origin_shift"]["redosed"])],
         ["`sine` (reads the literal `time`)", sci(agreement["origin_shift"]["sine"])]],
    )


def fmt(value):
    return "—" if value < 0 else f"{value:g}"


def records_block(engine, which, times):
    rows = []
    for row in engine["records"]:
        if row["table"] != which:
            continue
        clock = row["clock"]
        anchor = ", ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}"
                           for k, v in clock["anchor"].items() if k != "kind")
        anchor = clock["anchor"]["kind"] + (f"({anchor})" if anchor else "")
        select = clock["select"] if isinstance(clock["select"], str) else f"#{clock['select']['index']}"
        rows.append([f"`{clock['op']}`", f"`{anchor}`", select, clock["side"],
                     *[fmt(v) for v in row["values"]]])
    return table(["Clock", "Anchor", "Select", "Side", *[f"t = {t:g}" for t in times]],
                 ["---", "---", "---", "---", *["---:" for _ in times]], rows)


def declared_records_block(engine):
    rows = [[EXPECTED_DECLARED[row["name"]][0], *[fmt(v) for v in row["values"]]]
            for row in engine["declared_records"]]
    return table(["Clock", *[f"t = {t:g}" for t in DECLARED_TIMES]],
                 ["---", *["---:" for _ in DECLARED_TIMES]], rows)


def occasion_records_block(engine):
    rows = [[f"`time_since` the last `{row['name']}`", *[fmt(v) for v in row["values"]]]
            for row in engine["occasion_records"]]
    return table(["Clock", *[f"t = {t:g}" for t in OCCASION_TIMES]],
                 ["---", *["---:" for _ in OCCASION_TIMES]], rows)


def calendar_records_block(engine):
    section = engine["calendar_records"]
    times = section["records"][0]["times"]
    readings = [local(t).strftime("%a %H:%M %Z") for t in times]
    rows = [["Local time (zoneinfo)", *readings]]
    for row in section["records"]:
        rows.append([f"`calendar({row['projection']})`",
                     *[f"{v:.12g}" for v in row["values"]]])
    return table(["Clock", *[f"t = {t:g}" for t in times]],
                 ["---", *["---:" for _ in times]], rows)


def calendar_binding_block(engine):
    readings = ["2024-11-02 20:00 (dose)", "2024-11-03 00:30", "2024-11-03 01:30",
                "2024-11-03 20:00", "BIRTH 2024-11-01 08:00"]
    rows = []
    for entry in engine["calendar_binding"]["bindings"]:
        if "refusal" in entry:
            cells = ["refused: " + entry["refusal"].replace("|", "\\|")] + [""] * 4
        else:
            records = entry["records"]
            times = ([r["time"] for r in records if r["kind"] == "dose"]
                     + [r["time"] for r in records if r["kind"] == "observation"]
                     + [r["time"] for r in records if r["kind"] == "series_event"])
            cells = [f"{t:g}" for t in times]
        rows.append([f"`{entry['ambiguous']}`", *cells])
    return table(["`ambiguous`", *readings], ["---", *["---:" for _ in readings]], rows)


def refusals_block(engine):
    return table(
        ["Case", "Message"],
        ["---", "---"],
        [[row["case"], row["message"].replace("|", "\\|")] for row in engine["refusals"]],
    )


def one_value_block(engine, agreement):
    rows = [[f"{run['state_start']:g} h", run["backend"].replace("_", " "),
             sci(run["gap"]), sci(run["amount"]), sci(run["likelihood_time"])]
            for run in agreement["one_value"]]
    return table(
        ["State start", "Backend", "`time - T` against the state start",
         "Amount (the dose values `DRATE time`) against the closed form",
         "Time the likelihood read against the record's"],
        ["---:", "---", "---:", "---:", "---:"],
        rows,
    )


def invariance_block(engine, agreement):
    rows = [[f"`{row['system']}`", row["change"],
             f"{row['clock_stops'][0]} → {row['clock_stops'][1]}",
             f"{row['records'][0]} → {row['records'][1]}",
             sci(row["value"]), sci(row["d1"])]
            for row in agreement["invariance"]["changes"]]
    rows.append(["`sine`", "control: the time counted from the last stop of the solve", "", "",
                 sci(agreement["invariance"]["segment_local_control"]), ""])
    return table(
        ["System", "Change to the execution", "Clock stops", "Records",
         "Largest change of the value", "of d/d eta"],
        ["---", "---", "---:", "---:", "---:", "---:"],
        rows,
    )


def units_block(engine, agreement):
    units = agreement["units"]
    refusal = engine["units"]["kept_in_minutes"].get("refusal", "accepted")
    return table(
        ["Events (a CSV with TIME in minutes) and model", "Result"],
        ["---", "---"],
        [["bound to hours (`factor` 1/60), the model in hours",
          f"event times equal the native document's: {'yes' if units['times_equal'] else 'no'}; "
          f"largest change of the prediction {sci(units['converted_to_hours'])}"],
         ["kept in minutes, the model in hours", f"refused: {refusal}"],
         ["kept in minutes, the model re-declared in minutes (rates per minute, every clock "
          "`min`)", f"largest change of the prediction {sci(units['model_in_minutes'])}"],
         ["control: the clock read in minutes by dynamics written in hours",
          f"distance from the closed form {sci(units['minutes_as_hours_control'])}"]],
    )


def trajectory_block(engine, agreement):
    expected = trajectory_expected()
    names = {"auc": "integral 0-24 h", "left": "value at 12 h, `before`",
             "right": "value at 12 h, `after`"}
    rows = []
    for metric in ("auc", "left", "right"):
        cells = [names[metric], f"{expected[metric]:.10g}"]
        for backend in ("matrix_exponential", "integrator"):
            result = agreement["trajectory"][backend][metric]
            cells.append(f"{engine['trajectory'][backend][metric]['value']:.10g} "
                         f"({result['status']}, {sci(result['error'])})")
        control = agreement["trajectory"]["control"].get(metric)
        cells.append(sci(control) if control is not None else "—")
        rows.append(cells)
    return table(
        ["Metric", "Closed form", "Matrix exponential (status, error)", "Integrator (same)",
         "Control: the clock's own side, distance"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


BLOCKS = {
    "clocks-one-value": lambda e, a: one_value_block(e, a),
    "clocks-invariance": lambda e, a: invariance_block(e, a),
    "clocks-units": lambda e, a: units_block(e, a),
    "clocks-trajectory": lambda e, a: trajectory_block(e, a),
    "clocks-agreement": lambda e, a: agreement_block(e, a),
    "clocks-origin-shift": lambda e, a: shift_block(e, a),
    "clocks-records-selection": lambda e, a: records_block(e, "selection", SELECTION_TIMES),
    "clocks-records-anchors": lambda e, a: records_block(e, "anchors", ANCHOR_TIMES),
    "clocks-records-declared": lambda e, a: declared_records_block(e),
    "clocks-records-occasions": lambda e, a: occasion_records_block(e),
    "clocks-calendar-records": lambda e, a: calendar_records_block(e),
    "clocks-calendar-binding": lambda e, a: calendar_binding_block(e),
    "clocks-switch": lambda e, a: switch_block(e, a),
    "clocks-refusals": lambda e, a: refusals_block(e),
}


def plot(root, engine, names, shape, size, path):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    figure, axes = plt.subplots(*shape, figsize=size)
    for axis, name in zip(axes.flat, names):
        section, oracle, control, control_name, system = SYSTEMS[name]
        data = engine[section][name]
        eta, times = data["eta"], data["time"]
        start, stop = math.floor(times[0]), math.ceil(times[-1])
        fine = [start + i * 0.02 for i in range(1, int((stop - start) / 0.02) + 1)]
        axis.plot(fine, [oracle(t, eta).c[0] for t in fine], color=dashboard_style.TEAL,
                  linewidth=1.6, label="closed form")
        if control is not None:
            axis.plot(fine, [control(t, eta) for t in fine], color=dashboard_style.ORANGE,
                      linewidth=1.2, linestyle="--", label=f"wrong clock: {control_name}")
        axis.plot(times[::2], data["steppers"]["bdf"]["value"][::2], "o",
                  color=dashboard_style.PURPLE, markersize=3, label="MANTRA (bdf)")
        axis.set_title(f"{name}: {system.strip('`')}", fontsize=9)
        axis.set_xlabel("event time (h)")
        axis.set_ylabel("amount (mg)")
        axis.legend(fontsize=7)
        axis.grid(True)
    figure.tight_layout()
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(root / path)
    plt.close(figure)


def plot_errors(root, agreement):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    figure, axis = plt.subplots(figsize=(13, 4.4))
    names = list(SYSTEMS)
    keys = [("value", "bdf"), ("d1", "bdf"), ("value", "rodas4"), ("d1", "rodas4"),
            ("d2", None), ("d3", None), ("d4", None)]
    width = 0.8 / len(keys)
    colors = dashboard_style.SERIES + [dashboard_style.TEXT_MUTED, dashboard_style.TEXT_LIGHT]
    for index, ((order, stepper), color) in enumerate(zip(keys, colors)):
        values = [agreement[n]["steppers"][stepper][order] if stepper else agreement[n]["higher"][order]
                  for n in names]
        label = f"{order} ({stepper})" if stepper else f"{order} (default integrator)"
        axis.bar([i + index * width for i in range(len(names))], [max(v, 1e-16) for v in values],
                 width, color=color, label=label)
        axis.plot([i + index * width for i in range(len(names))],
                  [TOLERANCE[order]] * len(names), "_", color=color, markersize=12)
    axis.set_yscale("log")
    axis.set_xticks([i + width * (len(keys) - 1) / 2 for i in range(len(names))], names)
    axis.set_ylabel("largest error / largest |amount|")
    axis.set_title("Engine against the closed forms (ticks: the stated tolerance)")
    axis.legend(fontsize=7, ncol=len(keys), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    axis.grid(axis="y")
    figure.tight_layout()
    figure.savefig(root / ERRORS_FIGURE)
    plt.close(figure)


def plot_switch(root, engine):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    names = ["jump", "kink", "smoothed_jump", "spread_dose"]
    figure, axes = plt.subplots(2, 4, figsize=(17, 6.5))
    for column, name in enumerate(names):
        oracle, system = SWITCHES[name]
        data = engine["switch"][name]
        eta_t, times = data["eta"][1], data["time"]
        fine = [i * 0.02 for i in range(1, 1201)]
        exact = [oracle(t, eta_t).derivatives() for t in fine]
        tau = switch_rates(eta_t)[1].c[0]
        for row, (order, label, values) in enumerate([
            (1, "dA / d ETA_T", data["steppers"]["bdf"]["d1"]),
            (2, "d2A / d ETA_T2", data["d2"]),
        ]):
            axis = axes[row][column]
            axis.plot(fine, [e[order] for e in exact], color=dashboard_style.TEAL,
                      linewidth=1.6, label="closed form")
            axis.plot(times[::2], values[::2], "o", color=dashboard_style.PURPLE, markersize=3,
                      label="MANTRA (bdf)")
            axis.axhline(0.0, color=dashboard_style.ORANGE, linestyle="--", linewidth=1.2,
                         label="instant held as data")
            axis.axvline(tau, color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle=":")
            axis.set_title(f"{name}: {label}", fontsize=9)
            axis.set_xlabel("event time (h)")
            axis.legend(fontsize=7)
            axis.grid(True)
    figure.suptitle("Derivatives along ETA_T across the instant T = 6 exp(ETA_T) (dotted)",
                    fontsize=10)
    figure.tight_layout()
    figure.savefig(root / SWITCH_FIGURE)
    plt.close(figure)


def plot_prehistory(root, engine):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    data = engine["signed"]["prehistory"]
    eta = data["eta"]
    fine = [-60.0 + i * 0.05 for i in range(1, 1761)]
    figure, axis = plt.subplots(figsize=(11, 4.2))
    axis.plot(fine, [prehistory(t, eta).c[0] for t in fine], color=dashboard_style.TEAL,
              linewidth=1.6, label="scipy reference")
    axis.plot(fine, [prehistory_age_from_origin(t, eta) for t in fine],
              color=dashboard_style.ORANGE, linewidth=1.2, linestyle="--",
              label="wrong clock: the age counted from the origin")
    axis.plot(fine, [prehistory_state_from_origin(t, eta) for t in fine],
              color=dashboard_style.TEXT_MUTED, linewidth=1.2, linestyle=":",
              label="wrong timeline: the state started at the origin")
    axis.plot(data["time"][::2], data["steppers"]["bdf"]["value"][::2], "o",
              color=dashboard_style.PURPLE, markersize=2.5, label="MANTRA (bdf)")
    axis.axvline(0.0, color=dashboard_style.TEXT_MUTED, linewidth=0.8)
    axis.set_xlabel("event time (d); birth and the state start at -60 d, the origin at 0")
    axis.set_ylabel("amount (mg)")
    axis.set_title("Signed prehistory: a prior course before the origin, maturation from birth",
                   fontsize=10)
    axis.legend(fontsize=7)
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(root / PREHISTORY_FIGURE)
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
        if committed != json.loads(json.dumps(agreement)):
            raise SystemExit(f"{AGREEMENT} is not what {ENGINE} compares to; run clocks_evidence.py")
        if rendered != text:
            raise SystemExit(f"{readme} is not what its reports render to; run clocks_evidence.py")
        return
    (root / AGREEMENT).write_bytes((json.dumps(agreement, indent=2) + "\n").encode())
    readme.write_bytes(rendered.encode())
    plot(root, engine, FIRST_FIGURE, (2, 2), (11, 7), CURVES_FIGURE)
    plot(root, engine, DECLARED, (2, 2), (11, 7), DECLARED_FIGURE)
    plot_errors(root, agreement)
    plot_switch(root, engine)
    plot_prehistory(root, engine)


if __name__ == "__main__":
    main()
