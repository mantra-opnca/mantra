"""The reference for `validation/tte_processes` (issue #401): the marginal law of each event process
written by hand, an independent path simulator, and the estimators its predictive checks use.

One hazard serves every arm: `h_i(t) = H0 exp(eta_i) (1 + G t)` with `eta_i ~ N(0, OMEGA)`, where `t`
is time since the state start, or since the subject's last event on a gap clock. With
`W0(t) = H0 (t + G t^2 / 2)` every subject's marginal likelihood is a sum of terms

    M(k, W) = E[exp(k eta) exp(-exp(eta) W)],

one integral over a normal density, taken here by the trapezoid rule on a wide uniform grid, whose
error for such an integrand is below rounding. Nothing is shared with the production path, which
integrates the hazard as a state of the subject's ODE and takes the marginal by adaptive
Gauss-Hermite quadrature at a searched mode.

The estimates of the reference are its own: a Nelder-Mead search polished by BFGS on the logarithms.
"""

import math

import numpy as np
from scipy.optimize import minimize

ARMS = ("entrant", "origin", "recurrent_total", "recurrent_gap", "assessed", "causes")
# The variance is estimated only where a subject can have several events; one event per subject
# says almost nothing about a frailty's variance beside a free hazard shape.
ESTIMATES_OMEGA = {"recurrent_total", "recurrent_gap"}
TRUTH = {"H0": 0.08, "G": 0.1, "OMEGA": 0.6}
FOLLOW_UP = 20.0
VISITS = np.array([2.0, 4.0, 7.0, 11.0, 16.0, 20.0])
VISIT_JITTER = 0.5


def follow_up_end(arm):
    """The end of follow-up the arm's events declare: the last visit may come late, and an event
    found after the declared end is refused."""
    return FOLLOW_UP + VISIT_JITTER if arm == "assessed" else FOLLOW_UP


_GRID = np.linspace(-9.0, 9.0, 721)
_WEIGHT = np.exp(-0.5 * _GRID**2) / math.sqrt(2 * math.pi) * (_GRID[1] - _GRID[0])


def w0(theta, t):
    return theta["H0"] * (t + 0.5 * theta["G"] * t * t)


def rate(theta, t):
    return theta["H0"] * (1.0 + theta["G"] * t)


def moment(theta, k, w):
    """`M(k, W)` for arrays `k` and `w`."""
    eta = math.sqrt(theta["OMEGA"]) * _GRID
    k, w = np.broadcast_arrays(np.atleast_1d(k).astype(float), np.atleast_1d(w).astype(float))
    return np.exp(k[:, None] * eta - np.exp(eta) * w[:, None]) @ _WEIGHT


# --- the independent simulator -----------------------------------------------------------------


def crossing(theta, target):
    """The time at which `W0` reaches `target`: the positive root of a quadratic."""
    h0, g = theta["H0"], theta["G"]
    return (-1.0 + math.sqrt(1.0 + 2.0 * g * target / h0)) / g


def simulate(arm, subjects, rng, theta=TRUTH, redrawn_frailty=False):
    """One data set: a list of subjects, each a dict of its entry, visits, events and causes.
    `redrawn_frailty` is the wrong recurrence that gives every event a new random effect."""
    sd = math.sqrt(theta["OMEGA"])
    out = []
    for _ in range(subjects):
        eta = sd * rng.standard_normal()
        entry = 0.0
        if arm in ("entrant", "origin"):
            entry = max(0.0, float(rng.uniform(-2.0, 10.0)))
        start = w0(theta, entry)
        if arm == "origin":
            # Drawn from the origin population and kept only when event-free at entry.
            while rng.exponential() < math.exp(eta) * start:
                eta = sd * rng.standard_normal()
        subject = {"entry": entry, "events": [], "cause": None, "visits": None}
        if arm in ("recurrent_total", "recurrent_gap"):
            t, w = 0.0, 0.0
            while True:
                jump = rng.exponential() / math.exp(eta)
                if arm == "recurrent_total":
                    w += jump
                    t = crossing(theta, w)
                else:
                    t += crossing(theta, jump)
                if t > FOLLOW_UP:
                    break
                subject["events"].append(t)
                if redrawn_frailty:
                    eta = sd * rng.standard_normal()
        else:
            t = crossing(theta, start + rng.exponential() / math.exp(eta))
            if arm == "assessed":
                jitter = VISITS + rng.uniform(-VISIT_JITTER, VISIT_JITTER, VISITS.size)
                kept = rng.uniform(size=VISITS.size) > 0.15
                visits = jitter[kept] if kept.any() else jitter[-1:]
                subject["visits"] = [float(v) for v in visits]
                after = [v for v in subject["visits"] if v >= t]
                before = [v for v in subject["visits"] if v < t]
                subject["window"] = (
                    (before[-1] if before else 0.0),
                    (after[0] if after else math.inf),
                )
            elif t <= FOLLOW_UP:
                subject["events"].append(t)
                if arm == "causes":
                    share = theta["G"] * t / (1.0 + theta["G"] * t)
                    subject["cause"] = 2 if rng.uniform() < share else 1
        out.append(subject)
    return out


# --- likelihoods -------------------------------------------------------------------------------


def nll(arm, data, theta, wrong=None):
    """The exact marginal negative log-likelihood, or a named wrong one."""
    entry = np.array([s["entry"] for s in data])
    if arm == "assessed":
        low = np.array([s["window"][0] for s in data])
        high = np.array([s["window"][1] for s in data])
        found = np.isfinite(high)
        if wrong == "event_at_the_upper_visit":
            value = np.where(found, high, low)
            like = moment(theta, found.astype(float), w0(theta, value))
            like = like * np.where(found, rate(theta, value), 1.0)
        else:
            like = moment(theta, 0, w0(theta, low))
            like[found] -= moment(theta, 0, w0(theta, high[found]))
        return -np.log(like).sum()
    counts = np.array([len(s["events"]) for s in data], dtype=float)
    if arm.startswith("recurrent"):
        window, log_rate = [], 0.0
        gap = arm == "recurrent_gap" and wrong != "total_clock"
        for s in data:
            times = np.array(s["events"])
            starts = np.concatenate([[0.0], times])
            if gap:
                gaps = np.diff(np.concatenate([starts, [FOLLOW_UP]]))
                window.append(w0(theta, gaps).sum())
                log_rate += np.log(rate(theta, gaps[:-1])).sum()
            else:
                total = w0(theta, FOLLOW_UP)
                if wrong == "summed_first_event_terms":
                    total += w0(theta, times).sum()
                window.append(total)
                log_rate += np.log(rate(theta, times)).sum()
        return -np.log(moment(theta, counts, np.array(window))).sum() - log_rate
    last = np.array([s["events"][0] if s["events"] else FOLLOW_UP for s in data])
    window = w0(theta, last)
    hazard = rate(theta, last)
    if arm == "causes":
        drug = np.array([s["cause"] == 2 for s in data])
        shares = theta["G"] * last / (1.0 + theta["G"] * last)
        if wrong == "cumulative_shares":
            shares = 0.5 * theta["G"] * last / (1.0 + 0.5 * theta["G"] * last)
        hazard = hazard * np.where(drug, shares, 1.0 - shares)
    normalizer = 0.0
    if arm == "entrant" and wrong != "ignored_entry":
        window = window - w0(theta, entry)
    if arm == "origin":
        if wrong == "unselected_frailty":
            window = window - w0(theta, entry)
        elif wrong != "ignored_entry":
            normalizer = np.log(moment(theta, 0, w0(theta, entry))).sum()
    like = moment(theta, counts, window)
    return normalizer - np.log(like).sum() - np.log(hazard[counts > 0]).sum()


WRONG = {
    "entrant": "ignored_entry",
    "origin": "unselected_frailty",
    "recurrent_total": "summed_first_event_terms",
    "recurrent_gap": "total_clock",
    "assessed": "event_at_the_upper_visit",
    "causes": "cumulative_shares",
}


def names(arm):
    return ["H0", "G"] + (["OMEGA"] if arm in ESTIMATES_OMEGA else [])


def estimate(arm, data, wrong=None):
    """The reference's own maximum-likelihood estimate."""
    free = names(arm)

    def objective(x):
        theta = {**TRUTH, **dict(zip(free, np.exp(x)))}
        value = nll(arm, data, theta, wrong)
        return value if math.isfinite(value) else 1e12

    start = np.log([TRUTH[name] for name in free])
    bounds = [(s - 12.0, s + 4.0) for s in start]
    coarse = minimize(objective, start, method="Nelder-Mead", bounds=bounds,
                      options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
    fine = minimize(objective, coarse.x, method="L-BFGS-B", bounds=bounds,
                    options={"ftol": 1e-14, "gtol": 1e-7})
    best = fine if fine.fun <= coarse.fun else coarse
    return dict(zip(free, (float(v) for v in np.exp(best.x)))), float(best.fun)


# --- predictive-check estimators ---------------------------------------------------------------


def observed_curve(arm, data, times):
    """Kaplan-Meier with entry, Aalen-Johansen by cause, or the mean cumulative count."""
    last = [s["events"][0] if s["events"] and arm in ("entrant", "origin", "causes")
            else FOLLOW_UP for s in data]
    marks = sorted({t for s in data for t in s["events"]})
    survival, count, incidence = 1.0, 0.0, {1: 0.0, 2: 0.0}
    steps = []
    for t in marks:
        risk = sum(1 for s, end in zip(data, last) if s["entry"] < t <= end)
        here = [s for s in data if t in s["events"]]
        for cause in incidence:
            incidence[cause] += survival * sum(s["cause"] == cause for s in here) / risk
        survival *= 1.0 - len(here) / risk
        count += len(here) / risk
        steps.append((t, survival, count, dict(incidence)))
    out = []
    for t in times:
        before = [s for s in steps if s[0] <= t]
        _, s, c, f = before[-1] if before else (0.0, 1.0, 0.0, {1: 0.0, 2: 0.0})
        out.append({"event_free": s, "count": c, "background": f[1], "drug": f[2]})
    return out


def turnbull_bounds(data, times, steps=400000, gap=1e-10):
    """The interval-censored maximum-likelihood curve as (lower, upper) at each time, iterated until
    the optimality condition of the concave log-likelihood holds to `gap`."""
    low = np.array([s["window"][0] for s in data])
    high = np.array([s["window"][1] for s in data])
    ends = sorted([(v, 1) for v in set(low)] + [(v, 0) for v in set(high)])
    cells = [(a[0], b[0]) for a, b in zip(ends, ends[1:]) if a[1] == 1 and b[1] == 0]
    after, by = np.array(cells).T
    inside = ((low[:, None] <= after) & (by <= high[:, None])).astype(float)
    mass = np.full(len(cells), 1.0 / len(cells))
    for _ in range(steps):
        gain = inside.T @ (1.0 / (inside @ mass)) / len(data)
        if gain.max() - 1.0 < gap:
            return [(1.0 - mass[after < t].sum(), 1.0 - mass[by <= t].sum()) for t in times]
        mass = mass * gain
    raise RuntimeError("the interval-censored likelihood was not solved")
