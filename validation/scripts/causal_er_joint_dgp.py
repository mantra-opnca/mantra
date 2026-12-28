"""A continuous-time joint PK-biomarker-event process for the joint-model route (issue #338).

The process is independent of MANTRA (NumPy only). Each subject receives an intravenous bolus at the
start of every unit interval unless the biomarker interrupts it (the same `expit(gamma_0 + gamma_b
(1 - B))` interruption as the discrete process). Concentration follows a one-compartment closed form
between doses; the biomarker is an indirect response integrated in continuous time,

    dB/dt = KB (B0_i / (1 + C(t) / IE50) - B),      B(0) = B0_i,

and the event hazard is log-linear in the concentration and the biomarker,

    h(t) = H0 exp(BE (C(t) - 1) + BB (1 - B(t))),

integrated along the trajectory; the event time is the first time the cumulative hazard reaches an
exponential draw. A constant intervention `e` sets `C(t) = e` in both equations (the exposure the
joint route's intervention package reads as the covariate `E`). Truth under `e` is each subject's
`1 - exp(-H_e(t))` at the grid boundaries, averaged over the sampled trial: deterministic given the
subject's latent baseline biomarker `B0_i = B0 exp(eta_B0)`, so it carries no Monte Carlo error.
The latent baseline is what the joint route must integrate over: the risk of the typical subject
differs from the population's by the curvature of the hazard in the biomarker, and the plausible
wrong implementation that plugs the typical subject in (`joint_gformula(..., ignore_latent=True)`)
misses it.

The observed data are the concentration at the sampling times of the design (`rich`: three per
interval; `weak`: one at `t = 0.5`), the biomarker at every boundary of the finest grid, and the
event time or the end of follow-up. `events_document` writes the joint fit's records (observations
of `CONC`, `BIO` and `EVT`, the `FU` covariate) and, for the grid width asked, the discrete
g-formula's series `B` and `R` at that grid's boundaries, so one trial serves the joint route and the
discrete-time estimate on every grid.
"""

from dataclasses import dataclass, field

import numpy as np

HORIZON = 10
SUBSTEPS = 40  # per unit interval
WIDTHS = (1.0, 0.5, 0.25)
LEVELS = (0.5, 1.0, 1.5, 2.0, 2.5)

PARAM = {
    "cl": 10.0, "v": 14.4, "cl_lsd": 0.3, "v_lsd": 0.1,
    "kb": 0.3, "ie50": 1.2, "b0_lmu": 0.0, "b0_lsd": 0.5,
    "h0": 0.05, "be": 0.5, "bb": 1.0,
    "gamma_0": -2.0, "gamma_b": 2.0,
    "a_low": 20.0, "a_high": 40.0, "a_frac": 0.5,
    "c_sd": 0.15, "b_sd": 0.10,
}
DESIGNS = {
    "rich": tuple(k / 2.001 for k in range(3)),
    "weak": (0.5,),
}


@dataclass
class Trial:
    b0: np.ndarray
    cl: np.ndarray
    v: np.ndarray
    dose: np.ndarray
    time: np.ndarray                        # the fine time grid, [HORIZON * SUBSTEPS + 1]
    concentration: np.ndarray               # natural course, [n, time]
    biomarker: np.ndarray                   # natural course, [n, time]
    cumulative_hazard: np.ndarray           # natural course, [n, time]
    interrupted: np.ndarray                 # [n, HORIZON]
    event_time: np.ndarray                  # [n], inf when censored at the horizon
    truth: dict = field(default_factory=dict)        # level -> [n, time] cumulative risk
    biomarker_noise: np.ndarray = None      # [n, time] multiplicative observation noise


def _hazard(p, c, b):
    return p["h0"] * np.exp(p["be"] * (c - 1.0) + p["bb"] * (1.0 - b))


def _cumulative(h, dt):
    out = np.zeros_like(h)
    out[:, 1:] = np.cumsum(0.5 * (h[:, 1:] + h[:, :-1]) * dt, axis=1)
    return out


def simulate(n, rng, param=None, levels=LEVELS):
    """`n` subjects under the natural course and every constant level of `levels`."""
    p = dict(PARAM) if param is None else dict(param)
    dt = 1.0 / SUBSTEPS
    time = np.arange(HORIZON * SUBSTEPS + 1) * dt
    b0 = np.exp(rng.normal(p["b0_lmu"], p["b0_lsd"], n))
    cl = p["cl"] * np.exp(rng.normal(0.0, p["cl_lsd"], n))
    v = p["v"] * np.exp(rng.normal(0.0, p["v_lsd"], n))
    kb = np.full(n, p["kb"])
    n_low = int(round(n * p["a_frac"]))
    dose = rng.permutation(np.r_[np.full(n_low, p["a_low"]), np.full(n - n_low, p["a_high"])])
    k = cl / v
    # The natural course, one interval at a time: the dose decision reads the biomarker at the
    # interval start, so the biomarker is integrated interval by interval.
    c = np.zeros((n, time.size))
    c_pre = np.zeros((n, HORIZON))
    b = np.empty((n, time.size))
    b[:, 0] = b0
    interrupted = np.zeros((n, HORIZON), dtype=bool)
    amount = np.zeros(n)
    for i in range(HORIZON):
        s = i * SUBSTEPS
        if i > 0:
            pi = 1.0 / (1.0 + np.exp(-(p["gamma_0"] + p["gamma_b"] * (1.0 - b[:, s]))))
            interrupted[:, i] = rng.random(n) < pi
        # The concentration an observation at the interval's start reads before the dose: the
        # shared node of `c` holds the post-dose value (what the biomarker and hazard read).
        c_pre[:, i] = amount / v
        amount = amount + np.where(interrupted[:, i], 0.0, dose)
        local = time[s:s + SUBSTEPS + 1] - time[s]
        c[:, s:s + SUBSTEPS + 1] = (amount / v)[:, None] * np.exp(-k[:, None] * local[None, :])
        # Integrate from the interval's actual start value (the first node of the segment is
        # shared with the previous segment).
        seg = _rk4_from(b[:, s], b0, kb, p["ie50"], c[:, s:s + SUBSTEPS + 1], dt)
        b[:, s:s + SUBSTEPS + 1] = seg
        amount = amount * np.exp(-k)
    cumulative = _cumulative(_hazard(p, c, b), dt)
    target = -np.log(rng.random(n))
    event_time = np.full(n, np.inf)
    for j in range(n):
        hit = np.flatnonzero(cumulative[j] >= target[j])
        if hit.size:
            t1 = hit[0]
            h0, h1 = cumulative[j, t1 - 1], cumulative[j, t1]
            event_time[j] = time[t1 - 1] + dt * (target[j] - h0) / (h1 - h0)
    trial = Trial(b0, cl, v, dose, time, c, b, cumulative, interrupted, event_time)
    trial.biomarker_noise = 1.0 + p["b_sd"] * rng.standard_normal((n, time.size))
    # The concentration as observed: continuous from the left at a dose instant, so an observation
    # just before a dose reads the pre-dose value (the shared node of `c` is the post-dose one).
    trial.concentration_observed = c.copy()
    trial.concentration_observed[:, np.arange(HORIZON) * SUBSTEPS] = c_pre
    for level in levels:
        ce = np.full((n, time.size), float(level))
        be = _rk4_from(b0, b0, kb, p["ie50"], ce, dt)
        trial.truth[level] = 1.0 - np.exp(-_cumulative(_hazard(p, ce, be), dt))
    return trial


def _rk4_from(start, b0, kb, ie50, c, dt):
    n, m = c.shape
    b = np.empty((n, m))
    b[:, 0] = start
    for t in range(m - 1):
        c0, c1 = c[:, t], c[:, t + 1]
        cm = np.sqrt(np.maximum(c0 * c1, 0.0))
        f = lambda bt, ct: kb * (b0 / (1.0 + ct / ie50) - bt)  # noqa: E731
        k1 = f(b[:, t], c0)
        k2 = f(b[:, t] + 0.5 * dt * k1, cm)
        k3 = f(b[:, t] + 0.5 * dt * k2, cm)
        k4 = f(b[:, t] + dt * k3, c1)
        b[:, t + 1] = b[:, t] + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return b


def node(t):
    """Index of time `t` on the fine grid."""
    i = int(round(t * SUBSTEPS))
    assert abs(i / SUBSTEPS - t) < 1e-9, f"{t} is not a node of the fine grid"
    return i


def truth_curve(trial, width):
    """Per level: the mean cumulative risk at the boundaries of the grid of `width` (excluding 0)."""
    boundaries = np.arange(1, int(round(HORIZON / width)) + 1) * width
    return {level: [float(np.mean(r[:, node(t)])) for t in boundaries] for level, r in trial.truth.items()}


def subject_ids(n):
    return [f"S{j + 1:04d}" for j in range(n)]


def events_document(trial, design, width, p=None):
    """The observed trial as a `mantra.events/v1alpha5` document for grid `width`.

    Per subject: `B0` (the observed baseline biomarker) and `FU` (the horizon) as covariates at 0, a dose record at every interval
    start unless interrupted, `CONC` observations at the design's times while followed, `BIO`
    observations and the series `B` at every boundary of the grid while followed, the series `R` at
    each boundary (1 at the boundary that starts the interval of the event), and the `EVT`
    observation at the event time or its right censoring at the horizon. Follow-up ends at the
    event or at the horizon.
    """
    p = dict(PARAM) if p is None else p
    n = trial.b0.size
    boundaries = np.arange(0, int(round(HORIZON / width))) * width
    offsets = DESIGNS[design]
    records = []
    row = 0
    orders = {}
    rng = np.random.default_rng([int(trial.b0.size), int(1000 * trial.b0[0]) & 0xFFFF, 7])

    def add(record, ordered=False):
        nonlocal row
        record["source_row"] = row
        row += 1
        if ordered:
            key = (record["subject"], record["time"])
            record["order"] = orders.get(key, 0)
            orders[key] = record["order"] + 1
        else:
            record["order"] = None
        records.append(record)

    for j, sid in enumerate(subject_ids(n)):
        end = trial.event_time[j]
        baseline = max(float(trial.biomarker[j, 0] * trial.biomarker_noise[j, 0]), 1e-3)
        add({"subject": sid, "time": 0.0, "kind": "covariate_value", "covariate": "B0",
             "value": baseline}, ordered=True)
        add({"subject": sid, "time": 0.0, "kind": "covariate_value", "covariate": "FU",
             "value": float(HORIZON)}, ordered=True)
        for t in boundaries:
            if t > end:
                break
            t = float(t)
            observed = float(trial.biomarker[j, node(t)] * trial.biomarker_noise[j, node(t)])
            observed = max(observed, 1e-3)
            add({"subject": sid, "time": t, "kind": "series_event", "series": "B", "value": observed},
                ordered=True)
            add({"subject": sid, "time": t, "kind": "series_event", "series": "R",
                 "value": 1.0 if t <= end < t + width else 0.0}, ordered=True)
            add({"subject": sid, "time": t, "kind": "observation", "endpoint": "BIO", "value": observed},
                ordered=True)
        for i in range(HORIZON):
            t = float(i)
            if t > end:
                break
            if not trial.interrupted[j, i]:
                add({"subject": sid, "time": t, "kind": "dose", "administration": "iv",
                     "amount": float(trial.dose[j])}, ordered=True)
            for off in offsets:
                ts = t + off
                if ts > end or (design == "weak" and i > 0):
                    continue
                c_true = float(np.interp(ts, trial.time, trial.concentration_observed[j]))
                if off == 0.0:
                    # The record at the interval's start is ordered after the dose: post-dose.
                    c_true = float(trial.concentration[j, node(ts)])
                value = c_true * (1.0 + p["c_sd"] * rng.standard_normal())
                add({"subject": sid, "time": ts, "kind": "observation", "endpoint": "CONC",
                     "value": max(value, 1e-4)}, ordered=off == 0.0)
        if np.isfinite(end):
            add({"subject": sid, "time": float(end), "kind": "observation", "endpoint": "EVT",
                 "value": float(end)})
        else:
            # Right-censored at the horizon: without this record the subject's survival to the
            # horizon would score nothing and the hazard would be read too high.
            add({"subject": sid, "time": float(HORIZON), "kind": "censored_observation", "endpoint": "EVT",
                 "direction": "right", "uloq": float(HORIZON)})
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [
            {"id": "B", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "R", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
             "missingness": {"policy": "forbidden"}},
        ],
        "covariates": [
            {"id": "B0", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "FU", "value": {"type": "numeric", "unit": "h", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
        ],
        "records": records,
    }


def joint_gformula(estimates, n, levels, draws, rng, width=1.0, ignore_latent=False):
    """An independent implementation of the joint route's g-formula from the fitted joint model's
    estimates (`{"B0", "omega_b0", "KB", "IE50", "H0", "BE", "BB"}`): for each of `n` subjects and
    each draw, `B0_i = B0 exp(eta)` with `eta ~ N(0, omega_b0)` (zero when `ignore_latent`, the
    plausible wrong implementation that plugs the typical subject in), the biomarker integrated
    under `C = e` and the hazard integrated along it. Returns per level the mean cumulative risk at
    the grid boundaries."""
    dt = 1.0 / SUBSTEPS
    time = np.arange(HORIZON * SUBSTEPS + 1) * dt
    boundaries = np.arange(1, int(round(HORIZON / width)) + 1) * width
    p = {"h0": estimates["H0"], "be": estimates["BE"], "bb": estimates["BB"]}
    out = {}
    eta = np.zeros((draws, n)) if ignore_latent else rng.normal(0.0, np.sqrt(estimates["omega_b0"]), (draws, n))
    kb = np.full(n, estimates["KB"])
    for level in levels:
        ce = np.full((n, time.size), float(level))
        acc = np.zeros(len(boundaries))
        for k in range(draws):
            b0 = estimates["B0"] * np.exp(eta[k])
            be = _rk4_from(b0, b0, kb, estimates["IE50"], ce, dt)
            risk = 1.0 - np.exp(-_cumulative(_hazard(p, ce, be), dt))
            acc += np.array([np.mean(risk[:, node(t)]) for t in boundaries])
        out[level] = (acc / draws).tolist()
    return out
