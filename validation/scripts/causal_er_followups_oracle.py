"""Independent estimators of the issue #338 follow-ups, on the person-interval table MANTRA reports.

Nothing here calls MANTRA; the discrete-time pieces reuse `causal_er_oracle.py`'s transition and
hazard fits (SciPy maximum likelihood, IRLS). Each function has the plausible wrong
implementation a test must catch beside it:

* `dynamic_gformula`: a dynamic exposure rule read on the interval's mediator after it is drawn;
  `lagged=True` reads it on the previous interval's mediator (the rule applied before the draw).
* `competing_gformula`: cause-specific hazards with the competing event decided first in each
  interval, the total effect and the controlled direct effect; `blind=True` treats the competing
  event as censoring and reports the result as the total effect.
* `ipcw_gformula`: stabilized inverse-probability-of-censoring weights from a logistic dropout
  model on the biomarker, with the declared log-odds shift for a subject whose next interval
  holds the event; `weighted=False` ignores dropout.
* `ice`: the sequential-regression estimators of a binned or shifted regime from a normal exposure
  density and quasi-binomial outcome regressions: `"aipw"`, `"tmle"` and the plain plug-in
  `"plugin"` (no augmentation and no targeting, the wrong implementation under a misspecified
  outcome regression).
"""

import numpy as np
from scipy import special, stats

import causal_er_oracle as base

FLOOR = base.FLOOR


def table(rows):
    """`causal_er_oracle.table` with the competing indicator, the censoring weight, the dose arm and
    the subject's end state."""
    t = base.table(rows)
    rows = [r for r in rows if r["exposure"] is not None]
    t["competing"] = np.array([float(r.get("competing_event", False)) for r in rows])
    t["weight"] = np.array([1.0 if r.get("censoring_weight") is None else r["censoring_weight"] for r in rows])
    t["arm"] = np.array([r["baseline"].get("ARM", np.nan) for r in rows])
    return t


def expit(x):
    return special.expit(x)


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def irls(x, y, w=None, iterations=200):
    """Weighted logistic (quasi-binomial) regression by IRLS; `y` may be fractional."""
    w = np.ones_like(y) if w is None else w
    beta = np.zeros(x.shape[1])
    for _ in range(iterations):
        p = expit(x @ beta)
        ww = w * p * (1 - p)
        h = x.T @ (ww[:, None] * x) + 1e-10 * np.eye(x.shape[1])
        step = np.linalg.solve(h, x.T @ (w * (y - p)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-11:
            break
    return beta


def fit_hazard_weighted(t, use, w):
    x = np.column_stack([np.ones(use.sum()), t["e"][use], t["b"][use]])
    return irls(x, t["event"][use], w[use])


def fit_transition_weighted(t, w):
    """The oracle's maximum-likelihood transition with row weights."""
    from scipy.optimize import minimize
    e_lag = base.lagged(t, "e")
    b_lag = base.lagged(t, "b")
    use = ~np.isnan(b_lag) & ~np.isnan(t["b"]) & ~np.isnan(e_lag)
    y, b0, e, bl, ww = t["b"][use], t["b0"][use], e_lag[use], b_lag[use], w[use]

    def nll(z):
        kb, ie50, sigma = np.exp(z)
        mu = base.transition_mean((kb, ie50), b0, e, bl)
        s = sigma * np.abs(mu)
        return np.sum(ww * (np.log(s) + 0.5 * ((y - mu) / s) ** 2))

    z = minimize(nll, np.log([0.3, 2.0, 0.3]), method="BFGS", options={"gtol": 1e-9}).x
    z = minimize(nll, z, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000}).x
    return tuple(np.exp(z))


# --- dynamic regimes -------------------------------------------------------------------------


def rule_exposure(regime, b):
    fired = b < regime["threshold"] if regime["comparison"] == "lt" else b > regime["threshold"]
    return np.where(fired, regime["then"], regime["baseline"]), fired


def dynamic_gformula(t, regimes, n_intervals, draws, rng, lagged=False):
    """Cumulative risk by interval per regime (`{id: [..]}`), the rule read on the interval's
    mediator after it is drawn (`lagged=True`: on the previous interval's, with the baseline level
    in the first interval)."""
    kb, ie50, sigma = base.fit_transition(t)
    a0, ae, ab = base.fit_hazard(t)
    b0, b1 = base.baselines(t)
    n = b0.size
    z = rng.standard_normal((n, draws, n_intervals - 1))
    out, fired_out = {}, {}
    for regime in regimes:
        b = np.repeat(b1[:, None], draws, axis=1)
        survival = np.ones((n, draws))
        e_prev = np.full((n, draws), regime["baseline"])
        risk, fired_frac = [], []
        for i in range(n_intervals):
            if i > 0:
                mu = base.transition_mean((kb, ie50), b0[:, None], e_prev, b)
                b_new = np.maximum(mu + sigma * np.abs(mu) * z[:, :, i - 1], FLOOR)
            else:
                b_new = b
            if lagged:
                e, fired = (np.full((n, draws), regime["baseline"]), np.zeros((n, draws), bool)) if i == 0 else rule_exposure(regime, b)
            else:
                e, fired = rule_exposure(regime, b_new)
            b = b_new
            survival = survival * (1.0 - expit(a0 + ae * e + ab * b))
            risk.append(float(np.mean(1.0 - survival)))
            fired_frac.append(float(np.mean(fired)))
            e_prev = e
        out[regime["id"]] = risk
        fired_out[regime["id"]] = fired_frac
    return {"curves": out, "fired": fired_out}


# --- competing events ------------------------------------------------------------------------


def competing_gformula(t, levels, n_intervals, draws, rng, blind=False):
    """Per level: the primary event's cumulative incidence (`total_effect`), the competing event's
    (`competing`) and the controlled direct effect (`cde`), the competing event decided first in
    each interval. `blind=True` treats the competing event as censoring and reports
    `1 - prod(1 - q)` as the total effect."""
    kb, ie50, sigma = base.fit_transition(t)
    ended_by_competing = t["competing"] > 0
    use = ~np.isnan(t["b"]) & (np.ones_like(ended_by_competing) if blind else ~ended_by_competing)
    a0, ae, ab = fit_hazard_weighted(t, use, np.ones(t["event"].size))
    if not blind:
        x = np.column_stack([np.ones(t["b"].size), t["b"]])
        d0, db = irls(x, t["competing"])
    b0, b1 = base.baselines(t)
    n = b0.size
    z = rng.standard_normal((n, draws, n_intervals - 1))
    out = {}
    for e in levels:
        b = np.repeat(b1[:, None], draws, axis=1)
        s = np.ones((n, draws))
        ci_p = np.zeros((n, draws))
        ci_c = np.zeros((n, draws))
        cde = np.ones((n, draws))
        total, comp, direct = [], [], []
        for i in range(n_intervals):
            if i > 0:
                mu = base.transition_mean((kb, ie50), b0[:, None], e, b)
                b = np.maximum(mu + sigma * np.abs(mu) * z[:, :, i - 1], FLOOR)
            q = expit(a0 + ae * e + ab * b)
            r = np.zeros_like(q) if blind else expit(d0 + db * b)
            ci_c = ci_c + s * r
            ci_p = ci_p + s * (1 - r) * q
            s = s * (1 - r) * (1 - q)
            cde = cde * (1 - q)
            total.append(float(np.mean(ci_p)))
            comp.append(float(np.mean(ci_c)))
            direct.append(float(np.mean(1 - cde)))
        out[e] = {"total_effect": total, "competing": comp, "cde": direct}
    return out


# --- informative censoring -------------------------------------------------------------------


def dropout_rows(t, n_intervals):
    """Per row: 1 where the row is the subject's last and the subject left without an event before
    the horizon."""
    n_rows = t["event"].size
    last = np.r_[t["subject"][1:] != t["subject"][:-1], True]
    ended = (t["event"] > 0) | (t["competing"] > 0)
    dropped = last & ~ended & (t["interval"] < n_intervals)
    return dropped.astype(float), last, n_rows


def ipcw_weights(t, n_intervals, delta=0.0):
    """Stabilized weights `prod_{j<k} (1 - pbar_j) / (1 - p_j)` from a logistic dropout model on the
    biomarker, `p_j` shifted by `delta` on the log-odds scale where the next interval's row holds
    the primary event."""
    dropped, last, n_rows = dropout_rows(t, n_intervals)
    x = np.column_stack([np.ones(n_rows), t["b"]])
    c0, cb = irls(x, dropped)
    marginal = np.array([dropped[t["interval"] == k + 1].mean() if np.any(t["interval"] == k + 1) else 0.0
                         for k in range(n_intervals)])
    next_event = np.r_[t["event"][1:], 0.0] * (~last).astype(float)
    p = expit(c0 + cb * t["b"] + delta * next_event)
    w = np.ones(n_rows)
    cumulative = 1.0
    for i in range(n_rows):
        if i > 0 and t["subject"][i] == t["subject"][i - 1]:
            cumulative *= (1 - marginal[t["interval"][i - 1] - 1]) / (1 - p[i - 1])
        else:
            cumulative = 1.0
        w[i] = cumulative
    return w, (c0, cb)


def ipcw_gformula(t, levels, n_intervals, draws, rng, delta=0.0, weighted=True):
    """The g-formula with every fit weighted by the stabilized censoring weights at shift `delta`."""
    w = ipcw_weights(t, n_intervals, delta)[0] if weighted else np.ones(t["event"].size)
    kb, ie50, sigma = fit_transition_weighted(t, w)
    use = ~np.isnan(t["b"])
    a0, ae, ab = fit_hazard_weighted(t, use, w)
    b0, b1 = base.baselines(t)
    n = b0.size
    z = rng.standard_normal((n, draws, n_intervals - 1))
    out = {}
    for e in levels:
        b = np.repeat(b1[:, None], draws, axis=1)
        s = np.ones((n, draws))
        for i in range(n_intervals):
            if i > 0:
                mu = base.transition_mean((kb, ie50), b0[:, None], e, b)
                b = np.maximum(mu + sigma * np.abs(mu) * z[:, :, i - 1], FLOOR)
            s = s * (1 - expit(a0 + ae * e + ab * b))
        out[e] = float(np.mean(1 - s))
    return out


# --- doubly robust estimators ----------------------------------------------------------------


def _subjects(t, n_intervals):
    """Per subject: its rows (indices), event interval (1-based or None), censored flag."""
    out = []
    for s in np.unique(t["subject"]):
        rows = np.flatnonzero(t["subject"] == s)
        events = rows[t["event"][rows] > 0]
        event_interval = int(t["interval"][events[0]]) if events.size else None
        competing = rows[t["competing"][rows] > 0]
        ended = event_interval is not None or competing.size > 0
        censored = not ended and rows.size < n_intervals
        out.append({"rows": rows, "event": event_interval, "censored": censored})
    return out


def fit_density(t, rows):
    """`E ~ N(g0 + gb B + gl E_lag1, sigma^2)` (the first interval's lag 0) by least squares on
    `rows`, the additive-normal law MANTRA's request declares."""
    e_lag = base.lagged(t, "e")
    e_lag = np.where(np.isnan(e_lag), 0.0, e_lag)
    x = _density_design(t, e_lag, rows)
    beta, *_ = np.linalg.lstsq(x, t["e"][rows], rcond=None)
    resid = t["e"][rows] - x @ beta
    return beta, float(np.sqrt(np.mean(resid ** 2))), e_lag


def _density_design(t, e_lag, rows):
    return np.column_stack([np.ones(rows.size), t["b"][rows], e_lag[rows]])


def density_moments(t, beta, e_lag, rows):
    """The mean of every row's exposure law (its standard deviation is `sigma`)."""
    return _density_design(t, e_lag, rows) @ beta


def ice(t, n_intervals, regime, estimator="tmle", floor=0.05, with_biomarker=True, m=None):
    """The sequential-regression estimate of a regular regime at horizon `m` (default the last
    interval). `regime` is `{"kind": "bin", "lower", "upper"}` or `{"kind": "shift", "delta"}`.
    Returns `(psi, standard_error)`."""
    m = n_intervals if m is None else m
    subjects = _subjects(t, n_intervals)
    n = len(subjects)
    all_rows = np.arange(t["event"].size)
    beta, sigma, e_lag = fit_density(t, all_rows)
    mu_all = density_moments(t, beta, e_lag, all_rows)
    # Cumulative clever weights and regime membership per subject and interval.
    weights = np.zeros((m, n))
    in_regime = np.zeros((m, n), dtype=bool)
    for s, sub in enumerate(subjects):
        cumulative = 1.0
        for k in range(m):
            if sub["rows"].size <= k or (sub["event"] is not None and sub["event"] <= k):
                continue
            row = sub["rows"][k]
            a, mu = t["e"][row], mu_all[row]
            sd = sigma
            if regime["kind"] == "bin":
                if a < regime["lower"] or a > regime["upper"]:
                    r = 0.0
                else:
                    p = stats.norm.cdf((regime["upper"] - mu) / sd) - stats.norm.cdf((regime["lower"] - mu) / sd)
                    r = 1.0 / max(p, floor)
            else:
                d = regime["delta"]
                r = np.exp(-0.5 * (((a - d - mu) / sd) ** 2 - ((a - mu) / sd) ** 2))
                r = min(r, 1.0 / floor)
            cumulative *= r
            in_regime[k, s] = r > 0
            weights[k, s] = cumulative
    # Administrative censoring: inverse marginal uncensored proportions.
    cumulative_uncensored = 1.0
    for k in range(m):
        at_risk = known = 0
        for sub in subjects:
            if sub["rows"].size <= k or (sub["event"] is not None and sub["event"] <= k + 1):
                continue
            at_risk += 1
            if k + 1 == m or sub["rows"].size > k + 1:
                known += 1
        c = 1.0 if at_risk == 0 else known / at_risk
        cumulative_uncensored /= c
        weights[k] *= cumulative_uncensored
    q_next = np.array([1.0 if (sub["event"] is not None and sub["event"] <= m) else (0.0 if sub["rows"].size >= m else np.nan)
                       for sub in subjects])
    residual = np.zeros(n)
    for k in reversed(range(m)):
        active = np.array([s for s, sub in enumerate(subjects)
                           if sub["rows"].size > k and (sub["event"] is None or sub["event"] > k)], dtype=int)
        target = np.array([1.0 if subjects[s]["event"] == k + 1 else q_next[s] for s in active])
        rows = np.array([subjects[s]["rows"][k] for s in active])

        def design(rows, shift=0.0):
            cols = [np.ones(rows.size), t["interval"][rows].astype(float)]
            if with_biomarker:
                cols.append(t["b"][rows])
            if regime["kind"] == "shift":
                cols.append(t["e"][rows] + shift)
            return np.column_stack(cols)

        train = in_regime[k, active] & ~np.isnan(target)
        # `q_nat` is the regression at the observed exposure (the fluctuation and the residual read
        # it); `q_k` at the regime's exposure (the next pseudo-outcome). They coincide for a bin.
        q_nat = np.full(n, np.nan)
        q_k = np.full(n, np.nan)
        if train.sum() == 0:
            raise ValueError(f"no training row at interval {k + 1}")
        y = target[train]
        if np.all(y <= 1e-12) or np.all(y >= 1 - 1e-12):
            q_nat[active] = q_k[active] = 1.0 if np.all(y >= 1 - 1e-12) else 0.0
        else:
            coef = irls(design(rows[train]), y)
            q_nat[active] = expit(design(rows) @ coef)
            q_k[active] = expit(design(rows, regime.get("delta", 0.0) if regime["kind"] == "shift" else 0.0) @ coef)
        if estimator == "tmle":
            eps = 0.0
            for _ in range(100):
                known = ~np.isnan(target)
                w = weights[k, active][known]
                p = expit(logit(q_nat[active][known]) + eps)
                score = np.sum(w * (target[known] - p))
                curvature = np.sum(w * p * (1 - p))
                if abs(score) <= 1e-10 * max(w.sum(), 1.0) or curvature <= 0:
                    break
                step = np.clip(score / curvature, -5, 5)
                eps += step
                if abs(step) < 1e-14:
                    break
            q_nat[active] = expit(logit(q_nat[active]) + eps)
            q_k[active] = expit(logit(q_k[active]) + eps)
        known = ~np.isnan(target)
        residual[active[known]] += weights[k, active][known] * (target[known] - q_nat[active][known])
        new_next = np.full(n, np.nan)
        for s, sub in enumerate(subjects):
            if sub["event"] is not None and sub["event"] <= k:
                new_next[s] = 1.0
            elif s in set(active.tolist()):
                new_next[s] = q_k[s]
        q_next = new_next
    plug_in = float(np.mean(q_next))
    correction = float(np.mean(residual))
    psi = plug_in if estimator in ("tmle", "plugin") else plug_in + correction
    influence = q_next + residual - psi
    se = float(np.std(influence, ddof=1) / np.sqrt(n))
    return psi, se
