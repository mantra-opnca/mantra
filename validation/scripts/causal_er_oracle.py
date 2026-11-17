"""Independent estimators of the causal exposure-response study (issue #281).

Everything here reads the person-interval table MANTRA reports (`outputs.person_interval_rows`),
so every method sees the same imputed exposures, as in the paper (SI B). Nothing calls MANTRA:

* `gformula`: an independent parametric g-formula (SciPy maximum likelihood of the transition, or
  the paper's `gnls` estimator; IRLS for the hazard; NumPy Monte Carlo).
* `comparators`: the paper's eight naive exposure-response estimators (SI D), on functions.R's
  `fit_logistic` / `fit_pooled_logistic`.
* two wrong implementations a test must catch: the mediator frozen at its first value
  (conditioning on it, not marginalizing over its history), and a transition fitted on the
  current interval's exposure (the dose is given after the biomarker is read).
"""

import numpy as np
from scipy import special
from scipy.optimize import least_squares, minimize

FLOOR = 0.001


def table(rows):
    """Arrays of the report's person-interval rows, in subject then interval order."""
    rows = [r for r in rows if r["exposure"] is not None]
    ids = sorted({r["subject"] for r in rows})
    index = {s: i for i, s in enumerate(ids)}
    return {
        "subject": np.array([index[r["subject"]] for r in rows]),
        "interval": np.array([r["interval"] for r in rows]),
        "event": np.array([float(r["event"]) for r in rows]),
        "e": np.array([r["exposure"] for r in rows]),
        "b": np.array([np.nan if r["mediators"]["B"] is None else r["mediators"]["B"] for r in rows]),
        "b0": np.array([r["baseline"]["B0"] for r in rows]),
        "n_subjects": len(ids),
    }


def lagged(t, column):
    """`column` of the previous interval of the same subject (NaN at interval 1)."""
    out = np.full_like(t[column], np.nan)
    same = t["subject"][1:] == t["subject"][:-1]
    out[1:][same] = t[column][:-1][same]
    return out


def irls_logistic(x, y, iterations=100):
    """Logistic regression by iteratively reweighted least squares."""
    beta = np.zeros(x.shape[1])
    for _ in range(iterations):
        eta = x @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1.0 - p)
        step = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


def expit(x):
    return special.expit(x)


def transition_mean(theta, b0, e_lag, b_lag):
    kb, ie50 = theta
    decay = np.exp(-kb)
    return (1.0 - decay) * b0 / (1.0 + e_lag / ie50) + decay * b_lag


def fit_transition(t, method="ml", exposure="lag"):
    """`(kb, ie50, sigma)` of the indirect-response transition with a proportional error."""
    e_driver = lagged(t, "e") if exposure == "lag" else t["e"]
    b_lag = lagged(t, "b")
    use = ~np.isnan(b_lag) & ~np.isnan(t["b"]) & ~np.isnan(e_driver)
    y, b0, e, bl = t["b"][use], t["b0"][use], e_driver[use], b_lag[use]
    if method == "ml":
        def nll(z):
            kb, ie50, sigma = np.exp(z)
            mu = transition_mean((kb, ie50), b0, e, bl)
            s = sigma * np.abs(mu)
            return np.sum(np.log(s) + 0.5 * ((y - mu) / s) ** 2)
        start = np.log([0.3, 2.0, 0.3])
        z = minimize(nll, start, method="BFGS", options={"gtol": 1e-9}).x
        z = minimize(nll, z, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000}).x
        return tuple(np.exp(z))
    # gnls with varPower(fixed = 1): generalized least squares with weights 1 / mu^2 iterated, sigma
    # the root mean squared standardized residual.
    weights = 1.0 / np.maximum(y, 1e-6)
    z = np.log([0.3, 2.0])
    for _ in range(50):
        fit = least_squares(lambda z: (y - transition_mean(np.exp(z), b0, e, bl)) * weights, z)
        mu = transition_mean(np.exp(fit.x), b0, e, bl)
        new = 1.0 / np.abs(mu)
        z = fit.x
        if np.max(np.abs(new - weights) / weights) < 1e-10:
            break
        weights = new
    mu = transition_mean(np.exp(z), b0, e, bl)
    sigma = np.sqrt(np.mean(((y - mu) / mu) ** 2))
    return (*np.exp(z), sigma)


def fit_hazard(t):
    use = ~np.isnan(t["b"])
    x = np.column_stack([np.ones(use.sum()), t["e"][use], t["b"][use]])
    return irls_logistic(x, t["event"][use])


def baselines(t):
    first = t["interval"] == 1
    return t["b0"][first], t["b"][first]


def gformula(t, levels, n_intervals, draws, rng, transition="ml", frozen=False, exposure="lag"):
    """Cumulative risk by interval per level, `[level][interval]`, and the per-subject horizon
    risks `[level][subject, draw]` for the Monte Carlo error."""
    kb, ie50, sigma = fit_transition(t, transition, exposure)
    a0, ae, ab = fit_hazard(t)
    b0, b1 = baselines(t)
    n = b0.size
    z = rng.standard_normal((n, draws, n_intervals - 1))
    curves, horizon = [], []
    for e in levels:
        b = np.repeat(b1[:, None], draws, axis=1)
        survival = np.ones((n, draws))
        risk = []
        for i in range(n_intervals):
            if i > 0 and not frozen:
                mu = transition_mean((kb, ie50), b0[:, None], e, b)
                b = np.maximum(mu + sigma * np.abs(mu) * z[:, :, i - 1], FLOOR)
            survival = survival * (1.0 - expit(a0 + ae * e + ab * b))
            risk.append(float(np.mean(1.0 - survival)))
        curves.append(risk)
        horizon.append(1.0 - survival)
    return {"curves": curves, "horizon": horizon, "transition": (kb, ie50, sigma), "hazard": (a0, ae, ab)}


def comparators(t, levels, n_intervals, ss_interval=4):
    """The paper's eight naive estimators: cumulative risk at the horizon per level, at the median
    baseline biomarker (functions.R `fit_logistic`, `fit_pooled_logistic`)."""
    ids = np.unique(t["subject"])
    first = t["interval"] == 1
    per = {
        "R": np.array([t["event"][t["subject"] == s].max() for s in ids]),
        "B0": t["b0"][first],
        "Early": t["e"][first],
        "TAE": np.array([t["e"][t["subject"] == s].mean() for s in ids]),
        "SS": np.array([
            (t["e"][(t["subject"] == s) & (t["interval"] == ss_interval)][:1].tolist() or [np.nan])[0]
            for s in ids
        ]),
    }
    b0_median = np.median(per["B0"])
    out = {}
    for metric in ("Early", "SS", "TAE"):
        keep = ~np.isnan(per[metric])
        x = np.column_stack([np.ones(keep.sum()), per[metric][keep], per["B0"][keep]])
        beta = irls_logistic(x, per["R"][keep])
        out[f"Logistic ({metric})"] = [float(expit(beta[0] + beta[1] * e + beta[2] * b0_median)) for e in levels]
    dummies = np.eye(n_intervals)[t["interval"] - 1]
    subject_metric = {m: per[m][t["subject"]] for m in ("Early", "SS", "TAE")}
    for metric in ("Early", "SS", "TAE", "TV", "AdjTV"):
        if metric in ("TV", "AdjTV"):
            exposure = t["e"]
        else:
            exposure = subject_metric[metric]
        columns = [exposure]
        if metric != "TV":
            columns.append(t["b0"])
        intervals = list(range(n_intervals))
        keep = np.ones_like(exposure, dtype=bool)
        if metric == "SS":
            intervals = [i for i in intervals if i + 1 >= ss_interval]
            keep = (t["interval"] >= ss_interval) & ~np.isnan(exposure)
        x = np.column_stack(columns + [dummies[:, i] for i in intervals])[keep]
        beta = irls_logistic(x, t["event"][keep])
        name = {"TV": "TV Survival", "AdjTV": "Adj. TV Survival"}.get(metric, f"Survival ({metric})")
        risks = []
        for e in levels:
            linear = np.full(n_intervals, -np.inf)
            base = beta[0] * e + (beta[1] * b0_median if metric != "TV" else 0.0)
            offset = 1 if metric == "TV" else 2
            for j, i in enumerate(intervals):
                linear[i] = base + beta[offset + j]
            risks.append(float(1.0 - np.prod(1.0 - expit(linear))))
        out[name] = risks
    return out


def psi_at(t, transition, hazard, levels, n_intervals, z):
    """The horizon risk per level at given nuisance values, with the standard normals `z`
    (`[subject, draw, interval - 1]`) held fixed: the g-functional a delta method differentiates."""
    kb, ie50, sigma = transition
    a0, ae, ab = hazard
    b0, b1 = baselines(t)
    out = []
    for e in levels:
        b = np.repeat(b1[:, None], z.shape[1], axis=1)
        survival = np.ones_like(b)
        for i in range(n_intervals):
            if i > 0:
                mu = transition_mean((kb, ie50), b0[:, None], e, b)
                b = np.maximum(mu + sigma * np.abs(mu) * z[:, :, i - 1], FLOOR)
            survival = survival * (1.0 - expit(a0 + ae * e + ab * b))
        out.append(float(np.mean(1.0 - survival)))
    return np.array(out)
