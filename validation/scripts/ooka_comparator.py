"""The posterior-summary covariate method of Ooka et al. (Pharm Res 2026;43:2711-2720), as published,
for issue #318's comparisons (numpy and scipy only; nothing of the engine).

1. Each subject's random effects are sampled from their conditional posterior at the base fit's
   estimates by random-walk Metropolis (four chains, 2000 iterations, the first 1000 warm-up, as
   the paper's Listing S3 ran Stan), and summarized by their mean `eta_i` and covariance `W_i`.
2. A covariate model `eta_i = f(X_i; beta) + kappa_i`, `kappa_i ~ N(0, Omega_res)`, is scored by
   `sum_i log|W_i + Omega_res| + (eta_i - f)' (W_i + Omega_res)^-1 (eta_i - f)` plus the
   variance-matching penalty `lambda ||logm(Cov f + Omega_res) - logm(Omega_pop)||_F^2`, with
   `lambda` raised tenfold from 1 until the relative mismatch is within 5% (+1e-3), then refined
   once (halved if the mismatch holds, else raised by half), exactly as Listing S4 does; each
   minimization is BFGS on `beta`, an intercept per parameter and the lower Cholesky entries of
   `Omega_res`.
3. Covariates are selected stepwise by a likelihood-ratio statistic on the unpenalized score at the
   penalized estimates: forward at 3.84, backward at 6.64.

The conditional posterior is the study's closed-form one-compartment IV bolus with combined error
(`score_study_common`), so the comparator evaluates it itself. Departures from the paper: the
posterior is conditional on the base fit's estimates (the paper's Stan listing also drew the
population parameters), and the base fit is MANTRA's `LaplaceContinuous` rather than FOCEI.
"""
import math

import numpy as np
from scipy import linalg, optimize

DOSE = 100.0


def parameters(fit):
    values = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    omega = np.array(fit["model"]["random_effects"][0]["covariance"], dtype=float)
    return values, omega


def subjects_of(events):
    ids = sorted({r["subject"] for r in events["records"]})
    times = {s: [] for s in ids}
    values = {s: [] for s in ids}
    covariates = {s: {} for s in ids}
    for r in events["records"]:
        if r["kind"] == "observation":
            times[r["subject"]].append(r["time"])
            values[r["subject"]].append(r["value"])
        elif r["kind"] == "covariate_value":
            covariates[r["subject"]][r["covariate"]] = r["value"]
    return ids, times, values, covariates


def posterior_summaries(events, fit, seed, chains=4, iterations=2000, warmup=1000):
    """Each subject's posterior mean and covariance of (eta_CL, eta_V) at the base fit."""
    values, omega = parameters(fit)
    cl, v, sa, sp = values["CL"], values["V"], values["SIGMA_ADD"], values["SIGMA_PROP"]
    precision = np.linalg.inv(omega)
    ids, times, observed, _ = subjects_of(events)
    t = np.array([times[s] for s in ids])            # (n, k), equal schedules in the study
    y = np.array([observed[s] for s in ids])
    n = len(ids)
    rng = np.random.default_rng(seed)

    def log_posterior(eta):                           # eta: (n, c, 2)
        cli = cl * np.exp(eta[..., 0])[..., None]
        vi = v * np.exp(eta[..., 1])[..., None]
        mean = DOSE / vi * np.exp(-cli / vi * t[:, None, :])
        var = sa ** 2 + (sp * mean) ** 2
        loglik = -0.5 * np.sum(np.log(var) + (y[:, None, :] - mean) ** 2 / var, axis=-1)
        prior = -0.5 * np.einsum("nci,ij,ncj->nc", eta, precision, eta)
        return loglik + prior

    modes = {s["subject"]: s["eta"] for s in fit["population_evaluation"]["subjects"]}
    state = np.array([modes[s] for s in ids], dtype=float)[:, None, :] + rng.normal(0, 0.05, (n, chains, 2))
    current = log_posterior(state)
    proposal = np.repeat((0.5 * omega)[None], n, axis=0)   # (n, 2, 2), adapted in warm-up
    history = []
    draws = []
    for iteration in range(iterations):
        chol = np.linalg.cholesky(proposal + 1e-12 * np.eye(2))
        step = np.einsum("nij,ncj->nci", chol, rng.normal(size=(n, chains, 2)))
        candidate = state + step
        proposed = log_posterior(candidate)
        accept = np.log(rng.uniform(size=(n, chains))) < proposed - current
        state = np.where(accept[..., None], candidate, state)
        current = np.where(accept, proposed, current)
        if iteration < warmup:
            history.append(state.copy())
            if iteration + 1 in (200, 400, 600, 800):
                recent = np.concatenate(history[-200:], axis=1)          # (n, 200c, 2)
                centred = recent - recent.mean(axis=1, keepdims=True)
                cov = np.einsum("nki,nkj->nij", centred, centred) / (recent.shape[1] - 1)
                proposal = (2.38 ** 2 / 2) * cov + 1e-8 * np.eye(2)
        else:
            draws.append(state.copy())
    draws = np.concatenate(draws, axis=1)                                # (n, M, 2)
    means = draws.mean(axis=1)
    centred = draws - means[:, None, :]
    covariances = np.einsum("nki,nkj->nij", centred, centred) / (draws.shape[1] - 1)
    return ids, means, covariances


def logm_spd(a, eps=1e-10, jitter=1e-8):
    a = a + jitter * np.eye(a.shape[0])
    values, vectors = np.linalg.eigh(a)
    values = np.maximum(values, eps)
    return (vectors * np.log(values)) @ vectors.T


class Problem:
    """One structure: `selected[axis]` lists the design columns on that axis."""

    def __init__(self, means, covariances, columns, selected, omega_pop):
        self.means, self.covariances, self.columns = means, covariances, columns
        self.selected = selected
        self.axes = means.shape[1]
        self.log_omega_pop = logm_spd(omega_pop)
        self.omega_pop = omega_pop
        self.lengths = [1 + len(cols) for cols in selected]
        self.tril = np.tril_indices(self.axes)

    def unpack(self, p):
        fx = np.zeros_like(self.means)
        k = 0
        for a, cols in enumerate(self.selected):
            fx[:, a] = p[k]
            for j, c in enumerate(cols):
                fx[:, a] += p[k + 1 + j] * self.columns[c]
            k += self.lengths[a]
        lower = np.zeros((self.axes, self.axes))
        lower[self.tril] = p[k:]
        return fx, lower @ lower.T

    def score(self, p):
        fx, omega_res = self.unpack(p)
        total = 0.0
        for i in range(len(self.means)):
            r = linalg.cholesky(omega_res + self.covariances[i], lower=True)
            z = linalg.solve_triangular(r, self.means[i] - fx[i], lower=True)
            total += 2.0 * np.sum(np.log(np.diag(r))) + z @ z
        return total

    def penalty(self, p):
        fx, omega_res = self.unpack(p)
        return np.linalg.norm(logm_spd(np.cov(fx, rowvar=False) + omega_res) - self.log_omega_pop, "fro")

    def holds(self, p):
        relative = self.penalty(p) / np.linalg.norm(self.log_omega_pop, "fro")
        return max(0.0, relative - 0.05) < 1e-3

    def objective(self, p, lam):
        try:
            return self.score(p) + lam * self.penalty(p) ** 2
        except (linalg.LinAlgError, ValueError):
            return 1e12

    def start(self):
        lower = np.linalg.cholesky(self.omega_pop)
        return np.concatenate([np.zeros(sum(self.lengths)), lower[self.tril]])


def penalized_fit(problem):
    """Listing S4's `get_optimal_param`: the penalized estimate and its lambda."""
    p = problem.start()
    lam = 0.1
    holds = False
    rounds = 0
    while not holds and rounds < 12:
        lam *= 10.0
        p = optimize.minimize(problem.objective, p, args=(lam,), method="BFGS").x
        holds = problem.holds(p)
        rounds += 1
    best = p if holds else None
    lam = lam / 2.0 if holds else lam * 1.5
    p = optimize.minimize(problem.objective, p, args=(lam,), method="BFGS").x
    if problem.holds(p):
        best = p
    if best is None:
        best = p
    return best, lam


def stepwise(means, covariances, columns, candidates, omega_pop):
    """Forward (3.84) then backward (6.64) on the unpenalized score at the penalized estimates.

    `candidates` maps a pair name to `(axis, column index)`; returns the selected pairs and the
    number of penalized fits."""
    fits = 0
    cache = {}

    def neg2ll(pairs):
        nonlocal fits
        key = tuple(sorted(pairs))
        if key not in cache:
            selected = [[] for _ in range(means.shape[1])]
            for pair in key:
                axis, column = candidates[pair]
                selected[axis].append(column)
            problem = Problem(means, covariances, columns, selected, omega_pop)
            estimate, _ = penalized_fit(problem)
            cache[key] = problem.score(estimate)
            fits += 1
        return cache[key]

    current = []
    while True:
        base = neg2ll(current)
        best = None
        for pair in candidates:
            if pair in current:
                continue
            gain = base - neg2ll(current + [pair])
            if gain > 3.84 and (best is None or gain > best[1]):
                best = (pair, gain)
        if best is None:
            break
        current.append(best[0])
    while current:
        full = neg2ll(current)
        worst = None
        for pair in current:
            loss = neg2ll([p for p in current if p != pair]) - full
            if loss < 6.64 and (worst is None or loss < worst[1]):
                worst = (pair, loss)
        if worst is None:
            break
        current.remove(worst[0])
    return sorted(current), fits


def ooka(events, fit, seed, design):
    """The method end to end: `design` maps a pair `PARAM~COV` to `(axis, function of a
    subject's covariates)`."""
    _, omega = parameters(fit)
    ids, means, covariances = posterior_summaries(events, fit, seed)
    _, _, _, covariates = subjects_of(events)
    names = sorted(design)
    columns = [np.array([design[name][1](covariates[s]) for s in ids]) for name in names]
    candidates = {name: (design[name][0], k) for k, name in enumerate(names)}
    selected, fits = stepwise(means, covariances, columns, candidates, omega)
    return selected, fits, float(np.mean([np.trace(c) for c in covariances]))
