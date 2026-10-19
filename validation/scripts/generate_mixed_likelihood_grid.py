#!/usr/bin/env python3
"""Third-party reference grid for the mixture / inflation likelihoods (issue #82, stage 5).

Writes validation/mixed_likelihoods/fixtures/scipy_grid.json: for each named scenario of
crates/mantra-engine/tests/support/mixed_likelihood_grid.rs, the natural-scale mixture probability (or
density, beside an atom) built from scipy.stats components and scipy.special.softmax weights, and the
mixture mean. The Rust test compares the production expressions to this file, so a shared mistake
with the in-repo oracle cannot pass. Component parametrisations use Stan's names; the scipy mapping
is written out per scenario. Deterministic; scipy/numpy versions are recorded.
"""
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import special, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/mixed_likelihoods/fixtures/scipy_grid.json"


def expit(x):
    return float(special.expit(x))


class Atom:
    def __init__(self, value):
        self.value = value

    def mass(self, y):
        return 1.0 if y == self.value else 0.0

    def mean(self):
        return self.value


class Comp:
    """A scipy frozen distribution, discrete or continuous, with an optional hurdle."""

    def __init__(self, dist, exclude=(), atoms=(), shift=0.0):
        self.dist, self.exclude, self.atoms, self.shift = dist, tuple(exclude), tuple(atoms), shift
        self.discrete = hasattr(dist, "pmf")

    def _f(self, y):
        x = y - self.shift
        return self.dist.pmf(x) if self.discrete else self.dist.pdf(x)

    def mass(self, y):
        if y in self.exclude or (not self.discrete and y in self.atoms):
            return 0.0
        f = self._f(y)
        if not np.isfinite(f):
            return 0.0
        return f / (1.0 - sum(self._f(v) for v in self.exclude))

    def mean(self):
        m = float(self.dist.mean()) + self.shift
        if not self.exclude:
            return m
        removed = sum(self._f(v) for v in self.exclude)
        first = sum(v * self._f(v) for v in self.exclude)
        return (m - first) / (1.0 - removed)


def mixture(components, logits):
    w = special.softmax(np.array(logits, dtype=float))
    def prob(y):
        return float(sum(wk * c.mass(y) for wk, c in zip(w, components)))
    def mean():
        return float(sum(wk * c.mean() for wk, c in zip(w, components)))
    return prob, mean


def beta_mean_precision(mu, kappa):
    return stats.beta(mu * kappa, (1 - mu) * kappa)


counts = [float(k) for k in range(17)]
cases = []


def add(name, prob_mean, ys):
    prob, mean = prob_mean
    p = [prob(y) for y in ys]
    assert all(v > 0 for v in p), name
    cases.append({"scenario": name, "y": ys, "logp": [float(np.log(v)) for v in p], "mean": mean()})


# zero_inflated_poisson: Poisson(lambda = exp(pred)), atom 0 with logit = -0.7
lam = 3.2
add("zero_inflated_poisson", mixture([Comp(stats.poisson(lam)), Atom(0.0)], [0.0, -0.7]), counts)

# zero_inflated_negative_binomial: NegBinomial2(mu, phi) is scipy nbinom(n = phi, p = phi / (phi + mu))
mu, phi = 5.0, 4.0
add("zero_inflated_negative_binomial",
    mixture([Comp(stats.nbinom(phi, phi / (phi + mu))), Atom(0.0)], [0.0, -0.4]), counts)

# hurdle_poisson: Poisson with 0 excluded, atom 0 with logit = 0.3
lam = 2.4
add("hurdle_poisson", mixture([Comp(stats.poisson(lam), exclude=(0.0,)), Atom(0.0)], [0.0, 0.3]), counts)

# zero_one_inflated_beta: BetaProportion(mu, kappa) is beta(mu kappa, (1 - mu) kappa); atoms 0 and 1
atoms = (0.0, 1.0)
add("zero_one_inflated_beta",
    mixture([Comp(beta_mean_precision(0.4, 6.0), atoms=atoms), Atom(0.0), Atom(1.0)], [0.0, -1.2, -0.5]),
    [0.0, 0.05, 0.2, 0.4, 0.55, 0.8, 0.95, 1.0])

# zero_inflated_beta_singular: alpha = 0.6 < 1, density singular at 0
add("zero_inflated_beta_singular",
    mixture([Comp(beta_mean_precision(0.1, 6.0), atoms=(0.0,)), Atom(0.0)], [0.0, -0.6]),
    [0.0, 0.001, 0.02, 0.1, 0.3, 0.7, 0.95])

# cub: ShiftedBinomial(n = 4, theta) is 1 + binom(4, theta); DiscreteUniform(1, 5) is randint(1, 6)
theta = expit(np.log(0.3 / 0.7))
add("cub", mixture([Comp(stats.binom(4, theta), shift=1.0), Comp(stats.randint(1, 6))], [0.0, -0.9]),
    [1.0, 2.0, 3.0, 4.0, 5.0])

# inflation_rising_with_prediction: Poisson(exp(pred)); logit = a + b * pred, pred = ln 3
pred = float(np.log(3.0))
add("inflation_rising_with_prediction",
    mixture([Comp(stats.poisson(np.exp(pred))), Atom(0.0)], [0.0, -1.0 + 0.4 * pred]), counts)

# inflation_log_prediction: Poisson(pred); logit = a + b * ln(pred), pred = 3.5
pred = 3.5
add("inflation_log_prediction",
    mixture([Comp(stats.poisson(pred)), Atom(0.0)], [0.0, 0.5 - 0.9 * float(np.log(pred))]), counts)

# zero_inflated_lognormal: Lognormal(mu, sigma) is lognorm(s = sigma, scale = exp(mu)); atom 0
add("zero_inflated_lognormal",
    mixture([Comp(stats.lognorm(0.6, scale=float(np.exp(0.2))), atoms=(0.0,)), Atom(0.0)], [0.0, -0.8]),
    [0.0, 0.15, 0.4, 0.9, 1.5, 3.0, 7.0])

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes((json.dumps({
    "schema": "mantra.mixed-likelihood-grid/v1",
    "generator": "validation/scripts/generate_mixed_likelihood_grid.py",
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "cases": cases,
}, indent=1, allow_nan=False) + "\n").encode())
print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} scenarios")
