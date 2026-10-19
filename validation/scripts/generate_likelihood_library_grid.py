#!/usr/bin/env python3
"""Third-party reference grid for the built-in distribution library (issue #82).

Writes validation/likelihood_library/fixtures/scipy_grid.json: for every library family, several
parameter sets and an observation grid with scipy.stats' log-density/log-mass, log-CDF where the
family has a closed-form CDF, and the mean and variance. The Rust tests compare MANTRA's production
expressions, the independent `mantra-reference` oracle and the samplers against this file, so a
scipy-vs-MANTRA disagreement cannot be a shared mistake. Parameters use Stan's names and
parametrisation; the scipy mapping for each family is written out below.

Deterministic: no randomness, and the scipy/numpy versions are recorded in the output.
"""
import json
import pathlib
import sys

import numpy as np
import mpmath as mp
import scipy
from scipy import special, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/likelihood_library/fixtures/scipy_grid.json"


def grid(lo, hi, n=9):
    return [float(v) for v in np.linspace(lo, hi, n)]


def ints(lo, hi):
    return [float(v) for v in range(lo, hi + 1)]


# family -> list of (parameters in Stan order as a dict, observation grid, scipy frozen distribution
#                    or callables for families scipy lacks)
def frozen(family, p):
    """scipy frozen distribution with Stan parametrisation `p`, or None for ordered_logistic."""
    if family == "normal":
        return stats.norm(p["mu"], p["sigma"])
    if family == "student_t":
        return stats.t(p["nu"], loc=p["mu"], scale=p["sigma"])
    if family == "cauchy":
        return stats.cauchy(p["mu"], p["sigma"])
    if family == "double_exponential":
        return stats.laplace(p["mu"], p["sigma"])
    if family == "logistic":
        return stats.logistic(p["mu"], p["sigma"])
    if family == "gumbel":
        return stats.gumbel_r(p["mu"], p["beta"])
    if family == "skew_normal":
        return stats.skewnorm(p["alpha"], loc=p["xi"], scale=p["omega"])
    if family == "lognormal":
        return stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"]))
    if family == "gamma":
        return stats.gamma(p["alpha"], scale=1.0 / p["beta"])
    if family == "gamma_mean":
        return stats.gamma(p["alpha"], scale=p["mu"] / p["alpha"])
    if family == "inv_gamma":
        return stats.invgamma(p["alpha"], scale=p["beta"])
    if family == "chi_square":
        return stats.chi2(p["nu"])
    if family == "exponential":
        return stats.expon(scale=1.0 / p["beta"])
    if family == "weibull":
        return stats.weibull_min(p["alpha"], scale=p["sigma"])
    if family == "weibull_ph":
        # h(t) = lambda k t^(k-1) is scipy's weibull_min with scale lambda^(-1/k).
        return stats.weibull_min(p["k"], scale=p["lambda"] ** (-1.0 / p["k"]))
    if family == "gompertz":
        # h(t) = lambda exp(gamma t): scipy's gompertz(c, scale=s) has hazard (c / s) exp(x / s).
        return stats.gompertz(p["lambda"] / p["gamma"], scale=1.0 / p["gamma"])
    if family == "log_logistic":
        return stats.fisk(p["beta"], scale=p["alpha"])
    if family == "frechet":
        return stats.invweibull(p["alpha"], scale=p["sigma"])
    if family == "rayleigh":
        return stats.rayleigh(scale=p["sigma"])
    if family == "pareto":
        return stats.pareto(p["alpha"], scale=p["y_min"])
    if family == "beta":
        return stats.beta(p["alpha"], p["beta"])
    if family == "beta_proportion":
        return stats.beta(p["mu"] * p["kappa"], (1 - p["mu"]) * p["kappa"])
    if family == "poisson":
        return stats.poisson(p["lambda"])
    if family == "neg_binomial_2":
        return stats.nbinom(p["phi"], p["phi"] / (p["phi"] + p["mu"]))
    if family == "binomial":
        return stats.binom(int(p["n"]), p["theta"])
    if family == "bernoulli":
        return stats.bernoulli(p["theta"])
    if family == "beta_binomial":
        return stats.betabinom(int(p["n"]), p["alpha"], p["beta"])
    if family == "geometric":
        # scipy's geom counts trials (support 1..); Stan-style failures y = k - 1.
        return stats.geom(p["p"], loc=-1)
    if family == "shifted_binomial":
        return stats.binom(int(p["n"]), p["theta"], loc=1)
    if family == "discrete_uniform":
        return stats.randint(int(p["lower"]), int(p["upper"]) + 1)
    if family == "ordered_logistic":
        # scipy has no ordered-logistic; its finite-pmf `rv_discrete` supplies the CDF/SF by
        # scipy's own cumulative sums, independent of production's cutpoint-indexed `expit` form.
        K = 2 + sum(1 for key in p if key.startswith("d"))
        ks = np.arange(1, K + 1)
        return stats.rv_discrete(values=(ks, [np.exp(ordered_logistic_logpmf(p, k)) for k in ks]))
    return None


def skew_normal_mass(p, y, left):
    """`ln P(Y < y)` (`left`) or `ln P(Y > y)` of a skew-normal by 30-digit tanh-sinh quadrature of
    its density over positive pieces, so a deep tail keeps full relative accuracy. scipy's own
    skewnorm `logcdf`/`logsf` lose digits there (it computes `Phi - 2 T`), so the reference values
    for this family are not scipy's."""
    mp.mp.dps = 30
    xi, om, al = (mp.mpf(str(p[k])) for k in ("xi", "omega", "alpha"))
    dens = lambda t: 2 / om * mp.npdf((t - xi) / om) * mp.ncdf(al * (t - xi) / om)
    y = mp.mpf(y)
    # Breakpoints cluster geometrically at the threshold, where a deep-tail integrand is peaked,
    # and the location `xi`, where the bulk is.
    offsets = [0] + [0.002 * 1.25**k for k in range(60) if 0.002 * 1.25**k < 40] + [40]
    sign = -1 if left else 1
    pieces = sorted({y + sign * o * om for o in offsets} | ({xi} if min(y, y + sign * 40 * om) < xi < max(y, y + sign * 40 * om) else set()))
    return float(mp.log(mp.quad(dens, pieces)))


def mp_mass_between(p, lo, hi):
    """`P(lo < Y < hi)` of a skew-normal by the same quadrature (a positive integral, not `F(hi) - F(lo)`)."""
    mp.mp.dps = 30
    xi, om, al = (mp.mpf(str(p[k])) for k in ("xi", "omega", "alpha"))
    dens = lambda t: 2 / om * mp.npdf((t - xi) / om) * mp.ncdf(al * (t - xi) / om)
    pieces = [mp.mpf(lo) + (mp.mpf(hi) - mp.mpf(lo)) * i / 16 for i in range(17)]  # moderate tails only
    return float(mp.quad(dens, pieces))


def ordered_logistic_logpmf(p, y):
    cuts = [p["c1"]]
    j = 2
    while f"d{j}" in p:
        cuts.append(cuts[-1] + p[f"d{j}"])
        j += 1
    k = int(y)
    K = len(cuts) + 1
    cdf = lambda i: special.expit(cuts[i] - p["eta"])
    if k == 1:
        return float(np.log(cdf(0)))
    if k == K:
        return float(np.log(1 - cdf(K - 2)))
    return float(np.log(cdf(k - 1) - cdf(k - 2)))


CASES = {
    "normal": [({"mu": 0.4, "sigma": 1.3}, grid(-3, 4))],
    "student_t": [({"nu": 4.5, "mu": 0.3, "sigma": 1.7}, grid(-6, 6)), ({"nu": 30.0, "mu": -1.0, "sigma": 0.6}, grid(-3, 1))],
    "cauchy": [({"mu": 0.3, "sigma": 1.4}, grid(-8, 8))],
    "double_exponential": [({"mu": -0.2, "sigma": 0.9}, grid(-4, 3))],
    "logistic": [({"mu": 0.5, "sigma": 1.2}, grid(-5, 6))],
    "gumbel": [({"mu": 0.5, "beta": 1.4}, grid(-2, 8))],
    "skew_normal": [({"xi": 0.2, "omega": 1.3, "alpha": 3.0}, grid(-2, 5)), ({"xi": 0.0, "omega": 0.8, "alpha": -2.0}, grid(-3, 2)), ({"xi": -0.5, "omega": 1.1, "alpha": 0.6}, grid(-4, 4)), ({"xi": 0.0, "omega": 1.0, "alpha": 8.0}, grid(-2, 4))],
    "lognormal": [({"mu": 0.3, "sigma": 0.6}, grid(0.2, 5))],
    "gamma": [({"alpha": 2.5, "beta": 1.4}, grid(0.2, 6)), ({"alpha": 0.7, "beta": 0.9}, grid(0.1, 4))],
    "gamma_mean": [({"mu": 3.0, "alpha": 4.0}, grid(0.5, 9))],
    "inv_gamma": [({"alpha": 3.2, "beta": 2.1}, grid(0.2, 4))],
    "chi_square": [({"nu": 4.0}, grid(0.3, 12)), ({"nu": 1.5}, grid(0.1, 5))],
    "exponential": [({"beta": 0.8}, grid(0.05, 6))],
    "weibull": [({"alpha": 1.7, "sigma": 2.2}, grid(0.2, 6)), ({"alpha": 0.8, "sigma": 1.1}, grid(0.1, 4))],
    "weibull_ph": [({"lambda": 0.4, "k": 1.6}, grid(0.2, 6)), ({"lambda": 0.9, "k": 0.7}, grid(0.1, 4))],
    "gompertz": [({"lambda": 0.15, "gamma": 0.4}, grid(0.2, 8)), ({"lambda": 0.5, "gamma": 1.3}, grid(0.1, 3))],
    "log_logistic": [({"alpha": 2.5, "beta": 3.2}, grid(0.3, 8)), ({"alpha": 1.2, "beta": 0.8}, grid(0.1, 6))],
    "frechet": [({"alpha": 2.4, "sigma": 1.6}, grid(0.4, 8))],
    "rayleigh": [({"sigma": 1.3}, grid(0.2, 5))],
    "pareto": [({"y_min": 1.5, "alpha": 2.3}, grid(1.6, 7))],
    "beta": [({"alpha": 2.2, "beta": 3.1}, grid(0.05, 0.95)), ({"alpha": 0.7, "beta": 0.9}, grid(0.05, 0.95))],
    "beta_proportion": [({"mu": 0.35, "kappa": 6.0}, grid(0.05, 0.95))],
    "poisson": [({"lambda": 3.4}, ints(0, 12)), ({"lambda": 42.0}, ints(20, 65))],
    "neg_binomial_2": [({"mu": 6.0, "phi": 2.5}, ints(0, 25)), ({"mu": 1.2, "phi": 8.0}, ints(0, 8))],
    "binomial": [({"n": 12, "theta": 0.35}, ints(0, 12))],
    "bernoulli": [({"theta": 0.3}, [0.0, 1.0])],
    "beta_binomial": [({"n": 10, "alpha": 2.0, "beta": 3.5}, ints(0, 10))],
    "geometric": [({"p": 0.27}, ints(0, 14))],
    "shifted_binomial": [({"n": 6, "theta": 0.4}, ints(1, 7))],
    "discrete_uniform": [({"lower": 1, "upper": 5}, ints(1, 5))],
    "ordered_logistic": [({"eta": 0.4, "c1": -1.0, "d2": 1.1, "d3": 0.9}, ints(1, 4))],
}

# Families whose scipy CDF is a closed form MANTRA also implements for left, right and interval
# censoring (issue #82 stage 8: the incomplete-gamma/-beta families and the elementary discrete
# step functions joined the original elementary-CDF continuous families).
CENSORED = {
    "normal", "student_t", "cauchy", "double_exponential", "logistic", "gumbel", "lognormal",
    "gamma", "gamma_mean", "inv_gamma", "chi_square", "exponential", "weibull", "weibull_ph",
    "gompertz", "log_logistic", "frechet", "rayleigh", "pareto", "beta", "beta_proportion",
    "poisson", "neg_binomial_2", "binomial", "bernoulli", "geometric", "discrete_uniform",
    "skew_normal", "beta_binomial", "shifted_binomial", "ordered_logistic",
}

DISCRETE = {
    "poisson", "neg_binomial_2", "binomial", "bernoulli", "beta_binomial",
    "geometric", "shifted_binomial", "discrete_uniform", "ordered_logistic",
}


def discrete_bounds(family, params):
    """`(lower, upper)` integer support bounds for a discrete family; `upper` is `None` when the
    support is unbounded above. Used to null out a censoring entry MANTRA itself rejects as a
    domain error (an exact `P = 0` boundary: e.g. `P(Y < 0)` on a nonnegative-count family), rather
    than compare against `-inf`."""
    if family in {"poisson", "neg_binomial_2", "geometric"}:
        return 0, None
    if family in {"binomial", "beta_binomial"}:
        return 0, int(params["n"])
    if family == "shifted_binomial":
        return 1, int(params["n"]) + 1
    if family == "ordered_logistic":
        return 1, 2 + sum(1 for key in params if key.startswith("d"))
    if family == "bernoulli":
        return 0, 1
    if family == "discrete_uniform":
        return int(params["lower"]), int(params["upper"])
    raise ValueError(family)


cases = []
for family, sets in CASES.items():
    for params, ys in sets:
        d = frozen(family, params)
        discrete = family in DISCRETE
        if d is None:
            logpdf = [ordered_logistic_logpmf(params, y) for y in ys]
            # Moments of the discrete distribution from its own pmf.
            pmf = np.exp(logpdf)
            mean = float(np.sum(np.array(ys) * pmf))
            variance = float(np.sum((np.array(ys) - mean) ** 2 * pmf))
            logcdf = None
            logsf = None
            interval = None
        else:
            logpdf = [float(d.logpmf(y) if discrete else d.logpdf(y)) for y in ys]
            mean = float(d.mean())
            variance = float(d.var())
            if family in CENSORED and discrete:
                lower, upper = discrete_bounds(family, params)
                # MANTRA's contract is strict: `-ln P(Y < lloq)` and `-ln P(Y > uloq)`. scipy's
                # logcdf/logsf are the non-strict `P(Y <= y)`/`P(Y > y)`; logsf is already the
                # strict form, logcdf needs the `y - 1` shift. `None` at an exact `P = 0` boundary
                # (`y` at or below the lower support bound for logcdf, at or above the upper bound
                # for logsf) — MANTRA rejects that as a domain error rather than returning `-inf`,
                # so the Rust side checks agreement (it errors too) instead of a numeric comparison.
                with np.errstate(divide="ignore"):
                    logcdf = [None if y <= lower else float(d.logcdf(y - 1)) for y in ys]
                    logsf = [
                        None if upper is not None and y >= upper else float(d.logsf(y))
                        for y in ys
                    ]
            elif family == "skew_normal":
                logcdf = [skew_normal_mass(params, y, True) for y in ys]
                logsf = [skew_normal_mass(params, y, False) for y in ys]
            elif family in CENSORED:
                logcdf = [float(d.logcdf(y)) for y in ys]
                logsf = [float(d.logsf(y)) for y in ys]
            else:
                logcdf = None
                logsf = None
            # log P(lower <= Y < upper) on the natural scale, for pairs two grid points apart.
            # MANTRA's discrete interval contribution is `F(upper) - F(lower)` with the same strict
            # `F(x) = P(Y < x)` used for left-censoring (scipy: `cdf(x - 1)`), so it is inclusive at
            # `lower` and exclusive at `upper` -- not the continuous families' `lo < Y < hi`.
            # `log_mass` is `None` when `lo` sits at (or below) the family's exact lower support
            # boundary: `F(lo)` there needs the same shape parameter as plain left-censoring at
            # `lo`, which MANTRA rejects as a domain error (a `P = 0` boundary), independent of
            # whether the requested mass is nonzero.
            if family in CENSORED and discrete:
                lower, _ = discrete_bounds(family, params)
                with np.errstate(divide="ignore"):
                    interval = [
                        [
                            float(lo),
                            float(hi),
                            None if lo <= lower else float(np.log(d.cdf(hi - 1) - d.cdf(lo - 1))),
                        ]
                        for lo, hi in zip(ys[:-2], ys[2:])
                    ]
            elif family == "skew_normal":
                interval = [
                    [float(lo), float(hi), float(np.log(mp_mass_between(params, lo, hi)))]
                    for lo, hi in zip(ys[:-2], ys[2:])
                ]
            elif family in CENSORED:
                interval = [
                    [float(lo), float(hi), float(np.log(d.cdf(hi) - d.cdf(lo)))]
                    for lo, hi in zip(ys[:-2], ys[2:])
                ]
            else:
                interval = None
        if not (np.isfinite(mean) and np.isfinite(variance)):
            mean = None if not np.isfinite(mean) else mean
            variance = None if not np.isfinite(variance) else variance
        cases.append({
            "family": family,
            "parameters": params,
            "y": ys,
            "logpdf": logpdf,
            "logcdf": logcdf,
            "logsf": logsf,
            "interval": interval,
            "mean": mean,
            "variance": variance,
        })

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes((json.dumps({
    "schema": "mantra.likelihood-library-grid/v1",
    "generator": "validation/scripts/generate_likelihood_library_grid.py",
    "scipy": scipy.__version__,
    "numpy": np.__version__,
    "cases": cases,
}, indent=1, allow_nan=False) + "\n").encode())
print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} cases over {len(CASES)} families")
