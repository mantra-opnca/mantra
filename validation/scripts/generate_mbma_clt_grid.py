#!/usr/bin/env python3
"""Third-party grid bounding the central-limit approximation in `mbma_truncated_summary`
(issue #206, stage 6).

Writes validation/mbma/fixtures/clt_grid.json.

`mbma_truncated_summary` scores a reported mean of the `k = n - m` retained observations as
`Ybar | m ~ N(mu_T, sigma_T^2 / k)`. Conditional on `m`, the retained observations really are i.i.d.
from the truncated normal, so the *first two moments of that statement are exact* -- the only
approximation is that the mean of `k` truncated draws is treated as normal, which it is not: the
truncated law is skewed, so `Ybar` inherits skewness `gamma_1 / sqrt(k)` and excess kurtosis
`gamma_2 / k`.

This grid measures what that costs, over a grid of censored fractions and retained counts, in the
standardised parametrisation (`mu = 0`, `sigma = 1`, threshold `c = Phi^-1(p)`) -- which loses no
generality, because the approximation's error depends on the three numbers `(alpha, k)` and a scale:

- `distribution` -- Kolmogorov-Smirnov and total-variation distance between the exact law of `Ybar`
  (`Phi^-1` inverse-CDF draws of the truncated normal, so the draw count is exact and independent of
  the censored fraction) and the normal the composite uses, each beside the *same statistic computed
  on draws from that normal itself* so the Monte Carlo noise floor is visible rather than assumed;
- `tails` -- where the approximation puts the 1st and 99th percentile of the reported mean, in units
  of its own SD;
- `estimating equation` -- the mean and Monte Carlo standard error of the approximate model's score
  at the truth. This is the decision-relevant column: because `E[Ybar | m] = mu_T` and
  `Var(Ybar | m) = sigma_T^2 / k` hold *exactly*, the approximate likelihood is a moment-matched
  quasi-likelihood whose score has mean zero for any `k` and any censored fraction, so the
  approximation costs no consistency. The grid is what makes that a measurement rather than an
  assertion;
- `information` -- what it does cost: the information equality fails. `B = Var(score)` no longer
  equals `A = E[-Hessian]`, so a standard error taken from the approximate likelihood's own curvature
  is wrong by a factor `sqrt(B/A)`. Reported per parameter, one parameter at a time.

`probes` carries, per grid point, the negative log likelihood the composite must produce for a
concrete record, split into its exact count factor and its approximate mean factor, in standardised
units. `crates/mantra-fit/examples/mbma_evidence.rs` reproduces those numbers from the production
expression tree, so what this grid bounds is pinned to what MANTRA ships rather than to a formula
written out again here.

Deterministic (seeded `default_rng`); scipy and numpy versions are recorded.
"""
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import special, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/mbma/fixtures/clt_grid.json"

# Expected censored fraction `p = Phi(alpha)`. `p = 0` is spelled as a threshold far below the mean
# rather than as -inf: the approximation is then exact, so that row *is* the grid's noise floor.
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
FLOOR = -12.0
# Retained observations behind the reported mean. `k = 2` is the smallest sample that has a mean and
# an SD at all; `k = 80` is a large arm.
RETAINED = [2, 3, 5, 10, 20, 40, 80]
DRAWS = 200_000
CHUNK = 20_000
# Where the probe records sit, in SDs of the reported mean.
PROBE_Z = [-1.5, 0.0, 1.5]
SEED = 20260922
# Finite-difference step for the score and Hessian of the approximate NLL in (mu, sigma).
STEP = 1e-3


def moments(mu, sigma, c):
    """(mean, variance, skewness, excess kurtosis) of N(mu, sigma^2) truncated to (c, inf).

    From `scipy.stats.truncnorm`, deliberately not from the inverse-Mills closed form the production
    expressions are built out of, so agreement is evidence about the formula.
    """
    a = (c - mu) / sigma
    m, v, s, k = stats.truncnorm.stats(a, np.inf, loc=mu, scale=sigma, moments="mvsk")
    return float(m), float(v), float(s), float(k)


def mean_nll(ybar, k, mu, sigma, c):
    """The mean factor's NLL, as the composite states it: `N(mu_T, sigma_T^2 / k)`."""
    mt, vt, _, _ = moments(mu, sigma, c)
    v = vt / k
    return 0.5 * np.log(2.0 * np.pi * v) + (ybar - mt) ** 2 / (2.0 * v)


def truncated_draws(rng, count, c):
    """`count` standard normals conditioned on `x > c`, by inverse CDF.

    Not rejection sampling: the cost and the draw count must not depend on the censored fraction, or
    the heavily-censored rows of the grid would be the noisiest ones.
    """
    below = special.ndtr(c)
    return special.ndtri(below + rng.random(count) * (1.0 - below))


def reported_means(rng, k, c):
    """`DRAWS` reported means, each the average of `k` draws from the truncated law."""
    out = np.empty(DRAWS)
    for start in range(0, DRAWS, CHUNK):
        rows = min(CHUNK, DRAWS - start)
        sample = truncated_draws(rng, rows * k, c).reshape(rows, k)
        out[start : start + rows] = sample.mean(axis=1)
    return out


def ks_distance(values, mt, sd):
    """sup |F_empirical - Phi((x - mt)/sd)| over the sample."""
    ordered = np.sort(values)
    reference = special.ndtr((ordered - mt) / sd)
    count = ordered.size
    upper = np.arange(1, count + 1) / count
    lower = np.arange(count) / count
    return float(max(np.max(upper - reference), np.max(reference - lower)))


def total_variation(values, mt, sd):
    """Total variation against the normal, on a fixed +-5 SD binning, tail mass included."""
    edges = mt + sd * np.linspace(-5.0, 5.0, 201)
    counts, _ = np.histogram(values, edges)
    empirical = counts / values.size
    reference = np.diff(special.ndtr((edges - mt) / sd))
    outside_empirical = 1.0 - empirical.sum()
    outside_reference = 1.0 - reference.sum()
    return 0.5 * float(
        np.abs(empirical - reference).sum() + abs(outside_empirical - outside_reference)
    )


def information(values, k, c):
    """Per parameter: the score's mean, `A = E[-Hessian]`, `B = Var(score)`, and `sqrt(B/A)`.

    Everything is differenced from `mean_nll`, whose truncated moments come from scipy, so the
    derivatives are of the approximate model but never of a production expression.

    One parameter at a time, deliberately. A *single* reported mean makes `mu` and `sigma` nearly
    collinear -- a joint shift can hold `mu_T` and `sigma_T^2` almost fixed -- so the 2x2 sandwich of
    one record is dominated by a near-null direction that no fit ever leans on, and its ratio is
    numerical noise. The marginal ratio `B_ii / A_ii` is the well-posed statement: it is exactly the
    factor by which this record's claimed information about that parameter is wrong, and the
    misstatement of a fit's total information is a weighted average of it over records.

    The count factor is exact, hence correctly specified, so its own `A` and `B` are equal; and
    because `E[mean-factor score | m] = 0`, the two factors' scores are uncorrelated. So the
    composite's `B - A` *is* this factor's `B - A`, set against a strictly larger `A`: the
    misstatement measured here bounds the composite's.
    """
    h = STEP
    rows = {}
    count = values.size
    for index, name in enumerate(["mu", "sigma"]):
        step = (h, 0.0) if index == 0 else (0.0, h)
        centre = mean_nll(values, k, 0.0, 1.0, c)
        plus = mean_nll(values, k, step[0], 1.0 + step[1], c)
        minus = mean_nll(values, k, -step[0], 1.0 - step[1], c)
        score = (plus - minus) / (2.0 * h)
        curvature = float(((plus - 2.0 * centre + minus) / (h * h)).mean())
        variance = float(score.var(ddof=1))
        standard_error = float(score.std(ddof=1) / np.sqrt(count))
        rows[name] = {
            "score_mean": float(score.mean()),
            "score_standard_error": standard_error,
            "score_mean_in_standard_errors": abs(float(score.mean())) / standard_error,
            "expected_curvature": curvature,
            "score_variance": variance,
            "information_ratio": variance / curvature,
            "standard_error_factor": float(np.sqrt(variance / curvature)),
        }
    return rows


def probes(k, c, n, m):
    """The composite's NLL for a concrete record, split into its two factors, in standardised units."""
    mt, vt, _, _ = moments(0.0, 1.0, c)
    variance = vt / k
    sd = np.sqrt(variance)
    below = float(special.ndtr(c))
    count_nll = -float(stats.binom.logpmf(m, n, below)) if n > 0 else 0.0
    rows = []
    for z in PROBE_Z:
        ybar = mt + z * sd
        rows.append(
            {
                "z": z,
                "reported_mean": ybar,
                "count_nll": count_nll,
                "mean_nll": float(mean_nll(np.array([ybar]), k, 0.0, 1.0, c)[0]),
            }
        )
    return rows


rng = np.random.default_rng(SEED)
points = []
for fraction in FRACTIONS:
    c = FLOOR if fraction == 0.0 else float(special.ndtri(fraction))
    mt, vt, skew, exkurt = moments(0.0, 1.0, c)
    for k in RETAINED:
        variance = vt / k
        sd = float(np.sqrt(variance))
        values = reported_means(rng, k, c)
        # The same statistics on draws from the normal the composite uses: the noise floor, measured
        # rather than assumed, so a row whose distance equals it is evidence of *agreement*.
        control = rng.normal(mt, sd, DRAWS)
        # `n` and `m` a study would have reported to leave `k` retained at this censored fraction.
        n = max(k + 1, int(round(k / (1.0 - fraction)))) if fraction > 0.0 else k
        m = n - k
        points.append(
            {
                "censored_fraction": fraction,
                "threshold": c,
                "retained": k,
                "n": n,
                "censored": m,
                "truncated_mean": mt,
                "truncated_variance": vt,
                "truncated_skewness": skew,
                "truncated_excess_kurtosis": exkurt,
                "reported_mean_variance": variance,
                "reported_mean_skewness": skew / np.sqrt(k),
                "reported_mean_excess_kurtosis": exkurt / k,
                "empirical_mean": float(values.mean()),
                "empirical_variance": float(values.var(ddof=1)),
                "ks_distance": ks_distance(values, mt, sd),
                "ks_noise_floor": ks_distance(control, mt, sd),
                "total_variation": total_variation(values, mt, sd),
                "total_variation_noise_floor": total_variation(control, mt, sd),
                "tail_quantile_error_in_sd": [
                    float((np.quantile(values, q) - (mt + sd * special.ndtri(q))) / sd)
                    for q in (0.01, 0.99)
                ],
                "information": information(values, k, c),
                "probes": probes(k, c, n, m),
            }
        )

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(
    (json.dumps(
        {
            "generator": "validation/scripts/generate_mbma_clt_grid.py",
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "draws": DRAWS,
            "seed": SEED,
            "tail_quantiles": [0.01, 0.99],
            "parameters": ["mu", "sigma"],
            "points": points,
        },
        indent=1,
    )
    + "\n").encode()
)
worst = max(points, key=lambda row: row["ks_distance"])
print(
    f"wrote {OUT}: {len(points)} grid points, "
    f"worst KS {worst['ks_distance']:.4f} at k={worst['retained']} "
    f"p={worst['censored_fraction']:.0%} (noise floor {worst['ks_noise_floor']:.4f})"
)
