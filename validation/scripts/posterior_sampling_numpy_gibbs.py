#!/usr/bin/env python3
"""An independent sampler of the linear-Gaussian posterior (issue #304), in NumPy.

It reads only the data and the prior from `posterior_sampling_evidence`'s report and shares no code
with MANTRA: a Gibbs sampler on the centred hierarchy

    y_ij = theta_i0 + theta_i1 t_j + e_ij,   e_ij ~ N(0, s^2),   theta_i ~ N(mu, Omega),   mu = (A, B)

under the report's prior, every block exact:

* theta_i | rest: Gaussian (conjugate);
* mu | rest: Gaussian, with the Student's t on A written as a scale mixture,
  A | lambda ~ N(8, 9 / lambda), lambda ~ Gamma(nu / 2, rate nu / 2), and
* lambda | A: Gamma(nu/2 + 1/2, rate nu/2 + (A - 8)^2 / 18);
* Omega | rest: inverse-Wishart(df + N, Psi + sum (theta_i - mu)(theta_i - mu)'), Psi in the
  prior's `mode` convention, (df + q + 1) times its matrix;
* log s | rest: a univariate slice sampler (stepping out, then shrinkage; Neal 2003), since the
  lognormal prior on s is not conjugate.

Draws are mapped to MANTRA's chart, `[A, B, ln s, ln L00, L10, ln L11]` with `L` Omega's Cholesky
factor, and summarized with batch-means Monte Carlo errors on the report's histogram edges. Writes
`reports/numpy_gibbs[_smoke].json`.

    python3 validation/scripts/posterior_sampling_numpy_gibbs.py ROOT --mode smoke|full
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import invwishart

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402

CHAINS = 4
SCHEDULE = {"smoke": (1000, 6000), "full": (2000, 50000)}  # (burn-in, kept) per chain
BATCHES = 40  # per chain, for the batch-means errors
SEED = 304


def prior_of(document):
    """The report's prior, checked to be the one this sampler is written for."""
    factors = {f.get("parameter") or f.get("block"): f for f in document["factors"]}
    a, b, s, iw = factors["A"], factors["B"], factors["SIGMA_ADD"], factors["IIV"]
    assert a["family"]["kind"] == "student_t" and a["measure"] == "natural", a
    assert b["family"]["kind"] == "normal" and b["measure"] == "natural", b
    assert s["family"]["kind"] == "lognormal" and s["measure"] == "natural", s
    assert iw["kind"] == "inverse_wishart" and iw["input"]["convention"] == "mode", iw
    df = iw["input"]["df"]
    matrix = np.array(iw["input"]["matrix"])
    return {
        "nu": a["family"]["nu"], "a_location": a["family"]["location"], "a_scale": a["family"]["dispersion"]["scale"],
        "b_mean": b["family"]["mean"], "b_sd": b["family"]["dispersion"]["sd"],
        "log_s_mean": s["family"]["mu"], "log_s_sd": s["family"]["sigma"],
        "df": df, "psi": (df + matrix.shape[0] + 1) * matrix,
    }


def slice_log_s(u, log_density, rng, width=0.5):
    """One slice-sampling update of the scalar u under log_density (stepping out, shrinkage)."""
    level = log_density(u) + np.log(rng.uniform())
    left = u - width * rng.uniform()
    right = left + width
    while log_density(left) > level:
        left -= width
    while log_density(right) > level:
        right += width
    while True:
        candidate = rng.uniform(left, right)
        if log_density(candidate) > level:
            return candidate
        if candidate < u:
            left = candidate
        else:
            right = candidate


def chain(times, y, prior, burn, kept, rng):
    n_subjects, m = y.shape
    x = np.column_stack([np.ones(m), times])          # m x 2
    xtx = x.T @ x
    xty = y @ x                                        # N x 2
    a_variance = prior["a_scale"] ** 2
    # A start near the posterior: each subject's least squares, their mean and spread.
    theta = np.linalg.solve(xtx, xty.T).T
    mu = theta.mean(axis=0)
    omega = np.cov(theta.T) + 0.01 * np.eye(2)
    log_s = np.log(np.std(y - theta @ x.T))
    lam = 1.0
    out = np.empty((kept, 6))
    for iteration in range(burn + kept):
        s2 = np.exp(2.0 * log_s)
        omega_inv = np.linalg.inv(omega)
        # theta_i | rest, every subject at once.
        precision = omega_inv + xtx / s2
        covariance = np.linalg.inv(precision)
        means = (omega_inv @ mu + xty / s2) @ covariance.T
        theta = means + rng.standard_normal((n_subjects, 2)) @ np.linalg.cholesky(covariance).T
        # mu | rest, A's prior precision lambda / scale^2.
        p0 = np.diag([lam / a_variance, 1.0 / prior["b_sd"] ** 2])
        m0 = np.array([prior["a_location"], prior["b_mean"]])
        post_precision = p0 + n_subjects * omega_inv
        post_covariance = np.linalg.inv(post_precision)
        post_mean = post_covariance @ (p0 @ m0 + omega_inv @ theta.sum(axis=0))
        mu = post_mean + np.linalg.cholesky(post_covariance) @ rng.standard_normal(2)
        # lambda | A.
        lam = rng.gamma(prior["nu"] / 2.0 + 0.5,
                        1.0 / (prior["nu"] / 2.0 + (mu[0] - prior["a_location"]) ** 2 / (2.0 * a_variance)))
        # Omega | rest.
        centred = theta - mu
        omega = invwishart.rvs(df=prior["df"] + n_subjects, scale=prior["psi"] + centred.T @ centred,
                               random_state=rng)
        # log s | rest.
        ssr = float(np.sum((y - theta @ x.T) ** 2))
        count = y.size

        def log_density(u):
            return -count * u - ssr / (2.0 * np.exp(2.0 * u)) - (u - prior["log_s_mean"]) ** 2 / (2.0 * prior["log_s_sd"] ** 2)

        log_s = slice_log_s(log_s, log_density, rng)
        if iteration >= burn:
            factor = np.linalg.cholesky(omega)
            out[iteration - burn] = [mu[0], mu[1], log_s, np.log(factor[0, 0]), factor[1, 0], np.log(factor[1, 1])]
    return out


def batch_means_error(chains):
    """The mean's Monte Carlo error from BATCHES batch means per chain, pooled."""
    means = np.concatenate([c[: len(c) // BATCHES * BATCHES].reshape(BATCHES, -1).mean(axis=1) for c in chains])
    return float(np.std(means, ddof=1) / np.sqrt(len(means)))


def summary(chains, edges):
    values = np.concatenate(chains)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    mcse_mean = batch_means_error(chains)
    # sd's error by the delta method on the batch means of (x - mean)^2.
    mcse_sd = batch_means_error([(c - mean) ** 2 for c in chains]) / (2.0 * sd)
    edges = np.asarray(edges)
    width = edges[1] - edges[0]
    counts, _ = np.histogram(values, bins=edges)
    return {
        "mean": mean, "sd": sd, "mcse_mean": mcse_mean, "mcse_sd": mcse_sd,
        "q05": float(np.quantile(values, 0.05)), "q50": float(np.quantile(values, 0.5)),
        "q95": float(np.quantile(values, 0.95)),
        "ess_batch_means": float(values.var(ddof=1) / mcse_mean ** 2),
        "draws": int(values.size),
        "histogram": {"density": (counts / (values.size * width)).tolist(),
                      "outside": float(1.0 - counts.sum() / values.size)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    reports = Path(args.root) / "validation/posterior_sampling/reports"
    report = json.loads(evidence_tier.report_path(reports, "evidence", args.mode).read_text())
    case = report["exact_marginal"]
    times = np.array(case["data"]["times"], dtype=float)
    y = np.array(case["data"]["y"], dtype=float)
    prior = prior_of(case["prior"])
    burn, kept = SCHEDULE[args.mode]
    streams = np.random.SeedSequence(SEED).spawn(CHAINS)
    draws = [chain(times, y, prior, burn, kept, np.random.Generator(np.random.PCG64(s))) for s in streams]
    coordinates = []
    for index, entry in enumerate(case["coordinates"]):
        value = summary([d[:, index] for d in draws], entry["edges"])
        value["coordinate"] = entry["coordinate"]
        coordinates.append(value)
    out = {
        "issue": 304,
        "mode": args.mode,
        "sampler": "conjugate Gibbs on the centred hierarchy (t prior as a gamma scale mixture, "
                   "exact inverse-Wishart, slice step on ln s)",
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "seed": SEED,
        "chains": CHAINS,
        "burn_in": burn,
        "kept": kept,
        "batches_per_chain": BATCHES,
        "coordinates": coordinates,
    }
    path = evidence_tier.report_path(reports, "numpy_gibbs", args.mode)
    path.write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
