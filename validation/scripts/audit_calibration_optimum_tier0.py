#!/usr/bin/env python3
"""Issue #162: exact, MANTRA-independent optimum and coverage oracle for calibration-ladder Tier 0.

Tier 0 (`tier0_normal_intercept`) is a balanced normal random-intercept model
(`y_ij = THETA + eta_i + SIGMA_ADD * eps_ij`, N subjects x m observations), so its marginal
likelihood, maximum-likelihood estimate, and observed information all have closed forms. This
script uses them — never MANTRA's optimizer, Laplace objective, or uncertainty code — to answer
#162's questions for Tier 0 on the *exact* datasets the harness fit
(`reports/datasets/tier0_normal_intercept.csv`):

1. Is each harness fit at the dataset's exact ML optimum (estimate and NLL agreement)?
2. Is NLL(truth) ever below NLL(estimate) (it must never be below the exact minimum)?
3. What coverage does the *ideal* procedure — exact MLE plus exact observed-information Wald
   interval in MANTRA's declared chart (identity THETA, log SIGMA_ADD, log-Cholesky Omega), mapped
   exactly to the natural scale — achieve on the same 500 datasets, paired against MANTRA's
   `covered_95_empirical`?
4. What is that ideal procedure's true finite-sample coverage and SD/SE ratio for this design,
   from a large independent parametric simulation using the sufficient statistics
   (`ybar_i ~ N(THETA, omega + sigma^2/m)`, `SSW ~ sigma^2 chi^2_{N(m-1)}`)?

Writes a JSON artifact and prints a summary. Usage:

    python3 validation/scripts/audit_calibration_optimum_tier0.py . [--simulations 200000]
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats

TIER = "tier0_normal_intercept"
Z = 1.959964
PARAMETERS = ("THETA", "SIGMA_ADD", "omega_variance[ETA_THETA]")


def sufficient_statistics(y):
    """y: (..., N, m) -> (ybar_i (..., N), SSW (...))."""
    ybar = y.mean(axis=-1)
    ssw = ((y - ybar[..., None]) ** 2).sum(axis=(-1, -2))
    return ybar, ssw


def nll(theta, sigma2, omega, ybar, ssw, m):
    """Exact marginal NLL of the balanced random-intercept model, including 2*pi constants.

    Per subject, Cov(y_i) = sigma2 I + omega 11'; its eigenvalues are sigma2 (multiplicity m-1)
    and tau = sigma2 + m*omega, giving the usual within/between decomposition.
    """
    n_subjects = ybar.shape[-1]
    tau = sigma2 + m * omega
    between = m * ((ybar - np.expand_dims(theta, -1)) ** 2).sum(axis=-1)
    return 0.5 * (
        n_subjects * m * math.log(2.0 * math.pi)
        + n_subjects * ((m - 1) * np.log(sigma2) + np.log(tau))
        + ssw / sigma2
        + between / tau
    )


def closed_form_mle(ybar, ssw, m):
    """Balanced-design ML estimate (THETA, sigma^2, omega), handling the omega = 0 boundary."""
    n_subjects = ybar.shape[-1]
    theta = ybar.mean(axis=-1)
    b = ((ybar - theta[..., None]) ** 2).sum(axis=-1)
    sigma2 = ssw / (n_subjects * (m - 1))
    tau = m * b / n_subjects
    omega = (tau - sigma2) / m
    boundary = omega <= 0.0
    # At the boundary the within/between pieces pool into a single variance.
    sigma2 = np.where(boundary, (ssw + m * b) / (n_subjects * m), sigma2)
    omega = np.where(boundary, 0.0, omega)
    return theta, sigma2, omega, boundary


def chart_observed_information(theta, sigma2, omega, ybar, ssw, m):
    """Exact observed information of the NLL in MANTRA's declared chart at a given point.

    Chart coordinates: c0 = THETA (real), c1 = log(SIGMA_ADD), c2 = log(L11) with omega = L11^2.
    Derived analytically: with s = sigma^2 = exp(2 c1), w = omega = exp(2 c2), tau = s + m w,
    B = sum_i (ybar_i - THETA)^2, NLL = N/2 [(m-1) log s + log tau] + SSW/(2s) + m B/(2 tau).
    Returns an (..., 3, 3) array.
    """
    n = ybar.shape[-1]
    dev = ybar - np.expand_dims(theta, -1)
    b = (dev**2).sum(axis=-1)
    sdev = dev.sum(axis=-1)
    s, w = sigma2, omega
    tau = s + m * w
    # First derivatives of tau / s / w with respect to c1, c2 (ds/dc1 = 2s, dw/dc2 = 2w).
    ds, dw = 2.0 * s, 2.0 * w
    # Partial derivatives of NLL in (s, w) space, then chain rule to (c1, c2).
    f_s = 0.5 * n * ((m - 1) / s + 1.0 / tau) - ssw / (2 * s**2) - m * b / (2 * tau**2)
    f_w = 0.5 * n * m / tau - m * m * b / (2 * tau**2)
    f_ss = (
        0.5 * n * (-(m - 1) / s**2 - 1.0 / tau**2) + ssw / s**3 + m * b / tau**3
    )
    f_sw = -0.5 * n * m / tau**2 + m * m * b / tau**3
    f_ww = -0.5 * n * m * m / tau**2 + m**3 * b / tau**3
    h = np.zeros(np.shape(theta) + (3, 3))
    h[..., 0, 0] = n * m / tau
    # d/dTHETA of NLL = -m * sum(dev) / tau.
    g_theta_tau = m * sdev / tau**2
    h[..., 0, 1] = h[..., 1, 0] = g_theta_tau * ds
    h[..., 0, 2] = h[..., 2, 0] = g_theta_tau * m * dw
    h[..., 1, 1] = f_ss * ds**2 + f_s * 2.0 * ds
    h[..., 2, 2] = f_ww * dw**2 + f_w * 2.0 * dw
    h[..., 1, 2] = h[..., 2, 1] = f_sw * ds * dw
    return h


def ideal_intervals(theta, sigma2, omega, ybar, ssw, m):
    """Wald intervals in the declared chart, mapped exactly (monotonically) to natural scale."""
    info = chart_observed_information(theta, sigma2, omega, ybar, ssw, m)
    cov = np.linalg.inv(info)
    se = np.sqrt(np.clip(np.diagonal(cov, axis1=-2, axis2=-1), 0.0, None))
    c1 = 0.5 * np.log(sigma2)
    c2 = 0.5 * np.log(omega)
    natural_se = np.stack(
        [se[..., 0], np.sqrt(sigma2) * se[..., 1], 2.0 * omega * se[..., 2]], axis=-1
    )
    lower = np.stack(
        [theta - Z * se[..., 0], np.exp(c1 - Z * se[..., 1]), np.exp(2 * (c2 - Z * se[..., 2]))],
        axis=-1,
    )
    upper = np.stack(
        [theta + Z * se[..., 0], np.exp(c1 + Z * se[..., 1]), np.exp(2 * (c2 + Z * se[..., 2]))],
        axis=-1,
    )
    return lower, upper, natural_se


def wilson(successes, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def load_datasets(csv_path):
    rows = defaultdict(lambda: defaultdict(list))
    with open(csv_path) as handle:
        for row in csv.DictReader(handle):
            rows[int(row["replicate"])][row["subject"]].append(
                (int(row["source_row"]), float(row["value"]))
            )
    datasets = {}
    for replicate, subjects in rows.items():
        matrix = [
            [value for _, value in sorted(subjects[subject])] for subject in sorted(subjects)
        ]
        datasets[replicate] = np.array(matrix)
    return datasets


def self_check(rng):
    """Closed-form MLE/information must match brute-force numerical optimization/differencing."""
    y = rng.normal(10.0, 2.0, size=(40, 1)) + rng.normal(0.0, 1.0, size=(40, 4))
    ybar, ssw = sufficient_statistics(y)
    theta, sigma2, omega, _ = closed_form_mle(ybar, ssw, 4)

    def chart_nll(c):
        return float(nll(c[0], math.exp(2 * c[1]), math.exp(2 * c[2]), ybar, ssw, 4))

    c_hat = np.array([theta, 0.5 * math.log(sigma2), 0.5 * math.log(omega)])
    brute = optimize.minimize(chart_nll, c_hat + np.array([0.5, 0.2, -0.2]), method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
    assert np.allclose(brute.x, c_hat, atol=1e-5), (brute.x, c_hat)
    # Full observed information away from the optimum too (cross terms are nonzero there).
    point = c_hat + np.array([0.3, -0.1, 0.2])
    analytic = chart_observed_information(
        point[0], math.exp(2 * point[1]), math.exp(2 * point[2]), ybar, ssw, 4
    )
    step = 1e-4
    numeric = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            ei, ej = np.eye(3)[i] * step, np.eye(3)[j] * step
            numeric[i, j] = (
                chart_nll(point + ei + ej) - chart_nll(point + ei - ej)
                - chart_nll(point - ei + ej) + chart_nll(point - ei - ej)
            ) / (4 * step * step)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-5), (analytic, numeric)


def parametric_reference(truth, n_subjects, m, simulations, rng, batch=50_000):
    theta0, sigma0, omega0 = truth
    covered = np.zeros(3)
    boundary = 0
    estimates, ses = [], []
    lr = []
    done = 0
    while done < simulations:
        k = min(batch, simulations - done)
        ybar = rng.normal(theta0, math.sqrt(omega0 + sigma0**2 / m), size=(k, n_subjects))
        ssw = sigma0**2 * rng.chisquare(n_subjects * (m - 1), size=k)
        theta, sigma2, omega, at_boundary = closed_form_mle(ybar, ssw, m)
        keep = ~at_boundary
        boundary += int(at_boundary.sum())
        lower, upper, natural_se = ideal_intervals(
            theta[keep], sigma2[keep], omega[keep], ybar[keep], ssw[keep], m
        )
        truth_vec = np.array([theta0, sigma0, omega0])
        covered += ((lower <= truth_vec) & (truth_vec <= upper)).sum(axis=0)
        estimates.append(np.stack([theta[keep], np.sqrt(sigma2[keep]), omega[keep]], axis=-1))
        ses.append(natural_se)
        min_nll = nll(theta[keep], sigma2[keep], omega[keep], ybar[keep], ssw[keep], m)
        truth_nll = nll(theta0, sigma0**2, omega0, ybar[keep], ssw[keep], m)
        lr.append(2.0 * (truth_nll - min_nll))
        done += k
    estimates = np.concatenate(estimates)
    ses = np.concatenate(ses)
    lr = np.concatenate(lr)
    critical = stats.chi2(3).ppf(0.95)
    # Boundary fits are counted as not covered (they keep their denominator, per AGENTS.md).
    return {
        "simulations": simulations,
        "boundary_fits": boundary,
        "coverage": {p: float(covered[i] / simulations) for i, p in enumerate(PARAMETERS)},
        "empirical_sd_vs_mean_se": {
            p: float(estimates[:, i].std(ddof=1) / ses[:, i].mean()) for i, p in enumerate(PARAMETERS)
        },
        "lr_truth_outside_95_region": float((lr > critical).mean()),
    }


def pooled_bias(truth, datasets, m):
    """#162 Step A: pool every replicate's sufficient statistics into one dataset (R*N subjects)
    and fit once. As R grows this converges to the minimizer of the *expected* NLL, so any
    residual (estimate - truth)/SE here is asymptotic (Laplace/design) bias, not sampling noise —
    unlike any single replicate's estimate, which mixes both.
    """
    ybar = np.concatenate([y.mean(axis=-1) for y in datasets.values()])
    ssw = sum(((y - y.mean(axis=-1, keepdims=True)) ** 2).sum() for y in datasets.values())
    theta, sigma2, omega, at_boundary = closed_form_mle(ybar, ssw, m)
    pooled = {"THETA": float(theta), "SIGMA_ADD": float(math.sqrt(sigma2)),
              "omega_variance[ETA_THETA]": float(omega)}
    result = {"pooled_subjects": len(ybar), "replicates_pooled": len(datasets), "estimate": pooled}
    if not at_boundary:
        _, _, natural_se = ideal_intervals(theta, sigma2, omega, ybar, ssw, m)
        result["standard_error"] = dict(zip(PARAMETERS, (float(v) for v in natural_se)))
        result["z_score"] = {
            p: float((pooled[p] - truth[i]) / natural_se[i]) for i, p in enumerate(PARAMETERS)
        }
    else:
        result["boundary"] = True
    return result


def design_scaling_curve(truth, n_subjects_values, m, simulations, rng):
    """#162 Step B: the exact analogue of Tiers 1/2/6's design-scaling sweep, but closed-form and
    therefore run at the requested Monte Carlo precision directly rather than by construction from
    a fixed set of replicates.
    """
    return [
        {"n_subjects": n, **parametric_reference(truth, n, m, simulations, rng)}
        for n in n_subjects_values
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--simulations", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=162)
    parser.add_argument(
        "--report", default="validation/calibration_ladder/reports/calibration_ladder_full.json"
    )
    parser.add_argument(
        "--output",
        default="validation/calibration_ladder/reports/optimum_audit_tier0_exact.json",
    )
    parser.add_argument(
        "--scale-factors", default="1,2,4,8,16",
        help="Design-scaling sweep (#162 Step B): multiples of the checked-in subject count.",
    )
    parser.add_argument(
        "--scale-simulations", type=int, default=50_000,
        help="Monte Carlo draws per scale-factor point (kept below --simulations for sweep speed).",
    )
    args = parser.parse_args()
    root = args.root
    rng = np.random.default_rng(args.seed)
    self_check(rng)

    report = json.loads((root / args.report).read_text())
    tier = next(t for t in report["tiers"] if t["name"] == TIER)
    truth = (tier["truth"]["THETA"], tier["truth"]["SIGMA_ADD"],
             tier["truth"]["omega_variance[ETA_THETA]"])
    datasets = load_datasets(root / "validation/calibration_ladder/reports/datasets" / f"{TIER}.csv")

    per_replicate = []
    for record in tier["replicates"]:
        replicate = record["replicate"]
        y = datasets[replicate]
        n_subjects, m = y.shape
        ybar, ssw = sufficient_statistics(y)
        theta, sigma2, omega, at_boundary = closed_form_mle(ybar, ssw, m)
        exact_min = float(nll(theta, sigma2, omega, ybar, ssw, m))
        nll_truth = float(nll(truth[0], truth[1] ** 2, truth[2], ybar, ssw, m))
        entry = {
            "replicate": replicate,
            "status": record["status"],
            "exact_mle": {"THETA": float(theta), "SIGMA_ADD": float(math.sqrt(sigma2)),
                          "omega_variance[ETA_THETA]": float(omega)},
            "exact_boundary": bool(at_boundary),
            "exact_min_nll": exact_min,
            "nll_truth": nll_truth,
        }
        if not at_boundary:
            lower, upper, natural_se = ideal_intervals(theta, sigma2, omega, ybar, ssw, m)
            entry["ideal_covered_95"] = {
                p: bool(lower[i] <= truth[i] <= upper[i]) for i, p in enumerate(PARAMETERS)
            }
            entry["ideal_natural_se"] = {p: float(natural_se[i]) for i, p in enumerate(PARAMETERS)}
        if record["status"] == "success":
            mantra = {p["parameter"]: p for p in record["per_parameter"]}
            m_theta = mantra["THETA"]["estimate"]
            m_sigma = mantra["SIGMA_ADD"]["estimate"]
            m_omega = mantra["omega_variance[ETA_THETA]"]["estimate"]
            entry["mantra_objective"] = record["objective"]
            entry["exact_nll_at_mantra_estimate"] = float(
                nll(m_theta, m_sigma**2, m_omega, ybar, ssw, m)
            )
            entry["mantra_minus_exact_estimate"] = {
                p: mantra[p]["estimate"] - entry["exact_mle"][p] for p in PARAMETERS
            }
            entry["mantra_covered_95_empirical"] = {
                p: mantra[p]["covered_95_empirical"] for p in PARAMETERS
            }
            entry["mantra_se"] = {p: mantra[p]["standard_error"] for p in PARAMETERS}
        per_replicate.append(entry)

    success = [e for e in per_replicate if e["status"] == "success"]
    n = len(success)
    nll_gap = np.array([e["exact_nll_at_mantra_estimate"] - e["exact_min_nll"] for e in success])
    objective_vs_exact = np.array([e["mantra_objective"] - e["exact_nll_at_mantra_estimate"]
                                   for e in success])
    lr = 2.0 * np.array([e["nll_truth"] - e["exact_min_nll"] for e in per_replicate])
    summary = {
        "replicates": len(per_replicate),
        "successful": n,
        "exact_boundary_fits": sum(e["exact_boundary"] for e in per_replicate),
        "exact_nll_gap_at_mantra_estimate": {
            "max": float(nll_gap.max()), "mean": float(nll_gap.mean()),
            "count_gt_1e-4": int((nll_gap > 1e-4).sum()),
            "count_gt_1e-2": int((nll_gap > 1e-2).sum()),
            "count_gt_0.5": int((nll_gap > 0.5).sum()),
        },
        "mantra_objective_minus_exact_nll_at_same_point": {
            "max_abs": float(np.abs(objective_vs_exact).max()),
            "mean": float(objective_vs_exact.mean()),
        },
        "max_abs_estimate_difference": {
            p: float(max(abs(e["mantra_minus_exact_estimate"][p]) for e in success))
            for p in PARAMETERS
        },
        "truth_nll_below_exact_minimum": int((lr < -1e-9).sum()),
        "likelihood_ratio_vs_chi2_3": {
            "mean": float(lr.mean()), "expected_mean": 3.0,
            "ks_pvalue": float(stats.kstest(lr, stats.chi2(3).cdf).pvalue),
        },
        "coverage_on_harness_datasets": {},
        "empirical_sd_vs_mean_se_on_harness_datasets": {},
    }
    for i, p in enumerate(PARAMETERS):
        mantra_cov = [e["mantra_covered_95_empirical"][p] for e in success]
        ideal_cov = [e.get("ideal_covered_95", {}).get(p, False) for e in success]
        both = sum(a and b for a, b in zip(mantra_cov, ideal_cov))
        mantra_only = sum(a and not b for a, b in zip(mantra_cov, ideal_cov))
        ideal_only = sum(b and not a for a, b in zip(mantra_cov, ideal_cov))
        discordant = mantra_only + ideal_only
        mcnemar_p = (float(stats.binomtest(mantra_only, discordant).pvalue)
                     if discordant else 1.0)
        summary["coverage_on_harness_datasets"][p] = {
            "mantra_empirical": sum(mantra_cov) / n,
            "mantra_wilson": wilson(sum(mantra_cov), n),
            "ideal_exact_mle_wald": sum(ideal_cov) / n,
            "ideal_wilson": wilson(sum(ideal_cov), n),
            "both_covered": both,
            "mantra_only": mantra_only,
            "ideal_only": ideal_only,
            "mcnemar_exact_pvalue": mcnemar_p,
        }
        exact_estimates = np.array([e["exact_mle"][p] for e in success])
        summary["empirical_sd_vs_mean_se_on_harness_datasets"][p] = {
            "mantra": float(exact_estimates.std(ddof=1)
                            / np.mean([e["mantra_se"][p] for e in success])),
            "ideal": float(exact_estimates.std(ddof=1)
                           / np.mean([e["ideal_natural_se"][p] for e in success
                                      if "ideal_natural_se" in e])),
        }

    n_subjects, m = next(iter(datasets.values())).shape
    summary["parametric_reference"] = parametric_reference(
        truth, n_subjects, m, args.simulations, rng
    )
    summary["parametric_reference"]["analytic_theta_coverage"] = float(
        1 - 2 * stats.t(n_subjects - 1).sf(Z * math.sqrt((n_subjects - 1) / n_subjects))
    )

    # #162 Step A: pooling all 500 checked-in replicates (20,000 subjects) into one exact fit
    # gives a near-zero-variance estimate of the *expected*-NLL minimizer, isolating asymptotic
    # (Laplace/design) bias from finite-sample noise.
    summary["pooled_bias_step_a"] = pooled_bias(truth, datasets, m)

    # #162 Step B: does the truth-outside-95%-likelihood-region fraction converge to nominal 5%
    # as the design (subject count) grows? Closed-form, so run at the requested scale factors
    # directly rather than by combining a fixed replicate set (contrast with Tiers 1/2/6's
    # combinatorial sweep in calibration_ladder_design_scaling.rs, which lacks a closed form).
    scale_factors = [int(s) for s in args.scale_factors.split(",")]
    summary["design_scaling_step_b"] = design_scaling_curve(
        truth, [n_subjects * s for s in scale_factors], m, args.scale_simulations, rng
    )

    output = {
        "schema_version": "mantra.calibration-ladder-optimum-audit-tier0/v1alpha1",
        "generator": "validation/scripts/audit_calibration_optimum_tier0.py",
        "issue": 162,
        "tier": TIER,
        "truth": dict(zip(PARAMETERS, truth)),
        "design": {"subjects": n_subjects, "observations_per_subject": m},
        "summary": summary,
        "replicates": per_replicate,
    }
    (root / args.output).write_bytes((json.dumps(output, indent=2) + "\n").encode())
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
