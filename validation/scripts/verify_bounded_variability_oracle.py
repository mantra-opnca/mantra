#!/usr/bin/env python3
"""Independent SciPy Oracle Verification for MANTRA Bounded Parameter Variability & SHASH Diagnostics.

This script independently validates MANTRA's numerical outputs in
`validation/bounded_variability/reports/bounded_variability_report.json` using:
1. `scipy.integrate.quad` (adaptive Clenshaw-Curtis / Gauss-Kronrod quadrature)
   for exact moments of bounded logit-normal parameters across 77 unit-interval points
   and wide-interval points.
2. Independent delta-method formula verification.
3. Law of Total Variance decomposition verification for IIV + IOV.
4. Independent verification of SHASH Rao/LRT p-values and gate decisions under chi2(df=2).
5. Verification that the deterministic standard-error coverage experiment retains every replicate.

Saves verification summary to `validation/bounded_variability/reports/scipy_oracle_comparison.json`.
"""

import json
import math
import pathlib
import sys
import numpy as np
import scipy.integrate
import scipy.stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS_DIR = ROOT / "validation" / "bounded_variability" / "reports"
REPORT_PATH = REPORTS_DIR / "bounded_variability_report.json"
OUTPUT_PATH = REPORTS_DIR / "scipy_oracle_comparison.json"

if not REPORT_PATH.exists():
    print(f"Error: {REPORT_PATH} not found. Run example first.", file=sys.stderr)
    sys.exit(1)

report = json.loads(REPORT_PATH.read_text())

def expit(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        z = math.exp(x)
        return z / (1.0 + z)

def logit(p):
    return math.log(p / (1.0 - p))

def compute_bounded_moments_scipy(typical, omega, lower=0.0, upper=1.0):
    """Compute moments using scipy.integrate.quad."""
    span = upper - lower
    norm_typ = (typical - lower) / span
    eta_bar = logit(norm_typ)

    def integrand_1(z):
        p_val = lower + span * expit(eta_bar + omega * z)
        # standard normal pdf
        return p_val * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def integrand_2(z):
        p_val = lower + span * expit(eta_bar + omega * z)
        return (p_val ** 2) * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    m1, _ = scipy.integrate.quad(integrand_1, -8.0, 8.0, epsabs=1e-12, epsrel=1e-10)
    m2, _ = scipy.integrate.quad(integrand_2, -8.0, 8.0, epsabs=1e-12, epsrel=1e-10)

    var = max(0.0, m2 - m1 * m1)
    sd = math.sqrt(var)
    cv_pct = 100.0 * sd / m1 if m1 > 1e-12 else 0.0
    return m1, var, sd, cv_pct

print("=== MANTRA Bounded Variability: Independent SciPy Oracle Verification ===")

# 1. Verify unit interval grid
unit_grid = report["unit_interval_grid"]
max_unit_cv_abs_err = 0.0
max_unit_mean_abs_err = 0.0
max_unit_delta_formula_err = 0.0

for row in unit_grid:
    typ = row["typical_value"]
    om = row["omega"]
    rust_cv = row["integration_cv_percent"]
    rust_mean = row["natural_mean"]
    rust_delta_cv = row["delta_cv_percent"]

    py_mean, py_var, py_sd, py_cv = compute_bounded_moments_scipy(typ, om, 0.0, 1.0)

    cv_err = abs(rust_cv - py_cv)
    mean_err = abs(rust_mean - py_mean)
    if cv_err > max_unit_cv_abs_err:
        max_unit_cv_abs_err = cv_err
    if mean_err > max_unit_mean_abs_err:
        max_unit_mean_abs_err = mean_err

    # Delta method formula: dP/deta at eta=0 is s*(1-s)*omega, so CV% = 100 * s*(1-s)*omega / s = 100*(1-s)*omega
    expected_delta_cv = 100.0 * (1.0 - typ) * om
    delta_err = abs(rust_delta_cv - expected_delta_cv)
    if delta_err > max_unit_delta_formula_err:
        max_unit_delta_formula_err = delta_err

print(f"1. Unit Interval Grid (77 points):")
print(f"   Max Rust Gauss-Hermite vs. SciPy quad CV% abs error: {max_unit_cv_abs_err:.2e}%")
print(f"   Max Rust Mean vs. SciPy quad Mean abs error:       {max_unit_mean_abs_err:.2e}")
print(f"   Max Rust Delta CV% vs. analytical formula error:   {max_unit_delta_formula_err:.2e}%")

assert max_unit_cv_abs_err < 1e-5, f"CV% error too large: {max_unit_cv_abs_err}"
assert max_unit_mean_abs_err < 1e-6, f"Mean error too large: {max_unit_mean_abs_err}"
assert max_unit_delta_formula_err < 1e-10, f"Delta CV formula mismatch: {max_unit_delta_formula_err}"

# 2. Verify wide interval grid (CL in (0.5, 20.0))
wide_grid = report["wide_interval_grid"]
max_wide_cv_abs_err = 0.0

for row in wide_grid:
    typ = row["typical_value"]
    om = row["omega"]
    rust_cv = row["integration_cv_percent"]
    py_mean, py_var, py_sd, py_cv = compute_bounded_moments_scipy(typ, om, 0.5, 20.0)
    cv_err = abs(rust_cv - py_cv)
    if cv_err > max_wide_cv_abs_err:
        max_wide_cv_abs_err = cv_err

print(f"2. Wide Interval Grid (CL in (0.5, 20.0), 21 points):")
print(f"   Max Rust Gauss-Hermite vs. SciPy quad CV% abs error: {max_wide_cv_abs_err:.2e}%")
assert max_wide_cv_abs_err < 1e-5, f"Wide CV% error too large: {max_wide_cv_abs_err}"

# 3. Verify IOV Law of Total Variance
iov_list = report["iov_decomposition"]
max_iov_decomp_err = 0.0
total_breaches = 0

for row in iov_list:
    total_var = row["total_natural_variance"]
    iiv_var = row["iiv_natural_variance"]
    iov_var = row["iov_natural_variance"]
    decomp_err = abs(total_var - (iiv_var + iov_var))
    if decomp_err > max_iov_decomp_err:
        max_iov_decomp_err = decomp_err
    total_breaches += row["boundary_breaches"]

print(f"3. IOV Law of Total Variance Decomposition ({len(iov_list)} parameter sets):")
print(f"   Max decomposition discrepancy |Var(P) - (Var_IIV + Var_IOV)|: {max_iov_decomp_err:.2e}")
print(f"   Total boundary breaches across all 100k MC draws:            {total_breaches}")
assert max_iov_decomp_err < 1e-10, f"IOV decomposition discrepancy too high: {max_iov_decomp_err}"
assert total_breaches == 0, f"Boundary breaches observed: {total_breaches}"

# 4. Verify SHASH Diagnostics & p-values
shash_report = report["shash_manifold_diagnostics"]
shash_p_val_errors = {}
shash_score_p_val_errors = {}
shash_score_oracle_errors = {}

for cohort_id, cohort_data in shash_report.items():
    deviance = cohort_data["deviance"]
    rust_pval = cohort_data["p_value"]
    scipy_pval = float(scipy.stats.chi2.sf(deviance, df=2))
    pval_err = abs(rust_pval - scipy_pval)
    shash_p_val_errors[cohort_id] = pval_err
    score = cohort_data["score_statistic"]
    score_pval = cohort_data["score_p_value"]
    scipy_score_pval = float(scipy.stats.chi2.sf(score, df=2))
    score_pval_err = abs(score_pval - scipy_score_pval)
    score_oracle_err = abs(score - cohort_data["reference_score_statistic"])
    shash_score_p_val_errors[cohort_id] = score_pval_err
    shash_score_oracle_errors[cohort_id] = score_oracle_err

    print(f"4. SHASH {cohort_id}:")
    print(f"   Deviance: {deviance:.2f} | Rust p-val: {rust_pval:.4e} | SciPy p-val: {scipy_pval:.4e} | Diff: {pval_err:.2e}")
    print(f"   Rao: {score:.2f} | Rust p-val: {score_pval:.4e} | SciPy p-val: {scipy_score_pval:.4e} | Oracle diff: {score_oracle_err:.2e}")
    assert pval_err < 1e-6, f"p-value mismatch for {cohort_id}: {pval_err}"
    assert score_pval_err < 1e-6, f"score p-value mismatch for {cohort_id}: {score_pval_err}"
    assert score_oracle_err < 1e-10, f"Rao oracle mismatch for {cohort_id}: {score_oracle_err}"
    assert (score > scipy.stats.chi2.ppf(0.95, df=2)) == (cohort_data["reference_lrt_deviance"] > scipy.stats.chi2.ppf(0.95, df=2)), f"score/LRT decision mismatch for {cohort_id}"

# Confirm classification logic
assert shash_report["cohort_a_gaussian"]["p_value"] > 0.05, "Cohort A rejected Gaussianity"
assert shash_report["cohort_b_skewed"]["deviance"] > 15.0 and shash_report["cohort_b_skewed"]["shash_epsilon"] > 0.3, "Cohort B failed skewness detection"
assert shash_report["cohort_c_heavy_tail"]["deviance"] > 15.0 and shash_report["cohort_c_heavy_tail"]["shash_delta"] < 0.85, "Cohort C failed tail detection"
assert shash_report["cohort_a_gaussian"]["optimizer_iterations"] == 0, "Gaussian cohort did not take the zero-iteration path"
assert shash_report["cohort_a_gaussian"]["optimization_status"] == "score_screened_gaussian"
assert shash_report["cohort_b_skewed"]["maximum_local_convergence_order"] > 1.8
assert shash_report["cohort_c_heavy_tail"]["maximum_local_convergence_order"] > 1.8

coverage = report["shash_standard_error_coverage"]
accounted = coverage["interval_estimates"] + coverage["score_screened_replicates"] + coverage["failed_fit_replicates"]
assert accounted == coverage["replicates"], "SHASH coverage replicates were dropped from the denominator"
assert 0.88 <= coverage["epsilon_coverage_including_all_replicates"] <= 0.99
assert 0.88 <= coverage["delta_coverage_including_all_replicates"] <= 0.99
print("5. SHASH standard-error coverage:")
print(f"   epsilon={coverage['epsilon_coverage_including_all_replicates']:.3f}, delta={coverage['delta_coverage_including_all_replicates']:.3f}, failures={coverage['failed_fit_replicates']}/{coverage['replicates']}")

# 5. Write comparison summary
summary = {
    "schema_version": "mantra.validation.scipy-oracle-comparison/v1alpha2",
    "unit_interval_grid_points": len(unit_grid),
    "max_unit_cv_abs_error_percent": max_unit_cv_abs_err,
    "max_unit_mean_abs_error": max_unit_mean_abs_err,
    "max_unit_delta_formula_error": max_unit_delta_formula_err,
    "wide_interval_grid_points": len(wide_grid),
    "max_wide_cv_abs_error_percent": max_wide_cv_abs_err,
    "iov_decomposition_count": len(iov_list),
    "max_iov_total_variance_discrepancy": max_iov_decomp_err,
    "total_boundary_breaches": total_breaches,
    "shash_chi2_p_value_errors": shash_p_val_errors,
    "shash_score_chi2_p_value_errors": shash_score_p_val_errors,
    "shash_score_oracle_errors": shash_score_oracle_errors,
    "shash_standard_error_coverage": coverage,
    "status": "PASSED_ALL_SCIPY_ORACLES"
}

OUTPUT_PATH.write_bytes(json.dumps(summary, indent=2).encode())
print(f"\nVerification summary written to {OUTPUT_PATH}")
print("=== ALL INDEPENDENT SCIPY ORACLE CHECKS PASSED ===")
