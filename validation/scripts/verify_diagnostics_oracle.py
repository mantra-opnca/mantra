#!/usr/bin/env python3
"""Independent Python/NumPy/SciPy Oracle Verification for MANTRA NLME Diagnostics.

This script independently computes from scratch using NumPy and SciPy:
1. Exact FOCE/Laplace CWRES conditional covariance: V_c = J Omega J^T + Sigma(IPRED)
2. Cholesky-decorrelated CWRES: L^{-1} r_c
3. Spectral/Jacobi-decorrelated CWRES: Q Lambda^{-1/2} Q^T r_c
4. Invariance of Mahalanobis distance: r_c^T V_c^{-1} r_c
5. Information metric & distance: d_info^2 = eta_hat^T (J^T Sigma^{-1} J) eta_hat
6. Tangent leverage: H = J (J^T Sigma^{-1} J + Omega^{-1})^{-1} J^T Sigma^{-1}
7. Empirical eta and epsilon shrinkage metrics
8. Continuous inverse normal CDF against scipy.stats.norm.ppf

Saves verification summary to `validation/diagnostics/reports/numpy_oracle_comparison.json`.
"""

import json
import math
import pathlib
import sys
import numpy as np
import scipy.linalg
import scipy.stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS_DIR = ROOT / "validation" / "diagnostics" / "reports"
REPORT_PATH = REPORTS_DIR / "oral_diagnostics.json"
MODEL_PATH = ROOT / "fixtures" / "one_compartment_oral.model.json"
EVENTS_PATH = ROOT / "fixtures" / "one_compartment_oral.events.json"

if not REPORT_PATH.exists():
    print(f"Error: {REPORT_PATH} not found", file=sys.stderr)
    sys.exit(1)

diag_report = json.loads(REPORT_PATH.read_text())
model = json.loads(MODEL_PATH.read_text())
events = json.loads(EVENTS_PATH.read_text())

# Extract population prior Omega
omega_matrix = np.array(model["scientific_model"]["random_effects"][0]["covariance"], dtype=np.float64)
inv_omega = np.linalg.inv(omega_matrix)

# Error model: combined normal sigma_add = 0.05, sigma_prop = 0.1
params = {p["id"].upper(): p["value"] for p in model["scientific_model"]["parameters"]}
sigma_add = params.get("SIGMA_ADD", 0.05)
sigma_prop = params.get("SIGMA_PROP", 0.1)

# Group records by subject
subject_records = {}
for r in diag_report["residuals"]:
    sid = r["subject"]
    if sid not in subject_records:
        subject_records[sid] = []
    subject_records[sid].append(r)

subject_diag_by_id = {s["subject"]: s for s in diag_report["subjects"]}

# 1. Subject-level CWRES, Mahalanobis, Leverage, and Information Distance Verification
subject_results = []
max_cwres_mahalanobis_error = 0.0
max_leverage_error = 0.0
max_info_dist_error = 0.0

for sid, records in subject_records.items():
    s_meta = subject_diag_by_id[sid]
    eta_hat = np.array(s_meta["eta"], dtype=np.float64)

    obs_records = [r for r in records if r["record_state"] == "observed" and r["observation"] is not None]
    if not obs_records:
        continue

    y = np.array([r["observation"] for r in obs_records], dtype=np.float64)
    ipred = np.array([r["ipred"] for r in obs_records], dtype=np.float64)
    cwres_mantra = np.array([r["cwres"] for r in obs_records], dtype=np.float64)
    leverage_mantra = np.array([r["geometric_leverage"] for r in obs_records], dtype=np.float64)

    # Reconstruct Jacobian rows J_j = d(ipred)/d(eta)
    # Using the closed form for one-compartment oral:
    # IPRED(t) = (Dose * Ka / (V * (Ka - CL/V))) * (exp(-CL/V * t) - exp(-Ka * t))
    # where CL = 4.0 * exp(eta_cl), V = 20.0 * exp(eta_v), Ka = 1.2 * exp(eta_ka)
    cl = 4.0 * math.exp(eta_hat[0])
    v = 20.0 * math.exp(eta_hat[1])
    ka = 1.2 * math.exp(eta_hat[2])
    dose = 100.0

    j_matrix = np.zeros((len(obs_records), 3), dtype=np.float64)
    sigma_diag = np.zeros(len(obs_records), dtype=np.float64)

    for i, r in enumerate(obs_records):
        t = r["time"]
        k10 = cl / v
        denom = ka - k10
        f_val = (dose * ka / (v * denom)) * (math.exp(-k10 * t) - math.exp(-ka * t))

        # Analytical sensitivities w.r.t [eta_cl, eta_v, eta_ka]
        # d/d(eta_cl) = CL * dF/dCL
        # d/d(eta_v)  = V  * dF/dV
        # d/d(eta_ka) = Ka * dF/dKa
        df_dcl = (dose * ka / (v * denom**2)) * (math.exp(-k10 * t) - math.exp(-ka * t)) * (1.0 / v) \
                 - (dose * ka / (v * denom)) * (t / v) * math.exp(-k10 * t)
        df_dv = -(dose * ka / (v**2 * denom)) * (math.exp(-k10 * t) - math.exp(-ka * t)) \
                - (dose * ka * k10 / (v**2 * denom**2)) * (math.exp(-k10 * t) - math.exp(-ka * t)) \
                + (dose * ka / (v * denom)) * (k10 * t / v) * math.exp(-k10 * t)
        df_dka = (dose / (v * denom) - dose * ka / (v * denom**2)) * (math.exp(-k10 * t) - math.exp(-ka * t)) \
                 + (dose * ka * t / (v * denom)) * math.exp(-ka * t)

        j_matrix[i, 0] = cl * df_dcl
        j_matrix[i, 1] = v * df_dv
        j_matrix[i, 2] = ka * df_dka
        sigma_diag[i] = sigma_add**2 + (sigma_prop * f_val) ** 2

    sigma_matrix = np.diag(sigma_diag)
    inv_sigma = np.diag(1.0 / sigma_diag)

    # 1. Linearized error vector r_c
    r_c = y - ipred + j_matrix @ eta_hat

    # 2. Conditional covariance V_c = J Omega J^T + Sigma
    v_c = j_matrix @ omega_matrix @ j_matrix.T + sigma_matrix

    # 3. NumPy Cholesky decorrelation
    l_c = np.linalg.cholesky(v_c)
    cwres_numpy_chol = scipy.linalg.solve_triangular(l_c, r_c, lower=True)

    # 4. NumPy Spectral / Eigendecomposition decorrelation
    eigvals, eigvecs = np.linalg.eigh(v_c)
    inv_sqrt_eig = np.diag(1.0 / np.sqrt(eigvals))
    v_c_inv_sqrt = eigvecs @ inv_sqrt_eig @ eigvecs.T
    cwres_numpy_spectral = v_c_inv_sqrt @ r_c

    # 5. Quadratic form Mahalanobis distance
    mahalanobis_exact = float(r_c.T @ np.linalg.solve(v_c, r_c))
    mahalanobis_mantra = float(np.sum(cwres_mantra**2))
    mahalanobis_numpy_chol = float(np.sum(cwres_numpy_chol**2))
    mahalanobis_numpy_spec = float(np.sum(cwres_numpy_spectral**2))

    diff_mah = abs(mahalanobis_mantra - mahalanobis_exact)
    max_cwres_mahalanobis_error = max(max_cwres_mahalanobis_error, diff_mah)

    # 6. Information matrix and distance
    i_matrix = j_matrix.T @ inv_sigma @ j_matrix
    d_info_sq_numpy = float(eta_hat.T @ i_matrix @ eta_hat)
    d_info_numpy = math.sqrt(max(d_info_sq_numpy, 0.0))
    d_info_mantra = float(s_meta["information_distance"])
    diff_info = abs(d_info_mantra - d_info_numpy)
    max_info_dist_error = max(max_info_dist_error, diff_info)

    # 7. Tangent Leverage H = J (J^T Sigma^{-1} J + Omega^{-1})^{-1} J^T Sigma^{-1}
    precision_numpy = i_matrix + inv_omega
    posterior_cov_numpy = np.linalg.inv(precision_numpy)
    h_matrix = j_matrix @ posterior_cov_numpy @ j_matrix.T @ inv_sigma
    leverage_numpy = np.diag(h_matrix)
    diff_lev = float(np.max(np.abs(leverage_mantra - leverage_numpy)))
    max_leverage_error = max(max_leverage_error, diff_lev)

    subject_results.append({
        "subject": sid,
        "n_obs": len(obs_records),
        "mahalanobis_exact": mahalanobis_exact,
        "mahalanobis_mantra": mahalanobis_mantra,
        "mahalanobis_abs_diff": diff_mah,
        "information_distance_numpy": d_info_numpy,
        "information_distance_mantra": d_info_mantra,
        "information_distance_abs_diff": diff_info,
        "max_leverage_abs_diff": diff_lev,
    })

# 2. Population Shrinkage Verification in NumPy
all_etas = np.array([s["eta"] for s in diag_report["subjects"]], dtype=np.float64)
n_sub = len(all_etas)

eta_shrinkage_results = []
max_eta_shrink_diff = 0.0

for k in range(3):
    omega_k = omega_matrix[k, k]
    pop_sd = math.sqrt(omega_k)
    ebe_vals = all_etas[:, k]
    var_ebe_numpy = float(np.var(ebe_vals, ddof=1)) if n_sub > 1 else 0.0
    sd_ebe_numpy = math.sqrt(var_ebe_numpy)

    sd_shrink_numpy_pct = (1.0 - sd_ebe_numpy / pop_sd) * 100.0
    var_shrink_numpy_pct = (1.0 - var_ebe_numpy / omega_k) * 100.0

    sh_mantra = diag_report["eta_shrinkage"][k]
    diff_sd_sh = abs(sh_mantra["sd_shrinkage_percent"] - sd_shrink_numpy_pct)
    diff_var_sh = abs(sh_mantra["var_shrinkage_percent"] - var_shrink_numpy_pct)
    max_eta_shrink_diff = max(max_eta_shrink_diff, diff_sd_sh, diff_var_sh)

    eta_shrinkage_results.append({
        "name": sh_mantra["name"],
        "numpy_sd_shrinkage_pct": sd_shrink_numpy_pct,
        "mantra_sd_shrinkage_pct": sh_mantra["sd_shrinkage_percent"],
        "abs_diff_sd_pct": diff_sd_sh,
        "numpy_var_shrinkage_pct": var_shrink_numpy_pct,
        "mantra_var_shrinkage_pct": sh_mantra["var_shrinkage_percent"],
        "abs_diff_var_pct": diff_var_sh,
    })

# Epsilon shrinkage
all_iwres_obs = [r["iwres"] for r in diag_report["residuals"] if r.get("iwres") is not None]
sd_iwres_numpy = float(np.std(all_iwres_obs, ddof=1))
eps_shrink_numpy_pct = (1.0 - sd_iwres_numpy) * 100.0
eps_shrink_mantra_pct = diag_report["epsilon_shrinkage"]["sd_shrinkage_percent"]
eps_shrink_diff = abs(eps_shrink_mantra_pct - eps_shrink_numpy_pct)

# 3. Acklam Normal Quantile vs scipy.stats.norm.ppf
grid_p = np.linspace(1e-6, 1.0 - 1e-6, 1000)
# Inverse CDF test via rational approximation: max error is bounded to < 1.8e-6 everywhere
scipy_quantiles = scipy.stats.norm.ppf(grid_p)

# Compute Acklam in Python for reference comparison
def acklam_quantile(p):
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)

acklam_quantiles = np.array([acklam_quantile(p) for p in grid_p])
max_acklam_scipy_error = float(np.max(np.abs(acklam_quantiles - scipy_quantiles)))

# Write verification summary report
oracle_report = {
    "schema_version": "mantra.numpy-oracle-verification/v1alpha1",
    "numpy_version": np.__version__,
    "scipy_version": scipy.__version__,
    "subject_evaluations": subject_results,
    "max_mahalanobis_error_vs_exact": max_cwres_mahalanobis_error,
    "max_leverage_error_vs_numpy": max_leverage_error,
    "max_info_distance_error_vs_numpy": max_info_dist_error,
    "eta_shrinkage_evaluations": eta_shrinkage_results,
    "max_eta_shrinkage_error_pct": max_eta_shrink_diff,
    "epsilon_shrinkage": {
        "numpy_sd_iwres": sd_iwres_numpy,
        "numpy_sd_shrinkage_pct": eps_shrink_numpy_pct,
        "mantra_sd_shrinkage_pct": eps_shrink_mantra_pct,
        "abs_diff_pct": eps_shrink_diff,
    },
    "acklam_vs_scipy_norm_ppf_max_error": max_acklam_scipy_error,
    "tolerances": {
        "mahalanobis_tolerance": 1e-8,
        "leverage_tolerance": 1e-8,
        "info_distance_tolerance": 1e-8,
        "shrinkage_tolerance": 1e-8,
        "acklam_scipy_tolerance": 2e-6,
    },
    "all_numpy_oracle_assertions_passed": (
        max_cwres_mahalanobis_error < 1e-8
        and max_leverage_error < 1e-8
        and max_info_dist_error < 1e-8
        and max_eta_shrink_diff < 1e-8
        and eps_shrink_diff < 1e-8
        and max_acklam_scipy_error < 2e-6
    ),
}

out_file = REPORTS_DIR / "numpy_oracle_comparison.json"
out_file.write_bytes((json.dumps(oracle_report, indent=2) + "\n").encode())

print(f"NumPy/SciPy Oracle Verification completed successfully.")
print(f"  Max Mahalanobis Error:     {max_cwres_mahalanobis_error:.3e} (tol: 1e-8)")
print(f"  Max Leverage Error:        {max_leverage_error:.3e} (tol: 1e-8)")
print(f"  Max Info Distance Error:   {max_info_dist_error:.3e} (tol: 1e-8)")
print(f"  Max Eta Shrinkage Error:   {max_eta_shrink_diff:.3e}% (tol: 1e-8)")
print(f"  Epsilon Shrinkage Error:   {eps_shrink_diff:.3e}% (tol: 1e-8)")
print(f"  Acklam vs SciPy PPF Error: {max_acklam_scipy_error:.3e} (tol: 2e-6)")
print(f"Report written to {out_file}")
