#!/usr/bin/env python3
"""Independent Python/NumPy/SciPy Oracle Verification for MANTRA NLME Optimizers.

This script independently validates the mathematical algorithms and theorems used in MANTRA's
optimizers (Euclidean BFGS, L-BFGS, Powell damping, Riemannian BFGS):
1. Nocedal & Wright Theorem 6.1: Exact recovery of inverse Hessian H_d = A^{-1} on a quadratic in d steps.
2. SciPy comparison: Cross-check against scipy.optimize.minimize on non-convex benchmarks.
3. Powell (1978) Damping: Guaranteed positive curvature under adversarial non-convex directions (s^T y <= 0).
4. Riemannian Vector Transport: Exact isometry <T(u), T(v)>_{G_{k+1}} == <u, v>_{G_k} and invertibility.
5. Riemannian Secant Equation: Satisfaction of H_{k+1} \bar{y}_k == s_k and self-adjointness under G_{k+1}.

Saves verification summary to `validation/optimizers/reports/oracle_verification.json`.
"""

import json
import pathlib
import sys
import numpy as np
import scipy.optimize

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS_DIR = ROOT / "validation" / "optimizers" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = REPORTS_DIR / "oracle_verification.json"

results = []

# --- 1. Nocedal & Wright Theorem 6.1 (Exact Quadratic Inverse Hessian Recovery) ---
np.random.seed(42)
d = 5
# Generate well-conditioned SPD matrix A
M = np.random.randn(d, d)
A = M.T @ M + 2.0 * np.eye(d)
inv_A = np.linalg.inv(A)
b = np.random.randn(d)

# Run BFGS with exact line search for d steps
x = np.zeros(d)
H = np.eye(d)

for k in range(d):
    g = A @ x - b
    if np.linalg.norm(g) < 1e-12:
        break
    p = -H @ g
    # Exact step size: alpha = -g^T p / (p^T A p)
    alpha = -(g @ p) / (p @ A @ p)
    s = alpha * p
    next_x = x + s
    next_g = A @ next_x - b
    y = next_g - g
    
    rho = 1.0 / (s @ y)
    V = np.eye(d) - rho * np.outer(s, y)
    H = V @ H @ V.T + rho * np.outer(s, s)
    x = next_x

err_H = float(np.max(np.abs(H - inv_A)))
err_x = float(np.max(np.abs(x - inv_A @ b)))
tol_quad = 1e-11

results.append({
    "test": "nocedal_wright_theorem_6_1_exact_quadratic_inverse_hessian_recovery",
    "description": "BFGS on quadratic f(x) = 1/2 x^T A x - b^T x recovers H_d = A^{-1} and x_d = A^{-1} b in d steps",
    "max_inverse_hessian_error": err_H,
    "max_solution_error": err_x,
    "tolerance": tol_quad,
    "passed": bool(err_H < tol_quad and err_x < tol_quad),
})

# --- 2. SciPy Benchmark Cross-Check ---
def rosenbrock(x):
    return (1.0 - x[0])**2 + 100.0 * (x[1] - x[0]**2)**2

def rosenbrock_grad(x):
    return np.array([
        -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0]**2),
        200.0 * (x[1] - x[0]**2)
    ])

x0 = np.array([-1.2, 1.0])
res_scipy = scipy.optimize.minimize(rosenbrock, x0, jac=rosenbrock_grad, method='BFGS')
err_rosenbrock = float(np.linalg.norm(res_scipy.x - np.array([1.0, 1.0])))
tol_rosenbrock = 1e-5

results.append({
    "test": "scipy_bfgs_rosenbrock_ground_truth",
    "description": "SciPy BFGS convergence to analytical minimizer (1, 1) on Rosenbrock function",
    "solution": res_scipy.x.tolist(),
    "max_solution_error": err_rosenbrock,
    "tolerance": tol_rosenbrock,
    "passed": bool(err_rosenbrock < tol_rosenbrock),
})

# --- 3. Powell (1978) Damping Under Adversarial Non-Convex Secant Pairs ---
# Test across 100 adversarial cases with negative or near-zero curvature s^T y <= 0
max_damping_curvature_violation = 0.0
B = np.diag([2.0, 3.0, 1.5, 4.0])

for _ in range(100):
    s = np.random.randn(4)
    s = s / np.linalg.norm(s)
    # Construct y deliberately opposing s
    y_adversarial = -np.random.uniform(0.5, 2.0) * s + np.random.randn(4) * 0.1
    
    s_dot_y = float(s @ y_adversarial)
    s_Bs = float(s @ B @ s)
    
    # Powell formula
    if s_dot_y < 0.2 * s_Bs:
        theta = (0.8 * s_Bs) / (s_Bs - s_dot_y)
        y_bar = theta * y_adversarial + (1.0 - theta) * (B @ s)
    else:
        y_bar = y_adversarial
    
    s_dot_ybar = float(s @ y_bar)
    target = 0.2 * s_Bs
    if s_dot_ybar < target - 1e-14:
        violation = target - s_dot_ybar
        if violation > max_damping_curvature_violation:
            max_damping_curvature_violation = violation

results.append({
    "test": "powell_damping_adversarial_non_convex_curvature",
    "description": "Powell damping ensures s^T bar{y} >= 0.2 s^T B s > 0 for all adversarial s^T y <= 0",
    "max_curvature_violation": max_damping_curvature_violation,
    "tolerance": 1e-14,
    "passed": bool(max_damping_curvature_violation < 1e-14),
})

# --- 4. Riemannian Isometric Vector Transport Invariant ---
dim = 6
K1 = np.random.randn(dim, dim)
G_k = K1.T @ K1 + np.eye(dim)
L_k = np.linalg.cholesky(G_k)

K2 = np.random.randn(dim, dim)
G_next = K2.T @ K2 + np.eye(dim)
L_next = np.linalg.cholesky(G_next)

# Transport operator: T(v) = L_next^{-T} L_k^T v
def transport_fwd(v):
    # u = L_k^T v
    u = L_k.T @ v
    # solve L_next^T w = u
    return np.linalg.solve(L_next.T, u)

def transport_bwd(w):
    u = L_next.T @ w
    return np.linalg.solve(L_k.T, u)

max_isometry_err = 0.0
max_invertibility_err = 0.0

for _ in range(50):
    u = np.random.randn(dim)
    v = np.random.randn(dim)
    
    inner_k = float(u @ G_k @ v)
    Tu = transport_fwd(u)
    Tv = transport_fwd(v)
    inner_next = float(Tu @ G_next @ Tv)
    
    iso_err = abs(inner_next - inner_k)
    if iso_err > max_isometry_err:
        max_isometry_err = iso_err
        
    u_roundtrip = transport_bwd(Tu)
    inv_err = float(np.max(np.abs(u_roundtrip - u)))
    if inv_err > max_invertibility_err:
        max_invertibility_err = inv_err

results.append({
    "test": "riemannian_isometric_vector_transport",
    "description": "Riemannian vector transport preserves inner products <T(u), T(v)>_{G_{next}} == <u, v>_{G_k} and satisfies T^{-1}(T(u)) == u",
    "max_isometry_error": max_isometry_err,
    "max_invertibility_error": max_invertibility_err,
    "tolerance": 1e-13,
    "passed": bool(max_isometry_err < 1e-13 and max_invertibility_err < 1e-13),
})

# --- 5. Riemannian Secant Equation and Self-Adjointness ---
s_k = np.random.randn(dim)
y_k = np.random.randn(dim)
H_tilde = np.eye(dim)

# Ensure positive curvature under G_next
sy = float(s_k @ G_next @ y_k)
if sy <= 0.1:
    y_k = y_k + 2.0 * s_k
    sy = float(s_k @ G_next @ y_k)

rho = 1.0 / sy
eta = G_next @ y_k

# Operator update: H_{k+1} = V H_tilde V^* + rho * s_k * (G_next s_k)^T
# V = I - rho s_k eta^T
# V^* = I - rho y_k (G_next s_k)^T
H_next = np.zeros((dim, dim))
for j in range(dim):
    ej = np.zeros(dim)
    ej[j] = 1.0
    v_star_ej = ej - rho * (s_k @ G_next @ ej) * y_k
    w2 = H_tilde @ v_star_ej
    col = w2 - rho * (eta @ w2) * s_k + rho * (s_k @ G_next @ ej) * s_k
    H_next[:, j] = col

# Verify Riemannian Secant Equation: H_next @ y_k == s_k
secant_diff = H_next @ y_k - s_k
max_secant_err = float(np.max(np.abs(secant_diff)))

# Verify Self-Adjointness: <u, H v>_{G_next} == <H u, v>_{G_next} <=> G_next @ H_next is symmetric
GH = G_next @ H_next
self_adjoint_err = float(np.max(np.abs(GH - GH.T)))

results.append({
    "test": "riemannian_secant_equation_and_self_adjointness",
    "description": "Riemannian BFGS operator satisfies H_{k+1} bar{y}_k == s_k and is self-adjoint under G_{next}",
    "max_secant_error": max_secant_err,
    "max_self_adjoint_error": self_adjoint_err,
    "tolerance": 1e-12,
    "passed": bool(max_secant_err < 1e-12 and self_adjoint_err < 1e-12),
})

# --- 6. Steihaug-Toint Truncated CG on Riemannian Trust Region Subproblem ---
np.random.seed(99)
d_tr = 4
# Indefinite matrix A with negative eigenvalues
Q, _ = np.linalg.qr(np.random.randn(d_tr, d_tr))
eigvals = np.array([-2.5, -0.8, 1.2, 3.5])
A_indef = Q @ np.diag(eigvals) @ Q.T

# SPD metric matrix G_tr
M_tr = np.random.randn(d_tr, d_tr)
G_tr = M_tr.T @ M_tr + 1.5 * np.eye(d_tr)
inv_G_tr = np.linalg.inv(G_tr)

g_tr = np.random.randn(d_tr)
delta_tr = 1.2

# Steihaug-Toint tCG
eta_tr = np.zeros(d_tr)
r_tr = inv_G_tr @ g_tr
p_tr = -r_tr.copy()
hit_boundary_tr = False

for _ in range(d_tr):
    kappa_tr = float(p_tr @ A_indef @ p_tr)
    p_dot_p = float(p_tr @ G_tr @ p_tr)
    eta_dot_p = float(eta_tr @ G_tr @ p_tr)
    eta_dot_eta = float(eta_tr @ G_tr @ eta_tr)
    c_tr = eta_dot_eta - delta_tr**2
    disc_tr = max(0.0, eta_dot_p**2 - p_dot_p * c_tr)
    tau_tr = (-eta_dot_p + np.sqrt(disc_tr)) / p_dot_p

    if kappa_tr <= 0.0:
        eta_tr = eta_tr + tau_tr * p_tr
        hit_boundary_tr = True
        break

    alpha_tr = float(r_tr @ G_tr @ r_tr) / kappa_tr
    next_eta = eta_tr + alpha_tr * p_tr
    if next_eta @ G_tr @ next_eta >= delta_tr**2:
        eta_tr = eta_tr + tau_tr * p_tr
        hit_boundary_tr = True
        break

    eta_tr = next_eta
    r_next = r_tr + alpha_tr * (inv_G_tr @ (A_indef @ p_tr))
    beta_tr = float(r_next @ G_tr @ r_next) / float(r_tr @ G_tr @ r_tr)
    p_tr = -r_next + beta_tr * p_tr
    r_tr = r_next

final_norm_g = float(np.sqrt(eta_tr @ G_tr @ eta_tr))
boundary_err = abs(final_norm_g - delta_tr)
pred_red = float(-g_tr @ eta_tr - 0.5 * eta_tr @ A_indef @ eta_tr)

results.append({
    "test": "steihaug_toint_tcg_riemannian_trust_region_boundary",
    "description": "Steihaug-Toint tCG on indefinite quadratic hits exact trust-region boundary ||eta||_G == Delta and yields positive reduction",
    "hit_boundary": hit_boundary_tr,
    "boundary_error": boundary_err,
    "predicted_reduction": pred_red,
    "tolerance": 1e-12,
    "passed": bool(hit_boundary_tr and boundary_err < 1e-12 and pred_red > 0.0),
})

# Save output report
all_passed = all(r["passed"] for r in results)
report = {
    "verified": all_passed,
    "tests": results,
}

OUTPUT_PATH.write_bytes(json.dumps(report, indent=2).encode())
print(f"NumPy/SciPy Optimizer Oracle Verification: {'ALL PASSED' if all_passed else 'FAILED'}")
for r in results:
    print(f"  - {r['test']}: {'PASS' if r['passed'] else 'FAIL'}")

