#!/usr/bin/env python3
"""Independent fixed-point / retraction oracle for issue #42 (optimizer invariance).

Reference-only: NumPy/SciPy, no MANTRA code. Closed-form Gaussian objectives with an
analytical expected Fisher metric (expectation over the data at the point x, all random
effects absent: population = the observed-data i.i.d. Gaussian family):

    G_ab = n [ dm_a' C^-1 dm_b + 1/2 tr(C^-1 dC_a C^-1 dC_b) ]

Every derivative in a chart z is taken by complex step of the *composed* map
(mean, covariance) o phi, i.e. gradient, metric and Jacobian in a chart are computed
directly there and never by applying J' g or J' G J. The transformation laws
    g_z = J' g_x,   G_z = J' G_x J,   J d_z = d_x   (G d = -g via linear solves)
are then checked separately, so a compensating pair of wrong transformations cannot pass.

Section outputs (validation/optimizer_invariance/reports/analytical_oracle.json):
  * fixed_point      laws per fixture x chart pair (undamped), tolerance 1e-10
  * adversarial      omitted Jacobian factor / untransformed ridge must be *detected*
  * ridge            coordinate-policy vs plain vs tensorial ridge, loss quantified
  * retraction       alpha=2^-k sweep: chart-additive vs exponential map, log-log slopes
  * stopping         coordinate gradient norm vs Riemannian norm sqrt(g' G^-1 g)

Declared before the run (do not tune to the result):
  fixed-point tolerance 1e-10; retraction slope target 2.0 +/- 0.15 fitted on k=4..8.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT_DIR = ROOT / "validation" / "optimizer_invariance" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIXED_POINT_TOL = 1e-10
SLOPE_TARGET, SLOPE_TOL, SLOPE_K = 2.0, 0.15, range(4, 9)
RIDGES = [0.0, 1e-12, 1e-8, 1e-4, 1e-2]
STEP_KS = list(range(0, 9))
H = 1e-30  # complex-step size


# ---------------------------------------------------------------- linear algebra
def det_inv(C):
    """Closed-form determinant/inverse for 1x1 and 2x2 (complex-step safe)."""
    if C.shape == (1, 1):
        return C[0, 0], np.array([[1.0 / C[0, 0]]], dtype=C.dtype)
    a, b, c, d = C[0, 0], C[0, 1], C[1, 0], C[1, 1]
    det = a * d - b * c
    return det, np.array([[d, -b], [-c, a]], dtype=C.dtype) / det


# ---------------------------------------------------------------- Gaussian models
class Fixture:
    """i.i.d. Gaussian family N(m(x), C(x)) with n observations; x = natural coords."""

    def __init__(self, name, mc, Y, x0, natural_names):
        self.name, self.mc, self.Y, self.x0 = name, mc, Y, np.asarray(x0, float)
        self.n = Y.shape[0]
        self.natural_names = natural_names

    def nll(self, x):
        m, C = self.mc(x)
        det, inv = det_inv(C)
        r = self.Y - m[None, :]
        quad = sum(r[i] @ inv @ r[i] for i in range(self.n))
        return 0.5 * self.n * np.log(det) + 0.5 * quad

    def fisher_from_derivs(self, m, C, dm, dC):
        _, inv = det_inv(C.real)
        k = len(dm)
        G = np.zeros((k, k))
        for a in range(k):
            for b in range(k):
                G[a, b] = self.n * (
                    dm[a] @ inv @ dm[b] + 0.5 * np.trace(inv @ dC[a] @ inv @ dC[b])
                )
        return G


class Chart:
    def __init__(self, name, phi, phi_inv, jac=None):
        self.name, self.phi, self.phi_inv, self.jac = name, phi, phi_inv, jac


def chart_quantities(fx, ch, z):
    """Gradient, expected Fisher and Jacobian *computed in chart z* by complex step."""
    k = len(z)
    g = np.zeros(k)
    J = np.zeros((k, k))
    dm, dC = [], []
    for j in range(k):
        zc = z.astype(complex)
        zc[j] += 1j * H
        x = ch.phi(zc)
        g[j] = fx.nll(x).imag / H
        J[:, j] = x.imag / H
        m, C = fx.mc(x)
        dm.append(m.imag / H)
        dC.append(C.imag / H)
    m, C = fx.mc(ch.phi(z.astype(complex)))
    G = fx.fisher_from_derivs(m, C, dm, dC)
    return g, G, J


def rel(a, b, floor=1.0):
    return float(np.linalg.norm(a - b) / max(floor, np.linalg.norm(b)))


def coord_ridge(G, lam):
    """Production coordinate policy: lam * max(|G_ii|, 1) added to each diagonal entry."""
    return G + np.diag(lam * np.maximum(np.abs(np.diag(G)), 1.0))


# ---------------------------------------------------------------- fixtures / charts
def expit(u):
    return 1.0 / (1.0 + np.exp(-u))


def make_fixtures():
    rng = np.random.default_rng(20260929)

    # F1: one parameter (mean, known variance 0.5^2)
    y1 = rng.normal(2.0, 0.5, size=(12, 1))
    f1 = Fixture(
        "gauss_1p_mean",
        lambda x: (np.array([x[0]]), np.array([[0.25]], dtype=x.dtype)),
        y1, [2.4], ["mu"],
    )
    c1 = [
        Chart("natural", lambda z: z, lambda x: x, lambda z: np.eye(1)),
        Chart("affine_scale_1e3", lambda z: 1e-3 * z + 0.5, lambda x: (x - 0.5) / 1e-3,
              lambda z: np.array([[1e-3]])),
    ]

    # F2: two parameters (mean, sd)
    y2 = rng.normal(1.5, 0.8, size=(15, 1))
    f2 = Fixture(
        "gauss_2p_mean_sd",
        lambda x: (np.array([x[0]]), np.array([[x[1] * x[1]]], dtype=x.dtype)),
        y2, [float(y2.mean()) + 0.3, float(y2.std()) * 1.3], ["mu", "sigma"],
    )
    lo, hi = 0.05, 4.0
    A = np.array([[0.0, 2.5], [0.7, 0.0]])  # permutation + scale
    cvec = np.array([0.3, 0.1])
    c2 = [
        Chart("natural", lambda z: z, lambda x: x, lambda z: np.eye(2)),
        Chart("affine_perm_scale", lambda z: A @ z + cvec,
              lambda x: np.linalg.solve(A, x - cvec), lambda z: A),
        Chart("log_sigma", lambda z: np.array([z[0], np.exp(z[1])]),
              lambda x: np.array([x[0], np.log(x[1])]),
              lambda z: np.diag([1.0, np.exp(z[1])])),
        Chart("scaled_logit_sigma",
              lambda z: np.array([z[0], lo + (hi - lo) / (1.0 + np.exp(-z[1]))]),
              lambda x: np.array([x[0], np.log((x[1] - lo) / (hi - x[1]))]),
              lambda z: np.diag([1.0, (hi - lo) * expit(z[1].real) * (1 - expit(z[1].real))])),
    ]

    # F3: 2x2 SPD covariance, zero-mean bivariate normal
    Y3 = rng.multivariate_normal([0, 0], [[1.4, 0.5], [0.5, 0.9]], size=40)
    S = Y3.T @ Y3 / len(Y3)
    x03 = [S[0, 0] * 1.25, S[0, 1] * 0.6 + 0.05, S[1, 1] * 0.85]
    f3 = Fixture(
        "gauss_2d_spd",
        lambda x: (np.zeros(2), np.array([[x[0], x[1]], [x[1], x[2]]], dtype=x.dtype)),
        Y3, x03, ["S11", "S12", "S22"],
    )

    def logchol(z):
        a, b, c = z
        return np.array([np.exp(2 * a), np.exp(a) * b, b * b + np.exp(2 * c)])

    def logchol_inv(x):
        a = 0.5 * np.log(x[0])
        b = x[1] / np.exp(a)
        return np.array([a, b, 0.5 * np.log(x[2] - b * b)])

    def matlog(z):
        p, q, r = z
        mu, d = 0.5 * (p + r), 0.5 * (p - r)
        w = np.sqrt(d * d + q * q)
        ch, sh = np.cosh(w), np.sinh(w) / w
        e = np.exp(mu)
        return np.array([e * (ch + sh * d), e * sh * q, e * (ch - sh * d)])

    def matlog_inv(x):
        vals, vecs = np.linalg.eigh(np.array([[x[0], x[1]], [x[1], x[2]]]))
        L = vecs @ np.diag(np.log(vals)) @ vecs.T
        return np.array([L[0, 0], L[0, 1], L[1, 1]])

    c3 = [
        Chart("natural", lambda z: z, lambda x: x),
        Chart("log_cholesky", logchol, logchol_inv),
        Chart("matrix_log", matlog, matlog_inv),
    ]
    return [(f1, c1), (f2, c2), (f3, c3)]


# ---------------------------------------------------------------- fixed point
def fixed_point_pair(fx, cn, cz, x0, wrong=None):
    """Laws for the natural reference chart cn vs chart cz at scientific point x0."""
    zn, zz = cn.phi_inv(x0), cz.phi_inv(x0)
    gx, Gx, _ = chart_quantities(fx, cn, zn)
    gz, Gz, Jz_cs = chart_quantities(fx, cz, zz)
    # cn is always the identity (natural) chart, so dx/dz is the complex-step Jacobian of phi_z
    assert cn.name == "natural"
    J = Jz_cs
    Jt = J.T
    if wrong == "omit_jacobian_on_metric":
        Gz_law = Jt @ Gx
        gz_law = Jt @ gx
    else:
        Gz_law, gz_law = Jt @ Gx @ J, Jt @ gx
    dx = np.linalg.solve(Gx, -gx)
    dz = np.linalg.solve(Gz, -gz)
    if wrong == "omit_jacobian_on_metric":
        dz = np.linalg.solve(Gz_law, -gz)
    mapped = J @ dz
    cos = float(mapped @ Gx @ dx / np.sqrt((mapped @ Gx @ mapped) * (dx @ Gx @ dx)))
    return {
        "gradient_pullback_rel_err": rel(gz, gz_law),
        "metric_pullback_rel_err": rel(Gz, Gz_law),
        "direction_rel_err": rel(mapped, dx),
        "metric_cosine": cos,
        "solve_residual": float(np.linalg.norm(Gz @ dz + gz)),
        "directional_derivative_x": float(gx @ dx),
        "directional_derivative_z": float(gz @ dz),
        "metric_symmetry_err": float(np.linalg.norm(Gz - Gz.T)),
        "metric_condition_z": float(np.linalg.cond(Gz)),
        "jacobian_analytic_vs_complex_step": (
            None if cz.jac is None else float(np.linalg.norm(cz.jac(zz) - J))
        ),
    }, dict(gx=gx, Gx=Gx, gz=gz, Gz=Gz, J=J, dx=dx, dz=dz, zz=zz, zn=zn)


def ridge_study(parts):
    gx, Gx, gz, Gz, J, dx = (parts[k] for k in ("gx", "Gx", "gz", "Gz", "J", "dx"))
    n = len(gx)
    out = []
    for lam in RIDGES:
        Rx = lam * np.eye(n)
        dx_l = np.linalg.solve(Gx + Rx, -gx)
        dx_c = np.linalg.solve(coord_ridge(Gx, lam), -gx)
        # coordinate policy applied in the chart
        e_coord = rel(J @ np.linalg.solve(coord_ridge(Gz, lam), -gz), dx_c)
        # plain lam*I in the chart, reference lam*I in natural coordinates
        e_plain = rel(J @ np.linalg.solve(Gz + lam * np.eye(n), -gz), dx_l)
        # tensorially transformed regulariser R_z = J' R_x J
        e_tens = rel(J @ np.linalg.solve(Gz + J.T @ Rx @ J, -gz), dx_l)
        out.append({"ridge": lam, "coordinate_policy_err": e_coord,
                    "plain_lambda_I_err": e_plain, "tensorial_err": e_tens})
    return out


# ---------------------------------------------------------------- retraction sweep
def christoffel_rhs(fx):
    def metric(x):
        z = x.astype(complex)
        # natural chart quantities by complex step at real x
        k = len(x)
        dm, dC = [], []
        for j in range(k):
            zc = z.copy()
            zc[j] += 1j * H
            m, C = fx.mc(zc)
            dm.append(m.imag / H)
            dC.append(C.imag / H)
        m, C = fx.mc(z)
        return fx.fisher_from_derivs(m, C, dm, dC)

    def dmetric(x, h=1e-5):
        k = len(x)
        dG = np.zeros((k, k, k))
        for l in range(k):
            e = np.zeros(k)
            e[l] = 1.0
            f = lambda s: metric(x + s * e)
            dG[l] = (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
        return dG

    def rhs(_, s):
        k = len(s) // 2
        x, v = s[:k], s[k:]
        G, dG = metric(x), dmetric(x)
        # Gamma_{l,ij} = 1/2 (d_i G_lj + d_j G_li - d_l G_ij); accel = -G^-1 Gamma(v,v)
        Gam = 0.5 * (np.einsum("ilj->lij", dG) + np.einsum("jli->lij", dG) - dG)
        acc = -np.linalg.solve(G, np.einsum("lij,i,j->l", Gam, v, v))
        return np.concatenate([v, acc])

    return rhs


def exp_map(fx, rhs, x0, v, t):
    sol = solve_ivp(rhs, [0.0, t], np.concatenate([x0, v]), method="DOP853",
                    rtol=1e-13, atol=1e-14)
    return sol.y[: len(x0), -1]


def retraction_study(fx, cz, x0, dx, dz, zz, rhs):
    rows = []
    for k in STEP_KS:
        a = 2.0 ** (-k)
        x_chart = cz.phi(zz + a * dz)
        x_nat_add = x0 + a * dx
        x_exp = exp_map(fx, rhs, x0, dx, a)
        rows.append({
            "k": k, "alpha": a,
            "chart_vs_natural_additive": float(np.linalg.norm(x_chart - x_nat_add)),
            "chart_vs_exponential": float(np.linalg.norm(x_chart - x_exp)),
            "natural_additive_vs_exponential": float(np.linalg.norm(x_nat_add - x_exp)),
        })
    return rows


def slope(rows, key):
    ks = [r for r in rows if r["k"] in SLOPE_K]
    d = np.array([r[key] for r in ks])
    if d.max() < 1e-12:
        return None  # exact agreement (affine): no O(alpha^2) term to fit
    a = np.array([r["alpha"] for r in ks])
    return float(np.polyfit(np.log2(a), np.log2(d), 1)[0])


# ---------------------------------------------------------------- main
def main():
    report = {"tolerances": {"fixed_point": FIXED_POINT_TOL,
                             "slope_target": SLOPE_TARGET, "slope_tol": SLOPE_TOL,
                             "slope_fit_k": list(SLOPE_K)},
              "fixed_point": [], "adversarial": [], "ridge": [],
              "retraction": [], "stopping": []}
    failures = []
    for fx, charts in make_fixtures():
        rhs = christoffel_rhs(fx)
        cn = charts[0]
        for cz in charts[1:]:
            r, parts = fixed_point_pair(fx, cn, cz, fx.x0)
            key = f"{fx.name}/{cn.name}->{cz.name}"
            report["fixed_point"].append({"case": key, **r})
            for f in ("gradient_pullback_rel_err", "metric_pullback_rel_err", "direction_rel_err"):
                if r[f] > FIXED_POINT_TOL:
                    failures.append(f"{key} {f}={r[f]:.2e}")
            # adversarial: omitted Jacobian factor must break the law
            rw, _ = fixed_point_pair(fx, cn, cz, fx.x0, wrong="omit_jacobian_on_metric")
            tensorial = ridge_study(parts)
            plain = max(t["plain_lambda_I_err"] for t in tensorial if t["ridge"] > 0)
            trivial_chart = cz.name.startswith("affine_scale") or np.allclose(parts["J"], np.eye(len(fx.x0)))
            report["adversarial"].append({
                "case": key,
                "omit_jacobian_metric_pullback_err": rw["metric_pullback_rel_err"],
                "omit_jacobian_direction_err": rw["direction_rel_err"],
                "untransformed_ridge_max_err": plain,
                "detected_omitted_jacobian": rw["metric_pullback_rel_err"] > 1e-6
                    or np.allclose(parts["J"], np.eye(len(fx.x0))),
                "detected_untransformed_ridge": plain > 1e-6,
            })
            if not np.allclose(parts["J"], np.eye(len(fx.x0))):
                if rw["metric_pullback_rel_err"] <= 1e-6:
                    failures.append(f"{key} omitted-Jacobian NOT detected")
                if plain <= 1e-6:
                    failures.append(f"{key} untransformed ridge NOT detected")
            for t in tensorial:
                if t["tensorial_err"] > FIXED_POINT_TOL:
                    failures.append(f"{key} tensorial ridge {t['ridge']} err={t['tensorial_err']:.2e}")
                report["ridge"].append({"case": key, **t})
            rows = retraction_study(fx, cz, fx.x0, parts["dx"], parts["dz"], parts["zz"], rhs)
            sl = {k: slope(rows, k) for k in
                  ("chart_vs_natural_additive", "chart_vs_exponential",
                   "natural_additive_vs_exponential")}
            report["retraction"].append({"case": key, "rows": rows, "log_log_slopes": sl})
            for k, s in sl.items():
                if s is not None and abs(s - SLOPE_TARGET) > SLOPE_TOL:
                    failures.append(f"{key} slope[{k}]={s:.3f}")
            gnorm_z = float(np.linalg.norm(parts["gz"]))
            gnorm_x = float(np.linalg.norm(parts["gx"]))
            riem_x = float(np.sqrt(parts["gx"] @ np.linalg.solve(parts["Gx"], parts["gx"])))
            riem_z = float(np.sqrt(parts["gz"] @ np.linalg.solve(parts["Gz"], parts["gz"])))
            report["stopping"].append({
                "case": key, "coordinate_grad_norm_natural": gnorm_x,
                "coordinate_grad_norm_chart": gnorm_z,
                "coordinate_norm_ratio": gnorm_z / gnorm_x,
                "riemannian_norm_natural": riem_x, "riemannian_norm_chart": riem_z,
                "riemannian_norm_rel_diff": abs(riem_z - riem_x) / riem_x,
            })
            if abs(riem_z - riem_x) / riem_x > FIXED_POINT_TOL:
                failures.append(f"{key} riemannian norm not invariant")
    report["failures"] = failures
    report["passed"] = not failures
    (OUT_DIR / "analytical_oracle.json").write_bytes(json.dumps(report, indent=2).encode())
    print(f"analytical oracle: {'PASS' if not failures else 'FAIL'}"
          f" ({len(report['fixed_point'])} pairs)")
    for f in failures:
        print("  -", f)
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
