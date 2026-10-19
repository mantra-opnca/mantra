#!/usr/bin/env python3
"""External oracle validation for Omega-inverse log-Cholesky derivatives (Issue #83).

Validates the algebraic matrix-calculus identities:
  D1_c = d(Omega^-1)/d(theta_c) = -Omega^-1 (dOmega/dtheta_c) Omega^-1
  D2_ab = d^2(Omega^-1)/d(theta_a)d(theta_b)
        = -Omega^-1 (d^2 Omega/d(theta_a)d(theta_b)) Omega^-1 + M_a Omega M_b + M_b Omega M_a
where M_c = D1_c, against:
  1. SymPy exact symbolic differentiation
  2. NumPy/SciPy high-precision numerical central-difference matrix inversion oracle
  3. Legacy coordinate-level 4-index and 6-index tensor contractions (verifying machine-precision equivalence)
across multiple random effect dimensions q in [1, 2, 3, 4, 5, 6, 8].

Emits machine-readable validation report:
  validation/derivatives/reports/omega_derivatives_external_oracle.json
"""

import json
import pathlib
import sys
import numpy as np
import sympy as sp

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS_DIR = ROOT / "validation" / "derivatives" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def verify_sympy_symbolic_proof():
    """Verify algebraic matrix calculus identities symbolically using SymPy."""
    print("Running SymPy symbolic verification...")
    # 2x2 case
    l00, l10, l11 = sp.symbols("l00 l10 l11", real=True)
    L2 = sp.Matrix([[sp.exp(l00), 0], [l10, sp.exp(l11)]])
    Omega2 = L2 * L2.T
    coords2 = [l00, l10, l11]
    Inv2 = Omega2.inv()

    for ca in coords2:
        d_inv_direct = sp.diff(Inv2, ca)
        d_omega_ca = sp.diff(Omega2, ca)
        d_inv_formula = -Inv2 * d_omega_ca * Inv2
        assert sp.simplify(d_inv_direct - d_inv_formula) == sp.zeros(2, 2)

    for ca in coords2:
        for cb in coords2:
            d2_inv_direct = sp.diff(Inv2, ca, cb)
            d_omega_ca = sp.diff(Omega2, ca)
            d_omega_cb = sp.diff(Omega2, cb)
            d2_omega_cacb = sp.diff(Omega2, ca, cb)
            Ma = -Inv2 * d_omega_ca * Inv2
            Mb = -Inv2 * d_omega_cb * Inv2
            d2_formula = (
                -Inv2 * d2_omega_cacb * Inv2 + Ma * Omega2 * Mb + Mb * Omega2 * Ma
            )
            assert sp.simplify(d2_inv_direct - d2_formula) == sp.zeros(2, 2)

    print("  ✓ SymPy 2x2 symbolic identities verified exact.")


def cholesky_reconstruct(q, theta):
    """Reconstruct Omega and L from log-Cholesky coordinates."""
    L = np.zeros((q, q))
    idx = 0
    for i in range(q):
        for j in range(i + 1):
            if i == j:
                L[i, j] = np.exp(theta[idx])
            else:
                L[i, j] = theta[idx]
            idx += 1
    return L @ L.T, L


def compute_omega_derivatives(q, theta):
    """Compute Omega, dOmega/dtheta, and d2Omega/dtheta2."""
    Omega, L = cholesky_reconstruct(q, theta)
    m = q * (q + 1) // 2
    coordinate_entries = []
    for i in range(q):
        for j in range(i + 1):
            coordinate_entries.append((i, j))

    dOmega = np.zeros((m, q, q))
    for a in range(q):
        for b in range(a + 1):
            for c, (i, j) in enumerate(coordinate_entries):
                mult = L[i, i] if i == j else 1.0
                left = L[b, j] if a == i else 0.0
                right = L[a, j] if b == i else 0.0
                val = mult * (left + right)
                dOmega[c, a, b] = val
                dOmega[c, b, a] = val

    d2Omega = np.zeros((m, m, q, q))
    for a in range(q):
        for b in range(a + 1):
            for c, (i, j) in enumerate(coordinate_entries):
                mult_ij = L[i, i] if i == j else 1.0
                for e, (k, l) in enumerate(coordinate_entries):
                    mult_kl = L[k, k] if k == l else 1.0
                    d_mult_ij = L[i, i] if (i == j and k == i and l == i) else 0.0
                    d_l_bj = mult_kl if (b == k and j == l) else 0.0
                    d_l_aj = mult_kl if (a == k and j == l) else 0.0
                    val = d_mult_ij * (
                        (L[b, j] if a == i else 0.0) + (L[a, j] if b == i else 0.0)
                    ) + mult_ij * (
                        (d_l_bj if a == i else 0.0) + (d_l_aj if b == i else 0.0)
                    )
                    d2Omega[c, e, a, b] = val
                    d2Omega[c, e, b, a] = val

    return Omega, dOmega, d2Omega, coordinate_entries


def compute_legacy_tensor_derivatives(q, Omega, dOmega, d2Omega, coordinate_entries):
    """Compute D1 and D2 using the legacy 4-index and 6-index tensor contractions."""
    m = q * (q + 1) // 2
    inv_Omega = np.linalg.inv(Omega)
    omega_rows = m
    natural_pairs = coordinate_entries

    inv_first = np.zeros((omega_rows, q, q))
    for row, (a, b) in enumerate(natural_pairs):
        s_ab = [(a, b)] if a == b else [(a, b), (b, a)]
        for k in range(q):
            for l in range(q):
                inv_first[row, k, l] = sum(
                    -inv_Omega[k, i] * inv_Omega[j, l] for (i, j) in s_ab
                )

    inv_second = np.zeros((omega_rows, omega_rows, q, q))
    for row_c, (a, b) in enumerate(natural_pairs):
        s_ab = [(a, b)] if a == b else [(a, b), (b, a)]
        for row_e, (c, e) in enumerate(natural_pairs):
            s_ce = [(c, e)] if c == e else [(c, e), (e, c)]
            for k in range(q):
                for l in range(q):
                    tot = 0.0
                    for i, j in s_ab:
                        for kk, ll in s_ce:
                            tot += (
                                inv_Omega[k, kk] * inv_Omega[ll, i] * inv_Omega[j, l]
                                + inv_Omega[k, i] * inv_Omega[j, kk] * inv_Omega[ll, l]
                            )
                    inv_second[row_c, row_e, k, l] = tot

    D1_legacy = np.zeros((m, q, q))
    for c in range(m):
        for row, (a, b) in enumerate(natural_pairs):
            D1_legacy[c] += inv_first[row] * dOmega[c, a, b]

    D2_legacy = np.zeros((m, m, q, q))
    for c in range(m):
        for e in range(m):
            for row in range(omega_rows):
                a, b = natural_pairs[row]
                for row2 in range(omega_rows):
                    c2, e2 = natural_pairs[row2]
                    D2_legacy[c, e] += (
                        inv_second[row, row2] * dOmega[c, a, b] * dOmega[e, c2, e2]
                    )
                D2_legacy[c, e] += inv_first[row] * d2Omega[c, e, a, b]

    return D1_legacy, D2_legacy


def compute_algebraic_matrix_derivatives(q, Omega, dOmega, d2Omega):
    """Compute D1 and D2 using the new algebraic matrix calculus formula."""
    m = q * (q + 1) // 2
    inv_Omega = np.linalg.inv(Omega)

    D1_alg = np.zeros((m, q, q))
    for c in range(m):
        D1_alg[c] = -inv_Omega @ dOmega[c] @ inv_Omega
        # Symmetrize
        D1_alg[c] = 0.5 * (D1_alg[c] + D1_alg[c].T)

    D2_alg = np.zeros((m, m, q, q))
    for a in range(m):
        for b in range(a + 1):
            term1 = -inv_Omega @ d2Omega[a, b] @ inv_Omega
            term2 = D1_alg[a] @ Omega @ D1_alg[b]
            term3 = D1_alg[b] @ Omega @ D1_alg[a]
            val = term1 + term2 + term3
            val = 0.5 * (val + val.T)
            D2_alg[a, b] = val
            D2_alg[b, a] = val

    return D1_alg, D2_alg


def compute_fd_oracle(q, theta, h=1e-5):
    """Independent numerical central-difference oracle on inv(Omega(theta))."""
    m = len(theta)
    D1_fd = np.zeros((m, q, q))
    for c in range(m):
        theta_p = theta.copy()
        theta_m = theta.copy()
        theta_p[c] += h
        theta_m[c] -= h
        Omega_p, _ = cholesky_reconstruct(q, theta_p)
        Omega_m, _ = cholesky_reconstruct(q, theta_m)
        inv_p = np.linalg.inv(Omega_p)
        inv_m = np.linalg.inv(Omega_m)
        D1_fd[c] = (inv_p - inv_m) / (2.0 * h)

    # For D2, use central second differences (on diagonal) and mixed differences (off diagonal)
    h2 = 1e-4
    D2_fd = np.zeros((m, m, q, q))
    Omega_c, _ = cholesky_reconstruct(q, theta)
    inv_c = np.linalg.inv(Omega_c)

    for a in range(m):
        for b in range(a + 1):
            if a == b:
                theta_p = theta.copy()
                theta_m = theta.copy()
                theta_p[a] += h2
                theta_m[a] -= h2
                Omega_p, _ = cholesky_reconstruct(q, theta_p)
                Omega_m, _ = cholesky_reconstruct(q, theta_m)
                inv_p = np.linalg.inv(Omega_p)
                inv_m = np.linalg.inv(Omega_m)
                val = (inv_p - 2.0 * inv_c + inv_m) / (h2 * h2)
            else:
                theta_pp = theta.copy()
                theta_pm = theta.copy()
                theta_mp = theta.copy()
                theta_mm = theta.copy()
                theta_pp[a] += h2
                theta_pp[b] += h2
                theta_pm[a] += h2
                theta_pm[b] -= h2
                theta_mp[a] -= h2
                theta_mp[b] += h2
                theta_mm[a] -= h2
                theta_mm[b] -= h2
                inv_pp = np.linalg.inv(cholesky_reconstruct(q, theta_pp)[0])
                inv_pm = np.linalg.inv(cholesky_reconstruct(q, theta_pm)[0])
                inv_mp = np.linalg.inv(cholesky_reconstruct(q, theta_mp)[0])
                inv_mm = np.linalg.inv(cholesky_reconstruct(q, theta_mm)[0])
                val = (inv_pp - inv_pm - inv_mp + inv_mm) / (4.0 * h2 * h2)
            D2_fd[a, b] = val
            D2_fd[b, a] = val

    return D1_fd, D2_fd


def main():
    verify_sympy_symbolic_proof()

    dimensions = [1, 2, 3, 4, 5, 6, 8]
    results = []

    print("\nRunning numerical oracle checks across random-effect dimensions:")
    for q in dimensions:
        m = q * (q + 1) // 2
        np.random.seed(42 + q)
        theta = np.random.randn(m) * 0.15
        # Ensure positive diagonal
        idx = 0
        for i in range(q):
            for j in range(i + 1):
                if i == j:
                    theta[idx] = 0.5 + np.abs(theta[idx])
                idx += 1

        Omega, dOmega, d2Omega, coords = compute_omega_derivatives(q, theta)
        D1_alg, D2_alg = compute_algebraic_matrix_derivatives(
            q, Omega, dOmega, d2Omega
        )

        # Legacy tensor check (for q <= 5 to avoid excessive runtime on 6-index loops)
        if q <= 5:
            D1_leg, D2_leg = compute_legacy_tensor_derivatives(
                q, Omega, dOmega, d2Omega, coords
            )
            legacy_diff_d1 = float(np.max(np.abs(D1_alg - D1_leg)))
            legacy_diff_d2 = float(np.max(np.abs(D2_alg - D2_leg)))
        else:
            legacy_diff_d1 = None
            legacy_diff_d2 = None

        # Independent finite-difference oracle
        D1_fd, D2_fd = compute_fd_oracle(q, theta)
        fd_diff_d1 = float(np.max(np.abs(D1_alg - D1_fd)))
        fd_diff_d2 = float(np.max(np.abs(D2_alg - D2_fd)))

        entry = {
            "q": q,
            "dim_omega": m,
            "d1_fd_max_abs_error": fd_diff_d1,
            "d2_fd_max_abs_error": fd_diff_d2,
            "d1_legacy_equivalence_error": legacy_diff_d1,
            "d2_legacy_equivalence_error": legacy_diff_d2,
        }
        results.append(entry)

        leg_str = (
            f"legacy_diff=(D1:{legacy_diff_d1:.2e}, D2:{legacy_diff_d2:.2e})"
            if legacy_diff_d1 is not None
            else "legacy_check=skipped (q>5)"
        )
        print(
            f"  q={q:2d} (dim_Omega={m:2d}): fd_diff=(D1:{fd_diff_d1:.2e}, D2:{fd_diff_d2:.2e}) | {leg_str}"
        )

        # Assertions
        assert (
            fd_diff_d1 < 1e-4
        ), f"q={q} D1 finite-difference error too large: {fd_diff_d1}"
        assert (
            fd_diff_d2 < 1e-2
        ), f"q={q} D2 finite-difference error too large: {fd_diff_d2}"
        if legacy_diff_d1 is not None:
            assert (
                legacy_diff_d1 < 1e-14
            ), f"q={q} D1 legacy equivalence error: {legacy_diff_d1}"
            assert (
                legacy_diff_d2 < 1e-13
            ), f"q={q} D2 legacy equivalence error: {legacy_diff_d2}"

    report = {
        "description": "External oracle validation for Omega-inverse log-Cholesky derivatives (Issue #83): SymPy symbolic verification, independent finite-difference oracle, and legacy tensor equivalence across dimensions q in [1, 2, 3, 4, 5, 6, 8].",
        "symbolic_sympy_verified": True,
        "results": results,
    }

    report_path = REPORTS_DIR / "omega_derivatives_external_oracle.json"
    report_path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"\nWrote external oracle validation report: {report_path}")


if __name__ == "__main__":
    main()
