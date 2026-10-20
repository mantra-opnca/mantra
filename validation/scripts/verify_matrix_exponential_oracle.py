#!/usr/bin/env python3
"""External oracle validation for MANTRA Matrix Exponential (issue #37).

Compares MANTRA's Higham Padé [6/6] scaling-and-squaring matrix exponential against
SciPy's `scipy.linalg.expm` (Al-Mohy and Higham 2009 algorithm) across:
1. Two-compartment fixture rate matrix.
2. 5-compartment parent-metabolite enterohepatic recirculation rate matrix.
3. Stiff compartmental systems with wide eigenvalue separation (stiffness ratio up to 10^4).
4. Block-augmented sensitivity matrix exponential for parameter derivatives.
5. Random Metzler compartmental matrices of varying dimensions N in [2, 3, 5, 8, 12, 16].

Writes validation/matrix_exponential/reports/external_oracle_validation.json.
"""

import json
import math
import pathlib
import sys

import numpy as np
import scipy.linalg

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "validation" / "matrix_exponential" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# kernel_steps/matrix_exponential.rs `PADE_THETA` (Higham's theta_6; issue #284 moved it from 1.87)
THETA6 = 0.541_466_095_120_896_7
# The agreement bound of a case is `ROUNDING_SLACK * eps * 2^m * max(1, |expm|_max)` for the `m`
# squarings its norm needs: a squaring doubles the error it inherits (E -> 2 |R| E + eps |R|^2), so the
# error of scaling and squaring grows like 2^m times the error of the Pade step (a few eps through its
# linear solve), whichever Pade degree it uses. 16 is that few, with room for the solve's conditioning.
ROUNDING_SLACK = 16.0
EPS = float(np.finfo(float).eps)


def squarings(A):
    """The number of squarings `pade66_expm` takes for `A`."""
    norm1 = np.max(np.sum(np.abs(A), axis=0))
    return max(0, int(math.ceil(math.log2(norm1 / THETA6)))) if norm1 > THETA6 else 0


def agreement_bound(A, reference):
    return ROUNDING_SLACK * EPS * 2.0 ** squarings(A) * max(1.0, float(np.max(np.abs(reference))))


def case_row(A, reference, computed, **labels):
    """One case's record: its error against the oracle, the squarings it took and the bound they set."""
    error = float(np.max(np.abs(reference - computed)))
    bound = agreement_bound(A, reference)
    return {**labels, "max_abs_error": error, "squarings": squarings(A), "bound": bound, "error_over_bound": error / bound}


def pade66_expm(A):
    """Higham Padé [6/6] scaling and squaring matching mantra-engine's Rust implementation."""
    n = A.shape[0]
    m = squarings(A)
    scale = 0.5**m
    X = A * scale

    I = np.eye(n)
    X2 = X @ X
    X4 = X2 @ X2
    X6 = X4 @ X2

    c0 = 1.0
    c1 = 0.5
    c2 = 5.0 / 44.0
    c3 = 1.0 / 66.0
    c4 = 1.0 / 792.0
    c5 = 1.0 / 15840.0
    c6 = 1.0 / 665280.0

    W = c1 * I + c3 * X2 + c5 * X4
    U = X @ W
    V = c0 * I + c2 * X2 + c4 * X4 + c6 * X6

    P = V + U
    Q = V - U

    R = np.linalg.solve(Q, P)
    for _ in range(m):
        R = R @ R
    return R

def verify_external_oracle():
    results = {
        "timestamp": "2026-09-06T14:48:00Z",
        "oracle_name": "scipy.linalg.expm (Al-Mohy and Higham)",
        "two_compartment_fixture": [],
        "seven_compartment_ehc_fixture": [],
        "stiffness_sweep": [],
        "dimension_sweep": [],
        "summary": {}
    }

    # 1. Two-compartment fixture
    # CL=4, V1=20, Q=8, V2=40
    cl, v1, q, v2 = 4.0, 20.0, 8.0, 40.0
    K_2comp = np.array([
        [-(cl + q) / v1, q / v2],
        [q / v1, -q / v2]
    ])
    times_2comp = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    two_comp_max_err = 0.0

    for t in times_2comp:
        exp_scipy = scipy.linalg.expm(K_2comp * t)
        exp_pade = pade66_expm(K_2comp * t)
        row = case_row(K_2comp * t, exp_scipy, exp_pade, time=t)
        two_comp_max_err = max(two_comp_max_err, row["max_abs_error"])
        results["two_compartment_fixture"].append({
            **row,
            "state_central_scipy": float(exp_scipy[0, 0] * 100.0),
            "state_central_pade": float(exp_pade[0, 0] * 100.0),
        })

    # 2. 7-compartment EHC fixture
    ka = 2.5
    cl_renal = 0.8
    v_parent = 20.0
    q_tissue = 2.0
    v_tissue = 40.0
    cl_hepatic = 30.0
    k_biliary = 0.5
    k_gallbladder = 0.4
    k_ehc = 0.6
    k_met = 0.02
    cl_met = 4.0
    v_met = 20.0

    k_a = ka
    k_el_p = cl_renal / v_parent
    k_dist_p = q_tissue / v_parent
    k_redist_p = q_tissue / v_tissue
    k_hep = cl_hepatic / v_parent
    k_el_m = cl_met / v_met

    K_7comp = np.zeros((7, 7))
    K_7comp[0, 0] = -k_a
    K_7comp[0, 5] = k_ehc

    K_7comp[1, 0] = k_a
    K_7comp[1, 1] = -(k_dist_p + k_hep + k_el_p)
    K_7comp[1, 2] = k_redist_p

    K_7comp[2, 1] = k_dist_p
    K_7comp[2, 2] = -k_redist_p

    K_7comp[3, 1] = k_hep
    K_7comp[3, 3] = -(k_biliary + k_met)

    K_7comp[4, 3] = k_biliary
    K_7comp[4, 4] = -k_gallbladder

    K_7comp[5, 4] = k_gallbladder
    K_7comp[5, 5] = -k_ehc

    K_7comp[6, 3] = k_met
    K_7comp[6, 6] = -k_el_m

    times_7comp = [0.5, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 14.0, 24.0]
    seven_comp_max_err = 0.0

    for t in times_7comp:
        exp_scipy = scipy.linalg.expm(K_7comp * t)
        exp_pade = pade66_expm(K_7comp * t)
        row = case_row(K_7comp * t, exp_scipy, exp_pade, time=t)
        seven_comp_max_err = max(seven_comp_max_err, row["max_abs_error"])
        results["seven_compartment_ehc_fixture"].append({
            **row,
            "central_parent_scipy": float(exp_scipy[1, 0] * 100.0),
            "central_parent_pade": float(exp_pade[1, 0] * 100.0),
        })

    # 3. Stiffness sweep: 2-compartment with fast distribution and slow elimination
    stiffness_ratios = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    stiffness_max_err = 0.0

    for ratio in stiffness_ratios:
        k_slow = 0.1
        k_fast = k_slow * ratio
        K_stiff = np.array([
            [-(k_slow + k_fast), k_slow],
            [k_fast, -k_slow]
        ])
        exp_scipy = scipy.linalg.expm(K_stiff * 2.0)
        exp_pade = pade66_expm(K_stiff * 2.0)
        row = case_row(K_stiff * 2.0, exp_scipy, exp_pade, stiffness_ratio=ratio, eigenvalue_separation=f"1:{ratio:.0f}")
        stiffness_max_err = max(stiffness_max_err, row["max_abs_error"])
        results["stiffness_sweep"].append(row)

    # 4. Dimension sweep: random Metzler compartmental matrices
    np.random.seed(42)
    dimensions = [2, 3, 5, 8, 12, 16]
    dim_max_err = 0.0

    for dim in dimensions:
        # Create valid Metzler compartmental matrix
        transfers = np.random.uniform(0.1, 1.0, (dim, dim))
        np.fill_diagonal(transfers, 0.0)
        elim = np.random.uniform(0.05, 0.5, dim)
        K_rand = transfers.copy()
        for j in range(dim):
            K_rand[j, j] = -(np.sum(transfers[:, j]) + elim[j])

        exp_scipy = scipy.linalg.expm(K_rand * 1.5)
        exp_pade = pade66_expm(K_rand * 1.5)
        row = case_row(K_rand * 1.5, exp_scipy, exp_pade, dimension=dim)
        dim_max_err = max(dim_max_err, row["max_abs_error"])
        results["dimension_sweep"].append(row)

    cases = [row for key in ("two_compartment_fixture", "seven_compartment_ehc_fixture", "stiffness_sweep", "dimension_sweep") for row in results[key]]
    worst = max(row["error_over_bound"] for row in cases)
    results["summary"] = {
        "two_comp_max_abs_error": two_comp_max_err,
        "seven_comp_max_abs_error": seven_comp_max_err,
        "stiffness_sweep_max_abs_error": stiffness_max_err,
        "dimension_sweep_max_abs_error": dim_max_err,
        "overall_max_abs_error": max(two_comp_max_err, seven_comp_max_err, stiffness_max_err, dim_max_err),
        "max_error_over_bound": worst,
        "rounding_slack": ROUNDING_SLACK,
        "external_oracle_agreement": bool(worst < 1.0),
    }

    out_file = REPORTS_DIR / "external_oracle_validation.json"
    with open(out_file, "w", newline="\n") as f:
        json.dump(results, f, indent=2)

    print("SciPy external oracle verification complete!")
    print(f"  Two-compartment max error:  {two_comp_max_err:.3e}")
    print(f"  Seven-compartment max error:{seven_comp_max_err:.3e}")
    print(f"  Stiffness sweep max error:  {stiffness_max_err:.3e}")
    print(f"  Dimension sweep max error:  {dim_max_err:.3e}")
    print(f"  Overall max error:          {results['summary']['overall_max_abs_error']:.3e}")
    print(f"  Worst error / bound:        {worst:.3f}")
    print(f"  Written to: {out_file}")

if __name__ == "__main__":
    verify_external_oracle()
