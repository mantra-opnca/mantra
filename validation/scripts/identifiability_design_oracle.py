#!/usr/bin/env python3
"""Independent oracle for the identifiability design screen (issue #61).

Shares no code with mantra: sensitivities of the closed-form curves are taken by complex-step
differentiation in the log chart (exact to machine precision, no finite-difference error), the
information matrices are assembled with numpy, eigenvalues come from numpy, null spaces from the
SVD of the *analytical rate map*, and principal angles from scipy. Writes
`validation/identifiability_design/reports/oracle.json`.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation/identifiability_design/reports"
OUT.mkdir(parents=True, exist_ok=True)
H = 1e-30  # complex step

D, CL, V, KA = 100.0, 4.0, 20.0, 1.2
SUBJECTS = 24


def oral(logp, t):
    cl, v, ka = np.exp(logp[0]), np.exp(logp[1]), np.exp(logp[2])
    k = cl / v
    return D * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def amount(logp, t):
    cl, v = np.exp(logp[0]), np.exp(logp[1])
    return D * np.exp(-(cl / v) * t)


def jacobian(f, logp, times):
    """d f(t) / d logp by complex step, one row per time."""
    rows = []
    for t in times:
        row = []
        for j in range(len(logp)):
            z = np.array(logp, dtype=complex)
            z[j] += 1j * H
            row.append(f(z, t).imag / H)
        rows.append(row)
    return np.array(rows)


def fim(f, logp, times, subjects, variance):
    """N sum_t w_t J_t J_t^T with w_t the scalar Fisher weight for a Gaussian with variance(mu)."""
    J = jacobian(f, logp, times)
    mu = np.array([f(np.array(logp, dtype=complex), t).real for t in times])
    g = np.zeros((len(logp), len(logp)))
    for row, m in zip(J, mu):
        v, dv = variance(m)
        # I = (1/V) dmu dmu^T + (1/2) (dV/dmu)^2 / V^2 dmu dmu^T
        weight = 1.0 / v + 0.5 * dv * dv / (v * v)
        g += subjects * weight * np.outer(row, row)
    return g


def spectrum(g):
    values, vectors = np.linalg.eigh(g)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


base = np.log([CL, V, KA])
additive = lambda sigma: (lambda m: (sigma**2, 0.0))
proportional = lambda sigma: (lambda m: ((sigma * m) ** 2, 2.0 * sigma**2 * m))

out = {}

# --- analytical full rank + design ablations ------------------------------------------------
designs = {
    "rich": [1.0, 2.0, 6.0, 12.0, 24.0],
    "sampling_2_6_12": [2.0, 6.0, 12.0],
    "late_only": [18.0, 24.0, 36.0, 48.0],
    "early_two": [0.25, 0.5],
    "single_time": [2.0],
}
out["oral_designs"] = {}
for name, times in designs.items():
    values, vectors = spectrum(fim(oral, base, times, SUBJECTS, additive(0.25)))
    out["oral_designs"][name] = {
        "times": times,
        "eigenvalues": values.tolist(),
        "weakest_vector": vectors[:, -1].tolist(),
        "rank_relative_1e-10": int(np.sum(values > 1e-10 * values[0])),
    }

# --- proportional error: the variance term -------------------------------------------------
g_with = fim(oral, base, designs["sampling_2_6_12"], SUBJECTS, proportional(0.2))
mean_only = np.zeros((3, 3))
J = jacobian(oral, base, designs["sampling_2_6_12"])
for row, t in zip(J, designs["sampling_2_6_12"]):
    mu = oral(base.astype(complex), t).real
    mean_only += SUBJECTS * np.outer(row, row) / (0.2 * mu) ** 2
out["proportional_error"] = {
    "eigenvalues_with_variance_term": spectrum(g_with)[0].tolist(),
    "eigenvalues_mean_term_only": spectrum(mean_only)[0].tolist(),
    "ratio_with_over_mean_only": (spectrum(g_with)[0] / spectrum(mean_only)[0]).tolist(),
    "closed_form_ratio": 1.0 + 2.0 * 0.2**2,
}

# --- exact continuous null: amount readout depends on CL/V only --------------------------
amount_times = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
g_amount = fim(amount, np.log([CL, V]), amount_times, 8, additive(2.0))
values, vectors = spectrum(g_amount)
out["amount_readout"] = {
    "times": amount_times,
    "eigenvalues": values.tolist(),
    "null_vector": vectors[:, -1].tolist(),
    "null_vector_closed_form": (np.array([1.0, 1.0]) / np.sqrt(2.0)).tolist(),
    "estimable_vector": vectors[:, 0].tolist(),
    "estimable_vector_closed_form": (np.array([1.0, -1.0]) / np.sqrt(2.0)).tolist(),
}
# the same IV bolus read as a concentration depends on V separately
conc = lambda logp, t: amount(logp, t) / np.exp(logp[1])
values_c, _ = spectrum(fim(conc, np.log([CL, V]), amount_times, 8, additive(2.0)))
out["concentration_readout_control"] = {"eigenvalues": values_c.tolist(),
                                       "rank_relative_1e-10": int(np.sum(values_c > 1e-10 * values_c[0]))}

# --- flip-flop partner (closed form) --------------------------------------------------------
k = CL / V
partner = np.array([CL, V * k / KA, k])  # (CL, V', Ka')
grid = np.linspace(0.05, 72.0, 400)
c_ref = np.array([oral(base.astype(complex), t).real for t in grid])
c_par = np.array([oral(np.log(partner).astype(complex), t).real for t in grid])
out["flip_flop"] = {
    "reference": [CL, V, KA],
    "partner": partner.tolist(),
    "partner_formula": "(CL, V k / Ka, k) with k = CL / V",
    "max_abs_curve_difference": float(np.max(np.abs(c_ref - c_par))),
    "peak_concentration": float(np.max(c_ref)),
    "partner_eigenvalues": spectrum(fim(oral, np.log(partner), designs["sampling_2_6_12"], SUBJECTS, additive(0.25)))[0].tolist(),
}

# --- special point Ka = CL / V: rank drop at exactly one point ---------------------------------
special = np.log([CL, V, CL / V])
values_s, _ = spectrum(fim(oral, special, designs["sampling_2_6_12"], SUBJECTS, additive(0.25)))
out["special_point"] = {"eigenvalues": values_s.tolist(), "smallest_over_largest": float(values_s[-1] / values_s[0])}

# --- #46 parent/metabolite: null space from the analytical rate map --------------------------
LABELS = ["KA", "CL_RENAL", "V_PARENT", "Q_TISSUE", "V_TISSUE", "CL_HEPATIC", "K_BILIARY",
          "K_GALLBLADDER", "K_EHC", "K_MET", "CL_MET", "V_MET"]
idx = {name: i for i, name in enumerate(LABELS)}
# every observable amount curve depends on the parameters only through these ten rate constants
RATES = {
    "KA": {"KA": 1},
    "k_el_p": {"CL_RENAL": 1, "V_PARENT": -1},
    "k_dist_p": {"Q_TISSUE": 1, "V_PARENT": -1},
    "k_redist_p": {"Q_TISSUE": 1, "V_TISSUE": -1},
    "k_hep": {"CL_HEPATIC": 1, "V_PARENT": -1},
    "K_BILIARY": {"K_BILIARY": 1},
    "K_GALLBLADDER": {"K_GALLBLADDER": 1},
    "K_EHC": {"K_EHC": 1},
    "K_MET": {"K_MET": 1},
    "k_el_m": {"CL_MET": 1, "V_MET": -1},
}
R = np.zeros((len(RATES), len(LABELS)))
for r, terms in enumerate(RATES.values()):
    for name, power in terms.items():
        R[r, idx[name]] = power
_, s, vt = np.linalg.svd(R)
rank = int(np.sum(s > 1e-12))
null_basis = vt[rank:]
out["parent_metabolite"] = {
    "labels": ["log_" + n for n in LABELS],
    "rate_map_rank": rank,
    "null_basis": null_basis.tolist(),
    "null_dimension": int(len(LABELS) - rank),
    "note": "Amount readouts depend on the parameters only through the ten rate constants in the "
            "rate map; its kernel is the exact null space of the fixed-effect information.",
}

# --- two-compartment oral: the absorption rate trades places with a disposition rate ----------
# C(t) = sum_i c_i exp(-lam_i t) with lam = (ka, alpha, beta). For each assignment of the three
# observed exponents to (ka', alpha', beta') the two remaining unknowns (V1', k21') are fixed by
# two of the three coefficients (they sum to zero), and k10', k12' follow from alpha' + beta' and
# alpha' beta'. A partner is feasible when every rate and volume is positive.
from scipy.optimize import fsolve  # noqa: E402

TC = dict(CL=4.0, V=20.0, Q=6.0, V2=30.0, KA=1.2)
TC_TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0]


def tc_exponents(cl, v, q, v2, ka):
    k10, k12, k21 = cl / v, q / v, q / v2
    s_, p_ = k10 + k12 + k21, k10 * k21
    d_ = np.sqrt(s_ * s_ - 4 * p_)
    return ka, (s_ + d_) / 2, (s_ - d_) / 2, k21


def tc_coefficients(ka, a, b, k21, v1):
    pref = D * ka / v1
    return np.array([pref * (k21 - ka) / ((a - ka) * (b - ka)),
                     pref * (k21 - a) / ((ka - a) * (b - a)),
                     pref * (k21 - b) / ((ka - b) * (a - b))])


def tc_curve(cl, v, q, v2, ka, t):
    ka_, a, b, k21 = tc_exponents(cl, v, q, v2, ka)
    c = tc_coefficients(ka_, a, b, k21, v)
    return sum(ci * np.exp(-li * t) for ci, li in zip(c, (ka_, a, b)))


ref_ka, ref_a, ref_b, ref_k21 = tc_exponents(*TC.values())
lam = np.array([ref_ka, ref_a, ref_b])
coef = tc_coefficients(ref_ka, ref_a, ref_b, ref_k21, TC["V"])
tc_grid = np.linspace(0.05, 96.0, 600)
tc_partners = []
for i in range(3):
    others = [j for j in range(3) if j != i]
    ka_p, a_p, b_p = lam[i], lam[others[0]], lam[others[1]]

    def residual(u, ka_p=ka_p, a_p=a_p, b_p=b_p, i=i, others=others):
        c = tc_coefficients(ka_p, a_p, b_p, u[1], u[0])
        return [c[0] - coef[i], c[1] - coef[others[0]]]

    (v1_p, k21_p), _, ier, _ = fsolve(residual, [TC["V"], ref_k21], full_output=True, xtol=1e-14)
    k10_p = a_p * b_p / k21_p
    k12_p = a_p + b_p - k10_p - k21_p
    feasible = bool(ier == 1 and min(v1_p, k21_p, k10_p, k12_p) > 0)
    entry = {"assignment": ["ka", "alpha", "beta"][i], "ka_prime": float(ka_p), "feasible": feasible,
             "V1": float(v1_p), "k21": float(k21_p), "k10": float(k10_p), "k12": float(k12_p)}
    if feasible:
        cl_p, q_p = k10_p * v1_p, k12_p * v1_p
        v2_p = q_p / k21_p
        entry.update({"natural": {"CL": float(cl_p), "V": float(v1_p), "Q1": float(q_p),
                                  "V2": float(v2_p), "Ka": float(ka_p)}})
        ref_curve = np.array([tc_curve(*TC.values(), t) for t in tc_grid])
        par_curve = np.array([tc_curve(cl_p, v1_p, q_p, v2_p, ka_p, t) for t in tc_grid])
        entry["max_abs_curve_difference"] = float(np.max(np.abs(ref_curve - par_curve)))
        entry["peak_concentration"] = float(np.max(ref_curve))
    tc_partners.append(entry)
out["two_compartment_flip_flop"] = {
    "reference": TC, "exponents": lam.tolist(), "partners": tc_partners,
    "note": "assignment 'ka' is the reference itself; the other feasible assignment is the separated "
            "alternative, and an assignment with a non-positive rate is outside the model's domain"}

(OUT / "oracle.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
print("wrote", OUT / "oracle.json")
