#!/usr/bin/env python3
"""Independent oracle for the design criteria (issue #49).

On the oral one-compartment model with combined error (`validation/design_information/fixtures`),
for a group of `N` identical subjects with `K` samples, this computes -- with no code shared with
mantra -- the first-order Fisher-Rao information `F(t)` and its derivative in each sample time
(`design_information_oracle.py`'s sympy jets), then each criterion's value and its derivative in time
by the forward matrix differential of the reduction (`dR = dF_II - dF_IN B^T - B dF_NI + B dF_NN B^T`
for the Schur complement, `B = F_IN F_NN^-1`) and of the base criterion (`d ln det R = tr(R^-1 dR)`,
`d tr(W R^-1) = -tr(R^-1 W R^-1 dR)`, `d c^T R^-1 c = -c^T R^-1 dR R^-1 c`), where mantra carries
the adjoint gradient `dPhi/dG` back through the reduction. The natural chart's Jacobian is derived
here too. Each criterion's optimum is found by scipy BFGS over a softmax parameterization of ordered
times (its own search).

Writes `validation/design_criteria/reports/oracle.json`.
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import minimize

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import design_information_oracle as info  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_criteria/reports"
OUT.mkdir(parents=True, exist_ok=True)
MODEL = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
SM = MODEL["scientific_model"]
VALUES = {p["id"]: p["value"] for p in SM["parameters"]}
SIG = {p["id"]: p["value"] for p in SM["parameters"] if p["role"] == "residual"}
OMEGA = SM["random_effects"][0]["covariance"]
ETAS = SM["random_effects"][0]["effects"]
N, T_MAX = 24, 24.0
BASELINE = [0.5, 2.0, 6.0, 12.0]
C, E, F_EXPR = info.oral_symbols()
POINT = [np.log(VALUES[k]) for k in ("CL", "V", "Ka")]
OPERATOR_LABELS = ["log_CL", "log_V", "log_Ka", "log_SIGMA_ADD", "log_SIGMA_PROP"] + [
    f"omega_log_cholesky_{a}_{b}" for a in range(3) for b in range(a + 1)]
FIXED = ["log_CL", "log_V", "log_Ka"]


def information(times, fast=False):
    rows = info.jets(C, E, F_EXPR, POINT, list(times), fast=fast)
    F, dF = info.subject_terms(rows, "combined_normal", SIG, OMEGA, False, "full")
    return N * F, [N * d for d in dF]


def natural_jacobian():
    """d natural / d operator coordinate: CL, V, Ka, SIGMA_ADD, SIGMA_PROP, omega cells."""
    d = len(OPERATOR_LABELS)
    J = np.zeros((d, d))
    for i, k in enumerate(["CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP"]):
        J[i, i] = VALUES[k]  # every one is on the log chart
    entries, derivs = info.log_cholesky(OMEGA)
    for col, dO in enumerate(derivs):
        for row, (a, b) in enumerate(entries):
            J[5 + row, 5 + col] = dO[a, b]
    labels = ["CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP"] + [f"omega[{ETAS[a]},{ETAS[b]}]" for a, b in entries]
    return labels, J


NATURAL_LABELS, J_NATURAL = natural_jacobian()


def criterion(spec, F, dFs):
    """(value, [dPhi/dt_k]) by forward differentials."""
    chart, treatment, interest, base = spec["chart"], spec["treatment"], spec["interest"], spec["base"]
    labels = OPERATOR_LABELS
    if chart == "natural":
        Ji = np.linalg.inv(J_NATURAL)
        F = Ji.T @ F @ Ji
        dFs = [Ji.T @ d @ Ji for d in dFs]
        labels = NATURAL_LABELS
    I = [labels.index(x) for x in interest] if interest else list(range(len(labels)))
    Nn = [i for i in range(len(labels)) if i not in I]
    blk = lambda M, r, c: M[np.ix_(r, c)]
    if treatment == "schur" and Nn:
        B = blk(F, I, Nn) @ np.linalg.inv(blk(F, Nn, Nn))
        R = blk(F, I, I) - B @ blk(F, Nn, I)
        dRs = [blk(d, I, I) - blk(d, I, Nn) @ B.T - B @ blk(d, Nn, I) + B @ blk(d, Nn, Nn) @ B.T for d in dFs]
    else:
        R = blk(F, I, I)
        dRs = [blk(d, I, I) for d in dFs]
    Ri = np.linalg.inv(R)
    if base == "d":
        sign, logdet = np.linalg.slogdet(R)
        return logdet, [float(np.trace(Ri @ d)) for d in dRs]
    if base == "a":
        W = np.array(spec["weight"])
        return -float(np.trace(W @ Ri)), [float(np.trace(Ri @ W @ Ri @ d)) for d in dRs]
    if base == "c":
        c = np.array(spec["contrast"])
        v = Ri @ c
        return -float(c @ v), [float(v @ d @ v) for d in dRs]
    raise ValueError(base)


def ordered(z):
    e = np.exp(np.append(z, 0.0) - np.max(np.append(z, 0.0)))
    p = e / e.sum()
    return np.cumsum(p[:-1]) * T_MAX


def optimum(spec, k=4, starts=10, seed=3):
    """BFGS over softmax-ordered times with the criterion's own time derivative chained through the
    softmax, from several keyed starts."""
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        z0 = rng.normal(0, 1.0, k) if s else np.zeros(k)

        def objective(z):
            u = np.append(z, 0.0)
            p = np.exp(u - u.max())
            p /= p.sum()
            times = np.cumsum(p[:-1]) * T_MAX
            F, dFs = information(times, fast=True)
            # A design whose information is not well conditioned is not evaluable (its inverse is
            # rounding): it is refused, never scored.
            eig = np.linalg.eigvalsh(0.5 * (F + F.T))
            if eig[0] <= 1e-10 * eig[-1]:
                return 1e6, np.zeros(k)
            try:
                value, gradient = criterion(spec, F, dFs)
            except np.linalg.LinAlgError:
                return 1e6, np.zeros(k)
            # dt_m / dz_j = T sum_{i <= m} p_i (delta_ij - p_j)
            dt = np.array([[T_MAX * sum(p[i] * ((i == j) - p[j]) for i in range(m + 1)) for j in range(k)]
                           for m in range(k)])
            return -value, -(np.array(gradient) @ dt)

        result = minimize(objective, z0, jac=True, method="BFGS", options={"gtol": 1e-11, "maxiter": 2000})
        if best is None or result.fun < best[0]:
            best = (result.fun, ordered(result.x).tolist())
    # Re-evaluate the optimum in 30-digit arithmetic.
    F, _ = information(best[1])
    return {"value": criterion(spec, F, [])[0], "times": best[1]}


def cases():
    W_fixed = np.eye(3)
    # The fixed-effect weight in the natural chart that is the operator chart's identity weight: a
    # weight on the inverse information transforms dually to a covariance, W_natural = J^-T W J^-1
    # (J diagonal on the fixed effects, with no block to the nuisance coordinates).
    J_fixed_inverse = np.linalg.inv(J_NATURAL[:3, :3])
    return {
        "d_full": {"chart": "operator", "treatment": "full", "interest": None, "base": "d"},
        "ds_fixed": {"chart": "operator", "treatment": "schur", "interest": FIXED, "base": "d"},
        "d_principal_fixed": {"chart": "operator", "treatment": "principal", "interest": FIXED, "base": "d"},
        "a_fixed": {"chart": "operator", "treatment": "schur", "interest": FIXED, "base": "a", "weight": W_fixed.tolist()},
        "c_log_cl": {"chart": "operator", "treatment": "schur", "interest": FIXED, "base": "c", "contrast": [1.0, 0.0, 0.0]},
        "d_full_natural": {"chart": "natural", "treatment": "full", "interest": None, "base": "d"},
        "a_fixed_natural_identity": {"chart": "natural", "treatment": "schur", "interest": ["CL", "V", "Ka"], "base": "a", "weight": W_fixed.tolist()},
        "a_fixed_natural_transformed": {"chart": "natural", "treatment": "schur", "interest": ["CL", "V", "Ka"], "base": "a",
                                         "weight": (J_fixed_inverse.T @ W_fixed @ J_fixed_inverse).tolist()},
        # A contrast is a covector on the inverse information: c^T G^-1 c is chart-free when c
        # transforms as a gradient does, c_natural = J^-T c. log CL + log Ka (the log of CL Ka)
        # untransformed in the natural chart is CL + Ka, a different estimand.
        "c_sum_operator": {"chart": "operator", "treatment": "schur", "interest": FIXED, "base": "c",
                           "contrast": [1.0, 0.0, 1.0]},
        "c_sum_natural_identity": {"chart": "natural", "treatment": "schur", "interest": ["CL", "V", "Ka"], "base": "c",
                                   "contrast": [1.0, 0.0, 1.0]},
        "c_sum_natural_transformed": {"chart": "natural", "treatment": "schur", "interest": ["CL", "V", "Ka"], "base": "c",
                                      "contrast": (J_fixed_inverse.T @ np.array([1.0, 0.0, 1.0])).tolist()},
    }


def auc_contrast(window=24.0):
    """The gradient of the typical AUC over [0, window] in the log fixed effects, closed form."""
    import sympy as sp

    c = sp.symbols("a b g")
    cl, v, ka = (sp.exp(x) for x in c)
    k = cl / v
    dose = sp.Float(100.0)
    auc = dose * ka / (v * (ka - k)) * ((1 - sp.exp(-k * window)) / k - (1 - sp.exp(-ka * window)) / ka)
    at = dict(zip(c, POINT))
    return float(auc.subs(at).evalf(30)), [float(sp.diff(auc, x).subs(at).evalf(30)) for x in c]


def main():
    F, dFs = information(BASELINE)
    out = {"n_subjects": N, "max_time": T_MAX, "baseline": BASELINE, "natural_labels": NATURAL_LABELS,
           "natural_jacobian_log_abs_det": float(np.linalg.slogdet(J_NATURAL)[1]), "cases": {}}
    auc, auc_gradient = auc_contrast()
    out["auc_0_24"] = {"value": auc, "gradient_log_fixed": auc_gradient}
    specs = cases()
    specs["c_auc"] = {"chart": "operator", "treatment": "schur", "interest": FIXED, "base": "c", "contrast": auc_gradient}
    # The AUC's gradient in the natural fixed effects, by the oracle's own chain rule.
    specs["c_auc_natural"] = {"chart": "natural", "treatment": "schur", "interest": ["CL", "V", "Ka"], "base": "c",
                              "contrast": (np.linalg.inv(J_NATURAL[:3, :3]).T @ np.array(auc_gradient)).tolist()}
    for name, spec in specs.items():
        value, gradient = criterion(spec, F, dFs)
        out["cases"][name] = {"spec": spec, "baseline_value": value, "baseline_gradient": gradient}
    for name in ["d_full", "ds_fixed", "a_fixed", "c_log_cl", "c_auc", "d_full_natural",
                 "a_fixed_natural_identity", "a_fixed_natural_transformed", "c_sum_operator",
                 "c_sum_natural_identity", "c_sum_natural_transformed", "c_auc_natural"]:
        out["cases"][name]["optimum"] = optimum(specs[name])
    # Two samples for eleven coordinates: the information has rank at most 2 * (...) < 11 per subject?
    F2, _ = information([2.0, 8.0])
    eig = np.linalg.eigvalsh(F2)
    out["two_samples"] = {"times": [2.0, 8.0], "eigenvalues": eig.tolist(),
                          "rank_at_1e-10": int(np.sum(eig > 1e-10 * eig.max()))}
    (OUT / "oracle.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print("wrote", OUT / "oracle.json")


if __name__ == "__main__":
    main()
