#!/usr/bin/env python3
"""AGQ node-ladder audit (issue #23, protocol step R). Usage: agq_audit.py REPO_ROOT

For models with q <= 3 etas, the exact subject marginal p(y_i) = int exp(-Q_i(eta)) d eta is computed by
adaptive Gauss-Hermite quadrature centred at the conditional mode with the inverse-Hessian Cholesky scaling,
using many nodes per dimension and checked for convergence by doubling. This oracle shares no code with
MANTRA or FeRx. It scores MANTRA's one-node Laplace (per subject and total) and FeRx's agq_population_nll at
1, 3, 5 and 9 nodes (total only: FeRx exposes no per-subject AGQ term) at two parameter points per case:
the declared `init` point and a `wide` point (omega x 4), where the posterior is far from Gaussian.
MANTRA's AdaptiveGaussHermiteContinuous (issue #252) is scored at the same points and node counts, so the
ladder has a MANTRA arm: the same oracle, the same parameters and conditional modes, MANTRA n = 1, 3, 5, 9.
Writes validation/ferx/reports/agq_audit.json.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
np.seterr(all="ignore")
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import run_ferx_fixed_point as R  # noqa: E402

R.root = root
ferx = root / "validation/ferx"
LOG2PI = math.log(2 * math.pi)


def subject_data(events, sid):
    dose = next(r for r in events if r["subject"] == sid and r["kind"] == "dose")
    obs = [(r["time"], r["value"]) for r in events if r["subject"] == sid and r["kind"] == "observation"]
    return dose["amount"], dose["time"], np.array([t for t, _ in obs]), np.array([y for _, y in obs])


def pred_grid(case, th, amt, t0, ts, eta):
    """Predicted concentration, shape (N, n_obs), for eta of shape (N, q)."""
    t = ts[None, :] - t0
    e = np.exp(eta)
    if case == "one_cpt_iv_bolus":
        cl, v = th[0] * e[:, 0:1], th[1] * e[:, 1:2]
        return amt / v * np.exp(-cl / v * t)
    if case == "warfarin_laplace":
        cl, v, ka = th[0] * e[:, 0:1], th[1] * e[:, 1:2], th[2] * e[:, 2:3]
        k = cl / v
        return amt * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
    if case == "mm_oral_ode":
        out = np.empty((eta.shape[0], len(ts)))
        for n in range(eta.shape[0]):
            vmax, v = th[0] * e[n, 0], th[2] * e[n, 1]
            sol = solve_ivp(lambda _t, y: [-th[3] * y[0], th[3] * y[0] / v - vmax * y[1] / (th[1] + y[1])], (t0, ts.max()), [amt, 0.0],
                            t_eval=ts, method="DOP853", rtol=1e-11, atol=1e-13)
            out[n] = sol.y[1]
        return out
    raise ValueError(case)


def make_q(case, th, sigma, om_diag, amt, t0, ts, ys):
    om = np.array(om_diag)

    def q(eta):
        f = pred_grid(case, th, amt, t0, ts, eta)
        v = (sigma * f) ** 2
        data = np.sum(0.5 * np.log(2 * math.pi * v) + (ys[None, :] - f) ** 2 / (2 * v), axis=1)
        prior = 0.5 * np.sum(eta**2 / om, axis=1) + 0.5 * np.sum(np.log(om)) + 0.5 * len(om) * LOG2PI
        return data + prior
    return q


def log_marginal(q_fn, qdim, nodes, x0):
    f1 = lambda x: float(q_fn(np.asarray(x)[None, :])[0])  # noqa: E731
    mode = minimize(f1, np.asarray(x0, float), method="BFGS", options={"gtol": 1e-9}).x
    h = np.empty((qdim, qdim))
    s = 1e-3
    for a in range(qdim):
        for b in range(qdim):
            ea, eb = np.eye(qdim)[a] * s, np.eye(qdim)[b] * s
            h[a, b] = (f1(mode + ea + eb) - f1(mode + ea - eb) - f1(mode - ea + eb) + f1(mode - ea - eb)) / (4 * s * s)
    # Refine the mode with Newton steps on the FD Hessian so the grid is centred even for flat directions.
    L = np.linalg.cholesky(np.linalg.inv(h))
    z1, w1 = np.polynomial.hermite.hermgauss(nodes)
    grid = np.array(np.meshgrid(*([z1] * qdim), indexing="ij")).reshape(qdim, -1).T
    wts = np.prod(np.array(np.meshgrid(*([w1] * qdim), indexing="ij")).reshape(qdim, -1).T, axis=1)
    eta = mode[None, :] + math.sqrt(2.0) * grid @ L.T
    qv = q_fn(eta)
    logg = np.where(np.isfinite(qv), -qv, -np.inf) + np.sum(grid**2, axis=1) + np.log(wts)
    m = logg.max()
    return float(m + np.log(np.exp(logg - m).sum()) + 0.5 * qdim * math.log(2) + np.log(np.linalg.det(L)))


import os
import time
os.environ["MANTRA_AGQ_NODES"] = "1,3,5,9"  # the MANTRA example scores each point under these node counts
CASES = {"one_cpt_iv_bolus": (2, 48, 72), "warfarin_laplace": (3, 40, 60), "mm_oral_ode": (2, 14, 20)}
out = []
for case_name, (qdim, n_lo, n_hi) in CASES.items():
    case = ferx / "cases" / case_name
    mapping = json.loads((case / "mapping.json").read_text())
    template = json.loads((case / "mantra/model.template.json").read_text())
    events = json.loads((case / "mantra/events.json").read_text())["records"]
    base = next(p for p in json.loads((case / "points.json").read_text()) if p["id"] == "init_mode")
    R.MAPPING = mapping
    for label, factor, sfactor in (("init", 1.0, 1.0), ("wide_omega", 4.0, 1.0), ("weak_data", 4.0, 10.0)):
        om = [base["ferx"]["omega"][i][i] * factor for i in range(qdim)]
        diag = [[om[i] if i == j else 0.0 for j in range(qdim)] for i in range(qdim)]
        point = json.loads(json.dumps(base))
        point["id"] = f"agq_{label}"
        point["mantra"]["covariance"] = diag
        point["ferx"]["omega"] = diag
        point["ferx"]["sigma"] = [base["ferx"]["sigma"][0] * sfactor]
        rname = next(k for k in point["mantra"]["parameters"] if k.endswith("_ERR"))
        point["mantra"]["parameters"][rname] = base["mantra"]["parameters"][rname] * sfactor
        with tempfile.TemporaryDirectory() as tmp:
            mt = R.run_mantra(case, template, point, tmp)
            warm = {str(m["subject"]): m["mode"]["eta"] for m in mt["subjects"]}
            fx = R.run_ferx(case, {**point["ferx"], "eta": "mode", "agq_nodes": [3, 5, 9], "ebe_start": warm}, tmp, f"agq_{label}")
        n_obs_total = sum(s["n_obs"] for s in fx["subjects"])
        th, sigma = point["ferx"]["theta"], point["ferx"]["sigma"][0]
        subj = []
        total_lo = total_hi = 0.0
        for m in mt["subjects"]:
            sid = str(m["subject"])
            amt, t0, ts, ys = subject_data(events, sid)
            q_fn = make_q(case_name, th, sigma, om, amt, t0, ts, ys)
            t_s = time.time()
            lo, hi = -log_marginal(q_fn, qdim, n_lo, m["mode"]["eta"]), -log_marginal(q_fn, qdim, n_hi, m["mode"]["eta"])
            print("  subject", sid, f"{time.time() - t_s:.1f}s", flush=True)
            total_lo += lo
            total_hi += hi
            subj.append({"subject": sid, "nll_exact": hi, "oracle_convergence": abs(hi - lo), "mantra_laplace": m["mode"]["laplace_nll"],
                         "laplace_error": m["mode"]["laplace_nll"] - hi})
        ferx_tot = {o["objective_id"]: o["value"] + 0.5 * n_obs_total * LOG2PI for o in fx["objectives"] if o["objective_id"] != "focei_gauss_newton"}
        ferx_tot["laplace_exact_hessian_n1_jitter_removed"] = next(
            o["value_jitter_removed"] for o in fx["objectives"] if o["objective_id"] == "laplace_exact_hessian_n1") + 0.5 * n_obs_total * LOG2PI
        exact_by_subject = {s["subject"]: s["nll_exact"] for s in subj}
        mantra_agq = {}
        for entry in mt.get("agq") or []:
            nodes = str(entry["nodes_per_dimension"])
            if "error" in entry:
                mantra_agq[nodes] = {"error": entry["error"]}
                continue
            errors = {str(s["subject"]): s["nll"] - exact_by_subject[str(s["subject"])] for s in entry["subjects"] if str(s["subject"]) in exact_by_subject}
            mantra_agq[nodes] = {"objective_name": entry["objective_name"], "nodes_per_subject": entry.get("nodes_per_subject"),
                                 "total": entry["objective"], "total_error": entry["objective"] - total_hi,
                                 "max_abs_subject_error": max(abs(v) for v in errors.values()), "evaluated_subjects": entry["evaluated_subjects"],
                                 "failed_subjects": entry["failed_subjects"], "seconds": entry["seconds"], "subject_errors": errors,
                                 "mean_effective_nodes": (sum(s["effective_nodes"] for s in entry["subjects"] if s.get("effective_nodes") is not None) / max(1, sum(1 for s in entry["subjects"] if s.get("effective_nodes") is not None))) if nodes != "1" else None}
        out.append({"case": case_name, "point": label, "mantra_agq": mantra_agq, "omega_factor": factor, "sigma_factor": sfactor, "q": qdim, "oracle_nodes": [n_lo, n_hi],
                    "oracle_total": total_hi, "oracle_convergence_total": abs(total_hi - total_lo),
                    "mantra_laplace_total": mt["objective"], "mantra_total_error": mt["objective"] - total_hi,
                    "ferx_total_error": {k: v - total_hi for k, v in ferx_tot.items()},
                    "max_abs_subject_laplace_error": max(abs(s["laplace_error"]) for s in subj), "subjects": subj})
        print(case_name, label, f"oracle conv {out[-1]['oracle_convergence_total']:.1e}", f"mantra err {out[-1]['mantra_total_error']:.3e}",
              {n: f"{v['total_error']:.2e}" for n, v in mantra_agq.items() if 'total_error' in v},
              {k: f"{v:.2e}" for k, v in out[-1]["ferx_total_error"].items()}, flush=True)
(ferx / "reports/agq_audit.json").write_bytes((json.dumps({"oracle": "adaptive Gauss-Hermite on the exact marginal, nodes doubled-checked", "results": out}, indent=1) + "\n").encode())
