#!/usr/bin/env python3
"""Why MANTRA's and FeRx's n > 1 AGQ values differ at the same node count (issue #252). Usage: agq_factor_convention.py REPO_ROOT

A tensor Gauss-Hermite grid is not rotation-invariant. Both tools centre it at the conditional mode and scale it by a
factor A with A A' = H^-1, but not the same A:

  MANTRA   A = lower Cholesky factor of H^-1                        (mantra_model::quadrature; depends on the eta order)
  FeRx     A = L_H^-T, with L_H the lower Cholesky factor of H      (ferx-core agq.rs / importance_sampling.rs `Proposal`)

This script re-implements the grid in numpy with each factor, at MANTRA's conditional modes and the identical parameters, and
compares the totals with MANTRA's and FeRx's own reported errors against the independent oracle (reports/agq_audit.json). If the
convention explains the whole difference, numpy[chol(H^-1)] reproduces MANTRA and numpy[L_H^-T] reproduces FeRx. Both converge to the
oracle as n grows; neither is "more right" at finite n.

Writes validation/agq/reports/factor_convention.json.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

np.seterr(all="ignore")
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
sys.argv = ["agq_factor_convention", str(root)]
import run_ferx_fixed_point as R  # noqa: E402

R.root = root
src = (root / "validation/scripts/agq_audit.py").read_text()
helpers = {}
exec(compile(src[: src.index("import os\nimport time\nos.environ")], "agq_audit_helpers", "exec"), helpers)  # noqa: S102
make_q, subject_data = helpers["make_q"], helpers["subject_data"]
ferx = root / "validation/ferx"
audit = {(r["case"], r["point"]): r for r in json.loads((ferx / "reports/agq_audit.json").read_text())["results"]}


def agq_nll(q_fn, qdim, nodes, mode, factor):
    f1 = lambda x: float(q_fn(np.asarray(x)[None, :])[0])  # noqa: E731
    h = np.empty((qdim, qdim))
    s = 1e-3
    for a in range(qdim):
        for b in range(qdim):
            ea, eb = np.eye(qdim)[a] * s, np.eye(qdim)[b] * s
            h[a, b] = (f1(mode + ea + eb) - f1(mode + ea - eb) - f1(mode - ea + eb) + f1(mode - ea - eb)) / (4 * s * s)
    if factor == "mantra":
        a_matrix = np.linalg.cholesky(np.linalg.inv(h))
    else:
        a_matrix = np.linalg.inv(np.linalg.cholesky(h)).T
    z1, w1 = np.polynomial.hermite.hermgauss(nodes)
    grid = np.array(np.meshgrid(*([z1] * qdim), indexing="ij")).reshape(qdim, -1).T
    wts = np.prod(np.array(np.meshgrid(*([w1] * qdim), indexing="ij")).reshape(qdim, -1).T, axis=1)
    eta = mode[None, :] + math.sqrt(2.0) * grid @ a_matrix.T
    qv = q_fn(eta)
    logg = np.where(np.isfinite(qv), -qv, -np.inf) + np.sum(grid**2, axis=1) + np.log(wts)
    m = logg.max()
    # numpy's hermgauss weights sum to sqrt(pi) per dimension, so the constant is (q/2) ln 2 (not (q/2) ln 2 pi).
    return float(0.5 * np.linalg.slogdet(h)[1] - 0.5 * qdim * math.log(2) - (m + np.log(np.exp(logg - m).sum())))


CASES = {"one_cpt_iv_bolus": (2, (3, 5, 9)), "warfarin_laplace": (3, (3, 5, 9)), "mm_oral_ode": (2, (3, 5))}
POINTS = (("init", 1.0, 1.0), ("weak_data", 4.0, 10.0))
rows = []
for case_name, (qdim, node_list) in CASES.items():
    case = ferx / "cases" / case_name
    R.MAPPING = json.loads((case / "mapping.json").read_text())
    template = json.loads((case / "mantra/model.template.json").read_text())
    events = json.loads((case / "mantra/events.json").read_text())["records"]
    base = next(p for p in json.loads((case / "points.json").read_text()) if p["id"] == "init_mode")
    for label, factor, sfactor in POINTS:
        om = [base["ferx"]["omega"][i][i] * factor for i in range(qdim)]
        diag = [[om[i] if i == j else 0.0 for j in range(qdim)] for i in range(qdim)]
        point = json.loads(json.dumps(base))
        point["id"] = f"factor_{label}"
        point["mantra"]["covariance"] = diag
        point["ferx"]["omega"] = diag
        point["ferx"]["sigma"] = [base["ferx"]["sigma"][0] * sfactor]
        rname = next(k for k in point["mantra"]["parameters"] if k.endswith("_ERR"))
        point["mantra"]["parameters"][rname] = base["mantra"]["parameters"][rname] * sfactor
        with tempfile.TemporaryDirectory() as tmp:
            mt = R.run_mantra(case, template, point, tmp)
        th, sigma = point["ferx"]["theta"], point["ferx"]["sigma"][0]
        a = audit[(case_name, label)]
        for nodes in node_list:
            totals = {"mantra": 0.0, "ferx": 0.0}
            for m in mt["subjects"]:
                sid = str(m["subject"])
                amt, t0, ts, ys = subject_data(events, sid)
                q_fn = make_q(case_name, th, sigma, om, amt, t0, ts, ys)
                mode = np.array(m["mode"]["eta"])
                for key in totals:
                    totals[key] += agq_nll(q_fn, qdim, nodes, mode, key)
            numpy_mantra = totals["mantra"] - a["oracle_total"]
            numpy_ferx = totals["ferx"] - a["oracle_total"]
            mantra_error = a["mantra_agq"][str(nodes)]["total_error"]
            ferx_error = a["ferx_total_error"][f"agq_exact_hessian_n{nodes}"]
            rows.append({
                "case": case_name, "point": label, "q": qdim, "nodes_per_dimension": nodes,
                "mantra_reported_error": mantra_error, "numpy_chol_of_h_inverse_error": numpy_mantra,
                "ferx_reported_error": ferx_error, "numpy_inverse_transpose_of_chol_h_error": numpy_ferx,
                "abs_gap_mantra_vs_numpy": abs(mantra_error - numpy_mantra),
                "abs_gap_ferx_vs_numpy": abs(ferx_error - numpy_ferx),
                "abs_gap_mantra_vs_ferx": abs(mantra_error - ferx_error),
            })
            print(case_name, label, nodes, f"MANTRA {mantra_error:+.3e} vs numpy[chol(H^-1)] {numpy_mantra:+.3e} | FeRx {ferx_error:+.3e} vs numpy[L_H^-T] {numpy_ferx:+.3e}", flush=True)
out = root / "validation/agq/reports/factor_convention.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes((json.dumps({
    "claim": "the whole MANTRA-vs-FeRx difference at n > 1 is the grid orientation: A = chol(H^-1) (MANTRA) vs A = L_H^-T (FeRx), both with A A' = H^-1",
    "rows": rows,
}, indent=1) + "\n").encode())
print("wrote", out.relative_to(root))
