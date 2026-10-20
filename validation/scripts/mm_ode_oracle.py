#!/usr/bin/env python3
"""Independent ODE oracle for the Michaelis-Menten case (issue #23, Tier 3). Usage: mm_ode_oracle.py REPO_ROOT

mm_oral_ode has no analytical twin, so each tool's conditional negative log density Q_i is scored against
SciPy's DOP853 at rtol 1e-12 / atol 1e-14 on the same system (Depot amount, Central concentration):
    dDepot/dt = -KA Depot,   dCentral/dt = KA Depot / V - VMAX Central / (KM + Central),
    VMAX_i = TVVMAX exp(eta_VMAX), V_i = TVV exp(eta_V), KM and KA typical.
Q_i = sum_j [ln(2 pi v_j)/2 + (y_j - f_j)^2 / (2 v_j)] + eta' Omega^-1 eta / 2 + ln|Omega|/2 + q ln(2 pi)/2,
with v_j = (PROP_ERR f_j)^2. The oracle shares no code with either tool. Writes reports/mm_ode_oracle.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

root = Path(sys.argv[1])
ferx = root / "validation/ferx"
case = ferx / "cases/mm_oral_ode"
points = {p["id"]: p for p in json.loads((case / "points.json").read_text())}
events = json.loads((case / "mantra/events.json").read_text())["records"]
ROWS = {name: [json.loads(line) for line in (ferx / f"reports/{name}.rows.jsonl").read_text().splitlines()]
        for name in ("mm_oral_ode", "mm_oral_ode_default_solver")}


def subject_data(sid):
    dose = next(r for r in events if r["subject"] == sid and r["kind"] == "dose")
    obs = [(r["time"], r["value"]) for r in events if r["subject"] == sid and r["kind"] == "observation"]
    return dose["amount"], dose["time"], obs


def conc(amount, t0, times, vmax, km, v, ka):
    def rhs(_t, y):
        return [-ka * y[0], ka * y[0] / v - vmax * y[1] / (km + y[1])]
    sol = solve_ivp(rhs, (t0, max(times)), [amount + 0j, 0j], t_eval=times, method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success
    return sol.y[1]


def q_complex(pt, sid, eta):
    """Q at (possibly complex) eta; the real part is the oracle value, the imaginary part drives complex-step derivatives."""
    th = dict(zip(["TVVMAX", "TVKM", "TVV", "TVKA"], pt["ferx"]["theta"]))
    sigma = pt["ferx"]["sigma"][0]
    om = np.array(pt["ferx"]["omega"])
    amount, t0, obs = subject_data(sid)
    ts = [t for t, _ in obs]
    f = conc(amount, t0, ts, th["TVVMAX"] * np.exp(eta[0]), th["TVKM"], th["TVV"] * np.exp(eta[1]), th["TVKA"])
    v = (sigma * f) ** 2
    y = np.array([y for _, y in obs])
    data = np.sum(0.5 * np.log(2 * math.pi * v) + (y - f) ** 2 / (2 * v))
    e = np.array(eta)
    prior = 0.5 * e @ np.linalg.solve(om, e) + 0.5 * math.log(np.linalg.det(om)) + 0.5 * len(e) * math.log(2 * math.pi)
    return data + prior


def q_oracle(pt, sid, eta):
    return float(np.real(q_complex(pt, sid, eta)))


out = []
for arm_case, rows in ROWS.items():
    for pid in ("init_eta0", "init_mode", "perturbed_eta0", "perturbed_mode"):
        pt = points[pid]
        subjects = sorted({r["subject"] for r in rows if r["point"] == pid and r["quantity"] == "q_at_eta"}, key=int)
        for sid in subjects:
            if pt["eta"] == "zero":
                eta = [0.0, 0.0]
            else:
                eta = [next(r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["quantity"] == "mode_eta"
                            and r["tool"] == "mantra" and r["index"] == i) for i in range(2)]
            qo = q_oracle(pt, sid, eta)
            q = {t: next(r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["quantity"] == "q_at_eta" and r["tool"] == t)
                 for t in ("mantra", "ferx")}
            # Oracle score and Hessian: 4th-order central differences of the oracle's own Q (noise ~1e-12).
            h = 1e-3

            def qe(d0, d1, pt=pt, sid=sid, eta=eta):
                return q_oracle(pt, sid, [eta[0] + d0, eta[1] + d1])
            w1 = {-2: 1 / 12, -1: -8 / 12, 1: 8 / 12, 2: -1 / 12}
            score_o = [float(np.imag(q_complex(pt, sid, [eta[b] + (1e-30j if b == a else 0.0) for b in range(2)])) / 1e-30) for a in range(2)]
            hess_o = [[sum(wi * wj * qe(*(i * h if b == 0 else j * h for b in range(2))) for i, wi in w1.items() for j, wj in w1.items()) / (h * h)
                       if a != c else (-qe(*(2 * h * (b == a) for b in range(2))) + 16 * qe(*(h * (b == a) for b in range(2))) - 30 * qo
                                       + 16 * qe(*(-h * (b == a) for b in range(2))) - qe(*(-2 * h * (b == a) for b in range(2)))) / (12 * h * h)
                       for c in range(2)] for a in range(2)]
            tool_rows = {t: {"score": {r["index"]: r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["tool"] == t and r["quantity"] == "score"},
                             "hessian": {tuple(r["index"]): r["value"] for r in rows if r["point"] == pid and r["subject"] == sid and r["tool"] == t and r["quantity"] == "hessian"}}
                         for t in ("mantra", "ferx")}
            drv = None if pt["eta"] == "zero" else {t: {"score": max(abs(tool_rows[t]["score"][a] - score_o[a]) / max(1.0, abs(score_o[a])) for a in range(2)),
                       "hessian": max(abs(tool_rows[t]["hessian"][(a, c)] - hess_o[a][c]) / max(1.0, abs(hess_o[a][c])) for a in range(2) for c in range(2))}
                   for t in ("mantra", "ferx")}
            out.append({"derivatives": drv, "case": arm_case, "point": pid, "subject": sid, "eta": eta, "q_oracle": qo, "q_mantra": q["mantra"], "q_ferx": q["ferx"],
                        "rel_mantra": abs(q["mantra"] - qo) / max(1.0, abs(qo)), "rel_ferx": abs(q["ferx"] - qo) / max(1.0, abs(qo))})

# Solver arms: MANTRA's four selectable steppers (one applied at every derivative order) at a fixed eta = 0.
import os
import subprocess
import tempfile
sys.argv = [sys.argv[0], str(root)]
bin_path = root / "target/release/examples/ferx_fixed_point"
arms = []
for method in ("bdf", "tsit45", "esdirk34", "rodas4"):
    for pid in ("init_eta0", "perturbed_eta0"):
        pt = points[pid]
        model = json.loads((case / "mantra/model.template.json").read_text())
        names = dict(zip(["TVVMAX", "TVKM", "TVV", "TVKA"], pt["ferx"]["theta"]))
        for prm in model["scientific_model"]["parameters"]:
            if prm["id"] in pt["mantra"]["parameters"]:
                prm["value"] = pt["mantra"]["parameters"][prm["id"]]
        model["scientific_model"]["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "m.json"
            mp.write_bytes(json.dumps(model).encode())
            import time
            t0 = time.time()
            res = json.loads(subprocess.run([str(bin_path), str(mp), str(case / "mantra/events.json"), "zero"], capture_output=True,
                                            text=True, check=True, env={**os.environ, "MANTRA_ODE_SOLVER": method}).stdout)
            secs = time.time() - t0
        worst = max(abs(m["q"] - q_oracle(pt, str(m["subject"]), [0.0, 0.0])) / max(1.0, abs(q_oracle(pt, str(m["subject"]), [0.0, 0.0])))
                    for m in res["subjects"])
        arms.append({"method": method, "point": pid, "max_relative_error_of_q": worst, "wall_seconds": round(secs, 2)})
summary = {c: {pid: {t: max(o[f"rel_{t}"] for o in out if o["point"] == pid and o["case"] == c) for t in ("mantra", "ferx")}
               for pid in ("init_eta0", "init_mode", "perturbed_eta0", "perturbed_mode")} for c in ROWS}
deriv_summary = {c: {t: {k: max(o["derivatives"][t][k] for o in out if o["case"] == c and o["derivatives"]) for k in ("score", "hessian")} for t in ("mantra", "ferx")}
                 for c in ROWS}
(ferx / "reports/mm_ode_oracle.json").write_bytes((json.dumps({"oracle": "scipy DOP853 rtol=1e-12 atol=1e-14",
                                                              "max_relative_error_of_q": summary, "max_relative_error_of_derivatives_at_mode_points": deriv_summary, "mantra_solver_arms": arms, "subjects": out}, indent=1) + "\n").encode())
print(json.dumps(summary, indent=1))
print(json.dumps(deriv_summary, indent=1))
for a in arms:
    print(a)
