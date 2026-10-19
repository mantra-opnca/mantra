#!/usr/bin/env python3
"""Does FeRx's simulator reproduce its own (and MANTRA's) ODE predictions? (issue #23) Usage: ferx_simulate_ode_check.py REPO_ROOT

The calibration study generates data with FeRx's `simulate_with_seed`. For the Michaelis-Menten ODE case this script checks the
simulated curve itself: `ferx_simulate` is run at the case's typical parameters with Omega ~ 0 and sigma ~ 0 (so each value is the
model prediction), at four values of the model file's ODE tolerance, and compared row by row with an independent SciPy DOP853
solution (rtol 1e-12, atol 1e-14) of the same system and with MANTRA's own noiseless prediction (`mantra simulate
--no-random-effects --no-residual-noise`, tsit45). Writes reports/ferx_simulate_ode_check.json.
"""
import copy
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
sys.argv = [sys.argv[0], str(root)]
import run_ferx_calibration as rc  # noqa: E402

sc = rc.Scenario("mm_oral_ode", rc.SCENARIOS["mm_oral_ode"])
vmax, km, v, ka = sc.truth["ferx"]["theta"]
rows = [r for r in sc.events["records"]]


def scipy_prediction(sid, times):
    dose = next(r for r in rows if r["subject"] == sid and r["kind"] == "dose")
    sol = solve_ivp(lambda _t, y: [-ka * y[0], ka * y[0] / v - vmax * y[1] / (km + y[1])], (dose["time"], max(times)), [dose["amount"], 0.0],
                    t_eval=times, method="DOP853", rtol=1e-12, atol=1e-14)
    return dict(zip(times, sol.y[1]))


oracle = {}
for sid in sorted({r["subject"] for r in rows}):
    times = sorted({r["time"] for r in rows if r["subject"] == sid and r["kind"] in ("observation", "censored_observation")})
    for t, y in scipy_prediction(sid, times).items():
        oracle[(sid, round(float(t), 6))] = y

tmp = Path(tempfile.mkdtemp(prefix="ferx_sim_check_"))
truth = copy.deepcopy(sc.ferx_point(sc.truth))
q = len(truth["omega"])
truth["omega"] = [[1e-12 if i == j else 0.0 for j in range(q)] for i in range(q)]
truth["sigma"] = [1e-9]
(tmp / "truth.json").write_bytes(json.dumps(truth).encode())
text = (sc.case / "ferx/model.ferx").read_text()


def relative(values):
    rel = [(abs(values[k] - oracle[k]) / abs(oracle[k]), k) for k in oracle if k in values]
    rel.sort(reverse=True)
    by_time = {}
    for r, (sid, t) in rel:
        by_time.setdefault(t, []).append(r)
    return {"n": len(rel), "max": rel[0][0], "worst_row": {"subject": rel[0][1][0], "time": rel[0][1][1]}, "median": float(np.median([r for r, _ in rel])),
            "max_by_time": {str(t): max(v) for t, v in sorted(by_time.items())}}


out = {"schema": "mantra.ferx-simulate-ode-check/v1", "oracle": "SciPy DOP853 rtol 1e-12 atol 1e-14 on the same system", "ferx_by_tolerance": [], "mantra": None}
for rt, at in (("1e-4", "1e-6"), ("1e-8", "1e-10"), ("1e-11", "1e-13"), ("1e-13", "1e-15")):
    m = re.sub(r"ode_abstol\s*=\s*\S+", f"ode_abstol = {at}", re.sub(r"ode_reltol\s*=\s*\S+", f"ode_reltol = {rt}", text))
    (tmp / "m.ferx").write_bytes(m.encode())
    res = subprocess.run([str(rc.FERX_SIM), str(tmp / "m.ferx"), str(sc.case / "ferx/data.csv"), str(tmp / "truth.json"), "1", "7"], capture_output=True, text=True)
    doc = json.loads(res.stdout[res.stdout.find("{"):])
    values = {(str(x["id"]), round(float(x["time"]), 6)): x["value"] for x in doc["replicates"][0]["rows"]}
    out["ferx_by_tolerance"].append({"ode_reltol": rt, "ode_abstol": at, **relative(values)})
model = sc.mantra_model(sc.truth, tmp, "t")
res = subprocess.run([str(rc.MANTRA), "simulate", str(model), str(sc.case / "mantra/events.json"), "--no-random-effects", "--no-residual-noise",
                      "--generic-ode-solver-value-only", sc.ode_solver, "--output", str(tmp / "s.json")], capture_output=True, text=True)
values = {(str(x["subject"]), round(float(x["time"]), 6)): x["prediction"] for x in json.loads((tmp / "s.json").read_text()) if x.get("prediction") is not None}
out["mantra"] = {"solver": sc.ode_solver, **relative(values)}
(root / "validation/ferx/reports/ferx_simulate_ode_check.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
for r in out["ferx_by_tolerance"]:
    print(f"FeRx simulate ode_reltol {r['ode_reltol']:>6}: max relative error vs oracle {r['max']:.2e} at subject {r['worst_row']['subject']} t={r['worst_row']['time']}, median {r['median']:.1e}")
print(f"MANTRA {sc.ode_solver}: max relative error {out['mantra']['max']:.2e}, median {out['mantra']['median']:.1e}")
