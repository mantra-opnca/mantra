#!/usr/bin/env python3
"""Issue #251: how far does solver error move the conditional mode, and which tolerance/stepper policy closes it?

Usage: generic_ode_mode_accuracy.py REPO_ROOT [--points init,perturbed] [--arms name=METHOD:RTOL:ATOL,...]

`mm_oral_ode` (FeRx Michaelis-Menten oral ODE, 21 subjects, 2 etas) has no analytical twin, so each policy is scored
against SciPy DOP853 at rtol 1e-12 / atol 1e-14 (shares no code with MANTRA). For each policy MANTRA finds the conditional
mode of every subject (`ferx_fixed_point ... mode`, one stepper at every derivative order) and the oracle then
- finds the *true* mode by Newton from MANTRA's mode, using the oracle's own complex-step score and central-difference Hessian;
- reports the distance of MANTRA's mode from it, the true score at MANTRA's mode (what makes a reported mode "converged"
  but wrong), the error of Q at MANTRA's mode against the oracle's Q at the same eta, and the log-determinant error.
Q is the conditional negative log density of mm_ode_oracle.py (data + eta prior + log|Omega| + constants).
Writes validation/generic_ode_stepper_default/reports/mode_accuracy.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

OUT = "validation/generic_ode_stepper_default"
DEFAULT_ARMS = ["shipped_default=default:1e-8:1e-10", "bdf_default=bdf:1e-8:1e-10", "bdf_atol_1e-14=bdf:1e-8:1e-14", "bdf_rtol_1e-10=bdf:1e-10:1e-12",
                "bdf_rtol_1e-10_atol_1e-14=bdf:1e-10:1e-14", "tsit45_default=tsit45:1e-8:1e-10", "tsit45_atol_1e-14=tsit45:1e-8:1e-14",
                "bdf+tsit45_value=bdf:1e-8:1e-10:value_only=tsit45", "bdf+tsit45_first=bdf:1e-8:1e-10:first_order=tsit45",
                "bdf+tsit45_second=bdf:1e-8:1e-10:second_order=tsit45", "bdf+tsit45_higher=bdf:1e-8:1e-10:higher_order=tsit45",
                "bdf+tsit45_value_second=bdf:1e-8:1e-10:value_only=tsit45:second_order=tsit45"]


class Case:
    def __init__(self, root):
        self.dir = root / "validation/ferx/cases/mm_oral_ode"
        self.points = {p["id"]: p for p in json.loads((self.dir / "points.json").read_text())}
        self.events = json.loads((self.dir / "mantra/events.json").read_text())["records"]

    def subject(self, sid):
        dose = next(r for r in self.events if r["subject"] == sid and r["kind"] == "dose")
        obs = [(r["time"], r["value"]) for r in self.events if r["subject"] == sid and r["kind"] == "observation"]
        return dose["amount"], dose["time"], obs


def q_complex(case, pt, sid, eta):
    """Oracle Q at a possibly complex eta (the imaginary part drives complex-step derivatives)."""
    th = dict(zip(["TVVMAX", "TVKM", "TVV", "TVKA"], pt["ferx"]["theta"]))
    sigma, om = pt["ferx"]["sigma"][0], np.array(pt["ferx"]["omega"])
    amount, t0, obs = case.subject(sid)
    times = [t for t, _ in obs]
    vmax, v, km, ka = th["TVVMAX"] * np.exp(eta[0]), th["TVV"] * np.exp(eta[1]), th["TVKM"], th["TVKA"]
    sol = solve_ivp(lambda _t, y: [-ka * y[0], ka * y[0] / v - vmax * y[1] / (km + y[1])], (t0, max(times)), [amount + 0j, 0j],
                    t_eval=times, method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success
    f = sol.y[1]
    var = (sigma * f) ** 2
    y = np.array([y for _, y in obs])
    data = np.sum(0.5 * np.log(2 * math.pi * var) + (y - f) ** 2 / (2 * var))
    e = np.array(eta)
    prior = 0.5 * e @ np.linalg.solve(om, e) + 0.5 * math.log(np.linalg.det(om)) + 0.5 * len(e) * math.log(2 * math.pi)
    return data + prior


def oracle_q(case, pt, sid, eta):
    return float(np.real(q_complex(case, pt, sid, list(eta))))


def oracle_score(case, pt, sid, eta):
    return np.array([float(np.imag(q_complex(case, pt, sid, [eta[b] + (1e-30j if b == a else 0.0) for b in range(2)])) / 1e-30)
                     for a in range(2)])


def oracle_hessian(case, pt, sid, eta, h=1e-4):
    rows = []
    for a in range(2):
        up, dn = list(eta), list(eta)
        up[a] += h
        dn[a] -= h
        rows.append((oracle_score(case, pt, sid, up) - oracle_score(case, pt, sid, dn)) / (2 * h))
    hess = np.array(rows)
    return 0.5 * (hess + hess.T)


def true_mode(case, pt, sid, start):
    eta = np.array(start, float)
    for _ in range(12):
        g, hess = oracle_score(case, pt, sid, eta), oracle_hessian(case, pt, sid, eta)
        step = np.linalg.solve(hess, g)
        eta = eta - step
        if np.max(np.abs(step)) < 1e-11:
            break
    return eta, oracle_hessian(case, pt, sid, eta)


def run_mantra(root, case, pt, arm_spec, tmp):
    method, rtol, atol, *per_order = arm_spec.split(":")
    model = json.loads((case.dir / "mantra/model.template.json").read_text())
    for prm in model["scientific_model"]["parameters"]:
        if prm["id"] in pt["mantra"]["parameters"]:
            prm["value"] = pt["mantra"]["parameters"][prm["id"]]
    model["scientific_model"]["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
    mp = Path(tmp) / "m.json"
    mp.write_bytes(json.dumps(model).encode())
    env = {**os.environ, "MANTRA_ODE_RTOL": rtol, "MANTRA_ODE_ATOL": atol}
    if method != "default":  # `default` leaves the policy untouched: whatever the code now ships per order
        env["MANTRA_ODE_SOLVER"] = method
    # Optional trailing `order=method` overrides, e.g. bdf:1e-8:1e-10:value_only=tsit45:second_order=tsit45.
    for override in per_order:
        order, name = override.split("=")
        env[f"MANTRA_ODE_SOLVER_{order.upper()}"] = name
    out = subprocess.run([str(root / "target/release/examples/ferx_fixed_point"), str(mp), str(case.dir / "mantra/events.json"), "mode"],
                         capture_output=True, text=True, check=True, env=env)
    return {str(s["subject"]): s for s in json.loads(out.stdout)["subjects"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--points", default="init_eta0,perturbed_eta0")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    case = Case(root)
    arms = dict(a.split("=", 1) for a in args.arms.split(","))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for pid in args.points.split(","):
            pt = case.points[pid]
            results = {name: run_mantra(root, case, pt, spec, tmp) for name, spec in arms.items()}
            subjects = sorted(next(iter(results.values())), key=int)
            for sid in subjects:
                # One oracle mode per subject, started from the tightest arm's mode.
                start = results["tsit45_atol_1e-14"][sid]["mode"]["eta"]
                eta_star, hess_star = true_mode(case, pt, sid, start)
                q_star = oracle_q(case, pt, sid, eta_star)
                logdet_star = float(np.linalg.slogdet(hess_star)[1])
                for name in arms:
                    m = results[name][sid]["mode"]
                    eta = np.array(m["eta"])
                    q_here = oracle_q(case, pt, sid, eta)
                    rows.append({
                        "point": pid, "subject": sid, "arm": name, "converged": m["converged"],
                        "mode_distance": float(np.max(np.abs(eta - eta_star))),
                        "true_score_at_mode": float(np.max(np.abs(oracle_score(case, pt, sid, eta)))),
                        "q_error_at_mode": abs(m["q"] - q_here) / max(1.0, abs(q_here)),
                        "q_excess_over_true_mode": q_here - q_star,
                        "logdet_error": abs(m["log_det_hessian"] - logdet_star),
                    })
            print(pid, "done", flush=True)
    out = root / OUT / "reports/mode_accuracy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps({"oracle": "scipy DOP853 rtol=1e-12 atol=1e-14; true mode by Newton on the oracle's score/Hessian",
                               "arms": arms, "rows": rows}, indent=1) + "\n").encode())
    for name in arms:
        sub = [r for r in rows if r["arm"] == name]
        print(f"{name:28} conv {sum(r['converged'] for r in sub)}/{len(sub)}  "
              + "  ".join(f"{k}={max(r[k] for r in sub):.1e}" for k in ("mode_distance", "true_score_at_mode", "q_error_at_mode", "logdet_error")))


if __name__ == "__main__":
    sys.exit(main())
