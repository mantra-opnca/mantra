#!/usr/bin/env python3
"""Issue #251: accuracy and cost of every generic_ode stepper at every derivative order.

Usage: generic_ode_stepper_grid.py REPO_ROOT [--cases a,b] [--arms method:rtol,...] [--subjects N]

Each case is a generic_ode model whose conditional prediction has an independent oracle: SciPy DOP853 at
rtol 1e-12 / atol 1e-14, the prediction itself, the gradient by complex-step differentiation and the Hessian by
a 4th-order central difference of the complex-step gradient, all in MANTRA's joint [fixed_log; eta] coordinate
(positive parameters on the log chart). The oracle shares no code with MANTRA. MANTRA's side is the
`generic_ode_stepper_grid` example, one process per (case, arm) under a timeout so a runaway stepper is a
recorded failure, not a hung harness.

Writes validation/generic_ode_stepper_default/reports/stepper_grid.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

OUT = "validation/generic_ode_stepper_default"
ARM_TIMEOUT_SECONDS = 240
DEFAULT_ARMS = ([f"{m}:{r}" for m in ("bdf", "tsit45") for r in ("1e-6", "1e-8", "1e-10", "1e-12")]
                + ["auto:1e-8", "esdirk34:1e-8", "rodas4:1e-8"])
# Stiffness ladder (TMDD binding rate): oracle-scored rungs, then cost-only rungs beyond what a Python oracle can afford.
TMDD_KON_SCORED = [0.03, 1.0, 10.0, 100.0]
TMDD_KON_COST_ONLY = [1000.0, 10000.0]
TMDD_STATES = ["C", "R", "RC"]
# Every record kind MANTRA emits a prediction for (a missing observation is still a prediction time).
PREDICTED = ("observation", "missing_observation")
ORDERS = ["value_only", "first_order", "second_order", "higher_order"]


# --------------------------------------------------------------------------------------------- model fixtures
def fx(i):
    return {"op": "fixed", "id": i}


def ind(i):
    return {"op": "individual", "id": i}


def st(i):
    return {"op": "state", "id": i}


def mul(*a):
    return {"op": "multiply", "args": list(a)}


def add(*a):
    return {"op": "add", "args": list(a)}


def neg(a):
    return {"op": "negate", "arg": a}


def div(n, d):
    return {"op": "divide", "numerator": n, "denominator": d}


def exp_eta(i):
    return {"op": "exp", "arg": {"op": "random_effect", "id": i}}


def tmdd_model(kon):
    """Full target-mediated drug disposition (free drug C, free target R, complex RC), amounts in nmol, V = 1.

    kon * (C0 + R0) sets the fastest rate: it is the stiffness knob. Etas on elimination and target synthesis
    (the latter moves the baseline R0 = ksyn / kdeg, so the initial-state derivative path is exercised too).
    """
    base = {"KEL": 0.1, "KON": kon, "KOFF": 0.2, "KSYN": 2.0, "KDEG": 0.2, "KINT": 0.1}
    parameters = [{"id": k, "value": v, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}
                  for k, v in base.items()]
    parameters.append({"id": "PROP_ERR", "value": 0.05, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"})
    individual = [
        {"id": "KEL_i", "unit": {"symbol": "1"}, "expression": mul(fx("KEL"), exp_eta("ETA_KEL"))},
        {"id": "KSYN_i", "unit": {"symbol": "1"}, "expression": mul(fx("KSYN"), exp_eta("ETA_KSYN"))},
        {"id": "R0_i", "unit": {"symbol": "1"}, "expression": div(mul(fx("KSYN"), exp_eta("ETA_KSYN")), fx("KDEG"))},
    ] + [{"id": f"{k}_i", "unit": {"symbol": "1"}, "expression": fx(k)} for k in ("KON", "KOFF", "KDEG", "KINT")]
    c, r, rc = st("C"), st("R"), st("RC")
    binding = mul(ind("KON_i"), c, r)
    derivatives = [
        add(neg(mul(ind("KEL_i"), c)), neg(binding), mul(ind("KOFF_i"), rc)),
        add(ind("KSYN_i"), neg(mul(ind("KDEG_i"), r)), neg(binding), mul(ind("KOFF_i"), rc)),
        add(binding, neg(mul(add(ind("KOFF_i"), ind("KINT_i")), rc))),
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"tmdd_kon_{kon:g}", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_KEL", "ETA_KSYN"], "covariance": [[0.09, 0.0], [0.0, 0.09]]}],
            "individual_parameters": individual,
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": TMDD_STATES, "derivatives": derivatives,
                            "dosing": {"mode": "direct", "dose_compartment": "C"},
                            "initial_state": {"R": {"source": "individual", "id": "R0_i"}}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "C"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_ERR"}}],
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def tmdd_events():
    times = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    records = [{"subject": "1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose", "administration": "iv", "amount": 20.0}]
    records += [{"subject": "1", "time": t, "order": None, "source_row": i + 1, "kind": "observation", "value": 1.0}
                for i, t in enumerate(times)]
    return {"schema_version": "mantra.events/v1alpha5", "records": records}


# ------------------------------------------------------------------------------------------------- oracle RHS
def _mm(th, eta, dose):
    vmax, v = th["TVVMAX"] * np.exp(eta[0]), th["TVV"] * np.exp(eta[1])
    km, ka = th["TVKM"], th["TVKA"]
    return (lambda _t, y: [-ka * y[0], ka * y[0] / v - vmax * y[1] / (km + y[1])]), [dose + 0j, 0j], 1


def _warfarin(th, eta, dose):
    cl, v, ka = (th["TVCL"] * np.exp(eta[0]), th["TVV"] * np.exp(eta[1]), th["TVKA"] * np.exp(eta[2]))
    return (lambda _t, y: [-ka * y[0], ka * y[0] / v - cl / v * y[1]]), [dose + 0j, 0j], 1


def _tmdd(th, eta, dose):
    kel, ksyn = th["KEL"] * np.exp(eta[0]), th["KSYN"] * np.exp(eta[1])
    kon, koff, kdeg, kint = th["KON"], th["KOFF"], th["KDEG"], th["KINT"]

    def rhs(_t, y):
        c, r, rc = y
        b = kon * c * r
        return [-kel * c - b + koff * rc, ksyn - kdeg * r - b + koff * rc, b - (koff + kint) * rc]
    return rhs, [dose + 0j, ksyn / kdeg + 0j, 0j], 0


ORACLE = {"mm_oral_ode": _mm, "warfarin_ode_laplace": _warfarin, "tmdd": _tmdd}


def oracle_solve(task):
    """One DOP853 solve at complex coordinates x; returns the prediction at `times` (a complex vector)."""
    kind, fixed_ids, x, dose, t0, times = task
    p = len(fixed_ids)
    # exp of a complex coordinate keeps the complex-step perturbation alive.
    th = {i: np.exp(x[k]) for k, i in enumerate(fixed_ids)}
    rhs, y0, obs = ORACLE[kind](th, x[p:], dose)
    sol = solve_ivp(rhs, (t0, max(times)), y0, t_eval=times, method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(f"oracle failed: {sol.message}")
    return sol.y[obs]


def oracle_derivatives(pool, kind, fixed_ids, base, eta_dim, dose, t0, times, hessian):
    """Prediction, gradient and (optionally) Hessian of every record's prediction in [fixed_log; eta]."""
    p, n = len(fixed_ids), len(fixed_ids) + eta_dim
    x0 = np.array([math.log(base[i]) for i in fixed_ids] + [0.0] * eta_dim, dtype=complex)
    h = 2e-3
    stencil = {-2: 1 / 12, -1: -8 / 12, 1: 8 / 12, 2: -1 / 12}

    def grad_tasks(shift):
        out = []
        for j in range(n):
            x = x0 + shift
            x = x.copy()
            x[j] += 1e-30j
            out.append((kind, fixed_ids, x, dose, t0, times))
        return out

    tasks = [(kind, fixed_ids, x0, dose, t0, times)] + grad_tasks(np.zeros(n, dtype=complex))
    plan = []  # (j, k) -> index range of the gradient tasks at the shifted point
    if hessian:
        for j in range(n):
            for k in stencil:
                shift = np.zeros(n, dtype=complex)
                shift[j] = k * h
                plan.append((j, k, len(tasks)))
                tasks += grad_tasks(shift)
    results = list(pool.map(oracle_solve, tasks, chunksize=1))
    value = np.real(results[0])
    grad = np.array([np.imag(results[1 + j]) / 1e-30 for j in range(n)]).T  # (record, coord)
    hess = None
    if hessian:
        hess = np.zeros((len(times), n, n))
        for j, k, start in plan:
            for i in range(n):
                hess[:, i, j] += stencil[k] * np.imag(results[start + i]) / 1e-30 / h
        hess = 0.5 * (hess + hess.transpose(0, 2, 1))
    return value, grad, hess


# --------------------------------------------------------------------------------------------------- scoring
def rowwise_error(x, o):
    """Max over records of the infinity-norm error relative to that record's oracle magnitude (floored)."""
    x, o = np.asarray(x, float), np.asarray(o, float)
    axes = tuple(range(1, o.ndim))
    scale = np.max(np.abs(o), axis=axes) if axes else np.abs(o)
    floor = 1e-6 * np.max(scale)
    return float(np.max(np.max(np.abs(x - o), axis=axes) / np.maximum(scale, floor) if axes else np.abs(x - o) / np.maximum(scale, floor)))


def split_events(events, subjects):
    keep = []
    for r in events["records"]:
        if r["subject"] not in keep and len(keep) < subjects:
            keep.append(r["subject"])
    return {**events, "records": [r for r in events["records"] if r["subject"] in keep]}


def case_inputs(root, name, scratch):
    """Writes (model, events) for a case into `scratch`; returns (kind, model_path, events dict)."""
    ferx = root / "validation/ferx/cases"
    if name in ("mm_oral_ode", "warfarin_ode_laplace"):
        case = ferx / name
        model = json.loads((case / "mantra/model.template.json").read_text())
        point = json.loads((case / "points.json").read_text())[0]
        for prm in model["scientific_model"]["parameters"]:
            if prm["id"] in point["mantra"]["parameters"]:
                prm["value"] = point["mantra"]["parameters"][prm["id"]]
        model["scientific_model"]["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
        return name, model, json.loads((case / "mantra/events.json").read_text())
    kon = float(name.split("_")[-1])
    return "tmdd", tmdd_model(kon), tmdd_events()


def run_arm(binary, model_path, events_path, arm):
    try:
        done = subprocess.run([str(binary), str(model_path), str(events_path), arm, "3"], capture_output=True, text=True,
                              timeout=ARM_TIMEOUT_SECONDS, check=True)
        return json.loads(done.stdout), None
    except subprocess.TimeoutExpired:
        return None, f"timeout after {ARM_TIMEOUT_SECONDS} s"
    except subprocess.CalledProcessError as e:
        return None, f"process failed: {e.stderr.strip()[-300:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cases", default=",".join(["mm_oral_ode", "warfarin_ode_laplace"] + [f"tmdd_kon_{k:g}" for k in TMDD_KON_SCORED + TMDD_KON_COST_ONLY]))
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--subjects", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=tempfile.gettempdir(), help="directory for per-arm raw MANTRA outputs (resume after a crash)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    binary = root / "target/release/examples/generic_ode_stepper_grid"
    arms = args.arms.split(",")
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for name in args.cases.split(","):
            kind, model, events = case_inputs(root, name, tmp)
            events = split_events(events, 1 if kind == "tmdd" else args.subjects)
            model_path, events_path = Path(tmp) / f"{name}.model.json", Path(tmp) / f"{name}.events.json"
            model_path.write_bytes(json.dumps(model).encode())
            events_path.write_bytes(json.dumps(events).encode())
            scored = not (kind == "tmdd" and float(name.split("_")[-1]) in TMDD_KON_COST_ONLY)
            oracle = {}
            for arm in arms:
                print(f"{name} {arm}", flush=True)
                cache = cache_dir / f"stepper_grid_cache_{name}_{arm.replace(':', '_')}.json"
                if cache.exists():
                    payload = json.loads(cache.read_text())
                    payload, failure = (None, payload["_failure"]) if "_failure" in payload else (payload, None)
                else:
                    payload, failure = run_arm(binary, model_path, events_path, arm)
                    cache.write_bytes(json.dumps(payload if payload is not None else {"_failure": failure}).encode())
                method, rtol = arm.split(":")
                if payload is None:
                    rows += [{"case": name, "method": method, "rtol": float(rtol), "order": o, "subject": None, "ok": False,
                              "error": failure} for o in ORDERS]
                    continue
                fixed_ids, eta_dim = payload["fixed_parameter_ids"], payload["eta_dimension"]
                if scored and not oracle:
                    base = {p["id"]: p["value"] for p in model["scientific_model"]["parameters"]}
                    subjects = sorted({r["subject"] for r in events["records"]})
                    for s in subjects:
                        dose = next(r for r in events["records"] if r["subject"] == s and r["kind"] == "dose")
                        times = [r["time"] for r in events["records"] if r["subject"] == s and r["kind"] in PREDICTED]
                        print(f"  oracle subject {s}", flush=True)
                        oracle[s] = oracle_derivatives(pool, kind, fixed_ids, base, eta_dim, dose["amount"], dose["time"], times, hessian=True)
                for r in payload["results"]:
                    row = {"case": name, "method": r["method"], "rtol": r["rtol"], "order": r["order"], "subject": r["subject"],
                           "ok": r["ok"], "error": r["error"], "wall_ms": r["wall_ms_median"], "telemetry": r["telemetry"]}
                    if r["ok"] and scored:
                        value, grad, hess = oracle[r["subject"]]
                        out = r["outputs"]
                        row["err_prediction"] = rowwise_error(out["prediction"], value)
                        if "gradient" in out:
                            row["err_gradient"] = rowwise_error(out["gradient"], grad)
                        if "hessian" in out:
                            row["err_hessian"] = rowwise_error(out["hessian"], hess)
                    elif r["ok"]:
                        row["prediction"] = r["outputs"]["prediction"]  # cost-only rung: scored against bdf@1e-12 below
                    rows.append(row)
    # Cost-only rungs: score the value-only prediction against that case's bdf at the tightest rtol.
    refs = {r["case"]: r["prediction"] for r in rows if "prediction" in r and r["method"] == "bdf" and r["rtol"] == 1e-12
            and r["order"] == "value_only"}
    for r in rows:
        if "prediction" in r:
            ref = refs.get(r["case"])
            r["err_prediction"] = None if ref is None else rowwise_error(r["prediction"], ref)
            r["err_reference"] = "bdf rtol 1e-12 (no independent oracle at this stiffness)"
            del r["prediction"]
    out = Path(args.out) if args.out else root / OUT / "reports/stepper_grid.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps({"oracle": "scipy DOP853 rtol=1e-12 atol=1e-14; gradient by complex step, Hessian by 4th-order FD of it",
                               "arms": arms, "rows": rows}, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
