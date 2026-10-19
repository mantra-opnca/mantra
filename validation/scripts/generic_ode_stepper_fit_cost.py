#!/usr/bin/env python3
"""Issue #251: what a stepper policy costs and does to a whole fit, not one solve.

Usage: generic_ode_stepper_fit_cost.py REPO_ROOT [--cases a,b] [--optimizer rtr] [--timeout 1800]

Runs `mantra fit` (one thread, the default `rtr` unless asked otherwise) on the two non-stiff FeRx ODE cases under
several `GenericOdeSolverPolicy` arms. The reference optimum is the tightest arm (`tsit45` everywhere at rtol 1e-10):
the default `bdf` optimum is itself solver-error-shifted (issue #251), so it cannot be the yardstick. A timeout or
failed fit is a recorded failure. Writes validation/generic_ode_stepper_default/reports/stepper_fit_cost.json.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OUT = "validation/generic_ode_stepper_default"
ONE_THREAD = {"RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

TSIT45_ALL = [f for o in ("value-only", "first-order", "second-order", "higher-order") for f in (f"--generic-ode-solver-{o}", "tsit45")]
# name -> (extra CLI flags). Every arm is a complete policy; unspecified orders are the code default.
ARMS = {
    "default": [],  # the shipped policy: bdf, auto at second order
    "bdf_everywhere": ["--generic-ode-solver-second-order", "bdf"],
    "bdf_rtol_1e-10": ["--generic-ode-solver-second-order", "bdf", "--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12"],
    "tsit45_value_only": ["--generic-ode-solver-value-only", "tsit45"],
    "tsit45_second_order": ["--generic-ode-solver-second-order", "tsit45"],
    "auto_second_and_higher": ["--generic-ode-solver-second-order", "auto", "--generic-ode-solver-higher-order", "auto"],
    "tsit45_value_and_second": ["--generic-ode-solver-value-only", "tsit45", "--generic-ode-solver-second-order", "tsit45"],
    "tsit45_all_orders": TSIT45_ALL,
    "tsit45_all_orders_rtol_1e-10": TSIT45_ALL + ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12"],
}
REFERENCE = "tsit45_all_orders_rtol_1e-10"


def fit_arm(root, case, flags, optimizer, timeout, tmp, tag):
    ferx = root / "validation/ferx/cases" / case
    point = json.loads((ferx / "points.json").read_text())[0]
    model = copy.deepcopy(json.loads((ferx / "mantra/model.template.json").read_text()))
    for p in model["scientific_model"]["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    model["scientific_model"]["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    mpath, opath = Path(tmp) / f"{tag}.model.json", Path(tmp) / f"{tag}.fit.json"
    mpath.write_bytes(json.dumps(model).encode())
    cmd = [str(root / "target/release/mantra"), "fit", "--generic-ode-backend", "integrator", str(mpath), str(ferx / "mantra/events.json"), "--optimizer", optimizer,
           "--threads", "1", "--max-iterations", "300", "--output", str(opath), "--no-uncertainty", *flags]
    started = time.perf_counter()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **ONE_THREAD})
    except subprocess.TimeoutExpired:
        return {"failed": True, "reason": f"timeout after {timeout} s", "wall_seconds": float(timeout)}
    wall = time.perf_counter() - started
    if done.returncode != 0 or not opath.exists():
        return {"failed": True, "reason": (done.stderr.strip().splitlines() or ["no output"])[-1][:240], "wall_seconds": wall}
    fit = json.loads(opath.read_text())
    return {"failed": False, "converged": fit["converged"], "wall_seconds": wall, "iterations": len(fit["iterations"]),
            "objective": fit["objective"], "parameters": {p["id"]: p["value"] for p in fit["model"]["parameters"]},
            "omega": fit["model"]["random_effects"][0]["covariance"]}


def deviation(arm, ref):
    """Largest relative parameter deviation and the objective difference against the reference arm."""
    if arm["failed"] or ref["failed"]:
        return None, None
    rel = max(abs(arm["parameters"][k] - v) / max(abs(v), 1e-12) for k, v in ref["parameters"].items())
    om = max(abs(a - b) / max(abs(b), 1e-12) for ra, rb in zip(arm["omega"], ref["omega"]) for a, b in zip(ra, rb) if abs(b) > 0)
    return max(rel, om), arm["objective"] - ref["objective"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cases", default="mm_oral_ode,warfarin_ode_laplace")
    ap.add_argument("--optimizer", default="rtr")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--merge", action="store_true", help="replace only the rows of the arms run, keeping the others (fits are deterministic at one thread)")
    ap.add_argument("--arms", default=",".join(["bdf_everywhere", "default", "bdf_rtol_1e-10", "auto_second_and_higher", "tsit45_all_orders", "tsit45_all_orders_rtol_1e-10"]))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in args.cases.split(","):
            results = {}
            for name in args.arms.split(","):
                print(f"{case} {name}", flush=True)
                results[name] = fit_arm(root, case, ARMS[name], args.optimizer, args.timeout, tmp, f"{case}.{name}")
            ref = results.get(REFERENCE)
            for name, res in results.items():
                dev, dobj = deviation(res, ref) if ref else (None, None)
                rows.append({"case": case, "arm": name, "optimizer": args.optimizer, **{k: v for k, v in res.items() if k not in ("parameters", "omega")},
                             "max_rel_parameter_deviation_vs_reference": dev, "objective_minus_reference": dobj})
    out = root / OUT / "reports/stepper_fit_cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and out.exists():
        ran = {(r["case"], r["arm"]) for r in rows}
        kept = [r for r in json.loads(out.read_text())["rows"] if (r["case"], r["arm"]) not in ran]
        order = {a: i for i, a in enumerate(ARMS)}
        rows = sorted(kept + rows, key=lambda r: (r["case"] != "mm_oral_ode", order[r["arm"]]))
    out.write_bytes((json.dumps({"reference_arm": REFERENCE, "optimizer": args.optimizer, "threads": 1, "rows": rows}, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
