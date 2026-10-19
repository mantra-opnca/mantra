#!/usr/bin/env python3
"""Quasi-Newton conditional-mode search against the shipped damped Newton (issue #256, item 2).

Usage: generic_ode_qn_mode.py REPO_ROOT MANTRA_BINARY [--case warfarin_ode_laplace] [--optimizers rtr,lbfgs]

MANTRA_BINARY is a release `mantra` built with `experiments/mode_search_quasi_newton.patch` applied: with
`MANTRA_EXPERIMENT_QN_MODE` set, the full-dimension `DampedNewton` mode search takes one exact (gradient, Hessian)
evaluation at the seed, then first-order gradients with a BFGS inverse update (same Armijo line search and noise-floor
step), and forms the exact Hessian once at the end (FeRx's inner-search shape). The baseline arm is the same binary
without the variable. Each arm is one fit, one thread, run alone; the report keeps solves and steps by order, the
conditional-mode iterations per search, the unconverged-search count and the fitted optimum against the baseline.
Writes validation/generic_ode_speed/reports/qn_mode_<case>.json.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("binary")
ap.add_argument("--case", default="warfarin_ode_laplace")
ap.add_argument("--optimizers", default="rtr,lbfgs")
ap.add_argument("--extra", default="", help="extra mantra fit flags, space separated (both arms)")
ap.add_argument("--tag", default="")
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case
mapping = json.loads((case / "mapping.json").read_text())
template = json.loads((case / "mantra/model.template.json").read_text())
point = json.loads((case / "points.json").read_text())[0]
sm = template["scientific_model"]
for p in sm["parameters"]:
    if p["id"] in point["mantra"]["parameters"]:
        p["value"] = point["mantra"]["parameters"][p["id"]]
sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
base_env = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
rows = []
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "model.json").write_bytes(json.dumps(template).encode())
    for opt in args.optimizers.split(","):
        for arm in ("baseline", "quasi_newton"):
            env = dict(base_env)
            if arm == "quasi_newton":
                env["MANTRA_EXPERIMENT_QN_MODE"] = "1"
            cmd = [args.binary, "fit", "--generic-ode-backend", "integrator", str(tmp / "model.json"), str(case / "mantra/events.json"), "--optimizer", opt, "--threads", "1",
                   "--max-iterations", "300", "--no-uncertainty", "--output", str(tmp / "fit.json"),
                   "--solver-telemetry", str(tmp / "tel.json")]
            if mapping.get("mantra_ode_solver"):
                cmd += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
            cmd += args.extra.split()
            t0 = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1200)
            wall = time.perf_counter() - t0
            row = {"optimizer": opt, "arm": arm, "wall_seconds": wall, "failed": res.returncode != 0}
            if row["failed"]:
                row["reason"] = (res.stderr.strip().splitlines() or ["no output"])[-1][:200]
            else:
                fit = json.loads((tmp / "fit.json").read_text())
                tel = json.loads((tmp / "tel.json").read_text())
                by = {o["order"]: o for o in tel["by_order"]}
                row.update(iterations=len(fit["iterations"]), converged=fit["converged"], objective=fit["objective"],
                           parameters={p["id"]: p["value"] for p in fit["model"]["parameters"]},
                           subject_evaluations=tel["subject_evaluations"], subject_evaluations_unconverged=tel["subject_evaluations_unconverged"],
                           mean_conditional_mode_iterations=tel["mean_conditional_mode_iterations"],
                           solves={k: by[k]["solves"] for k in ("value", "first", "second", "higher")},
                           steps={k: by[k]["steps"] for k in ("value", "first", "second", "higher")},
                           width={k: by[k]["mean_augmented_state_width"] for k in ("value", "first", "second", "higher")})
            rows.append(row)
            print(opt, arm, f"{wall:6.2f}s", row.get("iterations"), row.get("objective"), row.get("solves"), flush=True)
for r in rows:
    ref = next(b for b in rows if b["optimizer"] == r["optimizer"] and b["arm"] == "baseline")
    if not r["failed"] and not ref["failed"]:
        r["objective_shift_vs_baseline"] = r["objective"] - ref["objective"]
        r["max_rel_param_dev_vs_baseline"] = max(abs(r["parameters"][k] - ref["parameters"][k]) / max(abs(ref["parameters"][k]), 1e-12) for k in ref["parameters"])
dest = root / "validation/generic_ode_speed/reports" / f"qn_mode_{args.case}{args.tag}.json"
dest.write_bytes((json.dumps({"case": args.case, "rows": rows}, indent=1) + "\n").encode())
