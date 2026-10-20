#!/usr/bin/env python3
"""A looser derivative tolerance for the second- and higher-order jet solves (issue #256, item 3): the untried middle H3 setting.

Usage: generic_ode_deriv_atol.py REPO_ROOT MANTRA_BINARY [--case warfarin_ode_laplace] [--scales none,1e-8,1e-7,1e-6,1e-5]

MANTRA_BINARY must be a release `mantra` built with `experiments/derivative_atol.patch` applied: it reads
`MANTRA_EXPERIMENT_DERIV_ATOL`, which sets the absolute tolerance of every derivative slot of the second- and
higher-order augmented state (each compartment's value slot keeps `atol`). The relative tolerance stays uniform, so a
derivative of size ~0.1 at rtol 1e-8 is already controlled at ~1e-9; an absolute tolerance only starts to bind once it
exceeds that. H3 (section 2 of the README) took the extreme, 1e30, and found the fit slower overall (45 iterations
against 28) because the exact-Hessian trust-region steps weaken; this sweeps the finite values in between.

Each arm is one fit, one thread, run alone, `rtr` and `lbfgs` x higher-order `bdf` (the default) and `auto`. The reference
optimum is the baseline arm of the same optimizer. Writes validation/generic_ode_speed/reports/derivative_atol_<case>.json.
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
ap.add_argument("--scales", default="none,1e-8,1e-7,1e-6,1e-5")
ap.add_argument("--optimizers", default="rtr,lbfgs")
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
        for higher in ("bdf", "auto"):
            for scale in args.scales.split(","):
                env = dict(base_env)
                if scale != "none":
                    env["MANTRA_EXPERIMENT_DERIV_ATOL"] = scale
                cmd = [args.binary, "fit", "--generic-ode-backend", "integrator", str(tmp / "model.json"), str(case / "mantra/events.json"), "--optimizer", opt,
                       "--threads", "1", "--max-iterations", "300", "--no-uncertainty", "--output", str(tmp / "fit.json"),
                       "--solver-telemetry", str(tmp / "tel.json"), "--generic-ode-solver-higher-order", higher]
                if mapping.get("mantra_ode_solver"):
                    cmd += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
                t0 = time.perf_counter()
                res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
                wall = time.perf_counter() - t0
                row = {"optimizer": opt, "higher_order": higher, "derivative_atol": scale, "wall_seconds": wall,
                       "failed": res.returncode != 0}
                if not row["failed"]:
                    fit = json.loads((tmp / "fit.json").read_text())
                    tel = {o["order"]: o for o in json.loads((tmp / "tel.json").read_text())["by_order"]}
                    row.update(iterations=len(fit["iterations"]), converged=fit["converged"], objective=fit["objective"],
                               parameters={p["id"]: p["value"] for p in fit["model"]["parameters"]},
                               second_solves=tel["second"]["solves"], second_steps_per_solve=tel["second"]["mean_steps_per_solve"],
                               second_error_test_failures=tel["second"]["error_test_failures"],
                               higher_solves=tel["higher"]["solves"], higher_steps_per_solve=tel["higher"]["mean_steps_per_solve"],
                               higher_error_test_failures=tel["higher"]["error_test_failures"])
                rows.append(row)
                print(opt, higher, scale, f"{wall:6.2f}s", row.get("iterations"), row.get("objective"), flush=True)
# reference optimum per optimizer = its own baseline arm (higher bdf, derivative atol unset)
for r in rows:
    ref = next(b for b in rows if b["optimizer"] == r["optimizer"] and b["higher_order"] == "bdf" and b["derivative_atol"] == "none")
    if not r["failed"] and not ref["failed"]:
        r["objective_shift_vs_baseline"] = r["objective"] - ref["objective"]
        r["max_rel_param_dev_vs_baseline"] = max(abs(r["parameters"][k] - ref["parameters"][k]) / max(abs(ref["parameters"][k]), 1e-12)
                                                 for k in ref["parameters"])
dest = root / "validation/generic_ode_speed/reports" / f"derivative_atol_{args.case}.json"
dest.write_bytes((json.dumps({"case": args.case, "rows": rows}, indent=1) + "\n").encode())
