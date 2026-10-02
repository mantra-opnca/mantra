#!/usr/bin/env python3
"""Mode-search line-search experiment for issue #253: wall time, solves and optimum for a grid of fit arms.

Usage: generic_ode_speed_mode_search.py REPO_ROOT CASE [--value-only-solver tsit45] [--timeout 400] [--arms a,b,...]

Needs a release `mantra` built with validation/generic_ode_speed/experiments/mode_search_noise_step.patch applied
(it reads MANTRA_LS_NOISE; without the patch the "noise step" arms silently equal their baselines, so the script
refuses to run them unless --assume-patched is given). Each arm runs alone, one thread, from the case's starting point.
Writes validation/generic_ode_speed/reports/mode_search_<case>.json.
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
ap.add_argument("case")
ap.add_argument("--value-only-solver")
ap.add_argument("--timeout", type=int, default=400)
ap.add_argument("--arms")
ap.add_argument("--assume-patched", action="store_true")
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case
binary = root / "target/release/mantra"

ARMS = {
    # name: (optimizer, extra flags, env)
    "lbfgs": ("lbfgs", [], {}),
    "lbfgs+noise_step": ("lbfgs", [], {"MANTRA_LS_NOISE": "1"}),
    "lbfgs+adjoint": ("lbfgs", ["--laplace-gradient-backend", "implicit-adjoint"], {}),
    "lbfgs+adjoint+noise_step": ("lbfgs", ["--laplace-gradient-backend", "implicit-adjoint"], {"MANTRA_LS_NOISE": "1"}),
    "rtr": ("rtr", [], {}),
    "rtr+noise_step": ("rtr", [], {"MANTRA_LS_NOISE": "1"}),
}
names = args.arms.split(",") if args.arms else list(ARMS)
if any("noise_step" in n for n in names) and not args.assume_patched:
    help_out = subprocess.run(["strings", str(binary)], capture_output=True, text=True).stdout
    if "MANTRA_LS_NOISE" not in help_out:
        raise SystemExit("binary lacks the experiment patch (MANTRA_LS_NOISE); see experiments/mode_search_noise_step.patch")

template = json.loads((case / "mantra/model.template.json").read_text())
point = json.loads((case / "points.json").read_text())[0]
sm = template["scientific_model"]
for p in sm["parameters"]:
    if p["id"] in point["mantra"]["parameters"]:
        p["value"] = point["mantra"]["parameters"][p["id"]]
sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]

rows, reference = [], None
for name in names:
    optimizer, extra, env = ARMS[name]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "m.json").write_text(json.dumps(template))
        cmd = [str(binary), "fit", str(d / "m.json"), str(case / "mantra/events.json"), "--optimizer", optimizer,
               "--threads", "1", "--max-iterations", "300", "--no-uncertainty", "--solver-telemetry", str(d / "t.json"),
               "--output", str(d / "f.json")] + extra
        if args.value_only_solver:
            cmd += ["--generic-ode-solver-value-only", args.value_only_solver]
        t0 = time.perf_counter()
        try:
            subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            rows.append({"arm": name, "failed": True, "reason": f"timeout after {args.timeout}s"})
            print(name, "timeout", flush=True)
            continue
        wall = time.perf_counter() - t0
        if not (d / "f.json").exists():
            rows.append({"arm": name, "failed": True, "reason": "no output"})
            continue
        fit, tel = json.loads((d / "f.json").read_text()), json.loads((d / "t.json").read_text())
        params = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
        if reference is None:
            reference = params
        dev = max(abs(params[k] - reference[k]) / max(abs(reference[k]), 1e-12) for k in reference)
        rows.append({
            "arm": name, "failed": False, "wall_seconds": wall, "iterations": len(fit["iterations"]),
            "converged": fit["converged"], "objective": fit["objective"],
            "max_rel_param_dev_vs_first_arm": dev,
            "mode_searches": tel["subject_evaluations"], "mode_searches_unconverged": tel["subject_evaluations_unconverged"],
            "solves_by_order": {o["order"]: o["solves"] for o in tel["by_order"] if o["solves"]},
        })
        r = rows[-1]
        print(name, round(wall, 1), r["iterations"], r["converged"], r["objective"], r["mode_searches_unconverged"], "/", r["mode_searches"], r["solves_by_order"], flush=True)

out = root / f"validation/generic_ode_speed/reports/mode_search_{args.case}.json"
out.write_text(json.dumps({"case": args.case, "threads": 1, "rows": rows}, indent=1) + "\n")
