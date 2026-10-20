#!/usr/bin/env python3
"""Noise-aware mode search (issue #253): wall time, solves and optimum, landed code against the pre-change baseline.

Usage: generic_ode_speed_mode_search.py REPO_ROOT CASE --baseline-binary PATH [--timeout 400] [--arms a,b,...]

`target/release/mantra` under REPO_ROOT is the landed build; --baseline-binary is a release `mantra` built from the commit
before the noise-aware line search (the experiment patch is not needed any more: the new code has no switch). Each arm
runs alone, one thread, from the case's starting point. The `lbfgs` arm of the baseline is the parameter reference, so
every row's `max_rel_param_dev_vs_reference` is against the pre-change default fit. Writes
validation/generic_ode_speed/reports/noise_floor_<case>.json (the earlier `mode_search_<case>.json` records the patched
experiment and is kept as history).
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
ap.add_argument("--baseline-binary", required=True)
ap.add_argument("--value-only-solver")
ap.add_argument("--timeout", type=int, default=400)
ap.add_argument("--arms")
ap.add_argument("--tag", help="report name infix, so a follow-up run does not overwrite noise_floor_<case>.json")
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case
landed = root / "target/release/mantra"
baseline = Path(args.baseline_binary).resolve()

ADJ = ["--laplace-gradient-backend", "implicit-adjoint"]
ARMS = {
    # name: (binary, optimizer, extra flags)
    "baseline lbfgs": (baseline, "lbfgs", []),
    "baseline rtr": (baseline, "rtr", []),
    "lbfgs": (landed, "lbfgs", []),
    "lbfgs+adjoint": (landed, "lbfgs", ADJ),
    "rtr": (landed, "rtr", []),
}
names = args.arms.split(",") if args.arms else list(ARMS)


def resolve(name):
    """`ARMS` entry, or the generic `[baseline ]<optimizer>[+adjoint|+closure][@<rtol>]` spelling for any other optimizer."""
    if name in ARMS:
        return ARMS[name]
    binary = baseline if name.startswith("baseline ") else landed
    spec, _, rtol = name.removeprefix("baseline ").partition("@")
    optimizer, _, adjoint = spec.partition("+")
    extra = {"adjoint": ADJ, "closure": ["--laplace-gradient-backend", "full-implicit-closure"]}.get(adjoint, [])
    if rtol:  # `@<rtol>`: the explicit tolerance knob (issue #251); atol follows at 1e-2 x rtol, as in the earlier sweep
        extra = extra + ["--generic-ode-rtol", rtol, "--generic-ode-atol", repr(float(rtol) * 1e-2)]
    return binary, optimizer, extra

template = json.loads((case / "mantra/model.template.json").read_text())
point = json.loads((case / "points.json").read_text())[0]
sm = template["scientific_model"]
for p in sm["parameters"]:
    if p["id"] in point["mantra"]["parameters"]:
        p["value"] = point["mantra"]["parameters"][p["id"]]
sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]

rows, references = [], {}
for name in names:
    binary, optimizer, extra = resolve(name)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "m.json").write_bytes(json.dumps(template).encode())
        cmd = [str(binary), "fit", "--generic-ode-backend", "integrator", str(d / "m.json"), str(case / "mantra/events.json"), "--optimizer", optimizer,
               "--threads", "1", "--max-iterations", "300", "--no-uncertainty", "--solver-telemetry", str(d / "t.json"),
               "--output", str(d / "f.json")] + extra
        if args.value_only_solver:
            cmd += ["--generic-ode-solver-value-only", args.value_only_solver]
        t0 = time.perf_counter()
        try:
            subprocess.run(cmd, env=os.environ, capture_output=True, timeout=args.timeout)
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
        # reference: the first arm with the same optimizer and backend spelling (before any `@rtol`), else the first arm
        group = name.partition("@")[0] if "@" in name else None
        key = group if group is not None else "*"
        if key not in references:
            references[key] = (params, fit["objective"])
        reference, reference_objective = references[key]
        dev = max(abs(params[k] - reference[k]) / max(abs(reference[k]), 1e-12) for k in reference)
        rows.append({
            "arm": name, "failed": False, "wall_seconds": wall, "iterations": len(fit["iterations"]),
            "converged": fit["converged"], "objective": fit["objective"],
            "gradient_backend": fit.get("laplace_gradient_backend"),
            "max_rel_param_dev_vs_reference": dev, "objective_shift_vs_reference": fit["objective"] - reference_objective,
            "mode_searches": tel["subject_evaluations"], "mode_searches_unconverged": tel["subject_evaluations_unconverged"],
            "solves_by_order": {o["order"]: o["solves"] for o in tel["by_order"] if o["solves"]},
        })
        r = rows[-1]
        print(name, round(wall, 1), r["iterations"], r["converged"], r["objective"], r["mode_searches_unconverged"], "/", r["mode_searches"], r["solves_by_order"], flush=True)

tag = f"_{args.tag}" if args.tag else ""
out = root / f"validation/generic_ode_speed/reports/noise_floor{tag}_{args.case}.json"
out.write_bytes((json.dumps({"case": args.case, "threads": 1, "rows": rows}, indent=1) + "\n").encode())
