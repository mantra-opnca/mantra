#!/usr/bin/env python3
"""Single-core optimizer comparison, MANTRA vs FeRx (issue #23, optimization section). Usage:
    bench_optimizers.py REPO_ROOT [--repeats N] [--cases a,b,...]

Each arm fits one case from the file's initial values and is timed on one thread. MANTRA arms run
`mantra fit --optimizer O --threads 1 --max-iterations 300`; FeRx arms run its own `fit` with
method = laplace, n_agq = 1, the named outer optimizer, threads = 1, maxiter = 300 (only [fit_options] is
rewritten). Every arm's final parameters are then re-scored by one objective, MANTRA's exact one-node
Laplace (the `ferx_fixed_point` example at eta = 0), so "final objective" means the same thing for both
tools; the gap to the best arm of the case is reported in nats.

Recorded per arm: converged (the tool's own flag), wall seconds (median of repeats), outer iterations (each tool's
own count: not the same unit), objective evaluations where the tool reports them (MANTRA: sum of per-iteration
objective+trial evaluations; FeRx: its last `Eval N` line), the tool's own final objective, and the re-scored one.
Failures are rows, never dropped. Writes validation/ferx/reports/optimizer_benchmark.json (on-demand layer).
"""
import copy
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import optimizer_catalog

root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]
repeats = int(args[args.index("--repeats") + 1]) if "--repeats" in args else 3
only = args[args.index("--cases") + 1].split(",") if "--cases" in args else None
ferx = root / "validation/ferx"
MANTRA = root / "target/release/mantra"
POINT_BIN = root / "target/release/examples/ferx_fixed_point"
FERX_FIT = ferx / "harness/target/release/ferx_fit"
LOG2PI = 1.8378770664093453
TIMEOUT = int(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 900  # seconds per run; a timeout is recorded as a failed arm

CASES = ["one_cpt_iv_bolus", "warfarin_laplace", "warfarin_block_omega_laplace", "two_cpt_iv", "warfarin_ode_laplace", "mm_oral_ode"]
MANTRA_OPTIMIZERS = optimizer_catalog.default_first(local_only=True)  # every local optimizer, the default first; a population search (issue #306) needs a request for the model it searches
# Opt-in speed policies (issue #256) get their own row beside the default arm, named `<optimizer>@<policy>`; the default `rtr` row is untouched.
# Run only on the ODE cases: that is where they were measured, and on analytic kernels the predictor is what moved convergence.
ARM_FLAGS = {"rtr@adaptive+predictor": ("rtr", ["--rtr-curvature", "adaptive", "--eta-predictor", "accepted-step"])}
ODE_ONLY_ARMS = set(ARM_FLAGS)
# Issue #434: every MANTRA arm forces `--generic-ode-backend integrator` (comparable with FeRx when
# FeRx integrated every ODE). FeRx now solves an affine system in closed form, so an affine case
# also runs the comparable optimizers on MANTRA's own backend choice (the matrix exponential),
# named `<optimizer>@default-backend`.
DEFAULT_BACKEND_CASES = {"warfarin_ode_laplace"}
DEFAULT_BACKEND_ARMS = ["rtr@default-backend", "lbfgs@default-backend"]
FERX_OPTIMIZERS = ["nlopt_lbfgs", "bfgs", "slsqp", "mma", "bobyqa"]
# Issue #434: FeRx's `trust_region` refuses every case here before it runs (ferx-core
# `src/api/validation.rs`, `E_OPTIMIZER_AGQ`): its gradient is the FOCE closed form, so under
# `method = laplace` it would descend on another function than the one scored. Run under FOCE it
# would fit another named objective, so it is recorded as excluded, never as a failed arm.
FERX_EXCLUDED = {"trust_region": "FeRx refuses optimizer = trust_region for method = laplace "
                 "(E_OPTIMIZER_AGQ): its gradient is the FOCE closed form; no FeRx trust-region arm "
                 "fits the Laplace objective"}
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def rescore(case, template, mapping, params_by_name, omega, tmp, tag):
    """MANTRA's exact one-node Laplace total at the given natural-scale parameters (eta = 0)."""
    model = copy.deepcopy(template)
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in params_by_name:
            p["value"] = params_by_name[p["id"]]
    sm["random_effects"][0]["covariance"] = omega
    path = Path(tmp) / f"{tag}.model.json"
    path.write_bytes(json.dumps(model).encode())
    env = {**ONE_THREAD, "MANTRA_ODE_SOLVER": mapping["mantra_ode_solver"]} if mapping.get("mantra_ode_solver") else ONE_THREAD
    out = subprocess.run([str(POINT_BIN), str(path), str(case / "mantra/events.json"), "zero"], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        return None, out.stderr.strip().splitlines()[-2][:200] if out.stderr.strip() else "evaluation failed"
    return json.loads(out.stdout)["objective"], None


def mantra_arm(case, template, mapping, optimizer, tmp, tag, max_iter=300):
    point = json.loads((case / "points.json").read_text())[0]
    model = copy.deepcopy(template)
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    mpath, opath = Path(tmp) / f"{tag}.model.json", Path(tmp) / f"{tag}.fit.json"
    mpath.write_bytes(json.dumps(model).encode())
    default_backend = optimizer.endswith("@default-backend")
    base_optimizer, extra_flags = ARM_FLAGS.get(optimizer, (optimizer.split("@")[0] if default_backend else optimizer, []))
    backend = [] if default_backend else ["--generic-ode-backend", "integrator"]
    cmd = [str(MANTRA), "fit", *backend, str(mpath), str(case / "mantra/events.json"), "--optimizer", base_optimizer, "--threads", "1",
           "--max-iterations", str(max_iter), "--output", str(opath), "--no-uncertainty", *extra_flags]
    if mapping.get("mantra_ode_solver"):
        cmd += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=ONE_THREAD, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"tool": "mantra", "optimizer": optimizer, "failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    if res.returncode != 0 or not opath.exists():
        err = (res.stderr.strip().splitlines() or ["no output"])[-1][:240]
        return {"tool": "mantra", "optimizer": optimizer, "failed": True, "reason": err, "wall_seconds": wall}
    fit = json.loads(opath.read_text())
    evals = sum(it.get("evaluations", {}).get("objective", 0) + it.get("evaluations", {}).get("trial", 0) for it in fit["iterations"])
    fitted = {"scientific_model": fit["model"]}
    names = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    return {"tool": "mantra", "optimizer": optimizer, "failed": False, "converged": fit["converged"], "wall_seconds": wall,
            "iterations": len(fit["iterations"]), "objective_evaluations": evals, "own_objective": fit["objective"],
            "_params": names, "_omega": fit["model"]["random_effects"][0]["covariance"], "_fitted": fitted}


def dense_omega(text):
    """MANTRA always estimates a full Omega, so the FeRx arm must too: the declared `omega NAME ~ v` lines become one
    `block_omega` over the same etas, same starting diagonal, zero starting off-diagonals."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if re.match(r"\s*omega\s+\w+\s*~\s*[\d.eE+-]+", l)]
    if not idx:
        return text
    names = [re.match(r"\s*omega\s+(\w+)", lines[i]).group(1) for i in idx]
    vals = [float(re.search(r"~\s*([\d.eE+-]+)", lines[i]).group(1)) for i in idx]
    rows = [", ".join(["0.0"] * j + [repr(vals[j])]) for j in range(len(vals))]
    block = f"  block_omega ({', '.join(names)}) = [\n" + ",\n".join("    " + r for r in rows) + "\n  ]"
    out = [l for k, l in enumerate(lines) if k not in idx[1:]]
    out[idx[0]] = block
    return "\n".join(out) + "\n"


def ferx_arm(case, mapping, optimizer, tmp, ode_tol=None):
    model_path = Path(tmp) / f"{case.name}.dense.ferx"
    model_path.write_bytes(dense_omega((case / "ferx/model.ferx").read_text()).encode())
    t0 = time.perf_counter()
    try:
        res = subprocess.run([str(FERX_FIT), str(model_path), str(case / "ferx/data.csv"), optimizer, *(ode_tol or [])], capture_output=True, text=True, env=ONE_THREAD, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"tool": "ferx", "optimizer": optimizer, "failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    out = res.stdout
    k = out.find("{")
    if res.returncode != 0 or k < 0:
        return {"tool": "ferx", "optimizer": optimizer, "failed": True, "reason": (res.stderr.strip().splitlines() or ["no JSON"])[-1][:240], "wall_seconds": wall}
    doc = json.loads(out[k:])
    if "error" in doc:
        return {"tool": "ferx", "optimizer": optimizer, "failed": True, "reason": str(doc["error"])[:240], "wall_seconds": wall}
    evals = [int(m) for m in re.findall(r"^Eval\s+(\d+):", res.stderr + out, re.M)]
    names = {p["mantra"]: doc["theta"][p["ferx"]["theta"]] for p in mapping["parameters"] if "theta" in p["ferx"]}
    for p in mapping["parameters"]:
        if "sigma" in p["ferx"]:
            names[p["mantra"]] = doc["sigma"][p["ferx"]["sigma"]]
    return {"tool": "ferx", "optimizer": optimizer, "optimizer_ran": doc["optimizer"], "failed": False, "converged": doc["converged"],
            "wall_seconds": wall, "ferx_reported_wall_seconds": doc["wall_time_secs"], "iterations": doc["n_iterations"],
            "objective_evaluations": evals[-1] if evals else None, "own_objective": doc["ofv"], "_params": names, "_omega": doc["omega"]}


def write_report(rows):
    (ferx / "reports/optimizer_benchmark.json").write_bytes((json.dumps({
        "schema": "mantra.ferx-optimizer-benchmark/v1",
        "protocol": {"threads": 1, "repeats": repeats, "timeout_seconds": TIMEOUT, "mantra_max_iterations": 300, "ferx_maxiter": 300,
                     "objective": "MANTRA exact one-node Laplace re-scored at each arm's final parameters (nats, all constants)",
                     "wall_time": "process wall clock. MANTRA also reports wall_seconds_net_of_fixed = wall minus the wall of a one-iteration run of the same case (startup, evaluation and report writing); FeRx's process wall is raw",
                     "iteration_units": "each tool's own outer iteration count; not the same unit",
                     "ferx_excluded": FERX_EXCLUDED,
                     "host": os.uname().machine + " " + os.uname().sysname},
        "rows": rows}, indent=1) + "\n").encode())


rows = []
if "--merge" in sys.argv:  # keep finished cases from an earlier run; the cases named in --cases replace theirs
    keep_tools = [t for t in ("mantra", "ferx") if "--tools" in args and t not in args[args.index("--tools") + 1].split(",")]
    rows = [r for r in json.loads((ferx / "reports/optimizer_benchmark.json").read_text())["rows"]
            if r["case"] not in (only or []) or r["tool"] in keep_tools]
with tempfile.TemporaryDirectory() as tmp:
    for name in (only or CASES):
        case = ferx / "cases" / name
        mapping = json.loads((case / "mapping.json").read_text())
        template = json.loads((case / "mantra/model.template.json").read_text())
        reps = 1 if mapping["tolerance_class"].startswith("ode") else repeats
        base = [mantra_arm(case, template, mapping, "rtr", tmp, f"{name}.baseline.{i}", max_iter=1)["wall_seconds"] for i in range(reps)]
        fixed = statistics.median(base)
        is_ode = mapping["tolerance_class"].startswith("ode")
        # ODE cases: FeRx runs at tolerances matched to MANTRA's fixed 1e-8 (its own default is 1e-4/1e-6, far looser); one extra
        # arm keeps FeRx's default so the effect of the tolerance alone is visible.
        arms = [("mantra", o) for o in MANTRA_OPTIMIZERS + (sorted(ODE_ONLY_ARMS) if is_ode else [])
                + (DEFAULT_BACKEND_ARMS if name in DEFAULT_BACKEND_CASES else [])] + [("ferx", o) for o in FERX_OPTIMIZERS] + ([("ferx", "nlopt_lbfgs@default-tol")] if is_ode else [])
        if "--tools" in args:
            arms = [a for a in arms if a[0] in args[args.index("--tools") + 1].split(",")]
        case_rows = []
        for tool, opt in arms:
            runs = []
            for rep in range(reps):
                tag = f"{name}.{tool}.{opt}.{rep}"
                runs.append(mantra_arm(case, template, mapping, opt, tmp, tag) if tool == "mantra" else
                            ferx_arm(case, mapping, opt.split("@")[0], tmp, None if (not is_ode or "@default-tol" in opt) else ["1e-8", "1e-10"]))
                # Repeat only cheap arms: a run over 20 s is timed once.
                if runs[-1]["failed"] or runs[-1]["wall_seconds"] > 20.0:
                    break
            row = runs[0]
            if not row["failed"]:
                walls = [r["wall_seconds"] for r in runs]
                row["wall_seconds"] = statistics.median(walls)
                row["wall_seconds_all"] = walls
                row["wall_seconds_net_of_fixed"] = max(row["wall_seconds"] - fixed, 0.0) if tool == "mantra" else row["wall_seconds"]
                row["mantra_fixed_overhead_seconds"] = fixed if tool == "mantra" else None
                obj, why = rescore(case, template, mapping, row.pop("_params"), row.pop("_omega"), tmp, f"{name}.{tool}.{opt}.rescore")
                row.pop("_fitted", None)
                row["rescored_objective"] = obj
                if why:
                    row["rescore_error"] = why
            else:
                for k in ("_params", "_omega", "_fitted"):
                    row.pop(k, None)
            row.update(case=name, tier=mapping["tier"], repeats=len(runs), optimizer=opt,
                       ode_tolerance=("1e-8/1e-10 (matched to MANTRA)" if (tool == "ferx" and is_ode and "@default-tol" not in opt) else "FeRx default 1e-4/1e-6" if (tool == "ferx" and is_ode) else None))
            case_rows.append(row)
            print(name, tool, opt, "FAILED " + row["reason"][:80] if row["failed"] else
                  f"conv={row['converged']} iters={row['iterations']} t={row['wall_seconds']:.2f}s obj={row.get('rescored_objective')}", flush=True)
        rows += case_rows
        all_case = [r for r in rows if r["case"] == name]
        scored = [r["rescored_objective"] for r in all_case if not r["failed"] and r.get("rescored_objective") is not None]
        best = min(scored) if scored else None
        for r in all_case:
            r["best_rescored_objective_in_case"] = best
            r["gap_to_best_nats"] = (r["rescored_objective"] - best) if best is not None and r.get("rescored_objective") is not None else None
        write_report(rows)
print("wrote reports/optimizer_benchmark.json", len(rows), "arms")
