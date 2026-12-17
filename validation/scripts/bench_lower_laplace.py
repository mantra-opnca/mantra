#!/usr/bin/env python3
"""Single-core timing of the lower-Laplace methods, MANTRA vs FeRx (issue #222). Usage:
    bench_lower_laplace.py REPO_ROOT [--repeats N] [--cases a,b,...] [--timeout SECONDS]

Each arm fits one case from its `points.json` initial point on one thread, as `bench_optimizers.py`
does: MANTRA with `mantra fit --threads 1 --max-iterations 300`, FeRx with its own `fit` (method set
by `FERX_METHOD`, its default `nlopt_lbfgs`, threads = 1, maxiter = 300, a dense Omega like
MANTRA's). The arms are, per method:

    laplace  MANTRA LaplaceContinuous (rtr)                    FeRx laplace
    focei    MANTRA LaplaceExpectedCurvatureContinuous (rtr)   FeRx focei
    foce     MANTRA FirstOrderConditionalGaussianContinuous    FeRx foce
             (full-fisher-rao-trust-region)
    fo       MANTRA FirstOrderGaussianContinuous               none (FeRx has no FO method)
             (full-fisher-rao-trust-region)

Every arm's final parameters are re-scored by MANTRA under the method's own named objective (the
`ferx_fixed_point` example at eta = 0: `objective` for Laplace, its `lower_laplace` block otherwise),
so the two tools' final objectives of one method are on one scale; the gap to the better of the two
is reported in nats. Wall time is the median of the repeats; iterations are each tool's own count
(not the same unit). Failures and timeouts are rows, never dropped. Writes
validation/ferx/reports/lower_laplace_timing.json (on demand). Run it alone: it times.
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

root = Path(sys.argv[1]).resolve()
args = sys.argv[2:]
REPEATS = int(args[args.index("--repeats") + 1]) if "--repeats" in args else 3
ONLY = args[args.index("--cases") + 1].split(",") if "--cases" in args else None
TIMEOUT = int(args[args.index("--timeout") + 1]) if "--timeout" in args else 600
ferx = root / "validation/ferx"
MANTRA = root / "target/release/mantra"
POINT_BIN = root / "target/release/examples/ferx_fixed_point"
FERX_FIT = ferx / "harness/target/release/ferx_fit"
ONE_THREAD = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
CASES = ["one_cpt_iv_bolus", "warfarin_laplace", "warfarin_block_omega_laplace", "two_cpt_iv",
         "warfarin_ode_laplace", "mm_oral_ode"]
FERX_OPTIMIZER = "nlopt_lbfgs"
METHODS = {
    "laplace": {"mantra": ["--optimizer", "rtr"], "ferx": "laplace", "rescore": None},
    "focei": {"mantra": ["--optimizer", "rtr", "--expected-curvature"], "ferx": "focei",
              "rescore": "expected_curvature"},
    "foce": {"mantra": ["--optimizer", "full-fisher-rao-trust-region", "--population-objective",
                        "first-order-conditional-gaussian-continuous"], "ferx": "foce",
             "rescore": "first_order_conditional_gaussian"},
    "fo": {"mantra": ["--optimizer", "full-fisher-rao-trust-region", "--population-objective",
                      "first-order-gaussian-continuous"], "ferx": None, "rescore": "first_order_gaussian"},
}


def dense_omega(text):
    """MANTRA estimates a full Omega, so the FeRx arm does too (`bench_optimizers.dense_omega`)."""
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


def model_at(template, params, omega, path):
    model = copy.deepcopy(template)
    sm = model["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in params:
            p["value"] = params[p["id"]]
    sm["random_effects"][0]["covariance"] = omega
    path.write_bytes(json.dumps(model).encode())
    return path


def rescore(case, template, mapping, method, params, omega, tmp, tag):
    path = model_at(template, params, omega, Path(tmp) / f"{tag}.rescore.json")
    env = {**ONE_THREAD, "MANTRA_ODE_SOLVER": mapping["mantra_ode_solver"]} if mapping.get("mantra_ode_solver") else ONE_THREAD
    out = subprocess.run([str(POINT_BIN), str(path), str(case / "mantra/events.json"), "zero"], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        return None
    doc = json.loads(out.stdout[out.stdout.find("{"):])
    key = METHODS[method.split("@")[0]]["rescore"]
    return doc["objective"] if key is None else (doc.get("lower_laplace") or {}).get(key, {}).get("objective")


# Issue #434: an affine case also runs the Laplace fit on MANTRA's own backend choice (the matrix
# exponential), beside the forced integrator, as the method `laplace@default-backend`.
DEFAULT_BACKEND_CASES = {"warfarin_ode_laplace"}


def mantra_once(case, template, mapping, method, tmp, tag):
    point = json.loads((case / "points.json").read_text())[0]
    mpath = model_at(template, point["mantra"]["parameters"], point["mantra"]["covariance"], Path(tmp) / f"{tag}.model.json")
    opath = Path(tmp) / f"{tag}.fit.json"
    default_backend = method.endswith("@default-backend")
    method = method.split("@")[0]
    backend = [] if default_backend else ["--generic-ode-backend", "integrator"]
    cmd = [str(MANTRA), "fit", *backend, str(mpath), str(case / "mantra/events.json"),
           *METHODS[method]["mantra"], "--threads", "1", "--max-iterations", "300", "--output", str(opath), "--no-uncertainty"]
    if mapping.get("mantra_ode_solver"):
        cmd += ["--generic-ode-solver-value-only", mapping["mantra_ode_solver"]]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=ONE_THREAD, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    if res.returncode != 0 or not opath.exists():
        return {"failed": True, "reason": (res.stderr.strip().splitlines() or ["no output"])[-1][:240], "wall_seconds": wall}
    fit = json.loads(opath.read_text())
    if fit.get("schema_version", "").startswith("mantra.stage-result"):
        fit = fit["payload"]["result"]
    return {"failed": False, "wall_seconds": wall, "converged": fit["converged"], "iterations": len(fit["iterations"]),
            "_params": {p["id"]: p["value"] for p in fit["model"]["parameters"]},
            "_omega": fit["model"]["random_effects"][0]["covariance"]}


def ferx_once(case, mapping, method, tmp, tag):
    model_path = Path(tmp) / f"{tag}.dense.ferx"
    model_path.write_bytes(dense_omega((case / "ferx/model.ferx").read_text()).encode())
    env = {**ONE_THREAD, "FERX_METHOD": METHODS[method]["ferx"]}
    ode_tol = ["1e-8", "1e-10"] if mapping.get("tolerance_class", "").startswith("ode") else []
    t0 = time.perf_counter()
    try:
        res = subprocess.run([str(FERX_FIT), str(model_path), str(case / "ferx/data.csv"), FERX_OPTIMIZER, *ode_tol],
                             capture_output=True, text=True, env=env, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"failed": True, "reason": f"timeout after {TIMEOUT}s", "wall_seconds": float(TIMEOUT)}
    wall = time.perf_counter() - t0
    k = res.stdout.find("{")
    if res.returncode != 0 or k < 0:
        return {"failed": True, "reason": (res.stderr.strip().splitlines() or ["no JSON"])[-1][:240], "wall_seconds": wall}
    doc = json.loads(res.stdout[k:])
    if "error" in doc:
        return {"failed": True, "reason": str(doc["error"])[:240], "wall_seconds": wall}
    params = {p["mantra"]: doc["theta"][p["ferx"]["theta"]] for p in mapping["parameters"] if "theta" in p["ferx"]}
    for p in mapping["parameters"]:
        if "sigma" in p["ferx"]:
            params[p["mantra"]] = doc["sigma"][p["ferx"]["sigma"]]
    return {"failed": False, "wall_seconds": wall, "converged": doc["converged"], "iterations": doc["n_iterations"],
            "_params": params, "_omega": doc["omega"]}


def arm(case, template, mapping, method, tool, tmp):
    runs = []
    for r in range(REPEATS):
        tag = f"{case.name}.{method}.{tool}.{r}"
        one = mantra_once(case, template, mapping, method, tmp, tag) if tool == "mantra" else ferx_once(case, mapping, method, tmp, tag)
        runs.append(one)
        if one["failed"]:
            break
    last = runs[-1]
    row = {"case": case.name, "method": method, "tool": tool, "repeats": len(runs),
           "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs),
           "wall_seconds": [round(r["wall_seconds"], 4) for r in runs], "failed": last["failed"]}
    if last["failed"]:
        row["reason"] = last["reason"]
        return row
    row.update(converged=last["converged"], iterations=last["iterations"],
               rescored_objective=rescore(case, template, mapping, method, last["_params"], last["_omega"], tmp, f"{case.name}.{method}.{tool}"))
    return row


def main():
    rows = []
    with tempfile.TemporaryDirectory(prefix="bench_lower_laplace_") as tmp:
        for name in ONLY or CASES:
            case = ferx / "cases" / name
            mapping = json.loads((case / "mapping.json").read_text())
            template = json.loads((case / "mantra/model.template.json").read_text())
            for method, spec in METHODS.items():
                for tool in ("mantra", "ferx"):
                    if tool == "ferx" and spec["ferx"] is None:
                        continue
                    row = arm(case, template, mapping, method, tool, tmp)
                    rows.append(row)
                    if tool == "mantra" and method == "laplace" and name in DEFAULT_BACKEND_CASES:
                        rows.append(arm(case, template, mapping, "laplace@default-backend", tool, tmp))
                    print(f"{name:30s} {method:8s} {tool:6s} {row['median_wall_seconds']:8.2f}s "
                          f"{'FAILED ' + row.get('reason', '') if row['failed'] else ('conv' if row['converged'] else 'not-conv')}", flush=True)
    # The gap of each tool's re-scored objective to the better of the pair, per case and method.
    for r in rows:
        pair = [x["rescored_objective"] for x in rows if x["case"] == r["case"]
                and x["method"].split("@")[0] == r["method"].split("@")[0]
                and x.get("rescored_objective") is not None]
        if r.get("rescored_objective") is not None and pair:
            r["gap_to_best_nats"] = r["rescored_objective"] - min(pair)
    out = {"schema": "mantra.lower-laplace-timing/v1", "repeats": REPEATS, "threads": 1, "ferx_optimizer": FERX_OPTIMIZER,
           "host": os.uname().machine + " " + os.uname().sysname, "rows": rows}
    (ferx / "reports/lower_laplace_timing.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print(f"wrote reports/lower_laplace_timing.json ({len(rows)} arms)")


if __name__ == "__main__":
    main()
