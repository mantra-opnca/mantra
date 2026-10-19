#!/usr/bin/env python3
"""Count FeRx's ODE solves, steps and orders per outer evaluation (issue #256, item 1).

Usage: ferx_instrumented.py REPO_ROOT PATCHED_FERX_FIT [--case warfarin_ode_laplace] [--optimizer nlopt_lbfgs]

PATCHED_FERX_FIT is the `ferx_fit` binary built from a copy of the pinned FeRx (commit 4a9510f) carrying
`experiments/ferx_instrumentation.patch`: count-only hooks in `integrate_resolved_g` (every ODE integration, keyed by
jet type), at the two subject-level ODE entry points, and one cumulative `PROBE` line per outer evaluation. The
patched binary is run exactly as `bench_optimizers.py` runs the stock one (one thread, ODE tolerance 1e-8/1e-10 for
the ODE cases) and its fitted objective is compared with the stock binary's reported iteration count and objective.

Writes validation/generic_ode_speed/reports/ferx_instrumented_<case>.json.
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("binary")
ap.add_argument("--case", default="warfarin_ode_laplace")
ap.add_argument("--optimizer", default="nlopt_lbfgs")
ap.add_argument("--tol", default="1e-8,1e-10", help="ODE reltol,abstol (the benchmark's matched-to-MANTRA setting)")
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case
env = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

# The harness rewrites [fit_options]; the benchmark also splits the omega block into a dense block first.
sys_path = str(root / "validation/scripts")
import sys
sys.path.insert(0, sys_path)
import ast
_bench = (root / "validation/scripts/bench_optimizers.py").read_text()
_fn = next(n for n in ast.parse(_bench).body if isinstance(n, ast.FunctionDef) and n.name == "dense_omega")
_ns = {"re": re}
exec(ast.get_source_segment(_bench, _fn), _ns)
# the benchmark's FeRx arm estimates a dense Omega, as MANTRA does; so does this one
src = _ns["dense_omega"]((case / "ferx/model.ferx").read_text())
rtol, atol = args.tol.split(",")
tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"ferx_instr_{os.getpid()}"
tmp.mkdir(parents=True, exist_ok=True)
(tmp / "model.ferx").write_bytes(src.encode())
t0 = time.perf_counter()
proc = subprocess.run([args.binary, str(tmp / "model.ferx"), str(case / "ferx/data.csv"), args.optimizer, rtol, atol],
                      capture_output=True, text=True, env=env)
wall = time.perf_counter() - t0
out = proc.stdout
doc = json.loads(out[out.find("{"):])

probes = []
for line in proc.stderr.splitlines():
    m = re.match(r"PROBE (\{.*\})$", line)
    if m:
        probes.append(json.loads(m.group(1)))

FIELDS = ("calls", "attempted", "accepted", "rejected", "nanos")


def short(ty):
    # ferx_core::sens::dual2::Dual2<9> -> Dual2<9>; f64 stays f64
    return ty.split("::")[-1]


def diff(cur, prev):
    d = {}
    for ty, v in cur["types"].items():
        pv = prev["types"].get(ty, [0] * 5) if prev else [0] * 5
        d[short(ty)] = dict(zip(FIELDS, (a - b for a, b in zip(v, pv))))
    return {"eval": cur["eval"], "grad": cur["grad"],
            "sens_subject_calls": cur["sens_subject"] - (prev["sens_subject"] if prev else 0),
            "eta_grad_subject_calls": cur["eta_grad_subject"] - (prev["eta_grad_subject"] if prev else 0),
            "by_type": d}


per_eval = [diff(c, probes[i - 1] if i else None) for i, c in enumerate(probes)]
totals = {}
for ev in per_eval:
    for ty, v in ev["by_type"].items():
        t = totals.setdefault(ty, dict.fromkeys(FIELDS, 0))
        for f in FIELDS:
            t[f] += v[f]
report = {
    "case": args.case, "optimizer": args.optimizer, "ode_tolerance": args.tol,
    "n_outer_evals": len(per_eval), "ferx_iterations": doc.get("n_iterations"), "converged": doc.get("converged"),
    "ofv": doc.get("ofv"), "wall_seconds_instrumented": wall, "ferx_reported_wall_seconds": doc.get("wall_time_secs"),
    "totals_by_jet_type": totals, "per_eval": per_eval,
}
dest = root / "validation/generic_ode_speed/reports" / f"ferx_instrumented_{args.case}.json"
dest.write_bytes((json.dumps(report, indent=1) + "\n").encode())
print(f"{args.case}: {len(per_eval)} outer evals, ofv={doc.get('ofv')}, wall={wall:.2f}s")
for ty, t in sorted(totals.items()):
    print(f"  {ty:<14} solves={t['calls']:>7} steps/solve={t['attempted'] / max(t['calls'], 1):7.1f} "
          f"rejected={t['rejected']:>6} seconds={t['nanos'] / 1e9:7.2f}")
