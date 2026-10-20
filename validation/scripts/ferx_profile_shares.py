#!/usr/bin/env python3
"""Where FeRx's `nlopt_lbfgs` fit spends its time (issue #256, item 1): a sampled profile of the stock harness.

Usage: ferx_profile_shares.py REPO_ROOT FERX_FIT [--case warfarin_ode_laplace] [--keep-sample FILE]

Runs `ferx_fit` (the pinned FeRx, commit 4a9510f; the instrumented build is count-only and was measured to cost nothing
visible) one thread, ODE tolerance 1e-8/1e-10, dense Omega as the benchmark does, samples it with macOS `sample(1)` at 1 ms,
and attributes inclusive samples under the outer objective callback to:

  inner search / value-only line search    f64 `integrate_resolved_g` under `backtracking_line_search`
  inner search / Dual1 mode gradient        `ode_subject_eta_grad`
  inner search / Dual2 Hessian seed         `ode_subject_sensitivities` under the EBE search
  population gradient / log|H| finite diff  `subject_h_inner_dx` (the 1 + 2 n_eta second-order jets)
  population gradient / other Dual2 jets    every other `ode_subject_sensitivities` under the population evaluation
  other                                     whatever is left in the callback (linear algebra, bookkeeping)

Shares are good to a few points (a statistical profiler). Writes validation/generic_ode_speed/reports/ferx_profile_<case>.json.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("binary")
ap.add_argument("--case", default="warfarin_ode_laplace")
ap.add_argument("--keep-sample")
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case

import ast

bench = (root / "validation/scripts/bench_optimizers.py").read_text()
fn = next(n for n in ast.parse(bench).body if isinstance(n, ast.FunctionDef) and n.name == "dense_omega")
ns = {"re": re}
exec(ast.get_source_segment(bench, fn), ns)
env = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "m.ferx").write_bytes(ns["dense_omega"]((case / "ferx/model.ferx").read_text()).encode())
    proc = subprocess.Popen([args.binary, str(tmp / "m.ferx"), str(case / "ferx/data.csv"), "nlopt_lbfgs", "1e-8", "1e-10"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    import time
    time.sleep(0.3)
    subprocess.run(["sample", str(proc.pid), "60", "1", "-file", str(tmp / "s.txt")], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    proc.wait()
    lines = (tmp / "s.txt").read_text().splitlines()
    if args.keep_sample:
        Path(args.keep_sample).write_bytes("\n".join(lines).encode())

node = re.compile(r"^([ +!:|]*?)(\d+) (\S+)")
root_i = next(i for i, l in enumerate(lines) if "optimize_nlopt_onces3_0B7_" in l and "(in ferx_fit)" in l)
d0 = len(node.match(lines[root_i])[1])
total = int(node.match(lines[root_i])[2])

# Walk the subtree; a node is claimed by the first matching category on the way down and its subtree is not counted again.
CATS = [
    ("population gradient / log|H| finite difference", r"subject_h_inner_dx"),
    ("inner search / Dual1 mode gradient", r"ode_subject_eta_grad"),
    ("inner search / Dual2 Hessian seed", r"ode_subject_sensitivities"),  # reached only under the EBE search once the two above are removed
    ("inner search / value-only line search", r"backtracking_line_search"),
]
agg = dict.fromkeys([c for c, _ in CATS] + ["population gradient / other Dual2 jets", "other"], 0)
# A Dual2 jet counts as "population" when it sits under the AGQ population evaluation, as "inner search" under the EBE search.
region = None
agg2 = dict.fromkeys(agg, 0)
skip_below = None
for l in lines[root_i + 1:]:
    m = node.match(l)
    if not m:
        continue
    d = len(m[1])
    if d <= d0:
        break
    if "agq_population_evaluate_impl" in m[3]:
        region = ("pop", d)
    elif "run_inner_loop_warm_map_impl" in m[3]:
        region = ("inner", d)
    if region and d <= region[1] and not ("agq_population_evaluate_impl" in m[3] or "run_inner_loop_warm_map_impl" in m[3]):
        region = None
    if skip_below is not None and d > skip_below:
        continue
    skip_below = None
    sym = m[3]
    for cat, pat in CATS:
        if re.search(pat, sym):
            name = cat
            if cat == "inner search / Dual2 Hessian seed" and region and region[0] == "pop":
                name = "population gradient / other Dual2 jets"
            agg2[name] += int(m[2])
            skip_below = d
            break
agg2["other"] = total - sum(v for k, v in agg2.items() if k != "other")
report = {"case": args.case, "tool": "ferx-core 4a9510f (nlopt_lbfgs, 1 thread, ode tol 1e-8/1e-10)", "callback_samples": total,
          "samples_ms": total, "shares": {k: v / total for k, v in agg2.items()}, "samples": agg2}
dest = root / "validation/generic_ode_speed/reports" / f"ferx_profile_{args.case}.json"
dest.write_bytes((json.dumps(report, indent=1) + "\n").encode())
for k, v in sorted(agg2.items(), key=lambda kv: -kv[1]):
    print(f"{v / total:6.1%}  {k}")
