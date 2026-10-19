#!/usr/bin/env python3
"""Stage 1 of gate D (issue #256): the interpreter fixes change wall time and nothing else.

Usage: generic_ode_stage1_invariance.py REPO_ROOT BASELINE_BIN NEW_BIN [--repeats 3] [--tag stage1_256] [--label "gate D, stage 1"]

Runs `mantra fit` (one thread, 300 iterations) with a baseline binary and a new one on the two FeRx-comparison
`generic_ode` cases under `lbfgs` and `rtr`, and compares everything the change must not move, bit for bit:

* the per-iteration objective and gradient-norm trace and the final objective (compared as the exact decimal `repr`),
* the fitted model's parameter values, covariance and residual parameters,
* the solver telemetry counts per solve order (solves, steps, Newton iterations, linear-solver setups).

A change that altered any floating-point expression (the owned jet operations, the recycled-slot constants, the
reusable state leaves) would flip a bit somewhere in a fit this long. Wall time is the median of --repeats runs of
each binary, alternating, one thread, on a quiet machine; it is the only quantity expected to differ.

The baseline binary is a release `mantra` built from the commit before the stage (27727328):

    git worktree add /tmp/mantra-baseline 27727328 && (cd /tmp/mantra-baseline && cargo build --release -p mantra-cli)

Writes validation/generic_ode_speed/reports/<tag>_invariance.json (default tag stage1_256; stage 2 of gate D reuses this
script with --tag stage2_256 and a baseline built from the last stage-1 commit, 3d8a5a39).
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("baseline")
ap.add_argument("new")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tag", default="stage1_256")
ap.add_argument("--label", default="gate D, stage 1")
args = ap.parse_args()
root = Path(args.root).resolve()
CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
OPTIMIZERS = ["lbfgs", "rtr"]


def prepare(case_name, tmp):
    case = root / "validation/ferx/cases" / case_name
    template = json.loads((case / "mantra/model.template.json").read_text())
    point = json.loads((case / "points.json").read_text())[0]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    path = tmp / f"{case_name}.model.json"
    path.write_bytes(json.dumps(template).encode())
    return path, case / "mantra/events.json"


def run(binary, model, events, optimizer, tmp):
    out, tel = tmp / "fit.json", tmp / "tel.json"
    cmd = [str(binary), "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", optimizer, "--threads", "1",
           "--max-iterations", "300", "--no-uncertainty", "--solver-telemetry", str(tel), "--output", str(out)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if res.returncode:
        sys.exit(f"mantra fit failed: {res.stderr[-300:]}")
    fit = json.loads(out.read_text())
    telemetry = json.loads(tel.read_text())
    counts = {o["order"]: [o["solves"], o["steps"], o["newton_iterations"], o["linear_solver_setups"]]
              for o in telemetry["by_order"]}
    trace = [[repr(it["objective"]), repr(it["gradient_norm"])] for it in fit["iterations"]]
    return wall, {"final_objective": repr(fit["objective"]), "objective_trace": trace,
                  "model": json.dumps(fit["model"], sort_keys=True), "telemetry_counts": counts}


rows = []
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for case_name in CASES:
        model, events = prepare(case_name, tmp)
        for optimizer in OPTIMIZERS:
            walls = {"baseline": [], "new": []}
            results = {}
            for _ in range(args.repeats):
                for label, binary in (("baseline", args.baseline), ("new", args.new)):
                    wall, result = run(binary, model, events, optimizer, tmp)
                    walls[label].append(wall)
                    results[label] = result
            same = {key: results["baseline"][key] == results["new"][key] for key in results["new"]}
            rows.append({
                "case": case_name, "optimizer": optimizer,
                "iterations": len(results["new"]["objective_trace"]),
                "final_objective": results["new"]["final_objective"],
                "identical": same, "bitwise_identical": all(same.values()),
                "baseline_wall_s": [round(w, 2) for w in walls["baseline"]],
                "new_wall_s": [round(w, 2) for w in walls["new"]],
                "baseline_median_s": round(statistics.median(walls["baseline"]), 2),
                "new_median_s": round(statistics.median(walls["new"]), 2),
                "change_percent": round(100 * (statistics.median(walls["new"]) / statistics.median(walls["baseline"]) - 1), 1),
                "solve_counts": results["new"]["telemetry_counts"],
            })
            print(f"{case_name} {optimizer}: identical={rows[-1]['bitwise_identical']} "
                  f"{rows[-1]['baseline_median_s']} s -> {rows[-1]['new_median_s']} s ({rows[-1]['change_percent']:+.1f}%)")

report = {"issue": 256, "stage": args.label, "repeats": args.repeats,
          "all_bitwise_identical": all(r["bitwise_identical"] for r in rows), "rows": rows}
out_path = root / f"validation/generic_ode_speed/reports/{args.tag}_invariance.json"
out_path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
print("wrote", out_path)
if not report["all_bitwise_identical"]:
    sys.exit("a fit differs between the baseline and the new binary")
