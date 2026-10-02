#!/usr/bin/env python3
"""Where a generic_ode fit spends its time (issue #253): solver telemetry plus a sampled profile of one fit.

Usage: generic_ode_speed_profile.py REPO_ROOT [--case warfarin_ode_laplace] [--window 60]

Runs `mantra fit` (default policy, rtr, one thread) on a validation/ferx case from its starting point, writes the
solver telemetry, samples the process with macOS `sample(1)` for --window seconds, and attributes inclusive samples
to the solve order that owns them. Writes validation/generic_ode_speed/reports/profile_<case>.json and a plot.
Needs a `--profile profiling` build of mantra-cli (symbols); `just generic-ode-speed-profile` builds it.

The sampled share is a window over the front of the fit, not the whole fit, and `sample` is a statistical profiler:
shares are good to a few points, not to the decimal.
"""
import argparse
import copy
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--case", default="warfarin_ode_laplace")
ap.add_argument("--window", type=int, default=60)
args = ap.parse_args()
root = Path(args.root).resolve()
case = root / "validation/ferx/cases" / args.case
bin_ = root / "target/profiling/mantra"
out_dir = root / "validation/generic_ode_speed"
(out_dir / "reports").mkdir(parents=True, exist_ok=True)

template = json.loads((case / "mantra/model.template.json").read_text())
point = json.loads((case / "points.json").read_text())[0]
sm = template["scientific_model"]
for p in sm["parameters"]:
    if p["id"] in point["mantra"]["parameters"]:
        p["value"] = point["mantra"]["parameters"][p["id"]]
sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "model.json").write_text(json.dumps(template))
    cmd = [str(bin_), "fit", str(tmp / "model.json"), str(case / "mantra/events.json"), "--optimizer", "rtr",
           "--threads", "1", "--max-iterations", "300", "--no-uncertainty",
           "--solver-telemetry", str(tmp / "tel.json"), "--output", str(tmp / "fit.json")]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    subprocess.run(["sample", str(proc.pid), str(args.window), "5", "-file", str(tmp / "sample.txt")],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.wait()
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.exit("mantra fit failed")
    tel = json.loads((tmp / "tel.json").read_text())
    fit = json.loads((tmp / "fit.json").read_text())
    sample = (tmp / "sample.txt").read_text()

# inclusive samples per solve-order entry point (the entry points never nest inside one another)
order_of = {"solve_ode_run_value_only": "value", "solve_ode_run": "first", "solve_ode_run_second_order": "second",
            "solve_ode_run_higher_order": "higher"}
incl = dict.fromkeys(order_of.values(), 0)
for line in sample.splitlines():
    m = re.search(r"(\d+) _RNvNtCs\w+13mantra_engine3ode\d+(solve_ode_run\w*) ", line)
    if m and m[2] in order_of:
        incl[order_of[m[2]]] += int(m[1])
total = sum(incl.values())

# leaf (self) time by code family, busy threads only
leaf = {}
top = sample.split("Sort by top of stack")[1] if "Sort by top of stack" in sample else ""
for line in top.splitlines():
    m = re.match(r"\s+(.*?)\s+\(in (.*?)\)\s+(\d+)$", line)
    if not m or "cvwait" in m[1]:
        continue
    name, lib, n = m[1], m[2], int(m[3])
    if re.search(r"tensor|higher_order_dual|Grading", name):
        fam = "jet tensor indexing/products"
    elif "malloc" in lib or "free" in name:
        fam = "allocation"
    elif "execute_tape" in name:
        fam = "tape execution"
    elif re.search(r"diffsol|shared_block|nalgebra|faer", name):
        fam = "solver / linear algebra"
    else:
        fam = "other"
    leaf[fam] = leaf.get(fam, 0) + n
leaf_total = sum(leaf.values())

rows = []
by = {o["order"]: o for o in tel["by_order"]}
for order in ("value", "first", "second", "higher"):
    o = by[order]
    share = incl[order] / total
    rows.append({
        "order": order, "solves": o["solves"], "steps": o["steps"],
        "mean_steps_per_solve": o["mean_steps_per_solve"],
        "mean_augmented_state_width": o["mean_augmented_state_width"],
        "error_test_failures": o["error_test_failures"],
        "sampled_time_share": share,
        "relative_cost_per_step": (share / o["steps"]) if o["steps"] else None,
    })
base = rows[0]["relative_cost_per_step"]
for r in rows:
    r["cost_per_step_vs_value"] = r["relative_cost_per_step"] / base
    del r["relative_cost_per_step"]

report = {
    "case": args.case, "optimizer": "rtr", "threads": 1, "solver_policy": "default (bdf at every order)",
    "fit_wall_seconds_with_sampler_attached": wall, "iterations": len(fit["iterations"]), "converged": fit["converged"],
    "sample_window_seconds": args.window, "sampled_solve_samples": total,
    "by_order": rows,
    "self_time_by_family": {k: v / leaf_total for k, v in sorted(leaf.items(), key=lambda kv: -kv[1])},
    "subject_evaluations": tel["subject_evaluations"],
    "mean_conditional_mode_iterations": tel["mean_conditional_mode_iterations"],
}
(out_dir / "reports" / f"profile_{args.case}.json").write_text(json.dumps(report, indent=2) + "\n")

import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
orders = [r["order"] for r in rows]
axes[0].bar(orders, [r["solves"] for r in rows], color=ds.SERIES[0])
axes[0].set_yscale("log")
axes[0].set_title("solves by order")
axes[1].bar(orders, [100 * r["sampled_time_share"] for r in rows], color=ds.SERIES[1])
axes[1].set_title("share of sampled time (%)")
axes[2].bar(orders, [r["cost_per_step_vs_value"] for r in rows], color=ds.SERIES[2])
axes[2].set_yscale("log")
axes[2].set_title("time per BDF step, relative to value-only")
for ax in axes:
    ax.grid(axis="y")
fig.tight_layout()
fig.savefig(out_dir / f"profile_{args.case}.png", dpi=130)
print(json.dumps(report, indent=2))
