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
ap.add_argument("--optimizer", default="rtr")
ap.add_argument("--extra", default="", help="extra mantra fit flags, space separated")
ap.add_argument("--tag", default="", help="suffix for the report and plot names")
ap.add_argument("--keep-sample", help="also write the raw sample(1) output here")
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
    (tmp / "model.json").write_bytes(json.dumps(template).encode())
    cmd = [str(bin_), "fit", "--generic-ode-backend", "integrator", str(tmp / "model.json"), str(case / "mantra/events.json"), "--optimizer", args.optimizer,
           "--threads", "1", "--max-iterations", "300", "--no-uncertainty",
           "--solver-telemetry", str(tmp / "tel.json"), "--output", str(tmp / "fit.json")] + args.extra.split()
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
    if args.keep_sample:
        Path(args.keep_sample).write_bytes(sample.encode())

# inclusive samples per solve-order entry point (the entry points never nest inside one another)
order_of = {"solve_ode_run_value_only": "value", "solve_ode_run": "first", "solve_ode_run_second_order": "second",
            "solve_ode_run_higher_order": "higher"}
incl = dict.fromkeys(order_of.values(), 0)
for line in sample.splitlines():
    m = re.search(r"(\d+) _RNvNtCs\w+13mantra_engine3ode\d+(solve_ode_run\w*) ", line)
    if m and m[2] in order_of:
        incl[order_of[m[2]]] += int(m[1])
total = sum(incl.values())

# inside each solve order: split the inclusive call tree by what the subtree is. A node is assigned to the first
# matching category and its subtree is not counted again; what no category claims is "other (solver glue)".
categories = [
    ("rhs tape execution", r"ode_tape_forward"),
    ("jacobian build", r"jacobian_inplace|__jacobian_updates|weighted_jacobian_decomposition"),
    ("block LU (setup + solve)", r"^_RNvX\w*13mantra_engine19shared_block_solver|shared_block_solver\d+extract_"),
]
breakdown = {o: dict.fromkeys([c for c, _ in categories] + ["other (solver glue)"], 0) for o in order_of.values()}
lines = sample.splitlines()
node_re = re.compile(r"^([ +!:|]*?)(\d+) (\S+)")
i = 0
while i < len(lines):
    m = node_re.match(lines[i])
    entry = re.search(r"13mantra_engine3ode\d+(solve_ode_run\w*)", m[3]) if m else None
    if not (m and entry and entry[1] in order_of and "(in mantra)" in lines[i]):
        i += 1
        continue
    d0, total_n, order = len(m[1]), int(m[2]), order_of[entry[1]]
    j, claimed, skip_below = i + 1, 0, None
    while j < len(lines):
        c = node_re.match(lines[j])
        if not c:
            j += 1
            continue
        dj = len(c[1])
        if dj <= d0:
            break
        if skip_below is not None and dj > skip_below:
            j += 1
            continue
        skip_below = None
        for cat, pat in categories:
            if re.search(pat, c[3]):
                breakdown[order][cat] += int(c[2])
                claimed += int(c[2])
                skip_below = dj
                break
        j += 1
    breakdown[order]["other (solver glue)"] += total_n - claimed
    i = j
bd_total = {o: sum(v.values()) for o, v in breakdown.items()}



def short(name):
    return "/".join(re.findall(r"\d+([A-Za-z_][A-Za-z0-9_]*)", name)[-2:])[:60]


def child_split(root_pat, gate):
    """Inclusive split of every `root_pat` node (whose symbol also contains `gate`) into its direct children."""
    agg, total, i = {}, 0, 0
    while i < len(lines):
        m = node_re.match(lines[i])
        if m and re.search(root_pat, m[3]) and gate in m[3] and "(in mantra)" in lines[i]:
            d0, n, j, ch = len(m[1]), int(m[2]), i + 1, 0
            total += n
            while j < len(lines):
                c = node_re.match(lines[j])
                if c:
                    if len(c[1]) <= d0:
                        break
                    if len(c[1]) - d0 == 2:
                        key = short(c[3]) or "(unnamed)"
                        agg[key] = agg.get(key, 0) + int(c[2])
                        ch += int(c[2])
                j += 1
            agg["(self)"] = agg.get("(self)", 0) + n - ch
            i = j
        else:
            i += 1
    return {k: v / total for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:6]} if total else {}


# inside the jet tape: which tape op node, and inside the jet product what
tape_ops_children = child_split(r"execute_tape_op(?!s)", "higher_order_dual")
jet_product_children = child_split(r"DualNumber\d+", "higher_order_dual")

# self time inside every leibniz_sum subtree, by function
leibniz_self, leibniz_total, i = {}, 0, 0
while i < len(lines):
    m = node_re.match(lines[i])
    if not (m and "leibniz_sum" in m[3] and "(in mantra)" in lines[i]):
        i += 1
        continue
    d0, nodes, j = len(m[1]), [(len(m[1]), int(m[2]), short(m[3]))], i + 1
    leibniz_total += int(m[2])
    while j < len(lines):
        c = node_re.match(lines[j])
        if c:
            if len(c[1]) <= d0:
                break
            nodes.append((len(c[1]), int(c[2]), short(c[3])))
        j += 1
    for k, (dk, nk, name) in enumerate(nodes):
        children = 0
        for d2, n2, _ in nodes[k + 1:]:
            if d2 <= dk:
                break
            if d2 == dk + 2:
                children += n2
        leibniz_self[name] = leibniz_self.get(name, 0) + nk - children
    i = j
leibniz_self = {k: v / leibniz_total for k, v in sorted(leibniz_self.items(), key=lambda kv: -kv[1])[:6]} if leibniz_total else {}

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
    "case": args.case, "optimizer": args.optimizer, "extra_flags": args.extra, "threads": 1, "solver_policy": "default (bdf at every order)",
    "fit_wall_seconds_with_sampler_attached": wall, "iterations": len(fit["iterations"]), "converged": fit["converged"],
    "sample_window_seconds": args.window, "sampled_solve_samples": total,
    "by_order": rows,
    "self_time_by_family": {k: v / leaf_total for k, v in sorted(leaf.items(), key=lambda kv: -kv[1])},
    "inclusive_breakdown_by_order": {o: {k: (v / bd_total[o] if bd_total[o] else None) for k, v in b.items()} for o, b in breakdown.items()},
    "higher_order_tape_op_children": tape_ops_children,
    "higher_order_jet_product_children": jet_product_children,
    "leibniz_sum_self_time": leibniz_self,
    "subject_evaluations": tel["subject_evaluations"],
    "mean_conditional_mode_iterations": tel["mean_conditional_mode_iterations"],
}
(out_dir / "reports" / f"profile_{args.case}{args.tag}.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())

import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))
orders = [r["order"] for r in rows]
axes[0].bar(orders, [r["solves"] for r in rows], color=ds.SERIES[0])
axes[0].set_yscale("log")
axes[0].set_title("solves by order")
axes[1].bar(orders, [100 * r["sampled_time_share"] for r in rows], color=ds.SERIES[1])
axes[1].set_title("share of sampled time (%)")
axes[2].bar(orders, [r["cost_per_step_vs_value"] for r in rows], color=ds.SERIES[2])
axes[2].set_yscale("log")
axes[2].set_title("time per BDF step, relative to value-only")
bottom = [0.0] * len(orders)
for k, (cat, col) in enumerate(zip(list(breakdown["value"]), ds.SERIES)):
    vals = [100 * breakdown[o][cat] / bd_total[o] if bd_total[o] else 0.0 for o in orders]
    axes[3].bar(orders, vals, bottom=bottom, color=col, label=cat)
    bottom = [b + v for b, v in zip(bottom, vals)]
axes[3].set_title("inside each solve: share of inclusive time (%)")
axes[3].legend(fontsize=7)
for ax in axes:
    ax.grid(axis="y")
fig.tight_layout()
fig.savefig(out_dir / f"profile_{args.case}{args.tag}.png", dpi=130)
print(json.dumps(report, indent=2))
