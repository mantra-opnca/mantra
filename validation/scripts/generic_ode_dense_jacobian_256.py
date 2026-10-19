#!/usr/bin/env python3
"""Stage 4 of gate D (issue #256): the dense-Jacobian `J s` in the first-order solve changes bits, so the evidence is a tolerance.

Usage: generic_ode_dense_jacobian_256.py REPO_ROOT BASELINE_BIN NEW_BIN [--repeats 3] [--tag dense_jacobian_256]

Stages 1 to 3 were bit-identical and `generic_ode_stage1_invariance.py` compared every bit. Stage 4 replaces the `jac` closure's
width-1 tape pass (a tangent propagated through the expression graph) by a dense `n x n` Jacobian from one wider pass times the
vector diffsol hands over, which rounds differently, so a fit is not expected to reproduce bit for bit. This runs `mantra fit`
(one thread, 300 iterations, as the earlier stages) with the stage 3 binary and the stage 4 binary on the two FeRx-comparison
`generic_ode` cases under `lbfgs` and `rtr`, and reports

* the final objective shift (new minus baseline, nats), the largest per-iteration objective difference, and the largest relative
  parameter deviation (every numeric leaf of the fitted model, as `generic_ode_deriv_atol.py` measures it),
* iterations and the solver telemetry counts per order (solves, steps, Newton iterations, linear-solver setups), both builds,
* wall time, the median of --repeats alternating runs,
* a noise reference: the baseline binary at `--generic-ode-rtol 1e-9` against itself at the default 1e-8, one fit each. A change
  to rounding is acceptable when the optimum moves by far less than the solver tolerance already moves it.

Writes validation/generic_ode_speed/reports/<tag>.json, <tag>_tables.md and <tag>.png.
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("baseline")
ap.add_argument("new")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tag", default="dense_jacobian_256")
ap.add_argument("--tables-only", action="store_true", help="rebuild the tables and plot from the existing report; runs no fits")
args = ap.parse_args()
root = Path(args.root).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
OPTIMIZERS = ["lbfgs", "rtr"]
OBJECTIVE_GATE = 3e-6  # nats, the bound gate C (README 5.2) judged a looser derivative tolerance against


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


def leaves(node, path=""):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from leaves(v, f"{path}[{i}]")


def run(binary, model, events, optimizer, tmp, extra=()):
    out, tel = tmp / "fit.json", tmp / "tel.json"
    cmd = [str(binary), "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", optimizer, "--threads", "1",
           "--max-iterations", "300", "--no-uncertainty", "--solver-telemetry", str(tel), "--output", str(out), *extra]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if res.returncode:
        sys.exit(f"mantra fit failed: {res.stderr[-300:]}")
    fit = json.loads(out.read_text())
    telemetry = json.loads(tel.read_text())
    counts = {o["order"]: [o["solves"], o["steps"], o["newton_iterations"], o["linear_solver_setups"]]
              for o in telemetry["by_order"]}
    return wall, {"objective": fit["objective"], "trace": [it["objective"] for it in fit["iterations"]],
                  "params": dict(leaves(fit["model"])), "counts": counts}


def compare(a, b):
    """Deviation of fit `b` from reference `a`."""
    dev = 0.0
    for key, x in a["params"].items():
        y = b["params"][key]
        scale = abs(x) if abs(x) >= 1e-6 else 1.0
        dev = max(dev, abs(x - y) / scale)
    common = min(len(a["trace"]), len(b["trace"]))
    return {"objective_shift": b["objective"] - a["objective"], "max_param_dev": dev,
            "max_trace_diff": max((abs(p - q) for p, q in zip(a["trace"][:common], b["trace"][:common])), default=0.0),
            "iterations": [len(a["trace"]), len(b["trace"])]}


rows = []
if args.tables_only:
    rows = json.loads((root / f"validation/generic_ode_speed/reports/{args.tag}.json").read_text())["rows"]
else:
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
                _, tight = run(args.baseline, model, events, optimizer, tmp, ("--generic-ode-rtol", "1e-9"))
                row = {"case": case_name, "optimizer": optimizer,
                       "dense_vs_baseline": compare(results["baseline"], results["new"]),
                       "rtol_1e-9_vs_1e-8": compare(results["baseline"], tight),
                       "baseline_wall_s": [round(w, 2) for w in walls["baseline"]],
                       "new_wall_s": [round(w, 2) for w in walls["new"]],
                       "baseline_median_s": round(statistics.median(walls["baseline"]), 2),
                       "new_median_s": round(statistics.median(walls["new"]), 2),
                       "baseline_counts": results["baseline"]["counts"], "new_counts": results["new"]["counts"],
                       "baseline_objective": results["baseline"]["objective"], "new_objective": results["new"]["objective"]}
                row["change_percent"] = round(100 * (row["new_median_s"] / row["baseline_median_s"] - 1), 1)
                rows.append(row)
                d = row["dense_vs_baseline"]
                print(f"{case_name} {optimizer}: {row['baseline_median_s']} s -> {row['new_median_s']} s ({row['change_percent']:+.1f}%), "
                      f"objective shift {d['objective_shift']:+.1e}, param dev {d['max_param_dev']:.1e}, iterations {d['iterations']}",
                      flush=True)


report = {"issue": 256, "stage": "gate D, stage 4 (dense Jacobian J s)", "repeats": args.repeats,
          "objective_gate_nats": OBJECTIVE_GATE,
          "all_within_gate": all(abs(r["dense_vs_baseline"]["objective_shift"]) <= OBJECTIVE_GATE for r in rows), "rows": rows}
rep = root / "validation/generic_ode_speed/reports"
rep = root / "validation/generic_ode_speed/reports"
if not args.tables_only:
    (rep / f"{args.tag}.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())

lines = ["| case | optimizer | baseline s | now s | change | iterations (base / now) | objective shift (nats) | max param. dev. | "
         "max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. | rtol 1e-9 per-iteration diff |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    d, t = r["dense_vs_baseline"], r["rtol_1e-9_vs_1e-8"]
    lines.append(f"| {r['case']} | {r['optimizer']} | {r['baseline_median_s']:.2f} | {r['new_median_s']:.2f} | {r['change_percent']:+.1f}% | "
                 f"{d['iterations'][0]} / {d['iterations'][1]} | {d['objective_shift']:+.1e} | {d['max_param_dev']:.1e} | "
                 f"{d['max_trace_diff']:.1e} | {t['objective_shift']:+.1e} | {t['max_param_dev']:.1e} | {t['max_trace_diff']:.1e} |")
lines += ["", "Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`, baseline then now:", "",
          "| case | optimizer | order | baseline | now |", "|---|---|---|---|---|"]
for r in rows:
    for order in ("value", "first", "second", "higher"):
        lines.append(f"| {r['case']} | {r['optimizer']} | {order} | {r['baseline_counts'][order]} | {r['new_counts'][order]} |")
(rep / f"{args.tag}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
labels = [f"{r['case'].split('_')[0]}\n{r['optimizer']}" for r in rows]
x = range(len(rows))
axes[0].bar([i - 0.2 for i in x], [r["baseline_median_s"] for r in rows], 0.4, color=ds.SERIES[0], label="stage 3 (tape `J s`)")
axes[0].bar([i + 0.2 for i in x], [r["new_median_s"] for r in rows], 0.4, color=ds.SERIES[1], label="stage 4 (dense `J s`)")
axes[0].set_xticks(list(x), labels)
axes[0].set_ylabel("fit wall, one thread (s)")
axes[0].set_title("wall time (median of %d)" % args.repeats)
axes[0].legend()
floor = 1e-16
axes[1].bar([i - 0.2 for i in x], [max(abs(r["dense_vs_baseline"]["objective_shift"]), floor) for r in rows], 0.4,
            color=ds.SERIES[1], label="dense `J s` vs stage 3")
axes[1].bar([i + 0.2 for i in x], [max(abs(r["rtol_1e-9_vs_1e-8"]["objective_shift"]), floor) for r in rows], 0.4,
            color=ds.SERIES[2], label="rtol 1e-9 vs 1e-8 (solver noise)")
axes[1].axhline(OBJECTIVE_GATE, color="k", linestyle="--", linewidth=1, label="gate C bound, 3e-6")
axes[1].set_yscale("log")
axes[1].set_xticks(list(x), labels)
axes[1].set_ylabel("|objective shift| (nats)")
axes[1].set_title("what the rounding change does to the optimum")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / f"validation/generic_ode_speed/{args.tag}.png", dpi=130)
print("wrote", rep / f"{args.tag}.json")

# Which closure the first-order solve's tape passes come from, stage 3 against stage 4 (generic_ode_first_order_closures.py), and the
# first-order share of solve time from the `rtr` profiles. Skipped when the profile reports are not there.
CLOSURES = ["rhs", "jac", "sens (batched columns)"]
try:
    before_c = json.loads((rep / "first_order_closures_stage3_256.json").read_text())["cases"]
    after_c = json.loads((rep / "first_order_closures_stage4_256.json").read_text())["cases"]
except FileNotFoundError:
    sys.exit(0)


def first_share(case, tag):
    p = json.loads((rep / f"profile_{case}_{tag}_rtr.json").read_text())
    return next(x["sampled_time_share"] for x in p["by_order"] if x["order"] == "first")


extra = ["", "| case | build | tape share of first-order solve | " + " | ".join(CLOSURES) + " | first-order share of `rtr` solve time |",
         "|---|---|---|" + "---|" * len(CLOSURES) + "---|"]
fig2, ax2 = plt.subplots(figsize=(7.5, 4.2))
cases = list(after_c)
for k, (build, data, tag) in enumerate((("stage 3", before_c, "stage3_256"), ("stage 4", after_c, "stage4_256"))):
    bottoms = [0.0] * len(cases)
    for ci, closure in enumerate(CLOSURES):
        vals = [100 * data[c]["tape_share_by_closure"].get(closure, 0.0) * data[c]["tape_share_of_first_order_solve"] for c in cases]
        ax2.bar([i + (k - 0.5) * 0.4 for i in range(len(cases))], vals, 0.38, bottom=bottoms, color=ds.SERIES[ci % len(ds.SERIES)],
                label=closure if k == 0 else None)
        bottoms = [a + b for a, b in zip(bottoms, vals)]
    for c in cases:
        d = data[c]
        extra.append(f"| {c} | {build} | {100 * d['tape_share_of_first_order_solve']:.0f}% | " + " | ".join(
            f"{100 * d['tape_share_by_closure'].get(closure, 0.0):.0f}%" for closure in CLOSURES) +
            f" | {100 * first_share(c, tag):.0f}% |")
ax2.set_xticks(range(len(cases)), [c.split("_")[0] for c in cases])
ax2.set_ylabel("% of first-order solve samples (rtr)")
ax2.set_title("first-order tape passes by closure (left bar stage 3, right stage 4)")
ax2.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig2.tight_layout()
fig2.savefig(root / f"validation/generic_ode_speed/{args.tag}_closures.png", dpi=130)
(rep / f"{args.tag}_tables.md").write_bytes(((rep / f"{args.tag}_tables.md").read_text() + "\n".join(extra) + "\n").encode())
print("\n".join(extra))
