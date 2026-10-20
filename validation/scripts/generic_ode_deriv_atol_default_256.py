#!/usr/bin/env python3
"""Gate C of issue #256: the derivative-slot absolute tolerance (`--generic-ode-deriv-atol-factor`), evidence for a new default.

Usage: generic_ode_deriv_atol_default_256.py REPO_ROOT NEW_BIN [--previous-bin BIN] [--repeats 3] [--tag deriv_atol_default_256]
                                              [--convergence] [--convergence-factors 1,1e4] [--tables-only]

One binary carries the knob, so the previous behaviour is the same binary at factor 1 (identity point: the derivative slots get
`atol`, exactly the vector every solve used before). With --previous-bin (the build of the commit before the factor) factor 1 is
also checked to reproduce its objective trace bit for bit.

For each FeRx-comparison `generic_ode` case (`warfarin_ode_laplace`, `mm_oral_ode`) at two starting points (`init_eta0`, the
benchmark point, and `perturbed_eta0`, the perturbed start of the #250 cells) and each optimizer (`rtr`, `lbfgs`), `mantra fit`
(one thread, 300 iterations) runs at factor 1 (reference), 1e3 and 1e4 (derivative atol 1e-7 and 1e-6) and reports wall time (median
of --repeats alternating runs at the benchmark point, one run at the perturbed point), iterations, objective shift against factor 1
(gate: 3e-6 nats, as gate C), max relative parameter deviation, per-order solver counts, and a noise reference (rtol 1e-9 against
1e-8 at factor 1).

With --convergence: a grid of (rtol, atol) tightened together, 1e-8/1e-10, 1e-9/1e-11, 1e-10/1e-12, each at factor 1 and 1e4, against a
tight reference fit (1e-11/1e-13, factor 1), `rtr`, benchmark point. If the factor were a hidden accuracy cap the shift at factor 1e4
would stop shrinking while the factor 1 shift keeps shrinking.

Writes validation/generic_ode_speed/reports/<tag>.json, <tag>_tables.md and <tag>.png (and <tag>_convergence.png).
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
ap.add_argument("new")
ap.add_argument("--previous-bin")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tag", default="deriv_atol_default_256")
ap.add_argument("--convergence", action="store_true")
ap.add_argument("--factors", default="1,1e3,1e4", help="comma-separated factors; the first is the reference and must be 1")
ap.add_argument("--convergence-factors", default="1,1e4", help="factors of the --convergence grid")
ap.add_argument("--tables-only", action="store_true")
args = ap.parse_args()
root = Path(args.root).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

CASES = ["warfarin_ode_laplace", "mm_oral_ode"]
OPTIMIZERS = ["rtr", "lbfgs"]
POINTS = [("init_eta0", 0), ("perturbed_eta0", 2)]
FACTORS = [float(x) for x in args.factors.split(",")]
CONVERGENCE_FACTORS = [float(x) for x in args.convergence_factors.split(",")]
assert FACTORS[0] == 1.0
OBJECTIVE_GATE = 3e-6
rep = root / "validation/generic_ode_speed/reports"


def prepare(case_name, point_index, tmp):
    case = root / "validation/ferx/cases" / case_name
    template = json.loads((case / "mantra/model.template.json").read_text())
    point = json.loads((case / "points.json").read_text())[point_index]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    path = tmp / f"{case_name}_{point_index}.model.json"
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
    dev = 0.0
    for key, x in a["params"].items():
        y = b["params"][key]
        scale = abs(x) if abs(x) >= 1e-6 else 1.0
        dev = max(dev, abs(x - y) / scale)
    common = min(len(a["trace"]), len(b["trace"]))
    return {"objective_shift": b["objective"] - a["objective"], "max_param_dev": dev,
            "max_trace_diff": max((abs(p - q) for p, q in zip(a["trace"][:common], b["trace"][:common])), default=0.0),
            "iterations": [len(a["trace"]), len(b["trace"])]}


def fx(f):
    return ("--generic-ode-deriv-atol-factor", repr(f))


report_path = rep / f"{args.tag}.json"
if args.tables_only:
    report = json.loads(report_path.read_text())
else:
    rows, identity, convergence = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case_name in CASES:
            for point_name, point_index in POINTS:
                model, events = prepare(case_name, point_index, tmp)
                for optimizer in OPTIMIZERS:
                    repeats = args.repeats if point_index == 0 else 1
                    walls = {f: [] for f in FACTORS}
                    results = {}
                    for _ in range(repeats):
                        for f in FACTORS:
                            wall, result = run(args.new, model, events, optimizer, tmp, fx(f))
                            walls[f].append(wall)
                            results[f] = result
                    _, tight = run(args.new, model, events, optimizer, tmp, (*fx(1.0), "--generic-ode-rtol", "1e-9"))
                    if args.previous_bin and point_index == 0:
                        _, prev = run(args.previous_bin, model, events, optimizer, tmp)
                        identity.append({"case": case_name, "optimizer": optimizer,
                                         "trace_bitwise_equal": prev["trace"] == results[1.0]["trace"],
                                         "params_bitwise_equal": prev["params"] == results[1.0]["params"],
                                         "counts_equal": prev["counts"] == results[1.0]["counts"]})
                    base = statistics.median(walls[1.0])
                    for f in FACTORS:
                        med = statistics.median(walls[f])
                        row = {"case": case_name, "point": point_name, "optimizer": optimizer, "factor": f,
                               "median_s": round(med, 2), "walls_s": [round(w, 2) for w in walls[f]],
                               "change_percent": round(100 * (med / base - 1), 1),
                               "vs_factor_1": compare(results[1.0], results[f]), "counts": results[f]["counts"],
                               "rtol_1e-9_vs_1e-8": compare(results[1.0], tight)}
                        rows.append(row)
                        d = row["vs_factor_1"]
                        print(f"{case_name} {point_name} {optimizer} factor {f:g}: {row['median_s']} s ({row['change_percent']:+.1f}%), "
                              f"objective shift {d['objective_shift']:+.1e}, param dev {d['max_param_dev']:.1e}, "
                              f"iterations {d['iterations']}", flush=True)
        if args.convergence:
            ref = {}
            for case_name in CASES:
                model, events = prepare(case_name, 0, tmp)
                _, ref[case_name] = run(args.new, model, events, "rtr", tmp,
                                        (*fx(1.0), "--generic-ode-rtol", "1e-11", "--generic-ode-atol", "1e-13"))
                for rtol, atol in ((1e-8, 1e-10), (1e-9, 1e-11), (1e-10, 1e-12)):
                    for f in CONVERGENCE_FACTORS:
                        wall, r = run(args.new, model, events, "rtr", tmp, (*fx(f), "--generic-ode-rtol", repr(rtol),
                                                                              "--generic-ode-atol", repr(atol)))
                        c = compare(ref[case_name], r)
                        convergence.append({"case": case_name, "rtol": rtol, "atol": atol, "factor": f, "wall_s": round(wall, 2),
                                            "objective_shift": c["objective_shift"], "max_param_dev": c["max_param_dev"],
                                            "iterations": c["iterations"][1]})
                        print(f"convergence {case_name} rtol {rtol:g} factor {f:g}: shift {c['objective_shift']:+.2e} "
                              f"dev {c['max_param_dev']:.1e} {wall:.1f}s", flush=True)
    report = {"issue": 256, "stage": "gate C (derivative-slot atol factor)", "repeats": args.repeats,
              "objective_gate_nats": OBJECTIVE_GATE, "rows": rows, "identity": identity, "convergence": convergence}
    report_path.write_bytes((json.dumps(report, indent=1) + "\n").encode())

rows, identity, convergence = report["rows"], report["identity"], report["convergence"]
lines = ["| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | "
         "max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    d, t = r["vs_factor_1"], r["rtol_1e-9_vs_1e-8"]
    lines.append(f"| {r['case']} | {r['point']} | {r['optimizer']} | {r['factor']:g} ({r['factor'] * 1e-10:.0e}) | {r['median_s']:.2f} | "
                 f"{r['change_percent']:+.1f}% | {d['iterations'][0]} / {d['iterations'][1]} | {d['objective_shift']:+.1e} | "
                 f"{d['max_param_dev']:.1e} | {d['max_trace_diff']:.1e} | {t['objective_shift']:+.1e} | {t['max_param_dev']:.1e} |")
lines += ["", "Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`:", "",
          "| case | start | optimizer | factor | value | first | second | higher |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['case']} | {r['point']} | {r['optimizer']} | {r['factor']:g} | " +
                 " | ".join(str(r["counts"][o]) for o in ("value", "first", "second", "higher")) + " |")
if identity:
    lines += ["", "Identity point (factor 1 against the build before the factor):", "",
              "| case | optimizer | objective trace bitwise | fitted model bitwise | solver counts equal |", "|---|---|---|---|---|"]
    for i in identity:
        lines.append(f"| {i['case']} | {i['optimizer']} | {i['trace_bitwise_equal']} | {i['params_bitwise_equal']} | {i['counts_equal']} |")
if convergence:
    lines += ["", "Convergence, `rtr`, benchmark point, shift against a fit at rtol 1e-11 / atol 1e-13 (factor 1):", "",
              "| case | rtol | atol | factor | objective shift (nats) | max param. dev. | wall s |", "|---|---|---|---|---|---|---|"]
    for c in convergence:
        lines.append(f"| {c['case']} | {c['rtol']:g} | {c['atol']:g} | {c['factor']:g} | {c['objective_shift']:+.2e} | "
                     f"{c['max_param_dev']:.1e} | {c['wall_s']:.1f} |")
(rep / f"{args.tag}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
cells = [(c, p, o) for c in CASES for p, _ in POINTS for o in OPTIMIZERS]
labels = [f"{c.split('_')[0]}\n{p.split('_')[0]}\n{o}" for c, p, o in cells]
bar_w = 0.8 / len(FACTORS)
for k, f in enumerate(FACTORS):
    off = (k - (len(FACTORS) - 1) / 2) * bar_w
    sel = {(r["case"], r["point"], r["optimizer"]): r for r in rows if r["factor"] == f}
    axes[0].bar([i + off for i in range(len(cells))], [sel[c]["median_s"] for c in cells], bar_w * 0.95, color=ds.SERIES[k],
                label=f"factor {f:g} (derivative atol {f * 1e-10:.0e})")
    axes[1].bar([i + off for i in range(len(cells))],
                [max(abs(sel[c]["vs_factor_1"]["objective_shift"]), 1e-16) for c in cells], bar_w * 0.95, color=ds.SERIES[k])
axes[0].set_xticks(range(len(cells)), labels, fontsize=7)
axes[0].set_ylabel("fit wall, one thread (s)")
axes[0].set_title("wall time")
axes[0].legend(fontsize=8)
axes[1].axhline(OBJECTIVE_GATE, color="k", linestyle="--", linewidth=1, label="gate C bound, 3e-6")
axes[1].set_yscale("log")
axes[1].set_xticks(range(len(cells)), labels, fontsize=7)
axes[1].set_ylabel("|objective shift| vs factor 1 (nats)")
axes[1].set_title("what the looser derivative tolerance does to the optimum")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(root / f"validation/generic_ode_speed/{args.tag}.png", dpi=130)

if convergence:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, case_name in zip(axes, CASES):
        for k, f in enumerate(CONVERGENCE_FACTORS):
            pts = [c for c in convergence if c["case"] == case_name and c["factor"] == f]
            ax.plot([c["rtol"] for c in pts], [max(abs(c["objective_shift"]), 1e-16) for c in pts], "o-", color=ds.SERIES[k],
                    label=f"factor {f:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("rtol (atol = rtol / 100)")
        ax.set_title(case_name)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("|objective shift| vs tight reference (nats)")
    fig.tight_layout()
    fig.savefig(root / f"validation/generic_ode_speed/{args.tag}_convergence.png", dpi=130)
print("wrote", report_path)
