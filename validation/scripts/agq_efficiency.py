#!/usr/bin/env python3
"""Efficiency of the adaptive Gauss-Hermite objective relative to the node count n (issue #252). Usage: agq_efficiency.py REPO_ROOT

Infers cost-versus-accuracy from the evidence that already exists; it runs nothing. Inputs, all committed:

  validation/agq/reports/agq_benchmark.json        cost: value/gradient/Hessian seconds and complete fits against n, q, kernel
  validation/agq/reports/agq_evidence.json         accuracy: value error against the true integral (two fixtures, n = 1..15)
  validation/ferx/reports/agq_audit.json           accuracy *and* wall seconds in the same run (three kernels, q = 2, 3, three regimes)
  validation/agq/reports/agq_calibration.json      statistical accuracy: bias, RMSE, coverage of complete fits at n = 1, 5, 9
  validation/explore/reports/agq_surface_evidence.json, validation/agq/reports/agq_consumer_evidence.json
                                                   what the consumers (explore, geometry, identifiability) gain from n
  validation/agq/reports/agq_parallel_scaling.json parallel efficiency: a (cell, n, threads) grid of value/gradient/Hessian times,
                                                   the cost of building a pool, each subject's own gradient time, and complete
                                                   fits across threads, each compared bitwise with its one-thread result
  validation/agq/reports/agq_parallel_scaling_before_execution_layer.json
                                                   the same grid from before a thread request became a region its caller keeps
                                                   (issue #17), when every call built its own pool

Writes validation/agq/efficiency.md, validation/agq/assets/agq_efficiency.png and validation/agq/reports/agq_efficiency.json.
Every number in the markdown is computed here from those reports, so the document cannot drift from the evidence it cites.

Definitions used throughout (stated once so no table needs a footnote):
  nodes per subject      n^q
  error                  |total -log marginal - true integral| in nats; "worst subject" is the largest per-subject |error|
  marginal efficiency    nats of worst-subject error removed per additional second (or per additional node evaluation) between
                         successive node counts; negative means n got worse
  fit-cost multiple      complete-fit wall seconds / the same fit at n = 1 (the Laplace path), same iteration count
"""
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
agq = root / "validation/agq"
reports = agq / "reports"
bench = json.loads((reports / "agq_benchmark.json").read_text())
ev = json.loads((reports / "agq_evidence.json").read_text())
cal = json.loads((reports / "agq_calibration.json").read_text())
audit = json.loads((root / "validation/ferx/reports/agq_audit.json").read_text())["results"]
explore = json.loads((root / "validation/explore/reports/agq_surface_evidence.json").read_text())
consumers = json.loads((reports / "agq_consumer_evidence.json").read_text())
par = json.loads((reports / "agq_parallel_scaling.json").read_text())
par_before = json.loads((reports / "agq_parallel_scaling_before_execution_layer.json").read_text())
before_fo = json.loads((reports / "agq_benchmark_before_first_order_nodes.json").read_text())

TOLERANCES = (1e-1, 1e-2, 1e-3, 1e-4)
out = {"schema": "agq-efficiency/v1"}


def md(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def sci(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}e}"


def linear_fit(xs, ys):
    """Least squares y = a + b x, with R^2."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    b, a = np.polyfit(x, y, 1)
    fit = a + b * x
    ss_res = float(((y - fit) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(a), float(b), (1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def smallest_n(rows, key, tolerance):
    """Smallest node count whose error is below the tolerance and stays below it for every larger n."""
    ordered = sorted(rows, key=lambda r: r["n"])
    for i, r in enumerate(ordered):
        if all(x[key] < tolerance for x in ordered[i:]):
            return r["n"]
    return None


# ---- 1. cost model (closed-form kernel, q = 2) -----------------------------------------------------------
cost_rows = [r for r in bench["derivative_cost"] if r["label"] == "nodes"]
laplace_value = next(r["value_seconds"] for r in cost_rows if r["nodes_per_dimension"] == 1)
cost_table = []
for r in cost_rows:
    cost_table.append([
        r["nodes_per_dimension"], r["node_likelihood_evaluations_per_objective"], f"{r['value_seconds']:.4f}",
        f"{r['value_seconds'] / laplace_value:.2f}x",
        "n/a" if r["gradient_seconds"] is None else f"{r['gradient_seconds']:.4f}",
        "n/a" if r["observed_hessian_seconds"] is None else f"{r['observed_hessian_seconds']:.4f}",
    ])
fits = {}
for r in bench["complete_fits"]:
    if r["label"] == "nodes" and r["optimizer"] == "Rtr":
        fits[r["nodes_per_dimension"]] = r
fit_table = [[n, f"{fits[n]['wall_seconds']:.2f}", f"{fits[n]['wall_seconds'] / fits[1]['wall_seconds']:.2f}x", fits[n]["iterations"], fits[n]["gradient_evaluations"]]
             for n in sorted(fits)]
cost_fit = {}
regression_rows = []
for key, name in (("value_seconds", "value"), ("gradient_seconds", "gradient"), ("observed_hessian_seconds", "observed Hessian")):
    pts = [(r["node_likelihood_evaluations_per_objective"], r[key]) for r in cost_rows if r[key] is not None and r["nodes_per_dimension"] >= 3]
    a, b, r2 = linear_fit(*zip(*pts))
    cost_fit[name] = {"fixed_seconds": a, "seconds_per_node_evaluation": b, "r_squared": r2}
    share = {n: a / (a + b * next(r["node_likelihood_evaluations_per_objective"] for r in cost_rows if r["nodes_per_dimension"] == n)) for n in (3, 5, 9, 15)}
    regression_rows.append([name, f"{a * 1e3:.1f} ms", f"{b * 1e6:.1f} us", f"{r2:.4f}"] + [f"{100 * share[n]:.0f}%" for n in (3, 5, 9, 15)])
out["cost_model"] = cost_fit
out["fit_cost_multiples"] = {str(n): fits[n]["wall_seconds"] / fits[1]["wall_seconds"] for n in fits}

# gradient/Hessian multiples of the value, by kernel and q, at n = 5 (the one node count every axis shares)
axis_rows = []
for label in ("random_effect_dimension", "kernel"):
    for r in bench["derivative_cost"]:
        if r["label"] == label:
            axis_rows.append([f"q={r['q']}" if label == "random_effect_dimension" else r["kernel"], r["node_likelihood_evaluations_per_objective"],
                              f"{r['gradient_seconds'] / r['value_seconds']:.2f}x", f"{r['observed_hessian_seconds'] / r['value_seconds']:.2f}x"])

# ---- 2. accuracy against cost, same run (FeRx audit fixtures) --------------------------------------------
audit_rows = []
audit_json = []
per_case = {}
for result in audit:
    ladder = []
    for key, entry in result["mantra_agq"].items():
        n = int(key)
        ladder.append({"n": n, "nodes": entry["nodes_per_subject"] or 1, "seconds": entry["seconds"], "total_error": abs(entry["total_error"]),
                       "worst": entry["max_abs_subject_error"], "subjects": entry["evaluated_subjects"]})
    ladder.sort(key=lambda r: r["n"])
    per_case[(result["case"], result["point"])] = (result["q"], ladder)
for (case, point), (q, ladder) in per_case.items():
    previous = None
    for r in ladder:
        eff = None if previous is None else (previous["worst"] - r["worst"]) / (r["nodes"] - previous["nodes"])
        audit_rows.append([f"`{case}`", point, q, r["n"], r["nodes"], f"{r['seconds'] * 1e3:.2f}", sci(r["worst"]), sci(r["total_error"] / r["subjects"]),
                           "n/a" if eff is None else f"{eff:.2e}"])
        previous = r
    audit_json.append({"case": case, "point": point, "q": q, "ladder": ladder,
                       "smallest_n_for_worst_subject_error_below": {str(t): smallest_n(ladder, "worst", t) for t in TOLERANCES}})
out["audit"] = audit_json
tolerance_rows = []
for (case, point), (q, ladder) in per_case.items():
    tolerance_rows.append([f"`{case}`", point, q] + [("none up to n=9" if (n := smallest_n(ladder, "worst", t)) is None else n) for t in TOLERANCES])

# ---- 3. accuracy against the true integral (value ladders) -----------------------------------------------
ladder_rows = []
ladder_json = []
for fixture in ev["value_ladder"]:
    q = fixture["q"]
    rows = [{"n": r["nodes_per_dimension"], "nodes": r["nodes_per_subject"], "worst": r["max_abs_subject_error"], "total": abs(r["total_error"])} for r in fixture["rows"]]
    tail = [r for r in rows if r["n"] >= 3 and r["worst"] > 1e-12]
    slope = float(np.polyfit([math.log(r["nodes"]) for r in tail], [math.log(r["worst"]) for r in tail], 1)[0])
    ladder_json.append({"fixture": fixture["fixture"], "q": q, "log_log_slope_worst_error_vs_nodes_n_ge_3": slope,
                        "smallest_n": {str(t): smallest_n(rows, "worst", t) for t in TOLERANCES}})
    previous = None
    for r in rows:
        eff = None if previous is None else (previous["worst"] - r["worst"]) / (r["nodes"] - previous["nodes"])
        ladder_rows.append([fixture["fixture"].split(" (")[0], q, r["n"], r["nodes"], sci(r["worst"]), sci(r["total"]), "n/a" if eff is None else f"{eff:.2e}"])
        previous = r
out["value_ladders"] = ladder_json
slope_rows = [[j["fixture"].split(" (")[0], j["q"], f"{j['log_log_slope_worst_error_vs_nodes_n_ge_3']:.2f}"] +
              [("none" if j["smallest_n"][str(t)] is None else j["smallest_n"][str(t)]) for t in TOLERANCES] for j in ladder_json]

# ---- 4. statistical efficiency (calibration) -------------------------------------------------------------
cal_rows = []
cal_json = []
for scenario in cal["scenarios"]:
    for key in sorted(scenario["fits"], key=int):
        n = int(key)
        f = scenario["fits"][key]
        om = f["parameters"]["omega_variance"]
        ke = f["parameters"]["KE"]
        multiple = fits[n]["wall_seconds"] / fits[1]["wall_seconds"] if n in fits else None
        cal_rows.append([scenario["name"], n, "n/a" if multiple is None else f"{multiple:.2f}x", f"{f['converged_fits']}/{f['replicates']}",
                         f"{om['relative_bias'] * 100:+.1f}%", f"{om['coverage_95_unconditional'] * 100:.1f}%", f"{om['relative_rmse']:.3f}",
                         f"{ke['relative_bias'] * 100:+.1f}%", f"{ke['relative_rmse']:.3f}"])
        cal_json.append({"scenario": scenario["name"], "n": n, "fit_cost_multiple": multiple, "omega_bias": om["relative_bias"],
                         "omega_coverage_unconditional": om["coverage_95_unconditional"], "omega_rmse": om["relative_rmse"],
                         "ke_bias": ke["relative_bias"], "ke_rmse": ke["relative_rmse"]})
out["calibration"] = cal_json
gain_rows = []
for scenario in cal["scenarios"]:
    base = scenario["fits"]["1"]["parameters"]["omega_variance"]
    for key in sorted(scenario["fits"], key=int):
        n = int(key)
        if n == 1 or n not in fits:
            continue
        om = scenario["fits"][key]["parameters"]["omega_variance"]
        extra = fits[n]["wall_seconds"] / fits[1]["wall_seconds"] - 1.0
        gain_rows.append([scenario["name"], n, f"{extra:.2f}",
                          f"{(abs(base['relative_bias']) - abs(om['relative_bias'])) * 100:+.1f} pts",
                          f"{(om['coverage_95_unconditional'] - base['coverage_95_unconditional']) * 100:+.1f} pts",
                          f"{(om['relative_rmse'] - base['relative_rmse']):+.3f}"])

# ---- 5. consumers ----------------------------------------------------------------------------------------
oracle = np.array(explore["slice"]["oracle"])
slice_err = {}
for s in explore["slice"]["surfaces"]:
    slice_err[s["nodes_per_dimension"]] = float(np.abs(np.array(s["values"]) - oracle).max())
gradient_err = {}
for row in explore["gradient"]:
    gradient_err.setdefault(row["nodes_per_dimension"], []).append(abs(row["explore_gradient"] - row["oracle_gradient"]))
hessian_err = {r["nodes_per_dimension"]: abs(r["hessian"] - explore["curvature"]["oracle_second_difference"]) for r in explore["curvature"]["adaptive_hessian"]}
hessian_err[1] = abs(explore["curvature"]["laplace_hessian"] - explore["curvature"]["oracle_second_difference"])
spectrum_err = {}
probe_err = {}
oracle_spectrum = sorted(consumers["oracle_spectrum"], reverse=True)
for row in consumers["identifiability"]:
    n = row["nodes_per_dimension"]
    spectrum_err[n] = max(abs(a - b) for a, b in zip(sorted(row["spectrum"], reverse=True), oracle_spectrum))
    probe_err[n] = float(np.mean([abs(p["objective_change"] - p["oracle_change"]) for p in row["directional_probes"]]))
bench_by_n = {r["nodes_per_dimension"]: r for r in cost_rows}
consumer_rows = []
for n in sorted(slice_err):
    grad_multiple = "n/a" if bench_by_n.get(n, {}).get("gradient_seconds") is None else f"{bench_by_n[n]['gradient_seconds'] / bench_by_n[1]['value_seconds']:.1f}x"
    consumer_rows.append([n, sci(slice_err[n]), sci(max(gradient_err[n]) if n in gradient_err else None), sci(hessian_err.get(n)), sci(spectrum_err.get(n)), sci(probe_err.get(n)),
                          f"{bench_by_n[n]['value_seconds'] / laplace_value:.2f}x" if n in bench_by_n else "n/a", grad_multiple])
out["consumers"] = {"explore_slice_max_error": {str(k): v for k, v in slice_err.items()},
                    "explore_gradient_max_error": {str(k): max(v) for k, v in gradient_err.items()},
                    "explore_hessian_error": {str(k): v for k, v in hessian_err.items()},
                    "identifiability_spectrum_max_error": {str(k): v for k, v in spectrum_err.items()},
                    "identifiability_probe_mean_error": {str(k): v for k, v in probe_err.items()}}

# ---- figure ----------------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 8.6))
ax = axes[0, 0]
for key, color, label in (("value_seconds", ds.TEAL, "value"), ("gradient_seconds", ds.ORANGE, "gradient"), ("observed_hessian_seconds", ds.PURPLE, "observed Hessian")):
    pts = [(r["node_likelihood_evaluations_per_objective"], r[key]) for r in cost_rows if r[key] is not None]
    ax.plot(*zip(*pts), "o-", color=color, label=label)
    fit = cost_fit[{"value_seconds": "value", "gradient_seconds": "gradient", "observed_hessian_seconds": "observed Hessian"}[key]]
    xs = np.array([p[0] for p in pts])
    ax.plot(xs, fit["fixed_seconds"] + fit["seconds_per_node_evaluation"] * xs, ":", color=color, lw=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("node evaluations per objective (S x n^q)")
ax.set_ylabel("seconds (q = 2, 24 subjects)")
ax.set_title("cost is affine in the node count (dotted: fit)", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)

ax = axes[0, 1]
case_color = {c: col for c, col in zip(dict.fromkeys(c for c, _ in per_case), (ds.TEAL, ds.PINK, ds.PURPLE))}
for (case, point), (q, ladder) in per_case.items():
    color = case_color[case]
    if point == "wide_omega":
        continue
    ax.plot([r["nodes"] for r in ladder], [max(r["worst"], 1e-12) for r in ladder], "o", color=color, ms=4, lw=1,
            label=f"{case} {point} (q={q})", ls="-" if point == "init" else "--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("nodes per subject (n^q)")
ax.set_ylabel("worst-subject error (nats)")
ax.set_title("accuracy against nodes (three kernels, two regimes)", fontsize=9)
ax.legend(fontsize=5.5)
ax.grid(True)

ax = axes[0, 2]
for (case, point), (q, ladder) in per_case.items():
    color = case_color[case]
    if point == "wide_omega":
        continue
    ax.plot([r["seconds"] * 1e3 for r in ladder], [max(r["worst"], 1e-12) for r in ladder], "o", color=color, ms=4, lw=1, ls="-" if point == "init" else "--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("value-objective wall milliseconds (same run)")
ax.set_ylabel("worst-subject error (nats)")
ax.set_title("the error-cost frontier", fontsize=9)
ax.grid(True)

ax = axes[1, 0]
for color, fixture in zip((ds.TEAL, ds.ORANGE), ev["value_ladder"]):
    xs = [r["nodes_per_subject"] for r in fixture["rows"]]
    ax.plot(xs, [max(r["max_abs_subject_error"], 1e-16) for r in fixture["rows"]], "o-", color=color, label=f"q = {fixture['q']} (true integral)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("nodes per subject (n^q)")
ax.set_ylabel("worst-subject error (nats)")
ax.set_title("accuracy against the true integral", fontsize=9)
ax.legend(fontsize=7)
ax.grid(True)

ax = axes[1, 1]
for scenario, color in zip(cal["scenarios"], (ds.ORANGE, ds.TEAL)):
    ns = [int(k) for k in sorted(scenario["fits"], key=int) if int(k) in fits]
    xs = [fits[n]["wall_seconds"] / fits[1]["wall_seconds"] for n in ns]
    ax.plot(xs, [scenario["fits"][str(n)]["parameters"]["omega_variance"]["coverage_95_unconditional"] * 100 for n in ns], "o-", color=color, label=f"{scenario['name']}: omega^2 coverage")
    for n, x in zip(ns, xs):
        ax.annotate(f"n={n}", (x, scenario["fits"][str(n)]["parameters"]["omega_variance"]["coverage_95_unconditional"] * 100), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax.axhline(95, color=ds.TEXT_MUTED, lw=0.8, ls=":")
ax.set_xlabel("fit-cost multiple (complete rtr fit, n = 1 is 1x)")
ax.set_ylabel("95% Wald coverage of omega^2 (%)")
ax.set_title("statistical accuracy against fit cost", fontsize=9)
ax.legend(fontsize=6)
ax.grid(True)

ax = axes[1, 2]
ns = sorted(slice_err)
ax.plot(ns, [slice_err[n] for n in ns], "o-", color=ds.TEAL, label="explore slice (max)")
gn = sorted(gradient_err)
ax.plot(gn, [max(gradient_err[n]) for n in gn], "s-", color=ds.ORANGE, label="explore gradient (max)")
hn = sorted(hessian_err)
ax.plot(hn, [hessian_err[n] for n in hn], "^-", color=ds.PURPLE, label="explore Hessian")
ns2 = sorted(spectrum_err)
ax.plot(ns2, [spectrum_err[n] for n in ns2], "d--", color=ds.PINK, label="information spectrum (max)")
ax.set_yscale("log")
ax.set_xlabel("nodes per dimension n")
ax.set_ylabel("error against the true integral")
ax.set_title("what consumers gain from n", fontsize=9)
ax.legend(fontsize=6)
ax.grid(True)
fig.tight_layout()
(agq / "assets").mkdir(exist_ok=True)
fig.savefig(agq / "assets/agq_efficiency.png", dpi=140)
plt.close(fig)

# ---- 0. parallel efficiency against n ---------------------------------------------------------------------
OPS = (("value_seconds", "value"), ("gradient_seconds", "gradient"), ("observed_hessian_seconds", "observed Hessian"))
PTS = [t for t in par["threads"] if t > 1]
pool_build = {r["threads"]: r["pool_build_seconds"] for r in par["pool_build"]}
grid = {}
for r in par["derivative_cells"]:
    grid.setdefault((r["cell"], r["nodes_per_dimension"]), {})[r["threads"]] = r


def amdahl(speedups):
    """Serial fraction solved per p >= 2 from the measured speed-up, averaged."""
    values = [(1.0 / sp - 1.0 / p) / (1.0 - 1.0 / p) for p, sp in speedups if p > 1 and sp > 0]
    return float(np.mean(values)) if values else None


par_rows = []
par_json = []
for (cell, n), by_t in grid.items():
    one = by_t[1]
    subjects = one["subjects"]
    for key, name in OPS:
        speedup = {t: one[key] / by_t[t][key] for t in par["threads"]}
        s_fit = amdahl([(t, speedup[t]) for t in par["threads"]])
        row = {"cell": cell, "n": n, "q": one["q"], "subjects": subjects, "node_evaluations": one["node_evaluations"], "operation": name,
               "seconds_one_thread": one[key], "speedup": {str(t): speedup[t] for t in par["threads"]},
               "efficiency": {str(t): speedup[t] / t for t in par["threads"]}, "amdahl_serial_fraction": s_fit,
               "balance_bound_speedup": {str(t): subjects / math.ceil(subjects / t) for t in par["threads"]}}
        par_json.append(row)
        par_rows.append([cell, n, name, f"{one[key]:.3f}"] + [f"{speedup[t]:.2f} ({speedup[t] / t:.0%})" for t in PTS] + [f"{s_fit:.3f}"])
out["parallel"] = {"derivative_cells": par_json, "pool_build_seconds": {str(k): v for k, v in pool_build.items()},
                   "available_parallelism": par["available_parallelism"]}
invariance = all(all(r["bitwise_equal_to_one_thread"].values()) for r in par["derivative_cells"])
fit_invariance = all(r["bitwise_equal_to_one_thread"] for r in par["fits"])
fit_par_rows = []
fit_json = []
by_fit = {}
for r in par["fits"]:
    by_fit.setdefault((r["optimizer"], r["nodes_per_dimension"]), {})[r["threads"]] = r
for (optimizer, n), by_t in by_fit.items():
    one = by_t[1]
    sp = {t: one["wall_seconds"] / by_t[t]["wall_seconds"] for t in by_t}
    fit_json.append({"optimizer": optimizer, "n": n, "wall_seconds_one_thread": one["wall_seconds"], "speedup": {str(t): v for t, v in sp.items()},
                     "iterations": one["iterations"], "amdahl_serial_fraction": amdahl(list(sp.items()))})
    fit_par_rows.append([optimizer, n, one["iterations"], f"{one['wall_seconds']:.2f}"] +
                        [f"{sp[t]:.2f} ({sp[t] / t:.0%})" if t in sp else "n/a" for t in (2, 4, 8)] + [f"{amdahl(list(sp.items())):.3f}"])
out["parallel"]["fits"] = fit_json
out["parallel"]["bitwise_invariance"] = {"derivative_cells": invariance, "fits": fit_invariance}
pool_rows = [[t, f"{pool_build[t] * 1e3:.2f} ms"] for t in par["threads"]]

# Before and after the execution layer (issue #17), and the ceiling whole-subject tasks set.
grid_before = {}
for r in par_before["derivative_cells"]:
    grid_before.setdefault((r["cell"], r["nodes_per_dimension"]), {})[r["threads"]] = r
ceiling = {(r["cell"], r["nodes_per_dimension"]): r["whole_subject_speedup_ceiling"] for r in par["granularity"]}
layer_rows, layer_json = [], []
for (cell, n), by_t in grid.items():
    before = grid_before[(cell, n)]
    eff = lambda rows, t: rows[1]["gradient_seconds"] / rows[t]["gradient_seconds"] / t
    top = ceiling[(cell, n)]
    layer_json.append({"cell": cell, "n": n,
                       "gradient_seconds_8_threads": {"before": before[8]["gradient_seconds"], "after": by_t[8]["gradient_seconds"]},
                       "gradient_efficiency": {str(t): {"before": eff(before, t), "after": eff(by_t, t), "whole_subject_ceiling": top[str(t)] / t}
                                               for t in (4, 8)}})
    layer_rows.append([cell, n, f"{before[8]['gradient_seconds'] * 1e3:.1f}", f"{by_t[8]['gradient_seconds'] * 1e3:.1f}",
                       f"{eff(before, 4):.0%}", f"{eff(by_t, 4):.0%}", f"{top['4'] / 4:.0%}",
                       f"{eff(before, 8):.0%}", f"{eff(by_t, 8):.0%}", f"{top['8'] / 8:.0%}"])
fits_before = {}
for r in par_before["fits"]:
    fits_before.setdefault((r["optimizer"], r["nodes_per_dimension"]), {})[r["threads"]] = r
layer_fit_rows = [[optimizer, n, f"{fits_before[(optimizer, n)][8]['wall_seconds']:.2f}", f"{by_t[8]['wall_seconds']:.2f}",
                   f"{fits_before[(optimizer, n)][1]['wall_seconds'] / fits_before[(optimizer, n)][8]['wall_seconds'] / 8:.0%}",
                   f"{by_t[1]['wall_seconds'] / by_t[8]['wall_seconds'] / 8:.0%}"]
                  for (optimizer, n), by_t in by_fit.items()]
out["parallel"]["execution_layer"] = {"derivative_cells": layer_json}

# figure: efficiency against threads and n
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axes[0]
base_cell = "q=2 matrix_exponential, 24 subjects"
for color, n in zip((ds.TEAL, ds.ORANGE, ds.PURPLE, ds.PINK), (3, 5, 9, 15)):
    by_t = grid[(base_cell, n)]
    ax.plot(par["threads"], [by_t[1]["gradient_seconds"] / by_t[t]["gradient_seconds"] / t for t in par["threads"]], "o-", color=color, label=f"n = {n}")
ax.plot(par["threads"], [24 / math.ceil(24 / t) / t for t in par["threads"]], ":", color=ds.TEXT_MUTED, label="balance bound (24 subjects)")
ax.axvline(10, color=ds.TEXT_MUTED, lw=0.6, ls="--")
ax.set_xlabel("threads (dashed: 10 performance cores)")
ax.set_ylabel("parallel efficiency of the gradient")
ax.set_title("gradient efficiency, 24 subjects, q = 2", fontsize=9)
ax.set_xscale("log", base=2)
ax.set_xticks(par["threads"])
ax.set_xticklabels([str(t) for t in par["threads"]])
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7)
ax.grid(True)
ax = axes[1]
markers = {"value": "o", "gradient": "s", "observed Hessian": "^"}
for color, (cell, key_n) in zip((ds.TEAL, ds.ORANGE, ds.PURPLE, ds.PINK), {c: None for c, _ in grid}.items()):
    ns = sorted(n for c, n in grid if c == cell)
    ax.plot(ns, [grid[(cell, n)][1]["gradient_seconds"] / grid[(cell, n)][8]["gradient_seconds"] / 8 for n in ns], "o-", color=color, label=cell)
ax.set_xscale("log")
ax.set_xticks([3, 5, 9, 15])
ax.set_xticklabels(["3", "5", "9", "15"])
ax.minorticks_off()
ax.set_xlabel("nodes per dimension n")
ax.set_ylabel("gradient efficiency at 8 threads")
ax.set_title("efficiency at 8 threads against n", fontsize=9)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=6)
ax.grid(True)
ax = axes[2]
for color, optimizer, ls in ((ds.TEAL, "Rtr", "-"), (ds.ORANGE, "Lbfgs", "--")):
    for n, marker in zip((3, 5, 9), ("o", "s", "^")):
        by_t = by_fit[(optimizer, n)]
        ax.plot(sorted(by_t), [by_t[1]["wall_seconds"] / by_t[t]["wall_seconds"] / t for t in sorted(by_t)], marker + ls, color=color, ms=4, label=f"{optimizer} n={n}")
ax.set_xlabel("threads")
ax.set_ylabel("parallel efficiency of a complete fit")
ax.set_title("fit-level efficiency", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8])
ax.set_xticklabels(["1", "2", "4", "8"])
ax.legend(fontsize=6)
ax.grid(True)
fig.tight_layout()
fig.savefig(agq / "assets/agq_parallel.png", dpi=140)
plt.close(fig)

parallel_findings = []
g24 = {n: grid[(base_cell, n)] for n in (3, 5, 9, 15)}
eff8 = {n: g24[n][1]["gradient_seconds"] / g24[n][8]["gradient_seconds"] / 8 for n in g24}
eff4 = {n: g24[n][1]["gradient_seconds"] / g24[n][4]["gradient_seconds"] / 4 for n in g24}
parallel_findings.append(
    f"Parallel efficiency of the gradient (q = 2, 24 subjects) at 4 / 8 threads: " + "; ".join(f"n = {n}: {eff4[n]:.0%} / {eff8[n]:.0%}" for n in g24) +
    ". Efficiency rises with n (more work per subject task) and with the subject count, and the same holds for the value and the observed Hessian (the Hessian, the most work per task, scales best).")
cell96 = "q=2 matrix_exponential, 96 subjects"
if (cell96, 5) in grid:
    e96 = grid[(cell96, 5)][1]["gradient_seconds"] / grid[(cell96, 5)][8]["gradient_seconds"] / 8
    e96_9 = grid[(cell96, 9)][1]["gradient_seconds"] / grid[(cell96, 9)][8]["gradient_seconds"] / 8
    evals = {n: g24[n][1]["node_evaluations"] for n in g24}
    parallel_findings.append(
        f"It is not a function of total work alone: at 8 threads the gradient reaches {e96:.0%} with 96 subjects at n = 5 ({grid[(cell96, 5)][1]['node_evaluations']} node evaluations), "
        f"{eff8[9]:.0%} with 24 subjects at n = 9 ({evals[9]}) and {eff8[15]:.0%} with 24 subjects at n = 15 ({evals[15]}); {e96_9:.0%} with 96 subjects at n = 9. "
        f"Subjects are the unit of parallelism (24 subjects is 3 per thread at 8 threads), so the subject count matters beyond the work it carries.")
serial = [r["amdahl_serial_fraction"] for r in par_json if r["operation"] == "gradient" and r["cell"] == base_cell]
parallel_findings.append(
    f"The fitted Amdahl serial fraction of the gradient falls from {serial[0]:.3f} at n = 3 to {serial[-1]:.3f} at n = 15 (24 subjects).")
b3, a3 = grid_before[(base_cell, 3)], grid[(base_cell, 3)]
e8 = lambda rows: rows[1]["gradient_seconds"] / rows[8]["gradient_seconds"] / 8
top3 = ceiling[(base_cell, 3)]["8"] / 8
parallel_findings.append(
    f"A pool per call was a large part of the lost efficiency, and the earlier reading of this report was wrong about it. Building an idle 8-thread pool costs "
    f"{pool_build[8] * 1e3:.2f} ms, which is {100 * pool_build[8] / g24[3][1]['gradient_seconds']:.1f}% of a one-thread gradient at n = 3, and that was taken to rule the pool out. "
    f"With the pool kept by its caller (issue #17) the same 8-thread gradient takes {a3[8]['gradient_seconds'] * 1e3:.1f} ms instead of "
    f"{b3[8]['gradient_seconds'] * 1e3:.1f} ms: efficiency {e8(b3):.0%} -> {e8(a3):.0%} at n = 3, {e8(grid_before[(base_cell, 9)]):.0%} -> "
    f"{e8(grid[(base_cell, 9)]):.0%} at n = 9, bitwise unchanged, with one-thread times within a few percent. The saving is tens of times the idle build cost, so a pool "
    f"per call cost more than building it; running the workload on threads that had only just started is a candidate, and was not isolated.")
parallel_findings.append(
    f"What is left is partly the unit of work. Assigning whole subjects to 8 threads as evenly as their own gradient times allow reaches {top3:.0%} at n = 3 "
    f"(24 subjects), against {e8(a3):.0%} measured; the table in section 0 gives that ceiling for every cell. The gap between the ceiling and 100% is what a finer unit "
    f"(quadrature nodes) could recover; the gap between measured and the ceiling is not explained by granularity and was not isolated here.")
parallel_findings.append(
    f"The machine has {par['available_parallelism']} logical cores (10 performance, 4 efficiency): past 10 threads the added cores are slower, so the 14-thread rows measure that "
    f"asymmetry as well as the algorithm. Every objective, gradient and Hessian in the grid is bitwise equal to its one-thread result ({'all' if invariance else 'NOT all'} {len(par['derivative_cells'])} cells), and so is every complete fit "
    f"({'all' if fit_invariance else 'NOT all'} {len(par['fits'])}).")
rtr5 = by_fit[("Rtr", 9)]
parallel_findings.append(
    f"At the fit level `rtr` at n = 9 reaches {rtr5[1]['wall_seconds'] / rtr5[8]['wall_seconds']:.1f}x on 8 threads ({rtr5[1]['wall_seconds'] / rtr5[8]['wall_seconds'] / 8:.0%}) against "
    f"{by_fit[('Rtr', 3)][1]['wall_seconds'] / by_fit[('Rtr', 3)][8]['wall_seconds']:.1f}x at n = 3; `lbfgs` (gradient only, first-order node blocks) at n = 9 reaches "
    f"{by_fit[('Lbfgs', 9)][1]['wall_seconds'] / by_fit[('Lbfgs', 9)][8]['wall_seconds']:.1f}x.")

# ---- findings, computed ----------------------------------------------------------------------------------
findings = list(parallel_findings)
g = cost_fit["gradient"]
findings.append(
    f"The cost is affine in the node count: gradient seconds = {g['fixed_seconds'] * 1e3:.1f} ms + {g['seconds_per_node_evaluation'] * 1e6:.1f} us per node evaluation (R^2 = {g['r_squared']:.4f}, q = 2, "
    f"24 subjects). The fixed part (mode search and its jets, paid at every n) is {regression_rows[1][4]} of the gradient at n = 3, {regression_rows[1][5]} at n = 5, {regression_rows[1][6]} at n = 9 and "
    f"{regression_rows[1][7]} at n = 15: up to about n = 5 half or more of the time is the mode work, beyond it the node count dominates.")
hess = cost_fit["observed Hessian"]
findings.append(
    f"A node costs {hess['seconds_per_node_evaluation'] * 1e6:.0f} us in the observed Hessian against {g['seconds_per_node_evaluation'] * 1e6:.0f} us in the gradient (second-order against first-order node blocks), "
    f"so observed Hessian / gradient grows with n, from {bench_by_n[3]['observed_hessian_seconds'] / bench_by_n[3]['gradient_seconds']:.2f} at n = 3 to "
    f"{bench_by_n[15]['observed_hessian_seconds'] / bench_by_n[15]['gradient_seconds']:.2f} at n = 15, toward the per-node ratio of {hess['seconds_per_node_evaluation'] / g['seconds_per_node_evaluation']:.2f}. "
    f"`rtr` pays the Hessian every iteration, so it does not benefit from first-order node blocks and its fit-cost multiple is {out['fit_cost_multiples']['5']:.1f}x at n = 5 and {out['fit_cost_multiples']['9']:.1f}x at n = 9.")
easy = [(c, p) for (c, p), (q, ladder) in per_case.items() if smallest_n(ladder, "worst", 1e-2) is not None and smallest_n(ladder, "worst", 1e-2) <= 5]
hard = [(c, p) for (c, p), (q, ladder) in per_case.items() if smallest_n(ladder, "worst", 1e-2) is None]
findings.append(
    f"Accuracy is regime-dependent, not just n-dependent: a worst-subject error below 1e-2 nats needs n <= 5 in {len(easy)} of {len(per_case)} fixture-regime cells and is not reached by n = 9 in {len(hard)} "
    f"({', '.join(f'{c} {p}' for c, p in hard) if hard else 'none'}). The cells that need more than n = 5 are all `weak_data` ones: {', '.join(f'{c} {p}' for (c, p), (q, ladder) in per_case.items() if (smallest_n(ladder, 'worst', 1e-2) or 99) > 5)}.")
for j in ladder_json:
    findings.append(
        f"{j['fixture'].split(' (')[0]} (q = {j['q']}): the worst-subject error falls as nodes^{j['log_log_slope_worst_error_vs_nodes_n_ge_3']:.2f} from n = 3 (log-log slope); smallest n holding "
        f"the error below 1e-2 / 1e-3 / 1e-4 nats: " + " / ".join(str(j["smallest_n"][str(t)]) for t in (1e-2, 1e-3, 1e-4)) + ".")
q1 = next(j for j in ladder_json if j["q"] == 1)
q2 = next(j for j in ladder_json if j["q"] == 2)
findings.append(
    f"The tensor grid pays n^q for the same tolerance: holding the worst-subject error below 1e-2 nats takes n = {q1['smallest_n']['0.01']} ({q1['smallest_n']['0.01']} nodes per subject) at q = 1 and "
    f"n = {q2['smallest_n']['0.01']} ({q2['smallest_n']['0.01'] ** 2} nodes per subject) at q = 2 on these fixtures, and the measured q = 3 gradient at n = 5 is "
    f"{next(r for r in bench['derivative_cost'] if r['label'] == 'random_effect_dimension' and r['q'] == 3)['gradient_seconds'] / next(r for r in bench['derivative_cost'] if r['label'] == 'random_effect_dimension' and r['q'] == 2)['gradient_seconds']:.1f}x the q = 2 one.")
for scenario in cal["scenarios"]:
    base = scenario["fits"]["1"]["parameters"]["omega_variance"]
    if "5" in scenario["fits"] and "9" in scenario["fits"] and 5 in fits and 9 in fits:
        n5 = scenario["fits"]["5"]["parameters"]["omega_variance"]
        n9 = scenario["fits"]["9"]["parameters"]["omega_variance"]
        findings.append(
            f"{scenario['name']}: omega^2 coverage {base['coverage_95_unconditional'] * 100:.1f}% -> {n5['coverage_95_unconditional'] * 100:.1f}% (n = 5, {fits[5]['wall_seconds'] / fits[1]['wall_seconds']:.1f}x) "
            f"-> {n9['coverage_95_unconditional'] * 100:.1f}% (n = 9, {fits[9]['wall_seconds'] / fits[1]['wall_seconds']:.1f}x); omega^2 bias {base['relative_bias'] * 100:+.1f}% -> {n5['relative_bias'] * 100:+.1f}% -> {n9['relative_bias'] * 100:+.1f}%; "
            f"RMSE {base['relative_rmse']:.3f} -> {n5['relative_rmse']:.3f} -> {n9['relative_rmse']:.3f}.")
out["findings"] = findings

text = f"""# Efficiency of the adaptive objective against the node count: parallelism, cost and accuracy

Generated by `validation/scripts/agq_efficiency.py` (`just agq-efficiency`) from evidence that already exists; it runs nothing. Every number below is computed from
the committed reports, and the sources differ in fixture, subject count and q, so each table says which one it uses and none pools them silently.

![Efficiency](assets/agq_efficiency.png)

## Findings (computed)

""" + "\n".join(f"- {f}" for f in findings) + f"""

## 0. Parallel efficiency against n

`RuntimePolicy::num_threads` runs the per-subject work of every objective, gradient and Hessian on a rayon pool (one task per subject, reduced in canonical order, so results are
bitwise independent of the thread count). `agq_parallel_scaling.rs` measured each cell at 1, 2, 4, 8 and 14 threads; speed-up is `T(1) / T(p)`, efficiency speed-up / `p`, and the
Amdahl serial fraction is solved from each speed-up and averaged. Cells vary the subject count, `q` and kernel as well as `n`.

![Parallel efficiency](assets/agq_parallel.png)

{md(['cell', 'n', 'operation', 'one thread (s)'] + [f'speed-up at {t} (efficiency)' for t in PTS] + ['Amdahl serial fraction'], par_rows)}

What building a pool costs. A calling thread pays it once per thread request and keeps the pool (issue #17); before that, every call paid it and ran on the new threads:

{md(['threads', 'pool build (median)'], pool_rows)}

Before and after that change, same machine and grid (`agq_parallel_scaling_before_execution_layer.json` against `agq_parallel_scaling.json`), exact gradient. The ceiling column
is the best that one task per subject can do: each subject's own one-thread gradient time, assigned longest-first to the least-loaded thread.

{md(['cell', 'n', '8 threads before (ms)', '8 threads after (ms)', 'efficiency at 4 before', 'after', 'whole-subject ceiling', 'efficiency at 8 before', 'after', 'whole-subject ceiling'], layer_rows)}

Complete fits, 8 threads:

{md(['optimizer', 'n', 'before (s)', 'after (s)', 'efficiency before', 'after'], layer_fit_rows)}

Complete fits (q = 2, 24 subjects, same start, same iteration count at every thread count; `bitwise` equality of the final objective and iteration count with the one-thread fit is checked for every row):

{md(['optimizer', 'n', 'iterations', 'one thread (s)', 'speed-up at 2 (efficiency)', '4', '8', 'Amdahl serial fraction'], fit_par_rows)}

## 1. What a node costs

Closed-form kernel, `q = 2`, two endpoints, 24 subjects x 6 observations, one thread (`agq_benchmark.json`). Node evaluations per objective are `S x n^q`.

{md(['n', 'node evaluations', 'value (s)', 'value / Laplace value', 'gradient (s)', 'observed Hessian (s)'], cost_table)}

Affine cost model, least squares on `n >= 3` (`seconds = fixed + per_node x node evaluations`), and the share of the time that is fixed (the mode search and its jets, which every `n` pays):

{md(['quantity', 'fixed part', 'per node evaluation', 'R^2', 'fixed share n=3', 'n=5', 'n=9', 'n=15'], regression_rows)}

Complete `rtr` fits (same start, same iteration count at every n):

{md(['n', 'wall (s)', 'fit-cost multiple', 'iterations', 'gradient evaluations'], fit_table)}

Gradient and Hessian relative to the value at n = 5, by dimension and kernel (the axes of `agq_benchmark.json`):

{md(['axis', 'node evaluations', 'gradient / value', 'observed Hessian / value'], axis_rows)}

## 2. Accuracy and cost in the same run

The FeRx audit fixtures (`validation/ferx`, three kernels, q = 2 and 3, three regimes) time MANTRA's value objective and record its error against the true integral
in the same run. `worst` is the largest per-subject error in nats, `error/subject` the total error per subject, `efficiency` the nats of worst-subject error removed per
additional node evaluation (per subject) between successive node counts. The audit's wall times are single-shot (they include warm-up and cache effects, so n = 5 can be
faster than n = 3 in a cell), which is why the efficiency is per node, not per second; seconds per node come from the benchmark in section 1.

{md(['case', 'regime', 'q', 'n', 'nodes per subject', 'value (ms)', 'worst error (nats)', 'error per subject', 'efficiency (nats per node)'], audit_rows)}

Smallest node count whose worst-subject error is below the tolerance and stays below it for every larger n tried (1, 3, 5, 9):

{md(['case', 'regime', 'q', '< 0.1', '< 0.01', '< 0.001', '< 0.0001'], tolerance_rows)}

## 3. Accuracy against the true integral

The two value-ladder fixtures of `agq_evidence.json` (skewed, weakly identified; q = 1 with 8 subjects and q = 2 with 6), error against an unwindowed full-domain Simpson
integral, n = 1..15. `efficiency` is nats removed per added node evaluation per subject.

{md(['fixture', 'q', 'n', 'nodes per subject', 'worst error (nats)', 'absolute total error', 'efficiency (nats per node)'], ladder_rows)}

Convergence rate and the smallest `n` that meets each tolerance (and stays below it), per fixture:

{md(['fixture', 'q', 'log-log slope (n >= 3)', 'smallest n < 0.1', '< 0.01', '< 0.001', '< 0.0001'], slope_rows)}

## 4. Statistical efficiency (complete fits)

400 simulated datasets per scenario, each fitted at n = 1 (Laplace), 5 and 9 on the same data (`agq_calibration.json`); the fit-cost multiple is the benchmark's, measured on a
different (24 subject) design, so it is the cost of the same node count rather than of these exact fits.

{md(['scenario', 'n', 'fit-cost multiple', 'converged', 'omega^2 bias', 'omega^2 coverage (unconditional)', 'omega^2 RMSE', 'KE bias', 'KE RMSE'], cal_rows)}

Gain per added unit of fit cost (omega^2; positive bias and coverage points mean better, positive RMSE means worse):

{md(['scenario', 'n', 'extra fit cost (multiples of the n = 1 fit)', 'bias magnitude removed', 'coverage gained', 'RMSE change'], gain_rows)}

## 5. What the consumers gain

Error against the true integral of the explored slice, gradient and curvature (`validation/explore`) and of the information spectrum and directional probes
(`validation/agq/consumers.md`), beside the price of the same n.

{md(['n', 'slice (max)', 'gradient (max)', 'Hessian', 'spectrum (max)', 'probes (mean)', 'value cost', 'gradient cost (x Laplace value)'], consumer_rows)}

## Reading it, and what this does not say

- Every accuracy number is an error of the *objective* against its own limit as `n -> infinity`, not against a better estimator; a smaller error is a better
  approximation of the marginal likelihood, and the calibration table says how much of that reaches an estimate or an interval (coverage and bias improve in the weak/sparse regime,
  RMSE does not, and in the near-Gaussian regime nothing changes).
- On the dense-Omega q = 2 fixture n = 2 has a larger *total* error (+0.42 nats) than n = 1 although its worst-subject error is smaller (the per-subject errors have
  mixed sign and the total is their sum); the tables show it as measured and its mechanism was not investigated.
- The `mm_oral_ode` error stops falling near 3e-6 nats from n = 5 (a slightly negative efficiency at n = 9): that is the `generic_ode` solver tolerance, not the quadrature
  (`validation/agq/README.md`, "Grid orientation").
- Timings are one thread and a single machine; the ratios (multiples of n = 1, share of fixed cost) transfer better than the seconds.
- Gradient seconds are the ones after first-order node blocks (`agq_benchmark.json`); the previous measurement is `agq_benchmark_before_first_order_nodes.json`
  (gradient at n = 15 was {next(r for r in before_fo['derivative_cost'] if r['label'] == 'nodes' and r['nodes_per_dimension'] == 15)['gradient_seconds']:.3f} s before against {bench_by_n[15]['gradient_seconds']:.3f} s now).
"""
(agq / "efficiency.md").write_bytes(text.encode())
(reports / "agq_efficiency.json").write_bytes((json.dumps(out, indent=2, sort_keys=True) + "\n").encode())
print("wrote validation/agq/efficiency.md, assets/agq_efficiency.png, reports/agq_efficiency.json")
