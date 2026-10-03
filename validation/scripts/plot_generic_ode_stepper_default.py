#!/usr/bin/env python3
"""Plots for validation/generic_ode_stepper_default (issue #251) from the checked-in reports.

Usage: plot_generic_ode_stepper_default.py REPO_ROOT
Reads reports/stepper_grid.json, mode_accuracy.json and stepper_fit_cost.json; writes accuracy_vs_rtol.png,
mode_accuracy.png, stiffness_ladder.png and fit_cost.png.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

out = root / "validation/generic_ode_stepper_default"
ds.use()
COLOR = {"bdf": ds.ORANGE, "tsit45": ds.TEAL, "auto": ds.PURPLE, "esdirk34": ds.BLUE, "rodas4": ds.PINK}
ORDERS = [("value_only", "err_prediction", "value-only (prediction)"), ("first_order", "err_gradient", "first order (gradient)"),
          ("second_order", "err_hessian", "second order (Hessian)"), ("higher_order", "err_gradient", "higher order (gradient)")]
rows = json.loads((out / "reports/stepper_grid.json").read_text())["rows"]


def worst(case, method, rtol, order, key):
    vals = [r[key] for r in rows if r["case"] == case and r["method"] == method and r["rtol"] == rtol and r["order"] == order
            and r["ok"] and r.get(key) is not None]
    return max(vals) if vals else None


# 1. Accuracy against the oracle versus rtol, non-stiff cases, bdf versus tsit45.
fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
for r_i, case in enumerate(["mm_oral_ode", "warfarin_ode_laplace"]):
    for c_i, (order, key, title) in enumerate(ORDERS):
        ax = axes[r_i][c_i]
        for method in ("bdf", "tsit45"):
            pts = [(rt, worst(case, method, rt, order, key)) for rt in (1e-6, 1e-8, 1e-10, 1e-12)]
            pts = [(x, y) for x, y in pts if y]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLOR[method], label=method)
        ax.plot([1e-12, 1e-6], [1e-12, 1e-6], ":", color=ds.TEXT_MUTED, lw=1, label="error = rtol")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{case}\n{title}", fontsize=9)
        ax.grid(True)
        if r_i == 1:
            ax.set_xlabel("rtol")
        if c_i == 0:
            ax.set_ylabel("worst relative error vs oracle")
axes[0][0].legend(fontsize=8)
fig.suptitle("Accuracy against the independent oracle at every derivative order: bdf's error per rtol is ~100x tsit45's")
fig.tight_layout()
fig.savefig(out / "accuracy_vs_rtol.png", dpi=130)

# 2. Where the conditional mode lands.
mode = json.loads((out / "reports/mode_accuracy.json").read_text())
arms = list(mode["arms"])
metrics = [("mode_distance", "distance of reported mode from true mode"), ("true_score_at_mode", "true score at reported mode"),
           ("q_error_at_mode", "relative error of Q at reported mode")]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
shipped = [a for a in arms if a.startswith("shipped")]
for ax, (key, title) in zip(axes, metrics):
    vals = [max(r[key] for r in mode["rows"] if r["arm"] == a) for a in arms]
    colors = [ds.PURPLE if a in shipped else (ds.TEAL if "tsit45" in a else ds.ORANGE) for a in arms]
    ax.barh(arms[::-1], vals[::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x")
fig.suptitle("Conditional-mode accuracy vs SciPy DOP853 (worst of 20 subjects x 2 points); purple = shipped default")
fig.tight_layout()
fig.savefig(out / "mode_accuracy.png", dpi=130)

# 3. Stiffness ladder: second-order solve cost, bdf vs tsit45 vs auto; X = typed failure.
ladder = sorted({float(r["case"].split("_")[-1]) for r in rows if r["case"].startswith("tmdd_kon_")})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, order in zip(axes, ["value_only", "second_order"]):
    for method in ("bdf", "tsit45", "auto"):
        xs, ys, fx = [], [], []
        for kon in ladder:
            rs = [r for r in rows if r["case"] == f"tmdd_kon_{kon:g}" and r["method"] == method and r["rtol"] == 1e-8 and r["order"] == order]
            if not rs:
                continue
            if rs[0]["ok"]:
                xs.append(kon)
                ys.append(rs[0]["wall_ms"])
            else:
                fx.append(kon)
        ax.plot(xs, ys, "o-", color=COLOR[method], label=method)
        if fx:
            ax.plot(fx, [ax.get_ylim()[1]] * len(fx) if not ys else [max(ys) * 3] * len(fx), "x", color=COLOR[method], ms=10, mew=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("TMDD binding rate kon (stiffness)")
    ax.set_ylabel("ms per subject solve (rtol 1e-8)")
    ax.set_title(f"{order} (x = typed failure)")
    ax.grid(True)
axes[0].legend()
fig.tight_layout()
fig.savefig(out / "stiffness_ladder.png", dpi=130)

# 4. Whole fits: wall time against how far the optimum lands from the tightest reference.
fit = json.loads((out / "reports/stepper_fit_cost.json").read_text())["rows"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
palette = {}
for ax, case in zip(axes, ["mm_oral_ode", "warfarin_ode_laplace"]):
    for i, r in enumerate(x for x in fit if x["case"] == case):
        color = palette.setdefault(r["arm"], ds.SERIES[len(palette) % len(ds.SERIES)])
        dev = r.get("max_rel_parameter_deviation_vs_reference")
        ax.scatter(r["wall_seconds"], dev if dev else 1e-9, s=70, color=color, label=r["arm"] if case == "mm_oral_ode" else None)
    ax.set_yscale("log")
    ax.set_xlabel("fit wall time (s, one thread, rtr)")
    ax.set_ylabel("max relative parameter deviation vs tsit45@1e-10 reference")
    ax.set_title(case)
    ax.grid(True)
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(out / "fit_cost.png", dpi=130)
print("wrote plots to", out)
