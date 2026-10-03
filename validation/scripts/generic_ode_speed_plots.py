#!/usr/bin/env python3
"""Plots for validation/generic_ode_speed (issue #253) from the checked-in reports.

Usage: generic_ode_speed_plots.py REPO_ROOT
Reads reports/tolerance_sweep_*.json and reports/stepper_policy_*.json; writes tolerance_sweep.png and
stepper_policy.png. The profile plot is written by generic_ode_speed_profile.py.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

out = root / "validation/generic_ode_speed"
case = "warfarin_ode_laplace"
ds.use()

tol = json.loads((out / f"reports/tolerance_sweep_{case}.json").read_text())["rows"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
x = [f"{r['rtol']:.0e}" for r in tol]
colors = [ds.SERIES[0] if r["converged"] else ds.ORANGE for r in tol]
axes[0].bar(x, [r["wall_seconds"] for r in tol], color=colors)
axes[0].set_yscale("log")
axes[0].set_title("wall time by rtol (orange = did not converge)")
axes[0].set_xlabel("rtol (atol = 1e-2 x rtol)")
axes[0].set_ylabel("seconds")
axes[1].bar(x, [r["max_rel_param_dev_vs_ref"] if r["max_rel_param_dev_vs_ref"] > 0 else float("nan") for r in tol], color=colors)
axes[1].set_yscale("log")
axes[1].set_title("max relative parameter deviation vs rtol 1e-8")
axes[1].set_xlabel("rtol")
for ax in axes:
    ax.grid(axis="y")
fig.tight_layout()
fig.savefig(out / "tolerance_sweep.png", dpi=130)

pol = json.loads((out / f"reports/stepper_policy_{case}.json").read_text())["rows"]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.barh([r["policy"] for r in pol][::-1], [r["wall_seconds"] for r in pol][::-1], color=ds.SERIES[1])
ax.set_xlabel("wall seconds (full fit to convergence, one thread, run alone)")
ax.set_title("stepper policy: nothing beats bdf everywhere")
ax.grid(axis="x")
fig.tight_layout()
fig.savefig(out / "stepper_policy.png", dpi=130)

wid = json.loads((out / "reports/higher_order_width_sweep.json").read_text())["points"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for i, pol_name in enumerate(["dense", "hessian", "hessian_vector"]):
    q = [p for p in wid if p["policy"] == pol_name]
    w = [p["mean_augmented_state_width"] for p in q]
    axes[0].plot(w, [p["us_per_step"] for p in q], "o-", color=ds.SERIES[i], label=pol_name)
    axes[1].plot(w, [p["wall_time_ms"] for p in q], "o-", color=ds.SERIES[i], label=pol_name)
for ax, title, ylab in [(axes[0], "time per BDF step", "microseconds"), (axes[1], "time per higher-order solve", "milliseconds")]:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("augmented state width")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
fig.tight_layout()
fig.savefig(out / "higher_order_width.png", dpi=130)

bench = json.loads((root / "validation/ferx/reports/optimizer_benchmark.json").read_text())["rows"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, c in zip(axes, ["warfarin_ode_laplace", "mm_oral_ode"]):
    rows = json.loads((out / f"reports/noise_floor_{c}.json").read_text())["rows"]
    rows = [r for r in rows if not r["failed"]]
    labels = [r["arm"].replace("+", "\n+") for r in rows]
    colors = [ds.SERIES[0] if r["arm"].startswith("baseline") else ds.SERIES[2] for r in rows]
    ax.bar(labels, [r["wall_seconds"] for r in rows], color=colors)
    ferx = [r["wall_seconds"] for r in bench if r["tool"] == "ferx" and r["case"] == c and r["optimizer"] == "nlopt_lbfgs" and not r["failed"]][0]
    ax.plot([], [], "s", color=ds.SERIES[0], label="before (baseline build)")
    ax.plot([], [], "s", color=ds.SERIES[2], label="noise-aware mode search")
    ax.axhline(ferx, color=ds.ORANGE, ls="--", label=f"FeRx nlopt_lbfgs ({ferx:.1f} s)")
    ax.set_yscale("log")
    ax.set_ylim(top=max(r["wall_seconds"] for r in rows) * 6)
    ax.set_title(f"{c}: wall time, one thread", fontsize=10)
    ax.set_ylabel("seconds")
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="y")
    ax.legend()
fig.tight_layout()
fig.savefig(out / "mode_search.png", dpi=130)

# The explicit tolerance knob (issue #251, #253 stage 4): wall time and the shift of the optimum against rtol.
fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
for col, c in enumerate(["warfarin_ode_laplace", "mm_oral_ode"]):
    rows = json.loads((out / f"reports/noise_floor_rtol_{c}.json").read_text())["rows"]
    for i, opt in enumerate(["lbfgs", "rtr"]):
        pts = [(float(r["arm"].split("@")[1]), r) for r in rows if not r["failed"] and r["arm"].startswith(opt + "@")]
        xs = [p[0] for p in pts]
        axes[0, col].plot(xs, [r["wall_seconds"] for _, r in pts], "o-", color=ds.SERIES[i], label=opt)
        axes[1, col].plot(xs, [max(abs(r["objective_shift_vs_reference"]), 1e-9) for _, r in pts], "o-", color=ds.SERIES[i], label=opt)
        for x, r in pts:  # a ring marks a fit that did not report converged
            if not r["converged"]:
                for ax, y in ((axes[0, col], r["wall_seconds"]), (axes[1, col], max(abs(r["objective_shift_vs_reference"]), 1e-9))):
                    ax.plot([x], [y], "o", mfc="none", mec="white", ms=11, mew=1.6)
    axes[0, col].set_title(f"{c}: wall time")
    axes[0, col].set_ylabel("seconds")
    axes[1, col].set_title(f"{c}: |objective shift| vs rtol 1e-8")
    axes[1, col].set_ylabel("nats")
    for ax in axes[:, col]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("rtol (atol = 1e-2 x rtol); ringed = did not report converged")
        ax.grid(True)
        ax.legend()
fig.tight_layout()
fig.savefig(out / "tolerance_knob.png", dpi=130)

# Issue #254: the same fits, one thread, before this series (baseline e31d099e) and after it, against FeRx.
# Rows come from the stage reports; FeRx's `nlopt_lbfgs` figures are validation/ferx/README.md's (2.4 s, 3.6 s).
def _row(report, arm):
    return next(r for r in json.loads((out / f"reports/{report}.json").read_text())["rows"] if r["arm"] == arm)


gap = {
    "warfarin_ode_laplace": {
        "FeRx": 2.4,
        "rtr": (
            _row("jet_product_plans_warfarin_ode_laplace", "baseline rtr"),
            _row("rtr_product_reuse_warfarin_ode_laplace", "rtr"),
        ),
        "lbfgs (adjoint)": (
            _row("jet_product_plans_warfarin_ode_laplace", "baseline lbfgs+adjoint"),
            _row("outer_noise_floor_warfarin_ode_laplace", "lbfgs"),
        ),
    },
    "mm_oral_ode": {
        "FeRx": 3.6,
        "rtr": (
            _row("jet_product_plans_mm_oral_ode", "baseline rtr"),
            _row("tape_allocation_mm_oral_ode", "rtr"),
        ),
        "lbfgs (adjoint)": (
            _row("outer_noise_floor_mm_oral_ode", "baseline lbfgs"),
            _row("outer_noise_floor_mm_oral_ode", "lbfgs"),
        ),
    },
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (c, arms) in zip(axes, gap.items()):
    names = [k for k in arms if k != "FeRx"]
    xs = range(len(names))
    ax.bar([x - 0.2 for x in xs], [arms[n][0]["wall_seconds"] for n in names], 0.4, color=ds.SERIES[1], label="before (e31d099e)")
    ax.bar([x + 0.2 for x in xs], [arms[n][1]["wall_seconds"] for n in names], 0.4, color=ds.SERIES[0], label="after")
    ax.axhline(arms["FeRx"], color=ds.ORANGE, ls="--", label="FeRx nlopt_lbfgs")
    ax.set_xticks(list(xs), names)
    ax.set_yscale("log")
    ax.set_ylabel("seconds (one thread, run alone)")
    ax.set_title(c)
    ax.grid(axis="y")
    ax.legend()
fig.tight_layout()
fig.savefig(out / "fit_gap_254.png", dpi=130)
