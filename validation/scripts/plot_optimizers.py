#!/usr/bin/env python3
"""Optimizer benchmark plot (issue #23) from reports/optimizer_benchmark.json. Usage: plot_optimizers.py REPO_ROOT"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
ferx = root / "validation/ferx"
bench = json.loads((ferx / "reports/optimizer_benchmark.json").read_text())
rows = bench["rows"]
cases = list(dict.fromkeys(r["case"] for r in rows))
colour = {"mantra": ds.SERIES[0], "ferx": ds.SERIES[1]}
cap = bench["protocol"].get("timeout_seconds", 900)
fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), squeeze=False)
for ax, case in zip(axes.ravel(), cases):
    cr = [r for r in rows if r["case"] == case]
    ok = [r for r in cr if not r["failed"] and r.get("gap_to_best_nats") is not None]
    for r in ok:
        t = max(r.get("wall_seconds_net_of_fixed", r["wall_seconds"]), 1e-2)
        g = max(r["gap_to_best_nats"], 1e-10)
        ax.scatter(t, g, s=70, color=colour[r["tool"]], marker="o" if r["converged"] else "X", zorder=3,
                   edgecolor="white" if not r["converged"] else "none", linewidth=0.8)
        ax.annotate(r["optimizer"], (t, g), xytext=(4, 4), textcoords="offset points", fontsize=7, color=ds.TEXT_MUTED)
    n_fail = [r for r in cr if r["failed"]]
    if n_fail:
        import textwrap
        ax.text(0.02, 0.02, textwrap.fill("failed or timed out (180 s on ODE cases): " + ", ".join(f"{r['tool']}:{r['optimizer']}" for r in n_fail), 58),
                transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=ds.TEXT_MUTED)
    ax.axhline(1e-3, color=ds.TEXT_LIGHT, ls="--", lw=1)
    if "ode" in case:
        ax.axvline(180, color=ds.TEXT_LIGHT, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(case, fontsize=10)
    ax.set_xlabel("wall seconds (MANTRA net of fixed cost; lower is faster)")
    ax.set_ylabel("final objective above best arm (nats)")
    ax.grid(True)
handles = [plt.Line2D([], [], marker="o", ls="", color=colour[t]) for t in ("mantra", "ferx")] + [plt.Line2D([], [], marker="X", ls="", color="white")]
fig.legend(handles, ["MANTRA", "FeRx", "stopped unconverged (iteration cap)"], loc="lower center", ncol=3)
fig.suptitle("Single-core optimizers: time versus accuracy on one objective (MANTRA exact one-node Laplace at each arm's final parameters); dashed = 1e-3 nats")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/optimizer_benchmark.{ext}", dpi=130)
print("wrote assets/optimizer_benchmark.{svg,png}")
