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
fig, axes = plt.subplots(3, len(cases), figsize=(4.6 * len(cases), 13), squeeze=False)
for j, case in enumerate(cases):
    cr = [r for r in rows if r["case"] == case]
    labels = [f"{r['tool']}:{r['optimizer']}" for r in cr]
    y = np.arange(len(cr))
    ax = axes[0, j]
    wall = [r.get("wall_seconds_net_of_fixed", r["wall_seconds"]) if not r["failed"] else np.nan for r in cr]
    ax.barh(y, [max(w, 1e-3) if w == w else 0 for w in wall], color=[colour[r["tool"]] for r in cr],
            hatch=None, alpha=0.9)
    for yi, r in zip(y, cr):
        if r["failed"]:
            ax.text(1e-3, yi, " failed", va="center", fontsize=7, color=ds.TEXT_MUTED)
        elif not r["converged"]:
            ax.text(max(r.get("wall_seconds_net_of_fixed", r["wall_seconds"]), 1e-3), yi, " not converged", va="center", fontsize=7, color=ds.TEXT_MUTED)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_title(case, fontsize=9)
    ax.set_xlabel("wall seconds (MANTRA net of fixed cost)")
    ax.grid(axis="x")
    ax = axes[1, j]
    its = [r["iterations"] if not r["failed"] else 0 for r in cr]
    ax.barh(y, its, color=[colour[r["tool"]] for r in cr], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([] if j else labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("outer iterations (each tool's own unit)")
    ax.grid(axis="x")
    ax = axes[2, j]
    gap = [r["gap_to_best_nats"] if (not r["failed"] and r.get("gap_to_best_nats") is not None) else np.nan for r in cr]
    ax.barh(y, [max(g, 1e-9) if g == g else 0 for g in gap], color=[colour[r["tool"]] for r in cr], alpha=0.9)
    ax.axvline(1e-3, color=ds.TEXT_LIGHT, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([] if j else labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("final objective above the best arm (nats; dashed = 1e-3)")
    ax.grid(axis="x")
handles = [plt.Rectangle((0, 0), 1, 1, color=colour[t]) for t in ("mantra", "ferx")]
fig.legend(handles, ["MANTRA", "FeRx"], loc="upper right")
fig.suptitle("Single-core optimizer comparison on one objective (MANTRA exact one-node Laplace re-scored at each arm's final parameters)")
fig.tight_layout(rect=(0, 0, 1, 0.97))
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/optimizer_benchmark.{ext}", dpi=130)
print("wrote assets/optimizer_benchmark.{svg,png}")
