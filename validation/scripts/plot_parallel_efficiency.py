#!/usr/bin/env python3
"""Parallel-efficiency plot (issue #23) from reports/parallel_efficiency.json. Usage: plot_parallel_efficiency.py REPO_ROOT

Top row per case: speedup against thread count (observed, with the longest-processing-time imbalance ceiling for the MANTRA
`rtr` and FeRx `nlopt_lbfgs` arms, and the ideal line). Bottom row: parallel efficiency. Last column: each subject's share of
the one-iteration cost, which is what limits a 10-20 subject cohort.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
ferx = root / "validation/ferx"
rep = json.loads((ferx / "reports/parallel_efficiency.json").read_text())
rows = rep["rows"]
cases = list(dict.fromkeys(r["case"] for r in rows))
arms = list(dict.fromkeys((r["tool"], r["optimizer"]) for r in rows))
colour = {a: ds.SERIES[i % len(ds.SERIES)] for i, a in enumerate(arms)}
style = {"mantra": "-", "ferx": "--"}
fig, axes = plt.subplots(2, len(cases) + 1, figsize=(6.2 * (len(cases) + 1), 9), squeeze=False)
for j, case in enumerate(cases):
    top, bot = axes[0][j], axes[1][j]
    ts = sorted({r["threads"] for r in rows if r["case"] == case})
    top.plot(ts, ts, color=ds.TEXT_LIGHT, ls=":", lw=1, label="ideal")
    for tool, label in arms:
        pts = sorted((r for r in rows if r["case"] == case and r["tool"] == tool and r["optimizer"] == label and not r["failed"] and "speedup" in r),
                     key=lambda r: r["threads"])
        if not pts:
            continue
        x = [r["threads"] for r in pts]
        top.plot(x, [r["speedup"] for r in pts], marker="o", color=colour[(tool, label)], ls=style[tool], label=f"{tool} {label}")
        bot.plot(x, [r["efficiency"] for r in pts], marker="o", color=colour[(tool, label)], ls=style[tool])
        if label in ("rtr", "nlopt_lbfgs") and all("lpt_speedup_ceiling" in r for r in pts):
            top.plot(x, [r["lpt_speedup_ceiling"] for r in pts], color=colour[(tool, label)], ls=":", lw=1.4, alpha=0.8)
    n = rep["protocol"]["subjects"][case]
    top.set_title(f"{case} ({n} subjects)", fontsize=10)
    top.set_ylabel("speedup vs 1 thread (dotted coloured = imbalance ceiling)")
    bot.set_ylabel("parallel efficiency (speedup / threads)")
    bot.axhline(1.0, color=ds.TEXT_LIGHT, ls=":", lw=1)
    for ax in (top, bot):
        ax.set_xlabel("threads")
        ax.set_xticks(ts)
        ax.grid(True)
    top.legend(fontsize=7, loc="upper left")
ax = axes[0][len(cases)]
tool_arm = {"mantra": ("mantra", "rtr"), "ferx": ("ferx", "nlopt_lbfgs")}  # the arms whose one-iteration costs were measured
for ci, case in enumerate(cases):
    for tool, arm in tool_arm.items():
        ps = [r["wall_seconds"] for r in rep["per_subject"] if r["case"] == case and r["tool"] == tool and r["wall_seconds"]]
        if not ps:
            continue
        shares = sorted((w / sum(ps) for w in ps), reverse=True)
        ax.plot(range(1, len(shares) + 1), shares, marker="o", ms=4, color=colour[arm], ls="-" if ci == 0 else "--",
                label=f"{tool} {arm[1]}, {case}")
        ax.axhline(1 / len(shares), color=colour[arm], ls=":", lw=0.8, alpha=0.5)
ax.set_title("per-subject share of one-iteration cost (sorted; dotted = equal share)", fontsize=10)
ax.set_xlabel("subject rank")
ax.set_ylabel("share of total cost")
ax.grid(True)
ax.legend(fontsize=7)
axes[1][len(cases)].axis("off")
axes[1][len(cases)].text(0.0, 0.9, "Dotted coloured lines in the speedup panels are the\nlongest-processing-time ceiling from these per-subject\ncosts (rtr for MANTRA arms, nlopt_lbfgs for FeRx).\nCost panel: solid = " + cases[0] + ",\ndashed = " + (cases[1] if len(cases) > 1 else "-") + ".",
                         fontsize=8, color=ds.TEXT_MUTED, va="top")
fig.suptitle("Parallel efficiency, MANTRA vs FeRx (process wall, median of interleaved repeats)")
fig.tight_layout(rect=(0, 0, 1, 0.96))
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/parallel_efficiency.{ext}", dpi=130)
print("wrote assets/parallel_efficiency.{svg,png}")
