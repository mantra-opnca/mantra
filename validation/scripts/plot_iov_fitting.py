#!/usr/bin/env python3
"""Plots for validation/iov_fitting/ from reports/iov_fitting_inner_treatments.json."""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
LAYER = ROOT / "validation" / "iov_fitting"
REPORT = LAYER / "reports" / "iov_fitting_inner_treatments.json"
ASSETS = LAYER / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(REPORT.read_text())

plt.style.use("dark_background")
BG = "#0b1020"
CARD = "#111827"
COLORS = ["#60a5fa", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#f87171"]


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(CARD)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


# 3. IOV: inner Newton work and wall time per treatment
cases = report["iov"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=BG)
arm_names = ["cold_start/fd_logdet", "warm_start/fd_logdet", "warm_start_with_predictor/fd_logdet", "inexact_inner_1/fd_logdet", "inexact_inner_3/fd_logdet"]
short = ["cold", "warm", "warm+predictor", "inexact k=1", "inexact k=3"]
width = 0.8 / len(cases)
for ci, case in enumerate(cases):
    arms = {arm["arm"]: arm for arm in case["arms"]}
    label = f"{case['subjects']} subj x {case['occasions_per_subject']} occ"
    inner = [arms[name]["counters"]["inner_newton_iterations"] if arms.get(name, {}).get("converged") else 0 for name in arm_names]
    wall = [arms[name]["wall_ms"] if arms.get(name, {}).get("converged") else 0 for name in arm_names]
    offs = [i + (ci - (len(cases) - 1) / 2) * width for i in range(len(arm_names))]
    axes[0].bar(offs, inner, width=width, color=COLORS[ci], label=label)
    axes[1].bar(offs, wall, width=width, color=COLORS[ci], label=label)
for ax, title, ylabel in [(axes[0], "IOV: inner Newton iterations per fit", "iterations"), (axes[1], "IOV: wall time per fit", "ms")]:
    ax.set_xticks(range(len(arm_names)))
    ax.set_xticklabels(short, rotation=15)
    style(ax, title, "inner treatment", ylabel)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "iov_inner_treatments.png", dpi=130, facecolor=BG)

# 4. IOV: objective traces, largest cohort, fd vs excluded log-det
case = max(cases, key=lambda c: c["subjects"] * c["occasions_per_subject"])
arms = {arm["arm"]: arm for arm in case["arms"]}
fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
best = min(arm["objective"] for arm in case["arms"] if arm.get("converged"))
for color, name in zip(COLORS, arm_names + ["warm_start/logdet_excluded"]):
    arm = arms.get(name)
    if not arm or "trace" not in arm:
        continue
    values = [max(step["objective"] - best, 1e-12) for step in arm["trace"]]
    ax.semilogy(values, color=color, marker="o", ms=3, label=f"{name} ({'conv' if arm['converged'] else 'not conv'})")
style(ax, f"IOV {case['subjects']} subjects x {case['occasions_per_subject']} occasions: objective above the best", "outer iteration", "objective - best (log)")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(ASSETS / "iov_objective_traces.png", dpi=130, facecolor=BG)
print(f"wrote plots to {ASSETS}")
