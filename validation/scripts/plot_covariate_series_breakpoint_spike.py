#!/usr/bin/env python3
"""Dashboard for the issue #60 Stage 2 series-breakpoint spike.

Panel A: the "baseline" case's trajectory — the correct two-segment piecewise curve (weight
changes at t_break) against the monolithic-wrong curve that never re-reads the covariate, showing
the breakpoint is doing real work, not a distinction without a difference.

Panel B: per-case relative error against the two oracles (symbolic closed-form gradient,
finite-difference cross-check of that oracle itself), log-scale against the spike's own gates.
"""
import json
import math
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dashboard_style as ds

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SPIKE = ROOT / "validation" / "covariate_series_breakpoint_spike"
REPORT = json.loads((SPIKE / "reports" / "covariate_series_breakpoint_spike.json").read_text())
ASSETS = SPIKE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

ds.use()

baseline = next(c for c in REPORT["cases"] if c["label"] == "baseline")


def value_at(t, y0, cl_pop, v, theta, wt1, wt2, t_break):
    def cl_of(wt):
        return cl_pop * (wt / 70.0) ** theta

    if t <= t_break:
        cl = cl_of(wt1)
        return y0 * math.exp(-(cl / v) * t)
    y_break = value_at(t_break, y0, cl_pop, v, theta, wt1, wt2, t_break)
    cl = cl_of(wt2)
    return y_break * math.exp(-(cl / v) * (t - t_break))


def monolithic_wrong_at(t, y0, cl_pop, v, theta, wt1):
    cl = cl_pop * (wt1 / 70.0) ** theta
    return y0 * math.exp(-(cl / v) * t)


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle(
    "Issue #60 Stage 2 spike: series-change breakpoint via per-segment ForwardValue reseed",
    fontsize=13, fontweight="bold", color=ds.TEXT_LIGHT,
)

# Panel A: trajectory
times = [i * baseline["t_end"] / 200 for i in range(201)]
correct = [
    value_at(
        t, baseline["y0"], baseline["cl_pop"], baseline["v"], baseline["theta"],
        baseline["wt1"], baseline["wt2"], baseline["t_break"],
    )
    for t in times
]
wrong = [
    monolithic_wrong_at(
        t, baseline["y0"], baseline["cl_pop"], baseline["v"], baseline["theta"], baseline["wt1"]
    )
    for t in times
]
ax_a.set_title(
    f"A. Baseline case: WT {baseline['wt1']:.0f}→{baseline['wt2']:.0f} kg at "
    f"t={baseline['t_break']:.2f}",
    fontsize=11, fontweight="bold", color=ds.TEXT_LIGHT,
)
ax_a.plot(times, correct, color=ds.TEAL, lw=2.2, label="Correct (segmented, breakpoint honored)")
ax_a.plot(times, wrong, color=ds.ORANGE, lw=2.0, ls="--", label="Wrong (covariate read once at t=0)")
ax_a.axvline(baseline["t_break"], color=ds.PURPLE, lw=1.3, ls=":", label="Series-change breakpoint")
ax_a.set_xlabel("Time", color=ds.TEXT_LIGHT)
ax_a.set_ylabel("Central compartment amount", color=ds.TEXT_LIGHT)
ax_a.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_a.legend(loc="upper right", fontsize=8.5, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel B: per-case relative errors, log scale
labels = [c["label"] for c in REPORT["cases"]]
value_err = [max(c["value_relative_error"], 1e-17) for c in REPORT["cases"]]
grad_err = [max(c["gradient_relative_error_vs_symbolic"], 1e-17) for c in REPORT["cases"]]
oracle_self_err = [max(c["symbolic_vs_finite_difference_relative_error"], 1e-17) for c in REPORT["cases"]]

x = range(len(labels))
width = 0.26
ax_b.set_title("B. Method-under-test vs. two independent oracles (log scale)", fontsize=11, fontweight="bold", color=ds.TEXT_LIGHT)
ax_b.bar([i - width for i in x], [math.log10(v) for v in value_err], width, color=ds.TEAL, label="value vs. closed form")
ax_b.bar(list(x), [math.log10(v) for v in grad_err], width, color=ds.BLUE, label="gradient vs. symbolic oracle")
ax_b.bar([i + width for i in x], [math.log10(v) for v in oracle_self_err], width, color=ds.PINK, label="symbolic vs. finite-difference")
ax_b.axhline(math.log10(1e-10), color=ds.TEAL, lw=1.0, ls=":", alpha=0.8)
ax_b.axhline(math.log10(1e-4), color=ds.PINK, lw=1.0, ls=":", alpha=0.8, label="gates (1e-10 value/gradient, 1e-4 oracle self-check)")
ax_b.set_xticks(list(x))
ax_b.set_xticklabels(labels, rotation=30, ha="right", fontsize=8, color=ds.TEXT_MUTED)
ax_b.set_ylabel("log10(relative error)", color=ds.TEXT_LIGHT)
ax_b.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")
ax_b.legend(loc="upper left", fontsize=7.5, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

plt.tight_layout(rect=[0, 0, 1, 0.94])
png = ASSETS / "covariate-series-breakpoint-spike.png"
svg = ASSETS / "covariate-series-breakpoint-spike.svg"
fig.savefig(png, dpi=200, facecolor=ds.BG_DARK)
fig.savefig(svg, facecolor=ds.BG_DARK)
plt.close(fig)
print(f"Saved {png} and {svg}")
