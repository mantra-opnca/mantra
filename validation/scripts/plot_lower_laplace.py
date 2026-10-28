#!/usr/bin/env python3
"""Figures of `validation/lower_laplace/` (issue #222) from `reports/lower_laplace_evidence.json`.

    MPLBACKEND=Agg python3 validation/scripts/plot_lower_laplace.py [ROOT]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
layer = root / "validation" / "lower_laplace"
report = json.loads((layer / "reports" / "lower_laplace_evidence.json").read_text())
(layer / "assets").mkdir(exist_ok=True)

OBJECTIVES = [
    ("LaplaceContinuous", "Laplace (exact curvature)"),
    ("LaplaceExpectedCurvatureContinuous", "expected-curvature Laplace"),
    ("FirstOrderConditionalGaussianContinuous", "conditional FO law"),
    ("FirstOrderGaussianContinuous", "FO law"),
]
COLOR = {name: ds.SERIES[i] for i, (name, _) in enumerate(OBJECTIVES)}


def save(fig, stem):
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(layer / "assets" / f"{stem}.{ext}", dpi=140)
    print(f"wrote assets/{stem}.{{svg,png}}")


# ---- Figure 1: accuracy --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
rows = report["derivatives"]
labels = [f"{r['case']}\n{r['quantity']}" for r in rows]
colors = [COLOR[r["objective"]] for r in rows]
ax.bar(range(len(rows)), [max(r["max_relative_error"], 1e-17) for r in rows], color=colors)
ax.set_yscale("log")
ax.set_xticks(range(len(rows)))
ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("worst relative error vs central differences")
ax.set_title("Exact derivatives against differences of the objective's own value")
ax.grid(axis="y")

ax = axes[1]
ref = report["reference"]
for k, (name, label) in enumerate(OBJECTIVES[1:3]):
    sub = [r for r in ref if r["objective"] == name]
    x = np.arange(len(sub)) + 0.25 * (k - 0.5)
    ax.scatter(x, [max(abs(r["production"] - r["reference"]), 1e-17) for r in sub],
               color=COLOR[name], marker="o", label=f"{label}: production vs reference")
    for r_i, r in enumerate(sub):
        for v in r["variants"].values():
            ax.scatter([x[r_i]], [abs(r["production"] - v)], color=COLOR[name], marker="x")
ax.scatter([], [], color=ds.TEXT_MUTED, marker="x", label="production vs a wrong variant")
ax.set_yscale("log")
ax.set_xlabel("subject (combined, then proportional fixture)")
ax.set_ylabel("|difference| of the subject term (nats)")
ax.set_title("Against the independent reference (mantra-reference)")
ax.legend(fontsize=7)
ax.grid(axis="y")
save(fig, "lower_laplace_accuracy")

# ---- Figure 2: the objectives along one coordinate, and the optimizers -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
profile = report["profile"]
shifts = [p["shift"] for p in profile["points"]]
for name, label in OBJECTIVES:
    values = np.array([p["values"][name] for p in profile["points"]])
    ax.plot(shifts, values, color=COLOR[name], label=label, lw=2)
ax.set_xlabel(f"shift of {profile['coordinate']} from the fixture's value")
ax.set_ylabel("population objective (nats)")
ax.set_title(f"The four objectives along one Omega coordinate ({profile['case']} fixture)")
ax.legend(fontsize=8)
ax.grid()

ax = axes[1]
opt = report["optimizers"]
x = np.arange(len(opt))
ax.bar(x - 0.2, [r["expected_curvature_gradient_norm"] for r in opt], 0.4,
       color=COLOR["LaplaceExpectedCurvatureContinuous"], label="|gradient| of the fitted objective")
ax.bar(x + 0.2, [r["laplace_gradient_norm"] for r in opt], 0.4,
       color=COLOR["LaplaceContinuous"], label="|gradient| of LaplaceContinuous there")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([r["optimizer"] for r in opt], rotation=30, ha="right")
ax.set_title("Each optimizer stationarizes the expected-curvature objective, not Laplace")
ax.legend(fontsize=8)
ax.grid(axis="y")
save(fig, "lower_laplace_objectives")

# ---- Figure 3: estimates and standard errors -------------------------------------------------------
estimates = report["estimates"]
parameters = [p["parameter"] for p in estimates[0]["parameters"]]
fig, axes = plt.subplots(1, len(parameters), figsize=(5 * len(parameters), 4.5))
for ax, parameter in zip(axes, parameters):
    for k, e in enumerate(estimates):
        p = next(q for q in e["parameters"] if q["parameter"] == parameter)
        se = p["standard_error"] or 0.0
        ax.errorbar([k], [p["estimate"]], yerr=[1.96 * se], fmt="o", color=COLOR[e["objective"]], capsize=4)
    ax.set_xticks(range(len(estimates)))
    ax.set_xticklabels([dict(OBJECTIVES)[e["objective"]] for e in estimates], rotation=30, ha="right", fontsize=8)
    ax.set_title(parameter)
    ax.grid(axis="y")
fig.suptitle("One simulated population fitted under each objective (estimate +/- 1.96 SE)")
save(fig, "lower_laplace_estimates")
