#!/usr/bin/env python3
"""Summary figure for validation/optimizer_invariance (issue #42)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dashboard_style as ds  # noqa: E402
import evidence_tier  # noqa: E402

if len(sys.argv) != 3 or sys.argv[2] not in evidence_tier.MODES:
    sys.exit("usage: plot_optimizer_invariance.py ROOT smoke|full")
ROOT = Path(sys.argv[1]).resolve()
MODE = sys.argv[2]
OUT = ROOT / "validation" / "optimizer_invariance"
R = OUT / "reports"
oracle = json.loads((R / "analytical_oracle.json").read_text())
fp = json.loads((R / "production_fixed_point.json").read_text())
fits = json.loads(evidence_tier.report_path(R, "production_fits", MODE).read_text())
sweep = json.loads((R / "production_step_sweep.json").read_text())

ds.use()
fig, ax = plt.subplots(2, 3, figsize=(19, 9))

# (a) retraction sweep: chart-additive vs exponential map
a = ax[0, 0]
for i, r in enumerate(x for x in oracle["retraction"] if x["log_log_slopes"]["chart_vs_exponential"] is not None):
    alpha = [row["alpha"] for row in r["rows"]]
    d = [max(row["chart_vs_exponential"], 1e-17) for row in r["rows"]]
    a.loglog(alpha, d, "o-", color=ds.SERIES[i % 5], label=r["case"].split("/")[0][6:] + " " + r["case"].split("->")[1])
ref = np.array([2.0 ** -8, 1.0])
a.loglog(ref, 0.3 * ref**2, "--", color=ds.TEXT_MUTED, label="slope 2")
a.set(xlabel="step α", ylabel="‖chart trial − exponential map‖", title="Retraction disagreement is O(α²)")
a.legend(fontsize=7)
a.grid(True)

# (b) mapped-direction error by pair x metric at ridge 0 (undamped) and default ridge
a = ax[0, 1]
pairs = [p["name"] for p in fp["pairs"]]
kinds = ["natural_gradient", "fisher", "rtr_metric"]
width = 0.25
for j, k in enumerate(kinds):
    vals = []
    for p in pairs:
        row = next(r for r in fp["fixed_point"] if r["pair"] == p and r["kind"] == k and r["ridge"] == 0.0)
        vals.append(max(row["direction_rel_err"], 1e-18))
    a.bar(np.arange(len(pairs)) + (j - 1) * width, vals, width, color=ds.SERIES[j], label=k)
a.axhline(1e-7, color=ds.PINK, ls="--", lw=1, label="gate 1e-7")
a.set_yscale("log")
a.set_xticks(range(len(pairs)), [p.replace("_", "\n") for p in pairs], fontsize=8)
a.set(ylabel="‖J d_B − d_A‖ / max(1, ‖d_A‖)", title="Production fixed point (ridge 0)")
a.legend(fontsize=7)

# (c) ridge loss on the nonlinear-Omega chart
a = ax[1, 0]
ridges = sorted({r["ridge"] for r in fp["fixed_point"]})
xs = [max(x, 1e-14) for x in ridges]
for j, k in enumerate(kinds):
    vals = [max(next(r for r in fp["fixed_point"] if r["pair"] == "omega_swap_q2" and r["kind"] == k
                     and r["ridge"] == x)["direction_rel_err"], 1e-18) for x in ridges]
    a.loglog(xs, vals, "o-", color=ds.SERIES[j], label=f"{k} (coordinate policy)")
ten = [max(next(r for r in fp["fixed_point"] if r["pair"] == "omega_swap_q2" and r["kind"] == "fisher"
                and r["ridge"] == x)["tensorial_regularizer_direction_rel_err"], 1e-18) for x in ridges]
a.loglog(xs, ten, "s--", color=ds.PINK, label="tensorial regularizer (fisher)")
a.set(xlabel="metric_ridge (0 plotted at 1e-14)", ylabel="mapped-direction error",
      title="Damping: coordinate ridge vs covariant regularizer (omega_swap_q2)")
a.legend(fontsize=7)
a.grid(True)

# (d) endpoint vs path
a = ax[1, 1]
opts = ["rtr", "natural-gradient", "fisher", "euclidean", "bfgs"]
sel = [p for p in pairs if p in ("raw_vs_log", "omega_swap_q2")]
for j, opt in enumerate(opts):
    for i, p in enumerate(sel):
        f = next(f for f in fits["fits"] if f["pair"] == p and f["optimizer"] == opt)
        a.scatter(max(f["final_natural_rel_diff"], 1e-16), max(f["max_objective_trajectory_diff"], 1e-16),
                  color=ds.SERIES[j], marker="os"[i], s=60, label=opt if i == 0 else None)
a.set(xscale="log", yscale="log", xlabel="final natural-scale difference (endpoint)",
      ylabel="max objective-trajectory difference (path)",
      title="Same endpoint ≠ same path (o raw_vs_log, □ omega_swap_q2)")
a.legend(fontsize=7)
a.grid(True)

# (e) production fixed-step sweep
a = ax[0, 2]
i = 0
for r in sweep["rows"]:
    if r["coincident"] or r["kind"] == "rtr_metric":
        continue
    d = [max(x, 1e-17) if x is not None else np.nan for x in r["mapped_trial_difference"]]
    a.loglog(r["alphas"], d, "o-" if r["declared_commute"] else "s--", color=ds.SERIES[i % 5],
             label=f"{r['pair']} / {r['kind']} (slope {r['fitted_slope']:.2f})")
    i += 1
ref = np.array([2.0 ** -8, 1.0])
a.loglog(ref, 0.3 * ref**2, ":", color=ds.TEXT_MUTED, label="slope 2")
a.loglog(ref, 0.3 * ref, ":", color=ds.PINK, label="slope 1")
a.set(xlabel="step α", ylabel="mapped trial-point difference",
      title="Production sweep: commuting → O(α²), non-commuting → O(α)")
a.legend(fontsize=7)
a.grid(True)

# (f) evaluation counts
a = ax[1, 2]
opts6 = ["rtr", "natural-gradient", "fisher", "euclidean", "bfgs"]
for j, key in enumerate(("objective", "trial", "gradient", "metric")):
    vals = [next(f for f in fits["fits"] if f["pair"] == "raw_vs_log" and f["optimizer"] == o)
            ["trace_summary"]["A"]["evaluations"][key] for o in opts6]
    a.bar(np.arange(len(opts6)) + (j - 1.5) * 0.2, vals, 0.2, color=ds.SERIES[j], label=key)
a.set_yscale("log")
a.set_xticks(range(len(opts6)), [o.replace("-", "\n") for o in opts6], fontsize=8)
a.set(ylabel="evaluations over the fit", title="Evaluation counts (raw_vs_log, authoring A)")
a.legend(fontsize=7)

fig.tight_layout()
(OUT / "assets").mkdir(exist_ok=True)
figure = evidence_tier.asset_path(OUT / "assets", "optimizer_invariance", "png", MODE)
fig.savefig(figure, dpi=130)
print("wrote", figure)
