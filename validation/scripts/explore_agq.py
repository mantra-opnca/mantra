"""Plots and tables for `mantra explore` on the adaptive Gauss-Hermite surface (issue #252 follow-up).

Reads validation/explore/reports/agq_surface_evidence.json (written by
`cargo run --release -p mantra-explore --example agq_surface_evidence`; the oracle is the true
marginal integral by unwindowed composite Simpson, unrelated to Gauss-Hermite) and writes
validation/explore/agq.md with a figure. The interpretation lines are computed from the numbers, and
the script exits non-zero when a stated property does not hold.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
data = json.loads((DIR / "reports/agq_surface_evidence.json").read_text())

x = np.array(data["slice"]["coordinates"])
oracle = np.array(data["slice"]["oracle"])
surfaces = data["slice"]["surfaces"]


def label(s):
    return "Laplace (1 node)" if s["nodes_per_dimension"] == 1 else f"adaptive n = {s['nodes_per_dimension']}"


errors = {label(s): np.abs(np.array(s["values"]) - oracle) for s in surfaces}
max_error = {k: float(v.max()) for k, v in errors.items()}

grad = data["gradient"]
gerr = {}
for row in grad:
    key = "Laplace (adjoint)" if row["nodes_per_dimension"] == 1 else f"adaptive n = {row['nodes_per_dimension']}"
    gerr.setdefault(key, []).append(abs(row["explore_gradient"] - row["oracle_gradient"]))
gmax = {k: max(v) for k, v in gerr.items()}

curv = data["curvature"]
truth_h = curv["oracle_second_difference"]
hess = {"Laplace": curv["laplace_hessian"]}
for entry in curv["adaptive_hessian"]:
    hess[f"adaptive n = {entry['nodes_per_dimension']}"] = entry["hessian"]
herr = {k: abs(v - truth_h) for k, v in hess.items()}

ladder = [max_error[k] for k in max_error]
checks = {
    "the slice error against the true integral falls at every added node count": all(
        a > b for a, b in zip(ladder, ladder[1:])
    ),
    "the adaptive n = 5 gradient is closer to the true gradient than the Laplace adjoint at every point": all(
        a < l
        for a, l in zip(
            [abs(r["explore_gradient"] - r["oracle_gradient"]) for r in grad if r["nodes_per_dimension"] == 5],
            [abs(r["explore_gradient"] - r["oracle_gradient"]) for r in grad if r["nodes_per_dimension"] == 1],
        )
    ),
    "the adaptive Hessian error falls with the node count and ends below the Laplace error": herr["adaptive n = 3"]
    > herr["adaptive n = 5"]
    > herr["adaptive n = 9"]
    and herr["adaptive n = 9"] < herr["Laplace"],
}

style.use()
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
line_colors = {"Laplace (1 node)": style.ORANGE, "adaptive n = 3": style.PURPLE,
               "adaptive n = 5": style.BLUE, "adaptive n = 9": style.TEAL}
for name, err in errors.items():
    axes[0].semilogy(x, np.maximum(err, 1e-12), marker="o", ms=3, label=name, color=line_colors[name])
axes[0].set_xlabel("log KE")
axes[0].set_ylabel("|surface - true integral| (nats)")
axes[0].set_title("Explored objective slice")
axes[0].legend(fontsize=8)
order = sorted(gerr)
axes[1].bar(order, [gmax[k] for k in order], color=[style.ORANGE if "Laplace" in k else style.TEAL for k in order])
axes[1].set_ylabel("max |chart gradient - true gradient|")
axes[1].set_title("gradient_activity gradient")
axes[1].tick_params(axis="x", labelsize=8)
names = list(herr)
axes[2].bar(names, [herr[k] for k in names], color=[style.ORANGE if k == "Laplace" else style.TEAL for k in names])
axes[2].set_ylabel("|Hessian - true second difference|")
axes[2].set_title("Fisher-radial observed Hessian")
axes[2].tick_params(axis="x", labelsize=8, rotation=20)
fig.savefig(ASSETS / "agq_explore.png", dpi=150)

lines = [
    "# Surface exploration of the adaptive Gauss-Hermite objective (issue #252)\n",
    "`mantra explore` scores the objective its request declares. A request with `marginal_approximation = "
    "{kind: adaptive_gauss_hermite_continuous, nodes_per_dimension: n}` pairs with the `adaptive_gauss_hermite_observed_nll` "
    "evaluand and the `observed_adaptive_gauss_hermite_hessian` metric; the Laplace-named evaluand and metric under an "
    "adaptive declaration (and the reverse) are errors naming both. `gradient_activity` uses the adaptive objective's own "
    "exact chart gradient, and a structured (occasion/group) plan rejects the adaptive request by name.\n",
    f"Model: {data['model']}. Oracle: {data['oracle']}. Regenerate with `just explore-agq` "
    "(builds `agq_surface_evidence`, then this script).\n",
    "![explored adaptive surface against the true integral](assets/agq_explore.png)\n",
    "## Slice: `run_exploration` against the true marginal integral\n",
    "| surface | max abs error over the slice (nats) |", "|---|---|",
] + [f"| {k} | {v:.3e} |" for k, v in max_error.items()] + [
    "",
    f"The slice has {len(x)} points over log KE in [{x.min():.2f}, {x.max():.2f}] (held-at-anchor).\n",
    "## Gradient: `gradient_activity` against central differences of the true integral\n",
    "| gradient | max abs error over the Sobol' points |", "|---|---|",
] + [f"| {k} | {v:.3e} |" for k, v in gmax.items()] + [
    "",
    "## Curvature: Fisher-radial observed Hessian against second differences of the true integral\n",
    f"True second difference at the anchor: {truth_h:.4f}.\n",
    "| metric | Hessian | abs error |", "|---|---|---|",
] + [f"| {k} | {hess[k]:.4f} | {herr[k]:.3e} |" for k in hess] + [
    "",
    "| check | result |", "|---|---|",
] + [f"| {name} | {'pass' if ok else 'FAIL'} |" for name, ok in checks.items()] + [
    "",
    "Limits. One-eta model and one fixed small dataset: the table says how close each explored surface is to the true integral "
    "on this posterior, not how much the adaptive surface helps in general (`validation/agq/README.md` has the calibration). "
    "The curvature rows are the surface's own second derivative at the anchor; the audit's `q` ratios are in "
    "[`radial.md`](radial.md) for the Laplace metric. Resuming from a point table does not check the objective: a checkpoint "
    "must come from the same request file (the objective is part of the request and of its hash).",
]
(DIR / "agq.md").write_bytes(("\n".join(lines) + "\n").encode())
for name, ok in checks.items():
    print(("ok   " if ok else "FAIL ") + name)
sys.exit(0 if all(checks.values()) else 1)
