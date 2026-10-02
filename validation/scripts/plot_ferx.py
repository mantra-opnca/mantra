#!/usr/bin/env python3
"""Plots for validation/ferx (issue #23), derived only from reports/*.json. Usage: plot_ferx.py REPO_ROOT"""
import collections
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
ferx = root / "validation/ferx"
report = json.loads((ferx / "reports/ferx_fixed_point_report.json").read_text())
sweeps = json.loads((ferx / "reports/ferx_precision_sweeps.json").read_text())
tol = json.loads((ferx / "tolerances.json").read_text())
(ferx / "assets").mkdir(exist_ok=True)

# Panel 1: worst FeRx-vs-MANTRA relative difference per quantity and gated case.
worst = collections.defaultdict(float)
cases = []
for c in report["cells"] + report["known_findings"]:
    if c["pair"] != ["ferx", "mantra"] or not c["gated"] or c["quantity"] in ("mode_converged", "mode_gradient_norm"):
        continue
    if c["case"] not in cases:
        cases.append(c["case"])
    worst[(c["case"], c["quantity"])] = max(worst[(c["case"], c["quantity"])], c["max_rel"])
quantities = [q for q in tol["tolerances"] if any((c, q) in worst for c in cases)]
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ax = axes[0]
w = 0.8 / max(len(cases), 1)
for i, case in enumerate(cases):
    ys = [max(worst.get((case, q), 0.0), 1e-16) for q in quantities]
    ax.bar([k + i * w for k in range(len(quantities))], ys, w, label=case, color=ds.SERIES[i % 5])
ax.scatter(range(len(quantities)), [max(tol["tolerances"][q].get("rtol", 0), tol["tolerances"][q].get("atol", 0)) for q in quantities],
           marker="_", s=900, color=ds.TEXT_LIGHT, zorder=5, label="default tolerance")
ax.set_yscale("log")
ax.set_xticks([k + 0.4 for k in range(len(quantities))])
ax.set_xticklabels(quantities, rotation=40, ha="right")
ax.set_ylabel("worst |FeRx - MANTRA| / max(1, |MANTRA|)")
ax.set_title("Fixed-point agreement, exact one-node Laplace")
ax.legend(fontsize=8)
ax.grid(axis="y")

# Panel 2: FeRx finite-difference step sweep.
ax = axes[1]
for i, case in enumerate(sorted({r["case"] for r in sweeps["fd_step_sweep"]})):
    rows = [r for r in sweeps["fd_step_sweep"] if r["case"] == case]
    ax.plot([r["step_scale"] for r in rows], [r["max_rel_hessian_error"] for r in rows], "o-", color=ds.SERIES[i], label=f"{case}: Hessian (rel)")
    ax.plot([r["step_scale"] for r in rows], [max(r["max_abs_score_error"], 1e-16) for r in rows], "s--", color=ds.SERIES[i + 2], label=f"{case}: score (abs)")
ax.axvline(0.5, color=ds.TEXT_MUTED, ls=":")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("FD step scale (1 = 1e-3 * (1 + |eta|))")
ax.set_ylabel("error vs MANTRA exact derivative")
ax.set_title("FeRx FD precision sweep (default 0.5)")
ax.legend(fontsize=7)
ax.grid(True)
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/ferx_fixed_point_agreement.{ext}", dpi=140)
print("wrote assets/ferx_fixed_point_agreement.{svg,png}")
