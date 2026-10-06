#!/usr/bin/env python3
"""AGQ audit plot (issue #23) from reports/agq_audit.json. Usage: plot_agq.py REPO_ROOT"""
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
res = json.loads((ferx / "reports/agq_audit.json").read_text())["results"]
points = ["init", "wide_omega", "weak_data"]
cases = sorted({r["case"] for r in res})
fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey="row")
for j, pt in enumerate(points):
    ax = axes[0, j]
    for i, c in enumerate(cases):
        r = next(x for x in res if x["case"] == c and x["point"] == pt)
        fe = r["ferx_total_error"]
        xs = [1, 3, 5, 9]
        ys = [abs(fe["laplace_exact_hessian_n1_jitter_removed"])] + [abs(fe[f"agq_exact_hessian_n{k}"]) for k in (3, 5, 9)]
        ax.plot(xs, [max(y, 1e-14) for y in ys], "o-", color=ds.SERIES[i], label=f"{c} (FeRx AGQ)")
        ma = r.get("mantra_agq", {})
        if ma:
            ax.plot(xs, [max(abs(ma[str(k)]["total_error"]), 1e-14) if "total_error" in ma.get(str(k), {}) else np.nan for k in xs], "s--", color=ds.SERIES[i], mfc="none", label=f"{c} (MANTRA AGQ)")
        else:
            ax.scatter([1], [abs(r["mantra_total_error"])], marker="x", s=90, color=ds.SERIES[i], zorder=5)
        ax.axhline(max(r["oracle_convergence_total"], 1e-14), color=ds.SERIES[i], ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 3, 5, 9])
    ax.set_xticklabels(["1", "3", "5", "9"])
    ax.set_xlabel("quadrature nodes per dimension")
    ax.set_title(f"{pt}")
    if j == 0:
        ax.set_ylabel("|total -log marginal - oracle| (nats)")
        ax.legend(fontsize=7)
    ax.grid(True)
    ax = axes[1, j]
    data = [[abs(s["laplace_error"]) for s in next(x for x in res if x["case"] == c and x["point"] == pt)["subjects"]] for c in cases]
    ax.boxplot(data, tick_labels=cases, patch_artist=True, boxprops={"facecolor": ds.SERIES[0], "alpha": 0.5})
    ax.set_yscale("log")
    ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    if j == 0:
        ax.set_ylabel("MANTRA per-subject |Laplace - exact| (nats)")
    ax.grid(axis="y")
fig.suptitle("AGQ audit: MANTRA (squares, dashed) and FeRx (circles) 1/3/5/9-node AGQ against an adaptive Gauss-Hermite oracle; dotted = oracle self-convergence floor")
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/agq_audit.{ext}", dpi=140)
print("wrote assets/agq_audit.{svg,png}")
