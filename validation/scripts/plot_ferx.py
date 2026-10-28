#!/usr/bin/env python3
"""Plots for validation/ferx (issue #23), derived only from reports/*.json and rows. Usage: plot_ferx.py REPO_ROOT"""
import collections
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ds.use()
ferx = root / "validation/ferx"
report = json.loads((ferx / "reports/ferx_fixed_point_report.json").read_text())
sweeps = json.loads((ferx / "reports/ferx_precision_sweeps.json").read_text())
tol = json.loads((ferx / "tolerances.json").read_text())
maps = {m["case"]: m for m in (json.loads(p.read_text()) for p in sorted((ferx / "cases").glob("*/mapping.json")))}
(ferx / "assets").mkdir(exist_ok=True)


def eff_rtol(case, q):
    spec = {**(tol["tolerances"].get(q) or {}), **tol.get("class_overrides", {}).get(maps[case].get("tolerance_class", "default"), {}).get(q, {})}
    return max(spec.get("rtol", 0), spec.get("atol", 0)) or None


# ---- Figure 1: agreement heatmap + sweeps + jitter + MM solver accuracy -------------------------------
worst = collections.defaultdict(float)
cases = []
for c in report["cells"] + report["known_findings"]:
    if c["pair"] != ["ferx", "mantra"] or not c["gated"] or c["quantity"] in ("mode_converged", "mode_gradient_norm"):
        continue
    if c["case"] not in cases:
        cases.append(c["case"])
    worst[(c["case"], c["quantity"])] = max(worst[(c["case"], c["quantity"])], c["max_rel"])
quantities = [q for q in tol["tolerances"] if any((c, q) in worst for c in cases) and q != "objective_total"]
grid = np.full((len(quantities), len(cases)), np.nan)
for i, q in enumerate(quantities):
    for j, c in enumerate(cases):
        t = eff_rtol(c, q)
        if (c, q) in worst and t:
            grid[i, j] = math.log10(max(worst[(c, q)], 1e-16) / t)

fig, axes = plt.subplots(2, 2, figsize=(17, 11.5))
ax = axes[0, 0]
im = ax.imshow(np.clip(grid, -9, 1), cmap="RdYlGn_r", vmin=-9, vmax=1, aspect="auto")
for i in range(len(quantities)):
    for j in range(len(cases)):
        if not np.isnan(grid[i, j]):
            ax.text(j, i, f"{worst[(cases[j], quantities[i])]:.0e}", ha="center", va="center", fontsize=6)
ax.set_xticks(range(len(cases)))
ax.set_xticklabels(cases, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(quantities)))
ax.set_yticklabels(quantities, fontsize=8)
ax.set_title("Worst FeRx-vs-MANTRA difference (text) and headroom (colour); dark red = documented known finding")
cb = fig.colorbar(im, ax=ax, fraction=0.03)
cb.set_label("log10(worst / tolerance); <0 passes")

ax = axes[0, 1]
for i, key in enumerate(sorted({(r["case"], r["point"]) for r in sweeps["fd_step_sweep"]})):
    rows = [r for r in sweeps["fd_step_sweep"] if (r["case"], r["point"]) == key]
    ax.plot([r["step_scale"] for r in rows], [max(r["max_rel_hessian_error"], 1e-12) for r in rows], "o-", color=ds.SERIES[i % 5], label=f"{key[0]} @ {key[1]}")
ax.axvline(0.5, color=ds.TEXT_MUTED, ls=":")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("FeRx FD step scale")
ax.set_ylabel("max relative Hessian error vs MANTRA exact")
ax.set_title("FeRx FD Hessian: noise-limited (1/h^2) on the 3-compartment kernel")
ax.legend(fontsize=7)
ax.grid(True)

# Jitter evidence: raw agq n=1 total vs jitter-removed, worst per case.
rawv = collections.defaultdict(dict)
for f in sorted((ferx / "reports").glob("*.rows.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["objective_id"] == "laplace_exact_hessian_n1" and r["quantity"] in ("objective_total", "objective_total_jitter_removed") \
                and r["tool"] in ("mantra", "ferx") and r["value"] is not None:
            rawv[(r["case"], r["point"], r["quantity"])][r["tool"]] = r["value"]
known = json.loads((ferx / "known_findings.json").read_text())["findings"]
known_total_cases = {t["case"] for f in known for t in f["targets"]
                     if "objective_total" in t.get("quantities", f.get("quantities", []))}
jit = collections.defaultdict(lambda: collections.defaultdict(float))
for (c, p, q), v in rawv.items():
    if len(v) == 2 and maps[c].get("gated", True) and c != "tier0_random_slope" and c not in known_total_cases:
        jit[c][q] = max(jit[c][q], abs(v["mantra"] - v["ferx"]) / max(1.0, abs(v["mantra"])))
jc = sorted(jit)
ax = axes[1, 0]
x = np.arange(len(jc))
ax.bar(x - 0.2, [jit[c]["objective_total"] for c in jc], 0.4, color=ds.SERIES[1], label="FeRx raw agq n=1 total")
ax.bar(x + 0.2, [max(jit[c]["objective_total_jitter_removed"], 1e-13) for c in jc], 0.4, color=ds.SERIES[0], label="jitter removed (FeRx's own H)")
ax.axhline(2.5e-7, color=ds.TEXT_LIGHT, ls="--", label="gate 2.5e-7")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(jc, rotation=60, ha="right", fontsize=7)
ax.set_ylabel("worst relative |FeRx - MANTRA|, total objective")
ax.set_title("FeRx's proposal jitter explains the total-objective gap\n(cases with a known finding on the total are excluded)")
ax.legend(fontsize=7)
ax.grid(axis="y")

ax = axes[1, 1]
oracle = json.loads((ferx / "reports/mm_ode_oracle.json").read_text())
arms = oracle["mantra_solver_arms"]
methods = ["bdf", "tsit45", "esdirk34", "rodas4"]
ax.bar(np.arange(4) - 0.2, [max(a["max_relative_error_of_q"] for a in arms if a["method"] == m) for m in methods], 0.4,
       color=ds.SERIES[2], label="MANTRA stepper (eta = 0)")
ferx_err = max(v["ferx"] for p in oracle["max_relative_error_of_q"]["mm_oral_ode"].values() for v in [p])
ax.axhline(ferx_err, color=ds.SERIES[0], ls="-", label="FeRx (ode_reltol 1e-11)")
ax.set_yscale("log")
ax.set_xticks(range(4))
ax.set_xticklabels([f"{m}\n{max(a['wall_seconds'] for a in arms if a['method'] == m):.1f}s" for m in methods])
ax.set_ylabel("max relative error of Q vs SciPy DOP853 (1e-12)")
ax.set_title("Michaelis-Menten: MANTRA's default bdf is the 2nd least accurate stepper")
ax.legend(fontsize=7)
ax.grid(axis="y")
fig.tight_layout()
for ext in ("svg", "png"):
    fig.savefig(ferx / f"assets/ferx_fixed_point_agreement.{ext}", dpi=140)
print("wrote assets/ferx_fixed_point_agreement.{svg,png}")

# ---- Figure 2: issue #222 lower-Laplace objectives against FeRx's own methods ------------------------
LOWER = [
    ("fo_gaussian", "FO law vs FeRx FO emulation"),
    ("foce_conditional_gaussian", "conditional FO law vs FeRx FOCE"),
    ("focei_expected_curvature", "expected-curvature Laplace vs FeRx FOCE-I"),
]
lower_cells = [c for c in report["cells"] if c["objective_id"] in dict(LOWER) and c["quantity"] == "subject_nll"]
if lower_cells:
    lcases = sorted({c["case"] for c in lower_cells})
    fig, ax = plt.subplots(figsize=(14, 5.5))
    width = 0.27
    for k, (oid, label) in enumerate(LOWER):
        values = []
        for case in lcases:
            cs = [c for c in lower_cells if c["case"] == case and c["objective_id"] == oid and c["gated"]]
            values.append(max((max(c["max_rel"], 1e-17) for c in cs), default=np.nan))
        ax.bar(np.arange(len(lcases)) + (k - 1) * width, values, width, color=ds.SERIES[k], label=label)
        spec = tol["lower_laplace_objectives"][oid]["quantities"]["subject_nll"]
        ax.axhline(max(spec["rtol"], spec["atol"]), color=ds.SERIES[k], ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(lcases)))
    ax.set_xticklabels(lcases, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("worst relative difference of a subject term")
    ax.set_title("Issue #222: MANTRA lower-Laplace objectives vs FeRx (dotted: tolerance; missing bar: not comparable or refused)")
    ax.legend(fontsize=8)
    ax.grid(axis="y")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(ferx / f"assets/ferx_lower_laplace.{ext}", dpi=140)
    print("wrote assets/ferx_lower_laplace.{svg,png}")
