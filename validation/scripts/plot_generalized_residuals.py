#!/usr/bin/env python3
"""Plot and tabulate the issue #67 generalized-residual evidence.

Reads validation/diagnostics/reports/generalized_residuals.json (written by
`cargo run --release -p mantra-engine --example generalized_residuals_evidence`) and writes
  validation/diagnostics/assets/generalized-residuals.{png,svg}
  validation/diagnostics/reports/generalized_residuals_table.md
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dashboard_style as ds  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIAG = ROOT / "validation" / "diagnostics"
report = json.loads((DIAG / "reports" / "generalized_residuals.json").read_text())
(DIAG / "assets").mkdir(parents=True, exist_ok=True)

ds.use()
scenarios = report["scenarios"]
fig, axes = plt.subplots(len(scenarios), 4, figsize=(20, 4.6 * len(scenarios)))
for row, s in zip(axes, scenarios):
    bins = len(s["rpit_histogram"])
    edges = np.linspace(0, 1, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = 0.8 / bins
    ax = row[0]
    ax.bar(centers - width / 2, s["rpit_histogram"], width, color=ds.TEAL, label=f"randomized PIT (KS {s['ks_rpit']:.3f})")
    ax.bar(centers + width / 2, s["midp_histogram"], width, color=ds.ORANGE, label=f"mid-p control (KS {s['ks_midp_control']:.3f})")
    ax.axhline(1 / bins, color=ds.TEXT_LIGHT, lw=1, ls="--", label="uniform")
    ax.set_title(f"{s['scenario']}: PIT uniformity")
    ax.set_xlabel("PIT")
    ax.set_ylabel("fraction of records")
    ax.legend(fontsize=8)

    sample = s["records_sample"]
    ipred = np.array([r["ipred"] for r in sample])
    y = np.array([r["y"] for r in sample])
    dev = np.array([r["dev_res"] for r in sample])
    geo = np.array([r["geodesic"] for r in sample])
    ax = row[1]
    ax.scatter(ipred, dev, s=14, color=ds.TEAL, label="deviance residual")
    ax.scatter(ipred, geo, s=40, facecolors="none", edgecolors=ds.PINK, label="geodesic sign(y-IPRED) sqrt(2 KL)")
    ax.axhline(0, color=ds.TEXT_MUTED, lw=0.8)
    ax.set_title(f"{s['scenario']}: deviance = geodesic")
    ax.set_xlabel("IPRED = E[Y | EBE]")
    ax.set_ylabel("residual")
    ax.legend(fontsize=8)

    ax = row[3]
    h = s["npde_histogram"]
    dens = np.array(h["density"])
    e = np.linspace(h["lo"], h["hi"], len(dens) + 1)
    ax.bar(0.5 * (e[:-1] + e[1:]), dens, e[1] - e[0], color=ds.TEAL, alpha=0.85, label="NPDE")
    xs = np.linspace(h["lo"], h["hi"], 400)
    ax.plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), color=ds.ORANGE, lw=2, label="N(0,1)")
    ax.set_title(f"{s['scenario']}: NPDE (mean {s['npde_mean']:+.3f}, var {s['npde_variance']:.3f})")
    ax.set_xlabel("NPDE")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    ax = row[2]
    labels = ["dev_res", "geodesic", "PIT bounds"]
    errs = [s["max_abs_dev_res_error"], s["max_abs_geodesic_error"], s["max_abs_pit_bound_error"]]
    ax.bar(labels, [max(e, 1e-17) for e in errs], color=[ds.TEAL, ds.PINK, ds.BLUE])
    ax.set_yscale("log")
    ax.set_title(f"{s['scenario']}: max |production - oracle|")
    ax.set_ylabel("absolute error")
    ax.text(
        0.02, 0.97,
        f"NPDE mean {s['npde_mean']:+.3f}, var {s['npde_variance']:.3f}\n"
        f"rPIT score mean {s['rpit_normal_mean']:+.3f}, var {s['rpit_normal_variance']:.3f}",
        transform=ax.transAxes, va="top", fontsize=9, color=ds.TEXT_LIGHT,
    )
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(DIAG / "assets" / f"generalized-residuals.{ext}", dpi=140)

lines = [
    "| scenario | records | max dev_res err | max geodesic err | max PIT-bound err | rPIT in interval | NPDE mean | NPDE var | rPIT-score mean | rPIT-score var | KS rPIT | KS mid-p control |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for s in scenarios:
    lines.append(
        f"| {s['scenario']} | {s['records']} | {s['max_abs_dev_res_error']:.1e} | "
        f"{s['max_abs_geodesic_error']:.1e} | {s['max_abs_pit_bound_error']:.1e} | "
        f"{s['rpit_inside_interval_fraction']:.3f} | {s['npde_mean']:+.3f} | {s['npde_variance']:.3f} | "
        f"{s['rpit_normal_mean']:+.3f} | {s['rpit_normal_variance']:.3f} | {s['ks_rpit']:.3f} | {s['ks_midp_control']:.3f} |"
    )
(DIAG / "reports" / "generalized_residuals_table.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
