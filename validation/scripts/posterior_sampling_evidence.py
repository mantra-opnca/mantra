#!/usr/bin/env python3
"""Figures for the posterior samplers' evidence (issue #304), from
`validation/posterior_sampling/reports/evidence[_smoke].json` and `numpy_gibbs[_smoke].json`.

    python3 validation/scripts/posterior_sampling_evidence.py ROOT --mode smoke|full [--figures]

Without `--figures` it first runs the release example `posterior_sampling_evidence` and the NumPy
sampler, which write the reports.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

LEGEND = 9
SAMPLERS = [("nuts", "NUTS (non-centred)", 0), ("metropolis_gibbs", "Metropolis-within-Gibbs (centred)", 1),
            ("numpy_gibbs", "NumPy conjugate Gibbs (independent)", 2)]


def short(name):
    return name.replace("omega_log_cholesky", "omega")


def save(fig, assets, stem, mode):
    fig.savefig(evidence_tier.asset_path(assets, stem, "png", mode), dpi=110, bbox_inches="tight")
    plt.close(fig)


def merged(evidence, numpy):
    """The exact case's coordinates with the NumPy sampler's summaries beside MANTRA's."""
    rows = evidence["exact_marginal"]["coordinates"]
    for row, other in zip(rows, numpy["coordinates"]):
        assert row["coordinate"] == other["coordinate"]
        row["numpy_gibbs"] = other
    return rows


def centres(edges):
    return [(a + b) / 2 for a, b in zip(edges, edges[1:])]


def densities(rows, assets, mode):
    """Each coordinate's marginal density: the exact-marginal reference filled, every sampler a line."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for axis, row in zip(axes.flat, rows):
        x = centres(row["edges"])
        width = row["edges"][1] - row["edges"][0]
        axis.bar(x, row["marginal_random_walk"]["histogram"]["density"], width=width, color=style.TEXT_MUTED,
                 alpha=0.35, linewidth=0)
        for key, _, colour in SAMPLERS:
            axis.step(x, row[key]["histogram"]["density"], where="mid", color=style.SERIES[colour], linewidth=1.3,
                      linestyle="--" if key == "numpy_gibbs" else "-")
        axis.set_title(short(row["coordinate"]), fontsize=10)
        axis.set_yticks([])
        axis.tick_params(labelsize=LEGEND)
    handles = [Patch(color=style.TEXT_MUTED, alpha=0.35, label="random-walk Metropolis on the exact marginal (reference)")]
    handles += [Line2D([], [], color=style.SERIES[c], linestyle="--" if k == "numpy_gibbs" else "-", label=label)
                for k, label, c in SAMPLERS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=LEGEND, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("linear-Gaussian posterior: each coordinate's marginal, chart scale", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, assets, "densities", mode)


def z(value, reference, key):
    error = key.replace("mean", "mcse_mean") if key == "mean" else "mcse_sd"
    return (value[key] - reference[key]) / (value[error] ** 2 + reference[error] ** 2) ** 0.5


def agreement(rows, assets, mode, bound):
    """Each sampler's mean and sd against the reference, in combined Monte Carlo errors."""
    fig, panels = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    ys = list(range(len(rows)))
    for panel, key, title in [(panels[0], "mean", "posterior mean"), (panels[1], "sd", "posterior sd")]:
        panel.axvspan(-bound, bound, color=style.TEXT_MUTED, alpha=0.12, linewidth=0)
        panel.axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
        for k, (sampler, label, colour) in enumerate(SAMPLERS):
            values = [z(row[sampler], row["marginal_random_walk"], key) for row in rows]
            panel.plot(values, [y + 0.18 * (k - 1) for y in ys], "o", color=style.SERIES[colour], markersize=6, label=label)
        panel.set_xlim(-max(bound + 1, 5), max(bound + 1, 5))
        panel.set_xlabel(f"{title}: difference from the reference / combined Monte Carlo error", fontsize=LEGEND)
        panel.set_title(title, fontsize=10)
    panels[0].set_yticks(ys)
    panels[0].set_yticklabels([short(row["coordinate"]) for row in rows], fontsize=LEGEND)
    handles = [Line2D([], [], marker="o", linestyle="", color=style.SERIES[c], label=label) for _, label, c in SAMPLERS]
    handles.append(Patch(color=style.TEXT_MUTED, alpha=0.12, label=f"the stated bound, ±{bound:g}"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=LEGEND, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, assets, "agreement", mode)


def efficiency(cases, assets, mode):
    """Bulk effective draws per thousand subject passes, by coordinate, for each case."""
    fig, axes = plt.subplots(1, len(cases), figsize=(6.4 * len(cases), 4.6), squeeze=False)
    for axis, (title, case) in zip(axes[0], cases):
        rows = case["coordinates"]
        ys = list(range(len(rows)))
        for k, (sampler, label, colour) in enumerate(SAMPLERS[:2]):
            passes = case[sampler]["cost"]["subject_passes"]
            values = [1000.0 * row[sampler]["ess_bulk"] / passes for row in rows]
            axis.plot(values, [y + 0.15 * (2 * k - 1) for y in ys], "o", color=style.SERIES[colour], markersize=6,
                      label=f"{label}, {case[sampler]['cost']['kind']} passes")
        axis.set_xscale("log")
        axis.set_yticks(ys)
        axis.set_yticklabels([short(row["coordinate"]) for row in rows], fontsize=LEGEND)
        axis.set_xlabel("bulk ESS per 1000 subject passes", fontsize=LEGEND)
        axis.set_title(title, fontsize=10)
        axis.legend(frameon=False, fontsize=LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    fig.tight_layout()
    save(fig, assets, "efficiency", mode)


def defect(rows, record, assets, mode):
    """omega_log_cholesky_1_0 before the fix, after it, and in both references."""
    label = "omega_log_cholesky_1_0"
    row = next(r for r in rows if r["coordinate"] == label)
    before = next(r for r in record["coordinates"] if r["coordinate"] == label)
    entries = [(f"NUTS at {record['head']} (before the fix)", before["mean"], before["mcse_mean"], style.SERIES[3]),
               ("NUTS now", row["nuts"]["mean"], row["nuts"]["mcse_mean"], style.SERIES[0]),
               ("Metropolis-within-Gibbs", row["metropolis_gibbs"]["mean"], row["metropolis_gibbs"]["mcse_mean"], style.SERIES[1]),
               ("NumPy conjugate Gibbs", row["numpy_gibbs"]["mean"], row["numpy_gibbs"]["mcse_mean"], style.SERIES[2]),
               ("random walk on the exact marginal", row["marginal_random_walk"]["mean"],
                row["marginal_random_walk"]["mcse_mean"], style.TEXT_MUTED)]
    fig, axis = plt.subplots(1, 1, figsize=(8.5, 3.6))
    for y, (name, mean, error, colour) in enumerate(reversed(entries)):
        axis.errorbar([mean], [y], xerr=[[2 * error], [2 * error]], fmt="o", color=colour, capsize=3, markersize=6)
    axis.axvline(row["marginal_random_walk"]["mean"], color=style.TEXT_MUTED, linewidth=0.8, linestyle=":")
    axis.set_yticks(range(len(entries)))
    axis.set_yticklabels([name for name, *_ in reversed(entries)], fontsize=LEGEND)
    axis.set_xlabel(f"posterior mean of {label}, ± 2 Monte Carlo errors", fontsize=LEGEND)
    axis.set_title("the NUTS defect fixed in 74fdad37", fontsize=10)
    fig.tight_layout()
    save(fig, assets, "nuts_defect", mode)


def oral(case, assets, mode):
    """The oral fixture: each coordinate's marginal under the two samplers, and NUTS's chains."""
    rows = case["coordinates"]
    columns = 4
    fig, axes = plt.subplots((len(rows) + columns - 1) // columns, columns, figsize=(14, 8.5))
    for axis, row in zip(axes.flat, rows):
        x = centres(row["edges"])
        for sampler, _, colour in SAMPLERS[:2]:
            axis.step(x, row[sampler]["histogram"]["density"], where="mid", color=style.SERIES[colour], linewidth=1.3)
        axis.set_title(short(row["coordinate"]), fontsize=10)
        axis.set_yticks([])
        axis.tick_params(labelsize=LEGEND)
    for axis in list(axes.flat)[len(rows):]:
        axis.axis("off")
    handles = [Line2D([], [], color=style.SERIES[c], label=label) for _, label, c in SAMPLERS[:2]]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=LEGEND, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("one-compartment oral fixture (2 subjects): each coordinate's marginal, chart scale", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, assets, "oral", mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--figures", action="store_true", help="redraw from the committed reports")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/posterior_sampling"
    reports, assets = layer / "reports", layer / "assets"
    if not args.figures:
        subprocess.run([str(root / "target/release/examples/posterior_sampling_evidence"), "--mode", args.mode],
                       cwd=root, check=True)
        subprocess.run([sys.executable, str(HERE / "posterior_sampling_numpy_gibbs.py"), str(root), "--mode", args.mode],
                       cwd=root, check=True)
    assets.mkdir(parents=True, exist_ok=True)
    style.use()
    evidence = json.loads(evidence_tier.report_path(reports, "evidence", args.mode).read_text())
    numpy = json.loads(evidence_tier.report_path(reports, "numpy_gibbs", args.mode).read_text())
    record = json.loads((layer / "fixtures/nuts_defect_68371ab4.json").read_text())
    rows = merged(evidence, numpy)
    densities(rows, assets, args.mode)
    agreement(rows, assets, args.mode, 4.0)
    defect(rows, record, assets, args.mode)
    cases = [("linear-Gaussian, 30 subjects", evidence["exact_marginal"])]
    if "oral" in evidence:
        cases.append(("one-compartment oral, 2 subjects", evidence["oral"]))
        oral(evidence["oral"], assets, args.mode)
    efficiency(cases, assets, args.mode)


if __name__ == "__main__":
    main()
