#!/usr/bin/env python3
"""Figures of `validation/frem_geometry/` (issue #213) from `reports/study[_smoke].json`, or from
`reports/pilot.json` with `--phase pilot`, in the dashboard palette.

    python3 validation/scripts/plot_frem_geometry.py [ROOT] --mode smoke|full [--phase pilot]

- `association`: each subset's `A(S)` across the cells, the truth beside the estimates' spread;
- `coverage`: the 95% intervals' coverage, by the matrix and the scale the interval is taken on;
- `laplace`: the Laplace standard errors over the exact ones, and the estimate's distance from the
  exact likelihood's maximum;
- `redundancy`: what adding marginal summaries reports for a pair of covariates, against the pair;
- `log_score`: the log predictive density gain `A(S)` promises against the gain realized on fresh
  subjects;
- `louis`: the production Louis information's error against the exact one, per setting;
- `mask`: the asymptotic standard deviation under the covariate mask over the complete-data one.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--phase", choices=["pilot"])
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
DIR = ROOT / "validation/frem_geometry"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
STEM = "pilot" if args.phase else "study"
PREFIX = "pilot_" if args.phase else ""
report = json.loads(evidence_tier.report_path(DIR / "reports", STEM, MODE).read_text())
CELLS = report["cells"]
NAMES = list(CELLS)
style.use()


def label(cell):
    # One word per line: eight cells fit side by side without touching.
    return cell.replace("_", "\n")


def save(fig, stem):
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, PREFIX + stem, "png", MODE), dpi=130)
    plt.close(fig)


def positions():
    return np.arange(len(NAMES))


def association():
    subsets = ["WT", "AGE", "WT+AGE"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = positions()
    for ax, subset in zip(axes, subsets):
        key = f"A[{subset}]"
        truth = [CELLS[c]["estimands"][key]["truth"] for c in NAMES]
        entries = [CELLS[c]["estimands"][key] for c in NAMES]
        median = np.array([e.get("median", np.nan) for e in entries])
        # The central 68% where the report holds it (a pilot recorded before it did holds the
        # standard deviation, which one fit at a boundary can set).
        quantiles = all("p16" in e for e in entries)
        low = np.array([e["p16"] if quantiles else e.get("median", np.nan) - (e.get("empirical_sd") or 0.0)
                        for e in entries])
        high = np.array([e["p84"] if quantiles else e.get("median", np.nan) + (e.get("empirical_sd") or 0.0)
                         for e in entries])
        ax.errorbar(x, median, yerr=[median - low, high - median], fmt="o", color=style.TEAL, capsize=3,
                    label="estimates: median and central 68%" if quantiles
                    else "estimates: median and one standard deviation")
        ax.scatter(x, truth, marker="_", s=420, color=style.ORANGE, linewidths=2.5, zorder=3,
                   label="truth")
        ax.set_title(f"A({subset})")
        ax.set_xticks(x)
        ax.set_xticklabels([label(c) for c in NAMES], fontsize=6.5)
        ax.grid(axis="y")
    axes[0].set_ylabel("nats")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "association")


def coverage():
    panels = [("A[WT+AGE]", [("laplace/identity", "Laplace Hessian", style.TEAL, "o"),
                             ("laplace/log", "Laplace Hessian, log scale", style.PURPLE, "s"),
                             ("exact/identity", "exact information", style.ORANGE, "^")]),
              ("B[ETA_CL,WT|WT+AGE]", [("laplace/identity", "Laplace Hessian", style.TEAL, "o"),
                                       ("exact/identity", "exact information", style.ORANGE, "^")])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    x = positions()
    for ax, (name, series) in zip(axes, panels):
        width = 0.22
        for offset, (key, text, colour, marker) in enumerate(series):
            entries = [CELLS[c]["estimands"][name]["coverage"][key] for c in NAMES]
            value = np.array([e["coverage_of_planned"] if e["coverage_of_planned"] is not None else np.nan
                              for e in entries])
            band = np.array([e["wilson_of_planned"] or [np.nan, np.nan] for e in entries])
            shift = (offset - (len(series) - 1) / 2) * width
            ax.errorbar(x + shift, value, yerr=[value - band[:, 0], band[:, 1] - value], fmt=marker,
                        color=colour, capsize=2, label=text)
        ax.axhline(0.95, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
        ax.set_title(f"95% interval of {name}")
        ax.set_xticks(x)
        ax.set_xticklabels([label(c) for c in NAMES], fontsize=6.5)
        ax.grid(axis="y")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("coverage of every planned replicate\n(bars: Wilson 95%; dashed: nominal)")
    save(fig, "coverage")


def laplace():
    names = ["log_CL", "log_SIGMA_PROP", "A[WT+AGE]", "B[ETA_CL,WT|WT+AGE]"]
    colours = [style.TEAL, style.ORANGE, style.PURPLE, style.BLUE]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = positions()
    ax = axes[0]
    for offset, (name, colour) in enumerate(zip(names, colours)):
        spreads = [CELLS[c]["standard_error_ratio_laplace_over_exact"].get(name) for c in NAMES]
        median = np.array([s["median"] if s else np.nan for s in spreads])
        low = np.array([s["min"] if s else np.nan for s in spreads])
        high = np.array([s["max"] if s else np.nan for s in spreads])
        shift = (offset - 1.5) * 0.18
        ax.errorbar(x + shift, median, yerr=[median - low, high - median], fmt="o", color=colour,
                    capsize=2, label=name)
    ax.axhline(1.0, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set_title("Laplace standard error over the exact one")
    ax.set_ylabel("ratio (point: median; bars: range over replicates)")
    ax.legend(fontsize=8)
    ax = axes[1]
    decrement = [CELLS[c]["laplace_against_exact"].get("newton_decrement") for c in NAMES]
    median = np.array([d["median"] if d else np.nan for d in decrement])
    high = np.array([d["max"] if d else np.nan for d in decrement])
    ax.bar(x, median, color=style.TEAL, width=0.55, label="median over replicates")
    ax.scatter(x, high, marker="_", s=300, color=style.ORANGE, linewidths=2.5, label="largest")
    ax.set_title("Laplace estimate to the exact maximum")
    ax.set_ylabel("exact standard errors (one Newton step)")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([label(c) for c in NAMES], fontsize=6.5)
        ax.grid(axis="y")
    save(fig, "laplace")


def redundancy():
    seen = {}
    for cell in NAMES:
        truth = CELLS[cell]["truth"]
        key = (round(truth["A[WT]"], 9), round(truth["A[AGE]"], 9), round(truth["A[WT+AGE]"], 9))
        seen.setdefault(key, cell)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = [("A(WT)", lambda t: t["A[WT]"], style.TEAL), ("A(AGE)", lambda t: t["A[AGE]"], style.BLUE),
            ("A(WT) + A(AGE)", lambda t: t["A[WT]"] + t["A[AGE]"], style.ORANGE),
            ("A(WT+AGE)", lambda t: t["A[WT+AGE]"], style.PURPLE)]
    groups = list(seen.values())
    x = np.arange(len(groups))
    for offset, (text, value, colour) in enumerate(bars):
        ax.bar(x + (offset - 1.5) * 0.2, [value(CELLS[c]["truth"]) for c in groups], width=0.2,
               color=colour, label=text)
    ax.set_xticks(x)
    ax.set_xticklabels([f"joint covariance of\n{c}" for c in groups], fontsize=8)
    ax.set_ylabel("nats at the truth")
    ax.set_title("Marginal summaries do not add up to the pair's")
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    save(fig, "redundancy")


def log_score():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = positions()
    entries = [CELLS[c]["log_score_gain"].get("WT+AGE") for c in NAMES]
    for key, text, colour, marker, shift in (
            ("median_promised", "promised: the fit's A(WT+AGE), median", style.TEAL, "o", -0.15),
            ("median_realized", "realized on fresh subjects, fitted law, median", style.ORANGE, "s", 0.0),
            ("mean_at_the_true_law", "realized on fresh subjects, true law", style.PURPLE, "^", 0.15)):
        ax.scatter(x + shift, [e[key] if e else np.nan for e in entries], color=colour, marker=marker,
                   label=text, zorder=3)
    ax.scatter(x, [e["truth"] if e else np.nan for e in entries], marker="_", s=500,
               color=style.TEXT_MUTED, linewidths=2, label="A(WT+AGE) at the truth")
    ax.set_xticks(x)
    ax.set_xticklabels([label(c) for c in NAMES], fontsize=6.5)
    ax.set_ylabel("mean log predictive density gain of the effects (nats)")
    ax.set_title("What the association promises and what conditioning delivers")
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    save(fig, "log_score")


def louis():
    settings = sorted({name for c in NAMES for name in CELLS[c].get("louis", {})})
    if not settings:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = positions()
    colours = dict(zip(settings, [style.ORANGE, style.TEAL, style.PURPLE]))
    for offset, name in enumerate(settings):
        shift = (offset - (len(settings) - 1) / 2) * 0.25
        entries = [CELLS[c].get("louis", {}).get(name) for c in NAMES]
        error = [e["relative_frobenius"]["median"] if e and e["relative_frobenius"] else np.nan for e in entries]
        share = [e["entries_within_the_t_interval"] / e["entries"] if e and e["entries"] else np.nan
                 for e in entries]
        axes[0].bar(x + shift, error, width=0.25, color=colours[name], label=f"setting `{name}`")
        axes[1].bar(x + shift, share, width=0.25, color=colours[name], label=f"setting `{name}`")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("relative Frobenius error (median over replicates)")
    axes[0].set_title("Louis information against the exact one")
    axes[1].axhline(0.95, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
    axes[1].set_ylabel("share of entries inside their own 95% t interval\n(dashed: nominal)")
    axes[1].set_title("Is the reported Monte Carlo error the error?")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([label(c) for c in NAMES], fontsize=6.5)
        ax.grid(axis="y")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8, loc="lower left")
    save(fig, "louis")


def mask():
    pairs = [(masked, masked.replace("_masked", "_complete")) for masked in NAMES
             if masked.endswith("_masked") and masked.replace("_masked", "_complete") in CELLS]
    pairs = [(m, c) for m, c in pairs
             if "asymptotic_sd" in CELLS[m].get("expected_information", {})
             and "asymptotic_sd" in CELLS[c].get("expected_information", {})]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(11, 4.4))
    labels = CELLS[pairs[0][0]]["expected_information"]["parameters"]
    x = np.arange(len(labels))
    for offset, (masked, complete) in enumerate(pairs):
        ratio = [CELLS[masked]["expected_information"]["asymptotic_sd"][name]
                 / CELLS[complete]["expected_information"]["asymptotic_sd"][name] for name in labels]
        ax.bar(x + (offset - (len(pairs) - 1) / 2) * 0.35, ratio, width=0.35,
               color=style.SERIES[offset % len(style.SERIES)], label=f"{masked} over {complete}")
    ax.axhline(1.0, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("_log_cholesky_", "\n").replace("frem_mean_", "mean\n") for name in labels],
                       fontsize=7)
    ax.set_ylabel("asymptotic standard deviation, masked over complete")
    ax.set_title("What a fixed covariate mask costs each coordinate (exact expected information)")
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    save(fig, "mask")


for figure in (association, coverage, laplace, redundancy, log_score, louis, mask):
    figure()
print("wrote the frem_geometry figures")
