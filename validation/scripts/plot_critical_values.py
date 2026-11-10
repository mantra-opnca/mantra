#!/usr/bin/env python3
"""Figures of `validation/critical_values/` (issue #195) from `reports/oracle[_smoke].json` and
`reports/study[_smoke].json`, in the dashboard palette: the law's error against the independent
references, the exact linear-Gaussian sizes, the size study by design, the critical values against
the offline benchmark, the cost, and the boundary weights.

    python3 validation/scripts/plot_critical_values.py [ROOT] --mode smoke|full
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
DIR = ROOT / "validation/critical_values"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
oracle = json.loads(evidence_tier.report_path(DIR / "reports", "oracle", MODE).read_text())
study = json.loads(evidence_tier.report_path(DIR / "reports", "study", MODE).read_text())
ALPHA = oracle["alpha"]
style.use()

# One colour per statistic family; a dashed line is the chi-square reference, a solid one the weighted.
FAMILY = {"rao_observed": style.TEAL, "rao_expected": style.ORANGE, "robust": style.PURPLE, "lrt": style.BLUE}
LABEL = {
    "rao_observed_chi": ("Rao, observed Hessian, chi-square", "rao_observed", "--"),
    "rao_observed_weighted": ("Rao, observed Hessian, weighted", "rao_observed", "-"),
    "rao_expected_chi": ("Rao, Laplace expected, chi-square", "rao_expected", "--"),
    "rao_expected_weighted": ("Rao, Laplace expected, weighted", "rao_expected", "-"),
    "robust_chi": ("robust score, chi-square", "robust", "-"),
    "lrt_chi": ("likelihood ratio, chi-square", "lrt", "--"),
    "lrt_weighted_observed": ("likelihood ratio, weighted (observed)", "lrt", "-"),
    "lrt_weighted_expected": ("likelihood ratio, weighted (expected)", "lrt", ":"),
}


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, stem, "png", MODE), dpi=130)
    plt.close(fig)


def law_error():
    cases = [c for c in oracle["law"]["cases"] if "refused" not in c]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(cases))
    floor = 1e-17
    for j, (key, label, color) in enumerate([
            ("max_abs_error_vs_imhof", "Ruben series (production) vs Imhof", style.TEAL),
            ("max_abs_error_moment_matched", "moment-matched chi-square", style.ORANGE),
            ("max_abs_error_unweighted_chi_square", "unweighted chi-square", style.PINK)]):
        ax.bar(x + (j - 1) * 0.27, [max(c[key], floor) for c in cases], 0.27, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{c['name']}\n{[round(w, 2) for w in c['weights']]}" for c in cases], fontsize=7)
    ax.set_ylabel("max |survival function error| over six x")
    ax.legend(fontsize=7)
    save(fig, "law_error")


def exact_sizes():
    rows = oracle["exact_linear_gaussian"]
    models = list(dict.fromkeys(r["model"] for r in rows))
    ks = sorted({r["tested"] for r in rows})
    fig, axes = plt.subplots(len(ks), len(models), figsize=(11, 3.4 * len(ks)), sharey=True, squeeze=False)
    for i, k in enumerate(ks):
        for j, model in enumerate(models):
            ax = axes[i][j]
            subset = sorted([r for r in rows if r["model"] == model and r["tested"] == k], key=lambda r: r["subjects"])
            n = [r["subjects"] for r in subset]
            series = [
                ("chi-square (exact data law)", [r["size"]["chi_square"] for r in subset], style.PINK),
                ("weighted, analytic weights", [r["size"]["weighted_analytic"] for r in subset], style.TEAL),
                ("weighted, estimated weights", [r["size_estimated"]["weighted_estimated"] for r in subset], style.ORANGE),
                ("robust score", [r["size_estimated"]["robust"] for r in subset], style.PURPLE),
            ]
            for m, (label, entries, color) in enumerate(series):
                ax.errorbar(np.array(n) + (m - 1.5) * 1.2,
                            [np.nan if e["rate"] is None else e["rate"] for e in entries],
                            yerr=[0 if e["rate"] is None else 1.96 * e["monte_carlo_se"] for e in entries],
                            fmt="o-", ms=4, capsize=2, color=color, label=label, lw=0.8)
            ax.axhline(ALPHA, lw=0.8, ls="--", color=style.TEXT_MUTED)
            ax.set_title(f"{model.replace('_', ' ')}, k = {k}", fontsize=8)
            ax.set_xlabel("subjects")
            ax.set_xticks(n)
            if j == 0:
                ax.set_ylabel(f"size at {ALPHA}")
    axes[0][0].legend(fontsize=6)
    save(fig, "exact_size")


def design_sizes():
    for k, stem in ((1, "size_k1"), (2, "size_k2")):
        cells = {(c["sampling"], c["variance"]): [] for c in study["cells"]}
        for cell in study["cells"]:
            cells[(cell["sampling"], cell["variance"])].append(cell)
        keys = sorted(cells)
        fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 4), sharey=True, squeeze=False)
        for ax, key in zip(axes[0], keys):
            members = sorted(cells[key], key=lambda c: c["subjects"])
            n = [c["subjects"] for c in members]
            for m, (stat, (label, family, line)) in enumerate(LABEL.items()):
                entries = []
                for c in members:
                    cand = c["candidates"]["linear" if k == 1 else "rcs3"]
                    entries.append(cand["size"][stat])
                ax.errorbar(np.array(n) + (m - 3.5) * 0.7,
                            [np.nan if e["rate"] is None else e["rate"] for e in entries],
                            yerr=[0 if e["rate"] is None else 1.96 * e["monte_carlo_se"] for e in entries],
                            fmt="o", ls=line, ms=3, capsize=1.5, lw=0.8, color=FAMILY[family], label=label)
            ax.axhline(ALPHA, lw=0.8, ls="--", color=style.TEXT_MUTED)
            ax.set_title(f"{key[0]} sampling, omega {key[1]}", fontsize=8)
            ax.set_xlabel("subjects")
            ax.set_xticks(n)
        axes[0][0].set_ylabel(f"null rejection rate at {ALPHA}, k = {k}")
        axes[0][-1].legend(fontsize=5.5, loc="upper right")
        save(fig, stem)


def critical_values():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    for ax, (k, key) in zip(axes, ((1, "linear"), (2, "rcs3"))):
        cells = sorted(study["cells"], key=lambda c: (c["sampling"], c["variance"], c["subjects"]))
        x = np.arange(len(cells))
        chi = cells[0]["candidates"][key]["critical_values"].get("chi_square")
        for name, color, dx in (("observed", style.TEAL, -0.18), ("expected", style.ORANGE, 0.18)):
            medians, low, high = [], [], []
            for c in cells:
                entry = c["candidates"][key]["critical_values"].get(name, {})
                q = entry.get("weighted_quartiles")
                medians.append(entry.get("weighted_median", np.nan) or np.nan)
                low.append(q[0] if q else np.nan)
                high.append(q[1] if q else np.nan)
            ax.errorbar(x + dx, medians, yerr=[np.array(medians) - low, np.array(high) - medians],
                        fmt="o", ms=4, capsize=2, color=color, label=f"weighted critical value ({name}), median and IQR")
        bench = [c["candidates"][key]["critical_values"].get("observed", {}).get("empirical_benchmark") for c in cells]
        ax.errorbar(x, [b["value"] if b else np.nan for b in bench],
                    yerr=[[b["value"] - b["low"] if b else 0 for b in bench], [b["high"] - b["value"] if b else 0 for b in bench]],
                    fmt="s", ms=4, capsize=2, color=style.PINK, label="offline benchmark: 95% quantile of the observed-Hessian statistic")
        if chi is not None:
            ax.axhline(chi, lw=0.9, ls="--", color=style.TEXT_MUTED, label="chi-square critical value")
        ax.set_xticks(x, [f"n{c['subjects']} {c['sampling'][:2]} {c['variance'][:2]}" for c in cells],
                      rotation=70, fontsize=6)
        ax.set_title(f"k = {k}", fontsize=8)
        ax.set_ylabel(f"critical value at {ALPHA}")
    axes[0].legend(fontsize=5.5)
    save(fig, "critical_values")


def cost():
    block = study.get("cost") or {}
    if not block:
        return
    names = list(block)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    y = np.arange(len(names))
    axes[0].barh(y, [block[n]["median_seconds"] for n in names], color=style.TEAL)
    axes[0].set_yticks(y, [n.replace("_", " ") for n in names], fontsize=7)
    axes[0].set_xlabel("median wall seconds, one thread")
    axes[1].barh(y, [block[n]["median_peak_megabytes"] for n in names], color=style.ORANGE)
    axes[1].set_yticks(y, [])
    axes[1].set_xlabel("median peak resident megabytes")
    save(fig, "cost")


def boundary():
    rows = oracle["boundary"]["two_components"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(rows))
    series = [("chi-bar-square (orthant weights)", "critical_value_chi_bar", style.TEAL),
              ("Monte Carlo cone projection", "critical_value_monte_carlo", style.ORANGE),
              ("1/2 : 1/2 mixture of chi-square 1 and 2", "critical_value_half_half_mixture_of_chi_square_1_and_2", style.PURPLE),
              ("chi-square, 2 df", "critical_value_chi_square_2", style.PINK)]
    for j, (label, key, color) in enumerate(series):
        ax.bar(x + (j - 1.5) * 0.2, [r[key] for r in rows], 0.2, color=color, label=label)
    ax.set_xticks(x, [f"corr {r['information_correlation']}" for r in rows])
    ax.set_ylabel(f"critical value at {ALPHA}")
    ax.set_title("two variance components on the boundary", fontsize=8)
    ax.legend(fontsize=6)
    save(fig, "boundary")


law_error()
exact_sizes()
design_sizes()
critical_values()
cost()
boundary()
print("wrote figures under", ASSETS)
