#!/usr/bin/env python3
"""Figures of `validation/model_discrimination/` (issue #238) from `reports/study[_smoke].json`,
in the dashboard palette.

    python3 validation/scripts/plot_model_discrimination.py [ROOT] --mode smoke|full

- `operating-characteristics`: the nested pair's rejection rate by effect and size under the
  empirical and the chi-square rule, and the empirical critical values of the nested and the
  boundary pair by size beside 3.841 and 2.706;
- `accelerators`: each accelerator's power against the study's at the same threshold;
- `geometry`: each diagnostic and baseline against the study's rate across the audited designs,
  in ranks.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402
import model_discrimination_common as common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
DIR = ROOT / "validation/model_discrimination"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(evidence_tier.report_path(DIR / "reports", "study", MODE).read_text())
PARTS = report["parts"]
style.use()


def save(fig, stem):
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, stem, "png", MODE), dpi=130)
    plt.close(fig)


def effect_of(cell):
    """The weight exponent a nested cell was generated at: 0 under the null."""
    if cell["scenario"] == "null":
        return 0.0
    return float(cell["point"].removeprefix("beta_").replace("_", "."))


def operating_characteristics():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    designs = [d["design"] for d in PARTS["nested"]["empirical"]["designs"]]
    for index, design in enumerate(designs):
        colour = style.SERIES[index % len(style.SERIES)]
        for rule, marker, line, offset in (("empirical", "o", "-", -0.006), ("chi_square", "s", "--", 0.006)):
            cells = sorted((c for d, c in common.cells_of(PARTS["nested"][rule]) if d["design"] == design),
                           key=effect_of)
            x = [effect_of(c) + offset for c in cells]
            y = [c["hypothesis"]["rate"] for c in cells]
            low = [c["hypothesis"]["rate"] - c["hypothesis"]["lower"] for c in cells]
            high = [c["hypothesis"]["upper"] - c["hypothesis"]["rate"] for c in cells]
            left.errorbar(x, y, yerr=[low, high], color=colour, marker=marker, linestyle=line, capsize=2,
                          markersize=4, linewidth=1.2,
                          label=f"{common.size_of(design)} subjects, {rule.replace('_', '-')} rule")
    left.axhline(0.05, color=style.TEXT_MUTED, linestyle=":", linewidth=1)
    left.set_xlabel("weight exponent of the generator (0: the restricted model)")
    left.set_ylabel("rate the restricted model is rejected")
    left.set_ylim(-0.02, 1.02)
    left.grid(True)
    left.set_title("Nested pair: type-I error and power (dotted: 0.05)", fontsize=10)
    left.legend(fontsize=7, loc="upper left")

    for index, (part, label) in enumerate((("nested", "nested fixed effect"), ("boundary", "variance on its boundary"))):
        rows = PARTS[part]["empirical"]["designs"]
        thresholds = [next(t for t in d["thresholds"] if t["name"] == "reject_a_above") for d in rows]
        kept = [(common.size_of(d["design"]), t) for d, t in zip(rows, thresholds) if t.get("value") is not None]
        x = [size * (1.0 + 0.03 * (index - 0.5)) for size, _ in kept]
        y = [t["value"] for _, t in kept]
        low = [t["value"] - t.get("lower", t["value"]) for _, t in kept]
        high = [t.get("upper", t["value"]) - t["value"] for _, t in kept]
        right.errorbar(x, y, yerr=[low, high], color=style.SERIES[index], marker="o", capsize=3, linewidth=1.2,
                       label=label)
    right.axhline(3.841458820694124, color=style.SERIES[0], linestyle="--", linewidth=1,
                  label="chi-square(1): 3.841 (nested pair)")
    right.axhline(5.991464547107979, color=style.SERIES[1], linestyle="--", linewidth=1,
                  label="chi-square(2): 5.991 (boundary pair)")
    right.axhline(5.138380785321452, color=style.SERIES[1], linestyle=":", linewidth=1,
                  label="50:50 mixture of chi-square 1 and 2: 5.138")
    right.set_xscale("log")
    sizes = sorted({common.size_of(d["design"]) for d in PARTS["nested"]["empirical"]["designs"]})
    right.set_xticks(sizes, [str(size) for size in sizes])
    right.minorticks_off()
    right.set_xlabel("subjects")
    right.set_ylabel("empirical 95% critical value of the likelihood ratio")
    right.grid(True)
    right.set_title("Critical values calibrated under the restricted model", fontsize=10)
    right.legend(fontsize=7)
    save(fig, "operating-characteristics")


def accelerators():
    rows = [row for row in common.accelerator_rows(report) if "value" in row]
    methods = (("mapped", "mapped power"), ("estimated", "estimated noncentrality"), ("local", "local noncentrality"))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharex=True, sharey=True)
    pairs = sorted({row["pair"] for row in rows})
    for ax, (method, title) in zip(axes, methods):
        ax.fill_between([0, 1], [-0.05, 0.95], [0.05, 1.05], color=style.GRID_COLOR, alpha=0.9, linewidth=0,
                        label="within 0.05 of the study")
        ax.plot([0, 1], [0, 1], color=style.TEXT_MUTED, linewidth=1)
        for index, pair in enumerate(pairs):
            for easy, marker in ((True, "o"), (False, "x")):
                chosen = [r for r in rows if r["method"] == method and r["pair"] == pair and common.is_easy(r) == easy]
                if not chosen:
                    continue
                ax.errorbar([r["study"] for r in chosen], [r["value"] for r in chosen],
                            xerr=[[r["study"] - r["study_lower"] for r in chosen],
                                  [r["study_upper"] - r["study"] for r in chosen]],
                            color=style.SERIES[index], marker=marker, linestyle="none", markersize=5, capsize=0,
                            elinewidth=0.6, label=f"{pair} pair, {'easy' if easy else 'adversarial'} cell")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("study's rate at the same threshold")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True)
    axes[0].set_ylabel("accelerator's rate")
    handles, labels = {}, []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), fontsize=8, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.savefig(evidence_tier.asset_path(ASSETS, "accelerators", "png", MODE), dpi=130)
    plt.close(fig)


def geometry():
    series = common.geometry_series(report)
    correlations = common.geometry_correlations(report)
    quantities = [("efficient_information", "tested direction's\nefficient information"),
                  ("population_under_generator", "first-order law\nseparation"),
                  ("cross_projection_standardized", "cross-projection gap\n(standardized)"),
                  ("raw_prediction_distance", "raw prediction\ndistance (baseline)"),
                  ("log_determinant_b", "log determinant of B's\ninformation (baseline)"),
                  ("informative_records", "records\n(baseline)")]
    names = list(series)
    fig, axes = plt.subplots(len(names), len(quantities), figsize=(2.3 * len(quantities), 2.5 * len(names)),
                             squeeze=False)
    sizes = sorted({common.size_of(row["design"]) for rows in series.values() for row in rows})
    colour = {size: style.SERIES[i % len(style.SERIES)] for i, size in enumerate(sizes)}
    for i, name in enumerate(names):
        rows = series[name]
        target = common.ranks([row["target"] for row in rows])
        for j, (key, title) in enumerate(quantities):
            ax = axes[i][j]
            values = [row.get(key) for row in rows]
            group = "diagnostics" if key in common.DIAGNOSTICS else "baselines"
            rho = correlations[name][group].get(key)
            if any(value is None for value in values) or rho is None:
                ax.text(0.5, 0.5, "not defined\nfor every design" if any(v is None for v in values)
                        else "constant\nacross designs", ha="center", va="center", fontsize=8,
                        color=style.TEXT_MUTED, transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                x = common.ranks(values)
                ax.scatter(x, target, c=[colour[common.size_of(row["design"])] for row in rows], s=22)
                ax.text(0.05, 0.9, f"rho {rho:+.2f}" if group == "diagnostics" else f"|rho| {rho:.2f}",
                        transform=ax.transAxes, fontsize=8)
                ax.grid(True)
                ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{name}\nrank of the study's rate", fontsize=7)
            if i == len(names) - 1:
                ax.set_xlabel("rank of the quantity", fontsize=7)
    handles = [plt.Line2D([], [], marker="o", linestyle="none", color=colour[size], label=f"{size} subjects")
               for size in sizes]
    fig.legend(handles=handles, fontsize=8, loc="lower center", ncol=len(sizes), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.savefig(evidence_tier.asset_path(ASSETS, "geometry", "png", MODE), dpi=130)
    plt.close(fig)


operating_characteristics()
accelerators()
geometry()
