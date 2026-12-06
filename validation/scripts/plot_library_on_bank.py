#!/usr/bin/env python3
"""Figures of `validation/library_on_bank/` (issue #377) from `reports/study[_smoke].json`, in the
dashboard palette.

    python3 validation/scripts/plot_library_on_bank.py [ROOT] --mode smoke|full

- `selection`: per cell, the share of replicates whose selection has the truth's class support
  (a null truth: the share that selected nothing), the bank search beside the teacher route;
- `error`: per cell, the relative function error against the truth after the exact refit;
- `held_out`: per cell, each replicate's held-out score of the bank's refitted selection less the
  teacher route's;
- `cost`: per cell, the bank arm's median seconds beside the teacher route's.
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
import library_on_bank_common as common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
DIR = ROOT / "validation/library_on_bank"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads(evidence_tier.report_path(DIR / "reports", "study", MODE).read_text())
CELLS = report["population"]["cells"]
NAMES = list(CELLS)
SUMMARY = {name: common.cell_summary(cell) for name, cell in CELLS.items()}
BANK, TEACHER = style.TEAL, style.ORANGE
style.use()


def label(cell):
    return cell.replace("_", "\n")


def save(fig, stem):
    for ax in fig.axes:
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, stem, "png", MODE), dpi=130)
    plt.close(fig)


def paired_bars(ax, bank, teacher, ylabel):
    x = np.arange(len(NAMES))
    width = 0.38
    clean = lambda values: [0.0 if v is None else v for v in values]  # noqa: E731
    ax.bar(x - width / 2, clean(bank), width, color=BANK, label="search on the draw bank")
    ax.bar(x + width / 2, clean(teacher), width, color=TEACHER, label="teacher route (issue #227)")
    ax.set_xticks(x, [label(name) for name in NAMES], fontsize=7)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    # Under the axis: the bars reach the top of the panel.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def width():
    return max(9.0, 1.05 * len(NAMES) + 2.0)


def selection():
    def correct(rows, pick):
        flags = []
        for row in rows:
            item = pick(row)
            if item is None:
                flags.append(False)
            elif item.get("class_support_recovered") is None:
                flags.append(None)
            else:
                flags.append(bool(item["class_support_recovered"]))
        known = [f for f in flags if f is not None]
        return None if not known else sum(known) / len(flags)

    bank = [correct(CELLS[n]["rows"], lambda r: r.get("rules", {}).get(common.PRIMARY)) for n in NAMES]
    teacher = [correct(CELLS[n]["rows"], lambda r: r.get("teacher")) for n in NAMES]
    fig, ax = plt.subplots(figsize=(width(), 4.2))
    paired_bars(ax, bank, teacher, "share of planned replicates")
    ax.set_ylim(0, 1.05)
    ax.set_title("Selections with the truth's class support\n(no bar: none, or the library does not hold the truth)",
                 fontsize=10)
    save(fig, "selection")


def error():
    bank = [SUMMARY[n]["bank"]["refit_error_vs_truth"] for n in NAMES]
    teacher = [SUMMARY[n]["teacher"]["refit_error_vs_truth"] for n in NAMES]
    fig, ax = plt.subplots(figsize=(width(), 4.2))
    paired_bars(ax, bank, teacher, "relative function error (median)")
    ax.axhline(0.2, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set_title("Function error against the truth after the exact refit (dashed: the 0.2 limit)",
                 fontsize=10)
    save(fig, "error")


def held_out():
    fig, ax = plt.subplots(figsize=(width(), 4.2))
    rng = np.random.default_rng(377)
    for k, name in enumerate(NAMES):
        gaps = []
        for row in CELLS[name]["rows"]:
            entry, teacher = common.proposal_entry(row), row.get("teacher", {})
            if entry and entry["held_out_score"] is not None and teacher.get("refit_held_out_score") is not None:
                gaps.append(entry["held_out_score"] - teacher["refit_held_out_score"])
        if gaps:
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(gaps)), gaps, s=14, color=BANK, alpha=0.8)
            ax.plot([k - 0.3, k + 0.3], [np.median(gaps)] * 2, color=style.TEXT_LIGHT, linewidth=2)
    ax.axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
    ax.axhline(0.02, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(NAMES)), [label(name) for name in NAMES], fontsize=7)
    ax.set_ylabel("nats per held-out subject")
    ax.grid(axis="y")
    ax.set_title("Held-out score of the bank's refitted selection less the teacher route's\n"
                 "(point: a replicate; bar: the median; below zero the bank's is better; dashed: the margin)",
                 fontsize=10)
    save(fig, "held_out")


def cost():
    bank = [SUMMARY[n]["bank"]["seconds"] for n in NAMES]
    teacher = [SUMMARY[n]["teacher"]["seconds"] for n in NAMES]
    fig, ax = plt.subplots(figsize=(width(), 4.2))
    paired_bars(ax, bank, teacher, "seconds per replicate (median)")
    ax.set_title("Wall time: null fit, bank, both searches and refits; against teacher fits, sampling,\n"
                 "proposal and refits", fontsize=10)
    save(fig, "cost")


selection()
error()
held_out()
if MODE == "full":
    # The smoke page states no run time: every validation run rewrites and compares it.
    cost()
