#!/usr/bin/env python3
"""Evidence for SAEM, importance-sampling EM, the importance-sampling evaluation and the Louis
information on left-censored and count records (issue #355).

`python3 validation/scripts/saem_records_evidence.py .` runs the release example
`saem_records_evidence`, which writes `validation/saem/reports/records.json` (every result against
the exact marginal likelihood by an independent quadrature), then draws
`validation/saem/assets/saem-records.png`. The README's section 7 is rendered from the report by
`render_saem.py`.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/saem"
REP, ASSETS = DIR / "reports", DIR / "assets"

# One colour and marker per method, the same in every panel.
METHODS = [
    ("LaplaceContinuous (rtr)", "Laplace fit", style.SERIES[1], "s"),
    ("SAEM", "SAEM (one marker per seed)", style.SERIES[0], "o"),
    ("importance-sampling EM", "importance-sampling EM (per seed)", style.SERIES[2], "D"),
    ("SAEM, censored records left out (control)", "SAEM, censored records left out", style.SERIES[4], "x"),
]


def short(name):
    return name.replace("omega_log_cholesky_0_0", "omega (log sd)").replace("log_", "ln ")


def estimates_panel(axis, family):
    names = family["parameters"]
    ys = list(range(len(names)))
    axis.axvspan(-1, 1, color=style.GRID_COLOR, alpha=0.6, label="one standard error")
    axis.axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    offsets = {method: (index - 1.5) * 0.16 for index, (method, *_rest) in enumerate(METHODS)}
    for method, label, colour, marker in METHODS:
        rows = [row for row in family["fits"] if row["method"] == method]
        if not rows:
            continue
        for index, row in enumerate(rows):
            axis.plot(row["in_standard_errors"], [y + offsets[method] for y in ys], marker,
                      color=colour, markersize=5 if marker != "x" else 6, linestyle="none",
                      label=label if index == 0 else None)
    axis.set_yticks(ys)
    axis.set_yticklabels([short(name) for name in names], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel("estimate minus the exact estimate (exact standard errors)", fontsize=9)
    share = family["censored_share"]
    title = f"{family['family']} fixture, {family['subjects']} subjects"
    if share > 0:
        title += f" ({100 * share:.0f}% of records censored)"
    axis.set_title(title, fontsize=10)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/examples/saem_records_evidence")], cwd=ROOT, check=True)
    report = json.loads((REP / "records.json").read_text())
    families = report["families"]
    style.use()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6))
    (censored_axis, poisson_axis), (importance_axis, louis_axis) = axes
    estimates_panel(censored_axis, families[0])
    estimates_panel(poisson_axis, families[1])
    # One legend for both estimate panels, below them, off the data.
    handles, labels = censored_axis.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.5, 0.52), ncol=3)

    # The importance-sampling evaluation at the exact optimum: each seed's estimate minus the exact
    # value with two of its standard errors, and the Laplace value beside it.
    ticks, tick_labels = [], []
    for position, family in enumerate(families):
        rows = family["importance"]
        for index, row in enumerate(rows):
            x = position + (index - 1) * 0.12
            importance_axis.errorbar([x], [row["minus_exact"]], yerr=[2 * row["standard_error"]], fmt="o",
                                     color=style.SERIES[0], markersize=5, capsize=3,
                                     label="importance sampling, one seed (2 standard errors)"
                                     if position == 0 and index == 0 else None)
        importance_axis.plot([position + 0.3], [rows[0]["laplace_minus_exact"]], "s", color=style.SERIES[1],
                             markersize=6, label="LaplaceContinuous" if position == 0 else None)
        ticks.append(position)
        tick_labels.append(family["family"])
    importance_axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    importance_axis.set_xticks(ticks)
    importance_axis.set_xticklabels(tick_labels, fontsize=9)
    importance_axis.set_xlim(-0.5, len(families) - 0.5)
    importance_axis.set_ylabel("objective minus the exact (nats)", fontsize=9)
    importance_axis.set_title("marginal likelihood at the exact estimate", fontsize=10)
    importance_axis.legend(frameon=False, fontsize=9, loc="upper left")

    # The Louis information at the truth: each diagonal entry over the exact one, with two of its
    # standard errors.
    xs, labels = [], []
    position = 0
    for family in families:
        for row in family["louis"]["diagonal"]:
            louis_axis.errorbar([position], [row["louis"] / row["exact"]],
                                yerr=[2 * row["standard_error"] / row["exact"]], fmt="o",
                                color=style.SERIES[0], markersize=5, capsize=3,
                                label="Louis / exact (2 standard errors)" if position == 0 else None)
            xs.append(position)
            labels.append(f"{family['family']}: {short(row['parameter'])}")
            position += 1
    louis_axis.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    louis_axis.set_xticks(xs)
    louis_axis.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    louis_axis.set_ylabel("diagonal entry, Louis over exact", fontsize=9)
    louis_axis.set_title("observed information at the truth", fontsize=10)
    louis_axis.legend(frameon=False, fontsize=9, loc="upper left")

    fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.14, wspace=0.3, hspace=0.62)
    fig.savefig(ASSETS / "saem-records.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
