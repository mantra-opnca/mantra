#!/usr/bin/env python3
"""Figures of the aggregate-integration study (issue #207), from its report.

    python3 validation/scripts/plot_aggregate_integration.py [ROOT] --mode smoke|full

`accuracy`: each method's relative error of an arm's integrated mean against the individuals it
evaluates, one panel per cell. `estimation`: each fit's error in `EMAX` and `ED50` by the data it
read and the method, every replicate a point, with the mean marked.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

FAMILIES = [("gauss_hermite", "Gauss-Hermite", style.TEAL, "o"),
            ("rqmc", "randomized QMC", style.ORANGE, "s"),
            ("control_variate", "control variate", style.PURPLE, "^")]
# The plug-in and the first-order Taylor rule have the same mean, so the plug-in is drawn last
# and dotted, over the other's dashes.
SINGLE = [("taylor_first", "Taylor, first order", style.BLUE, "--"),
          ("taylor_second", "Taylor, second order", style.TEXT_MUTED, "--"),
          ("plug_in", "plug-in", style.PINK, ":")]
FITS = [("individual", "mantra_fit", "individual records\n(mantra fit)", style.BLUE),
        ("mixed", "gauss_hermite", "mixed\nintegrated", style.TEAL),
        ("mixed", "plug_in", "mixed\nplug-in", style.PINK),
        ("aggregate", "gauss_hermite", "arm means\nintegrated", style.TEAL),
        ("aggregate", "taylor_second", "arm means\nTaylor 2", style.TEXT_MUTED),
        ("aggregate", "plug_in", "arm means\nplug-in", style.PINK)]


def accuracy(report, path):
    cells = sorted({r["cell"] for r in report["accuracy"]})
    figure, axes = plt.subplots(1, len(cells), figsize=(5.2 * len(cells), 4.4), squeeze=False,
                                sharey=True)
    for axis, cell in zip(axes[0], cells):
        rows = [r for r in report["accuracy"] if r["cell"] == cell and r.get("mean_error") is not None]
        for prefix, label, colour, marker in FAMILIES:
            own = sorted((r for r in rows if r["method"].startswith(prefix)),
                         key=lambda r: r["particles"])
            if own:
                axis.plot([r["particles"] for r in own],
                          [max(r["mean_error"], 1e-16) for r in own], marker=marker, color=colour,
                          label=label)
        for name, label, colour, dashes in SINGLE:
            own = [r for r in rows if r["method"] == name]
            if own:
                axis.axhline(max(own[0]["mean_error"], 1e-16), color=colour, linestyle=dashes,
                             linewidth=2.0 if dashes == ":" else 1.5,
                             label=f"{label} (one individual)")
        axis.set_xscale("log")
        axis.set_yscale("log")
        budgets = [r["particles"] for r in rows if r["particles"] > 1]
        if budgets:
            axis.set_xlim(10 ** np.floor(np.log10(min(budgets))),
                          10 ** np.ceil(np.log10(max(budgets)) + 1e-9))
        axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_title(cell.replace("_", " "))
        axis.set_xlabel("individuals evaluated per arm")
        axis.grid(True)
    axes[0][0].set_ylabel("relative error of the arm's mean")
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=8, loc="lower center",
                  ncol=2 if len(cells) == 1 else 3, frameon=False)
    figure.tight_layout(rect=(0, 0.16 if len(cells) == 1 else 0.12, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def estimation(report, path):
    scenarios = sorted({r["scenario"] for r in report["estimation"]})
    parameters = ["EMAX", "ED50"]
    figure, axes = plt.subplots(len(parameters), len(scenarios),
                                figsize=(5.6 * len(scenarios), 3.6 * len(parameters)),
                                squeeze=False, sharey="row")
    for column, scenario in enumerate(scenarios):
        for row, parameter in enumerate(parameters):
            axis = axes[row][column]
            labels = []
            run = [f for f in FITS if any((r["data"], r["method"]) == f[:2]
                                          for r in report["estimation"])]
            for position, (data, method, label, colour) in enumerate(run):
                errors = [r["parameters"][parameter]["error"] for r in report["estimation"]
                          if (r["scenario"], r["data"], r["method"]) == (scenario, data, method)
                          and r.get("parameters")]
                labels.append(label)
                if not errors:
                    continue
                jitter = np.linspace(-0.18, 0.18, len(errors)) if len(errors) > 1 else [0.0]
                axis.scatter(position + np.array(jitter), errors, s=14, color=colour, alpha=0.7)
                axis.plot([position - 0.28, position + 0.28], [np.mean(errors)] * 2,
                          color=style.TEXT_LIGHT, linewidth=1.6)
            axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
            axis.set_xticks(range(len(run)))
            axis.set_xticklabels(labels, fontsize=7)
            axis.grid(True, axis="y")
            if row == 0:
                axis.set_title(scenario.replace("_", " "))
            if column == 0:
                axis.set_ylabel(f"ln({parameter}) estimate - truth")
    figure.text(0.5, 0.01, "points: replicates; white bar: their mean", ha="center",
                fontsize=8, color=style.TEXT_MUTED)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root).resolve() / "validation/aggregate_integration"
    report = json.loads(evidence_tier.report_path(layer / "reports", "study", args.mode).read_text())
    style.use()
    (layer / "assets").mkdir(exist_ok=True)
    accuracy(report, evidence_tier.asset_path(layer / "assets", "accuracy", "png", args.mode))
    estimation(report, evidence_tier.asset_path(layer / "assets", "estimation", "png", args.mode))


if __name__ == "__main__":
    main()
