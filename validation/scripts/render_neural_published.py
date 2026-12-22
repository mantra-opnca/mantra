#!/usr/bin/env python3
"""Render the published neural ODE benchmark's smoke page and figures (issue #448) from
`validation/neural_published/reports/neural_published_smoke.json`. `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_neural_published.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import STAMP, asset_name, asset_path, readme_path, report_path  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

MODE = "smoke"
LABELS = {"mechanistic": "Two-compartment model (MANTRA)",
          "population": "Neural, no random effects (MANTRA)",
          "reduced": "Neural, 8 random effects (MANTRA)",
          "all_effects": "Neural, 62 random effects (MANTRA)",
          "nlmixr2_saem": "Neural, 62 random effects (nlmixr2)"}


def number(value, digits=3):
    return "none" if value is None else f"{value:.{digits}g}"


def table(headers, rows):
    """The first column to the left, the others to the right."""
    return aligned_table(headers, ["---"] + ["---:"] * (len(headers) - 1), rows)


def outcome(fit):
    if fit["status"] != "failed":
        return fit["status"].replace("_", " ")
    lines = [s for s in fit["reason"].splitlines() if s.strip()]
    return "failed: " + (lines[-1].strip() if lines else "no reason given")


def figures(report, assets):
    import dashboard_style as style
    import matplotlib.pyplot as plt

    style.use()
    assets.mkdir(parents=True, exist_ok=True)

    def save(figure, stem):
        figure.savefig(asset_path(assets, stem, "png", MODE), dpi=130, bbox_inches="tight")
        plt.close(figure)

    colours = dict(zip(LABELS, (style.ORANGE, style.BLUE, style.PURPLE, style.TEXT_MUTED, style.TEAL)))
    figure, axis = plt.subplots(figsize=(9, 5.2))
    curves = report["curves"]
    for k, s in enumerate(curves["training"]):
        axis.plot(s["times"], s["values"], "o", ms=4, color=style.TEXT_LIGHT, alpha=0.55,
                  label="Observations, 8 training subjects" if k == 0 else None)
    for name, line in curves["typical"].items():
        axis.plot(curves["times"], line, lw=2.2, color=colours[name],
                  ls="--" if name == "mechanistic" else "-", label=LABELS[name])
    axis.set(xlabel="Time after dose (h)", ylabel="Theophylline (mg/L)", ylim=(0, None),
             title=f"Short fits: typical curve at the mean dose, {curves['dose']:.2f} mg/kg")
    axis.grid(True)
    axis.legend(fontsize=9)
    save(figure, "typical_curves")

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    grid = report["right_hand_sides"]["smoothing"]
    for k, seed in enumerate(sorted({g["seed"] for g in grid})):
        points = sorted((g["scale"], g["largest_difference"]) for g in grid if g["seed"] == seed)
        left.loglog(*zip(*points), "o-", color=style.SERIES[k], label=f"Start {seed}")
    left.set(xlabel="Softplus scale s", ylabel="Largest difference from ReLU (mg/L)",
             title="Smoothing error of the concentration")
    left.legend(fontsize=9)
    left.grid(True)
    nets = {"AT": "absorption,\ntime", "AA": "absorption,\ndepot", "CC": "elimination,\ncentral",
            "CT": "elimination,\ntime"}
    for offset, name, label, colour in ((-0.2, "paper", "Bias sign of the article", style.TEAL),
                                        (0.2, "r_script", "Bias sign of the R script", style.PINK)):
        share = [100 * np.mean([r["active"][n]["ever"] for r in report["initialization"]
                                if r["convention"] == name]) for n in nets]
        bars = right.bar(np.arange(4) + offset, share, 0.38, color=colour, label=label)
        right.bar_label(bars, fmt="%.0f%%", color=style.TEXT_LIGHT, fontsize=9)
    right.set(xticks=range(4), ylabel="Units active somewhere in range (%)", ylim=(0, 135),
              title="Units that can act at the start, 10 starts")
    right.set_xticklabels(nets.values())
    right.legend(fontsize=9, loc="upper right")
    save(figure, "smoothing_and_start")

    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    cost = report["variability_cost"]
    for status, colour, label in (("evaluated", style.TEAL, "Evaluated"),
                                  ("failed", style.PINK, "Stopped or failed")):
        rows = [r for r in cost if r["status"] == status]
        if rows:
            axis.semilogy([r["effects"] for r in rows], [r["seconds"] for r in rows], "o",
                          ls="-" if status == "evaluated" else "", ms=8, color=colour, label=label)
    axis.set(xlabel="Random effects", ylabel="Seconds (log scale)",
             title="One LaplaceContinuous evaluation of one subject")
    axis.grid(True)
    axis.legend(fontsize=9)
    save(figure, "variability_cost")


def page(report):
    assets, checks = "assets", report["right_hand_sides"]
    fits = report["fits"]
    grouped = {}
    for r in checks["checks"]:
        grouped.setdefault(r["check"], []).append(r)
    rows = []
    for name, group in grouped.items():
        found = [r["largest_difference"] for r in group if r["largest_difference"] is not None]
        rows.append([name, f"{sum(r['passed'] for r in group)} of {len(group)}",
                     number(max(found) if found else None), number(group[0]["tolerance"])])
    controls = {}
    for c in checks["controls"]:
        controls.setdefault(c["control"], []).append(c)
    failures = [r for r in checks["checks"] if r.get("failure")]
    split = report["split_0"]
    parts = [
        STAMP.format(mode=MODE), "# Published neural ODE benchmark: smoke slice (issue #448)\n",
        "> **Smoke slice.** Equation checks, short fits and a rehearsal of the scoring. It holds no "
        "result of the study: no held-out observation was read "
        f"({split['held_out_observations_read']} records), and every fit is stopped early. The plan is "
        "[`predeclared.json`](predeclared.json), a draft until it is reviewed; see "
        "[`README.md`](README.md).\n",
        f"Computed at {describe(report)} in {report['seconds'] / 60:.1f} minutes.\n",
        "## The equations\n",
        "Largest difference in concentration (mg/L) over eight times and five starts.\n",
        table(["Check", "Passed", "Largest difference", "Tolerance"], rows)]
    if failures:
        parts.append("\nFailed solves, kept in the counts above:\n")
        parts += [f"- start {r['seed']}, {r['check']}: `{r['failure'].splitlines()[-1].strip()}`"
                  for r in failures]
    parts += [
        "\nEach wrong equation below must be told apart from the right one.\n",
        table(["Deliberate error", "Detected", "Smallest difference (mg/L)"],
              [[k, f"{sum(c['detected'] for c in g)} of {len(g)}",
                number(min(c["largest_difference"] for c in g))] for k, g in controls.items()]),
        f"\n![Smoothing error and active units]({assets}/{asset_name('smoothing_and_start', 'png', MODE)})\n",
        "## Short fits\n",
        f"Training subjects of split 0: {', '.join(map(str, split['train']))}.\n",
        table(["Fit", "Outcome", "Iterations", "Seconds"],
              [[LABELS[k], outcome(f), str(f.get("iterations", "")), f"{f.get('seconds', 0):.0f}"]
               for k, f in fits.items()]),
        f"\n![Typical curves]({assets}/{asset_name('typical_curves', 'png', MODE)})\n",
        "The objectives are not shown side by side: a pooled likelihood, a Laplace approximation and "
        "a SAEM run are different quantities. nlmixr2 stands in for Monolix and is a different tool.\n",
        "## Cost of random effects\n",
        table(["Random effects", "Outcome", "Seconds"],
              [[str(r["effects"]), outcome(r), f"{r['seconds']:.1f}"] for r in report["variability_cost"]]),
        f"\n![Cost]({assets}/{asset_name('variability_cost', 'png', MODE)})\n",
        "## Scoring rehearsal\n",
        "Two simulated subjects, so the numbers say only that the scoring runs.\n",
        table(["Fit", "Mode searches", "Not converged", "Forecast blind to later records"],
              [[LABELS[k], str(s["searches"]), str(s["searches_not_converged"]),
                "yes" if s["forecast_unchanged_by_later_observations"] else "NO"]
               for k, s in report["scoring_rehearsal"].items()])]
    if "baaz_pilot" in report:
        pilot = report["baaz_pilot"]
        ours, theirs, tag = pilot["recomputed"], pilot["authors_summary"], pilot["paper_tag"]
        names = {"pooled_median_absolute_prediction_error": "Median absolute error (mg/L)",
                 "pooled_mean_squared_error": "Mean squared error", "pooled_r2": "R squared",
                 "trimmed_mean_squared_error": "Mean squared error, trimmed 5%",
                 "trimmed_r2": "R squared, trimmed 5%"}
        parts += [
            "\n## The EB-VAE's own code: pilot\n",
            f"The authors' program at `{pilot['commit'][:10]}`, unmodified, "
            f"{ours['requested_splits']} of 100 splits, {len(ours['failed_splits'])} failed. Two "
            "splits say nothing about the article's result.\n",
            table(["Metric", "Authors' program", "Recomputed here"],
                  [[label, f"{theirs[k]:.4f}", f"{ours[k]:.4f}"] for k, label in names.items()]),
            f"\nMedian seconds per epoch: {', '.join(f'{s:.2f}' for s in pilot['epoch_seconds'])}. "
            f"The paper tag's clinical script (`{tag['commit'][:10]}`), its training loops capped at "
            f"{tag['epochs_per_loop']} epochs, ends in `{tag['error']}` "
            f"({tag['raised_in']}) before it writes a metric."]
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/neural_published"
    report = json.loads(report_path(layer / "reports", "neural_published", MODE).read_text())
    target, text = readme_path(layer, MODE), page(report)
    if args.check:
        if not target.exists() or target.read_text() != text:
            raise SystemExit(f"{target} is out of date; run render_neural_published.py")
        return
    figures(report, layer / "assets")
    target.write_bytes(text.encode())


if __name__ == "__main__":
    main()
