#!/usr/bin/env python3
"""Render the published neural ODE benchmark's pages and figures (issue #448) from its reports: the
smoke page, and the result block of README.md once the full report exists. `--check` writes nothing
and fails when a page is out of date.

    python3 validation/scripts/render_neural_published.py [ROOT] [--check] [--mode smoke|full]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import STAMP, asset_name, asset_path, readme_path, report_path  # noqa: E402
from readme_blocks import render, table as aligned_table  # noqa: E402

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


def smoke_figures(report, assets):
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


def smoke_page(report):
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
        "result of the study: split 0's held-out subjects were neither fitted nor scored, and the fits are "
        "short. The plan is [`predeclared.json`](predeclared.json) and the study is on "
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


ARMS = {"mantra_saem": "Neural ODE, MANTRA SAEM", "all_effects": "Neural ODE, MANTRA variational EM",
        "nlmixr2_saem": "Neural ODE, nlmixr2 SAEM",
        "nlmixr2_saem_raw_start": "Neural ODE, nlmixr2 SAEM, raw start",
        "mechanistic": "Two-compartment model, MANTRA"}
EVALUATIONS = {"primary": "Typical prediction", "secondary": "Forecast from early samples"}


def scored(runs, arm, evaluation, metric="mse"):
    """{split: error} of the splits that have one."""
    return {r["split"]: r["scores"][arm][evaluation][metric] for r in runs
            if evaluation in r["scores"].get(arm, {})}


def full_figures(report, assets):
    import dashboard_style as style
    import matplotlib.pyplot as plt

    style.use()
    runs = report["runs"]
    colours = dict(zip(ARMS, (style.BLUE, style.PURPLE, style.TEAL, style.TEXT_MUTED, style.ORANGE)))
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, (evaluation, title) in zip(axes, EVALUATIONS.items()):
        for k, (arm, label) in enumerate(ARMS.items()):
            points = scored(runs, arm, evaluation)
            axis.semilogy([n + 0.14 * (k - 2) for n in points], list(points.values()), "o", ms=7,
                          color=colours[arm], label=label)
        axis.set(xlabel="Split", ylabel="Held-out mean squared error (mg/L)², log scale", title=title,
                 xticks=[r["split"] for r in runs])
        axis.grid(True, axis="y")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(asset_path(assets, "held_out_error", "png", "full"), dpi=130, bbox_inches="tight")
    plt.close(figure)
    columns = 5
    figure, axes = plt.subplots(-(-len(runs) // columns), columns, figsize=(15, 6.2), sharex=True,
                                sharey=True, squeeze=False)
    for axis, r in zip(axes.flat, runs):
        for k, s in enumerate(r["observations"]):
            axis.plot(s["times"], [v * report["dose"] / s["dose"] for v in s["values"]], "o", ms=3.5,
                      color=style.TEXT_LIGHT, alpha=0.6, label="Held-out subjects, dose-scaled" if not k else None)
        for arm, label in ARMS.items():
            if arm in r["curves"] and arm != "nlmixr2_saem_raw_start":
                axis.plot(r["curve_times"], r["curves"][arm], lw=1.8, color=colours[arm], label=label,
                          ls="--" if arm == "mechanistic" else "-")
        axis.set(title=f"Split {r['split']}", ylim=(0, 14))
        axis.grid(True)
    for axis in axes[-1]:
        axis.set_xlabel("Time after dose (h)")
    for row in axes:
        row[0].set_ylabel("Theophylline (mg/L)")
    figure.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=10)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(asset_path(assets, "held_out_curves", "png", "full"), dpi=120, bbox_inches="tight")
    plt.close(figure)
    if "baaz" in report:
        arm_b_figure(report, assets)
    if "additions" in report:
        additions_figure(report["additions"], assets, colours)


ARM_B = {"pooled_median_absolute_prediction_error": "Median absolute error (mg/L)",
         "trimmed_mean_squared_error": "Mean squared error, trimmed 5%", "trimmed_r2": "R squared, trimmed 5%"}


def arm_b_figure(report, assets):
    import dashboard_style as style
    import matplotlib.pyplot as plt

    observed, predicted = np.concatenate(
        list(report["baaz"]["recomputed"]["observed_and_predicted"].values())).T
    figure, axis = plt.subplots(figsize=(6, 5.6))
    axis.plot([0, 8], [0, 8], color=style.TEXT_MUTED, lw=1.2, label="Predicted equals observed")
    axis.plot(predicted, observed, "o", ms=4, alpha=0.3, color=style.BLUE, mec="none",
              label="A hidden observation in one split")
    axis.set(xlabel="Predicted theophylline (mg/L)", ylabel="Observed theophylline (mg/L)",
             xlim=(0, 8), ylim=(0, 8), aspect="equal")
    axis.grid(True)
    axis.legend(loc="upper left", fontsize=9)
    figure.tight_layout()
    figure.savefig(asset_path(assets, "arm_b_predictions", "png", "full"), dpi=130, bbox_inches="tight")
    plt.close(figure)


EARLY_STOPS = {"m_step_failed": "its M-step failed", "failed_evaluation": "its objective could not be evaluated"}
LARGE_FORECAST = 50.0  # (mg/L)^2; the observations stay below 14 mg/L


def strict_median(runs, ours, other, evaluation):
    """The median error ratio over every split, a missing score or an early stop of `ours` counted as
    the worst. A reading added after the run; the verdict does not use it."""
    ratios = []
    for r in runs:
        score = r["scores"].get(ours, {}).get(evaluation)
        stopped = r["fits"][ours].get("stop") in EARLY_STOPS
        ratios.append(np.inf if score is None or stopped
                      else score["mse"] / r["scores"][other][evaluation]["mse"])
    return float(np.median(ratios))


def exceptions(runs, labels=()):
    """Every fit that failed, stopped early or has no score, and every forecast far off the data."""
    lines, labels = [], ARMS | dict(labels)
    for r in runs:
        for arm, fit in r["fits"].items():
            head, score = f"- split {r['split']}, {labels.get(arm, arm)}: ", r["scores"].get(arm, {})
            if fit["status"] == "failed":
                lines.append(head + outcome(fit))
                continue
            if fit.get("stop") in EARLY_STOPS:
                lines.append(f"{head}stopped after {fit['iterations']} iteration(s) because "
                             f"{EARLY_STOPS[fit['stop']]}; its last point was scored.")
            if score.get("status") == "failed":
                lines.append(f"{head}fitted, but the scorer failed: {score['reason']}")
            far = [str(p["m"]) for p in score.get("prefix", []) if not p["mse"] <= LARGE_FORECAST]
            if far:
                lines.append(f"{head}forecast MSE above {LARGE_FORECAST:g} (mg/L)² from the first "
                             f"{', '.join(far)} sample(s); the median over sample counts hides it.")
            training = r["training_scores"].get(arm, {}).get("mse", 0)
            if not training <= LARGE_FORECAST:
                lines.append(f"{head}training MSE {training:.2g} (mg/L)².")
    return lines


def confirmation_block(found, rule):
    """The residual prior on ten new splits, by arm A's rule."""
    runs, labels = found["runs"], {"mantra_saem_prior": "Neural ODE, MANTRA SAEM, prior on the residual SDs",
                                   "mantra_saem": ARMS["mantra_saem"]}
    said, rows, errors = [], [], []
    for ours, arm in found["verdict"]["arms"].items():
        said.append(f"- **{labels[ours]}:** " + (
            "no verdict, because more splits failed than the plan allows." if not arm["usable"] else
            "holds up by the declared rule." if arm["holds_up"] else "does not hold up by the declared rule."))
        for name, c in arm["comparisons"].items():
            other, evaluation = name.split("/")
            rows.append([labels[ours], ARMS[other], EVALUATIONS[evaluation], number(c["median"]),
                         number(strict_median(runs, ours, other, evaluation)),
                         f"{sum(x < 1 for x in c['ratios'])} of {len(c['ratios'])}", "yes" if c["within"] else "no"])
    for arm in (*labels, "nlmixr2_saem", "mechanistic"):
        typical, forecast = (list(scored(runs, arm, e).values()) for e in EVALUATIONS)
        errors.append([labels.get(arm, ARMS.get(arm, arm)), f"{len(typical)} of {len(runs)}",
                       number(float(np.median(typical))), number(max(typical)),
                       number(float(np.median(forecast))), number(max(forecast))])
    return ["### Arm A again: a weak prior on the residual error, on ten new splits\n",
            f"Computed at {describe(found)}. Splits {runs[0]['split']} to {runs[-1]['split']}, none scored before.\n",
            *said, "",
            table(["Fit", "Against", "Evaluation", "Median error ratio", "Failures as worst", "Fit lower",
                   f"Within {rule['ratio']}"], rows), "\nErrors over the splits, in (mg/L)².\n",
            table(["Fit", "Scored", "Typical MSE, median", "Typical MSE, worst", "Forecast MSE, median",
                   "Forecast MSE, worst"], errors), "\nFailures, early stops and extreme errors:\n",
            *(exceptions(runs, labels) or ["None."]), ""]


def conventional_block(report):
    """A two-compartment model on arm B's own splits: added after its result was known."""
    splits = report["conventional"]["splits"]
    theirs = report["baaz"]["recomputed"]["observed_and_predicted"]
    done = [s for s in splits if "observed_and_predicted" in s]

    def pairs_of(n):
        return theirs[str(n)] if isinstance(theirs, dict) else theirs[n]

    def errors(pairs):
        pairs = np.array(pairs)
        return pairs[:, 1] - pairs[:, 0]

    rows, middle = [], {}
    for label, sets in (("Two-compartment model, MANTRA", [s["observed_and_predicted"] for s in done]),
                        ("EB-VAE, the authors' code", [pairs_of(s["split"]) for s in done])):
        e = np.concatenate([errors(p) for p in sets])
        middle[label] = [float(np.median(np.abs(errors(p)))) for p in sets]
        rows.append([label, f"{np.median(np.abs(e)):.3f}", f"{np.sqrt(np.mean(e ** 2)):.3f}"])
    ours, other = middle.values()
    return ["### A conventional model on arm B's splits\n",
            "**Added after arm B's result was known, with no rule attached.** The article compares its method with "
            "another neural ODE only. "
            f"Computed at {describe(report['conventional'])}. {len(splits) - len(done)} of {len(splits)} splits failed.\n",
            table(["Model", "Median absolute error (mg/L)", "RMSE (mg/L)"], rows),
            f"\nThe two-compartment model has the lower median error in {sum(a < b for a, b in zip(ours, other))} of "
            f"{len(done)} splits. The splits share twelve subjects, so they are not independent. The two-compartment "
            "model reads a held-out subject's earlier observations through its conditional mode, the EB-VAE through its "
            "encoder.\n"]


ADDED = ("mantra_saem", "all_effects", "nlmixr2_saem")


def additions_figure(found, assets, colours):
    """Left: each training subject's smallest prior-whitened eigenvalue. Right: error by start."""
    import dashboard_style as style
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=(1.25, 1))
    for k, arm in enumerate(ADDED):
        rows = [r for r in found["curvature"] if r["fit"] == arm and "smallest" in r]
        for settled, marker in ((True, "o"), (False, "x")):
            mine = [r for r in rows if r["mode_converged"] is settled]
            left.plot([r["split"] + (k - 1) * 0.22 for r in mine], [r["smallest"] for r in mine], marker,
                      ms=5, color=colours[arm], ls="",
                      label=ARMS[arm] + ("" if settled else ", mode search stopped short") if mine else None)
    left.axhline(found["flag_below"], color=style.TEXT_MUTED, ls=":", lw=1.2, label="flagged below")
    left.set_yscale("symlog", linthresh=1)
    left.set_xticks(sorted({r["split"] for r in found["curvature"]}))
    left.set(xlabel="split", ylabel="smallest eigenvalue, prior-whitened Hessian")
    left.set_ylim(-5000, 5)
    left.legend(fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    splits = sorted({r["split"] for r in found["starts"]})
    for k, arm in enumerate(ADDED):
        for r in found["starts"]:
            score = r["scores"].get(arm, {})
            if "primary" not in score:
                continue
            for evaluation, marker in (("primary", "o"), ("secondary", "^")):
                x = 2 * splits.index(r["split"]) + (evaluation == "secondary") + (k - 1) * 0.22
                right.plot(x, score[evaluation]["mse"], marker, ms=7 if r["recorded_start"] else 5,
                           color=colours[arm], mfc=colours[arm] if r["recorded_start"] else "none")
    right.set_yscale("log")
    right.set_xticks(range(2 * len(splits)), [f"split {s}\n{w}" for s in splits for w in ("typical", "forecast")],
                     fontsize=8)
    right.set_ylabel("held-out MSE, (mg/L)²")
    ink = style.TEXT_LIGHT
    right.legend(handles=[plt.Line2D([], [], color=ink, marker="o", ls="", label="arm A's recorded start"),
                          plt.Line2D([], [], color=ink, marker="o", ls="", mfc="none", label="another start")],
                 fontsize=8)
    figure.tight_layout()
    figure.savefig(asset_path(assets, "additions", "png", "full"), dpi=130, bbox_inches="tight")
    plt.close(figure)


def additions_block(report):
    """The conditional Hessians, the starts and the memory: added after arm A's result."""
    found, flags, memory, spread = report["additions"], [], [], []
    for arm in ADDED:
        rows = [r for r in found["curvature"] if r["fit"] == arm]
        known = [r["smallest"] for r in rows if "smallest" in r]
        flags.append([ARMS[arm], len(rows), sum("reason" in r for r in rows),
                      sum(not r.get("mode_converged", True) for r in rows),
                      sum(0 < v < found["flag_below"] for v in known), sum(v <= 0 for v in known),
                      number(min(known)) if known else "none", number(float(np.median(known))) if known else "none"])
        fits = [r["fits"][arm] for r in found["starts"] if arm in r["fits"]]
        peaks = [f["peak_rss_bytes"] / 2**20 for f in fits if f.get("peak_rss_bytes")]
        memory.append([ARMS[arm], f"{len(peaks)} of {len(found['starts'])}",
                       number(float(np.median(peaks))) if peaks else "none", number(max(peaks)) if peaks else "none"])
        for split in sorted({r["split"] for r in found["starts"]}):
            mine = [r for r in found["starts"] if r["split"] == split]
            for evaluation, label in EVALUATIONS.items():
                errors = [r["scores"][arm][evaluation]["mse"] for r in mine if evaluation in r["scores"].get(arm, {})]
                spread.append([ARMS[arm], split, label, f"{len(errors)} of {len(mine)}",
                               *((number(min(errors)), number(max(errors)), number(max(errors) / min(errors)))
                                 if errors else ("none",) * 3)])
    return ["### Arm A: conditional Hessians, other starts and memory\n",
            f"**Added after arm A's result was known, with no rule attached.** Computed at {describe(found)}.\n",
            "A fit's marginal approximations need each subject's conditional Hessian to be positive definite at its "
            "mode. The number is its smallest eigenvalue in the coordinates where the prior is the identity: 1 where "
            f"the data say nothing, flagged by MANTRA's fitters below {found['flag_below']}, no Laplace term at or below "
            "0. It is computed here in NumPy at the recorded estimates, one row per split and training subject. The "
            "networks' units are ReLU, so the Hessian exists between their kinks.\n",
            table(["Fit", "Subjects", "Not evaluated", "Mode search stopped short", "Flagged", "Not positive definite",
                   "Smallest", "Median"], flags),
            f"\n![Conditional curvature and starts](assets/{asset_name('additions', 'png', 'full')})\n",
            f"Three starting networks on each of the splits {', '.join(str(s) for s in sorted({r['split'] for r in found['starts']}))}: "
            "arm A's own and two new draws of the starting weights, every algorithm's own seed unchanged.\n",
            table(["Fit", "Split", "Evaluation", "Scored", "Lowest MSE", "Highest MSE", "Highest over lowest"], spread),
            "\nPeak resident memory of one fit's process, over the same runs. nlmixr2's includes R and the compiling "
            "of its model.\n",
            table(["Fit", "Measured", "Median (MiB)", "Largest (MiB)"], memory), ""]


def full_block(report, plan):
    runs, found, rule = report["runs"], report["verdict"], plan["arm_a"]["rule"]
    middle = lambda values: number(float(np.median(values))) if len(values) else "none"  # noqa: E731
    rows = []
    for arm, label in ARMS.items():
        fits = [r["fits"][arm] for r in runs]
        rows.append([label, f"{sum('primary' in r['scores'].get(arm, {}) for r in runs)} of {len(runs)}",
                     *(middle(list(scored(runs, arm, e, m).values())) for e in EVALUATIONS for m in ("mse", "mrae")),
                     middle([r["training_scores"][arm]["mse"] for r in runs if arm in r["training_scores"]]),
                     middle([f["seconds"] / 60 for f in fits if f.get("seconds")])])
    comparisons = []
    verdicts = []
    for ours, arm in found["arms"].items():
        verdicts.append(f"- **{ARMS[ours]}:** " + (
            "no verdict, because more splits failed than the plan allows." if not arm["usable"] else
            "holds up by the declared rule." if arm["holds_up"] else
            "does not hold up by the declared rule."))
        for name, c in arm["comparisons"].items():
            other, evaluation = name.split("/")
            comparisons.append([ARMS[ours], ARMS[other], EVALUATIONS[evaluation], number(c["median"]),
                                number(strict_median(runs, ours, other, evaluation)),
                                f"{sum(x < 1 for x in c['ratios'])} of {len(c['ratios'])}",
                                "yes" if c["within"] else "no"])
    parts = [f"Computed at {describe(report)}.\n", *verdicts, "",
             f"The rule asks for a median error ratio of at most {rule['ratio']} in all four rows of a fit.\n",
             table(["Fit", "Against", "Evaluation", "Median error ratio", "Failures as worst", "Fit lower", "Within"],
                   comparisons),
             "\n`Failures as worst` was added after the run and is not part of the rule: it counts a split "
             "with no score, or whose fit stopped early, as the largest ratio of the ten.\n",
             "\nMedians over the splits. Errors are in (mg/L)² (MSE) or relative (MRAE).\n",
             table(["Fit", "Scored", "Typical MSE", "Typical MRAE", "Forecast MSE", "Forecast MRAE",
                    "Training MSE", "Minutes"], rows),
             f"\n![Held-out error by split](assets/{asset_name('held_out_error', 'png', 'full')})\n",
             f"![Typical curves over the held-out subjects](assets/{asset_name('held_out_curves', 'png', 'full')})\n"]
    found_exceptions = exceptions(runs)
    if found_exceptions:
        parts += ["Failures, early stops and extreme errors:\n", *found_exceptions, ""]
    if "confirmation" in report:
        parts += confirmation_block(report["confirmation"], rule)
    if "baaz" in report:
        ours = report["baaz"]["recomputed"]
        rows = []
        for key, label in ARM_B.items():
            c, unseen = ours["agreement"][key], ours["agreement_without_the_pilot_splits"][key]
            low, high = c["interval_95"]
            rows.append([label, f"{c['article']:.2f}", f"{c['recomputed']:.3f}", f"{low:.3f} to {high:.3f}",
                         "yes" if c["agrees"] else "no", f"{unseen['recomputed']:.3f}",
                         "yes" if unseen["agrees"] else "no"])
        parts += ["### Arm B: the EB-VAE's own code\n",
                  f"Computed at {describe(report['baaz'])}. {ours['requested_splits']} splits, "
                  f"{len(ours['failed_splits'])} failed.\n",
                  table(["Metric", "Article", "Rerun", "95% interval over splits", "Agrees",
                         "Rerun, 98 unseen splits", "Agrees"], rows),
                  "\nBy the declared rule a value agrees when the article's lies in the interval, or within 15% of "
                  "the rerun's (0.03 for R squared). The interval redraws whole splits, so it covers the choice of "
                  "held-out subjects and not a difference between two versions of the code.\n",
                  f"![Arm B, observed against predicted](assets/{asset_name('arm_b_predictions', 'png', 'full')})\n"]
    if "conventional" in report:
        parts += conventional_block(report)
    if "additions" in report:
        parts += additions_block(report)
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "full"), help="one page alone; both by default")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/neural_published"
    if args.mode != "full":
        report = json.loads(report_path(layer / "reports", "neural_published", MODE).read_text())
        target, text = readme_path(layer, MODE), smoke_page(report)
        if args.check:
            if not target.exists() or target.read_text() != text:
                raise SystemExit(f"{target} is out of date; run render_neural_published.py")
        else:
            smoke_figures(report, layer / "assets")
            target.write_bytes(text.encode())
    source = report_path(layer / "reports", "neural_published", "full")
    if args.mode != "smoke" and source.exists():
        report = json.loads(source.read_text())
        plan = json.loads((layer / "predeclared.json").read_text())
        if not args.check:
            full_figures(report, layer / "assets")
        render(readme_path(layer, "full"), {"result": full_block(report, plan)}, args.check,
               "render_neural_published.py")


if __name__ == "__main__":
    main()
