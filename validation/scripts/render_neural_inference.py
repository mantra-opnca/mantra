#!/usr/bin/env python3
"""Render the neural inference comparison's pages and figures (issues #55 and #177) from its reports:
the smoke page, and the generated blocks of README.md: the comparison's once its full report exists,
the frozen-mode ablation's (`neural_frozen_mode_page.py`) and the encoder inputs'
(`neural_parallax_page.py`). `--check` writes nothing and fails when a page is out of date.

    python3 validation/scripts/render_neural_inference.py [ROOT] [--check] [--mode smoke|full]
        [--only comparison|frozen-mode|parallax]  draw one study's figures; the page always holds all
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_frozen_mode_page as frozen_mode  # noqa: E402
import neural_parallax_page as parallax  # noqa: E402
from evidence_provenance import describe  # noqa: E402
from evidence_tier import STAMP, asset_name, asset_path, readme_path, report_path  # noqa: E402
from readme_blocks import render, table as aligned_table  # noqa: E402

HYBRID = {"laplace_bfgs": "Joint Laplace, BFGS",
          "laplace_contracted": "Joint Laplace, BFGS, contracted adjoint", "laplace_rbfgs": "Joint Laplace, R-BFGS",
          "laplace_alternating": "Alternating Laplace, L-BFGS", "importance_em": "Importance EM",
          "bound_mean_field": "Variational EM, mean field", "bound_low_rank": "Variational EM, low rank",
          "bound_structured": "Variational EM, structured",
          "bound_natural_gradient": "Variational, joint natural gradient", "amortized": "Amortized (EB-VAE)",
          "linear": "Conventional model, linear elimination"}
THEOPH = {"learned_prior": "EB-VAE (prior learned)", "fixed_prior": "VAE (prior fixed)",
          "free_posteriors": "Variational, no encoder",
          "learned_prior_long": "EB-VAE (prior learned), trained longer",
          "fixed_prior_long": "VAE (prior fixed), trained longer",
          "free_posteriors_long": "Variational, no encoder, trained longer",
          "mechanistic": "Two-compartment model",
          "no_pretraining": "EB-VAE, no pretraining", "no_warmup": "EB-VAE, no warm-up",
          "raw_input": "EB-VAE, inputs not normalized"}
BASELINE = "laplace_bfgs"
SAME_OBJECTIVE = ("laplace_bfgs", "laplace_contracted")  # two gradient routes of joint Laplace


def cost(arm, kind):
    return arm["cost"].get(kind) if arm["status"] == "ok" else None


def judged(data, margin):
    """{arm: its reading by the plan's gain rule} on one network's data sets."""
    costs = {k: [m for a in SAME_OBJECTIVE if a in data[0]["arms"]
                 for m in [median([cost(r["arms"][a], k) for r in data])] if m is not None]
             for k in ("cpu_seconds", "peak_bytes")}
    share = lambda a: median([r["arms"][a]["coverage"].get("share") for r in data  # noqa: E731
                              if r["arms"][a]["status"] == "ok"])
    out = {}
    for arm in data[0]["arms"]:
        if arm in SAME_OBJECTIVE or arm == "linear":
            continue
        failed = sum(r["arms"][arm]["status"] != "ok" for r in data)
        unscored = sum(r["arms"][arm]["status"] == "ok" and excess(r, arm) is None for r in data)
        pairs = [(excess(r, arm), excess(r, BASELINE)) for r in data
                 if r["arms"][arm]["status"] == "ok" and r["arms"][BASELINE]["status"] == "ok"]
        worse = median([a - b for a, b in pairs if a is not None and b is not None])
        ratios = {k: None if not costs[k] or median([cost(r["arms"][arm], k) for r in data]) is None
                  else median([cost(r["arms"][arm], k) for r in data]) / min(costs[k]) for k in costs}
        usable = failed <= 1 and unscored <= 1 and worse is not None and share(BASELINE) is not None
        matched = usable and worse <= margin
        covered = usable and share(arm) is not None and share(arm) >= share(BASELINE) - 0.05
        cheaper = any(v is not None and v <= 0.5 for v in ratios.values())
        out[arm] = {"usable": usable, "worse": worse, "matched": matched, "covered": covered, "ratios": ratios,
                    "gain": bool(matched and covered and cheaper)}
    return out


def verdict_table(data, margin):
    yes = lambda v: "yes" if v else "no"  # noqa: E731
    return table(["Arm", "Held-out -ln L above joint Laplace's", "Matched", "Coverage kept", "CPU time ratio",
                  "Memory ratio", "Gain"],
                 [[HYBRID[a], fixed(v["worse"]), *((yes(v["matched"]), yes(v["covered"])) if v["usable"]
                                                 else ("no verdict", "no verdict")),
                   number(v["ratios"]["cpu_seconds"]), number(v["ratios"]["peak_bytes"]),
                   yes(v["gain"]) if v["usable"] else "no verdict"] for a, v in judged(data, margin).items()])


def number(value, digits=3):
    return "none" if value is None else f"{value:.{digits}g}"


def fixed(value, digits=1):
    return "none" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    return aligned_table(headers, ["---"] + ["---:"] * (len(headers) - 1), rows)


def median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def score(arm, which):
    """-ln L where the evaluation stands: an unqualified one is shown as absent, and counted."""
    found = arm.get(which) or {}
    return found.get("objective") if found.get("qualified") else None


def excess(row, arm, which="held_out"):
    ours, truth = score(row["arms"][arm], which), score(row["truth"], which)
    return None if ours is None or truth is None else ours - truth


def sizes(report):
    """{network: its data sets}, in the plan's order."""
    out = {}
    for row in report["hybrid"]:
        out.setdefault(row["size"], []).append(row)
    return out


def hybrid_table(data):
    rows = []
    for arm, label in HYBRID.items():
        if arm not in data[0]["arms"]:
            continue
        runs = [r["arms"][arm] for r in data]
        done = [a for a in runs if a["status"] == "ok"]
        rows.append([label, f"{len(runs) - len(done)}/{len(runs)}",
                     fixed(median([excess(r, arm) for r in data if r["arms"][arm]["status"] == "ok"])),
                     fixed(median([excess(r, arm, "train") for r in data
                                   if r["arms"][arm]["status"] == "ok"])),
                     number(median([a["rate"]["rmse_log"] for a in done])),
                     fixed(median([100 * a["coverage"]["share"] for a in done if a["coverage"]["status"] == "ok"])),
                     number(median([a["transfer"]["rmse_log"] for a in done if a["transfer"]["status"] == "ok"])),
                     number(median([a["omega"][0][0] for a in done])), number(median([a["omega"][1][1] for a in done])),
                     fixed(median([a["cost"].get("cpu_seconds") for a in done]), 0),
                     fixed(median([a["cost"]["peak_bytes"] / 2 ** 20 for a in done if a["cost"].get("peak_bytes")]), 0)])
    truth = [r["truth"] for r in data]
    rows.append(["*The true model*", "", "0.0", "0.0", "0",
                 fixed(median([100 * t["coverage"]["share"] for t in truth if t["coverage"]["status"] == "ok"])),
                 number(median([t["transfer"]["rmse_log"] for t in truth if t["transfer"]["status"] == "ok"])),
                 "0.09", "0.04", "", ""])
    return table(["Arm", "Failed", "Held-out -ln L above the truth's", "Training -ln L above the truth's",
                  "Elimination rate, log RMSE", "Inside the 90% interval (%)",
                  "New regimen, log RMSE", "Variance, elimination",
                  "Variance, volume", "CPU seconds", "Peak MiB"], rows)


def forecast_pairs(report, arm, way):
    """[(subject, time, observed, predicted)] over the splits, or [] where a forecast failed."""
    out = []
    for row in report["theophylline"]:
        found = (row["arms"].get(arm) or {}).get("forecast", {}).get(way)
        if isinstance(found, list):
            out += found
    return out


def forecast_error(pairs):
    return None if not pairs else float(np.sqrt(np.mean([(p[2] - p[3]) ** 2 for p in pairs])))


def theoph_table(report):
    rows = []
    for arm, label in THEOPH.items():
        runs = [r["arms"][arm] for r in report["theophylline"] if arm in r["arms"]]
        if not runs:
            continue
        done = [a for a in runs if a["status"] == "ok"]
        held = [score(a, "held_out") for a in done]
        rows.append([label, f"{len(runs) - len(done)}/{len(runs)}", fixed(median([score(a, "train") for a in done])),
                     fixed(median(held)), f"{sum(h is None for h in held)}/{len(done)}",
                     number(forecast_error(forecast_pairs(report, arm, "mode"))),
                     number(forecast_error(forecast_pairs(report, arm, "encoder"))),
                     fixed(median([a["cost"].get("cpu_seconds") for a in done]), 0)])
    theirs = [(None, None, *pair) for pairs in report["authors"].values() for pair in pairs]
    rows.append(["*The EB-VAE's authors' own program, same splits*", "", "", "", "", "", number(forecast_error(theirs)), ""])
    return table(["Arm", "Failed", "Training -ln L", "Held-out -ln L", "Held-out scores not qualified",
                  "Forecast RMSE (mg/L), conditional mode", "Forecast RMSE (mg/L), encoder", "CPU seconds"], rows)


def cost_panels(axes, data, colour, marks, style):
    from matplotlib.ticker import MaxNLocator

    for arm, label in HYBRID.items():
        done = [r for r in data if arm in r["arms"] and r["arms"][arm]["status"] == "ok"
                and excess(r, arm) is not None]
        if not done:
            continue
        time = [r["arms"][arm]["cost"]["cpu_seconds"] for r in done]
        for axis, y in zip(axes, ([excess(r, arm) for r in done], [r["arms"][arm]["rate"]["rmse_log"] for r in done])):
            axis.plot(time, y, marks[arm], ms=5, alpha=0.35, color=colour[arm])
            axis.plot(np.median(time), np.median(y), marks[arm], ms=11, mec=style.TEXT_LIGHT, color=colour[arm],
                      label=label)
    weights = data[0]["weights"]
    axes[0].set(xscale="log", xlabel="CPU seconds of the fit",
                ylabel="Held-out -ln L above the true model's",
                title=f"{weights} weights: prediction of new subjects against cost")
    axes[1].set(xscale="log", xlabel="CPU seconds of the fit", ylabel="Log-scale RMSE",
                title=f"{weights} weights: error of the learned elimination rate")
    axes[0].set_yscale("symlog", linthresh=10)
    low, high = axes[0].get_ylim()
    ticks = [t for t in (-20, -10, 0, 5, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 1000) if low <= t <= high]
    if len(ticks) < 3:
        ticks = [t for t in MaxNLocator(5).tick_values(low, high) if low <= t <= high]
    axes[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].yaxis.minorticks_off()
    for axis in axes:
        axis.grid(True)


def figures(report, assets, mode):
    import dashboard_style as style
    import matplotlib.pyplot as plt
    from neural_inference_evidence import AMOUNTS, RENALS, true_rate

    style.use()
    assets.mkdir(parents=True, exist_ok=True)

    def save(figure, stem):
        if mode == "smoke":
            figure.text(0.5, 1.0, "SMOKE RUN: fits of a few steps, not a result", ha="center", va="bottom",
                        fontsize=13, color=style.ORANGE)
        figure.savefig(asset_path(assets, stem, "png", mode), dpi=130, bbox_inches="tight")
        plt.close(figure)

    families = {"laplace": style.ORANGE, "importance": style.PINK, "bound": style.BLUE, "amortized": style.TEAL,
                "linear": style.TEXT_MUTED}
    marks = dict(zip(HYBRID, ("o", "P", "s", "^", "D", "o", "s", "^", "v", "D", "X"), strict=True))
    colour = {a: next(c for k, c in families.items() if a.startswith(k)) for a in HYBRID}
    small, *_ = networks = list(sizes(report).values())
    figure, grid = plt.subplots(len(networks), 2, figsize=(13, 5.2 * len(networks)), squeeze=False)
    for axes, data in zip(grid, networks):
        cost_panels(axes, data, colour, marks, style)
    handles = {label: h for axes in grid for h, label in zip(*axes[0].get_legend_handles_labels())}
    figure.tight_layout()
    figure.legend(handles.values(), handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                  title="Large marks: medians. Small marks: single data sets")
    save(figure, "accuracy_against_cost")

    figure, axes = plt.subplots(2, 6, figsize=(20, 7.2), sharex=True, sharey=True)
    shades = (style.BLUE, style.TEAL, style.ORANGE)
    for axis, (arm, label) in zip(axes.flat, HYBRID.items(), strict=False):
        for k, renal in enumerate(RENALS):
            axis.plot(AMOUNTS, true_rate(AMOUNTS, renal), "--", lw=2, color=shades[k])
            for r in small:
                if r["arms"][arm]["status"] == "ok":
                    axis.plot(AMOUNTS, r["arms"][arm]["rate"]["curves"][k], lw=1.1, alpha=0.7, color=shades[k])
        axis.set_title(label, fontsize=10)
        axis.set(xscale="log", ylim=(0, 0.75))
        axis.grid(True)
    for axis in axes.flat[len(HYBRID):]:
        axis.set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=3, label=f"Renal function {r:.0f} mL/min") for c, r in zip(shades, RENALS)]
    handles += [Line2D([], [], color=style.TEXT_LIGHT, ls="--", lw=2, label="Truth"),
                Line2D([], [], color=style.TEXT_LIGHT, lw=1.1, label="Learned, one line per data set")]
    figure.supxlabel("Amount in the body (mg)")
    figure.supylabel("Elimination rate constant (1/h)", x=-0.01)
    figure.tight_layout()
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5)
    save(figure, "learned_elimination")

    shown = [("learned_prior", "encoder"), ("learned_prior", "mode"), ("free_posteriors", "mode"),
             ("mechanistic", "mode"), ("learned_prior_long", "encoder"), ("learned_prior_long", "mode"),
             ("free_posteriors_long", "mode")]
    ways = {"encoder": "encoder", "mode": "conditional mode"}
    figure, axes = plt.subplots(2, 4, figsize=(17, 8.6), sharex=True, sharey=True)
    axes[1, 3].set_visible(False)
    for axis, (arm, way) in zip(axes.flat, shown):
        pairs = forecast_pairs(report, arm, way)
        axis.plot([-1, 9], [-1, 9], color=style.TEXT_MUTED, lw=1)
        axis.plot([np.clip(p[3], -1, 9) for p in pairs], [p[2] for p in pairs], "o", ms=5, alpha=0.75, color=style.TEAL)
        error = forecast_error(pairs)
        axis.set(title=f"{THEOPH[arm]}\n{ways[way]}, RMSE {number(error)} mg/L", xlim=(-1, 9), ylim=(-1, 9))
        axis.grid(True)
    figure.supxlabel("Predicted theophylline (mg/L); predictions beyond the axis are drawn at its edge")
    figure.supylabel("Observed theophylline (mg/L)", x=-0.01)
    figure.tight_layout()
    save(figure, "forecasts")

    figure, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
    first = report["theophylline"][0]
    for axis, arm in zip(axes.flat, THEOPH):
        found = first["arms"][arm].get("bands", {})
        if "percentiles" in found:
            low, middle, high = found["percentiles"]
            axis.fill_between(found["times"], low, high, color=style.TEAL, alpha=0.25,
                              label="Fitted population, 5th to 95th percentile")
            axis.plot(found["times"], middle, color=style.TEAL, lw=2, label="Fitted population, median")
        for k, s in enumerate(report["observations"]):
            held = int(s["id"]) in first["held_out"]
            axis.plot(s["times"], s["values"], "o", ms=4, color=style.ORANGE if held else style.TEXT_LIGHT, alpha=0.7)
        axis.set(title=THEOPH[arm], xlabel="Time after dose (h)", ylim=(-2, 14))
        axis.grid(True)
    figure.supylabel("Theophylline (mg/L)", x=-0.01)
    figure.tight_layout()
    handles, names = axes.flat[0].get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="o", color=c) for c in (style.TEXT_LIGHT, style.ORANGE)]
    figure.legend(handles, [*names, "Observed, training subjects", "Observed, held-out subjects"],
                  loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    save(figure, "fitted_populations")


def pictures(mode):
    captions = [("accuracy_against_cost", "Held-out score and error of the learned elimination rate against CPU time",
                 "Down and to the left is better."),
                ("learned_elimination", "The learned elimination rate against the truth, one panel for each arm", ""),
                ("forecasts", "Observed against predicted: the last three observations of each held-out subject", ""),
                ("fitted_populations", "The fitted population of the first split against the data",
                 "The bands are at the median dose; the subjects' doses differ.")]
    return "\n\n".join(f"![{alt}](assets/{asset_name(stem, 'png', mode)})" + (f"\n\n{more}" if more else "")
                       for stem, alt, more in captions)


def failures(report):
    lines = []
    for part, labels in (("hybrid", HYBRID), ("theophylline", THEOPH)):
        for row in report[part]:
            lines += [f"- {labels[a]}, {f"{row['weights']} weights, data set" if part == 'hybrid' else 'split'} {row['number']}: "
                      f"{' '.join(found['reason'].split())[-220:]}"
                      for a, found in row["arms"].items() if found["status"] != "ok"]
    return "\n".join(lines) or "No arm failed."


def tables(report, mode):
    plan = Path(__file__).resolve().parents[1] / "neural_inference/predeclared.json"
    margin = json.loads(plan.read_text())["rule"]["score_margin"] if mode == "full" else None
    return "\n\n".join([
        "### A known elimination, learned by a network",
        *(part for data in sizes(report).values()
          for part in (f"A network of {data[0]['weights']} weights, {len(data)} data sets:", hybrid_table(data),
                       *(["By the plan's gain rule, against the cheaper gradient route of joint Laplace:",
                          verdict_table(data, margin)] if mode == "full" else []))),
        "### Theophylline, by a latent neural ODE", theoph_table(report),
        "### Figures", pictures(mode), "### Arms that failed", failures(report)])


def smoke_page(report, frozen, inputs):
    return "\n\n".join([STAMP.format(mode="smoke"), "# Neural inference comparison: smoke run (issues #55 and #177)",
                        "Fits of a few steps each, to show that every arm and figure works. The numbers are no result.",
                        f"Computed at {describe(report)}.", tables(report, "smoke"),
                        "## Frozen modes (issue #177, track A)", frozen_mode.section(frozen, "smoke"),
                        "## What an encoder reads (issue #488)", parallax.section(inputs, "smoke")]) + "\n"


def full_block(report):
    return "\n\n".join([f"Computed at {describe(report)}.", tables(report, "full")])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "full"), help="one page alone; both by default")
    parser.add_argument("--only", choices=("comparison", "frozen-mode", "parallax"), help="draw one study's figures alone")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/neural_inference"
    if args.mode != "full":
        report = json.loads(report_path(layer / "reports", "neural_inference", "smoke").read_text())
        frozen, inputs = frozen_mode.load(layer, "smoke"), parallax.load(layer, "smoke")
        target, text = readme_path(layer, "smoke"), smoke_page(report, frozen, inputs)
        if args.check:
            if not target.exists() or target.read_text() != text:
                raise SystemExit(f"{target} is out of date; run render_neural_inference.py")
        else:
            if args.only in (None, "comparison"):
                figures(report, layer / "assets", "smoke")
            if args.only in (None, "frozen-mode") and frozen:
                frozen_mode.figure(frozen, layer / "assets", "smoke")
            if args.only in (None, "parallax") and inputs:
                parallax.figure(inputs, layer / "assets", "smoke")
            target.write_bytes(text.encode())
    source = report_path(layer / "reports", "neural_inference", "full")
    if args.mode != "smoke" and source.exists():
        report = json.loads(source.read_text())
        frozen, inputs = frozen_mode.load(layer, "full"), parallax.load(layer, "full")
        if not args.check and args.only in (None, "comparison"):
            figures(report, layer / "assets", "full")
        if not args.check and args.only in (None, "frozen-mode") and frozen:
            frozen_mode.figure(frozen, layer / "assets", "full")
        if not args.check and args.only in (None, "parallax") and inputs:
            parallax.figure(inputs, layer / "assets", "full")
        render(readme_path(layer, "full"),
               {"result": full_block(report), "frozen-mode": frozen_mode.section(frozen, "full"),
                "parallax": parallax.section(inputs, "full")}, args.check,
               "render_neural_inference.py")


if __name__ == "__main__":
    main()
