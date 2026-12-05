#!/usr/bin/env python3
"""Draw the figures of `validation/sindy_effect_functions/` from the study's reports (issue
#227): recovery on analytic functions, the base cell's learned functions, the held-out
comparison by cell, the bioavailability curve and, where its on-demand report exists, the
propofol example's clearance curves.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402
from sindy_effect_gates import (  # noqa: E402
    best_conventional, engine_rows, held_out_difference, median)

ARMS = [("lasso", None, "LASSO, teacher's uncertainty", style.TEAL),
        ("stlsq", None, "thresholding, teacher's uncertainty", style.ORANGE),
        ("lasso", "one_se", "LASSO, one-SE rule", style.PURPLE),
        ("stlsq", "one_se", "thresholding, one-SE rule", style.PINK)]


def recovery(engine, path):
    """Share of replicates whose selected class support is the truth's, by teacher noise."""
    fixtures = [name for name, f in engine["fixtures"].items() if f["terms"] is not None]
    noises = [n for n in engine["noise"] if n > 0]
    fig, axes = plt.subplots(1, len(noises), figsize=(5.2 * len(noises), 0.42 * len(fixtures) + 1.8),
                             sharey=True, squeeze=False)
    height = 0.8 / len(ARMS)
    for ax, noise in zip(axes[0], noises):
        for a, (solver, rule, label, colour) in enumerate(ARMS):
            shares = []
            for name in fixtures:
                kind = engine["fixtures"][name]["kind"]
                rows = [s for r, s in engine_rows(engine, kinds=(kind,), noisy=True, solver=solver,
                                                  rule=rule)
                        if r["fixture"] == name and r["noise"] == noise]
                flags = [s["class_support_recovered"] if s else False for s in rows]
                shares.append(np.mean(flags) if flags else np.nan)
            ax.barh(np.arange(len(fixtures)) + (a - 1.5) * height, shares, height, color=colour,
                    label=label)
        ax.set_title(f"teacher noise {noise} on the chart")
        ax.set_xlim(0, 1)
        ax.set_xlabel("class support recovered (share of replicates)")
        ax.grid(axis="x")
    axes[0][0].set_yticks(np.arange(len(fixtures)), fixtures)
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12 if len(noises) == 1 else 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def functions(population, path):
    """The base cell's first replicate along each input, the other at its reference."""
    row = next((r for r in population["cells"]["base"]["rows"] if "curves" in r), None)
    if row is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    labels = {"WT": "body weight (kg)", "CRCL": "creatinine clearance (mL/min)"}
    terms = None
    for ax, (name, curve) in zip(axes, row["curves"].items()):
        ax.plot(curve["grid"], curve["truth"], color=style.TEXT_LIGHT, lw=2, label="truth")
        ax.plot(curve["grid"], curve["teacher"], color=style.ORANGE, lw=1.5, ls="--",
                label="teacher (spline) fitted on every subject")
        if curve["proposal"] is not None:
            ax.plot(curve["grid"], curve["proposal"], color=style.TEAL, lw=1.8,
                    label="refitted proposal")
            terms = curve["terms"]
        ax.set_xlabel(labels[name])
        ax.grid(True)
    axes[0].set_ylabel("log clearance effect")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("proposal: " + (", ".join(terms) if terms else "constant"), fontsize=9,
                 color=style.TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def held_out(population, path):
    """Per cell: the proposal's held-out score less each comparator's (median, interquartile)."""
    cells = [(name, cell) for name, cell in population["cells"].items()
             if cell["cell"]["truth"] != "null"]
    comparators = [("true_form", "true form", style.TEXT_LIGHT),
                   ("best_conventional", "best conventional form", style.PURPLE),
                   ("teacher", "teacher", style.ORANGE)]
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(cells) + 1.8))
    for c, (key, label, colour) in enumerate(comparators):
        for k, (name, cell) in enumerate(cells):
            entry = best_conventional(cell) if key == "best_conventional" else key
            values = [held_out_difference(r, entry) for r in cell["rows"]] if entry else []
            values = [v for v in values if v is not None]
            if not values:
                continue
            y = k + (c - 1) * 0.22
            low, high = np.percentile(values, [25, 75])
            ax.plot([low, high], [y, y], color=colour, lw=1.5)
            ax.plot(median(values), y, "o", color=colour, ms=5, label=label if k == 0 else None)
    ax.axvline(0.0, color=style.TEXT_MUTED, lw=0.8)
    ax.axvline(0.02, color=style.PINK, lw=0.8, ls=":", label="preregistered margin (0.02)")
    ax.set_yticks(range(len(cells)), [name for name, _ in cells])
    ax.invert_yaxis()
    # The network cells lie orders of magnitude from the rest: linear within the margin's scale.
    ax.set_xscale("symlog", linthresh=0.05, linscale=1.5)
    ax.set_xticks([-10, -1, -0.1, -0.02, 0, 0.02, 0.1, 1],
                  ["-10", "-1", "-0.1", "-0.02", "0", "0.02", "0.1", "1"])
    ax.set_xlabel("held-out score, proposal less comparator (nats per subject)\n"
                  "median and interquartile range; axis linear within 0.05, logarithmic beyond")
    ax.grid(axis="x")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dosing(report, path):
    row = next((r for r in report["rows"] if r["truth"] == "falling" and "curve" in r), None)
    if row is None:
        return False
    curve = row["curve"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    c = np.array(curve["cpre"])
    ax.plot(c, np.exp(curve["truth"]), color=style.TEXT_LIGHT, lw=2, label="truth")
    ax.plot(c, np.exp(curve["teacher"]), ".", color=style.ORANGE, ms=3,
            label="teacher at each dose (cross-fitted)")
    if curve["proposal"] is not None:
        ax.plot(c, np.exp(curve["proposal"]), color=style.TEAL, lw=1.8,
                label="refitted proposal: " + ", ".join(curve["terms"] or ["constant"]))
    ax.set_xlabel("concentration before the dose (mg/L)")
    ax.set_ylabel("bioavailability")
    ax.grid(True)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


PROPOFOL_REFERENCE = {"WT": 70.0, "AGE": 35.0}


def propofol_log_multiplier(entry, wt, age):
    """An entry's clearance multiplier on the log scale, relative to its own value at the
    reference weight and age: the report's own expression text at its own estimates."""
    names = {"exp": math.exp, "log": math.log, "abs": abs, "covariate": lambda x: x,
             **entry["parameters"]}
    text = entry["expression"].replace("^", "**")
    value = lambda w, a: eval(text, {"__builtins__": {}}, {**names, "WT": w, "AGE": a})  # noqa: E731,S307
    return math.log(value(wt, age) / value(PROPOFOL_REFERENCE["WT"], PROPOFOL_REFERENCE["AGE"]))


def propofol(report, path):
    curves = report.get("teacher", {}).get("curves")
    if report.get("status") != "completed" or not curves:
        return False
    def best(arms):
        scored = [e for e in report["entries"] if e["kind"] == "proposal" and e.get("arm") in arms
                  and e["held_out_score"] is not None]
        return min(scored, key=lambda e: e["held_out_score"], default=None)

    named = lambda name: next((e for e in report["entries"] if e["name"] == name), None)  # noqa: E731
    drawn = [(e, label, colour, dash) for e, label, colour, dash in [
        (best({"standard"}), "proposal, standard library", style.TEAL, "-"),
        (best({"maturation", "maturation_estimated"}), "proposal, library with a maturation term",
         style.BLUE, "-"),
        (named("allometric_maturation"), "allometric power times a maturation", style.PURPLE, "--"),
        (named("paper_eq10_form"), "paper's Eq. 10 form", style.PINK, ":")]
        if e is not None and e["expression"] and e["status"] != "failed"]
    bands = curves.get("bands")
    fig, axes = plt.subplots(1, 3 if bands else 2, figsize=(14.0 if bands else 9.6, 4.1), sharey=True)
    panels = [("WT", "body weight (kg)", lambda x: (x, PROPOFOL_REFERENCE["AGE"])),
              ("AGE", "age (y)", lambda x: (PROPOFOL_REFERENCE["WT"], x))]
    for ax, (name, label, point) in zip(axes, panels):
        grid = np.array(curves[name]["grid"])
        fine = np.geomspace(grid[0], grid[-1], 200)
        for entry, text, colour, dash in drawn:
            ax.plot(fine, [math.exp(propofol_log_multiplier(entry, *point(x))) for x in fine],
                    dash, color=colour, lw=1.8, label=text)
        ax.plot(grid, np.exp(curves[name]["teacher"]), "o", color=style.ORANGE, ms=5,
                label="spline teacher at its design points", zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel(f"{label}, the other input at its reference")
        ax.grid(True)
    if bands:
        ax, places = axes[2], np.arange(len(bands["band"]))
        for entry, text, colour, dash in drawn:
            ax.plot(places, [math.exp(propofol_log_multiplier(entry, w, a)) for w, a in bands["points"]],
                    dash, color=colour, lw=1.4, marker="s", ms=4)
        ax.plot(places, np.exp(bands["teacher"]), "o", color=style.ORANGE, ms=6, zorder=5)
        ax.set_xticks(places)
        ax.set_xticklabels([f"{name}\n{w:.0f} kg, {a:.2g} y" for name, (w, a) in
                            zip(bands["band"], bands["points"])], fontsize=7)
        ax.set_xlabel("at each age band's median weight and age")
        ax.grid(True)
    axes[0].set_ylabel("clearance relative to 70 kg, 35 y")
    axes[0].set_yscale("log")
    axes[1].legend(fontsize=8, title="each refitted; best held-out score of its arm", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "sindy_effect_functions"
    read = lambda name: json.loads(report_path(layer / "reports", name, args.mode).read_text())  # noqa: E731
    asset = lambda stem: asset_path(layer / "assets", stem, "png", args.mode)  # noqa: E731
    (layer / "assets").mkdir(exist_ok=True)
    style.use()
    recovery(read("engine"), asset("recovery"))
    population = read("population")
    functions(population, asset("functions"))
    held_out(population, asset("held_out"))
    dosing(read("dosing"), asset("dosing"))
    if args.mode == "full" and report_path(layer / "reports", "propofol", args.mode).exists():
        propofol(read("propofol"), asset("propofol"))


if __name__ == "__main__":
    main()
