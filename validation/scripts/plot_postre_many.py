#!/usr/bin/env python3
"""Figures of `validation/postre/many` (issue #318) from `reports/many.json` / `many_smoke.json`:

* `effects`: every estimated effect against its truth, one panel per effect-size estimator (the
  full model and FREM, on the bank and by model refits), every replicate a point;
* `error`: the root-mean-square error of every method's effects by the truth's size class, the
  selection methods read as "select, then estimate";
* `coverage`: the share of 95% intervals that hold the truth, by size class, with 95% Wilson
  intervals, for the methods that give an interval;
* `selection`: each selection method's pair true- and false-positive rates;
* `cost`: the median seconds of every method, on the bank and by model refits.

    python3 validation/scripts/plot_postre_many.py [ROOT] --mode smoke|full
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

ESTIMATORS = [("bank_ffem", "full model on the bank (FFEM)"), ("bank_frem", "FREM on the bank"),
              ("exact_ffem", "full model, refitted (FFEM)"), ("native_frem", "FREM, refitted")]
SELECTORS = [("draw_stepwise", "draw stepwise"), ("draw_scm_plus", "draw SCM+"),
             ("draw_cossac_like", "draw COSSAC-like"), ("draw_samba_like", "draw SAMBA-like"),
             ("draw_lasso", "draw LASSO"), ("draw_aalasso", "draw AALASSO (PsN rule)"),
             ("draw_aalasso_one_se", "draw AALASSO (one-SE)"),
             ("draw_projpred_cv", "draw projpred (CV Gaussian)"),
             ("draw_projpred_cv_best", "draw projpred (CV Gaussian, best size)")]
EXACT = [("exact_stepwise", "stepwise, every structure refitted")]
# Issue #365: the conventional sample-based searches, every structure fitted.
CONVENTIONAL = [("cossac", "COSSAC, Laplace refits"), ("samba", "SAMBA, Laplace refits"),
                ("covsamba", "covSAMBA, Laplace refits"), ("cossac_saem", "COSSAC, SAEM + importance sampling"),
                ("samba_saem", "SAMBA, SAEM + importance sampling"),
                ("covsamba_saem", "covSAMBA, SAEM + importance sampling")]
LABEL = dict(ESTIMATORS + SELECTORS + EXACT + CONVENTIONAL)


def conventional(study):
    """The conventional methods the report holds (a report recorded before issue #365 has none)."""
    present = {entry["method"] for entry in study["summary"]}
    return [m for m in CONVENTIONAL if m[0] in present]
# Whether a method fits on the bank (no model refit) or refits the model.
ON_BANK = {"bank_ffem", "bank_frem"} | {m for m, _ in SELECTORS}
CLASSES = [("zero", "no effect", style.TEXT_MUTED), ("small", "small effect", style.BLUE),
           ("large", "large effect", style.ORANGE)]


def wilson(successes, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def effects(study, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5), sharex=True, sharey=True)
    values = [t["effect"] for truth in study["truth"].values() for t in truth.values()]
    span = max(0.35, 1.25 * max(abs(v) for v in values))
    for ax, (method, label) in zip(axes.flat, ESTIMATORS):
        for kind, name, color in CLASSES:
            xs, ys = [], []
            for row in study["rows"]:
                truth = study["truth"][row["scenario"]]
                for pair, e in row["estimates"].get(method, {}).items():
                    if truth[pair]["class"] == kind:
                        xs.append(truth[pair]["effect"])
                        ys.append(e["estimate"])
            ax.scatter(xs, ys, s=14, color=color, alpha=0.55, linewidths=0, label=f"{name} ({len(xs)})")
        ax.plot([-span, span], [-span, span], color=style.TEXT_LIGHT, linewidth=0.8, label="estimate = truth")
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=11)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("true effect per covariate SD (log scale of the parameter)")
    for ax in axes[:, 0]:
        ax.set_ylabel("estimated effect")
    fig.suptitle("Estimated against true covariate effects, every replicate and pair", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summary_rows(study, methods):
    return [(e, LABEL[e["method"]]) for e in study["summary"] if e["method"] in dict(methods)]


def error(study, path):
    scenarios = list(study["scenarios"])
    methods = ESTIMATORS + [m for m in SELECTORS if m[0] not in ("draw_lasso", "draw_aalasso", "draw_aalasso_one_se",
                                                              "draw_projpred_cv", "draw_projpred_cv_best")] + EXACT
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios) + 2.6, 0.62 * len(methods) + 1.8),
                             sharey=True, squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for c, (kind, name, color) in enumerate(CLASSES):
            ys, xs = [], []
            for m, (method, _) in enumerate(methods):
                entry = next(e for e in study["summary"] if e["scenario"] == scenario and e["method"] == method)
                value = entry["by_class"][kind]["rmse"]
                if value is not None:
                    ys.append(m + (c - 1) * 0.26)
                    xs.append(value)
            ax.barh(ys, xs, height=0.24, color=color, zorder=3)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([label for _, label in methods], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE of the effect")
        ax.set_title(f"scenario `{scenario}`", fontsize=11)
        ax.grid(True, axis="x")
    axes[0][-1].legend(handles=[Patch(color=color, label=name) for _, name, color in CLASSES], fontsize=9,
                       loc="center left", bbox_to_anchor=(1.02, 0.5), title="true effect")
    fig.suptitle("Error of each method's effects (a selection method's unselected pair is an effect of zero)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def coverage(study, path):
    scenarios = list(study["scenarios"])
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios) + 2.6, 4.6), sharey=True,
                             squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for c, (kind, name, color) in enumerate(CLASSES):
            for m, (method, _) in enumerate(ESTIMATORS):
                entry = next(e for e in study["summary"] if e["scenario"] == scenario and e["method"] == method)
                cell = entry["by_class"][kind]
                if not cell["intervals"]:
                    continue
                p, low, high = wilson(round(cell["coverage"] * cell["intervals"]), cell["intervals"])
                ax.errorbar([m + (c - 1) * 0.22], [p], yerr=[[max(0.0, p - low)], [max(0.0, high - p)]], fmt="o", color=color,
                            markersize=5, capsize=3, label=name if m == 0 else None)
        ax.axhline(0.95, color=style.TEXT_LIGHT, linewidth=0.8, linestyle="--", label="nominal 95%")
        ax.set_xticks(range(len(ESTIMATORS)))
        ax.set_xticklabels([label.replace(" (FFEM)", "\n(FFEM)").replace(", refitted", ",\nrefitted")
                            for _, label in ESTIMATORS], fontsize=9)
        ax.set_ylim(0.0, 1.03)
        ax.set_title(f"scenario `{scenario}`", fontsize=11)
        ax.grid(True, axis="y")
    axes[0][0].set_ylabel("share of 95% intervals holding the truth")
    axes[0][-1].legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5), title="true effect")
    fig.suptitle("Coverage of each effect's 95% interval (bars: 95% Wilson intervals)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def selection(study, path):
    scenarios = list(study["scenarios"])
    selectors = SELECTORS + EXACT + conventional(study)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.5 * len(selectors) * max(1, len(scenarios)) / 1.5 + 2.4),
                             sharey=True)
    colors = [style.TEAL, style.PURPLE, style.PINK]
    for ax, (key, title) in zip(axes, [("tpr", "true pairs selected (TPR)"), ("fpr", "null pairs selected (FPR)")]):
        for s, scenario in enumerate(scenarios):
            ys, xs = [], []
            for m, (method, _) in enumerate(selectors):
                entry = next(e for e in study["summary"] if e["scenario"] == scenario and e["method"] == method)
                value = (entry.get("selection") or {}).get(key)
                if value is not None:
                    ys.append(m + (s - (len(scenarios) - 1) / 2) * 0.8 / len(scenarios))
                    xs.append(value)
            ax.barh(ys, xs, height=0.8 / len(scenarios) * 0.9, color=colors[s % len(colors)], zorder=3)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(selectors)))
        ax.set_yticklabels([label for _, label in selectors], fontsize=9)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel(title)
        ax.grid(True, axis="x")
    axes[0].invert_yaxis()
    axes[1].legend(handles=[Patch(color=colors[s % len(colors)], label=f"scenario `{scenario}`")
                            for s, scenario in enumerate(scenarios)],
                   fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.subplots_adjust(wspace=0.14)
    fig.suptitle("Pair selection by method (a failed run selects nothing and stays in the denominator)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cost(study, path):
    """Median seconds per replicate of every method, log scale: methods on the bank against
    methods that refit the model, with the base fit and the bank's build the bank methods need."""
    scenarios = list(study["scenarios"])
    stages = [("base_fit", "base model fit"), ("bank", "draw bank build")]
    methods = ESTIMATORS + SELECTORS + EXACT + conventional(study)
    order = ([m for m in methods if m[0] in ON_BANK] + [m for m in methods if m[0] not in ON_BANK])
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.6 * len(scenarios) + 2.8, 0.36 * (len(order) + 2) + 2.2),
                             sharey=True, squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        rows = [r for r in study["rows"] if r["scenario"] == scenario]
        # One row per stage or method in every panel, so the shared labels name the same bars; a
        # method with no completed replicate in a scenario leaves its row empty and says so.
        keys = stages + order
        values = []
        for y, (key, _) in enumerate(keys):
            seconds = sorted(r["seconds"][key] for r in rows if key in r["seconds"] and key not in r["failures"])
            if not seconds:
                values.append(None)
                continue
            values.append(seconds[len(seconds) // 2])
            color = (style.TEXT_MUTED if key in dict(stages) else style.TEAL if key in ON_BANK else style.ORANGE)
            ax.barh([y], [values[-1]], color=color, zorder=3)
        present = [v for v in values if v is not None]
        low = min(present) / 2.5
        for y, value in enumerate(values):
            if value is None:
                ax.text(low * 1.15, y, "no completed replicate", va="center", fontsize=8, color=style.TEXT_MUTED)
            else:
                text = f"{value:.0f} s" if value >= 10 else f"{value:.2g} s"
                ax.text(value * 1.12, y, text, va="center", fontsize=8, color=style.TEXT_LIGHT)
        ax.set_xscale("log")
        ax.set_xlim(low, max(present) * 6)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([label for _, label in keys], fontsize=9)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(True, axis="x")
        ax.set_xlabel("median seconds per replicate (log scale)")
        ax.set_title(f"scenario `{scenario}`", fontsize=11)
    axes[0][-1].legend(handles=[Patch(color=style.TEXT_MUTED, label="done once, before any method"),
                                Patch(color=style.TEAL, label="on the bank: no model refit"),
                                Patch(color=style.ORANGE, label="refits the model")],
                       fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Run time by method (one machine; a bank method also needs the base fit and the bank once)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root).resolve() / "validation/postre/many"
    study = json.loads(evidence_tier.report_path(layer / "reports", "many", args.mode).read_text())
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    style.use()
    for name, draw in [("effects", effects), ("error", error), ("coverage", coverage), ("selection", selection),
                       ("cost", cost)]:
        path = evidence_tier.asset_path(assets, name, "png", args.mode)
        draw(study, path)
        print("wrote", path.relative_to(Path(args.root).resolve()))


if __name__ == "__main__":
    main()
