#!/usr/bin/env python3
"""Figures of `validation/postre` (issue #318) from `reports/study.json` / `study_smoke.json`:

* `recovery`: per scenario and method, the pair true- and false-positive rates and the share of
  replicates whose selection is exactly the truth, with 95% Wilson intervals;
* `fidelity`: the absolute difference between `SurfaceRecycledLaplaceContinuous` and the exact
  `FrozenNuisanceLaplaceContinuous` at every refitted structure's start, by scenario (log scale);
* `effect`: the CL~WT coefficient of every refitted structure that carries it, recycled (the
  projection's start), after the frozen-nuisance fit and after the full refit, against the truth;
* `cost`: the median seconds of each stage and method.

    python3 validation/scripts/plot_postre.py [ROOT] --mode smoke|full
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

METHODS = [
    ("postre_G", "PostRe arm G"),
    ("postre_Gs", "PostRe arm G, scaled"),
    ("postre_H", "PostRe arm H"),
    ("scm", "stepwise, direct fits"),
    ("ebe_regression", "EBE regression"),
    ("ooka", "Ooka et al."),
    ("score_screen", "score screen"),
]
COLORS = [style.ORANGE, "#fdba74", style.TEAL, style.PURPLE, style.BLUE, style.PINK, style.TEXT_MUTED]
# Issue #365: the conventional searches, where the report holds them: squares under Laplace
# refits, triangles under SAEM fits scored by importance sampling.
CONVENTIONAL = [("cossac", "COSSAC, Laplace refits", style.ORANGE, "s"),
                ("samba", "SAMBA, Laplace refits", style.TEAL, "s"),
                ("covsamba", "covSAMBA, Laplace refits", style.PURPLE, "s"),
                ("cossac_saem", "COSSAC, SAEM + IS", style.ORANGE, "^"),
                ("samba_saem", "SAMBA, SAEM + IS", style.TEAL, "^"),
                ("covsamba_saem", "covSAMBA, SAEM + IS", style.PURPLE, "^")]


def methods_of(study):
    """(method, label, colour, marker) of every method the report holds."""
    held = {m for row in study["rows"] for m in list(row["methods"]) + list(row["failures"])}
    return ([(m, label, COLORS[k], "o") for k, (m, label) in enumerate(METHODS)]
            + [entry for entry in CONVENTIONAL if entry[0] in held])


TRUTH = {"wt_power_025": 0.25, "wt_power_075": 0.75, "wt_power_075_sparse": 0.75}


def wilson(successes, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def recovery(study, path):
    pairs = len(study["pairs"])
    scenarios = sorted({row["scenario"] for row in study["rows"]})
    measures = [("TPR (pair)", "tpr"), ("FPR (pair)", "fpr"), ("exactly the truth", "exact")]
    methods = methods_of(study)
    spread = 0.11 if len(methods) <= len(METHODS) else 0.8 / len(methods)
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.55 * len(scenarios) * len(methods) / 3 + 2.2), sharey=True)
    for ax, (title, key) in zip(axes, measures):
        for m, (method, label, color, marker) in enumerate(methods):
            ys, xs, lo, hi = [], [], [], []
            for k, scenario in enumerate(scenarios):
                rows = [r for r in study["rows"] if r["scenario"] == scenario]
                truth = set(TRUTH_PAIRS.get(scenario, []))
                selections = [r["methods"].get(method) for r in rows]
                if key == "tpr":
                    if not truth:
                        continue
                    n = len(truth) * len(selections)
                    hits = sum(len(truth & set(s or [])) for s in selections)
                elif key == "fpr":
                    n = (pairs - len(truth)) * len(selections)
                    hits = sum(len(set(s or []) - truth) for s in selections)
                else:
                    n = len(selections)
                    hits = sum(1 for s in selections if s is not None and set(s) == truth)
                p, a, b = wilson(hits, n)
                ys.append(k + (m - (len(methods) - 1) / 2) * spread)
                xs.append(p)
                lo.append(p - a)
                hi.append(b - p)
            ax.errorbar(xs, ys, xerr=[lo, hi], fmt=marker, ms=4, capsize=2, color=color,
                        label=label if key == "fpr" else None)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(True, axis="x")
        ax.set_yticks(range(len(scenarios)), [f"{s}" for s in scenarios], fontsize=9)
    axes[0].set_xlabel("rate (95% Wilson interval)", fontsize=9)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fidelity(study, path):
    scenarios = sorted({row["scenario"] for row in study["rows"]})
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(scenarios) + 2.2))
    rng = np.random.default_rng(0)
    for k, scenario in enumerate(scenarios):
        errors = [abs(f["recycled"] - f["frozen"]) for r in study["rows"] if r["scenario"] == scenario
                  for f in r.get("fidelity", []) if f["recycled"] is not None and f["frozen"] is not None]
        if errors:
            ax.scatter(np.maximum(errors, 1e-12), k + rng.uniform(-0.2, 0.2, len(errors)), s=6,
                       alpha=0.5, color=style.TEAL)
    ax.set_xscale("log")
    limits = json.loads((Path(path).parents[1] / "protocol.json").read_text())["fidelity_limits"]
    ax.axvline(limits["candidate_delta_abs_error_nats_median"], color=style.ORANGE, ls="--", lw=0.9,
               label=f"{limits['candidate_delta_abs_error_nats_median']:g} nats (preregistered median limit)")
    ax.axvline(limits["candidate_delta_abs_error_nats_p95"], color=style.ORANGE, ls=":", lw=0.9,
               label=f"{limits['candidate_delta_abs_error_nats_p95']:g} nats (preregistered 95th-percentile limit)")
    ax.set_yticks(range(len(scenarios)), scenarios, fontsize=9)
    ax.set_xlabel("|recycled - exact frozen-nuisance| at each refitted structure's start (nats)", fontsize=9)
    ax.set_ylim(-0.6, len(scenarios) - 0.4)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    ax.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def effect(study, path):
    scenarios = [s for s in sorted({row["scenario"] for row in study["rows"]}) if s in TRUTH] or \
        sorted({row["scenario"] for row in study["rows"]})
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(scenarios) + 2.6))
    stages = [("recycled", "recycled (projection start)", style.ORANGE),
              ("frozen_fit", "frozen-nuisance fit", style.PURPLE),
              ("refit", "full LaplaceContinuous refit", style.TEAL)]
    roles = [("selected", "o", "the selected structure"), ("full_reference", "x", "the full reference structure")]
    for k, scenario in enumerate(scenarios):
        for role, marker, role_label in roles:
            entries = [e for r in study["rows"] if r["scenario"] == scenario for e in r.get("wt_effect", [])
                       if role in e["roles"] and (role == "full_reference" or "full_reference" not in e["roles"])]
            for j, (key, label, color) in enumerate(stages):
                values = [e[key] for e in entries if e[key] is not None]
                ax.scatter(values, np.full(len(values), k + (j - 1) * 0.22), s=16, alpha=0.7, color=color,
                           marker=marker)
        if scenario in TRUTH:
            ax.plot([TRUTH[scenario]] * 2, [k - 0.4, k + 0.4], color=style.TEXT_LIGHT, lw=1.2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="s", color=color, label=label) for _, label, color in stages]
    handles += [Line2D([], [], ls="", marker=marker, color=style.TEXT_MUTED, label=role_label)
                for _, marker, role_label in roles]
    handles.append(Line2D([], [], color=style.TEXT_LIGHT, label="truth"))
    ax.legend(handles=handles, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
              frameon=False)
    ax.set_ylim(-0.6, len(scenarios) - 0.4)
    ax.set_yticks(range(len(scenarios)), scenarios, fontsize=9)
    ax.set_xlabel("CL~WT coefficient (log chart, per unit of ln(WT/70))", fontsize=9)
    ax.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cost(study, path):
    stages = [("base_fit", "base fit"), ("bank", "bank"), ("select_G", "select, arm G"),
              ("select_Gs", "select, arm G scaled"), ("select_H", "select, arm H"),
              ("refit_G", "refits"), ("scm", "stepwise, direct fits"), ("ooka", "Ooka et al.")]
    labels, medians, highs = [], [], []
    for key, label in stages:
        values = [r["seconds"][key] for r in study["rows"] if key in r.get("seconds", {})]
        if values:
            labels.append(label)
            medians.append(float(np.median(values)))
            highs.append(float(np.max(values)))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.4))
    ys = np.arange(len(labels))
    ax.barh(ys, medians, color=style.TEAL, label="median")
    ax.scatter(highs, ys, color=style.ORANGE, s=14, zorder=3, label="max")
    ax.set_yticks(ys, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("seconds per replicate (wall time on this machine)", fontsize=9)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


TRUTH_PAIRS = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "postre"
    study = json.loads(evidence_tier.report_path(layer / "reports", "study", args.mode).read_text())
    TRUTH_PAIRS.update(study.get("truth", {}))
    assets = layer / "assets"
    assets.mkdir(exist_ok=True)
    style.use()
    recovery(study, evidence_tier.asset_path(assets, "recovery", "png", args.mode))
    fidelity(study, evidence_tier.asset_path(assets, "fidelity", "png", args.mode))
    effect(study, evidence_tier.asset_path(assets, "effect", "png", args.mode))
    if args.mode == "full":
        cost(study, evidence_tier.asset_path(assets, "cost", "png", args.mode))


if __name__ == "__main__":
    main()
