"""Figures of the issue #338 follow-up study, from `followups/reports/study[_smoke].json`.

    MPLBACKEND=Agg uv run python3 validation/scripts/plot_causal_er_followups.py . --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402


def save(fig, stem, assets, mode):
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(assets, stem, "png", mode), dpi=110)
    plt.close(fig)


def errors(reps, est, truth):
    out = []
    for r in reps:
        try:
            out.append(100.0 * (est(r) - truth(r)))
        except (KeyError, TypeError):
            continue
    return np.array(out)


def strip(ax, groups, title, ylabel="estimate − truth (pp)"):
    """One strip of replicate errors per group, with its mean as a bar."""
    for i, (label, values, colour) in enumerate(groups):
        if values.size == 0:
            continue
        jitter = (np.arange(values.size) - values.size / 2) * 0.6 / max(values.size, 1)
        ax.scatter(i + jitter, values, s=14, color=colour, alpha=0.7, zorder=3)
        ax.hlines(values.mean(), i - 0.35, i + 0.35, color=colour, linewidth=3, zorder=4)
    ax.axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], rotation=25, ha="right", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)


def discrete_arms(study, assets, mode):
    arms = study["arms"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    if "dynamic" in arms:
        reps = arms["dynamic"]
        groups = []
        for regime, colour in (("e2_hold", style.TEAL), ("e2_step", style.BLUE), ("dose_hold", style.PURPLE), ("dose_half", style.PINK)):
            groups.append((f"{regime}\nMANTRA", errors(reps, lambda r, g=regime: r["mantra"][g], lambda r, g=regime: r["truth"][g]), colour))
        groups.append(("e2_hold\nrule before draw", errors(reps, lambda r: r["mutant_rule_before_draw"]["e2_hold"], lambda r: r["truth"]["e2_hold"]), style.ORANGE))
        strip(axes[0], groups, "Dynamic regimes")
    if "competing" in arms:
        reps = arms["competing"]
        groups = [
            ("total effect e=2", errors(reps, lambda r: r["mantra"]["total_effect"]["2.0"], lambda r: r["truth"]["2.0"]["total_effect"]), style.TEAL),
            ("competing e=2", errors(reps, lambda r: r["mantra"]["competing"]["2.0"], lambda r: r["truth"]["2.0"]["competing"]), style.BLUE),
            ("CDE e=2", errors(reps, lambda r: r["mantra"]["cde"]["2.0"], lambda r: r["truth"]["2.0"]["cde"]), style.PURPLE),
            ("blind hazard\nas total effect", errors(reps, lambda r: r["mantra"]["blind"]["2.0"], lambda r: r["truth"]["2.0"]["total_effect"]), style.ORANGE),
        ]
        strip(axes[1], groups, "Competing event (cause-specific hazards)")
    if "censoring" in arms:
        reps = arms["censoring"]
        shifts = sorted({float(s) for r in reps for m in r["mechanisms"].values() for s in m.get("tipping", {})})
        for mechanism, colour, label in (("mar", style.TEAL, "MAR dropout"), ("mnar", style.ORANGE, "MNAR dropout")):
            means = []
            for s in shifts:
                e = errors(reps, lambda r, s=s: r["mechanisms"][mechanism]["tipping"][str(s)]["2.0"], lambda r: r["truth"]["2.0"])
                means.append(e.mean() if e.size else np.nan)
            axes[2].plot(shifts, means, marker="o", color=colour, label=f"{label}: weighted, by shift")
            un = errors(reps, lambda r: r["mechanisms"][mechanism]["unweighted"]["2.0"], lambda r: r["truth"]["2.0"])
            if un.size:
                axes[2].axhline(un.mean(), color=colour, linestyle="--", linewidth=1, label=f"{label}: unweighted")
        axes[2].axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
        axes[2].axvline(study["parameters"]["mnar_shift"], color=style.PINK, linewidth=1, linestyle=":", label="the MNAR process's own shift")
        axes[2].set_xlabel("declared log-odds shift of dropout before an event")
        axes[2].set_ylabel("mean bias at e = 2 (pp)")
        axes[2].set_title("Informative censoring: the tipping-point range", fontsize=10)
        axes[2].legend(fontsize=7)
    save(fig, "discrete_arms", assets, mode)


def doubly_robust(study, assets, mode):
    reps = study["arms"].get("doubly_robust")
    if not reps:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    arms = ["1.0", "1.5", "up", "down"]
    colours = [style.TEAL, style.BLUE, style.PURPLE, style.PINK, style.ORANGE, "#facc15"]
    methods = ["aipw_bin", "tmle_bin", "tmle_bin_misspecified", "aipw_shift", "tmle_shift", "tmle_shift_crossfit"]
    width = 0.13
    for j, (method, colour) in enumerate(zip(methods, colours)):
        means, sds = [], []
        for arm in arms:
            e = errors(reps, lambda r, m=method, a=arm: r["mantra"][m][a], lambda r, a=arm: r["truth"][a])
            means.append(e.mean() if e.size else np.nan)
            sds.append(e.std(ddof=1) / np.sqrt(e.size) if e.size > 1 else 0.0)
        axes[0].bar(np.arange(len(arms)) + (j - 2.5) * width, means, width, yerr=sds, color=colour, label=method, capsize=2)
    axes[0].axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
    axes[0].set_xticks(range(len(arms)))
    axes[0].set_xticklabels(["bin e=1", "bin e=1.5", "shift +0.3", "shift −0.3"])
    axes[0].set_ylabel("mean bias (pp), ± SE")
    axes[0].set_title("MANTRA's estimators against the regime truth", fontsize=10)
    axes[0].legend(fontsize=7)
    keys = [("plugin_misspecified", "plug-in, misspecified Q", style.ORANGE), ("aipw_misspecified", "AIPW, misspecified Q", style.BLUE),
            ("tmle_misspecified", "TMLE, misspecified Q", style.TEAL), ("tmle_correct", "TMLE, correct Q", style.PURPLE)]
    for j, (key, label, colour) in enumerate(keys):
        means = []
        for arm in arms:
            e = errors(reps, lambda r, k=key, a=arm: r["oracle"][k][a], lambda r, a=arm: r["truth"][a])
            means.append(e.mean() if e.size else np.nan)
        axes[1].bar(np.arange(len(arms)) + (j - 1.5) * 0.2, means, 0.2, color=colour, label=label)
    axes[1].axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
    axes[1].set_xticks(range(len(arms)))
    axes[1].set_xticklabels(["bin e=1", "bin e=1.5", "shift +0.3", "shift −0.3"])
    axes[1].set_ylabel("mean bias (pp)")
    axes[1].set_title("The independent sequential regressions: targeting against the plug-in", fontsize=10)
    axes[1].legend(fontsize=7)
    save(fig, "doubly_robust", assets, mode)


def joint(study, assets, mode):
    arm = study["arms"].get("joint")
    if not arm:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    weak = arm["weak"]
    levels = ["0.5", "1.0", "1.5", "2.0", "2.5"]
    x = [float(l) for l in levels]
    for key, label, colour, ls in (("joint", "joint route", style.TEAL, "-"), ("oracle_joint", "oracle on the same fit", style.BLUE, "--"),
                                   ("mutant_typical_subject", "typical-subject mutant", style.ORANGE, ":")):
        e = np.array([[100 * (r[key][l] - r["truth"][l]) for l in levels] for r in weak if key in r])
        if e.size:
            axes[0].plot(x, e.mean(axis=0), marker="o", color=colour, linestyle=ls, label=label)
    e = np.array([[100 * (r["two_step"]["1"]["acerc"][l] - r["truth"][l]) for l in levels] for r in weak if "acerc" in r["two_step"].get("1", {})])
    if e.size:
        axes[0].plot(x, e.mean(axis=0), marker="s", color=style.PINK, label="two-step plug-in (unit grid)")
    axes[0].axhline(0.0, color=style.TEXT_MUTED, linewidth=1)
    axes[0].set_xlabel("constant exposure e")
    axes[0].set_ylabel("mean bias (pp)")
    axes[0].set_title("Weak PK design: the joint route against the two-step plug-in", fontsize=10)
    axes[0].legend(fontsize=7)
    rich = arm["rich"]
    widths = ["1", "0.5", "0.25"]
    for level, colour in (("1.0", style.TEAL), ("2.0", style.ORANGE)):
        means = []
        for w in widths:
            e = errors(rich, lambda r, w=w: r["two_step"][w]["acerc"][level], lambda r: r["truth"][level])
            means.append(np.abs(e).mean() if e.size else np.nan)
        axes[1].plot([1.0, 0.5, 0.25], means, marker="o", color=colour, label=f"discrete-time estimate, e={float(level):g}")
        e = errors(rich, lambda r: r["joint"][level], lambda r: r["truth"][level])
        if e.size:
            axes[1].axhline(np.abs(e).mean(), color=colour, linestyle="--", linewidth=1, label=f"joint route, e={float(level):g}")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([1.0, 0.5, 0.25])
    axes[1].set_xticklabels(["1", "1/2", "1/4"])
    axes[1].invert_xaxis()
    axes[1].set_xlabel("grid width")
    axes[1].set_ylabel("mean |estimate − truth| (pp)")
    axes[1].set_title("Rich PK design: the discrete grid approaching the continuous-time estimate", fontsize=10)
    axes[1].legend(fontsize=7)
    save(fig, "joint", assets, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation/causal_er/followups"
    study = json.loads(evidence_tier.report_path(layer / "reports", "study", args.mode).read_text())
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    style.use()
    discrete_arms(study, assets, args.mode)
    doubly_robust(study, assets, args.mode)
    joint(study, assets, args.mode)


if __name__ == "__main__":
    main()
