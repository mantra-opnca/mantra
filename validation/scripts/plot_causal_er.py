"""Figures of the causal exposure-response study (issue #281), from `reports/study[_smoke].json`.

    MPLBACKEND=Agg uv run python3 validation/scripts/plot_causal_er.py . --mode smoke|full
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

METHODS = [
    "Logistic (Early)", "Logistic (SS)", "Logistic (TAE)",
    "Survival (Early)", "Survival (SS)", "Survival (TAE)",
    "TV Survival", "Adj. TV Survival", "MANTRA g-formula",
]
SCENARIO_TITLE = {"dose": "Dose-mediated confounding", "pk": "PK-mediated confounding"}


def save(fig, stem, assets, mode):
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(assets, stem, "png", mode), dpi=110)
    plt.close(fig)


def method_curve(replicate, method):
    if method == "MANTRA g-formula":
        source = replicate.get("mantra")
    else:
        source = replicate.get("comparators", {}).get(method)
    return None if source is None else [source[str(level)] if str(level) in source else source[level] for level in LEVELS]


def characteristics(study, assets, mode):
    panels = [("concentration", "Concentration at interval start"), ("exposure", "Interval exposure"),
              ("at_risk", "Fraction at risk"), ("biomarker", "Biomarker"),
              ("clearance", "Clearance"), ("interruption", "Dose interruption rate")]
    for scenario, data in study["scenarios"].items():
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
        for ax, (key, title) in zip(axes.flat, panels):
            for colour, (dose, series) in zip(style.SERIES, sorted(data["characteristics"].items(), key=lambda kv: float(kv[0]))):
                x = np.arange(1, len(series[key]) + 1)
                values = series[key]
                if isinstance(values[0], list):
                    mean = [v[0] for v in values]
                    ax.fill_between(x, [v[1] for v in values], [v[2] for v in values], step="post", color=colour, alpha=0.18)
                    ax.step(x, mean, where="post", color=colour, label=f"dose {float(dose):g}")
                else:
                    ax.step(x, values, where="post", color=colour, label=f"dose {float(dose):g}")
            ax.set_title(title)
            ax.set_xlabel("interval")
            ax.grid(True)
        axes.flat[0].legend()
        fig.suptitle(f"{SCENARIO_TITLE[scenario]}: the simulated natural course (mean and 95% range, at risk)")
        save(fig, f"characteristics_{scenario}", assets, mode)


def er_curves(study, assets, mode):
    for scenario, data in study["scenarios"].items():
        reps = [r for r in data["replicates"] if r.get("failure") is None and "comparators" in r]
        truth = np.array([[r["truth"][str(level)] for level in LEVELS] for r in reps]) * 100
        fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
        for ax, method in zip(axes.flat, METHODS):
            values = np.array([method_curve(r, method) for r in reps]) * 100
            colour = style.TEAL if method == "MANTRA g-formula" else style.ORANGE
            ax.fill_between(LEVELS, np.percentile(values, 2.5, axis=0), np.percentile(values, 97.5, axis=0), color=colour, alpha=0.25)
            ax.plot(LEVELS, values.mean(axis=0), color=colour, lw=2)
            ax.fill_between(LEVELS, np.percentile(truth, 2.5, axis=0), np.percentile(truth, 97.5, axis=0), color=style.TEXT_MUTED, alpha=0.15)
            ax.plot(LEVELS, truth.mean(axis=0), color=style.TEXT_LIGHT, ls="--", lw=1.5)
            ax.set_title(method)
            ax.set_ylim(0, 100)
            ax.grid(True)
        for ax in axes[-1]:
            ax.set_xlabel("constant exposure e")
        for ax in axes[:, 0]:
            ax.set_ylabel("risk by the horizon (%)")
        fig.suptitle(f"{SCENARIO_TITLE[scenario]}: estimated curves over {len(reps)} replicates "
                     "(mean, 95% band) against the interventional truth (dashed)")
        save(fig, f"er_curves_{scenario}", assets, mode)


def cumulative_risk(study, assets, mode):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (scenario, data) in zip(axes, study["scenarios"].items()):
        reps = [r for r in data["replicates"] if r.get("failure") is None]
        for colour, level in zip(style.SERIES, LEVELS):
            truth = np.mean([r["truth_curve"][str(level)] for r in reps], axis=0) * 100
            estimate = np.array([r["mantra_curve"][str(level)] for r in reps]) * 100
            x = np.arange(1, truth.size + 1)
            ax.fill_between(x, np.percentile(estimate, 2.5, axis=0), np.percentile(estimate, 97.5, axis=0), color=colour, alpha=0.15)
            ax.plot(x, estimate.mean(axis=0), color=colour, lw=2, label=f"e = {level:g}")
            ax.plot(x, truth, color=colour, ls="--", lw=1)
        ax.set_title(SCENARIO_TITLE[scenario])
        ax.set_xlabel("interval")
        ax.set_ylabel("cumulative risk (%)")
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.suptitle("Cumulative risk by interval under each constant exposure: MANTRA (solid, 95% band "
                 "over replicates) and truth (dashed)")
    save(fig, "cumulative_risk", assets, mode)


def positivity(study, assets, mode):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (scenario, data) in zip(axes, study["scenarios"].items()):
        boxes = data["positivity_boxes"]
        for i, tertiles in enumerate(boxes):
            for k, (q025, q25, q50, q75, q975) in enumerate(tertiles):
                y = i + 1 + (k - 1) * 0.25
                colour = style.SERIES[k]
                ax.plot([q025, q975], [y, y], color=colour, lw=1)
                ax.add_patch(plt.Rectangle((q25, y - 0.09), q75 - q25, 0.18, fill=False, ec=colour, lw=1.4))
                ax.plot([q50, q50], [y - 0.09, y + 0.09], color=colour, lw=2)
        for edge in (min(LEVELS), max(LEVELS)):
            ax.axvline(edge, color=style.PINK, ls="--", lw=1)
        ax.set_yticks(range(1, len(boxes) + 1))
        ax.set_ylabel("interval")
        ax.set_xlabel("exposure E (a.u.)")
        ax.invert_yaxis()
        ax.set_title(SCENARIO_TITLE[scenario])
        ax.grid(True, axis="x")
    handles = [plt.Line2D([], [], color=style.SERIES[k], lw=2, label=f"biomarker tertile {k + 1}") for k in range(3)]
    axes[0].legend(handles=handles, fontsize=8, loc="lower right")
    fig.suptitle("Observed exposure by interval within biomarker tertiles (reference natural course); "
                 "dashed: the intervention range")
    save(fig, "positivity", assets, mode)


def accuracy(study, tables, assets, mode):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for row, (scenario, rows) in enumerate(tables.items()):
        for col, quantity in enumerate(("ATE", "R(e=1)", "R(e=2)")):
            ax = axes[row, col]
            names = [r["method"] for r in rows]
            bias = [r[quantity]["bias"] for r in rows]
            rmse = [r[quantity]["rmse"] for r in rows]
            y = np.arange(len(names))
            ax.barh(y - 0.2, rmse, height=0.4, color=style.BLUE, label="RMSE")
            ax.barh(y + 0.2, bias, height=0.4, color=[style.TEAL if n == "MANTRA g-formula" else style.ORANGE for n in names], label="bias")
            ax.axvline(0, color=style.TEXT_MUTED, lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(names if col == 0 else [""] * len(names), fontsize=8)
            ax.set_title(f"{SCENARIO_TITLE[scenario]}: {quantity} (pp)", fontsize=9)
            ax.grid(True, axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=style.BLUE, label="RMSE"),
               plt.Rectangle((0, 0), 1, 1, color=style.ORANGE, label="bias"),
               plt.Rectangle((0, 0), 1, 1, color=style.TEAL, label="bias, MANTRA")]
    axes[0, 0].legend(handles=handles, fontsize=8, loc="lower left")
    fig.suptitle("Bias and RMSE against each replicate's interventional truth (percentage points)")
    save(fig, "accuracy", assets, mode)


def agreement(study, assets, mode):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for scenario, data in study["scenarios"].items():
        reps = [r for r in data["replicates"] if r.get("failure") is None and "oracle" in r]
        marker = "o" if scenario == "dose" else "s"
        for level, colour in zip(EVALUATION, (style.TEAL, style.PURPLE)):
            m = np.array([r["mantra"][str(level)] for r in reps]) * 100
            o = np.array([r["oracle"][str(level)] for r in reps]) * 100
            g = np.array([r["oracle_gnls"][str(level)] for r in reps]) * 100
            t = np.array([r["truth"][str(level)] for r in reps]) * 100
            f = np.array([r["mutant_frozen_mediator"][str(level)] for r in reps]) * 100
            axes[0].scatter(o, m, s=10, marker=marker, color=colour, alpha=0.6, label=f"{scenario}, e = {level:g}")
            axes[1].scatter(g, m, s=10, marker=marker, color=colour, alpha=0.6)
            axes[2].scatter(t, f, s=10, marker=marker, color=style.PINK, alpha=0.5)
            axes[2].scatter(t, m, s=10, marker=marker, color=colour, alpha=0.5)
    titles = ("MANTRA vs the independent g-formula (ML)",
              "MANTRA vs the paper's gnls transition",
              "Truth vs MANTRA and the frozen mutant (pink)")
    xlabels = ("independent g-formula risk (%)", "gnls g-formula risk (%)", "interventional truth (%)")
    for ax, title, xlabel in zip(axes, titles, xlabels):
        ax.set_xlabel(xlabel)
        ax.plot([0, 100], [0, 100], color=style.TEXT_MUTED, ls="--", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(True)
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("MANTRA risk (%)")
    fig.suptitle("Agreement on the same imputed exposures, risk by the horizon")
    save(fig, "agreement", assets, mode)


def extras(study, assets, mode):
    ex = study["extras"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    ladder = ex["positivity_ladder"]
    gammas = [step["gamma_b"] for step in ladder]
    for colour, level in zip(style.SERIES, LEVELS):
        supported = []
        for step in ladder:
            counts = [r for r in step["replicates"] if r.get("failure") is None]
            fractions = [
                sum(v in ("supported", "sparse") for v in r["positivity_intervals"][str(level)]) / len(r["positivity_intervals"][str(level)])
                for r in counts
            ]
            supported.append(np.mean(fractions))
        axes[0].plot(gammas, supported, marker="o", color=colour, label=f"e = {level:g}")
    axes[0].set_xlabel("biomarker effect on interruption, gamma_B")
    axes[0].set_ylabel("fraction of intervals with support")
    axes[0].set_title("Positivity stress: supported or sparse intervals", fontsize=9)
    axes[0].legend(fontsize=7)
    for colour, level in zip((style.TEAL, style.PURPLE), EVALUATION):
        bias = [np.mean([100 * (r["mantra"][str(level)] - r["truth"][str(level)]) for r in step["replicates"] if r.get("failure") is None]) for step in ladder]
        axes[1].plot(gammas, bias, marker="o", color=colour, label=f"e = {level:g}")
    axes[1].axhline(0, color=style.TEXT_MUTED, lw=0.8)
    axes[1].set_xlabel("gamma_B")
    axes[1].set_ylabel("mean bias of MANTRA (pp)")
    axes[1].set_title("Positivity stress: bias along the ladder", fontsize=9)
    axes[1].legend(fontsize=7)
    sets = [("main (dose)", study["scenarios"]["dose"]["replicates"]), ("sparse PK", ex["sparse_pk"]),
            ("missing + censored", ex["missing_and_censored"]), ("no confounding", ex["no_confounding"])]
    labels, rms = [], []
    for name, reps in sets:
        ok = [r for r in reps if r.get("failure") is None]
        labels.append(name)
        rms.append(100 * np.mean([r["exposure_relative_error"]["rms"] for r in ok]))
    axes[2].bar(labels, rms, color=style.BLUE)
    axes[2].set_ylabel("RMS relative error of imputed exposure (%)")
    axes[2].set_title("Exposure imputation error by fixture", fontsize=9)
    axes[2].tick_params(axis="x", labelsize=8, rotation=15)
    for ax in axes:
        ax.grid(True)
    save(fig, "extras", assets, mode)


def grid_sensitivity(study, assets, mode):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for colour, (scenario, data) in zip((style.TEAL, style.ORANGE), study["scenarios"].items()):
        shifts = np.array([[s for _, s in r["grid_shift"]] for r in data["replicates"] if r.get("failure") is None]) * 100
        ax.fill_between(LEVELS, np.percentile(shifts, 2.5, axis=0), np.percentile(shifts, 97.5, axis=0), color=colour, alpha=0.2)
        ax.plot(LEVELS, shifts.mean(axis=0), color=colour, marker="o", label=SCENARIO_TITLE[scenario])
    ax.axhline(0, color=style.TEXT_MUTED, lw=0.8)
    ax.set_xlabel("constant exposure e")
    ax.set_ylabel("two-unit grid minus unit grid (pp)")
    ax.set_title("Discretization sensitivity of the curve at the horizon")
    ax.grid(True)
    ax.legend(fontsize=8)
    save(fig, "grid_sensitivity", assets, mode)


def optional(layer, name):
    path = layer / "reports" / f"{name}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def gates(report, assets, mode):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    g1 = report["gate1"]["fixtures"]
    names = list(g1)
    metrics = ["expected_information", "observed_hessian", "euclidean"]
    width = 0.25
    for k, metric in enumerate(metrics):
        failed = [g1[n][metric]["failed"] / max(g1[n][metric]["fits"], 1) for n in names]
        axes[0].bar(np.arange(len(names)) + (k - 1) * width, failed, width, color=style.SERIES[k], label=metric.replace("_", " "))
        for x, n in enumerate(names):
            it = g1[n][metric]["median_iterations"]
            if it is not None:
                axes[0].text(x + (k - 1) * width, failed[x] + 0.02, f"{it:g}", ha="center", fontsize=7, color=style.TEXT_MUTED)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels([n.replace("_", " ") for n in names], fontsize=8)
    axes[0].set_ylabel("fraction of analyses failed")
    axes[0].set_xlabel("numbers: median iterations")
    axes[0].set_title("Gate 1: nuisance-fit metric", fontsize=9)
    axes[0].legend(fontsize=7)
    for colour, (name, fixture) in zip(style.SERIES, report["gate2"]["fixtures"].items()):
        if "levels" not in fixture:
            continue
        levels = np.array(fixture["levels"])
        axes[1].plot(levels, 100 * np.array(fixture["acerc"]), color=colour, label=name.replace("_", " "))
        five = next(a for a in fixture["allocations"] if a["points"] == 5)
        axes[1].plot(five["arc_length_points"], 100 * np.interp(five["arc_length_points"], levels, fixture["acerc"]), "o", color=colour, ms=4)
    axes[1].set_xlabel("constant exposure e")
    axes[1].set_ylabel("psi(e) (%)")
    axes[1].set_title("Gate 2: curves and 5 arc-length points", fontsize=9)
    axes[1].legend(fontsize=7)
    table = report["gate3"]["table"]
    biased = [r for r in table if r["biased"]]
    unbiased = [r for r in table if not r["biased"]]
    for rows, marker, label in ((biased, "o", "mean abs. error > 5 pp"), (unbiased, "x", "mean abs. error <= 5 pp")):
        axes[2].scatter([r["ordinary_flag_rate"] for r in rows], [r["geometric_flag_rate"] for r in rows], marker=marker, color=style.ORANGE if rows is biased else style.TEAL, label=label)
    axes[2].set_xlabel("ordinary support flag rate")
    axes[2].set_ylabel("support-operator flag rate")
    axes[2].set_title("Gate 3: flags per level and rung of the ladder", fontsize=9)
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(True)
    save(fig, "gates", assets, mode)


def coverage(reports, assets, mode):
    arms = [a for a in ("pilot", "standard", "extended") if reports.get(a)]
    if not arms:
        return
    fig, axes = plt.subplots(1, len(arms), figsize=(5.2 * len(arms), 4.4), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        report = reports[arm]
        fixtures = list(report["fixtures"])
        for k, method in enumerate(("refit", "fixed_imputation", "delta")):
            for x, name in enumerate(fixtures):
                summary = report["fixtures"][name]["summary"][method]
                values = [summary[q]["population_coverage"] for q in ("1.0", "2.0", "rd") if summary[q]["population_coverage"] is not None]
                ax.scatter([x + (k - 1) * 0.22] * len(values), values, color=style.SERIES[k], s=18, label=method.replace("_", " ") if x == 0 else None)
        band = report["fixtures"][fixtures[0]]["binomial_band"]
        widen = report.get("tolerance", {}).get("points", 0.0)
        if widen:
            ax.axhspan(0.95 - band - widen, min(0.95 + band + widen, 1.0), color=style.TEXT_MUTED, alpha=0.08,
                       label=f"band + {round(100 * widen)} points (owner's tolerance)")
        ax.axhspan(0.95 - band, 0.95 + band, color=style.TEXT_MUTED, alpha=0.15, label="binomial band (pre-declared)")
        ax.axhline(0.95, color=style.TEXT_MUTED, ls="--", lw=1)
        ax.set_xticks(range(len(fixtures)))
        ax.set_xticklabels([f.replace("_", " ") for f in fixtures], fontsize=8)
        ax.set_ylim(0.75, 1.0)
        ax.set_title(f"{arm}: {report['configuration']['trials']} trials, B = {report['configuration']['bootstrap']}", fontsize=9)
        ax.set_ylabel("coverage of the population ACERC (psi(1), psi(2), RD)")
        ax.grid(True)
        ax.legend(fontsize=7)
    save(fig, "coverage", assets, mode)


def gformula(report, assets, mode):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for colour, (scenario, data) in zip((style.TEAL, style.ORANGE), report["scenarios"].items()):
        ok = [r for r in data["rows"] if "failure" not in r]
        for level, marker in (("1.0", "o"), ("2.0", "s")):
            ax.scatter([100 * r["gformula"][level] for r in ok], [100 * r["mantra"][level] for r in ok], color=colour, marker=marker, s=14, label=f"{scenario}, e = {float(level):g}")
    ax.plot([0, 100], [0, 100], color=style.TEXT_MUTED, ls="--", lw=1)
    ax.set_xlabel("gfoRmula risk (%)")
    ax.set_ylabel("MANTRA risk (%)")
    ax.set_title("MANTRA against gfoRmula on the same rows")
    ax.grid(True)
    ax.legend(fontsize=7)
    save(fig, "gformula", assets, mode)


def main():
    global LEVELS, EVALUATION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation/causal_er"
    study = json.loads(evidence_tier.report_path(layer / "reports", "study", args.mode).read_text())
    summary = json.loads(evidence_tier.report_path(layer / "reports", "summary", args.mode).read_text())
    LEVELS = study["levels"]
    EVALUATION = study["evaluation_levels"]
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    style.use()
    characteristics(study, assets, args.mode)
    er_curves(study, assets, args.mode)
    cumulative_risk(study, assets, args.mode)
    positivity(study, assets, args.mode)
    accuracy(study, summary["accuracy"], assets, args.mode)
    agreement(study, assets, args.mode)
    extras(study, assets, args.mode)
    grid_sensitivity(study, assets, args.mode)
    if args.mode == "full":
        if (report := optional(layer, "gates")) is not None:
            gates(report, assets, args.mode)
        coverage({arm: optional(layer, f"coverage_{arm}") for arm in ("pilot", "standard", "extended")}, assets, args.mode)
        if (report := optional(layer, "gformula_comparison")) is not None:
            gformula(report, assets, args.mode)


LEVELS = []
EVALUATION = []

if __name__ == "__main__":
    main()
