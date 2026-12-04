#!/usr/bin/env python3
"""Figure of the segmented IOV calibration (issue #293, `docs/segmented-iov.md` RQ3).

Left: each replicate's relative error in `pi^2` and `omega^2` by arm, one row per scenario.
Middle: each subject's posterior probability of a change, by its true count, under the
segmented fit with the count law fixed (the dashed line is that law's prior probability).
Right: inclusion calibration, candidate cuts binned by their posterior inclusion probability, each
bin's mean probability against the share of its candidates that were true cuts.

A second figure, `critical-care[-smoke].png`, draws the critical-care example's profiles: for a
patient with no, one and two true changes, the observations, the true concentration and clearance,
and each arm's individual prediction of both (MANTRA's output traces at the arm's conditional modes;
the segmented arm's under the patient's MAP segmentation), with the true change times and every
candidate cut's posterior inclusion probability.

    python3 validation/scripts/plot_segmented_iov.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402

LAYER = "validation/segmented_iov"
ARMS = [("true_cuts", "true cuts"), ("segmented_fixed_law", "segmented, law fixed"),
        ("segmented_fitted_law", "segmented, law fitted"), ("profile_map", "profile/MAP"),
        ("no_iov", "no IOV"), ("smooth_trend", "smooth trend")]
SCENARIO_COLORS = {"base": ds.TEAL, "strong": ds.ORANGE, "no_change": ds.PURPLE}
SCENARIO_LABELS = {"base": "base", "strong": "strong change", "no_change": "no change"}


def relative_errors(scenario, arm, key):
    truth = scenario["truth"][key]
    return [(r["arms"][arm][key] - truth) / truth for r in scenario["replicates"]
            if "failed" not in r["arms"][arm] and key in r["arms"][arm]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads(report_path(root / LAYER / "reports", "calibration", args.mode).read_text())
    scenarios = report["scenarios"]
    ds.use()
    figure, (errors, posterior, calibration) = plt.subplots(
        1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]})

    # Left: relative errors of the two variances, arms down the y axis.
    names = [name for name in ("base", "strong", "no_change") if name in scenarios]
    rows = []
    for arm, label in ARMS:
        rows.append((arm, label))
    offsets = {name: 0.25 * (i - (len(names) - 1) / 2) for i, name in enumerate(names)}
    for y, (arm, _) in enumerate(rows):
        for name in names:
            for key, marker in (("pi2", "o"), ("omega2", "x")):
                values = relative_errors(scenarios[name], arm, key)
                if values:
                    errors.scatter(values, np.full(len(values), y + offsets[name]), s=14,
                                   marker=marker, color=SCENARIO_COLORS[name], alpha=0.7,
                                   linewidths=1.0)
    errors.axvline(0.0, color=ds.TEXT_MUTED, linewidth=0.8)
    errors.set_yticks(range(len(rows)), [label for _, label in rows])
    errors.invert_yaxis()
    errors.set_xlabel("relative error of the estimate")
    errors.set_title("variance estimates per replicate")
    errors.set_xlim(-1.05, max(2.0, errors.get_xlim()[1]))
    errors.grid(axis="x")
    handles = [plt.Line2D([], [], linestyle="", marker="o", color=SCENARIO_COLORS[n],
                          label=SCENARIO_LABELS[n]) for n in names]
    handles += [plt.Line2D([], [], linestyle="", marker="o", color=ds.TEXT_MUTED, label="pi^2"),
                plt.Line2D([], [], linestyle="", marker="x", color=ds.TEXT_MUTED, label="omega^2")]
    errors.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5,
                  fontsize=8, frameon=False)

    # Middle: the posterior on a change by true count, the law fixed.
    rng = np.random.default_rng(0)
    for name in names:
        subjects = [s for r in scenarios[name]["replicates"] for s in r["subjects_fixed_law"]]
        for count in (0, 1, 2):
            values = [1.0 - s["posterior_by_count"][0] for s in subjects if s["true_count"] == count]
            if values:
                x = count + offsets[name] + rng.uniform(-0.06, 0.06, len(values))
                posterior.scatter(x, values, s=10, color=SCENARIO_COLORS[name], alpha=0.6)
    prior = 1.0 - report["scenarios"]["base"]["truth"]["count"][0]
    posterior.axhline(prior, color=ds.TEXT_MUTED, linestyle="--", linewidth=0.8)
    posterior.text(-0.45, prior + 0.015, "prior", color=ds.TEXT_MUTED, fontsize=8, ha="left")
    posterior.set_xticks([0, 1, 2], ["0", "1", "2"])
    posterior.set_xlim(-0.5, 2.5)
    posterior.set_xlabel("true number of changes")
    posterior.set_ylabel("posterior probability of a change")
    posterior.set_ylim(-0.03, 1.03)
    posterior.set_title("per-subject posterior (law fixed)")
    posterior.grid(axis="y")

    # Right: inclusion calibration, the law fixed.
    calibration.plot([0, 1], [0, 1], color=ds.TEXT_MUTED, linewidth=0.8, linestyle="--")
    for name in names:
        bins = scenarios[name]["summary"]["detection_fixed_law"]["inclusion_calibration"]
        calibration.plot([b["mean_probability"] for b in bins], [b["true_cut_share"] for b in bins],
                         "o-", color=SCENARIO_COLORS[name], label=SCENARIO_LABELS[name])
        for b in bins:
            calibration.annotate(str(b["candidates"]), (b["mean_probability"], b["true_cut_share"]),
                                 textcoords="offset points", xytext=(4, -10), fontsize=7,
                                 color=SCENARIO_COLORS[name])
    calibration.set_xlim(-0.03, 1.03)
    calibration.set_ylim(-0.03, 1.03)
    calibration.set_xlabel("posterior inclusion probability (bin mean)")
    calibration.set_ylabel("share of candidates that were true cuts")
    calibration.set_title("cut inclusion calibration (law fixed)")
    calibration.legend(loc="upper left", fontsize=8, title="numbers: candidates per bin",
                       title_fontsize=7)
    calibration.grid()

    design = report["design"]
    figure.suptitle(f"Segmented IOV calibration ({args.mode}: {design['replicates']} replicates of "
                    f"{design['subjects']} subjects per scenario)", color=ds.TEXT_LIGHT)
    figure.tight_layout()
    path = asset_path(root / LAYER / "assets", "calibration", "png", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, metadata={"Software": None})
    print(path)
    critical_care_figure(root, args.mode)
    imm_figure(root, args.mode)


PROFILE_ARMS = [("covariate_only", "renal covariate only", ds.BLUE),
                ("daily_occasions", "daily occasions", ds.ORANGE),
                ("segmented_fitted_law", "segmented, MAP segmentation", ds.TEAL)]


def critical_care_figure(root, mode):
    path = report_path(root / LAYER / "reports", "critical_care", mode)
    if not path.exists():
        return
    report = json.loads(path.read_text())
    profiles = report["profiles"]
    figure, axes = plt.subplots(2, len(profiles), figsize=(5.2 * len(profiles), 7.2),
                                sharex="col", squeeze=False)
    for column, profile in enumerate(profiles):
        top, bottom = axes[0][column], axes[1][column]
        grid = profile["grid"]
        top.plot(grid, profile["true_concentration"], color=ds.TEXT_MUTED, linestyle="--",
                 linewidth=1.0)
        bottom.plot(grid, profile["true_clearance"], color=ds.TEXT_MUTED, linestyle="--",
                    linewidth=1.0)
        for arm, _, color in PROFILE_ARMS:
            trace = profile["predictions"].get(arm)
            if not trace or "failed" in trace:
                continue
            top.plot(grid, trace["concentration"], color=color, linewidth=1.2)
            bottom.plot(grid, trace["clearance"], color=color, linewidth=1.4)
        times, values = zip(*profile["observations"])
        top.plot(times, values, "o", color=ds.TEXT_LIGHT, markersize=4, zorder=5)
        for change in profile["true_changes"]:
            for axis in (top, bottom):
                axis.axvline(change, color=ds.PINK, linestyle=":", linewidth=1.4)
        # Each candidate cut's posterior inclusion probability, on the clearance panel's right axis.
        inclusion = bottom.twinx()
        if profile["inclusion"]:
            cut_times, probabilities = zip(*profile["inclusion"])
            inclusion.bar(cut_times, probabilities, width=1.6, color=ds.TEAL, alpha=0.35)
        inclusion.set_ylim(0.0, 1.0)
        inclusion.set_ylabel("posterior inclusion of a cut", color=ds.TEAL, fontsize=8)
        inclusion.tick_params(axis="y", colors=ds.TEAL, labelsize=7)
        # Clearance from zero: a change is read against its size, not a zoomed axis.
        tops = [max(profile["true_clearance"])] + [
            max(v for v in t["clearance"] if v is not None)
            for t in profile["predictions"].values() if "failed" not in t]
        bottom.set_ylim(0.0, 1.15 * max(tops))
        changes = profile["true_count"]
        top.set_title(f"patient {profile['subject']}: {changes} true change"
                      f"{'' if changes == 1 else 's'}", color=ds.TEXT_LIGHT, fontsize=10)
        top.set_ylabel("concentration (mg/L)")
        bottom.set_ylabel("clearance (L/h)")
        bottom.set_xlabel("time (h)")
        bottom.set_zorder(inclusion.get_zorder() + 1)
        bottom.patch.set_visible(False)
        for axis in (top, bottom):
            axis.grid()
    handles = [plt.Line2D([], [], linestyle="", marker="o", color=ds.TEXT_LIGHT, label="observed"),
               plt.Line2D([], [], linestyle="--", color=ds.TEXT_MUTED, label="truth")]
    handles += [plt.Line2D([], [], color=color, label=label) for _, label, color in PROFILE_ARMS]
    handles += [plt.Line2D([], [], linestyle=":", color=ds.PINK, label="true change time"),
                matplotlib.patches.Patch(color=ds.TEAL, alpha=0.35,
                                         label="posterior inclusion of a cut (law fitted)")]
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.suptitle(f"Critical-care example: individual predictions by arm ({mode}, replicate 0)",
                    color=ds.TEXT_LIGHT)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    out = asset_path(root / LAYER / "assets", "critical-care", "png", mode)
    figure.savefig(out, dpi=130, metadata={"Software": None})
    print(out)


def imm_figure(root, mode):
    """The RQ4 study's profiles: observations, the IMM's one-step-ahead predictive mean at each
    record and its filtered clearance after each update, and the segmented fit's MAP clearance and
    cut inclusion, against the truth."""
    path = report_path(root / LAYER / "reports", "imm", mode)
    if not path.exists():
        return
    report = json.loads(path.read_text())
    profiles = report["profiles"]
    figure, axes = plt.subplots(2, len(profiles), figsize=(5.2 * len(profiles), 7.2),
                                sharex="col", squeeze=False)
    p_jump = max(report["tier"]["p_jumps"])
    for column, profile in enumerate(profiles):
        top, bottom = axes[0][column], axes[1][column]
        grid = profile["grid"]
        top.plot(grid, profile["true_concentration"], color=ds.TEXT_MUTED, linestyle="--",
                 linewidth=1.0)
        top.plot(grid, profile["segmented_concentration"], color=ds.TEAL, linewidth=1.2)
        times, values = zip(*profile["observations"])
        top.plot(times, values, "o", color=ds.TEXT_LIGHT, markersize=4, zorder=5)
        if profile["imm_predictive"]:
            t, v = zip(*profile["imm_predictive"])
            top.plot(t, v, "x", color=ds.ORANGE, markersize=7, markeredgewidth=1.6, zorder=6)
        bottom.plot(grid, profile["true_clearance"], color=ds.TEXT_MUTED, linestyle="--",
                    linewidth=1.0)
        t, v = zip(*profile["imm_clearance"])
        bottom.step([0.0, *t], [v[0], *v], where="post", color=ds.ORANGE, linewidth=1.4)
        bottom.plot(grid, profile["segmented_clearance"], color=ds.TEAL, linewidth=1.4)
        for change in profile["true_changes"]:
            for axis in (top, bottom):
                axis.axvline(change, color=ds.PINK, linestyle=":", linewidth=1.4)
        inclusion = bottom.twinx()
        if profile["segmented_inclusion"]:
            cut_times, probabilities = zip(*profile["segmented_inclusion"])
            inclusion.bar(cut_times, probabilities, width=1.6, color=ds.TEAL, alpha=0.35)
        inclusion.set_ylim(0.0, 1.0)
        inclusion.set_ylabel("posterior inclusion of a cut", color=ds.TEAL, fontsize=8)
        inclusion.tick_params(axis="y", colors=ds.TEAL, labelsize=7)
        tops = [max(profile["true_clearance"]), max(profile["segmented_clearance"]), max(v)]
        bottom.set_ylim(0.0, 1.15 * max(tops))
        bottom.set_zorder(inclusion.get_zorder() + 1)
        bottom.patch.set_visible(False)
        changes = profile["true_count"]
        top.set_title(f"patient {profile['subject']}: {changes} true change"
                      f"{'' if changes == 1 else 's'}", color=ds.TEXT_LIGHT, fontsize=10)
        top.set_ylabel("concentration (mg/L)")
        bottom.set_ylabel("clearance (L/h)")
        bottom.set_xlabel("time (h)")
        for axis in (top, bottom):
            axis.grid()
    handles = [plt.Line2D([], [], linestyle="", marker="o", color=ds.TEXT_LIGHT, label="observed"),
               plt.Line2D([], [], linestyle="--", color=ds.TEXT_MUTED, label="truth"),
               plt.Line2D([], [], linestyle="", marker="x", color=ds.ORANGE,
                          label=f"IMM one-step-ahead prediction (p_jump {p_jump:g})"),
               plt.Line2D([], [], color=ds.ORANGE, label="IMM filtered clearance"),
               plt.Line2D([], [], color=ds.TEAL,
                          label="segmented, MAP segmentation (individual prediction)"),
               plt.Line2D([], [], linestyle=":", color=ds.PINK, label="true change time"),
               matplotlib.patches.Patch(color=ds.TEAL, alpha=0.35,
                                        label="posterior inclusion of a cut (segmented)")]
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    figure.suptitle("Variable-renal-function analogue: the sequential IMM and the segmented "
                    f"mixture ({mode})", color=ds.TEXT_LIGHT)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    out = asset_path(root / LAYER / "assets", "imm", "png", mode)
    figure.savefig(out, dpi=130, metadata={"Software": None})
    print(out)


if __name__ == "__main__":
    main()
