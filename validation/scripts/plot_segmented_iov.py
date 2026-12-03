#!/usr/bin/env python3
"""Figure of the segmented IOV calibration (issue #293, `docs/segmented-iov.md` RQ3).

Left: each replicate's relative error in `pi^2` and `omega^2` by arm, one row per scenario.
Middle: each subject's posterior probability of a change, by its true count, under the
segmented fit with the count law fixed (the dashed line is that law's prior probability).
Right: inclusion calibration, candidate cuts binned by their posterior inclusion probability, each
bin's mean probability against the share of its candidates that were true cuts.

    python3 validation/scripts/plot_segmented_iov.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402

LAYER = "validation/segmented_iov"
ARMS = [("true_cuts", "true cuts"), ("segmented_fixed_law", "segmented, law fixed"),
        ("segmented_fitted_law", "segmented, law fitted"), ("profile_map", "profile/MAP"),
        ("no_iov", "no IOV")]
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


if __name__ == "__main__":
    main()
