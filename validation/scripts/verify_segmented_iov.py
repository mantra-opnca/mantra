#!/usr/bin/env python3
"""Assert what validation/segmented_iov's pages state (issue #293).

    python3 validation/scripts/verify_segmented_iov.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation/segmented_iov"
    oracle = json.loads((layer / "reports/oracle.json").read_text())
    calibration = json.loads(report_path(layer / "reports", "calibration", args.mode).read_text())
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    # The independent oracle agrees with every subject's mixture term, posterior over the count,
    # inclusion probabilities and per-segmentation Laplace terms.
    for case in oracle["cases"]:
        worst = case["worst"]
        check(worst["nll"] < 1e-7, f"{case['case']}: mixture term differs by {worst['nll']}")
        check(worst["posterior"] < 1e-7, f"{case['case']}: posterior differs by {worst['posterior']}")
        check(worst["inclusion"] < 1e-7, f"{case['case']}: inclusion differs by {worst['inclusion']}")
        check(worst["laplace"] < 1e-6, f"{case['case']}: a Laplace term differs by {worst['laplace']}")

    scenarios = calibration["scenarios"]
    for name, scenario in scenarios.items():
        for arm, row in scenario["summary"]["arms"].items():
            check(row["failed"] == 0, f"{name}/{arm}: {row['failed']} fits failed")
    base = scenarios["base"]["summary"]
    strong = scenarios["strong"]["summary"]
    no_change = scenarios["no_change"]["summary"]

    # Without the occasion block, the between-segment variation goes into omega^2; the segmented
    # fit, which infers the segments, recovers omega^2 much more closely.
    for name, summary in (("base", base), ("strong", strong)):
        arms = summary["arms"]
        check(arms["no_iov"]["omega2_relative_bias"] > 0.5,
              f"{name}: no-IOV omega^2 bias {arms['no_iov']['omega2_relative_bias']} not above +50%")
    check(abs(base["arms"]["segmented_fixed_law"]["omega2_relative_bias"])
          < base["arms"]["no_iov"]["omega2_relative_bias"] / 2,
          "base: the segmented fit's omega^2 is not much closer than no-IOV's")

    # With no change and the law fixed, a subject's Bayes factor for one reaches the threshold only
    # by chance: at most 2% of subjects.
    check(no_change["detection_fixed_law"]["false_positive_rate"] <= 0.02,
          f"no change, fixed law: false-positive rate "
          f"{no_change['detection_fixed_law']['false_positive_rate']}")
    # With no change and the law fitted, the law recovers it: in most replicates it puts every
    # subject's prior on K = 0, where no subject can be a positive (the false-positive rate is then
    # over the few subjects whose replicate's law kept a change possible).
    if args.mode == "full":
        arms = no_change["arms"]
        for arm in ("segmented_fitted_law", "kmax_3_fitted_law"):
            vertex = arms[arm]["count_all_on_no_change"] / (arms[arm]["fits"] or 1)
            check(vertex >= 0.85, f"no change, {arm}: law at K = 0 in only {vertex:.0%} of fits")

    # A strong change is told apart: the posterior on a change separates the changed subjects from
    # the unchanged.
    detection = strong["detection_fixed_law"]
    check(detection["mean_posterior_change_when_changed"]
          > detection["mean_posterior_change_when_unchanged"] + 0.4,
          f"strong: posterior on a change {detection['mean_posterior_change_when_changed']} vs "
          f"{detection['mean_posterior_change_when_unchanged']}")

    # Inclusion calibration: the lowest-probability bin is mostly not true cuts, the highest mostly is.
    for name, summary in (("base", base), ("strong", strong)):
        bins = summary["detection_fixed_law"]["inclusion_calibration"]
        check(bins[0]["mean_probability"] < 0.2 and bins[0]["true_cut_share"] < 0.2,
              f"{name}: lowest inclusion bin {bins[0]}")
        check(bins[-1]["mean_probability"] > 0.8 and bins[-1]["true_cut_share"] > 0.8,
              f"{name}: highest inclusion bin {bins[-1]}")

    if failures:
        raise SystemExit("validation/segmented_iov:\n  " + "\n  ".join(failures))
    print(f"validation/segmented_iov ({args.mode}): every stated claim holds")


if __name__ == "__main__":
    main()
