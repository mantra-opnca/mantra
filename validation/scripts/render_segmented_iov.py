#!/usr/bin/env python3
"""Render the segmented IOV study's tables (issue #293) into its README.

Every table is read from the study's reports: `reports/oracle.json` (the independent oracle, every
tier) and `reports/calibration[_smoke].json` (simulation and estimation). `--check` writes nothing
and fails when the page differs from what the reports render.

    python3 validation/scripts/render_segmented_iov.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    add_mode_argument, asset_name, check_readme_blocks, rendered_readme, report_path)
from render_parallel_readmes import table  # noqa: E402

TITLE = "Segmented IOV with inferred breakpoints (issue #293)"
RECIPE = "segmented-iov-full"
SCENARIOS = [("base", "base"), ("strong", "strong change"), ("no_change", "no change")]
ARMS = [("true_cuts", "true cuts"), ("segmented_fixed_law", "segmented, law fixed"),
        ("segmented_fitted_law", "segmented, law fitted"), ("profile_map", "profile/MAP"),
        ("no_iov", "no IOV"), ("kmax_3_fitted_law", "Kmax 3, law fitted"),
        ("wide_support_fixed_law", "every record a candidate, law fixed")]


def sci(value):
    return f"{value:.1e}"


def pct(value):
    return "–" if value is None else f"{100 * value:+.0f}%"


def share(value):
    return "–" if value is None else f"{value:.2f}"


def oracle_block(oracle):
    rows = []
    for case in oracle["cases"]:
        worst = case["worst"]
        rows.append([case["case"], len(case["subjects"]),
                     sum(sum(s["admissible_by_count"]) for s in case["subjects"]),
                     sci(worst["nll"]), sci(worst["posterior"]), sci(worst["inclusion"]),
                     sci(worst["laplace"])])
    return table(
        ["Case", "Subjects", "Segmentations", "Mixture term", "Posterior over K", "Cut inclusion",
         "Laplace term per segmentation"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def arms_block(calibration):
    rows = []
    for scenario, label in SCENARIOS:
        if scenario not in calibration["scenarios"]:
            continue
        arms = calibration["scenarios"][scenario]["summary"]["arms"]
        for arm, arm_label in ARMS:
            if arm not in arms:
                continue
            row = arms[arm]
            coverage = row.get("wald_coverage_95", {})
            rows.append([
                label, arm_label, f"{row['converged']} / {row['fits'] + row['failed']}",
                pct(row.get("CL_relative_bias")), pct(row.get("SIGMA_ADD_relative_bias")),
                pct(row.get("omega2_relative_bias")), pct(row.get("pi2_relative_bias")),
                "–" if "count_at_vertex" not in row else row["count_at_vertex"],
                row["wald_qualified"], share(coverage.get("log_CL")),
                share(coverage.get("pi_log_cholesky_0_0")),
            ])
    return table(
        ["Scenario", "Arm", "Converged", "CL bias", "Sigma bias", "omega^2 bias", "pi^2 bias",
         "Law at a vertex", "Qualified Wald", "CL coverage", "pi coverage"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def detection_block(calibration):
    rows = []
    for scenario, label in SCENARIOS:
        if scenario not in calibration["scenarios"]:
            continue
        summary = calibration["scenarios"][scenario]["summary"]
        for key, law in (("detection_fixed_law", "fixed"), ("detection_fitted_law", "fitted")):
            d = summary[key]
            rows.append([label, law, d["subjects"],
                         d["subjects"] - d["subjects_without_a_prior_choice"],
                         share(d["mean_prior_change"]),
                         share(d["mean_posterior_change_when_changed"]),
                         share(d["mean_posterior_change_when_unchanged"]),
                         share(d["false_positive_rate"]), share(d["false_negative_rate"]),
                         share(d["map_count_accuracy"])])
    return table(
        ["Scenario", "Count law", "Subjects", "Decidable", "Prior on a change",
         "Posterior, changed", "Posterior, unchanged", "False positive", "False negative",
         "MAP count right"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def calibration_block(calibration):
    rows = []
    for scenario, label in SCENARIOS:
        if scenario not in calibration["scenarios"]:
            continue
        for b in calibration["scenarios"][scenario]["summary"]["detection_fixed_law"][
                "inclusion_calibration"]:
            rows.append([label, f"[{b['bin'][0]:.1f}, {b['bin'][1]:.1f})", b["candidates"],
                         share(b["mean_probability"]), share(b["true_cut_share"])])
    return table(
        ["Scenario", "Inclusion bin", "Candidates", "Mean inclusion probability",
         "Share that were true cuts"],
        ["---", "---", "---:", "---:", "---:"], rows)


def blocks(oracle, calibration, mode):
    design = calibration["design"]
    figure = asset_name("calibration", "png", mode)
    return {
        "oracle": oracle_block(oracle),
        "design": (f"{design['replicates']} replicates of {design['subjects']} subjects per "
                   f"scenario; a false positive or negative is a Bayes factor for a change at "
                   f"least, or below, "
                   f"{calibration['scenarios']['base']['summary']['detection_fixed_law']['bayes_factor_threshold']:g}."),
        "figure": f"![Segmented IOV calibration](assets/{figure})",
        "arms": arms_block(calibration),
        "detection": detection_block(calibration),
        "calibration": calibration_block(calibration),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/segmented_iov"
    oracle = json.loads((layer / "reports/oracle.json").read_text())
    calibration = json.loads(report_path(layer / "reports", "calibration", args.mode).read_text())
    rendered = blocks(oracle, calibration, args.mode)
    if args.check:
        check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE, Path(__file__).name)
        return
    path, text = rendered_readme(layer, args.mode, rendered, TITLE, RECIPE)
    path.write_bytes(text.encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
