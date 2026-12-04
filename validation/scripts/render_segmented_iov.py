#!/usr/bin/env python3
"""Render the segmented IOV study's tables (issue #293) into its README.

Every table is read from the study's reports: `reports/oracle.json` (the independent oracle, every
tier), `reports/exact.json` (the linear-Gaussian cases, every tier) and
`reports/calibration[_smoke].json` (simulation and estimation). `--check` writes nothing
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
SCENARIOS = [("base", "base"), ("strong", "strong change"), ("no_change", "no change"),
             ("beyond_kmax", "beyond Kmax"), ("censored", "censored"), ("irregular", "irregular"),
             ("small_cohort", "small cohort"), ("high_error", "high error")]
ARMS = [("true_cuts", "true cuts"), ("segmented_fixed_law", "segmented, law fixed"),
        ("segmented_fitted_law", "segmented, law fitted"), ("profile_map", "profile/MAP"),
        ("no_iov", "no IOV"), ("smooth_trend", "smooth trend"), ("kmax_3_fitted_law", "Kmax 3, law fitted"),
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


def exact_block(exact):
    rows = []
    for case in exact["cases"]:
        worst = case["worst"]
        segmentations = sum(s["segmentations"] for s in case["subjects"])
        rows.append([case["case"], "brute force", len(case["subjects"]), segmentations,
                     sci(worst["brute_force_nll"]), sci(worst["brute_force_posterior"]),
                     sci(worst["brute_force_inclusion"]), sci(worst["brute_force_laplace"])])
        if "product_partition_nll" in worst:
            rows.append([case["case"], "product partition", len(case["subjects"]), "–",
                         sci(worst["product_partition_nll"]),
                         sci(worst["product_partition_posterior"]),
                         sci(worst["product_partition_inclusion"]), "–"])
    return table(
        ["Case", "Computed by", "Subjects", "Segmentations", "Mixture term", "Posterior over K",
         "Cut inclusion", "Exact marginal per segmentation"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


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


def beyond_block(calibration):
    scenario = calibration["scenarios"].get("beyond_kmax")
    if scenario is None:
        return ""
    summary = scenario["summary"]
    rows = []
    for key, law in (("detection_fixed_law", "fixed"), ("detection_fitted_law", "fitted")):
        cap = summary[key]["beyond_cap"]
        rows.append([law, cap["subjects"], share(cap["mean_posterior_at_cap"]),
                     share(cap["map_at_cap"])])
    drop = summary.get("kmax_3_objective_drop")
    note = ("" if drop is None else
            f"\n\nRefitting each replicate with `Kmax = 3` lowers the objective by {drop['mean']:.1f} "
            f"on average, in {drop['positive']} of {drop['replicates']} replicates.")
    return table(["Count law", "Subjects with 3 true changes", "Mean posterior at K = 2",
                  "MAP count at K = 2"], ["---", "---:", "---:", "---:"], rows) + note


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


CRITICAL_CARE_ARMS = [("covariate_only", "renal covariate only"),
                      ("covariate_only_exact_labs", "control: covariate only, error-free labs"),
                      ("daily_occasions", "daily occasions"),
                      ("segmented_fixed_law", "segmented, law fixed"),
                      ("segmented_fitted_law", "segmented, law fitted")]


NOT_RUN = "Not yet run at this revision: `just {recipe}` writes it."


def critical_care_block(report, recipe):
    if report is None:
        return NOT_RUN.format(recipe=recipe)
    summary = report["summary"]
    rows = []
    for arm, label in CRITICAL_CARE_ARMS:
        row = summary["arms"][arm]
        rows.append([label, f"{row['converged']} / {row['fits'] + row['failed']}",
                     pct(row.get("CL_relative_bias")), pct(row.get("THETA_CR_relative_bias")),
                     pct(row.get("SIGMA_ADD_relative_bias")), pct(row.get("omega2_relative_bias")),
                     pct(row.get("pi2_relative_bias"))])
    arms = table(["Arm", "Converged", "CL bias", "Renal exponent bias", "Sigma bias",
                  "omega^2 bias", "pi^2 bias"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    rows = []
    for key, law in (("detection_fixed_law", "fixed"), ("detection_fitted_law", "fitted")):
        d = summary[key]
        rows.append([law, d["changed"], d["unchanged"],
                     share(d["mean_posterior_change_when_changed"]),
                     share(d["mean_posterior_change_when_unchanged"]),
                     share(d["detected_when_changed"]), share(d["detected_when_unchanged"]),
                     share(d["share_of_cut_mass_at_true_candidates"])])
    detection = table(["Count law", "Patients changed", "Unchanged", "Posterior on a change, changed",
                       "Unchanged", "Bayes factor >= 3, changed", "Unchanged",
                       "Cut mass at the true change's dose"],
                      ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    return (f"{len(report['replicates'])} replicate(s) of {report['patients']} patients.\n\n{arms}\n\n{detection}")


def segmented_lme_block(report):
    if report is None:
        return NOT_RUN.format(recipe="segmented-iov-segmented-lme")
    rows = []
    labels = {"segmented_iov": "segmented IOV (uniform cut on the grid)",
              "random_changepoint": "random changepoint (normal psi)"}
    truth = report["truth"]
    for dgp, label in labels.items():
        for method, name in (("mantra", "MANTRA"), ("segmented_lme", "segmented.lme")):
            r = report["dgps"][dgp][method]
            rows.append([label, name, f"{r['converged']} / {r['fits']}",
                         f"{r.get('slope_mean', float('nan')):.3f}",
                         f"{r.get('slope_variance_mean', float('nan')):.3f}",
                         f"{r.get('difference_variance_mean', float('nan')):.3f}",
                         f"{r.get('slope_difference_covariance_mean', float('nan')):.3f}",
                         f"{r.get('slope_difference_mean', float('nan')):+.3f}",
                         f"{r.get('sigma_mean', float('nan')):.3f}",
                         f"{r.get('kink_rmse', float('nan')):.2f}",
                         share(r.get("kink_within_1"))])
    rows.append(["truth", "", "", f"{truth['R']:.3f}", f"{truth['omega2'] + truth['pi2']:.3f}",
                 f"{2 * truth['pi2']:.3f}", f"{-truth['pi2']:.3f}", "+0.000",
                 f"{truth['sigma']:.3f}", "", ""])
    return table(["Data from", "Fitted by", "Converged", "Slope", "Slope variance",
                  "Change variance", "Covariance", "Mean change", "Sigma",
                  "Changepoint RMSE (h)", "Within 1 h"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
                  "---:"], rows)


def imm_label(name, arm):
    if arm["kind"] == "imm":
        support = {"stable_training": "stable cohort", "test_cohort": "test cohort"}[arm["support"]]
        return f"IMM, {support} support ({arm['support_points']} points), p_jump {arm['p_jump']:g}"
    return {"segmented_mixture": "segmented mixture (prefixes)",
            "no_change": "no change, LaplaceContinuous (prefixes)"}[name]


def imm_blocks(report, recipe):
    if report is None:
        text = NOT_RUN.format(recipe=recipe)
        return {"imm_reference": text, "imm": text, "imm_figure": ""}
    rows = [[imm_label(name, report["arms"][name]), sci(r["probability"]),
             sci(r["log_predictive_density"]), sci(r["predictive_mean"])]
            for name, r in report["reference"].items()]
    reference = table(["Filter", "Filtered probability", "Predictive log density",
                       "Predictive mean"], ["---", "---:", "---:", "---:"], rows)
    rows = []
    for name, arm in report["arms"].items():
        a = arm["summary"]
        detected = (f"{a['detected']} / {a['changes']}" if "changes" in a else "–")
        delay = a.get("median_detection_delay_h")
        false = (f"{a['patients_with_a_false_switch']} / {a['unchanged_patients']}"
                 if "unchanged_patients" in a else "–")
        rows.append([imm_label(name, arm), a["records_scored"], f"{a['log_score']:.1f}",
                     "–" if "trajectory_rmse" not in a else f"{a['trajectory_rmse']:.3f}",
                     detected, "–" if delay is None else f"{delay:.1f}", false])
    arms = table(["Arm", "Records scored", "Log score", "log CL error (RMSE)", "Changes detected",
                  "Median delay (h)", "Patients with a false switch"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    tier = report["tier"]
    return {"imm_reference": reference,
            "imm": (f"{tier['training']} stable training patients, {tier['test']} test patients.\n\n"
                    + arms),
            "imm_figure": f"![IMM and segmented profiles](assets/{asset_name('imm', 'png', report['mode'])})"}


def ordered_time_block(report, recipe):
    if report is None:
        return NOT_RUN.format(recipe=recipe)

    def signed(value):
        return "–" if value is None else f"{value:+.3f}"

    rows = []
    for design, d in report["designs"].items():
        for s in d["subjects"]:
            for c in s["counts"]:
                if c["count"] == 0:
                    continue
                rows.append([design, s["subject"], c["count"], f"{c['exact_nll']:.3f}",
                             signed(c["laplace_error"]), signed(c["agq3_error"]),
                             "yes" if c["at_record"] else "no", c["separated_modes"],
                             f"{c['failed_seeds']} / {c['seeds']}"])
    per_count = table(["Design", "Subject", "K", "Exact", "Laplace error", "AGQ (3 nodes) error",
                       "Mode on a record", "Separated modes", "Failed seeds"],
                      ["---", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:"], rows)
    rows = [[design, s["subject"], f"{s['exact_mixture_nll']:.3f}",
             signed(s["laplace_mixture_nll"] - s["exact_mixture_nll"]),
             signed(s["stage1_mixture_nll"] - s["exact_mixture_nll"])]
            for design, d in report["designs"].items() for s in d["subjects"]]
    mixture = table(["Design", "Subject", "Exact Stage 3 mixture", "Laplace", "Stage 1 (record grid)"],
                    ["---", "---", "---:", "---:", "---:"], rows)
    return ("Each count's term, `-ln p_K(y)`, and the error of each approximation against the exact "
            f"integral:\n\n{per_count}\n\nThe mixture over counts, and its difference from the exact "
            f"one:\n\n{mixture}")


def blocks(oracle, exact, calibration, mode, critical_care, segmented_lme, imm=None, ordered=None):
    design = calibration["design"]
    figure = asset_name("calibration", "png", mode)
    return {
        "oracle": oracle_block(oracle),
        "exact": exact_block(exact),
        "design": (f"{design['replicates']} replicates of {design['subjects']} subjects per "
                   f"scenario; a false positive or negative is a Bayes factor for a change at "
                   f"least, or below, "
                   f"{calibration['scenarios']['base']['summary']['detection_fixed_law']['bayes_factor_threshold']:g}."),
        "figure": f"![Segmented IOV calibration](assets/{figure})",
        "arms": arms_block(calibration),
        "detection": detection_block(calibration),
        "calibration": calibration_block(calibration),
        "beyond_kmax": beyond_block(calibration),
        "critical_care": critical_care_block(
            critical_care, "segmented-iov-critical-care" if mode == "full" else "segmented-iov"),
        "critical_care_figure": (
            "" if critical_care is None else
            f"![Critical-care profiles by arm](assets/{asset_name('critical-care', 'png', mode)})"),
        **({"segmented_lme": segmented_lme_block(segmented_lme)} if mode == "full" else {}),
        **imm_blocks(imm, "segmented-iov-imm" if mode == "full" else "segmented-iov"),
        "ordered_time": ordered_time_block(
            ordered, "segmented-iov-ordered-time" if mode == "full" else "segmented-iov"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/segmented_iov"
    oracle = json.loads((layer / "reports/oracle.json").read_text())
    exact = json.loads((layer / "reports/exact.json").read_text())
    calibration = json.loads(report_path(layer / "reports", "calibration", args.mode).read_text())
    def optional(path):
        return json.loads(path.read_text()) if path.exists() else None

    critical_care = optional(report_path(layer / "reports", "critical_care", args.mode))
    segmented_lme = optional(layer / "reports/segmented_lme.json")
    imm = optional(report_path(layer / "reports", "imm", args.mode))
    ordered = optional(report_path(layer / "reports", "ordered_time", args.mode))
    rendered = blocks(oracle, exact, calibration, args.mode, critical_care, segmented_lme, imm,
                      ordered)
    if args.check:
        check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE, Path(__file__).name)
        return
    path, text = rendered_readme(layer, args.mode, rendered, TITLE, RECIPE)
    path.write_bytes(text.encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
