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


def verify_full(scenarios, check):
    """The full page's further statements (`README.md`, section 3)."""
    for name in ("base", "strong"):
        arms = scenarios[name]["summary"]["arms"]
        # With the law fixed the segmented fit tracks the fit told the cuts: within 5 points.
        for key in ("omega2_relative_bias", "pi2_relative_bias"):
            gap = abs(arms["segmented_fixed_law"][key] - arms["true_cuts"][key])
            check(gap <= 0.05, f"{name}: segmented fixed-law {key} is {gap:.3f} from true cuts'")
        # A fitted law converges in at least 95 of 100 replicates with a change, Kmax 3 included,
        # with a weight on K = 3 of 0.01 or less on average.
        for arm in ("segmented_fitted_law", "kmax_3_fitted_law"):
            check(arms[arm]["converged"] >= 95, f"{name}/{arm}: {arms[arm]['converged']} converged")
        check(arms["kmax_3_fitted_law"]["count_mean"][3] <= 0.01,
              f"{name}: Kmax 3 weight on K = 3 {arms['kmax_3_fitted_law']['count_mean'][3]}")
        # Every inclusion bin of at least 100 candidates is within 0.05 of the diagonal.
        for b in scenarios[name]["summary"]["detection_fixed_law"]["inclusion_calibration"]:
            if b["candidates"] >= 100:
                gap = abs(b["mean_probability"] - b["true_cut_share"])
                check(gap <= 0.05, f"{name}: inclusion bin {b['bin']} is {gap:.3f} off")
    # The numbers the prose quotes, as rounded there.
    def percent(name, arm, key):
        return round(100 * scenarios[name]["summary"]["arms"][arm][key])

    quoted = [
        (percent("base", "no_iov", "omega2_relative_bias"), 67),
        (percent("strong", "no_iov", "omega2_relative_bias"), 285),
        (percent("base", "no_iov", "SIGMA_ADD_relative_bias"), 36),
        (percent("strong", "no_iov", "SIGMA_ADD_relative_bias"), 112),
        (percent("base", "profile_map", "omega2_relative_bias"), -63),
        (percent("base", "profile_map", "pi2_relative_bias"), 61),
        (percent("no_change", "segmented_fixed_law", "omega2_relative_bias"), 93),
        (percent("no_change", "segmented_fixed_law", "pi2_relative_bias"), -99),
        (scenarios["no_change"]["summary"]["arms"]["segmented_fitted_law"]["count_all_on_no_change"],
         92),
        (scenarios["base"]["summary"]["arms"]["segmented_fitted_law"]["converged"], 98),
        (scenarios["strong"]["summary"]["arms"]["segmented_fitted_law"]["converged"], 99),
        (scenarios["base"]["summary"]["arms"]["kmax_3_fitted_law"]["converged"], 97),
        (scenarios["strong"]["summary"]["arms"]["kmax_3_fitted_law"]["converged"], 95),
        (round(100 * scenarios["base"]["summary"]["detection_fixed_law"]["false_negative_rate"]), 39),
        (round(100 * scenarios["strong"]["summary"]["detection_fixed_law"]["false_negative_rate"]),
         21),
    ]
    quoted += [
        (percent("base", "smooth_trend", "omega2_relative_bias"), 93),
        (percent("strong", "smooth_trend", "omega2_relative_bias"), 423),
        (percent("base", "smooth_trend", "SIGMA_ADD_relative_bias"), 16),
        (percent("strong", "smooth_trend", "SIGMA_ADD_relative_bias"), 58),
        (round(100 * scenarios["high_error"]["summary"]["detection_fixed_law"]["false_negative_rate"]),
         78),
        (round(100 * scenarios["beyond_kmax"]["summary"]["detection_fixed_law"]["beyond_cap"][
            "mean_posterior_at_cap"]), 77),
        (round(100 * scenarios["beyond_kmax"]["summary"]["detection_fitted_law"]["beyond_cap"][
            "mean_posterior_at_cap"]), 89),
        (scenarios["beyond_kmax"]["summary"]["kmax_3_objective_drop"]["positive"], 99),
        (percent("beyond_kmax", "segmented_fixed_law", "omega2_relative_bias"), -36),
    ]
    for name in ("censored", "irregular", "small_cohort", "high_error"):
        arms = scenarios[name]["summary"]["arms"]
        for arm, row in arms.items():
            check(row["converged"] == row["fits"] + row["failed"], f"{name}/{arm}: not every fit converged")
        for key in ("omega2_relative_bias", "pi2_relative_bias"):
            gap = abs(arms["segmented_fixed_law"][key] - arms["true_cuts"][key])
            check(gap <= 0.07, f"{name}: segmented fixed-law {key} is {gap:.3f} from true cuts'")
        rate = scenarios[name]["summary"]["detection_fixed_law"]["false_positive_rate"]
        check(0.015 <= rate < 0.035, f"{name}: false-positive rate {rate}, stated 2 to 3%")
    for got, stated in quoted:
        check(got == stated, f"the page states {stated}, the report gives {got}")
    for name in ("base", "strong", "no_change"):
        rate = scenarios[name]["summary"]["detection_fixed_law"]["false_positive_rate"]
        check(round(100 * rate) == 1, f"{name}: fixed-law false-positive rate {rate}, stated 1%")
    # Wald coverage of log CL is between 0.90 and 0.96 in every arm of the three main scenarios.
    for name, scenario in ((n, scenarios[n]) for n in ("base", "strong", "no_change")):
        for arm, row in scenario["summary"]["arms"].items():
            coverage = row.get("wald_coverage_95", {}).get("log_CL")
            if coverage is not None:
                check(0.895 <= coverage <= 0.965, f"{name}/{arm}: log CL coverage {coverage}")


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

    # On the linear-Gaussian cases the Laplace terms are exact marginals: MANTRA agrees with the
    # brute-force enumeration and with the product-partition recursion to rounding, and the two
    # agree with each other, the recursion's quadrature refined without moving it.
    exact = json.loads((layer / "reports/exact.json").read_text())
    for case in exact["cases"]:
        for key, value in case["worst"].items():
            check(value < 1e-10, f"{case['case']}: {key} is {value}")
        for key in ("quadrature_refinement", "product_partition_against_brute_force"):
            if key in case["worst"]:
                check(case["worst"][key] < 1e-13, f"{case['case']}: {key} is {case['worst'][key]}")

    # Section 4, on demand: the critical-care example, as the prose states it.
    care_path = report_path(layer / "reports", "critical_care", args.mode)
    if args.mode == "full" and care_path.exists():
        care = json.loads(care_path.read_text())["summary"]
        arms = care["arms"]

        def pc(arm, key):
            return round(100 * arms[arm][key])

        stated = [(pc("covariate_only", "SIGMA_ADD_relative_bias"), 123),
                  (pc("covariate_only", "omega2_relative_bias"), 150),
                  (pc("daily_occasions", "omega2_relative_bias"), 136),
                  (pc("daily_occasions", "pi2_relative_bias"), -63),
                  (pc("covariate_only_exact_labs", "THETA_CR_relative_bias"), -20),
                  (pc("covariate_only", "THETA_CR_relative_bias"), -45),
                  (pc("segmented_fixed_law", "THETA_CR_relative_bias"), -87),
                  (pc("segmented_fitted_law", "THETA_CR_relative_bias"), -87),
                  (round(100 * care["detection_fixed_law"]["mean_posterior_change_when_changed"]), 75),
                  (round(100 * care["detection_fixed_law"]["mean_posterior_change_when_unchanged"]), 33),
                  (round(100 * care["detection_fixed_law"]["detected_when_changed"]), 58),
                  (round(100 * care["detection_fixed_law"]["detected_when_unchanged"]), 2)]
        for got, want in stated:
            check(got == want, f"critical care: the page states {want}, the report gives {got}")
        for arm in ("segmented_fixed_law", "segmented_fitted_law"):
            check(arms[arm]["converged"] == 20, f"critical care {arm}: {arms[arm]['converged']} converged")
            check(abs(arms[arm]["SIGMA_ADD_relative_bias"]) <= 0.03, f"critical care {arm}: sigma")
            check(0.22 <= round(arms[arm]["omega2_relative_bias"], 2) <= 0.36, f"critical care {arm}: omega^2")
        share_ = care["detection_fixed_law"]["share_of_cut_mass_at_true_candidates"]
        check(0.3 <= share_ <= 0.4, f"critical care: cut mass at the true dose {share_}")

    # Section 5, on demand: MANTRA against segmented.lme, as the prose states it.
    lme_path = layer / "reports/segmented_lme.json"
    if args.mode == "full" and lme_path.exists():
        lme = json.loads(lme_path.read_text())
        truth = lme["truth"]
        for dgp, result in lme["dgps"].items():
            for method in ("mantra", "segmented_lme"):
                r = result[method]
                check(r["converged"] == r["fits"], f"{dgp}/{method}: {r['converged']} converged")
                check(abs(r["slope_error"]) <= 0.03, f"{dgp}/{method}: slope off by {r['slope_error']}")
                check(abs(r["sigma_error"]) <= 0.01, f"{dgp}/{method}: sigma off by {r['sigma_error']}")
                for key in ("slope_variance_error", "difference_variance_error",
                            "slope_difference_covariance_error"):
                    exempt = (dgp, method, key) == ("segmented_iov", "segmented_lme",
                                                    "difference_variance_error")
                    check(exempt or abs(r[key]) <= 0.03, f"{dgp}/{method}: {key} {r[key]}")
        own, other = lme["dgps"]["segmented_iov"], lme["dgps"]["random_changepoint"]
        check(round(own["mantra"]["kink_rmse"], 1) == 2.5 and
              round(own["segmented_lme"]["kink_rmse"], 1) == 3.3,
              f"uniform law RMSE {own['mantra']['kink_rmse']}, {own['segmented_lme']['kink_rmse']}")
        check(round(other["mantra"]["kink_rmse"], 1) == 1.5 and
              round(other["segmented_lme"]["kink_rmse"], 1) == 1.4,
              f"normal law RMSE {other['mantra']['kink_rmse']}, {other['segmented_lme']['kink_rmse']}")
        check(round(own["segmented_lme"]["difference_variance_mean"], 3) == 0.156,
              "the quoted change variance")

    # Section 6: the engine's IMM agrees with the independent filter to rounding at every jump
    # probability and support.
    imm_path = report_path(layer / "reports", "imm", args.mode)
    if imm_path.exists():
        imm = json.loads(imm_path.read_text())
        for name, worst in imm["reference"].items():
            for key, value in worst.items():
                check(value < 1e-10, f"IMM {name}: {key} differs from the reference by {value}")
        if args.mode == "full":
            arms = imm["arms"]

            def score(name):
                return round(arms[name]["summary"]["log_score"], 1)

            stated = [(score("imm_stable_training_p0"), -656.5), (score("imm_stable_training_p0.2"), -417.5),
                      (score("imm_test_cohort_p0.05"), -365.0), (score("imm_test_cohort_p0.2"), -376.5),
                      (score("segmented_mixture"), -374.6), (score("no_change"), -407.6)]
            for got, want in stated:
                check(got == want, f"IMM section: the page states {want}, the report gives {got}")
            best = max((n for n in arms if n.startswith("imm_test_cohort")), key=score)
            check(best == "imm_test_cohort_p0.05", f"the best test-support filter is {best}")
            worst = max(max(w.values()) for w in imm["reference"].values())
            check(round(worst, 14) <= 1.2e-13, f"the largest reference difference {worst}")
            seg = arms["segmented_mixture"]["summary"]
            check(seg["patients_with_a_false_switch"] == 0 and seg["unchanged_patients"] == 16,
                  "segmented false switches")
            check((seg["detected"], seg["changes"]) == (10, 18), "segmented detections")
            check(round(seg["median_detection_delay_h"]) == 22, "segmented detection delay")
            check(round(seg["trajectory_rmse"], 3) == 0.112, "segmented trajectory error")
            false_test = [arms[n]["summary"]["patients_with_a_false_switch"]
                          for n in arms if n.startswith("imm_test_cohort")]
            false_stable = [arms[n]["summary"]["patients_with_a_false_switch"]
                            for n in arms if n.startswith("imm_stable_training")]
            check((min(false_test), max(false_test)) == (2, 3), f"test false switches {false_test}")
            check((min(false_stable), max(false_stable)) == (6, 10), f"stable false switches {false_stable}")
            rmse = [arms[n]["summary"]["trajectory_rmse"] for n in arms if n.startswith("imm_")]
            check((round(min(rmse), 3), round(max(rmse), 3)) == (0.159, 0.201), f"IMM rmse {rmse}")
            delays = [arms[n]["summary"]["median_detection_delay_h"] for n in arms if n.startswith("imm_")]
            check((round(min(delays)), round(max(delays))) == (19, 26), f"IMM delays {delays}")

    # Section 7: with no cut the desugared model is exact on the linear-Gaussian fixture, and the
    # oracle's quadrature is converged.
    ordered_path = report_path(layer / "reports", "ordered_time", args.mode)
    if ordered_path.exists():
        ordered = json.loads(ordered_path.read_text())
        for design, d in ordered["designs"].items():
            for s in d["subjects"]:
                for c in s["counts"]:
                    if c["count"] == 0:
                        check(abs(c["laplace_error"]) < 1e-6, f"{design}/{s['subject']}: K = 0 off")
                    check(c["quadrature_relative_error"] < 1e-6,
                          f"{design}/{s['subject']}/K={c['count']}: quadrature error")
        if args.mode == "full":
            counts = [c for d in ordered["designs"].values() for s in d["subjects"]
                      for c in s["counts"] if c["count"] > 0]
            mixtures = {design: [s["laplace_mixture_nll"] - s["exact_mixture_nll"] for s in d["subjects"]]
                        for design, d in ordered["designs"].items()}
            stage1 = {design: [s["stage1_mixture_nll"] - s["exact_mixture_nll"] for s in d["subjects"]]
                      for design, d in ordered["designs"].items()}
            check(round(max(abs(c["laplace_error"]) for c in counts), 2) == 1.28, "count error")
            check(round(max(abs(v) for m in mixtures.values() for v in m), 2) == 0.34, "mixture error")
            check(max(abs(c["agq3_error"]) for c in counts) >= max(abs(c["laplace_error"]) for c in counts),
                  "AGQ 3 is stated as doing no better")
            check(round(max(abs(v) for v in stage1["dense"]), 2) == 0.07, "dense Stage 1")
            check(round(max(abs(v) for v in stage1["sparse"]), 1) == 1.3, "sparse Stage 1")
            check(any(c["at_record"] for c in counts), "a mode on a record")
            check(any(c["separated_modes"] for c in counts if c["count"] == 2), "separated modes")
            check(any(c["failed_seeds"] for c in counts if c["count"] == 2), "failed seeds")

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

    if args.mode == "full":
        verify_full(scenarios, check)

    if failures:
        raise SystemExit("validation/segmented_iov:\n  " + "\n  ".join(failures))
    print(f"validation/segmented_iov ({args.mode}): every stated claim holds")


if __name__ == "__main__":
    main()
