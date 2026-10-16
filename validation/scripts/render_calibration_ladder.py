#!/usr/bin/env python3
"""Render the numbers of `validation/calibration_ladder/README.md` from the ladder's committed reports
(issue #174): the full-scale harness report and its verification, the optimum audit and design-scaling
sweep of issue #162, and the two superseded `NaturalGradient` runs the Rtr comparisons read
(`reports/calibration_ladder_full_<revision>.json`). `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_calibration_ladder.py [ROOT] [--check]

Everything here reads committed files; the harness, audit and sweep are on-demand recipes (`just
calibration-ladder`, `calibration-ladder-optimum-audit`, `calibration-ladder-design-scaling`).
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

NG_TIERS_012 = "7757ece2"  # the NaturalGradient full-scale harness run of Tiers 0, 1 and 2
NG_TIER6 = "6b39a082"  # the NaturalGradient run of the redesigned Tier 6 (28 of 30 replicates fitted)
# chi-square 95% quantiles for the likelihood-ratio cross-check against the current report
CHI2_95 = {6: 12.591587, 8: 15.507313}
BAND = (0.7, 1.4)


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def bias_pct(value):
    return f"{value:.2f}%" if value < 10 else f"{value:.1f}%"


def code(name):
    return f"`{name}`"


def load(layer, name):
    return json.loads((layer / "reports" / name).read_text())


def tier_of(report, number):
    return next(t for t in report["tiers"] if t["tier"] == number)


def successes(tier):
    return [r for r in tier["replicates"] if r["status"] == "success"]


def checks_by_name(verification):
    return {c["test"]: c for c in verification["checks"]}


def tier_checks(verification, tier, kind):
    """The verification checks of one tier whose name starts `tier{n}_{kind}_`, in report order."""
    prefix = f"tier{tier}_{kind}_"
    return [(c["test"][len(prefix):], c) for c in verification["checks"] if c["test"].startswith(prefix)]


def coverage_rate(tier, field):
    """Fraction of every replicate whose interval covers truth; a failed fit is a miss, as in the verifier."""
    covered = {}
    for record in successes(tier):
        for entry in record["per_parameter"]:
            if entry.get(field) is not None:
                covered.setdefault(entry["parameter"], []).append(bool(entry[field]))
    failed = len(tier["replicates"]) - len(successes(tier))
    return {p: sum(v) / (len(v) + failed) for p, v in covered.items()}


def mean_abs_bias(tier):
    values = {}
    for record in successes(tier):
        for entry in record["per_parameter"]:
            if entry.get("relative_bias_percent") is not None:
                values.setdefault(entry["parameter"], []).append(abs(entry["relative_bias_percent"]))
    return {p: statistics.mean(v) for p, v in values.items()}


def signed_bias(tier):
    values = {}
    for record in successes(tier):
        for entry in record["per_parameter"]:
            if entry.get("relative_bias_percent") is not None:
                values.setdefault(entry["parameter"], []).append(entry["relative_bias_percent"])
    return {p: statistics.mean(v) for p, v in values.items()}


def sd_over_se(tier, parameter):
    estimates, errors = [], []
    for record in successes(tier):
        for entry in record["per_parameter"]:
            if entry["parameter"] == parameter:
                estimates.append(entry["estimate"])
                if entry.get("standard_error") is not None:
                    errors.append(entry["standard_error"])
    mean = sum(estimates) / len(estimates)
    sd = math.sqrt(sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1))
    return sd / (sum(errors) / len(errors))


def runtime_ms(tier):
    return [r["runtime_ms"] for r in tier["replicates"] if r.get("runtime_ms") is not None]


def iterations(tier):
    return [r["iterations"] for r in successes(tier) if r.get("iterations") is not None]


def converged(tier):
    return sum(1 for r in tier["replicates"] if r.get("converged"))


def quadrature_error(tier):
    values = [abs(r["laplace_vs_quadrature_abs_error"]) for r in successes(tier)
              if r.get("laplace_vs_quadrature_abs_error") is not None]
    return statistics.mean(values)


# ---------------------------------------------------------------------------------------- results


def verdict_block(verification):
    checks = verification["checks"]
    coverage = [c for c in checks if "_coverage_wilson_ci_contains_nominal_" in c["test"] and c["gated"]]
    misses = [c for c in coverage if not c["passed"]]
    bias = [c for c in checks if "_conditional_relative_bias_" in c["test"]]
    bias_failed = [c for c in bias if not c["passed"]]
    names = []
    for c in misses:
        tier, parameter = c["test"].split("_coverage_wilson_ci_contains_nominal_")
        names.append(f"{tier.replace('tier', 'Tier ')} {code(parameter)} {pct(c['observed_coverage'])}")
    exit_text = "exits nonzero" if verification["status"] != "PASSED" else "exits zero"
    bias_text = (
        f"every one of the {len(bias)} relative-bias gates passes"
        if not bias_failed
        else f"{len(bias_failed)} of {len(bias)} relative-bias gates fail"
    )
    return (
        f"`verify_calibration_ladder.py --mode full` {exit_text} (status {verification['status']}, "
        f"{verification['passed_checks']} of {verification['total_checks']} checks pass): {bias_text}, and "
        f"{len(misses)} of the {len(coverage)} gated Tier 0/1/2 coverage checks miss the 95% Wilson "
        f"interval ({'; '.join(names)})."
    )


def scale_block(harness):
    n = harness["replicates_per_tier"]
    half_width = 1.959964 * math.sqrt(0.95 * 0.05 / n)
    return (
        f"Full scale, `Rtr`, seed {harness['seed']}: {n} replicates for Tiers 0/1/2 (a "
        f"{100 * half_width:.1f} percentage-point 95% CI half-width on coverage), "
        f"{harness['tier6_replicates']} for Tier 6."
    )


def results_block(harness, verification):
    rows = []
    for number in (0, 1, 2, 6):
        convergence = checks_by_name(verification)[f"tier{number}_unconditional_convergence_rate_reported"]
        bias = tier_checks(verification, number, "conditional_relative_bias")
        bias_failed = [name for name, c in bias if not c["passed"]]
        bias_cell = ", ".join(f"{code(name)} {bias_pct(c['mean_absolute_relative_bias_percent'])}" for name, c in bias)
        bias_cell += (
            f": all {len(bias)} within their bound"
            if not bias_failed
            else f": {', '.join(bias_failed)} outside the bound"
        )
        coverage = tier_checks(verification, number, "coverage_wilson_ci_contains_nominal")
        observed = [c["observed_coverage"] for _, c in coverage]
        if number == 6:
            coverage_cell = (
                ", ".join(f"{code(name)} {pct(c['observed_coverage'])}" for name, c in coverage)
                + " (reported, not gated)"
            )
        else:
            missed = [(name, c) for name, c in coverage if not c["passed"]]
            coverage_cell = (
                f"{pct(min(observed))} to {pct(max(observed))}; {len(coverage) - len(missed)} of "
                f"{len(coverage)} pass"
            )
            if missed:
                coverage_cell += "; miss: " + ", ".join(f"{code(n)} {pct(c['observed_coverage'])}" for n, c in missed)
        quadrature = checks_by_name(verification)[f"tier{number}_laplace_vs_quadrature_error_ceiling"]
        rows.append(
            [
                str(number),
                f"{convergence['converged']}/{convergence['total']}",
                bias_cell,
                coverage_cell,
                f"{quadrature['mean_absolute_error']:.2g}",
            ]
        )
    return table(
        ["Tier", "Converged", "Relative bias (mean absolute)", "Coverage (empirical draws)",
         "Laplace vs quadrature (mean absolute)"],
        ["---", "---", "---", "---", "---"],
        rows,
    )


def wald_block(harness, verification):
    def pair(number, parameter):
        tier = tier_of(harness, number)
        wald = coverage_rate(tier, "covered_95")[parameter]
        empirical = coverage_rate(tier, "covered_95_empirical")[parameter]
        return pct(wald), pct(empirical)

    rows = []
    for number, first, second in ((0, "THETA", "omega_variance[ETA_THETA]"),
                                  (1, "omega_variance[ETA_CL]", "omega_variance[ETA_V]")):
        w1, e1 = pair(number, first)
        w2, e2 = pair(number, second)
        passes = {n: c["passed"] for n, c in tier_checks(verification, number, "coverage_wilson_ci_contains_nominal")}
        note = " (both pass)" if passes[first] and passes[second] else ""
        rows.append([f"Tier {number} {code(first)} / {code(second)} coverage", f"{w1} / {w2}", f"{e1} / {e2}{note}"])
    tier2 = tier_of(harness, 2)
    wald = coverage_rate(tier2, "covered_95")
    empirical = coverage_rate(tier2, "covered_95_empirical")
    gated = tier_checks(verification, 2, "coverage_wilson_ci_contains_nominal")
    passing = sum(1 for _, c in gated if c["passed"])
    rows.append(
        [f"Tier 2 coverage range over the {len(wald)} parameters",
         f"{pct(min(wald.values()))} to {pct(max(wald.values()))}",
         f"{pct(min(empirical.values()))} to {pct(max(empirical.values()))} ({passing} of {len(gated)} pass)"]
    )
    n = harness["replicates_per_tier"]
    return table(
        [f"Full scale (n={n} for Tiers 0/1/2)", "Wald", "Empirical draws"], ["---", "---", "---"], rows
    )


def interval_independence_block(verification):
    check = checks_by_name(verification)["tier0_conditional_relative_bias_omega_variance[ETA_THETA]"]
    return (
        f"Point estimates do not depend on the interval: Tier 0 `omega_variance[ETA_THETA]` has mean "
        f"absolute bias {check['mean_absolute_relative_bias_percent']:.2f}% whichever interval is used."
    )


def gap_block(harness, verification):
    coverage = [c for c in verification["checks"] if "_coverage_wilson_ci_contains_nominal_" in c["test"] and c["gated"]]
    misses = [c for c in coverage if not c["passed"]]
    items, unbounded = [], []
    for c in misses:
        tier, parameter = c["test"].split("_coverage_wilson_ci_contains_nominal_")
        items.append(f"{tier.replace('tier', 'Tier ')} {code(parameter)} {pct(c['observed_coverage'])}")
        if not (parameter.startswith("omega") or parameter.startswith("SIGMA")):
            unbounded.append(code(parameter))
    ratios = [
        ("Tier 0", "THETA", sd_over_se(tier_of(harness, 0), "THETA")),
        ("Tier 2", "CL", sd_over_se(tier_of(harness, 2), "CL")),
        ("Tier 2", "omega_variance[ETA_CL]", sd_over_se(tier_of(harness, 2), "omega_variance[ETA_CL]")),
    ]
    reported = checks_by_name(verification)["tier0_empirical_sd_vs_reported_se_THETA"]["ratio"]
    if abs(reported - ratios[0][2]) > 1e-9:
        raise SystemExit("Tier 0 THETA SD over SE disagrees between the harness report and its verification")
    ratio_text = ", ".join(f"{value:.2f} ({tier} {code(name)})" for tier, name, value in ratios)
    inside = all(BAND[0] <= value <= BAND[1] for _, _, value in ratios)
    return (
        f"**The remaining gap is not only boundary skew.** {len(misses)} of the {len(coverage)} gated Tier "
        f"0/1/2 coverage checks still miss with the draws ({'; '.join(items)}), and {' and '.join(unbounded)} "
        f"have no boundary. Empirical SD over mean reported SE is {ratio_text}, "
        + ("inside" if inside else "NOT inside")
        + f" the [{BAND[0]}, {BAND[1]}] band the verifier gates. A ratio above one means the analytic SE is "
        "smaller than the replicate-to-replicate spread, which can cost a few points of coverage whatever "
        "the interval's shape, since the draws come from the same covariance."
    )


def tier0_exact_block(exact, harness):
    summary = exact["summary"]
    current = {r["replicate"]: r["objective"] for r in tier_of(harness, 0)["replicates"]}
    gaps = [current[r["replicate"]] - r["exact_min_nll"] for r in exact["replicates"] if r.get("exact_min_nll") is not None]
    differences = summary["max_abs_estimate_difference"]
    estimate_text = ", ".join(f"{code(name)} {value:.1e}" for name, value in differences.items())
    return (
        f"For all {summary['replicates']} datasets, the `NaturalGradient` fits audited at ccdd91ff were "
        f"within {summary['exact_nll_gap_at_mantra_estimate']['max']:.1e} nats of the exact minimum, with "
        f"estimates within {estimate_text} of the exact ML estimates; the current `Rtr` harness objectives "
        f"are between {min(gaps):+.1e} and {max(gaps):+.1e} nats from the exact minimum "
        "(`optimum_audit_tier0_exact.json`)."
    )


def omega_bias_block(harness):
    rows = []
    for number in (0, 1, 2, 6):
        for name, value in signed_bias(tier_of(harness, number)).items():
            if name.startswith("omega"):
                rows.append([str(number), code(name), f"{value:+.2f}%"])
    return table(["Tier", "Omega term", "Mean signed relative bias (MANTRA)"], ["---", "---", "---:"], rows)


# --------------------------------------------------------------------------------------- the audit


def audit_tier(audit, number):
    return next(t for t in audit["tiers"] if t["tier"] == number)


def best_audited(replicate):
    polish = (replicate.get("rtr_polish") or {}).get("objective")
    harness = replicate["harness_objective"]
    return harness if polish is None else min(harness, polish)


def truth_below(audit_tier_, number):
    return [r for r in audit_tier_["replicates"]
            if r["objective_at_truth"] is not None and r["objective_at_truth"] < best_audited(r) - 1e-9]


def audit_status_block(audit, summary, harness, ng):
    rows = []
    for number in (1, 2, 6):
        tier = audit_tier(audit, number)
        current = {r["replicate"]: r for r in tier_of(harness, number)["replicates"]}
        previous = {r["replicate"]: r for r in tier_of(ng, number)["replicates"]}
        n_ng = sum(1 for r in tier["replicates"] if abs(previous[r["replicate"]]["objective"] - r["harness_objective"]) <= 1e-9)
        n_cur = sum(1 for r in tier["replicates"] if abs(current[r["replicate"]]["objective"] - r["harness_objective"]) <= 1e-9)
        identity = next(t for t in summary["tiers"] if t["tier"] == number)["dataset_identity"]
        rows.append(
            [str(number), str(len(tier["replicates"])), str(n_ng), str(n_cur),
             f"{identity['count_above_tolerance']} of {identity['evaluated']}",
             f"{identity['max_abs_objective_difference']:.2g}"]
        )
    return table(
        ["Tier", "Audited", "Audit harness objective equal to the NaturalGradient report",
         "Equal to the current report", "Objective re-evaluation above tolerance", "Largest difference (nats)"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def minimum_block(audit, summary):
    tier0 = next(t for t in summary["tiers"] if t["tier"] == 0)
    parts = [
        f"Tier 0's exact closed-form oracle finds all {tier0['lr_at_minimum']['n']} replicates within "
        f"{tier0['mantra_nll_gap_to_exact_minimum_max']:.1e} nats of the true minimum."
    ]
    improvements = []
    for number in (1, 2):
        t = next(t for t in summary["tiers"] if t["tier"] == number)
        check = t["minimum_check_rtr_from_harness_point"]
        improvements.append(
            f"{check['count_gt_1e-2']}/{t['audited']} Tier {number} replicates "
            f"(max {check['max_improvement']:.2g} nats)"
        )
    t6 = next(t for t in summary["tiers"] if t["tier"] == 6)
    parts.append(
        "Continuing each Tier 1/2/6 fit with `Rtr` finds an improvement above 1e-2 nats on "
        + " and ".join(improvements)
        + f", and on Tier 6 at most {t6['minimum_check_rtr_from_harness_point']['max_improvement']:.1e} nats."
    )
    zero, nonzero = [], []
    for number in (0, 1, 2, 6):
        t = next(t for t in summary["tiers"] if t["tier"] == number)
        n = t["lr_at_minimum"]["n"]
        below = t["truth_nll_below_fit_minimum"]
        (zero if below == 0 else nonzero).append((number, below, n))
    clauses = [f"{b}/{n} replicates of Tier {t}" for t, b, n in zero + nonzero]
    parts.append("Truth's NLL is below the fit minimum on " + ", ".join(clauses[:-1]) + " and " + clauses[-1] + ".")
    return " ".join(parts)


def three_block(audit, harness, ng):
    tier = audit_tier(audit, 2)
    current = {r["replicate"]: r for r in tier_of(harness, 2)["replicates"]}
    previous = {r["replicate"]: r for r in tier_of(ng, 2)["replicates"]}
    rows = []
    for r in truth_below(tier, 2):
        i = r["replicate"]
        old, new = previous[i], current[i]
        biases = [e["relative_bias_percent"] for e in old["per_parameter"] if e.get("relative_bias_percent") is not None]
        rows.append(
            [
                str(i),
                f"{r['harness_objective']:.3f}",
                f"{'yes' if old['converged'] else 'no'}, {old['iterations']}",
                f"{min(biases):+.0f}% to {max(biases):+.0f}%",
                f"{r['objective_at_truth']:.3f}",
                f"{r['harness_objective'] - r['objective_at_truth']:.1f}",
                f"{new['objective']:.3f}",
                f"{'yes' if new['converged'] else 'no'}, {new['iterations']}",
            ]
        )
    return table(
        ["Replicate", "NaturalGradient fit NLL", "Converged, iterations", "Relative bias range",
         "NLL at truth", "Truth below fit by", "Current `Rtr` fit NLL", "Converged, iterations"],
        ["---:"] * 8,
        rows,
    )


def three_summary_block(audit):
    tier = audit_tier(audit, 2)
    below = truth_below(tier, 2)
    n = len(tier["replicates"])
    return (
        f"Truth's NLL is below the `NaturalGradient` fit on {len(below)}/{n} ({pct(len(below) / n)}) Tier 2 "
        f"replicates ({', '.join(str(r['replicate']) for r in below)}):"
    )


def current_block(audit, harness):
    rows = []
    for number in (1, 2, 6):
        tier = audit_tier(audit, number)
        current = {r["replicate"]: r for r in tier_of(harness, number)["replicates"]}
        gaps = [(current[r["replicate"]]["objective"] - best_audited(r), r["replicate"]) for r in tier["replicates"]]
        above = [(g, i) for g, i in gaps if g > 1e-2]
        lr = [2 * (r["objective_at_truth"] - current[r["replicate"]]["objective"])
              for r in tier["replicates"] if r["objective_at_truth"] is not None]
        p = {1: 6, 2: 8, 6: 6}[number]
        outside = sum(1 for x in lr if x > CHI2_95[p])
        truth_under = sum(1 for x in lr if x < 0)
        rows.append(
            [
                str(number),
                f"{len(above)}" + (f" (max {max(g for g, _ in above):.2f} nats; replicates "
                                    f"{', '.join(str(i) for _, i in sorted(above, key=lambda t: t[1]))})" if above else ""),
                f"{truth_under}/{len(lr)}",
                f"{statistics.mean(lr):.2f} (expected {p})",
                f"{outside}/{len(lr)} ({pct(outside / len(lr))})",
            ]
        )
    return table(
        ["Tier", "Current fit more than 1e-2 nats above the best audited objective",
         "Truth below the current fit", "Mean 2(NLL(truth) - NLL(fit))",
         "Truth outside the 95% chi-square region"],
        ["---", "---", "---", "---", "---"],
        rows,
    )


def lr_block(summary):
    rows = []
    for t in summary["tiers"]:
        lr = t["lr_at_minimum"]
        lo, hi = lr["truth_outside_wilson"]
        if lo > 0.05:
            verdict = "above nominal"
        elif hi < 0.05:
            verdict = "below nominal"
        else:
            verdict = "consistent with nominal" + (" (underpowered)" if lr["n"] < 100 else "")
        source = " (exact closed-form oracle)" if t["tier"] == 0 else ""
        rows.append(
            [
                f"{t['tier']}{source}",
                str(lr["n"]),
                f"{pct(lr['truth_outside_95_lr_region_fraction'])} [{100 * lo:.1f}, {100 * hi:.1f}%]",
                f"{lr['ks_pvalue_vs_chi2_p']:.3g} (chi-square with {lr['p']} degrees of freedom)",
                verdict,
            ]
        )
    return table(
        ["Tier", "n", "Truth outside 95% LR region", "KS p-value", "Verdict"],
        ["---", "---:", "---", "---", "---"],
        rows,
    )


def scaling_block(scaling):
    rows = []
    for t in scaling["tiers"]:
        scales = t["scales"]
        fractions = [s["lr_calibration"]["truth_outside_95_lr_region_fraction"] for s in scales]
        contains = [s["scale"] for s in scales if s["lr_calibration"]["truth_outside_wilson"][0] <= 0.05
                    <= s["lr_calibration"]["truth_outside_wilson"][1]]
        excludes = [s["scale"] for s in scales if s["scale"] not in contains]
        note = "every Wilson CI contains 5%" if not excludes else (
            "Wilson CI excludes 5% at " + ", ".join(f"{k}x" for k in excludes)
        )
        above = [s["scale"] for s in scales if s["lr_calibration"]["truth_outside_95_lr_region_fraction"] > 0.05]
        if len(above) == len(scales):
            note += "; above 5% at every scale"
        rows.append(
            [
                str(t["tier"]),
                f"{scales[0]['scale']}x to {scales[-1]['scale']}x",
                f"{scales[0]['subjects_per_group']} to {scales[-1]['subjects_per_group']}",
                f"{scales[0]['groups']} to {scales[-1]['groups']}",
                f"{pct(min(fractions))} to {pct(max(fractions))}; {note}",
            ]
        )
    return table(
        ["Tier", "Scale", "Subjects/group", "Groups", "Truth outside 95% LR region"],
        ["---", "---", "---", "---", "---"],
        rows,
    )


def multistart_block(sweep):
    tier = next(t for t in sweep["tiers"] if t["tier"] == 2)
    clauses = []
    for s_ in tier["scales"]:
        ok = [g for g in s_["groups"] if g["status"] == "success" and g["objective_at_truth"] is not None]
        below = sum(1 for g in ok if g["objective_at_truth"] < g["best_objective"] - 1e-9)
        clauses.append(f"{below} of {len(ok)} at {s_['scale']}x")
    return (
        "In the design-scaling sweep every fit starts from truth, and truth's NLL is below the refit's on "
        + ", ".join(clauses) + " Tier 2 groups."
    )


def bias_curve(sweep, tier_number, parameter):
    tier = next(t for t in sweep["tiers"] if t["tier"] == tier_number)
    truth = tier["truth"][parameter]
    rows = []
    for s in tier["scales"]:
        values = [100 * (g["estimates"][parameter] - truth) / truth for g in s["groups"] if g["status"] == "success"]
        mean = statistics.mean(values)
        t = mean / (statistics.stdev(values) / math.sqrt(len(values)))
        rows.append((s["subjects_per_group"], mean, t, len(values)))
    return rows


def sigma_prop_block(sweep):
    rows = bias_curve(sweep, 2, "SIGMA_PROP")
    return table(
        ["Subjects/group"] + [str(r[0]) for r in rows],
        ["---"] + ["---:"] * len(rows),
        [["bias"] + [f"{r[1]:+.1f}%" for r in rows], ["t-statistic"] + [f"{r[2]:.1f}" for r in rows]],
    )


def sigma_prop_text(sweep):
    tier = next(t for t in sweep["tiers"] if t["tier"] == 2)
    last = len(tier["scales"]) - 1
    tvals = {}
    for p in tier["truth"]:
        if tier["truth"][p] != 0:
            tvals[p] = bias_curve(sweep, 2, p)
    ranked = sorted(tvals.items(), key=lambda kv: -abs(kv[1][last][2]))
    first, second = ranked[0], ranked[1]
    omega = tvals["omega_variance[ETA_V]"]
    return (
        f"At the largest scale ({omega[last][0]} subjects/group) {code(first[0])} has |t| = "
        f"{abs(first[1][last][2]):.1f} and bias {first[1][last][1]:+.1f}%; the next largest is "
        f"{code(second[0])} at |t| = {abs(second[1][last][2]):.1f}. For comparison "
        f"`omega_variance[ETA_V]` goes from {omega[0][1]:+.1f}% (t = {omega[0][2]:.1f}) at "
        f"{omega[0][0]} subjects/group to {omega[last][1]:+.1f}% (t = {omega[last][2]:.1f}) at "
        f"{omega[last][0]}."
    )


# ------------------------------------------------------------------------- Rtr against NaturalGradient


def ng_rtr_block(harness, ng):
    header = ["Metric"]
    rows = [["converged"], ["mean runtime/replicate"], ["mean iterations"]]
    for number in (0, 1, 2):
        old, new = tier_of(ng, number), tier_of(harness, number)
        header += [f"Tier {number} `NaturalGradient`", f"Tier {number} `Rtr`"]
        n = len(old["replicates"])
        rows[0] += [f"{converged(old)}/{n}", f"{converged(new)}/{len(new['replicates'])}"]
        o, c = statistics.mean(runtime_ms(old)), statistics.mean(runtime_ms(new))
        rows[1] += [f"{o:.0f} ms", f"{c:.0f} ms ({o / c:.1f}x faster)"]
        rows[2] += [f"{statistics.mean(iterations(old)):.1f}", f"{statistics.mean(iterations(new)):.1f}"]
    return table(header, ["---"] * len(header), rows)


def ng_rtr_text(harness, ng):
    bias_gap, cover_gap = 0.0, 0.0
    for number in (0, 1, 2):
        old, new = tier_of(ng, number), tier_of(harness, number)
        ob, nb = mean_abs_bias(old), mean_abs_bias(new)
        bias_gap = max([bias_gap] + [abs(ob[p] - nb[p]) for p in ob if p in nb])
        oc, nc = coverage_rate(old, "covered_95_empirical"), coverage_rate(new, "covered_95_empirical")
        cover_gap = max([cover_gap] + [abs(oc[p] - nc[p]) for p in oc if p in nc])
    tier1 = tier_of(ng, 1)
    at_cap = sum(1 for r in tier1["replicates"] if r.get("iterations") is not None and r["iterations"] >= 250)
    n1 = len(tier1["replicates"])
    return (
        f"Across Tiers 0 to 2 the two runs' mean absolute relative bias differs by at most "
        f"{bias_gap:.2f} percentage points for any parameter, and their empirical-draw coverage by at most "
        f"{100 * cover_gap:.1f} points. `NaturalGradient` leaves Tier 1 at its 250-iteration cap on "
        f"{at_cap}/{n1} replicates ({pct(at_cap / n1, 0)}), `Rtr` at a mean of "
        f"{statistics.mean(iterations(tier_of(harness, 1))):.1f} iterations."
    )


def tier6_block(harness, ng6):
    old, new = tier_of(ng6, 6), tier_of(harness, 6)
    ob, nb = mean_abs_bias(old), mean_abs_bias(new)
    ow, nw = coverage_rate_success(old, "covered_95"), coverage_rate_success(new, "covered_95")
    ne = coverage_rate_success(new, "covered_95_empirical")

    def pair(first, second, a, fmt):
        return f"{fmt(a[first])} / {fmt(a[second])}"

    def bias(a, x, y):
        return f"{a[x]:.1f}% / {a[y]:.1f}%"

    def cov(a, names):
        return " / ".join(pct(a[n]) for n in names)

    four = ["KA", "V", "VMAX", "KM"]
    n_old, n_new = len(successes(old)), len(successes(new))
    it_old, it_new = iterations(old), iterations(new)
    rt_old, rt_new = runtime_ms(old), runtime_ms(new)
    rows = [
        ["converged", f"{converged(old)}/{n_old}", f"{converged(new)}/{n_new}"],
        ["iterations (mean, range)", f"{statistics.mean(it_old):.1f} ({min(it_old)}-{max(it_old)})",
         f"{statistics.mean(it_new):.1f} ({min(it_new)}-{max(it_new)})"],
        ["runtime/replicate (mean, range)",
         f"{statistics.mean(rt_old) / 1000:.1f} s ({min(rt_old) / 1000:.1f}-{max(rt_old) / 1000:.1f} s)",
         f"{statistics.mean(rt_new) / 1000:.1f} s ({min(rt_new) / 1000:.1f}-{max(rt_new) / 1000:.1f} s)"],
        ["`KA` / `V` mean absolute bias", bias(ob, "KA", "V"), bias(nb, "KA", "V")],
        ["`VMAX` / `KM` mean absolute bias", bias(ob, "VMAX", "KM"), bias(nb, "VMAX", "KM")],
        ["`SIGMA_ADD` / omega mean absolute bias",
         bias(ob, "SIGMA_ADD", "omega_variance[ETA_VMAX]"), bias(nb, "SIGMA_ADD", "omega_variance[ETA_VMAX]")],
        ["`KA` / `V` / `VMAX` / `KM` 95% coverage, Wald", cov(ow, four), cov(nw, four)],
        ["`KA` / `V` / `VMAX` / `KM` 95% coverage, empirical draws", "not reported by that run", cov(ne, four)],
        ["smallest `VMAX` / `KM` estimate (fraction of truth)",
         f"{smallest_fraction(old, 'VMAX'):.2g} / {smallest_fraction(old, 'KM'):.2g}",
         f"{smallest_fraction(new, 'VMAX'):.2g} / {smallest_fraction(new, 'KM'):.2g}"],
        ["Laplace-vs-quadrature error (mean)", f"{quadrature_error(old):.1f} (before the oracle fix of #161)",
         f"{quadrature_error(new):.4f}"],
    ]
    return table(
        ["Metric", f"`NaturalGradient` (n = {n_old} of {len(old['replicates'])} successful)",
         f"`Rtr` (n = {n_new})"],
        ["---", "---", "---"],
        rows,
    )


def coverage_rate_success(tier, field):
    """Coverage over the successful replicates only (the denominator the Tier 6 comparison states)."""
    values = {}
    for record in successes(tier):
        for entry in record["per_parameter"]:
            if entry.get(field) is not None:
                values.setdefault(entry["parameter"], []).append(bool(entry[field]))
    return {p: sum(v) / len(v) for p, v in values.items()}


def tier6_text(harness, verification):
    tier = tier_of(harness, 6)
    wald = coverage_rate(tier, "covered_95")
    check = checks_by_name(verification)["tier6_false_convergence_rate_bounded"]
    return (
        f"The `Rtr` fits' Wald coverage ranges from {pct(min(wald.values()))} to {pct(max(wald.values()))} "
        f"across the {len(wald)} parameters, and {check['false_convergences']}/{check['total_successful']} "
        "fits are false convergences."
    )


def smallest_fraction(tier, parameter):
    values = [e["estimate"] for r in successes(tier) for e in r["per_parameter"] if e["parameter"] == parameter]
    return min(values) / tier["truth"][parameter]


# ---------------------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "calibration_ladder"
    harness = load(layer, "calibration_ladder_full.json")
    verification = load(layer, "calibration_ladder_verification_full.json")
    audit = load(layer, "optimum_audit_full.json")
    summary = load(layer, "optimum_audit_full_summary.json")
    exact = load(layer, "optimum_audit_tier0_exact.json")
    scaling = load(layer, "design_scaling_summary.json")
    sweep = load(layer, "design_scaling_full.json")
    ng = load(layer, f"calibration_ladder_full_{NG_TIERS_012}.json")
    ng6 = load(layer, f"calibration_ladder_full_{NG_TIER6}.json")
    render(
        layer / "README.md",
        {
            "cl-verdict": verdict_block(verification),
            "cl-scale": scale_block(harness),
            "cl-results": results_block(harness, verification),
            "cl-wald": wald_block(harness, verification),
            "cl-interval-independence": interval_independence_block(verification),
            "cl-gap": gap_block(harness, verification),
            "cl-tier0-exact": tier0_exact_block(exact, harness),
            "cl-omega-bias": omega_bias_block(harness),
            "cl-audit-status": audit_status_block(audit, summary, harness, ng),
            "cl-minimum": minimum_block(audit, summary),
            "cl-three-summary": three_summary_block(audit),
            "cl-three": three_block(audit, harness, ng),
            "cl-current": current_block(audit, harness),
            "cl-lr": lr_block(summary),
            "cl-scaling": scaling_block(scaling),
            "cl-multistart": multistart_block(sweep),
            "cl-sigma-prop": sigma_prop_block(sweep),
            "cl-sigma-prop-text": sigma_prop_text(sweep),
            "cl-ng-rtr": ng_rtr_block(harness, ng),
            "cl-ng-rtr-text": ng_rtr_text(harness, ng),
            "cl-tier6": tier6_block(harness, ng6),
            "cl-tier6-text": tier6_text(harness, verification),
        },
        args.check,
        "python3 validation/scripts/render_calibration_ladder.py",
    )


if __name__ == "__main__":
    main()
