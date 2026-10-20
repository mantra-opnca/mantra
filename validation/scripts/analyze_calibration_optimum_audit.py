#!/usr/bin/env python3
"""Issue #162: is truth the finite-sample optimum, and is its NLL gap to the fit calibrated?

Reads `calibration_ladder_optimum_audit.rs`'s output (and, optionally, Tier 0's exact oracle from
`audit_calibration_optimum_tier0.py`) and reports per tier:

- dataset identity: the objective re-evaluated at the harness's reported estimates must reproduce
  the report's `objective` (otherwise nothing below is about the harness's fits);
- minimum check: how far `Rtr` continued from the harness point could still lower the objective;
- whether NLL(truth) is ever *below* the fit (a red flag for the optimizer or objective);
- the likelihood-ratio statistic LR = 2 * (NLL(truth) - NLL(minimum)) against chi^2_p, p = number
  of estimated parameters: mean, KS test, upper quantiles, and the fraction of replicates whose
  truth falls *outside* the 95% likelihood-ratio region (nominal 5%, Wilson CI and exact binomial
  test). A calibrated objective/design gives ~5%; materially more means the example case itself
  does not recover truth at nominal rates, independently of the optimizer;
- how that relates to the harness's per-parameter `covered_95_empirical` misses.

Usage:
    python3 validation/scripts/analyze_calibration_optimum_audit.py . \
        [--audit validation/calibration_ladder/reports/optimum_audit_full.json] \
        [--report validation/calibration_ladder/reports/calibration_ladder_full.json] \
        [--tier0 validation/calibration_ladder/reports/optimum_audit_tier0_exact.json] \
        [--output validation/calibration_ladder/reports/optimum_audit_full_summary.json]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

IDENTITY_TOLERANCE = 1e-5


def wilson(successes, n, z=1.959964):
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def lr_calibration(lr, p):
    lr = np.asarray(lr)
    n = len(lr)
    critical = stats.chi2(p).ppf(0.95)
    outside = int((lr > critical).sum())
    return {
        "n": n,
        "p": p,
        "mean": round(float(lr.mean()), 4),
        "expected_mean": p,
        "mean_ratio_to_p": round(float(lr.mean() / p), 4),
        "ks_pvalue_vs_chi2_p": float(stats.kstest(lr, stats.chi2(p).cdf).pvalue),
        "quantiles": {
            q: {"observed": round(float(np.quantile(lr, q)), 3),
                "chi2_p": round(float(stats.chi2(p).ppf(q)), 3)}
            for q in (0.5, 0.9, 0.95, 0.99)
        },
        "truth_outside_95_lr_region": outside,
        "truth_outside_95_lr_region_fraction": round(outside / n, 4),
        "truth_outside_wilson": wilson(outside, n),
        "binomial_pvalue_vs_0.05": float(stats.binomtest(outside, n, 0.05).pvalue),
    }


def analyze_tier(tier, report_tier):
    report_by_rep = {r["replicate"]: r for r in report_tier["replicates"]}
    records = [r for r in tier["replicates"] if r["status"] == "success"]
    out = {"tier": tier["tier"], "name": tier["name"], "audited": len(tier["replicates"]),
           "with_harness_fit": len(records),
           "not_audited": {r["replicate"]: r["status"] for r in tier["replicates"]
                           if r["status"] != "success"}}

    identity = [abs(r["objective_at_harness_point"] - r["harness_objective"])
                for r in records if r["objective_at_harness_point"] is not None]
    out["dataset_identity"] = {
        "evaluated": len(identity),
        "evaluation_failures": sum(r["objective_at_harness_point"] is None for r in records),
        "max_abs_objective_difference": max(identity) if identity else None,
        "count_above_tolerance": sum(d > IDENTITY_TOLERANCE for d in identity),
        "tolerance": IDENTITY_TOLERANCE,
    }

    improvements, polish_failures, truth_failures = [], 0, 0
    lr, lr_harness, truth_below_fit, uncovered_lr, covered_lr = [], [], 0, [], []
    for record in records:
        polish = record["rtr_polish"]
        harness = record["harness_objective"]
        minimum = harness
        if polish["status"] == "success":
            improvements.append(polish["improvement_over_harness"])
            minimum = min(harness, polish["objective"])
        else:
            polish_failures += 1
        truth = record["objective_at_truth"]
        if truth is None:
            truth_failures += 1
            continue
        if truth < minimum - 1e-6:
            truth_below_fit += 1
        lr.append(2.0 * (truth - minimum))
        lr_harness.append(2.0 * (truth - harness))
        per_parameter = report_by_rep[record["replicate"]]["per_parameter"]
        missed = any(q.get("covered_95_empirical") is False for q in per_parameter)
        (uncovered_lr if missed else covered_lr).append(lr[-1])

    improvements = np.array(improvements)
    out["minimum_check_rtr_from_harness_point"] = {
        "failures": polish_failures,
        "max_improvement": float(improvements.max()),
        "median_improvement": float(np.median(improvements)),
        "count_gt_1e-3": int((improvements > 1e-3).sum()),
        "count_gt_1e-2": int((improvements > 1e-2).sum()),
        "count_gt_0.1": int((improvements > 0.1).sum()),
    }
    p = len(tier["truth"])
    out["truth_objective_evaluation_failures"] = truth_failures
    out["truth_nll_below_fit_minimum"] = truth_below_fit
    out["lr_at_minimum"] = lr_calibration(lr, p)
    out["lr_at_harness_point"] = lr_calibration(lr_harness, p)
    out["lr_by_harness_coverage"] = {
        "replicates_missing_any_parameter": len(uncovered_lr),
        "mean_lr_missing_any": round(float(np.mean(uncovered_lr)), 3) if uncovered_lr else None,
        "replicates_covering_all": len(covered_lr),
        "mean_lr_covering_all": round(float(np.mean(covered_lr)), 3) if covered_lr else None,
    }
    return out


def tier0_summary(path):
    tier0 = json.loads(path.read_text())
    records = tier0["replicates"]
    lr = [2.0 * (r["nll_truth"] - r["exact_min_nll"]) for r in records]
    summary = {
        "tier": 0,
        "name": tier0["tier"],
        "source": "exact closed-form oracle (audit_calibration_optimum_tier0.py)",
        "truth_nll_below_fit_minimum": tier0["summary"]["truth_nll_below_exact_minimum"],
        "mantra_nll_gap_to_exact_minimum_max": tier0["summary"]["exact_nll_gap_at_mantra_estimate"]["max"],
        "lr_at_minimum": lr_calibration(lr, len(tier0["truth"])),
    }
    reference = tier0["summary"]["parametric_reference"]
    if "lr_truth_outside_95_region" in reference:
        summary["parametric_expected_truth_outside_95_lr_region"] = reference["lr_truth_outside_95_region"]
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", default="validation/calibration_ladder/reports/optimum_audit_full.json")
    parser.add_argument("--report", default="validation/calibration_ladder/reports/calibration_ladder_full.json")
    parser.add_argument("--tier0", default="validation/calibration_ladder/reports/optimum_audit_tier0_exact.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    audit = json.loads((args.root / args.audit).read_text())
    report = json.loads((args.root / args.report).read_text())
    tiers = []
    tier0_path = args.root / args.tier0
    if tier0_path.exists():
        tiers.append(tier0_summary(tier0_path))
    for tier in audit["tiers"]:
        report_tier = next(t for t in report["tiers"] if t["tier"] == tier["tier"])
        tiers.append(analyze_tier(tier, report_tier))
    text = json.dumps({"issue": 162, "audit": args.audit, "report": args.report,
                       "tiers": tiers}, indent=2)
    print(text)
    if args.output:
        (args.root / args.output).write_bytes((text + "\n").encode())


if __name__ == "__main__":
    main()
