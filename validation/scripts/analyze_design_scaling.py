#!/usr/bin/env python3
"""Issue #162: does a parameter's SD/SE-ratio and coverage anomaly shrink with design size?

Reads `calibration_ladder_design_scaling.rs`'s output and reports, per tier/scale/parameter:

- empirical SD of estimates across that scale's independent groups, divided by their mean
  reported SE (the same diagnostic `verify_calibration_ladder.py`'s `empirical_sd_vs_reported_se`
  uses at the baseline scale, now tracked as a curve over subject count);
- empirical draw-based coverage (Wilson CI) at that scale;
- the truth-vs-fit likelihood-ratio calibration (mean LR/p, truth-outside-95%-region fraction)
  from the *pooled* per-group NLL-at-truth/NLL-at-fit values, mirroring
  `analyze_calibration_optimum_audit.py`'s statistic but built from this script's own groups;
- at the largest scale (closest to the asymptotic/pooled-bias limit), the z-scores directly.

A ratio/coverage that moves toward 1.0/95% as scale grows is finite-sample noise; one that stays
put (e.g. Tier 2's `SIGMA_PROP`, ratio ~1.3 at baseline) is a persistent SE-construction issue for
that parameter, independent of sample size.

Usage:
    python3 validation/scripts/analyze_design_scaling.py . \
        [--inputs validation/calibration_ladder/reports/design_scaling_full.json \
                  validation/calibration_ladder/reports/design_scaling_tier6.json] \
        [--output validation/calibration_ladder/reports/design_scaling_summary.json]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


def wilson(successes, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(centre - half, 4), round(centre + half, 4)]


def analyze_tier(tier):
    truth = tier["truth"]
    p = len(truth)
    out = {"tier": tier["tier"], "name": tier["name"], "optimizer": tier["optimizer"], "scales": []}
    for scale_block in tier["scales"]:
        scale = scale_block["scale"]
        groups = [g for g in scale_block["groups"] if g["status"] == "success"]
        n_groups = len(groups)
        entry = {
            "scale": scale,
            "subjects_per_group": scale_block["subjects_per_group"],
            "groups": n_groups,
            "groups_failed": len(scale_block["groups"]) - n_groups,
            "parameters": {},
        }

        lr = []
        for group in groups:
            if group["objective_at_truth"] is None:
                continue
            lr.append(2.0 * (group["objective_at_truth"] - group["best_objective"]))
        if lr:
            lr = np.array(lr)
            critical = stats.chi2(p).ppf(0.95)
            outside = int((lr > critical).sum())
            entry["lr_calibration"] = {
                "n": len(lr), "p": p, "mean_ratio_to_p": round(float(lr.mean() / p), 4),
                "truth_outside_95_lr_region_fraction": round(outside / len(lr), 4),
                "truth_outside_wilson": wilson(outside, len(lr)),
            }

        for parameter in sorted(truth):
            estimates, ses, zs, covered = [], [], [], []
            for group in groups:
                u = group.get("uncertainty", {})
                if u.get("status") != "success":
                    continue
                match = next((q for q in u["per_parameter"] if q["parameter"] == parameter), None)
                if match is None:
                    continue
                estimates.append(match["estimate"])
                ses.append(match["standard_error"])
                zs.append(match["z_score"])
                if match.get("covered_95_empirical") is not None:
                    covered.append(bool(match["covered_95_empirical"]))
            if len(estimates) < 2:
                continue
            estimates = np.array(estimates)
            n = len(covered)
            entry["parameters"][parameter] = {
                "n": len(estimates),
                "sd_vs_mean_se_ratio": round(float(estimates.std(ddof=1) / np.mean(ses)), 4),
                "mean_z_score": round(float(np.mean(zs)), 4),
                "sd_of_z_score": round(float(np.std(zs, ddof=1)), 4),
                **({"empirical_coverage_95": round(sum(covered) / n, 4),
                    "empirical_coverage_wilson": wilson(sum(covered), n)} if n else {}),
            }
        out["scales"].append(entry)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--inputs", nargs="+",
        default=[
            "validation/calibration_ladder/reports/design_scaling_full.json",
            "validation/calibration_ladder/reports/design_scaling_tier6.json",
        ],
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    tiers = []
    for input_path in args.inputs:
        path = args.root / input_path
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for tier in data["tiers"]:
            tiers.append(analyze_tier(tier))

    text = json.dumps({"issue": 162, "inputs": args.inputs, "tiers": tiers}, indent=2)
    print(text)
    if args.output:
        (args.root / args.output).write_bytes((text + "\n").encode())


if __name__ == "__main__":
    main()
