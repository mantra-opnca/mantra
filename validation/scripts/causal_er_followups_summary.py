"""The tables of the issue #338 follow-up study, from `followups/reports/study[_smoke].json`.

Bias and RMSE are against each replicate's own interventional truth, in percentage points; a
replicate whose stage failed is counted in its denominator and in no average. Writes
`followups/reports/summary[_smoke].json`.

    uv run python3 validation/scripts/causal_er_followups_summary.py . --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402


def stats(errors):
    e = np.array([x for x in errors if x is not None and np.isfinite(x)], dtype=float)
    if e.size == 0:
        return {"n": 0, "bias": None, "bias_se": None, "rmse": None}
    return {
        "n": int(e.size),
        "bias": float(np.mean(e)),
        "bias_se": float(np.std(e, ddof=1) / np.sqrt(e.size)) if e.size > 1 else None,
        "rmse": float(np.sqrt(np.mean(e ** 2))),
    }


def errors(reps, get_estimate, get_truth):
    out = []
    for r in reps:
        try:
            est, truth = get_estimate(r), get_truth(r)
        except (KeyError, TypeError):
            continue
        if est is None or truth is None:
            continue
        out.append(100.0 * (est - truth))
    return out


def dynamic(reps):
    rows = {}
    for regime in ("e2_hold", "e2_step", "dose_hold", "dose_half"):
        rows[regime] = {
            "mantra": stats(errors(reps, lambda r: r["mantra"][regime], lambda r: r["truth"][regime])),
            "fired_mean": float(np.mean([np.mean(r["fired"][regime]) for r in reps if "fired" in r and regime in r["fired"]]))
            if any("fired" in r and regime in r["fired"] for r in reps) else None,
        }
        if regime.startswith("e2"):
            rows[regime]["oracle"] = stats(errors(reps, lambda r: r["oracle"][regime], lambda r: r["truth"][regime]))
            rows[regime]["mutant_rule_before_draw"] = stats(
                errors(reps, lambda r: r["mutant_rule_before_draw"][regime], lambda r: r["truth"][regime]))
            rows[regime]["mantra_minus_oracle"] = stats(errors(reps, lambda r: r["mantra"][regime], lambda r: r["oracle"][regime]))
    return rows


def competing(reps):
    rows = {}
    for level in ("1.0", "2.0"):
        rows[level] = {
            "total_effect": stats(errors(reps, lambda r: r["mantra"]["total_effect"][level], lambda r: r["truth"][level]["total_effect"])),
            "competing": stats(errors(reps, lambda r: r["mantra"]["competing"][level], lambda r: r["truth"][level]["competing"])),
            "cde": stats(errors(reps, lambda r: r["mantra"]["cde"][level], lambda r: r["truth"][level]["cde"])),
            "blind_as_total": stats(errors(reps, lambda r: r["mantra"]["blind"][level], lambda r: r["truth"][level]["total_effect"])),
            "blind_as_cde": stats(errors(reps, lambda r: r["mantra"]["blind"][level], lambda r: r["truth"][level]["cde"])),
            "oracle_total": stats(errors(reps, lambda r: r["oracle"][level]["total_effect"], lambda r: r["truth"][level]["total_effect"])),
            "mutant_blind_as_total": stats(errors(reps, lambda r: r["mutant_blind"][level], lambda r: r["truth"][level]["total_effect"])),
            "mantra_minus_oracle": stats(errors(reps, lambda r: r["mantra"]["total_effect"][level], lambda r: r["oracle"][level]["total_effect"])),
        }
    return rows


def censoring(reps, tipping):
    out = {}
    for mechanism in ("mar", "mnar"):
        recs = [r["mechanisms"][mechanism] | {"truth": r["truth"]} for r in reps if mechanism in r.get("mechanisms", {})]
        rows = {"dropped_mean": float(np.mean([m["dropped"] for m in recs])) if recs else None}
        for level in ("1.0", "2.0"):
            rows[level] = {
                "weighted": stats(errors(recs, lambda m: m["weighted"][level], lambda m: m["truth"][level])),
                "unweighted": stats(errors(recs, lambda m: m["unweighted"][level], lambda m: m["truth"][level])),
                "oracle_weighted": stats(errors(recs, lambda m: m["oracle_weighted"][level], lambda m: m["truth"][level])),
                "oracle_unweighted": stats(errors(recs, lambda m: m["oracle_unweighted"][level], lambda m: m["truth"][level])),
                "mantra_minus_oracle": stats(errors(recs, lambda m: m["weighted"][level], lambda m: m["oracle_weighted"][level])),
                "tipping": {str(d): stats(errors(recs, lambda m, d=d: m["tipping"][str(float(d))][level], lambda m: m["truth"][level]))
                            for d in tipping},
            }
            brackets = []
            for m in recs:
                try:
                    values = [m["tipping"][str(float(d))][level] for d in tipping]
                except KeyError:
                    continue
                brackets.append(min(values) <= m["truth"][level] <= max(values))
            rows[level]["range_brackets_truth"] = float(np.mean(brackets)) if brackets else None
        out[mechanism] = rows
    return out


def doubly_robust(reps, methods, arms):
    rows = {}
    for method in methods:
        rows[method] = {}
        for arm in arms:
            e = errors(reps, lambda r: r["mantra"][method][arm], lambda r: r["truth"][arm])
            est = [r["mantra"][method][arm] for r in reps if method in r.get("mantra", {}) and arm in r["mantra"][method]]
            ic = [r["ic_se"][method][arm] for r in reps if method in r.get("ic_se", {}) and arm in r["ic_se"][method]]
            rows[method][arm] = stats(e) | {
                "empirical_sd": float(np.std(est, ddof=1)) if len(est) > 1 else None,
                "mean_ic_se": float(np.mean(ic)) if ic else None,
            }
    oracle = {}
    keys = sorted({k for r in reps for k in r.get("oracle", {})})
    for key in keys:
        oracle[key] = {arm: stats(errors(reps, lambda r: r["oracle"][key][arm], lambda r: r["truth"][arm])) for arm in arms}
    agreement = {
        "aipw_bin": {arm: stats(errors(reps, lambda r: r["mantra"]["aipw_bin"][arm], lambda r: r["oracle"]["aipw_correct"][arm])) for arm in ("1.0", "1.5")},
        "tmle_bin": {arm: stats(errors(reps, lambda r: r["mantra"]["tmle_bin"][arm], lambda r: r["oracle"]["tmle_correct"][arm])) for arm in ("1.0", "1.5")},
        "tmle_shift": {arm: stats(errors(reps, lambda r: r["mantra"]["tmle_shift"][arm], lambda r: r["oracle"]["tmle_correct"][arm])) for arm in ("up", "down")},
    }
    return {"mantra": rows, "oracle": oracle, "mantra_minus_oracle": agreement}


def joint(arm):
    out = {}
    weak = arm.get("weak", [])
    out["weak"] = {
        "replicates": len(weak),
        "joint_fit_converged": sum(bool(r.get("joint_converged")) for r in weak),
        "events_mean": float(np.mean([r["events"] for r in weak])) if weak else None,
        "joint_seconds_mean": float(np.mean([r["joint_seconds"] for r in weak])) if weak else None,
    }
    for level in ("1.0", "2.0"):
        out["weak"][level] = {
            "joint": stats(errors(weak, lambda r: r["joint"][level], lambda r: r["truth"][level])),
            "two_step": stats(errors(weak, lambda r: r["two_step"]["1"]["acerc"][level], lambda r: r["truth"][level])),
            "oracle_joint": stats(errors(weak, lambda r: r["oracle_joint"][level], lambda r: r["truth"][level])),
            "mutant_typical_subject": stats(errors(weak, lambda r: r["mutant_typical_subject"][level], lambda r: r["truth"][level])),
            "mantra_minus_oracle": stats(errors(weak, lambda r: r["joint"][level], lambda r: r["oracle_joint"][level])),
            "mean_mc_se": float(np.mean([r["joint_mc_se"][level] for r in weak if "joint_mc_se" in r])) * 100 if any("joint_mc_se" in r for r in weak) else None,
        }
    rich = arm.get("rich", [])
    out["rich"] = {"replicates": len(rich)}
    for level in ("1.0", "2.0"):
        out["rich"][level] = {"joint": stats(errors(rich, lambda r: r["joint"][level], lambda r: r["truth"][level]))}
        for width in ("1", "0.5", "0.25"):
            out["rich"][level][f"two_step_w{width}"] = stats(
                errors(rich, lambda r, w=width: r["two_step"][w]["acerc"][level], lambda r: r["truth"][level]))
            out["rich"][level][f"two_step_w{width}_minus_joint"] = stats(
                errors(rich, lambda r, w=width: r["two_step"][w]["acerc"][level], lambda r: r["joint"][level]))
    return out


def denominators(study):
    out = {}
    for name, arm in study["arms"].items():
        reps = arm if isinstance(arm, list) else [r for sub in arm.values() for r in sub]
        failed = [r["failures"] for r in reps if r.get("failures")]
        out[name] = {"requested": len(reps), "with_failed_stage": len(failed),
                     "oracle_failed": sum("oracle_failure" in r for r in reps), "failures": failed}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root)
    reports = root / "validation/causal_er/followups/reports"
    study = json.loads(evidence_tier.report_path(reports, "study", args.mode).read_text())
    tipping = [-2.0, -1.0, 0.0, 1.0, 2.0]
    summary = {"mode": args.mode, "tier": study["tier"], "denominators": denominators(study), "arms": {}}
    arms = study["arms"]
    if "dynamic" in arms:
        summary["arms"]["dynamic"] = dynamic(arms["dynamic"])
    if "competing" in arms:
        summary["arms"]["competing"] = competing(arms["competing"])
    if "censoring" in arms:
        summary["arms"]["censoring"] = censoring(arms["censoring"], tipping)
    if "doubly_robust" in arms:
        summary["arms"]["doubly_robust"] = doubly_robust(
            arms["doubly_robust"],
            ("aipw_bin", "tmle_bin", "tmle_bin_misspecified", "aipw_shift", "tmle_shift", "tmle_shift_crossfit"),
            ("1.0", "1.5", "up", "down"))
        summary["arms"]["doubly_robust"]["bin_misses"] = study.get("bin_misses")
    if "joint" in arms:
        summary["arms"]["joint"] = joint(arms["joint"])
    summary["seconds"] = study.get("seconds")
    evidence_provenance.stamp(summary, root)
    out = evidence_tier.report_path(reports, "summary", args.mode)
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
