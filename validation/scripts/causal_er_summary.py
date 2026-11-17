"""The tables of the causal exposure-response study (issue #281), from `reports/study[_smoke].json`.

Bias and RMSE are against each replicate's own interventional truth (SI E): the estimate minus the
sampled trial's mean counterfactual risk. A failed replicate is counted in its method's denominator
and in no average. Writes `reports/summary[_smoke].json`.

    uv run python3 validation/scripts/causal_er_summary.py . --mode smoke|full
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

COMPARATORS = [
    "Logistic (Early)", "Logistic (SS)", "Logistic (TAE)",
    "Survival (Early)", "Survival (SS)", "Survival (TAE)",
    "TV Survival", "Adj. TV Survival",
]

# Braniff (2026) Tables 1 and 2 (percentage points), the G-formula rows and the ground truth.
PAPER = {
    "dose": {"truth": {"ATE": 16.58, "R(e=1)": 48.06, "R(e=2)": 64.64},
             "G-formula": {"ATE": (15.32, 5.67, -1.27), "R(e=1)": (47.76, 3.69, -0.30), "R(e=2)": (63.08, 6.02, -1.56)}},
    "pk": {"truth": {"ATE": -15.36, "R(e=1)": 70.79, "R(e=2)": 55.43},
           "G-formula": {"ATE": (-15.04, 5.12, 0.32), "R(e=1)": (70.78, 3.03, -0.01), "R(e=2)": (55.74, 5.43, 0.31)}},
}


def values(rep, source):
    if source == "MANTRA g-formula":
        return rep.get("mantra")
    if source in ("Independent g-formula", "gnls g-formula", "Frozen-mediator mutant", "Current-exposure mutant"):
        key = {"Independent g-formula": "oracle", "gnls g-formula": "oracle_gnls",
               "Frozen-mediator mutant": "mutant_frozen_mediator",
               "Current-exposure mutant": "mutant_current_exposure"}[source]
        return rep.get(key)
    return rep.get("comparators", {}).get(source)


def quantities(v):
    return {"ATE": 100 * (v["2.0"] - v["1.0"]), "R(e=1)": 100 * v["1.0"], "R(e=2)": 100 * v["2.0"]}


def accuracy(reps):
    methods = ["MANTRA g-formula", "Independent g-formula", "gnls g-formula", *COMPARATORS,
               "Frozen-mediator mutant", "Current-exposure mutant"]
    rows = []
    for method in methods:
        errors = {q: [] for q in ("ATE", "R(e=1)", "R(e=2)")}
        estimates = {q: [] for q in errors}
        failed = 0
        for rep in reps:
            v = values(rep, method)
            if v is None:
                failed += 1
                continue
            truth, est = quantities(rep["truth"]), quantities(v)
            for q in errors:
                errors[q].append(est[q] - truth[q])
                estimates[q].append(est[q])
        row = {"method": method, "replicates": len(reps), "failed": failed}
        for q in errors:
            e = np.array(errors[q])
            row[q] = {
                "estimate": float(np.mean(estimates[q])) if e.size else None,
                "bias": float(np.mean(e)) if e.size else None,
                "bias_se": float(np.std(e, ddof=1) / np.sqrt(e.size)) if e.size > 1 else None,
                "rmse": float(np.sqrt(np.mean(e ** 2))) if e.size else None,
            }
        rows.append(row)
    return rows


def truth_means(reps):
    ok = [quantities(r["truth"]) for r in reps]
    return {q: float(np.mean([t[q] for t in ok])) for q in ("ATE", "R(e=1)", "R(e=2)")}


def agreement(reps):
    """MANTRA against the independent g-formula on the same rows, in units of MANTRA's Monte Carlo
    standard error of the difference (both are Monte Carlo estimates with independent streams)."""
    out = {}
    for level in ("1.0", "2.0"):
        d, z = [], []
        for rep in reps:
            if "mantra" not in rep or "oracle" not in rep:
                continue
            diff = rep["mantra"][level] - rep["oracle"][level]
            d.append(100 * diff)
            se = rep["mantra_mc_se"][level]
            z.append(diff / (np.sqrt(2.0) * se))
        out[level] = {
            "mean_difference_pp": float(np.mean(d)),
            "max_abs_difference_pp": float(np.max(np.abs(d))),
            "rms_z": float(np.sqrt(np.mean(np.square(z)))),
            "replicates": len(d),
        }
    return out


def ok(reps):
    return [r for r in reps if r.get("failure") is None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation/causal_er"
    study = json.loads(evidence_tier.report_path(layer / "reports", "study", args.mode).read_text())
    summary = {"schema": "mantra.causal-er-summary/v1", "mode": args.mode, "paper": PAPER,
               "accuracy": {}, "truth": {}, "agreement": {}, "denominators": {}, "extras": {}}
    for scenario, data in study["scenarios"].items():
        reps = data["replicates"]
        good = [r for r in ok(reps) if "oracle" in r]
        summary["accuracy"][scenario] = accuracy(reps)
        summary["truth"][scenario] = truth_means(ok(reps))
        summary["agreement"][scenario] = agreement(good)
        summary["denominators"][scenario] = {
            "requested": len(reps),
            "succeeded": len(ok(reps)),
            "failed": [r["failure"] for r in reps if r.get("failure")],
            "oracle_failed": sum("oracle_failure" in r for r in reps),
        }
        summary["denominators"][scenario]["exposure_rms_error"] = float(
            np.mean([r["exposure_relative_error"]["rms"] for r in ok(reps)])
        )
        summary["denominators"][scenario]["grid_shift_pp"] = {
            str(level): float(np.mean([100 * dict((str(a), b) for a, b in r["grid_shift"])[str(level)] for r in ok(reps)]))
            for level in study["levels"]
        }
    ex = study["extras"]
    nc = ok(ex["no_confounding"])
    summary["extras"]["no_confounding"] = {
        "replicates": len(ex["no_confounding"]),
        "succeeded": len(nc),
        "oracle_failed": sum("oracle_failure" in r for r in ex["no_confounding"]),
        "accuracy": accuracy(nc),
    }
    summary["extras"]["positivity_ladder"] = [
        {
            "gamma_b": step["gamma_b"],
            "replicates": len(step["replicates"]),
            "succeeded": len(ok(step["replicates"])),
            "oracle_failed": sum("oracle_failure" in r for r in step["replicates"]),
            "supported_fraction": {
                str(level): float(np.mean([
                    sum(v in ("supported", "sparse") for v in r["positivity_intervals"][str(level)])
                    / len(r["positivity_intervals"][str(level)])
                    for r in ok(step["replicates"])
                ]))
                for level in study["levels"]
            },
            "bias_pp": {
                level: float(np.mean([100 * (r["mantra"][level] - r["truth"][level]) for r in ok(step["replicates"])]))
                for level in ("1.0", "2.0")
            },
        }
        for step in ex["positivity_ladder"]
    ]
    for name in ("sparse_pk", "missing_and_censored"):
        reps = ex[name]
        summary["extras"][name] = {
            "replicates": len(reps),
            "succeeded": len(ok(reps)),
            "exposure_rms_error": float(np.mean([r["exposure_relative_error"]["rms"] for r in ok(reps)])),
            "accuracy": [row for row in accuracy(ok(reps)) if row["method"] in ("MANTRA g-formula", "Adj. TV Survival")],
            "censored_subjects": int(sum(r["table"]["censored_subjects"] for r in ok(reps))),
            "oracle_failed": sum("oracle_failure" in r for r in reps),
            "excluded_rows": [r["excluded_rows"] for r in ok(reps)][:1],
        }
    summary["extras"]["failed_replicate"] = {
        "replicates": len(ex["failed_replicate"]),
        "failures": [r["failure"] for r in ex["failed_replicate"] if r.get("failure")],
    }
    evidence_provenance.stamp(summary, root)
    out = evidence_tier.report_path(layer / "reports", "summary", args.mode)
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
