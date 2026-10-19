#!/usr/bin/env python3
"""Calibration summary, MANTRA vs FeRx (issue #23). Usage: summarize_ferx_calibration.py REPO_ROOT

Reads `validation/ferx/reports/calibration/<scenario>.rows.jsonl` (one immutable row per replicate x generator x fitter,
written by `run_ferx_calibration.py`) and writes `validation/ferx/reports/calibration_summary.json`.

Two populations are reported for every (scenario, generator, fitter, parameter), as the issue requires:

- **unconditional**: every replicate is in the denominator. A fit that errored, timed out or produced no estimate counts as a
  failure and, for coverage, as a miss. Bias/RMSE are over the replicates that produced an estimate (there is nothing to
  average for the others), and `n_estimate / n_total` says how many that is.
- **successful-only**: the fit reported convergence, did not end on a boundary, and its re-scored objective is within the
  wrong-mode threshold of the better fit of the same dataset.

Monte Carlo uncertainty: bias has a standard error of sd/sqrt(n); RMSE one of sqrt(var(e^2) / (4 n MSE)) (delta method);
coverage a Wilson interval; the SD/SE ratio a delta-method interval from the replicate SD. Failures are inventoried by class.
Coverage uses a normal 95% interval on the natural scale, estimate +/- 1.96 SE, with MANTRA's geometric standard deviation and
FeRx's covariance-step SE; omega SEs are MANTRA-only (FeRx's omega SE is on a different scale and is not compared).
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]).resolve()
ferx = root / "validation/ferx"
calib = Path(sys.argv[2]) if len(sys.argv) > 2 else ferx / "reports/calibration"  # an alternative directory is for previews
summary_path = Path(sys.argv[3]) if len(sys.argv) > 3 else ferx / "reports/calibration_summary.json"
Z = 1.959963984540054


def wilson(k, n, z=Z):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def moments(errors):
    e = np.asarray(errors, dtype=float)
    n = len(e)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "bias": float(e.mean()), "rmse": float(math.sqrt((e**2).mean())), "median_abs_error": float(np.median(np.abs(e)))}
    out["bias_mcse"] = float(e.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    mse = (e**2).mean()
    out["rmse_mcse"] = float(math.sqrt(((e**2).var(ddof=1)) / (4 * n * mse))) if n > 1 and mse > 0 else None
    return out


def failure_class(r):
    if r["status"] != "ok":
        reason = r.get("failure_reason", "")
        return "timeout" if reason.startswith("timeout") else "fit_error"
    if not r["converged"]:
        return "not_converged"
    if r.get("boundary"):
        return "boundary"
    if r.get("worse_mode"):
        return "worse_mode"
    return None


def stats_for(rows, name, truth):
    """Statistics of one parameter over `rows` (each with estimates/se), unconditional and successful-only."""
    have = [r for r in rows if r["status"] == "ok" and name in r["estimates"]]
    ok = [r for r in have if failure_class(r) is None]
    out = {"truth": truth, "n_total": len(rows)}
    for label, subset in (("all_estimates", have), ("successful_only", ok)):
        err = [r["estimates"][name] - truth for r in subset]
        m = moments(err)
        m["relative_bias_percent"] = 100.0 * m["bias"] / truth if truth and m["n"] else None
        est = np.array([r["estimates"][name] for r in subset])
        with_se = [r for r in subset if r.get("se") and r["se"].get(name) is not None and math.isfinite(r["se"][name])]
        m["empirical_sd"] = float(est.std(ddof=1)) if len(est) > 1 else None
        if with_se and m["empirical_sd"]:
            mean_se = float(np.mean([r["se"][name] for r in with_se]))
            m["mean_reported_se"] = mean_se
            m["sd_over_mean_se"] = m["empirical_sd"] / mean_se
            hits = sum(abs(r["estimates"][name] - truth) <= Z * r["se"][name] for r in with_se)
            m["coverage_95_given_se"] = {"hits": hits, "n": len(with_se), "rate": hits / len(with_se), "wilson": wilson(hits, len(with_se))}
            # MANTRA's report may carry status `warning` (a qualification condition not met) with its SEs; FeRx has no such flag.
            qualified = [r for r in with_se if r.get("uncertainty_status") in (None, "ok")]
            qhits = sum(abs(r["estimates"][name] - truth) <= Z * r["se"][name] for r in qualified)
            m["coverage_95_given_qualified_se"] = ({"hits": qhits, "n": len(qualified), "rate": qhits / len(qualified), "wilson": wilson(qhits, len(qualified))}
                                                   if qualified else None)
            # Unconditional coverage: every replicate of the scenario is in the denominator, so a failed fit, a fit without
            # an estimate or one without a standard error is a miss. Only defined for the all-estimates population.
            if label == "all_estimates":
                m["coverage_95_unconditional"] = {"hits": hits, "n": len(rows), "rate": hits / len(rows), "wilson": wilson(hits, len(rows))}
        out[label] = m
    return out


def main():
    summary = {"schema": "mantra.ferx-calibration-summary/v1", "z": Z, "scenarios": {}}
    for rows_path in sorted(calib.glob("*.rows.jsonl")):
        name = rows_path.name.removesuffix(".rows.jsonl")
        rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
        meta = json.loads((calib / f"{name}.meta.json").read_text())
        truth = rows[0]["truth"]
        sc = {"meta": meta, "cells": [], "failure_inventory": []}
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["generator"], r["fitter"])].append(r)
        for (generator, fitter), g in sorted(groups.items()):
            classes = collections.Counter(failure_class(r) or "success" for r in g)
            same_data = [r for r in g if r["status"] == "ok"]
            cell = {
                "generator": generator, "fitter": fitter, "n_total": len(g), "outcomes": dict(classes),
                "convergence_probability": sum(r["status"] == "ok" and r["converged"] for r in g) / len(g),
                "success_probability": classes["success"] / len(g),
                "se_success_probability": sum(1 for r in g if r["status"] == "ok" and r.get("se")) / len(g) if meta["standard_errors"] else None,
                "qualified_se_probability": (sum(1 for r in g if r["status"] == "ok" and r.get("se") and r.get("uncertainty_status") in (None, "ok")) / len(g)
                                             if meta["standard_errors"] else None),
                "uncertainty_status_counts": dict(collections.Counter(r.get("uncertainty_status") or "n/a" for r in g if r["status"] == "ok")),
                "median_wall_seconds": float(np.median([r["wall_seconds"] for r in g])),
                "median_iterations": float(np.median([r["iterations"] for r in same_data])) if same_data else None,
                "parameters": {p: stats_for(g, p, t) for p, t in truth.items()},
            }
            sc["cells"].append(cell)
            for r in g:
                c = failure_class(r)
                if c:
                    sc["failure_inventory"].append({"generator": generator, "fitter": fitter, "replicate": r["replicate"], "class": c,
                                                    "reason": r.get("failure_reason") or ("; ".join(r["boundary"]) if r.get("boundary") else None) or
                                                    (f"gap {r['gap_to_best_nats']:.3g} nats" if r.get("worse_mode") else "tool reported converged = false")})
        # Same dataset, both fitters: how far apart are the two tools' estimates and re-scored objectives? (successful fits of both.)
        sc["paired"] = []
        for generator in sorted({r["generator"] for r in rows}):
            by_rep = collections.defaultdict(dict)
            for r in rows:
                if r["generator"] == generator:
                    by_rep[r["replicate"]][r["fitter"]] = r
            both = [(d["mantra"], d["ferx"]) for d in by_rep.values() if "mantra" in d and "ferx" in d and failure_class(d["mantra"]) is None and failure_class(d["ferx"]) is None]
            per_param = {}
            for p, t in truth.items():
                diffs = [abs(m["estimates"][p] - f["estimates"][p]) / abs(t) for m, f in both if p in m["estimates"] and p in f["estimates"] and t]
                if diffs:
                    per_param[p] = {"median_abs_difference_over_truth": float(np.median(diffs)), "max_abs_difference_over_truth": float(max(diffs))}
            gaps = [abs(m["rescored_objective"] - f["rescored_objective"]) for m, f in both if m.get("rescored_objective") is not None and f.get("rescored_objective") is not None]
            sc["paired"].append({"generator": generator, "n_replicates": len(by_rep), "n_both_successful": len(both), "per_parameter": per_param,
                                 "median_abs_rescored_objective_difference_nats": float(np.median(gaps)) if gaps else None,
                                 "max_abs_rescored_objective_difference_nats": float(max(gaps)) if gaps else None})
        summary["scenarios"][name] = sc
    summary_path.write_bytes((json.dumps(summary, indent=1) + "\n").encode())
    for name, sc in summary["scenarios"].items():
        for cell in sc["cells"]:
            print(f"{name:32s} gen={cell['generator']:7s} fit={cell['fitter']:6s} n={cell['n_total']} success={cell['success_probability']:.2f} outcomes={cell['outcomes']}")


if __name__ == "__main__":
    main()
