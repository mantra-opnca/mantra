#!/usr/bin/env python3
"""Hypothesis-specific critical values from score and likelihood geometry (issue #195): the size study.

`python3 validation/scripts/critical_values_evidence.py . --mode smoke|full` simulates populations
with NumPy under a null (no covariate effect; the shared simulator of `score_study_common.py`),
fits the null with `mantra fit` (the default `Rtr`), and on every replicate screens the weight effect
on clearance (a linear term, one degree of freedom, and a three-knot restricted cubic spline, two
degrees of freedom) two ways: against the exact observed `LaplaceContinuous` Hessian and against the
Laplace expected information's score outer product, each read against the first-order chi-square and
against the weighted chi-square reference of `mantra-information`'s `score_calibration.rs` (with its
subject bootstrap of the weights); the robust statistic beside them; and the candidates fitted
(`confirm`) for the likelihood-ratio statistic, read against the chi-square and against the same
weights.

The predeclared grid is subjects {20, 50, 100} x sampling {3, 7 observations} x clearance
variance {0.04, 0.36} (the nonlinearity axis), `REPLICATES` per cell. Per cell it reports rejection
rates at 0.05 with their Monte Carlo standard errors, the distribution of each reference's critical
value against the cell's offline benchmark (the empirical 95% quantile of the statistic across the
cell's replicates, the simulation answer the analysis-time references try to avoid), the coverage of
the weights' bootstrap interval, and every refused, failed, withheld or unconverged replicate in the
denominators. The null fits' optimization error is separated from the approximation error by
reporting their convergence and nuisance stationarity, and a parameterization control re-fits the
same data with clearance on its log chart. A cost block times what each statistic needs.

The full tier (`just critical-values`, on demand) runs 500 replicates per cell; the smoke tier
(`just validation`) runs 4 replicates of one cell, without the cost block (peak memory is a machine field the drift gate
does not put back), and writes only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import score_study_common as common  # noqa: E402
from score_study_common import RICH, SPARSE, null_model, rate, simulate_population, write_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/critical_values"
FIX, REP = DIR / "fixtures", DIR / "reports"
WORK = ROOT / "target/critical_values" / f"study_{MODE}"
for d in (FIX, REP, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = 4 if SMOKE else 500
ALPHA = 0.05
BOOTSTRAP_DRAWS = 50 if SMOKE else 200
LAPLACE_DRAWS = 5 if SMOKE else 20
CONTROL_REPLICATES = 2 if SMOKE else 10
COST_REPLICATES = 0 if SMOKE else 5

SUBJECTS = [20, 50, 100]
SAMPLING = {"sparse": SPARSE, "rich": RICH}
VARIANCE = {"small": 0.04, "large": 0.36}
CELLS = {f"n{n}_{s}_{v}": {"n": n, "times": SAMPLING[s], "effect": None, "omega_cl": VARIANCE[v],
                           "subjects": n, "sampling": s, "variance": v}
         for n in SUBJECTS for s in SAMPLING for v in VARIANCE}
SMOKE_CELLS = ["n50_rich_small"]
SEED = {name: 195_000 + 1_000 * i for i, name in enumerate(CELLS)}
CONTROL_CELL = "n50_rich_small"
CANDIDATES = {"linear": "CL_i~WT:linear-log", "rcs3": "CL_i~WT:rcs3-log"}
STATISTICS = ["rao_observed_chi", "rao_observed_weighted", "rao_expected_chi", "rao_expected_weighted",
              "robust_chi", "lrt_chi", "lrt_weighted_observed", "lrt_weighted_expected"]


def request(information, reference, confirm, draws=None):
    spline = {"kind": "restricted_cubic_spline", "knots": {"kind": "quantiles", "quantiles": [0.1, 0.5, 0.9]}}
    document = {
        "schema_version": "mantra.covariate-screening-request/v1alpha1",
        "information": information,
        "gate": {"statistic": "information", "alpha": ALPHA, "multiplicity": "none"},
        "candidates": [{"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
                        "forms": [{"kind": "linear", "reference": 70.0}, spline]}],
    }
    if reference:
        document["gate"]["reference"] = {"kind": "weighted_chi_square",
                                         "bootstrap": {"draws": draws or BOOTSTRAP_DRAWS, "seed": 195}}
    if confirm:
        document["confirm"] = {"select": {"kind": "top", "count": 12}, "optimizer": "rtr",
                               "fit": {"max_iterations": 300}}
    return document


def log_chart_model():
    """The null with clearance on its log chart: `CL_i = exp(LCL + ETA_CL)`, LCL a real fixed effect."""
    model = null_model()
    parameters = model["scientific_model"]["parameters"]
    parameters[0] = {"id": "LCL", "value": math.log(3.0), "unit": {"symbol": "1"}, "domain": "real",
                     "role": "structural"}
    individual = model["scientific_model"]["individual_parameters"][0]
    individual["expression"] = {"op": "exp", "arg": {"op": "add", "args": [
        {"op": "fixed", "id": "LCL"}, {"op": "random_effect", "id": "ETA_CL"}]}}
    return model


def run(argv):
    return common.run(MANTRA, argv, ROOT)


def fit_null(work, model, events, label):
    path = work / f"{label}-fit.json"
    result, seconds = run(["fit", str(model), str(events), "--optimizer", "rtr", "--max-iterations", "300",
                           "--no-uncertainty", "--threads", "1", "--output", str(path)])
    if result.returncode != 0:
        return None, {"status": "failed", "error": result.stderr.strip().splitlines()[-1:], "seconds": seconds}
    fitted = json.loads(path.read_text())
    return path, {"status": "converged" if fitted["converged"] else "not_converged",
                  "objective": fitted["objective"], "seconds": seconds}


def screen(work, model, events, fit, label, document):
    req, report = work / f"{label}.request.json", work / f"{label}.report.json"
    write_json(req, document)
    result, seconds = run(["screen-covariates", str(model), str(events), "--fit-result", str(fit),
                           "--request", str(req), "--threads", "1", "--output", str(report)])
    if result.returncode != 0:
        return {"status": "failed", "error": result.stderr.strip().splitlines()[-1:], "seconds": seconds}
    return {"status": "ok", "seconds": seconds, "report": json.loads(report.read_text())}


def information(cell, index):
    return {"observed": {"kind": "observed_hessian"},
            "expected": {"kind": "laplace_expected", "form": "score_outer_product",
                         "draws": {"virtual_subjects": LAPLACE_DRAWS, "seed": SEED[cell] + index},
                         "conditional_hessian_flag_below": 0.3}}


def replicate(task):
    cell, index = task
    work = WORK / cell / f"r{index:03d}"
    work.mkdir(parents=True, exist_ok=True)
    model, events = work / "null.model.json", work / "population.events.json"
    write_json(model, null_model())
    write_json(events, simulate_population(CELLS[cell], np.random.default_rng([SEED[cell], index])))
    out = {"cell": cell, "replicate": index}
    fit, out["null_fit"] = fit_null(work, model, events, "null")
    if fit is None:
        return out
    forms = information(cell, index)
    out["screens"] = {
        "observed": screen(work, model, events, fit, "observed", request(forms["observed"], True, True)),
        "expected": screen(work, model, events, fit, "expected", request(forms["expected"], True, False)),
    }
    if cell == CONTROL_CELL and index < CONTROL_REPLICATES:
        # The same data, clearance written on its log chart.
        log_model = work / "log.model.json"
        write_json(log_model, log_chart_model())
        log_fit, status = fit_null(work, log_model, events, "log")
        control = {"null_fit": status}
        if log_fit is not None:
            control["observed"] = screen(work, log_model, events, log_fit, "log-observed",
                                         request(forms["observed"], True, False))
            control["expected"] = screen(work, log_model, events, log_fit, "log-expected",
                                         request(forms["expected"], True, False))
        out["log_chart_control"] = control
    if cell == CONTROL_CELL and index < COST_REPLICATES:
        out["cost"] = cost(work, model, events, fit, forms)
    return out


def measured(argv):
    """Wall seconds and peak resident bytes of one command, by a fresh worker per command."""
    code = ("import json,resource,subprocess,sys,time;t=time.perf_counter();"
            "r=subprocess.run(sys.argv[1:],capture_output=True);"
            "print(json.dumps({'seconds':time.perf_counter()-t,'returncode':r.returncode,"
            "'peak':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}))")
    done = subprocess.run([sys.executable, "-c", code, str(MANTRA), *argv], capture_output=True, text=True, cwd=ROOT)
    value = json.loads(done.stdout.strip().splitlines()[-1])
    scale = 1 if sys.platform == "darwin" else 1024
    return {"seconds": value["seconds"], "peak_megabytes": value["peak"] * scale / 2 ** 20,
            "ok": value["returncode"] == 0}


def cost(work, model, events, fit, forms):
    commands = {
        "null_fit": ["fit", str(model), str(events), "--optimizer", "rtr", "--max-iterations", "300",
                     "--no-uncertainty", "--threads", "1", "--output", str(work / "cost-null.json")],
    }
    variants = {
        "screen_observed_chi_square": request(forms["observed"], False, False),
        "screen_observed_weighted_bootstrap": request(forms["observed"], True, False),
        "screen_expected_chi_square": request(forms["expected"], False, False),
        "screen_expected_weighted_bootstrap": request(forms["expected"], True, False),
        "screen_observed_and_fit_every_candidate": request(forms["observed"], False, True),
    }
    for name, document in variants.items():
        req = work / f"cost-{name}.request.json"
        write_json(req, document)
        commands[name] = ["screen-covariates", str(model), str(events), "--fit-result", str(fit),
                          "--request", str(req), "--threads", "1", "--output", str(work / f"cost-{name}.json")]
    return {name: measured(argv) for name, argv in commands.items()}


def rows(outcome):
    """One row per candidate of a replicate whose screens ran."""
    screens = outcome.get("screens", {})
    if any(screens.get(k, {}).get("status") != "ok" for k in ("observed", "expected")):
        return []
    observed = {c["id"]: c for c in screens["observed"]["report"]["candidates"]}
    expected = {c["id"]: c for c in screens["expected"]["report"]["candidates"]}
    result = []
    for key, cid in CANDIDATES.items():
        o, e = observed[cid], expected[cid]
        score_o, score_e = o.get("score") or {}, e.get("score") or {}
        ref_o, ref_e = o.get("weighted_reference") or {}, e.get("weighted_reference") or {}
        confirm = o.get("confirm") or {}
        df = score_o.get("degrees_of_freedom")
        lrt = confirm.get("two_delta_nll")
        crit = lambda ref: (ref.get("critical_values") or [{}])[0]  # noqa: E731
        result.append({
            "candidate": key, "df": df, "outcome": o["outcome"], "expected_outcome": e["outcome"],
            "qualified": o["qualified"], "expected_qualified": e["qualified"],
            "unqualified_because": o.get("unqualified_because", []) + e.get("unqualified_because", []),
            "observed": score_o.get("statistic"), "expected": score_e.get("statistic"),
            "observed_chi_p": score_o.get("p_value"), "expected_chi_p": score_e.get("p_value"),
            "observed_weighted_p": ref_o.get("p_value"), "expected_weighted_p": ref_e.get("p_value"),
            "observed_weights": ref_o.get("weights"), "expected_weights": ref_e.get("weights"),
            "observed_weighted_critical": crit(ref_o).get("weighted"),
            "expected_weighted_critical": crit(ref_e).get("weighted"),
            "observed_critical_interval": crit(ref_o).get("bootstrap_interval"),
            "expected_critical_interval": crit(ref_e).get("bootstrap_interval"),
            "observed_weights_withheld": ref_o.get("withheld"), "expected_weights_withheld": ref_e.get("withheld"),
            "robust": (score_o.get("robust") or {}).get("statistic"),
            "robust_p": (score_o.get("robust") or {}).get("p_value"),
            "nuisance_stationarity": score_o.get("nuisance_stationarity"),
            "lrt": lrt, "confirm_outcome": confirm.get("outcome"),
        })
    return result


def reject(row, statistic):
    """The decision of `statistic` on a row, or None where the row has no such statistic."""
    chi_critical = float(chi2.isf(ALPHA, row["df"])) if row["df"] else None
    if statistic == "rao_observed_chi":
        p = row["observed_chi_p"]
    elif statistic == "rao_observed_weighted":
        p = row["observed_weighted_p"]
    elif statistic == "rao_expected_chi":
        p = row["expected_chi_p"]
    elif statistic == "rao_expected_weighted":
        p = row["expected_weighted_p"]
    elif statistic == "robust_chi":
        p = row["robust_p"]
    else:
        if row["lrt"] is None or row["confirm_outcome"] not in ("converged",):
            return None
        critical = {"lrt_chi": chi_critical, "lrt_weighted_observed": row["observed_weighted_critical"],
                    "lrt_weighted_expected": row["expected_weighted_critical"]}[statistic]
        return None if critical is None else bool(row["lrt"] > critical)
    return None if p is None else bool(p <= ALPHA)


def quantile_interval(values, level, seed):
    """The empirical `level` quantile and its replicate-bootstrap 95% interval."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return None
    gen = np.random.default_rng(seed)
    point = float(np.quantile(values, level))
    boots = [np.quantile(gen.choice(values, len(values)), level) for _ in range(400)]
    return {"value": point, "low": float(np.quantile(boots, 0.025)), "high": float(np.quantile(boots, 0.975)),
            "replicates": len(values)}


def summarize(cell, outcomes):
    spec = CELLS[cell]
    table = [(o["replicate"], r) for o in outcomes for r in rows(o)]
    evaluated = [(i, r) for i, r in table if r["outcome"] == "evaluated" and r["expected_outcome"] == "evaluated"]
    denominators = {
        "replicates": len(outcomes),
        "null_fit_failed": sum(o["null_fit"]["status"] == "failed" for o in outcomes),
        "null_fit_not_converged": sum(o["null_fit"]["status"] == "not_converged" for o in outcomes),
        "screen_failed": sum(any(s.get("status") == "failed" for s in o.get("screens", {}).values())
                             for o in outcomes),
        "candidate_rows": len(table),
        "evaluated": len(evaluated),
        "unqualified": sum(not (r["qualified"] and r["expected_qualified"]) for _, r in evaluated),
        "unqualified_reasons": sorted({x for _, r in evaluated for x in r["unqualified_because"]}),
        "weighted_withheld": sum(bool(r["observed_weights_withheld"] or r["expected_weights_withheld"])
                                 for _, r in evaluated),
        "weighted_withheld_reasons": sorted({x for _, r in evaluated for x in
                                             (r["observed_weights_withheld"], r["expected_weights_withheld"]) if x}),
        "confirm_not_converged": sum(r["confirm_outcome"] == "not_converged" for _, r in evaluated),
        "confirm_failed": sum(r["confirm_outcome"] == "failed" for _, r in evaluated),
        "confirm_above_null": sum(r["confirm_outcome"] == "above_null" for _, r in evaluated),
    }
    by_candidate = {}
    for key in CANDIDATES:
        members = [r for _, r in evaluated if r["candidate"] == key]
        size = {s: rate([reject(r, s) for r in members]) for s in STATISTICS}
        # With every replicate of the cell in the denominator: a failure is not a non-rejection but
        # it is not dropped either, so the rate that treats it as one is stated beside.
        size_of_all = {s: rate([bool(reject(r, s)) for r in members] + [False] * (REPLICATES - len(members)))
                       for s in STATISTICS}
        # Only the rows the screen would have decided: both the observed-Hessian and the Laplace
        # expected evaluation qualified (the observed Hessian at the null positive definite, no
        # conditional-mode search short, the efficient information of full rank).
        decided = [r for r in members if r["qualified"] and r["expected_qualified"]]
        size_decided = {s: rate([reject(r, s) for r in decided]) for s in STATISTICS}
        df = members[0]["df"] if members else None
        critical = {}
        if df:
            seed = SEED[cell] + 7
            critical["chi_square"] = float(chi2.isf(ALPHA, df))
            for name in ("observed", "expected"):
                stats = [r[name] for r in members if r[name] is not None]
                crit = [r[f"{name}_weighted_critical"] for r in members if r[f"{name}_weighted_critical"] is not None]
                intervals = [r[f"{name}_critical_interval"] for r in members
                             if r[f"{name}_critical_interval"] is not None]
                benchmark = quantile_interval(stats, 1 - ALPHA, seed)
                critical[name] = {
                    "empirical_benchmark": benchmark,
                    "weighted_median": float(np.median(crit)) if crit else None,
                    "weighted_quartiles": [float(np.quantile(crit, 0.25)), float(np.quantile(crit, 0.75))] if crit else None,
                    "weighted_values": crit,
                    "interval_covers_benchmark": rate([iv[0] <= benchmark["value"] <= iv[1] for iv in intervals])
                    if benchmark else None,
                    "weights_median": np.median([r[f"{name}_weights"] for r in members
                                                 if r[f"{name}_weights"]], axis=0).tolist()
                    if any(r[f"{name}_weights"] for r in members) else None,
                }
            lrts = [r["lrt"] for r in members if r["lrt"] is not None and r["confirm_outcome"] == "converged"]
            critical["lrt_benchmark"] = quantile_interval(lrts, 1 - ALPHA, seed + 1)
        by_candidate[key] = {"df": df, "size": size, "size_with_failures_counted_as_non_rejections": size_of_all,
                             "size_qualified_rows_only": size_decided,
                             "critical_values": critical,
                             "nuisance_stationarity_median": float(np.median(
                                 [r["nuisance_stationarity"] for r in members
                                  if r["nuisance_stationarity"] is not None])) if members else None}
    return {"cell": cell, "subjects": spec["subjects"], "sampling": spec["sampling"],
            "variance": spec["variance"], "denominators": denominators, "candidates": by_candidate}


def control_summary(outcomes):
    """The log-chart control against the same data's original parameterization."""
    pairs = []
    for o in outcomes:
        control = o.get("log_chart_control")
        if not control:
            continue
        for name in ("observed", "expected"):
            base = o.get("screens", {}).get(name, {})
            alt = control.get(name, {})
            if base.get("status") != "ok" or alt.get("status") != "ok":
                pairs.append({"replicate": o["replicate"], "information": name, "status": "not_compared"})
                continue
            for cid in CANDIDATES.values():
                a = next(c for c in base["report"]["candidates"] if c["id"] == cid)
                b = next(c for c in alt["report"]["candidates"] if c["id"] == cid)
                sa, sb = (a.get("score") or {}).get("statistic"), (b.get("score") or {}).get("statistic")
                if sa is None or sb is None:
                    continue
                pairs.append({"replicate": o["replicate"], "information": name, "candidate": cid,
                              "statistic": sa, "statistic_log_chart": sb,
                              "relative_difference": abs(sa - sb) / max(abs(sa), 1e-300),
                              "weighted_p": (a.get("weighted_reference") or {}).get("p_value"),
                              "weighted_p_log_chart": (b.get("weighted_reference") or {}).get("p_value")})
    return pairs


def cost_summary(outcomes):
    items = [o["cost"] for o in outcomes if o.get("cost")]
    if not items:
        return {}
    names = items[0].keys()
    return {name: {"median_seconds": float(np.median([c[name]["seconds"] for c in items if c[name]["ok"]])),
                   "median_peak_megabytes": float(np.median([c[name]["peak_megabytes"] for c in items if c[name]["ok"]])),
                   "runs": sum(c[name]["ok"] for c in items), "attempted": len(items)}
            for name in names}


def main():
    started = time.perf_counter()
    cells = SMOKE_CELLS if SMOKE else list(CELLS)
    tasks = [(c, i) for c in cells for i in range(REPLICATES)]
    # The cost cell runs first, where the machine is least loaded by its own workers.
    tasks.sort(key=lambda t: (t[0] != CONTROL_CELL,))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(replicate, tasks, chunksize=1))
    by_cell = {c: sorted([o for o in outcomes if o["cell"] == c], key=lambda o: o["replicate"]) for c in cells}
    report = {
        "schema": "mantra.critical-values-study/v1",
        "mode": MODE,
        "alpha": ALPHA,
        "replicates_per_cell": REPLICATES,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "laplace_virtual_subjects_per_subject": LAPLACE_DRAWS,
        "grid": {"subjects": SUBJECTS, "sampling": {k: v for k, v in SAMPLING.items()}, "variance": VARIANCE},
        "cells": [summarize(c, by_cell[c]) for c in cells],
        "log_chart_control": control_summary(by_cell.get(CONTROL_CELL, [])),
        "cost": cost_summary(by_cell.get(CONTROL_CELL, [])),
        "seconds": time.perf_counter() - started,
    }
    evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(REP, "study", MODE), report)
    write_json(FIX / "null.model.json", null_model())
    # The fixture is the full tier's request whichever tier wrote it.
    write_json(FIX / "screen.request.json", request({"kind": "observed_hessian"}, True, True, draws=200))
    print("wrote", evidence_tier.report_path(REP, "study", MODE))


if __name__ == "__main__":
    main()
