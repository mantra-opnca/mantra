#!/usr/bin/env python3
"""On-demand comparison of `mantra vpc` with R's `vpc` (binned checks) and `quantreg::rqss`
(binless additive quantile regression), issue #87 (`validation/vpc/README.md`).

Remakes the population, fit and simulation of `vpc_evidence.py`; runs `mantra vpc` with bin edges at
the midpoints between the nominal times (so both tools bin alike whatever their interval closure),
uncorrected with the 0.05 mg/L limit and prediction-corrected; runs `vpc::vpc_vpc(..., vpcdb = TRUE)`
on the same records, the same simulations and the same population predictions; and compares every
observed percentile and every simulated percentile's median and interval. `vpc` drops the limit under
prediction correction, so that comparison is of the bins with no censored record. For the binless
check, `rqss(y ~ qss(x, lambda), tau)` is fitted to the observed records (censored ones at their limit,
as MANTRA enters them) for every candidate smoothing parameter: its minimum of the check loss plus
half `lambda` times the slope's total variation (quantreg's convention, which MANTRA takes),
evaluated from its fitted values, is compared with the exact minimum (HiGHS) and MANTRA's, and quantreg's AIC with MANTRA's criterion. Needs R with `vpc` and `quantreg`.
Writes `validation/vpc/reports/r_comparison.json`.

    python3 validation/scripts/vpc_r_comparison.py [ROOT] [--binary PATH]
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import vpc_evidence as ev  # noqa: E402

R_SCRIPT = r"""
suppressPackageStartupMessages({library(vpc); library(quantreg); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
edges <- fromJSON(file.path(dir, "edges.json"))
obs <- read.csv(file.path(dir, "obs.csv"))
sim <- read.csv(file.path(dir, "sim.csv"))
cols_obs <- list(id = "id", dv = "dv", idv = "time", pred = "pred")
cols_sim <- list(id = "id", dv = "dv", idv = "time", pred = "pred", sim = "sim")
run <- function(pred_corr, lloq) {
  db <- suppressWarnings(suppressMessages(vpc_vpc(sim = sim, obs = obs, bins = edges, obs_cols = cols_obs,
    sim_cols = cols_sim, pred_corr = pred_corr, lloq = lloq, pi = c(0.05, 0.95), ci = c(0.05, 0.95),
    vpcdb = TRUE, smooth = FALSE)))
  list(observed = as.data.frame(db$aggr_obs), simulated = as.data.frame(db$vpc_dat))
}
out <- list(vpc = run(FALSE, 0.05), pcvpc = run(TRUE, NULL))
binless <- fromJSON(file.path(dir, "binless.json"))
fits <- list()
for (tau in binless$quantiles) {
  for (lambda in binless$candidates) {
    fit <- rqss(y ~ qss(x, lambda = lambda), tau = tau, data = data.frame(x = binless$x, y = binless$y))
    fits[[length(fits) + 1]] <- list(tau = tau, lambda = lambda, fitted = as.numeric(fitted(fit)),
      aic = as.numeric(AIC(fit)), edf = fit$edf)
  }
}
out$rqss <- fits
out$versions <- list(vpc = as.character(packageVersion("vpc")),
  quantreg = as.character(packageVersion("quantreg")), R = R.version.string)
write(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null"), file.path(dir, "r.json"))
"""


def objective(xs, ys, fitted, tau, lam):
    knots = sorted(set(xs))
    at = {}
    for x, f in zip(xs, fitted):
        at.setdefault(x, f)
    g = [at[k] for k in knots]
    loss = sum(tau * (y - f) if y >= f else (tau - 1) * (y - f) for y, f in zip(ys, fitted))
    tv = sum(abs((g[j + 2] - g[j + 1]) / (knots[j + 2] - knots[j + 1]) - (g[j + 1] - g[j]) / (knots[j + 1] - knots[j]))
             for j in range(len(knots) - 2))
    return loss + 0.5 * lam * tv


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    binary = args.binary
    layer = root / "validation" / "vpc"
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        observed_path = layer / "fixtures" / "observed.events.json"
        fit = scratch / "fit.json"
        ev.run(binary, "fit", ev.INITIAL, str(observed_path), "--output", str(fit))
        theta_values = {p["id"]: p["value"] for p in json.loads(fit.read_text())["model"]["parameters"]}
        theta = (theta_values["CL"], theta_values["V"], theta_values["Ka"])
        sim_path = scratch / "simulation.json"
        ev.run(binary, "simulate", ev.INITIAL, str(observed_path), "--fit", str(fit), "--replicates",
               str(ev.REPLICATES), "--seed", "87", "--output", str(sim_path))
        observed = json.loads(observed_path.read_text())
        sim = json.loads(sim_path.read_text())
        dose = {r["subject"]: r["amount"] for r in observed["records"] if r["kind"] == "dose"}
        times = ev.TIMES
        edges = [0.0] + [(a + b) / 2 for a, b in zip(times, times[1:])] + [times[-1] + 1.0]
        (scratch / "edges.json").write_bytes((json.dumps(edges)).encode())
        rows = [r for r in observed["records"] if r["kind"] in ("observation", "censored_observation")]
        ids = {s: i + 1 for i, s in enumerate(dict.fromkeys(r["subject"] for r in rows))}
        with open(scratch / "obs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "time", "dv", "pred"])
            for r in rows:
                p = ev.pred(dose[r["subject"]], r["time"], *theta)
                # A censored record below the limit: `vpc` reads a value under `lloq` as censored.
                w.writerow([ids[r["subject"]], r["time"], r.get("value", 0.0), repr(p)])
        with open(scratch / "sim.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "time", "dv", "pred", "sim"])
            for r in sorted(sim["records"], key=lambda r: (r["replicate"], ids[r["subject"]], r["source_row"])):
                v = r["simulated_observation"]
                if r["record_state"] == "censored":
                    v = min(v, 0.0)
                w.writerow([ids[r["subject"]], r["time"], repr(v), repr(ev.pred(dose[r["subject"]], r["time"], *theta)),
                            r["replicate"] + 1])
        # The binless check's observed records as MANTRA enters them: censored at the limit.
        bx = [r["time"] for r in rows]
        by = [r["value"] if r["kind"] == "observation" else r["lloq"] for r in rows]
        candidates = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        quantiles = [0.05, 0.5, 0.95]
        (scratch / "binless.json").write_bytes(json.dumps({"x": bx, "y": by, "candidates": candidates,
                                                           "quantiles": quantiles}).encode())
        (scratch / "compare.R").write_bytes((R_SCRIPT).encode())
        completed = subprocess.run(["Rscript", str(scratch / "compare.R"), str(scratch)], capture_output=True, text=True)
        if completed.returncode != 0:
            raise SystemExit(f"R failed: {completed.stderr.strip()}")
        r = json.loads((scratch / "r.json").read_text())
        # MANTRA on the same edges.
        summaries = {}
        for name, correction in [("vpc", {"kind": "none"}), ("pcvpc", {"kind": "prediction", "lower_bound": 0.0})]:
            req = ev.request(binning={"kind": "edges", "edges": edges, "closed": "left"}, correction=correction)
            path = scratch / f"{name}.request.json"
            path.write_bytes((json.dumps(req)).encode())
            out = scratch / f"{name}.summary.json"
            ev.run(binary, "vpc", ev.INITIAL, str(observed_path), "--fit", str(fit), "--simulation", str(sim_path),
                   "--request", str(path), "--output", str(out))
            summaries[name] = json.loads(out.read_text())
        aqr_req = ev.request(binning={"kind": "binless", "grid_points": 49,
                                      "method": {"kind": "additive_quantile_regression",
                                                 "lambda": {"kind": "aic", "candidates": candidates}}})
        aqr_path = scratch / "aqr.request.json"
        aqr_path.write_bytes((json.dumps(aqr_req)).encode())
        aqr_out = scratch / "aqr.summary.json"
        ev.run(binary, "vpc", ev.INITIAL, str(observed_path), "--fit", str(fit), "--simulation", str(sim_path),
               "--request", str(aqr_path), "--output", str(aqr_out))
        aqr = json.loads(aqr_out.read_text())
    comparisons = []
    for name in ("vpc", "pcvpc"):
        s = summaries[name]
        bins = s["strata"][0]["bins"]
        o_rows, s_rows = r[name]["observed"], r[name]["simulated"]
        compared, largest, skipped, mismatches = 0, 0.0, 0, []
        definitional = []
        for i, b in enumerate(bins):
            if name == "pcvpc" and b["observed_censored"] > 0:
                skipped += 1
                continue
            o = o_rows[i]
            sv = s_rows[i]
            pairs = []
            for q, key in zip(b["observed"], ("obs5", "obs50", "obs95")):
                pairs.append((f"bin {i} observed {q['probability']}", q.get("value"), o.get(key)))
            # `vpc` censors the observed records below `lloq` but not the simulated values, where
            # MANTRA censors both alike: a bin with a censored record has different simulated
            # percentiles by definition, and is recorded, not compared.
            censored_bin = b["observed_censored"] > 0
            for q, prefix in zip(b["simulated"], ("q5", "q50", "q95")):
                for mine, theirs in (("lower", "low"), ("median", "med"), ("upper", "up")):
                    item = (f"bin {i} {prefix}.{theirs}", q.get(mine), sv.get(f"{prefix}.{theirs}"))
                    if censored_bin:
                        definitional.append(item)
                    else:
                        pairs.append(item)
            for what, a, b_ in pairs:
                compared += 1
                if a is None or b_ is None:
                    if (a is None) != (b_ is None):
                        mismatches.append(f"{what}: {a} against {b_}")
                    continue
                gap = abs(a - b_) / max(1.0, abs(b_))
                largest = max(largest, gap)
                if gap > 1e-9:
                    mismatches.append(f"{what}: {a} against {b_}")
        comparisons.append({"check": name, "bins": len(bins), "bins_compared": len(bins) - skipped,
                            "statistics": compared, "largest_relative_gap": largest, "mismatches": mismatches,
                            "simulated_in_censored_bins": [{"statistic": w, "mantra": a, "vpc": b_}
                                                           for w, a, b_ in definitional]})
    lambdas = aqr["strata"][0]["smoothing"]["lambdas"]
    rqss = []
    for fit_r in r["rqss"]:
        tau, lam = fit_r["tau"], fit_r["lambda"]
        theirs = objective(bx, by, fit_r["fitted"], tau, lam)
        highs = ev.lp_fit(bx, by, tau, lam)[4]
        mine_q = next(q for q in lambdas if q["probability"] == tau)
        mine_aic = next((c["aic"] for c in mine_q["criterion"] if c["lambda"] == lam), None)
        mine_objective = mine_q["observed_objective"] if mine_q["lambda"] == lam else None
        rqss.append({"tau": tau, "lambda": lam, "rqss_objective": theirs, "highs_minimum": highs,
                     "mantra_objective": mine_objective,
                     "rqss_aic": fit_r["aic"], "mantra_aic": mine_aic, "rqss_edf": fit_r["edf"]})
    chosen_r = {}
    for row in rqss:
        best = chosen_r.get(row["tau"])
        if best is None or row["rqss_aic"] < best[1]:
            chosen_r[row["tau"]] = (row["lambda"], row["rqss_aic"])
    report = {
        "schema": "mantra.validation/vpc-r-comparison/v1",
        "versions": r["versions"],
        "edges": edges,
        "binned": comparisons,
        "rqss": rqss,
        "lambda_choices": [{"tau": q["probability"], "mantra": q["lambda"], "rqss": chosen_r[q["probability"]][0]}
                           for q in lambdas],
        "rqss_above_highs_relative": max((x["rqss_objective"] - x["highs_minimum"]) / x["highs_minimum"] for x in rqss),
        "rqss_below_highs_relative": min((x["rqss_objective"] - x["highs_minimum"]) / x["highs_minimum"] for x in rqss),
        "minimum_gap": max(abs(x["rqss_objective"] - x["mantra_objective"]) / max(1.0, abs(x["mantra_objective"]))
                           for x in rqss if x["mantra_objective"] is not None),
        "rqss_above_mantra": max(x["rqss_objective"] - x["mantra_objective"]
                                 for x in rqss if x["mantra_objective"] is not None),
    }
    evidence_provenance.stamp(report, root)
    ev.write_json(layer / "reports" / "r_comparison.json", report)
    report["aic_agreements"] = sum(1 for x in rqss if abs(x["rqss_aic"] - x["mantra_aic"]) <= 1e-6 * abs(x["rqss_aic"]))
    report["fits"] = len(rqss)
    ev.write_json(layer / "reports" / "r_comparison.json", report)
    if report["rqss_below_highs_relative"] < -1e-7 or report["rqss_above_highs_relative"] > 1e-6:
        raise SystemExit("rqss's fits are not the linear program's minimum: the objectives are not the same")
    if report["minimum_gap"] > 1e-7:
        raise SystemExit("MANTRA's minimum is not rqss's")
    for c in comparisons:
        if c["mismatches"]:
            raise SystemExit(f"{c['check']}: mantra and vpc disagree: {c['mismatches'][:5]}")


if __name__ == "__main__":
    main()
