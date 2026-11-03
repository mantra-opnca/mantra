#!/usr/bin/env python3
"""On-demand comparison of the binless categorical check's penalized logit with `mgcv::gam`, issue #87
(`validation/vpc/README.md`, "Against mgcv").

With two categories the symmetric penalized multinomial logit is an ordinary logistic P-spline: the
log-odds `f = b_2 - b_1` carries the penalty `(lambda / 4) ||D f||^2`, which is mgcv's objective
`deviance / 2 + (sp / 2) f' S f` at `sp = lambda / 2` with the penalty unscaled
(`gam.control(scalePenalty = FALSE)`). The counts at scattered times of `vpc_discrete_evidence.py`
(`validation/vpc/fixtures/counts_scattered.events.json`) are read as "no count" against "one or
more" (`counts {maximum: 1}`). For each declared lambda, `mantra vpc` fits the observed records and
20 replicates; `gam(y ~ s(x, bs = "ps", k = 8, m = c(2, 2)), family = binomial, sp = lambda / 2)`
with MANTRA's knots fits the same records. Compared: the observed fit's probability at every grid
point, its penalized objective and edf, and every replicate's objective. Needs R with mgcv.
Writes `validation/vpc/reports/mgcv_comparison.json`.

    python3 validation/scripts/vpc_mgcv_comparison.py [ROOT] [--binary PATH]
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

MODEL = "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
EVENTS = "validation/vpc/fixtures/counts_scattered.events.json"
LAMBDAS = [0.1, 1.0, 10.0, 100.0]
COEFFICIENTS = 8
GRID = 25
REPLICATES = 20
SEED = 187
TOLERANCE = 1e-6

R_SCRIPT = r"""
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
spec <- fromJSON(file.path(dir, "spec.json"))
data <- read.csv(file.path(dir, "data.csv"))
fit_one <- function(x, y, lambda) {
  d <- data.frame(x = x, y = y)
  g <- gam(y ~ s(x, bs = "ps", k = spec$coefficients, m = c(2, 2)), family = binomial, data = d,
           sp = lambda / 2, knots = list(x = spec$knots),
           control = gam.control(scalePenalty = FALSE, epsilon = 1e-12, maxit = 500))
  sm <- g$smooth[[1]]
  b <- coef(g)[sm$first.para:sm$last.para]
  penalty <- as.numeric((lambda / 2) / 2 * t(b) %*% sm$S[[1]] %*% b)
  nll <- -as.numeric(logLik(g))
  list(g = g, objective = nll + penalty, nll = nll, edf = sum(g$edf), converged = g$converged,
       s_scale = sm$S.scale)
}
out <- list()
for (lambda in spec$lambdas) {
  obs <- fit_one(data$x, data$observed, lambda)
  p <- as.numeric(predict(obs$g, newdata = data.frame(x = spec$grid), type = "response"))
  reps <- sapply(seq_len(spec$replicates), function(r) {
    fit_one(data$x, data[[paste0("r", r - 1)]], lambda)$objective
  })
  out[[length(out) + 1]] <- list(lambda = lambda, objective = obs$objective, nll = obs$nll, edf = obs$edf,
                                 converged = obs$converged, s_scale = obs$s_scale, probability = p,
                                 replicate_objectives = reps)
}
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "mgcv.json"))
"""


def run(*args, **kw):
    completed = subprocess.run(list(args), capture_output=True, text=True, **kw)
    if completed.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, args))} failed: {completed.stderr.strip()}")
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    os.chdir(args.root)
    root = Path(".")
    binary = args.binary
    r_version = run("Rscript", "-e", 'cat(as.character(packageVersion("mgcv")))').stdout.strip()
    doc = json.loads(Path(EVENTS).read_text())
    records = [r for r in doc["records"] if r["kind"] == "observation"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        sim_path = scratch / "simulation.json"
        run(binary, "simulate", MODEL, EVENTS, "--replicates", str(REPLICATES), "--seed", str(SEED),
            "--output", str(sim_path))
        sim = json.loads(sim_path.read_text())
        drawn = {(r["subject"], r["source_row"], r["replicate"]): r["simulated_observation"] for r in sim["records"]}
        xs = [r["time"] for r in records]
        lo, hi = min(xs), max(xs)
        dx = (hi - lo) / (COEFFICIENTS - 3)
        knots = [lo + (j - 3) * dx for j in range(COEFFICIENTS + 4)]
        knots[3], knots[COEFFICIENTS] = lo, hi
        grid = [lo + (hi - lo) * i / (GRID - 1) for i in range(GRID)]
        with (scratch / "data.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "observed"] + [f"r{k}" for k in range(REPLICATES)])
            for r in records:
                w.writerow([repr(r["time"]), int(r["value"] >= 1)] +
                           [int(drawn[(r["subject"], r["source_row"], k)] >= 1) for k in range(REPLICATES)])
        (scratch / "spec.json").write_bytes(json.dumps({"lambdas": LAMBDAS, "coefficients": COEFFICIENTS,
                                                        "knots": knots, "grid": grid,
                                                        "replicates": REPLICATES}).encode())
        (scratch / "fit.R").write_bytes(R_SCRIPT.encode())
        run("Rscript", str(scratch / "fit.R"), str(scratch))
        mgcv = json.loads((scratch / "mgcv.json").read_text())
        for lam, m in zip(LAMBDAS, mgcv):
            req = {"schema_version": "mantra.categorical-vpc-request/v1alpha1", "x": {"kind": "time"},
                   "binning": {"kind": "binless", "grid_points": GRID,
                               "method": {"kind": "penalized_multinomial_logit", "coefficients": COEFFICIENTS,
                                          "lambda": {"kind": "value", "lambda": lam}}},
                   "categories": {"kind": "counts", "maximum": 1}, "quantile_type": "type7", "interval": 0.9,
                   "minimum_records": 5, "design_assumptions": "doses and sampling as recorded; no dropout",
                   "failure_policy": "keep_in_denominator"}
            req_path = scratch / f"request_{lam:g}.json"
            req_path.write_bytes(json.dumps(req).encode())
            out = scratch / f"summary_{lam:g}.json"
            run(binary, "vpc", MODEL, EVENTS, "--simulation", str(sim_path), "--request", str(req_path),
                "--output", str(out))
            b = json.loads(out.read_text())["strata"][0]["binless"]
            crit = b["smoothing"]["criterion"][0]
            probability = [p["proportions"][1]["observed"] for p in b["points"]]
            prob_diff = max(abs(a - c) for a, c in zip(probability, m["probability"]))
            reps = b["smoothing"]["replicate_objectives"]
            rep_diff = max(abs(a - c) / max(1.0, abs(c)) for a, c in zip(reps, m["replicate_objectives"]))
            rows.append({
                "lambda": lam, "sp": lam / 2, "mgcv_converged": bool(m["converged"]),
                "mgcv_penalty_scale": m["s_scale"],
                "mantra_objective": crit["objective"], "mgcv_objective": m["objective"],
                "objective_difference": crit["objective"] - m["objective"],
                "mantra_edf": crit["edf"], "mgcv_edf": m["edf"], "edf_difference": crit["edf"] - m["edf"],
                "largest_probability_difference": prob_diff,
                "replicates": len(reps), "largest_replicate_objective_difference": rep_diff,
            })
    report = {
        "schema_version": "mantra.validation.vpc-mgcv-comparison/v1",
        "model": MODEL, "events": EVENTS, "records": len(records), "coefficients": COEFFICIENTS,
        "grid_points": GRID, "replicates": REPLICATES, "seed": SEED, "mgcv_version": r_version,
        "tolerance": TOLERANCE, "rows": rows,
    }
    evidence_provenance.stamp(report, root)
    path = root / "validation" / "vpc" / "reports" / "mgcv_comparison.json"
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    failures = []
    for r in rows:
        rel = abs(r["objective_difference"]) / max(1.0, abs(r["mgcv_objective"]))
        if not r["mgcv_converged"] or r["mgcv_penalty_scale"] != 1:
            failures.append(f"lambda {r['lambda']}: mgcv did not converge or scaled its penalty")
        if rel > TOLERANCE or abs(r["edf_difference"]) > TOLERANCE or r["largest_probability_difference"] > TOLERANCE \
                or r["largest_replicate_objective_difference"] > TOLERANCE:
            failures.append(f"lambda {r['lambda']}: MANTRA and mgcv differ ({r})")
    print(f"mgcv comparison: {len(rows)} smoothing parameters, {REPLICATES} replicates each; "
          f"{len(failures)} beyond {TOLERANCE:g}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
