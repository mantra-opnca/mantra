#!/usr/bin/env python3
"""MIE bioequivalence against an established NCA comparator on the same studies (issue #237;
on demand: needs Rscript with PKNCA and nlme).

The design evaluator simulates, fits and analyses each study and writes the simulated study
(`mantra design-mie-be --studies`). The same datasets are then analysed the established way:

* observed-sample NCA per subject and period, from the dose with a pre-dose concentration of
  zero (each period follows a complete washout): Cmax (the largest observed value) and AUClast
  (linear-up/log-down to the last positive sample) by PKNCA, and by an independent NumPy
  implementation of the same two definitions, which must agree with PKNCA to rounding (the check
  on this comparator's own data handling);
* average bioequivalence: `nlme::lme(log(x) ~ sequence + period + formulation, random = ~1 |
  subject)`, the 90% interval of the formulation contrast, both metrics inside 0.80-1.25.

MIE and NCA are not required to agree: they target differently constructed metrics (the model's
continuous trajectory against observed samples), and MIE is expected to keep power where samples
are sparse. The comparison characterises each study's decision under both, cell by cell, and the
per-study agreement of the two point estimates.

    python3 validation/scripts/mie_bioequivalence_nca.py ROOT [--replicates N] [--threads T]
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import generate_mie_bioequivalence_fixtures as fixtures  # noqa: E402

DESIGNS = [
    ("n24_rich", [12, 12], fixtures.RICH),
    ("n24_sparse", [12, 12], fixtures.SPARSE),
    ("n40_very_sparse", [20, 20], fixtures.VERY_SPARSE),
]
TRUTHS = [
    ("low_125", "truth_low_125.model.json", "null_upper", 1.25),
    ("low_090", "truth_low_090.model.json", "alternative", 0.9),
    ("high_090", "truth_high_090.model.json", "alternative", 0.9),
]
LIMITS = (0.8, 1.25)
NCA_METRICS = ("cmax", "auclast")
# The MIE metric each NCA metric is matched with (the same name in the two analyses' sense only:
# the model's continuous maximum and window integral against the observed samples').
MATCHED = {"cmax": "cmax", "auclast": "auc_0_24"}

R_SCRIPT = r"""
suppressPackageStartupMessages({library(PKNCA); library(nlme)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
doses <- unique(d[, c("profile", "dose")])
doses$time <- 0
PKNCA.options(auc.method = "lin up/log down")
conc <- PKNCAconc(d, conc ~ time | profile)
dose <- PKNCAdose(doses, dose ~ time | profile)
intervals <- data.frame(start = 0, end = Inf, cmax = TRUE, auclast = TRUE)
res <- as.data.frame(pk.nca(PKNCAdata(conc, dose, intervals = intervals)))
res <- res[res$PPTESTCD %in% c("cmax", "auclast"), c("profile", "PPTESTCD", "PPORRES")]
write.csv(res, args[2], row.names = FALSE)
res <- read.csv(args[2])  # a plain data frame (PKNCA's results are a tibble)
keys <- unique(d[, c("profile", "study", "subject", "sequence", "period", "formulation")])
wide <- reshape(res, idvar = "profile", timevar = "PPTESTCD", direction = "wide")
names(wide) <- sub("PPORRES.", "", names(wide), fixed = TRUE)
m <- merge(keys, wide, by = "profile")
out <- list()
for (s in unique(m$study)) {
  for (metric in c("cmax", "auclast")) {
    x <- m[m$study == s, ]
    x$y <- log(as.numeric(x[[metric]]))
    row <- data.frame(study = s, metric = metric, estimate = NA, lower = NA, upper = NA,
                      error = "")
    if (any(!is.finite(x$y))) {
      row$error <- "a non-positive or missing value"
    } else {
      x$sequence <- factor(x$sequence); x$period <- factor(x$period)
      x$formulation <- factor(x$formulation, levels = c("0", "1"))
      fit <- tryCatch(lme(y ~ sequence + period + formulation, random = ~ 1 | subject, data = x,
                          method = "REML"), error = function(e) conditionMessage(e))
      if (is.character(fit)) {
        row$error <- fit
      } else {
        t <- summary(fit)$tTable["formulation1", ]
        q <- qt(0.95, t[["DF"]])
        row$estimate <- t[["Value"]]
        row$lower <- t[["Value"]] - q * t[["Std.Error"]]
        row$upper <- t[["Value"]] + q * t[["Std.Error"]]
      }
    }
    out[[length(out) + 1]] <- row
  }
}
write.csv(do.call(rbind, out), args[3], row.names = FALSE)
cat(as.character(packageVersion("PKNCA")), as.character(packageVersion("nlme")), "\n",
    file = args[4])
"""


def nca(times, values):
    """Cmax and linear-up/log-down AUClast from the observed samples alone."""
    cmax = max(values)
    last = max(i for i, v in enumerate(values) if v > 0)
    auc = 0.0
    for i in range(last):
        (t0, c0), (t1, c1) = (times[i], values[i]), (times[i + 1], values[i + 1])
        if c1 < c0 and c1 > 0 and c0 > 0:
            auc += (c0 - c1) * (t1 - t0) / math.log(c0 / c1)
        else:
            auc += (c0 + c1) * (t1 - t0) / 2
    return {"cmax": cmax, "auclast": auc}


def profiles(document, study):
    """Each subject's two periods: dose, its formulation, period and sequence, and the samples
    after it (times from the dose), led by the declared pre-dose concentration of zero (every
    period follows a complete washout), as single-dose NCA reads a profile."""
    by_subject = {}
    for record in document["records"]:
        by_subject.setdefault(record["subject"], []).append(record)
    out = []
    for subject, records in by_subject.items():
        records.sort(key=lambda r: (r["time"], r.get("order", 0)))
        sequence = next(r["value"] for r in records if r["kind"] == "covariate_value"
                        and r["covariate"] == "SEQ")
        series = {"TRT": None, "PER": None}
        current = None
        for record in records:
            if record["kind"] == "series_event":
                series[record["series"]] = record["value"]
            elif record["kind"] == "dose":
                current = {"study": study, "subject": subject, "sequence": sequence,
                           "period": series["PER"], "formulation": series["TRT"],
                           "dose": record["amount"], "time": record["time"],
                           "samples": [(0.0, 0.0)]}
                out.append(current)
            elif record["kind"] == "observation" and current is not None:
                current["samples"].append((record["time"] - current["time"], record["value"]))
    return out


def rate(successes, n, level=0.95):
    """The rate with its Clopper-Pearson interval."""
    from scipy.stats import beta
    a = (1 - level) / 2
    lower = beta.ppf(a, successes, n - successes + 1) if successes else 0.0
    upper = beta.ppf(1 - a, successes + 1, n - successes) if successes < n else 1.0
    return {"rate": successes / n if n else None, "successes": successes, "n": n,
            "interval": [float(lower), float(upper)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    rscript = shutil.which("Rscript")
    if not rscript:
        raise SystemExit("this comparison needs Rscript with PKNCA and nlme")
    fixtures.main(root)
    layer = root / "validation/mie_bioequivalence"
    request = fixtures.design_request(
        candidates=[{"id": i, "subjects_per_sequence": n, "schedule": s} for i, n, s in DESIGNS],
        truths=[{"id": i, "model": m, "role": r, "true_gmr": g} for i, m, r, g in TRUTHS],
        replicates=args.replicates,
        arms=[{"id": "geometric", "provider": {"kind": "geometric", "draws": 1000}}],
        seed=23702,
    )
    request["identifiability"] = None
    request_path = layer / "fixtures" / "nca_comparison.request.json"
    request_path.write_bytes((json.dumps(request, indent=2) + "\n").encode())
    scratch = root / "target" / f"mie-be-nca-{args.replicates}"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "studies").mkdir(parents=True)
    design_out = scratch / "design.json"
    command = [str(root / "target/release/mantra"), "design-mie-be",
               str(layer / "fixtures/analysis.model.json"), str(request_path),
               "--studies", str(scratch / "studies"), "--output", str(design_out)]
    if args.threads:
        command += ["--threads", str(args.threads)]
    started = time.time()
    subprocess.run(command, check=True)
    design = json.loads(design_out.read_text())

    rows, oracle = [], {}
    for path in sorted((scratch / "studies").glob("*.events.json")):
        study = path.name[: -len(".events.json")]
        for index, p in enumerate(profiles(json.loads(path.read_text()), study)):
            profile = f"{study}#{index}"
            times = [t for t, _ in p["samples"]]
            values = [v for _, v in p["samples"]]
            oracle[profile] = nca(times, values)
            for t, v in p["samples"]:
                rows.append({"profile": profile, "study": study, "subject": p["subject"],
                             "sequence": p["sequence"], "period": p["period"],
                             "formulation": int(p["formulation"]), "dose": p["dose"],
                             "time": t, "conc": v})
    data = scratch / "profiles.csv"
    with data.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    script = scratch / "abe.R"
    script.write_bytes(R_SCRIPT.encode())
    nca_out, abe_out, versions = scratch / "nca.csv", scratch / "abe.csv", scratch / "versions"
    subprocess.run([rscript, str(script), str(data), str(nca_out), str(abe_out), str(versions)],
                   check=True)
    pknca_version, nlme_version = versions.read_text().split()

    # The comparator's own data handling: PKNCA against the NumPy definitions, every profile.
    worst = {m: 0.0 for m in NCA_METRICS}
    with nca_out.open() as handle:
        for row in csv.DictReader(handle):
            ours = oracle[row["profile"]][row["PPTESTCD"]]
            theirs = float(row["PPORRES"])
            worst[row["PPTESTCD"]] = max(worst[row["PPTESTCD"]],
                                         abs(ours - theirs) / max(abs(theirs), 1e-300))
    abe = {}
    with abe_out.open() as handle:
        for row in csv.DictReader(handle):
            abe.setdefault(row["study"], {})[row["metric"]] = row

    def nca_passes(study):
        metrics = abe.get(study, {})
        if any(metrics.get(m, {}).get("error") for m in NCA_METRICS) or len(metrics) < 2:
            return None
        return all(LIMITS[0] < math.exp(float(metrics[m]["lower"])) and
                   math.exp(float(metrics[m]["upper"])) < LIMITS[1] for m in NCA_METRICS)

    cells, studies = [], []
    for candidate, _, _ in DESIGNS:
        for truth, _, role, gmr in TRUTHS:
            outcomes = [o for o in design["outcomes"]
                        if o["candidate"] == candidate and o["truth"] == truth]
            table = {"both": 0, "mie_only": 0, "nca_only": 0, "neither": 0}
            mie_pass = nca_pass = nca_failed = 0
            point = {m: [] for m in NCA_METRICS}
            for outcome in outcomes:
                study = f"{candidate}.{truth}.{outcome['replicate']:04}"
                m = outcome["status"] == "analysed" and outcome["verdict"] == "pass"
                n = nca_passes(study)
                nca_failed += n is None
                mie_pass += m
                nca_pass += bool(n)
                table[{(True, True): "both", (True, False): "mie_only",
                       (False, True): "nca_only", (False, False): "neither"}[(m, bool(n))]] += 1
                row = {"study": study, "candidate": candidate, "truth": truth,
                       "mie_status": outcome["status"], "mie_verdict": outcome.get("verdict"),
                       "nca_pass": n, "log_gmr": {}}
                if outcome["status"] == "analysed":
                    by_metric = {x["metric"]: x for x in outcome["metrics"]}
                    for metric in NCA_METRICS:
                        x = abe.get(study, {}).get(metric)
                        mie = by_metric.get(MATCHED[metric], {}).get("median")
                        if x and not x["error"] and mie:
                            pair = (math.log(mie), float(x["estimate"]))
                            point[metric].append(pair)
                            row["log_gmr"][metric] = {"mie": pair[0], "nca": pair[1]}
                studies.append(row)
            agreement = {}
            for metric, pairs in point.items():
                if len(pairs) > 2:
                    a = [p[0] for p in pairs]
                    b = [p[1] for p in pairs]
                    ma, mb = sum(a) / len(a), sum(b) / len(b)
                    cov = sum((x - ma) * (y - mb) for x, y in pairs)
                    va = sum((x - ma) ** 2 for x in a)
                    vb = sum((y - mb) ** 2 for y in b)
                    agreement[metric] = {
                        "studies": len(pairs),
                        "correlation": cov / math.sqrt(va * vb) if va and vb else None,
                        "mean_difference": ma - mb,
                        "mie_mean_log_gmr": ma, "nca_mean_log_gmr": mb}
            cells.append({"candidate": candidate, "truth": truth, "role": role, "true_gmr": gmr,
                          "studies": len(outcomes), "mie": rate(mie_pass, len(outcomes)),
                          "nca": rate(nca_pass, len(outcomes)), "nca_failed": nca_failed,
                          "concordance": table, "log_gmr_agreement": agreement})

    report = {
        "schema_version": "mantra.mie-bioequivalence-nca-comparison/v1alpha1",
        "comparator": {"pknca": pknca_version, "nlme": nlme_version,
                       "nca": "Cmax and AUClast (linear-up/log-down) from the observed samples",
                       "abe": "lme(log(x) ~ sequence + period + formulation, random = ~1 | "
                              "subject), REML, 90% interval of the formulation contrast"},
        "replicates": args.replicates,
        "designs": [{"id": i, "subjects_per_sequence": n, "schedule": s} for i, n, s in DESIGNS],
        "pknca_against_numpy": {"profiles": len(oracle),
                                "max_relative_difference": worst},
        "cells": cells,
        "studies": studies,
        "seconds": round(time.time() - started, 1),
    }
    evidence_provenance.stamp(report, root)
    out = layer / "reports" / "nca_comparison.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out} in {report['seconds']} s")


if __name__ == "__main__":
    main()
