#!/usr/bin/env python3
"""Issue #207, the multinma comparator of the integration alone (on demand).

    python3 validation/scripts/aggregate_integration_multinma.py [ROOT]

multinma (Phillippo et al.) integrates an individual-level regression over each aggregate arm's
covariate law at quasi-Monte Carlo points it places itself (`add_integration()`, a Sobol' sequence
through a Gaussian copula). This script asks it for those points over each arm's joint law of
weight and the two subject effects, pushes them through the fixture's Emax mean (written in R,
`aggregate_integration_multinma.R`), and sets the arm's mean and individual variance beside
`mantra aggregate moments` at the same budget and beside the numpy reference. No model is fitted
and no Stan program runs; nothing here is a gate. It fails by name where R or multinma is absent.
Writes `validation/aggregate_integration/reports/multinma.json`.
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import aggregate_integration_common as c  # noqa: E402
from aggregate_integration import aggregate, arm_events  # noqa: E402

BUDGETS = [64, 256, 1024, 4096]
CELLS = ["base", "high_variability"]
SCRAMBLES = 8


def multinma_moments(work, cells):
    rscript = shutil.which("Rscript")
    if rscript is None:
        sys.exit("aggregate_integration_multinma: Rscript is not on PATH")
    fields = ["cell", "arm", "budget", "dose", "n", "wt_mean", "wt_sd", "var_emax", "var_ed50",
              "E0", "EMAX", "ED50", "THETA_WT"]
    with open(work / "arms.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, truth, arms in cells:
            for index, arm in enumerate(arms):
                for budget in BUDGETS:
                    writer.writerow({"cell": name, "arm": index, "budget": budget,
                                     **{k: arm[k] for k in ("dose", "n", "wt_mean", "wt_sd")},
                                     **{k: repr(float(truth[k])) for k in fields[7:]}})
    result = subprocess.run([rscript, "--vanilla", str(HERE / "aggregate_integration_multinma.R"),
                             str(work / "arms.csv"), str(work / "out.csv")],
                            capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit("aggregate_integration_multinma: " + (result.stderr.strip().splitlines() or
                                                       ["Rscript failed"])[-1])
    out, version = {}, None
    with open(work / "out.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            mean, second = float(row["mean"]), float(row["second"])
            out[(row["cell"].strip(), int(row["arm"]), int(row["budget"]))] = (mean, second)
            version = row["multinma_version"].strip()
    return out, version


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.parse_args()
    protocol, digest = c.load_protocol()
    declared = {cell["name"]: cell for cell in protocol["tiers"]["heldout"]["accuracy"]["cells"]}
    cells = [(name, {**c.TRUTH, **declared[name].get("truth", {})}, declared[name]["arms"])
             for name in CELLS]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        theirs, version = multinma_moments(work, cells)
        for name, truth, arms in cells:
            model = c.model_at(work / f"{name}.model.json", truth)
            document, summaries = arm_events(arms)
            population = {"schema_version": c.DESCRIPTION_SCHEMA, "arms": [
                {"subject": subject,
                 "law": {"kind": "multivariate_normal",
                         "covariates": [{"id": "WT", "scale": "log"}],
                         "mean": [arm["wt_mean"]], "covariance": [[arm["wt_sd"] ** 2]]},
                 "provenance": {"kind": "known"}, "sampling": "random_population"}
                for subject, arm in zip(summaries, arms)]}
            reference = [c.reference_moments(truth, a["dose"], a["wt_mean"], a["wt_sd"])
                         for a in arms]
            for budget in BUDGETS:
                row = {"cell": name, "budget": budget, "failure": None}
                mean_error = variance_error = 0.0
                for index, (mean, variance) in enumerate(reference):
                    m, second = theirs[(name, index, budget)]
                    mean_error = max(mean_error, abs(m - mean) / abs(mean))
                    v = second - m * m + truth["SIGMA"] ** 2
                    variance_error = max(variance_error, abs(v - variance) / variance)
                row["multinma"] = {"mean_error": mean_error, "variance_error": variance_error}
                report, _, failure = aggregate(
                    "moments", work, f"{name}_{budget}", model, document, population,
                    c.request({"kind": "rqmc", "points": budget}, shared_order=5,
                              audit={"replicates": SCRAMBLES, "doubled_order": False}))
                if report is None:
                    row["failure"] = failure
                else:
                    mean_error = variance_error = audited = 0.0
                    for arm, (mean, variance) in zip(report["arms"], reference):
                        record = arm["records"][0]
                        mean_error = max(mean_error, abs(record["mean"] - mean) / abs(mean))
                        variance_error = max(
                            variance_error,
                            abs(record["individual_variance"] - variance) / variance)
                        audited = max(audited, arm["mean_integration_error"][0] / abs(mean))
                    row["mantra_rqmc"] = {"mean_error": mean_error,
                                          "variance_error": variance_error,
                                          "audited_mean_error": audited}
                rows.append(row)
    report = {"schema_version": "mantra.validation.aggregate-integration-multinma/v1alpha1",
              "protocol_digest": digest, "multinma_version": version, "budgets": BUDGETS,
              "cells": CELLS, "rows": rows}
    evidence_provenance.stamp(report, c.ROOT)
    path = c.LAYER / "reports" / "multinma.json"
    c.write_json(path, report)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
