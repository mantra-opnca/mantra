#!/usr/bin/env python3
"""nlmixr2's NPAG on the data of NPAG's first evidence layer (issue #304, `validation/nonparametric`).

The first layer's forty subjects (the calibration study's IV bolus with only `ETA_CL`, `V` and the
residual scale held at the truth) are fitted by nlmixr2est's `npag` from the same model and start,
on its own defaults, with its residual update off (`residOptimize = "none"`), as MANTRA's layer holds
the residual scale. Both supports are then scored by one NumPy oracle, the layer's own closed-form
likelihood, so the log-likelihoods compare on one scale whatever each tool's constants. Each
support's points are in `ETA_CL` about the package's `log(CL)`; nlmixr2 reports the support's mean
as `tcl` and leaves its points about the package's value, which the oracle reads as they are.

Nothing but the model, the data and the start is matched. Each tool runs its own grid, defaults and
stops, read back and recorded. No compatibility with nlmixr2 or Pmetrics is claimed. On demand: needs
R with nlmixr2; the versions are recorded.

    uv run python3 validation/scripts/nonparametric_nlmixr2.py .
"""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import nonparametric_evidence as layer  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(nlmixr2est))
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- read.csv(file.path(dir, "data.csv"), na.strings = ".")
model <- function() {
  ini({
    tcl <- log(4)
    tv <- fix(log(20))
    eta.cl ~ 0.25
    prop.sd <- fix(0.1)
  })
  model({
    cl <- exp(tcl + eta.cl)
    v <- exp(tv)
    cp <- linCmt()
    cp ~ prop(prop.sd)
  })
}
control <- npagControl(residOptimize = "none")
keep <- c("points", "cycles", "gammaOptimize", "residOptimize", "muExpand", "gridWidth", "gridBounds",
          "dfScan", "rhoend")
settings <- unclass(control)[intersect(keep, names(control))]
started <- Sys.time()
fit <- suppressMessages(suppressWarnings(nlmixr2(model, data, est = "npag", control = control)))
seconds <- as.numeric(difftime(Sys.time(), started, units = "secs"))
out <- list(
  support = as.numeric(fit$env$npagSupport[, 1]), weights = as.numeric(fit$env$npagWeights),
  converged = isTRUE(fit$env$npagConverged), cycles = fit$env$npagCycles,
  own_log_likelihood = fit$env$npagLogLik, tcl = fit$theta[["tcl"]], seconds = seconds,
  settings = settings,
  versions = list(R = as.character(getRversion()),
                  nlmixr2est = as.character(packageVersion("nlmixr2est")),
                  rxode2 = as.character(packageVersion("rxode2"))))
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA, null = "null"),
           file.path(dir, "nlmixr2.json"))
"""


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    events = json.loads((root / layer.LAYER / "fixtures/fixed_grid.events.json").read_text())
    report_path = root / layer.LAYER / "reports/evidence.json"
    mantra = json.loads(report_path.read_text())["fixed_grid"]
    subjects = sorted({r["subject"] for r in events["records"]})
    y = np.array([[r["value"] for r in events["records"] if r["kind"] == "observation" and r["subject"] == s]
                  for s in subjects])
    with tempfile.TemporaryDirectory(prefix="mantra-npag-nlmixr2-") as scratch:
        scratch = Path(scratch)
        with open(scratch / "data.csv", "w", newline="") as handle:
            out = csv.writer(handle)
            out.writerow(["ID", "TIME", "EVID", "AMT", "DV", "CMT"])
            for record in events["records"]:
                i = subjects.index(record["subject"]) + 1
                if record["kind"] == "dose":
                    out.writerow([i, record["time"], 1, record["amount"], ".", 1])
                else:
                    out.writerow([i, record["time"], 0, 0, repr(record["value"]), 1])
        (scratch / "fit.R").write_bytes(R_SCRIPT.encode())
        ran = subprocess.run(["Rscript", str(scratch / "fit.R"), str(scratch)], capture_output=True, text=True)
        if ran.returncode != 0:
            sys.exit("nlmixr2 failed (this study needs R with the nlmixr2 package):\n" + ran.stderr[-3000:])
        external = json.loads((scratch / "nlmixr2.json").read_text())

    def scored(points, weights):
        points = np.asarray(points, float)
        weights = np.asarray(weights, float)
        lp = layer.log_psi(y, points, np.zeros_like(points), layer.SIGMA)
        return float(layer.subject_log_densities(lp, weights / weights.sum()).sum())

    ours = [(p["eta_cl"], p["weight"]) for p in mantra["support"]]
    theirs = list(zip(external["support"], external["weights"]))
    mantra_score = scored([p for p, _ in ours], [w for _, w in ours])
    nlmixr2_score = scored(external["support"], external["weights"])
    report = {
        "schema": "mantra.npag-nlmixr2/v1alpha1",
        "issue": 304,
        "data": f"{layer.LAYER}/fixtures/fixed_grid.events.json",
        "subjects": len(subjects),
        "mantra": {"support": sorted(ours), "points": len(ours),
                   "oracle_log_likelihood": mantra_score,
                   "largest_directional_derivative_fine": mantra["largest_directional_derivative_fine"],
                   "grid_stop": mantra["grid_stop"], "cycles": len(mantra["cycles"])},
        "nlmixr2": {"support": sorted(theirs), "points": len(theirs),
                    "oracle_log_likelihood": nlmixr2_score, "converged": external["converged"],
                    "cycles": external["cycles"], "own_log_likelihood": external["own_log_likelihood"],
                    "tcl": external["tcl"], "seconds": external["seconds"],
                    "settings_in_force": external["settings"]},
        "nlmixr2_less_mantra": nlmixr2_score - mantra_score,
        "versions": external["versions"],
    }
    evidence_provenance.stamp(report, root)
    out = root / layer.LAYER / "reports/nlmixr2.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    import nonparametric_pmetrics
    nonparametric_pmetrics.external_figure(root / layer.LAYER)
    print(f"wrote {out.relative_to(root)}: MANTRA {mantra_score:.6f}, nlmixr2 {nlmixr2_score:.6f}")


if __name__ == "__main__":
    main()
