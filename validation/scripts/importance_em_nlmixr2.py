#!/usr/bin/env python3
"""nlmixr2's importance-sampling EM on the data importance-sampling EM is checked on (issue #304).

The release example `saem_evidence --export DIR` writes the nonlinear chain fixture's rows, its
start and MANTRA's `LaplaceContinuous` and adaptive Gauss-Hermite (7-node) fits of them;
`importance_em_evidence --estimates DIR` writes MANTRA's importance-sampling EM over five seeds
from the same start, under the default (hybrid) proposals and with every proposal placed by its mode.
nlmixr2est fits the same model from the same start by its `imp` (proposals at the running
conditional mean, `mapIter = 0`) and `impmap` (re-centred at the mode each iteration) over the
same five seeds; every estimate is mapped to MANTRA's chart and compared in units of the Laplace
fit's standard errors.

Nothing but the model, the data and the start is matched: each method runs on its own defaults,
read back from nlmixr2's control object and recorded, and nlmixr2's residual and convergence rules
are its own. The comparison is of default configurations estimating one maximum-likelihood
estimate, never a ranking, and no compatibility with nlmixr2 or NONMEM is claimed. On demand:
needs R with nlmixr2; the versions are recorded.

    uv run python3 validation/scripts/importance_em_nlmixr2.py .
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
from saem_nlmixr2 import R_MODEL, chart_of  # noqa: E402

SEEDS = [1, 2, 3, 4, 5]
METHODS = ["imp", "impmap"]

R_SCRIPT = R_MODEL + r"""
control_for <- function(method, seed) {
  if (method == "imp") {
    impControl(impSeed = seed, print = 0, calcTables = FALSE, compress = FALSE, covMethod = "")
  } else {
    impmapControl(impSeed = seed, print = 0, calcTables = FALSE, compress = FALSE, covMethod = "")
  }
}
# What each method ran with: its own defaults, read back from the control object it was given.
settings <- lapply(setNames(cfg$methods, cfg$methods), function(method) {
  in_force <- control_for(method, cfg$seeds[1])
  keep <- c("isample", "nIter", "mapIter", "gamma", "gammaMethod", "gammaRule", "df", "auto",
            "iscaleMin", "iscaleMax", "iaccept", "ctol", "nConvWindow", "muModel", "qr", "sir")
  in_force[intersect(keep, names(in_force))]
})
fits <- list()
for (method in cfg$methods) {
  for (seed in cfg$seeds) {
    started <- Sys.time()
    fit <- tryCatch(suppressMessages(suppressWarnings(nlmixr2(
      model, data, est = method, control = control_for(method, seed)))),
      error = function(e) e)
    if (inherits(fit, "error")) {
      fits[[length(fits) + 1]] <- list(method = method, seed = seed, failed = conditionMessage(fit))
      next
    }
    theta <- fit$theta
    omega <- fit$omega
    fits[[length(fits) + 1]] <- list(
      method = method, seed = seed, lke = theta[["lke"]], lk12 = theta[["lk12"]],
      lkm = theta[["lkm"]], add_sd = theta[["add.sd"]], prop_sd = theta[["prop.sd"]],
      omega = c(omega[1, 1], omega[2, 1], omega[2, 2]), objective = fit$objf,
      seconds = as.numeric(difftime(Sys.time(), started, units = "secs")))
  }
}
versions <- list(R = as.character(getRversion()),
                 nlmixr2 = as.character(packageVersion("nlmixr2")),
                 nlmixr2est = as.character(packageVersion("nlmixr2est")),
                 rxode2 = as.character(packageVersion("rxode2")))
writeLines(jsonlite::toJSON(list(fits = fits, settings = settings, versions = versions),
                            auto_unbox = TRUE, digits = 17, null = "null"),
           file.path(dir, "nlmixr2.json"))
"""


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    with tempfile.TemporaryDirectory(prefix="mantra-importance-em-nlmixr2-") as scratch:
        scratch = Path(scratch)
        subprocess.run([str(root / "target/release/examples/saem_evidence"), "--export", str(scratch)],
                       cwd=root, check=True)
        subprocess.run([str(root / "target/release/examples/importance_em_evidence"), "--estimates", str(scratch)],
                       cwd=root, check=True)
        mantra = json.loads((scratch / "mantra.json").read_text())
        stage = json.loads((scratch / "importance_em.json").read_text())
        start = mantra["start"]
        (scratch / "config.json").write_bytes(json.dumps({
            "seeds": SEEDS, "methods": METHODS,
            "start": {"lke": start[0], "lk12": start[1], "lkm": start[2],
                      "add_sd": math.exp(start[3]), "prop_sd": math.exp(start[4])},
        }).encode())
        (scratch / "fit.R").write_bytes(R_SCRIPT.encode())
        ran = subprocess.run(["Rscript", str(scratch / "fit.R"), str(scratch)], capture_output=True, text=True)
        if ran.returncode != 0:
            sys.exit("nlmixr2 failed (this study needs R with the nlmixr2 package):\n" + ran.stderr[-3000:])
        external = json.loads((scratch / "nlmixr2.json").read_text())
    errors = mantra["laplace_standard_errors"]

    def scaled(chart):
        return [(x - y) / se for x, y, se in zip(chart, mantra["agq_7"], errors)]

    def rms(values):
        return math.sqrt(sum(v * v for v in values) / len(values))

    fits = []
    for fit in external["fits"]:
        if "failed" in fit:
            fits.append({"method": fit["method"], "seed": fit["seed"], "failed": fit["failed"]})
            continue
        chart = chart_of(fit)
        fits.append({"method": fit["method"], "seed": fit["seed"], "chart": chart,
                     "minus_agq_in_standard_errors": scaled(chart),
                     "rms_from_agq_in_standard_errors": rms(scaled(chart)),
                     "seconds": fit["seconds"]})
    runs = [{"policy": run["policy"], "seed": run["seed"], "stop": run["stop"],
             "iterations": run["iterations"], "draws_evaluated": run["draws_evaluated"],
             "chart": run["chart"], "minus_agq_in_standard_errors": scaled(run["chart"]),
             "rms_from_agq_in_standard_errors": rms(scaled(run["chart"]))} for run in stage["runs"]]
    report = {
        "schema": "mantra.importance-em-nlmixr2/v1alpha1",
        "issue": 304,
        "case": mantra["case"],
        "subjects": mantra["subjects"],
        "parameters": mantra["parameters"],
        "laplace_standard_errors": errors,
        "mantra": {
            "laplace": mantra["laplace"], "agq_7": mantra["agq_7"],
            "laplace_rms_from_agq_in_standard_errors": rms(scaled(mantra["laplace"])),
            "importance_em": runs,
            "rules": stage["runs"][0]["rules"],
        },
        "nlmixr2": {"methods": METHODS, "settings_in_force": external["settings"], "fits": fits},
        "versions": external["versions"],
    }
    evidence_provenance.stamp(report, root)
    out = root / "validation/importance_em/reports/nlmixr2.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")
    for fit in fits:
        if "failed" in fit:
            print(f"  nlmixr2 {fit['method']} seed {fit['seed']}: failed: {fit['failed']}")
        else:
            print(f"  nlmixr2 {fit['method']} seed {fit['seed']}: {fit['rms_from_agq_in_standard_errors']:.3f} SE (rms)")
    for run in runs:
        print(f"  MANTRA {run['policy']} seed {run['seed']}: {run['rms_from_agq_in_standard_errors']:.3f} SE (rms)")


if __name__ == "__main__":
    main()
