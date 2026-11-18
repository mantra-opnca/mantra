#!/usr/bin/env python3
"""nlmixr2's SAEM on the data the SAEM reference stage is checked on (issue #54).

The release example `saem_evidence --export DIR` writes the nonlinear fixture's rows and MANTRA's
three fits of them (`LaplaceContinuous`, adaptive Gauss-Hermite with 7 nodes, the SAEM stage), all
from one start. nlmixr2 fits the same model from the same start by its own SAEM, over several
seeds; its estimates are mapped to MANTRA's chart (log rate constants, log residual scales, the
log-Cholesky factor of Omega) and compared in units of the Laplace fit's standard errors.

Nothing but the model, the data and the start is matched: each SAEM runs on its own defaults
(nlmixr2's chains, kernel counts, step-size rule and treatment of a parameter without a random
effect are its own, read back from its control object and recorded), and MANTRA runs one seed
against nlmixr2's five. The comparison is of two default configurations estimating one
maximum-likelihood estimate, never a ranking of the algorithms, and no compatibility is claimed.
On demand: needs R with nlmixr2; the versions are recorded.

    uv run python3 validation/scripts/saem_nlmixr2.py .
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

SEEDS = [1, 2, 3, 4, 5]
BURN, EM = 200, 300

# The chain model and its start, as nlmixr2 reads them: shared with the importance-sampling EM
# comparison (issue #304, `importance_em_nlmixr2.py`), which fits the same model by another method.
R_MODEL = r"""
suppressPackageStartupMessages({library(nlmixr2)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
cfg <- jsonlite::fromJSON(file.path(dir, "config.json"))
data <- read.csv(file.path(dir, "rows.csv"), stringsAsFactors = FALSE)
start <- cfg$start
chain <- function() {
  ini({
    lke <- -1.29
    lk12 <- -0.83
    lkm <- -1.9
    add.sd <- 5
    prop.sd <- 0.25
    eta.ke + eta.k12 ~ c(0.3, 0.08, 0.35)
  })
  model({
    ke <- exp(lke + eta.ke)
    k12 <- exp(lk12 + eta.k12)
    km <- exp(lkm)
    d/dt(parent) <- -(ke + k12) * parent
    d/dt(metabolite) <- k12 * parent - km * metabolite
    parent ~ add(add.sd)
    metabolite ~ prop(prop.sd)
  })
}
model <- chain()
model <- model |> ini(lke = start$lke, lk12 = start$lk12, lkm = start$lkm,
                      add.sd = start$add_sd, prop.sd = start$prop_sd)
"""

R_SCRIPT = R_MODEL + r"""control_for <- function(seed) {
  saemControl(seed = seed, nBurn = cfg$burn, nEm = cfg$em, print = 0,
              calcTables = FALSE, compress = FALSE)
}
# What nlmixr2 ran with beyond the two iteration counts: its own defaults, read back from the
# control object it was given.
in_force <- control_for(cfg$seeds[1])
settings <- list(chains = in_force$mcmc$nmc, kernel_transitions = in_force$mcmc$nu,
                 iterations = in_force$mcmc$niter, non_mu_theta = in_force$nonMuTheta)
fits <- lapply(cfg$seeds, function(seed) {
  fit <- suppressMessages(suppressWarnings(nlmixr2(
    model, data, est = "saem", control = control_for(seed))))
  theta <- fit$theta
  omega <- fit$omega
  list(seed = seed, lke = theta[["lke"]], lk12 = theta[["lk12"]], lkm = theta[["lkm"]],
       add_sd = theta[["add.sd"]], prop_sd = theta[["prop.sd"]],
       omega = c(omega[1, 1], omega[2, 1], omega[2, 2]))
})
versions <- list(R = as.character(getRversion()),
                 nlmixr2 = as.character(packageVersion("nlmixr2")),
                 nlmixr2est = as.character(packageVersion("nlmixr2est")),
                 rxode2 = as.character(packageVersion("rxode2")))
writeLines(jsonlite::toJSON(list(fits = fits, settings = settings, versions = versions),
                            auto_unbox = TRUE, digits = 17),
           file.path(dir, "nlmixr2.json"))
"""


def chart_of(fit):
    """nlmixr2's estimates on MANTRA's chart: `[ln KE, ln K12, ln KM, ln SIG_ADD, ln SIG_PROP,
    ln L11, L21, ln L22]`, `Omega = L L'`."""
    w11, w21, w22 = fit["omega"]
    l11 = math.sqrt(w11)
    l21 = w21 / l11
    l22 = math.sqrt(w22 - l21 * l21)
    return [fit["lke"], fit["lk12"], fit["lkm"], math.log(fit["add_sd"]), math.log(fit["prop_sd"]),
            math.log(l11), l21, math.log(l22)]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    with tempfile.TemporaryDirectory(prefix="mantra-saem-nlmixr2-") as scratch:
        scratch = Path(scratch)
        subprocess.run([str(root / "target/release/examples/saem_evidence"), "--export", str(scratch)],
                       cwd=root, check=True)
        mantra = json.loads((scratch / "mantra.json").read_text())
        start = mantra["start"]
        (scratch / "config.json").write_bytes(json.dumps({
            "seeds": SEEDS, "burn": BURN, "em": EM,
            "start": {"lke": start[0], "lk12": start[1], "lkm": start[2],
                      "add_sd": math.exp(start[3]), "prop_sd": math.exp(start[4])},
        }).encode())
        (scratch / "fit.R").write_bytes(R_SCRIPT.encode())
        ran = subprocess.run(["Rscript", str(scratch / "fit.R"), str(scratch)], capture_output=True, text=True)
        if ran.returncode != 0:
            sys.exit("nlmixr2 failed (this study needs R with the nlmixr2 package):\n" + ran.stderr[-3000:])
        external = json.loads((scratch / "nlmixr2.json").read_text())
    errors = mantra["laplace_standard_errors"]
    names = mantra["parameters"]

    def scaled(a, b):
        return [(x - y) / se for x, y, se in zip(a, b, errors)]

    def rms(values):
        return math.sqrt(sum(v * v for v in values) / len(values))

    fits = []
    for fit in external["fits"]:
        chart = chart_of(fit)
        fits.append({
            "seed": fit["seed"], "chart": chart,
            "minus_agq_in_standard_errors": scaled(chart, mantra["agq_7"]),
            "rms_from_agq_in_standard_errors": rms(scaled(chart, mantra["agq_7"])),
            "rms_from_mantra_saem_in_standard_errors": rms(scaled(chart, mantra["saem"])),
        })
    report = {
        "schema": "mantra.saem-nlmixr2/v1alpha1",
        "issue": 54,
        "case": mantra["case"],
        "subjects": mantra["subjects"],
        "parameters": names,
        "laplace_standard_errors": errors,
        "mantra": {
            "laplace": mantra["laplace"], "agq_7": mantra["agq_7"], "saem": mantra["saem"],
            "saem_rules": mantra["saem_rules"], "saem_stop": mantra["saem_stop"],
            "saem_rms_from_agq_in_standard_errors": rms(scaled(mantra["saem"], mantra["agq_7"])),
            "laplace_rms_from_agq_in_standard_errors": rms(scaled(mantra["laplace"], mantra["agq_7"])),
        },
        "nlmixr2": {"burn_in_iterations": BURN, "em_iterations": EM,
                    "settings_in_force": external["settings"], "fits": fits},
        "versions": external["versions"],
    }
    evidence_provenance.stamp(report, root)
    out = root / "validation/saem/reports/nlmixr2.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")
    for fit in fits:
        print(f"  nlmixr2 seed {fit['seed']}: {fit['rms_from_agq_in_standard_errors']:.3f} SE (rms) from the AGQ fit")
    print(f"  MANTRA SAEM: {report['mantra']['saem_rms_from_agq_in_standard_errors']:.3f} SE (rms) from the AGQ fit")


if __name__ == "__main__":
    main()
