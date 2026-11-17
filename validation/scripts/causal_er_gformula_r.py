"""MANTRA's g-formula against the R package gfoRmula on the same person-interval rows (issue #281).

Per trial, MANTRA runs `causal-er` (writing its person-interval table), and gfoRmula is run on that
table as the paper's `fit_gformula` runs it (SI C, `functions.R`): the biomarker by `nlme::gnls`
with a proportional error (`varPower(fixed = 1)`) as a custom covariate model, the hazard
`R ~ E + B` pooled logistic, static interventions on `E`, `nsimul` the number of subjects. The two
differ in the transition's estimator (maximum likelihood against gnls) and in their Monte Carlo
streams; the comparison is of their curves at the same exposures. On demand: needs R with
gfoRmula, nlme and data.table; the versions are recorded.

    uv run python3 validation/scripts/causal_er_gformula_r.py . [--trials N]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_evidence as evidence  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402

LEVELS = list(dgp.EXPOSURE_LEVELS)
SEED = 2813

R_SCRIPT = r"""
suppressPackageStartupMessages({library(gfoRmula); library(data.table); library(nlme)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
cfg <- jsonlite::fromJSON(file.path(dir, "config.json"))
data <- fread(file.path(dir, "rows.csv"))
bm_fit <- function(covparams, covname, obs_data, j) {
  nlme::gnls(B ~ (1 - exp(-exp(lkB.est))) * B0 / (1 + lag1_E / exp(lIE50.est)) + exp(-exp(lkB.est)) * lag1_B,
             data = obs_data, params = lkB.est + lIE50.est ~ 1,
             start = list(lkB.est = cfg$lkb, lIE50.est = cfg$lie50),
             weights = nlme::varPower(value = 1, fixed = 1),
             control = nlme::gnlsControl(minScale = 1e-10))
}
bm_pred <- function(obs_data, newdf, fitcov, time_name, t, condition, covname) {
  predicted <- as.numeric(predict(object = fitcov, newdata = newdf))
  pmax(rnorm(length(unique(obs_data$newid)), predicted, fitcov$sigma * abs(predicted)), 0.001)
}
levels <- cfg$levels
nints <- cfg$intervals
fit <- gformula(obs_data = data, outcome_type = "survival", id = "ID", time_points = nints,
  time_name = "Ts", covnames = c("E", "B"), outcome_name = "R", covtypes = c("normal", "custom"),
  covparams = list(covmodels = c(E ~ 1, B ~ lag1_E + lag1_B + B0)),
  covfits_custom = c(NA, bm_fit), covpredict_custom = c(NA, bm_pred),
  ymodel = R ~ E + B, intvars = as.list(rep("E", length(levels))),
  interventions = lapply(levels, function(x) list(c(static, rep(x, nints)))),
  int_descript = paste(levels, "Exp"), histories = c(lagged), histvars = list(c("E", "B")),
  basecovs = "B0", nsimul = length(unique(data$ID)), seed = cfg$seed, nsamples = 0, ref_int = 1)
res <- as.data.frame(fit$result)
res <- res[res$`Interv.` != 0 & res$k == nints - 1, ]
out <- list(levels = levels[res$`Interv.`], risk = res$`g-form risk`,
            versions = list(gfoRmula = as.character(packageVersion("gfoRmula")),
                            nlme = as.character(packageVersion("nlme")),
                            data.table = as.character(packageVersion("data.table")),
                            R = R.version.string))
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17), file.path(dir, "out.json"))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = str(root / "target/release/mantra")
    report = {"schema": "mantra.causal-er-gformula-comparison/v1", "trials": args.trials, "scenarios": {}}
    for k, scenario in enumerate(("dose", "pk")):
        reference = dgp.simulate(scenario, 25000, np.random.default_rng([SEED, k]))
        starts = {"dose": (0.25, 1.5), "pk": (0.15, 5.0)}[scenario]
        rows = []
        for index in range(args.trials):
            trial = dgp.sample_trial(reference, 200, np.random.default_rng([SEED, k, index]))
            truth = {str(level): float(v[-1]) for level, v in dgp.truth(trial).items()}
            request = requests.request(scenario, draws=10, seed=index)
            request["outputs"] = {"person_interval_rows": True}
            with tempfile.TemporaryDirectory(prefix="causal_er_r_") as workdir:
                out, failure = evidence.run_mantra(binary, scenario, dgp.events_document(trial), request, workdir)
                if out is None:
                    rows.append({"index": index, "failure": failure})
                    continue
                table = out["grids"][0]["rows"]
                csv = ["ID,Ts,R,E,B,B0"] + [
                    f"{r['subject']},{r['interval'] - 1},{int(r['event'])},{r['exposure']!r},"
                    f"{r['mediators']['B']!r},{r['baseline']['B0']!r}"
                    for r in table
                ]
                Path(workdir, "rows.csv").write_bytes(("\n".join(csv) + "\n").encode())
                Path(workdir, "config.json").write_bytes(json.dumps({
                    "levels": LEVELS, "intervals": dgp.N_INTERVALS, "seed": 1000 + index,
                    "lkb": float(np.log(starts[0])), "lie50": float(np.log(starts[1])),
                }).encode())
                script = Path(workdir, "compare.R")
                script.write_bytes(R_SCRIPT.encode())
                done = subprocess.run(["Rscript", str(script), workdir], capture_output=True, text=True)
                if done.returncode != 0:
                    rows.append({"index": index, "failure": {"stage": "gfoRmula", "reason": done.stderr.strip()[-400:]}})
                    continue
                r = json.loads(Path(workdir, "out.json").read_text())
            report["versions"] = r["versions"]
            rows.append({
                "index": index, "truth": truth,
                "mantra": {str(c["level"]): c["acerc"] for c in out["grids"][0]["curve"]},
                "mantra_mc_se": {str(c["level"]): c["mc_standard_error"] for c in out["grids"][0]["curve"]},
                "gformula": {str(float(level)): risk for level, risk in zip(r["levels"], r["risk"])},
            })
            print(f"{scenario} {index}: done", flush=True)
        ok = [r for r in rows if "failure" not in r]
        summary = {}
        for level in ("1.0", "2.0"):
            d = [100 * (r["mantra"][level] - r["gformula"][level]) for r in ok]
            summary[level] = {"mean_difference_pp": float(np.mean(d)), "sd_difference_pp": float(np.std(d, ddof=1)),
                              "max_abs_difference_pp": float(np.max(np.abs(d))),
                              "mantra_bias_pp": float(np.mean([100 * (r["mantra"][level] - r["truth"][level]) for r in ok])),
                              "gformula_bias_pp": float(np.mean([100 * (r["gformula"][level] - r["truth"][level]) for r in ok]))}
        report["scenarios"][scenario] = {"rows": rows, "succeeded": len(ok), "summary": summary}
    evidence_provenance.stamp(report, root)
    out_path = root / "validation/causal_er/reports/gformula_comparison.json"
    out_path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
