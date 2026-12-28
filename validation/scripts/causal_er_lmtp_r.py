"""MANTRA's `LongitudinalTmle` and `LongitudinalAipw` against the R package lmtp on the same
person-interval rows (issue #338).

Per trial of the doubly robust arm's titration process (`DR_PARAM`), MANTRA runs `causal-er`
with the shift regime `a -> a + delta` for `delta = +0.1` and `-0.1` (the modified treatment
policy of Diaz et al. 2023), writing its person-interval table; lmtp runs `lmtp_tmle` and
`lmtp_sdr` on that table in wide form with `SL.glm` learners, the same shift, the biomarker as the
time-varying covariate and the baseline biomarker as the baseline covariate (one dose arm). The two
differ in how the density ratio is estimated (a normal density on the history against lmtp's
classification trick) and in the outcome learners; the comparison is of their estimates at the
same shifts against each trial's interventional truth. On demand: needs R with lmtp, SuperLearner,
origami and nnls; the versions are recorded.

    uv run python3 validation/scripts/causal_er_lmtp_r.py . [--trials N]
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
import causal_er_fixtures as fixtures  # noqa: E402
import causal_er_followups_evidence as evidence  # noqa: E402
import causal_er_models as models  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402

SEED = 3381
SHIFTS = (("up", 0.1), ("down", -0.1))

R_SCRIPT = r"""
suppressPackageStartupMessages({library(lmtp); library(SuperLearner)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
cfg <- jsonlite::fromJSON(file.path(dir, "config.json"))
wide <- read.csv(file.path(dir, "wide.csv"))
k <- cfg$intervals
A <- paste0("A_", seq_len(k))
Y <- paste0("Y_", seq_len(k))
L <- lapply(seq_len(k), function(i) paste0("B_", i))
out <- list(versions = list(lmtp = as.character(packageVersion("lmtp")),
                            SuperLearner = as.character(packageVersion("SuperLearner")),
                            R = R.version.string), estimates = list())
for (name in names(cfg$shifts)) {
  delta <- cfg$shifts[[name]]
  shift <- function(data, trt) data[[trt]] + delta
  for (estimator in c("tmle", "sdr")) {
    set.seed(cfg$seed)
    fit <- if (estimator == "tmle") {
      lmtp_tmle(wide, trt = A, outcome = Y, baseline = "B0", time_vary = L, shift = shift,
                outcome_type = "survival", mtp = TRUE, folds = cfg$folds,
                learners_outcome = "SL.glm", learners_trt = "SL.glm",
                control = lmtp_control(.trim = cfg$trim))
    } else {
      lmtp_sdr(wide, trt = A, outcome = Y, baseline = "B0", time_vary = L, shift = shift,
               outcome_type = "survival", mtp = TRUE, folds = cfg$folds,
               learners_outcome = "SL.glm", learners_trt = "SL.glm",
               control = lmtp_control(.trim = cfg$trim))
    }
    # lmtp reports the survival probability under a survival outcome; the risk is its complement.
    # Since lmtp 1.4 the estimate is an `ife` object behind `tidy()` (no `$theta`).
    est <- tidy(fit)
    out$estimates[[paste(name, estimator, sep = "_")]] <- list(risk = 1 - est$estimate, se = est$std.error)
  }
}
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17), file.path(dir, "out.json"))
"""


def wide_rows(rows, intervals):
    """The person-interval table in lmtp's wide form: per subject `A_k`, `B_k`, `Y_k` (1 from the
    event's interval on), with `A` and `B` left `NA` after the event."""
    subjects = {}
    for r in rows:
        if r["exposure"] is None:
            continue
        subjects.setdefault(r["subject"], []).append(r)
    header = ["ID", "B0", "ARM"] + [f"{c}_{k}" for k in range(1, intervals + 1) for c in ("A", "B", "Y")]
    lines = [",".join(header)]
    for sid, recs in sorted(subjects.items()):
        recs.sort(key=lambda r: r["interval"])
        event_at = next((r["interval"] for r in recs if r["event"]), None)
        values = [sid, repr(recs[0]["baseline"]["B0"]), repr(recs[0]["baseline"]["ARM"])]
        by_interval = {r["interval"]: r for r in recs}
        for k in range(1, intervals + 1):
            r = by_interval.get(k)
            if r is None or (event_at is not None and k > event_at):
                values += ["NA", "NA", "1" if event_at is not None and k > event_at else "NA"]
            else:
                values += [repr(r["exposure"]), repr(r["mediators"]["B"]), "1" if event_at == k else "0"]
        lines.append(",".join(values))
    return "\n".join(lines) + "\n"


def scalar(x):
    if isinstance(x, list):
        if len(x) != 1:
            raise ValueError(f"lmtp returned {len(x)} values where one was expected")
        x = x[0]
    return float(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--subjects", type=int, default=500)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = str(root / "target/release/mantra")
    reference = dgp.simulate("dose", 25000, np.random.default_rng([SEED]), param=evidence.DR_PARAM,
                             interventions=(None, *fixtures.SHIFTS))
    report = {"schema": "mantra.causal-er-lmtp-comparison/v1", "trials": args.trials, "subjects": args.subjects, "rows": []}
    for index in range(args.trials):
        trial = dgp.sample_trial(reference, args.subjects, np.random.default_rng([SEED, index]))
        truth = {k: float(v[-1]) for k, v in dgp.truth(trial).items() if isinstance(k, str)}
        reqs = {
            "tmle": evidence.with_rows(requests.doubly_robust_request(
                "dose", "tmle", "shift", shifts=SHIFTS, contrasts=(("down", "up"),), draws=4, seed=index)),
            "aipw": requests.doubly_robust_request("dose", "aipw", "shift", shifts=SHIFTS, draws=4, seed=index),
        }
        row = {"index": index, "truth": truth}
        with tempfile.TemporaryDirectory(prefix="causal_er_lmtp_") as workdir:
            reports, _, failures = evidence.run_mantra(binary, models.model_package("dose"), dgp.events_document(trial), reqs, workdir)
            if reports is None or "tmle" not in reports:
                row["failure"] = failures
                report["rows"].append(row)
                continue
            for name, rep in reports.items():
                row[f"mantra_{name}"] = evidence.curve_at_horizon(rep)
                row[f"mantra_{name}_se"] = {c["regime"]: c["influence_curve"]["standard_error"] for c in rep["grids"][0]["curve"]}
            Path(workdir, "wide.csv").write_bytes(wide_rows(reports["tmle"]["grids"][0]["rows"], dgp.N_INTERVALS).encode())
            Path(workdir, "config.json").write_bytes(json.dumps({
                "intervals": dgp.N_INTERVALS, "shifts": dict(SHIFTS), "seed": 1000 + index, "folds": 2, "trim": 0.999,
            }).encode())
            script = Path(workdir, "compare.R")
            script.write_bytes(R_SCRIPT.encode())
            done = subprocess.run(["Rscript", str(script), workdir], capture_output=True, text=True)
            if done.returncode != 0:
                row["failure"] = {"stage": "lmtp", "reason": done.stderr.strip()[-600:]}
                report["rows"].append(row)
                print(f"{index}: lmtp failed: {done.stderr.strip()[-200:]}", flush=True)
                continue
            r = json.loads(Path(workdir, "out.json").read_text())
        report["versions"] = r["versions"]
        try:
            # jsonlite may write a length-one numeric as a one-element array.
            row["lmtp"] = {k: scalar(v["risk"]) for k, v in r["estimates"].items()}
            row["lmtp_se"] = {k: scalar(v["se"]) for k, v in r["estimates"].items()}
        except (ValueError, TypeError, KeyError) as error:
            # A trial lmtp ran but gave no usable number stays in the denominator by name.
            row["failure"] = {"stage": "lmtp", "reason": f"no estimate: {error}"}
            report["rows"].append(row)
            print(f"{index}: lmtp gave no estimate: {error}", flush=True)
            continue
        report["rows"].append(row)
        print(f"{index}: done", flush=True)
    out = root / "validation/causal_er/followups/reports/lmtp_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # The rows first, so a summary defect never loses the run.
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    ok = [r for r in report["rows"] if "failure" not in r]
    summary = {}
    for sid, _ in SHIFTS:
        for method, pick in (("mantra_tmle", lambda r: r["mantra_tmle"][sid]), ("mantra_aipw", lambda r: r["mantra_aipw"][sid]),
                             ("lmtp_tmle", lambda r: r["lmtp"][f"{sid}_tmle"]), ("lmtp_sdr", lambda r: r["lmtp"][f"{sid}_sdr"])):
            e = [100 * (pick(r) - r["truth"][sid]) for r in ok]
            summary[f"{sid}/{method}"] = {
                "bias_pp": float(np.mean(e)) if e else None, "rmse_pp": float(np.sqrt(np.mean(np.square(e)))) if e else None,
                "bias_se_pp": float(np.std(e, ddof=1) / np.sqrt(len(e))) if len(e) > 1 else None,
            }
        d = [100 * (r["mantra_tmle"][sid] - r["lmtp"][f"{sid}_tmle"]) for r in ok]
        summary[f"{sid}/mantra_tmle_minus_lmtp_tmle"] = {
            "mean_pp": float(np.mean(d)) if d else None, "sd_pp": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "max_abs_pp": float(np.max(np.abs(d))) if d else None,
        }
    report["succeeded"] = len(ok)
    report["summary"] = summary
    evidence_provenance.stamp(report, root)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
