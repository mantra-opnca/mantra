"""Coverage of the doubly robust estimators' two uncertainties (issue #338), on demand.

Per trial of the doubly robust arm's titration process (`DR_PARAM` of
`causal_er_followups_evidence.py`; 500 subjects), `LongitudinalTmle` and `LongitudinalAipw` over the
binned levels `e = 1.0, 1.5` (half-width 0.6) and the shifts `+0.1`, `-0.1`, with two 95% intervals
each for the arms and the contrast:

* `influence_curve`: the Wald interval from the efficient influence curve's empirical variance, the
  estimator's own asymptotic uncertainty (it treats the imputed exposures as data and propagates no
  popPK uncertainty);
* `bootstrap`: MANTRA's subject bootstrap, stratified by arm, with the imputed exposures held as
  data (`fixed_imputation`) and the exposure density and sequential regressions refit on every
  resample.

Coverage is reported against each trial's own interventional truth (the sampled subjects' realized
counterfactual risks) and against the population truth (the 25,000-subject reference). Rule,
declared before the runs: an interval is nominal if its coverage lies within the binomial Monte Carlo
band of 95% for every estimand.

    uv run python3 validation/scripts/causal_er_followups_coverage.py . --arm pilot|standard
"""

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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

ARMS = {
    "pilot": {"trials": 30, "bootstrap": 50},
    "standard": {"trials": 100, "bootstrap": 100},
}
SEED = 3381
REFERENCE = 25000
SUBJECTS = 500
LEVELS = (1.0, 1.5)
ESTIMATORS = {
    "tmle_bin": dict(estimator="tmle", regime=fixtures.BIN_HALF_WIDTH, levels=LEVELS, contrasts=((1.0, 1.5),)),
    "aipw_bin": dict(estimator="aipw", regime=fixtures.BIN_HALF_WIDTH, levels=LEVELS, contrasts=((1.0, 1.5),)),
    "tmle_shift": dict(estimator="tmle", regime="shift", shifts=evidence.SHIFTS, contrasts=(("down", "up"),)),
}
QUANTITIES = {"tmle_bin": ("1.0", "1.5", "rd"), "aipw_bin": ("1.0", "1.5", "rd"), "tmle_shift": ("up", "down", "rd")}


def request_for(name, replicates, seed):
    spec = ESTIMATORS[name]
    request = requests.doubly_robust_request("dose", spec["estimator"], spec["regime"], levels=spec.get("levels", ()),
                                             shifts=spec.get("shifts", ()), contrasts=spec["contrasts"], seed=seed)
    request["uncertainty"] = {"method": "subject_bootstrap", "replicates": replicates, "level": 0.95,
                              "strata": "ARM", "pop_pk": "fixed_imputation"}
    return request


def intervals_of(report):
    grid = report["grids"][0]
    out = {"influence_curve": {}, "bootstrap": {}}
    for c in grid["curve"]:
        key = c["regime"] if c.get("regime") is not None else str(c["level"])
        ic = c["influence_curve"]
        out["influence_curve"][key] = {"lower": ic["lower"], "upper": ic["upper"]}
        out["bootstrap"][key] = c["interval"]
    contrast = grid["contrasts"][0]
    ic = contrast.get("influence_curve")
    out["influence_curve"]["rd"] = {"lower": ic["lower"], "upper": ic["upper"]} if ic else None
    out["bootstrap"]["rd"] = contrast["interval"]
    estimate = {(c["regime"] if c.get("regime") is not None else str(c["level"])): c["acerc"] for c in grid["curve"]}
    estimate["rd"] = contrast["risk_difference"]
    return out, estimate


def truth_of(trial):
    t = {str(k): float(v[-1]) for k, v in dgp.truth(trial).items()}
    return {
        "tmle_bin": {"1.0": t["bin1"], "1.5": t["bin15"], "rd": t["bin15"] - t["bin1"]},
        "aipw_bin": {"1.0": t["bin1"], "1.5": t["bin15"], "rd": t["bin15"] - t["bin1"]},
        "tmle_shift": {"up": t["up"], "down": t["down"], "rd": t["up"] - t["down"]},
    }


def summarize(report):
    rows = report["rows"]
    population = report["population_truth"]
    band = report["binomial_band"]
    summary = {}
    for name, quantities in QUANTITIES.items():
        ok = [r for r in rows if name in r and "intervals" in r[name]]
        summary[name] = {"trials": len(rows), "succeeded": len(ok)}
        for method in ("influence_curve", "bootstrap"):
            summary[name][method] = {}
            for q in quantities:
                iv = [(r[name]["intervals"][method][q], r["truth"][name][q]) for r in ok if r[name]["intervals"][method][q]]
                summary[name][method][q] = {
                    "coverage": float(np.mean([i["lower"] <= t <= i["upper"] for i, t in iv])) if iv else None,
                    "population_coverage": float(np.mean([i["lower"] <= population[name][q] <= i["upper"] for i, _ in iv])) if iv else None,
                    "mean_width": float(np.mean([i["upper"] - i["lower"] for i, _ in iv])) if iv else None,
                }
            values = [summary[name][method][q]["coverage"] for q in quantities]
            summary[name][method]["verdict"] = (
                "nominal" if all(v is not None and abs(v - 0.95) <= band for v in values) else "not_nominal")
        estimates = np.array([r[name]["estimate"]["rd"] for r in ok])
        summary[name]["empirical_sd_rd"] = float(np.std(estimates, ddof=1)) if estimates.size > 1 else None
        seconds = [r[name]["seconds"] for r in ok]
        summary[name]["mean_seconds"] = float(np.mean(seconds)) if seconds else None
    report["summary"] = summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--binary", default=None)
    parser.add_argument("--trials", type=int, default=None, help="probe: override the arm's trial count")
    parser.add_argument("--output", default=None, help="probe: write the report here instead of the arm's file")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    arm = dict(ARMS[args.arm])
    if args.trials is not None:
        arm["trials"] = args.trials
    binary = args.binary or str(root / "target/release/mantra")
    started = time.time()
    reference = dgp.simulate("dose", REFERENCE, np.random.default_rng([SEED, 0]), param=evidence.DR_PARAM,
                             interventions=(None, *fixtures.SHIFTS, *fixtures.BINS))
    population_truth = truth_of(reference)
    package = models.model_package("dose")

    def one(index):
        trial = dgp.sample_trial(reference, SUBJECTS, np.random.default_rng([SEED, 1, index]))
        row = {"index": index, "truth": truth_of(trial)}
        doc = dgp.events_document(trial)
        reqs = {name: request_for(name, arm["bootstrap"], 100 + index) for name in ESTIMATORS}
        clock = time.time()
        with tempfile.TemporaryDirectory(prefix="causal_er_dr_cov_") as workdir:
            reports, _, failures = evidence.run_mantra(binary, package, doc, reqs, workdir, threads=2)
        elapsed = time.time() - clock
        if reports is None:
            row["failure"] = failures
            return row
        for name, report in reports.items():
            intervals, estimate = intervals_of(report)
            row[name] = {"intervals": intervals, "estimate": estimate, "seconds": elapsed / len(reqs),
                         "bootstrap_replicates": report["statistical_uncertainty"]["replicates"]}
        for name, failure in failures.items():
            row[name] = {"failure": failure}
        return row

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one, range(arm["trials"])))
    report = {"schema": "mantra.causal-er-followups-coverage/v1", "arm": args.arm, "configuration": arm,
              "rule": "an interval is nominal if its coverage lies within the binomial Monte Carlo band of 95% for every estimand",
              "population_truth": population_truth, "rows": rows,
              "binomial_band": 1.96 * float(np.sqrt(0.95 * 0.05 / arm["trials"]))}
    summarize(report)
    report["seconds"] = round(time.time() - started, 1)
    evidence_provenance.stamp(report, root)
    out = Path(args.output) if args.output else root / "validation/causal_er/followups/reports" / f"coverage_{args.arm}.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out} in {report['seconds']} s")


if __name__ == "__main__":
    main()
