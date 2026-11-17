"""Issue #281's gate 4: coverage of the two-step uncertainty of MANTRA's causal exposure-response
estimates, on demand.

Per trial of the dose-mediated, PK-mediated and sparse-PK (one concentration per interval, 20%
error) fixtures, three 95% intervals for `psi(1)`, `psi(2)` and the risk difference:

* `refit`: MANTRA's subject bootstrap, stratified by arm, refitting the popPK model, re-imputing
  exposure and refitting both nuisance models on every resample (the reference method);
* `fixed_imputation`: the same bootstrap with the imputed exposures as data (the paper's);
* `delta`: `psi` plus or minus 1.96 times the delta-method standard error from the nuisance models'
  subject-clustered sandwich covariances (block diagonal: the two models' cross-covariance is
  ignored, an approximation) and the gradient of the g-functional at MANTRA's estimates with the
  standard normals held fixed (central differences of the independent functional), plus the Monte
  Carlo variance. It propagates no popPK uncertainty.

Coverage is reported against two targets: each trial's own interventional truth (the paper's,
SI E: the sampled subjects' realized counterfactual risks) and the population ACERC (the 25,000-subject
reference), which is what a subject bootstrap's interval is for. Rule (declared before the runs): an
alternative is a validated alternative only if its coverage lies within the binomial Monte Carlo
band of 95% in every fixture and no more than 2 points below `refit`'s.

    uv run python3 validation/scripts/causal_er_coverage.py . --arm pilot|standard|extended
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
import causal_er_evidence as evidence  # noqa: E402
import causal_er_oracle as oracle  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402

ARMS = {
    "pilot": {"trials": 30, "bootstrap": 50},
    "standard": {"trials": 100, "bootstrap": 100},
    "extended": {"trials": 250, "bootstrap": 200},
}
FIXTURES = {
    "dose": ("dose", None, (0, 1, 2)),
    "pk": ("pk", None, (0, 1, 2)),
    "sparse_pk": ("dose", {"c_sd": 0.2}, (1,)),
}
SEED = 2814
REFERENCE = 25000
SUBJECTS = 200
LEVELS = [1.0, 2.0]


def bootstrap_request(scenario, replicates, pop_pk, seed):
    request = requests.request(scenario, draws=10, levels=LEVELS, seed=seed)
    request["factorization"]["baseline"] = ["ARM", "B0"]
    request["identification"]["exchangeability"]["adjustment_set"] = ["ARM", "B", "B0"]
    request["uncertainty"] = {"method": "subject_bootstrap", "replicates": replicates, "level": 0.95,
                              "strata": "ARM", "pop_pk": pop_pk}
    request["outputs"] = {"person_interval_rows": True}
    return request


def delta_interval(report, draws=10, seed=0):
    grid = report["grids"][0]
    t = oracle.table(grid["rows"])
    fits = {f["role"]: f for f in grid["nuisance_fits"]}
    transition = next(f for r, f in fits.items() if r.startswith("transition"))
    hazard = fits["hazard"]
    blocks = [transition, hazard]
    if any(f["covariance"]["status"] != "available" or f["covariance"]["cluster_sandwich"] is None for f in blocks):
        return None
    theta = np.array(transition["estimates"] + hazard["estimates"])
    cov = np.zeros((6, 6))
    cov[:3, :3] = transition["covariance"]["cluster_sandwich"]
    cov[3:, 3:] = hazard["covariance"]["cluster_sandwich"]
    b0, _ = oracle.baselines(t)
    z = np.random.default_rng(seed).standard_normal((b0.size, draws, dgp.N_INTERVALS - 1))

    def psi(x):
        return oracle.psi_at(t, x[:3], x[3:], LEVELS, dgp.N_INTERVALS, z)

    grad = []
    for i in range(6):
        h = 1e-4 * max(abs(theta[i]), 1.0)
        up, down = theta.copy(), theta.copy()
        up[i] += h
        down[i] -= h
        grad.append((psi(up) - psi(down)) / (2 * h))
    grad = np.array(grad)  # [parameter, level]
    contrast = grad[:, 1] - grad[:, 0]
    out = {}
    for name, g, estimate, mc in (
        ("1.0", grad[:, 0], grid["curve"][0]["acerc"], grid["curve"][0]["mc_standard_error"]),
        ("2.0", grad[:, 1], grid["curve"][1]["acerc"], grid["curve"][1]["mc_standard_error"]),
        ("rd", contrast, grid["contrasts"][0]["risk_difference"], grid["contrasts"][0]["mc_standard_error"]),
    ):
        se = float(np.sqrt(g @ cov @ g + mc ** 2))
        out[name] = {"lower": estimate - 1.96 * se, "upper": estimate + 1.96 * se, "standard_error": se}
    return out


def intervals_of(report):
    grid = report["grids"][0]
    out = {str(c["level"]): c["interval"] for c in grid["curve"]}
    out["rd"] = grid["contrasts"][0]["interval"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--resummarize", action="store_true",
                        help="recompute the summaries of an existing report from its stored intervals")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.resummarize:
        path = root / "validation/causal_er/reports" / f"coverage_{args.arm}.json"
        report = json.loads(path.read_text())
        summarize(report)
        path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
        print(f"resummarized {path}")
        return
    arm = ARMS[args.arm]
    binary = str(root / "target/release/mantra")
    started = time.time()
    report = {"schema": "mantra.causal-er-coverage/v1", "arm": args.arm, "configuration": arm,
              "fixtures": {}, "rule": "an alternative is validated only if its coverage lies within the binomial Monte Carlo band of 95% in every fixture and no more than 2 points below refit's"}
    for f, (name, (scenario, overrides, observations)) in enumerate(FIXTURES.items()):
        param = dict(dgp.SCENARIOS[scenario], **(overrides or {}))
        reference = dgp.simulate(scenario, REFERENCE, np.random.default_rng([SEED, f]), param=param)

        def one(index):
            trial = dgp.sample_trial(reference, SUBJECTS, np.random.default_rng([SEED, f, index]))
            truth = {str(level): float(v[-1]) for level, v in dgp.truth(trial).items() if level in LEVELS}
            truth["rd"] = truth["2.0"] - truth["1.0"]
            doc = dgp.events_document(trial, observations=observations)
            row = {"index": index, "truth": truth}
            for method in ("refit", "fixed_imputation"):
                clock = time.time()
                with tempfile.TemporaryDirectory(prefix="causal_er_cov_") as workdir:
                    out, failure = evidence.run_mantra(binary, scenario, doc,
                                                       bootstrap_request(scenario, arm["bootstrap"], method, 100 + index),
                                                       workdir, threads=4)
                row[f"{method}_seconds"] = time.time() - clock
                if out is None:
                    row[method] = {"failure": failure}
                    continue
                boot = out["statistical_uncertainty"]
                row[method] = {"intervals": intervals_of(out), "replicates": boot["replicates"]}
                if method == "refit":
                    row["estimate"] = {str(c["level"]): c["acerc"] for c in out["grids"][0]["curve"]}
                    row["estimate"]["rd"] = out["grids"][0]["contrasts"][0]["risk_difference"]
                    try:
                        row["delta"] = {"intervals": delta_interval(out, seed=index)}
                    except Exception as error:  # noqa: BLE001 - recorded, never hidden
                        row["delta"] = {"failure": {"stage": "delta", "reason": repr(error)}}
            return row

        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(one, range(arm["trials"])))
        report["fixtures"][name] = {"rows": rows,
                                    "binomial_band": 1.96 * float(np.sqrt(0.95 * 0.05 / arm["trials"]))}
        print(f"{name}: done", flush=True)
    summarize(report)
    report["seconds"] = round(time.time() - started, 1)
    evidence_provenance.stamp(report, root)
    out = root / "validation/causal_er/reports" / f"coverage_{args.arm}.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out} in {report['seconds']} s")


def population_truth(f, name):
    scenario, overrides, _ = FIXTURES[name]
    param = dict(dgp.SCENARIOS[scenario], **(overrides or {}))
    reference = dgp.simulate(scenario, REFERENCE, np.random.default_rng([SEED, f]), param=param)
    truth = {str(level): float(v[-1]) for level, v in dgp.truth(reference).items() if level in LEVELS}
    truth["rd"] = truth["2.0"] - truth["1.0"]
    return truth


# The owner's tolerance, declared after the standard arm and before the extended arm's results were
# read: coverage within the binomial band widened by two points on each side. The pre-declared rule
# (`verdict`) is reported unchanged beside it.
TOLERANCE = {"points": 0.02, "declared": "2026-11-17, after the standard arm, before the extended arm's results"}


def summarize(report):
    """Coverage and width per method against both targets, and the verdict on each."""
    for f, (name, fixture) in enumerate(report["fixtures"].items()):
        rows = fixture["rows"]
        fixture["population_truth"] = population_truth(list(FIXTURES).index(name), name)
        summary = {}
        for method in ("refit", "fixed_imputation", "delta"):
            ok = [r for r in rows if method in r and r[method].get("intervals")]
            summary[method] = {"trials": len(rows), "succeeded": len(ok)}
            for q in ("1.0", "2.0", "rd"):
                iv = [r[method]["intervals"][q] for r in ok]
                summary[method][q] = {
                    "coverage": float(np.mean([i["lower"] <= r["truth"][q] <= i["upper"] for i, r in zip(iv, ok)])) if iv else None,
                    "population_coverage": float(np.mean([i["lower"] <= fixture["population_truth"][q] <= i["upper"] for i in iv])) if iv else None,
                    "mean_width": float(np.mean([i["upper"] - i["lower"] for i in iv])) if iv else None,
                }
            seconds = [r.get(f"{method}_seconds") for r in rows if r.get(f"{method}_seconds")]
            summary[method]["mean_seconds"] = float(np.mean(seconds)) if seconds else None
        estimates = np.array([r["estimate"]["rd"] for r in rows if "estimate" in r])
        summary["empirical_sd_rd"] = float(np.std(estimates, ddof=1)) if estimates.size > 1 else None
        fixture["summary"] = summary
    band = {n: v["binomial_band"] for n, v in report["fixtures"].items()}
    report["verdict"] = verdicts(report, band, 0.0)
    report["tolerance"] = TOLERANCE
    report["verdict_tolerant"] = verdicts(report, band, TOLERANCE["points"])


def verdicts(report, band, widen):
    """The rule over every fixture and quantity, the band around 95% widened by `widen` on each side."""
    verdict = {}
    for target in ("coverage", "population_coverage"):
        for method in ("refit", "fixed_imputation", "delta"):
            ok = True
            for n, v in report["fixtures"].items():
                for q in ("1.0", "2.0", "rd"):
                    c, ref = v["summary"][method][q][target], v["summary"]["refit"][q][target]
                    if c is None or abs(c - 0.95) > band[n] + widen or (ref is not None and c < ref - 0.02):
                        ok = False
            name = "nominal" if method == "refit" else "validated_alternative"
            verdict.setdefault(target, {})[method] = name if ok else ("not_nominal" if method == "refit" else "not_validated")
    return verdict


if __name__ == "__main__":
    main()
