#!/usr/bin/env python3
"""The nonlinear PK reference of prior-aware decisions (issue #383), on demand.

A bounded one-compartment CL/V model (`validation/posterior_sbc/fixtures/iv_bolus.model.json`)
under its declared prior (lognormal CL, V and sigma on the natural measure, an inverse-Wishart),
whose posterior Stan samples from a separately written program
(`validation/posterior_stan/fixtures/iv_bolus.stan`, issue #304). Scenarios at declared truths:

* `rich`: 24 subjects at the calibration study's times, the truth at the prior's centre;
* `sparse`: 6 subjects at two times, where the posterior is wider and skewed;
* `conflict`: 12 subjects whose CL is three prior SDs above the prior's centre;
* `minimal`: 3 subjects at one time each, a failure path for the local approximation.

On each: the MAP fit's `posterior_local` (the local Gaussian a design decision reads), MANTRA's
NUTS, MANTRA's Metropolis-Gibbs and Stan's NUTS. Natural contrasts are compared, not only chart coordinates: CL, V, the
half-life `ln 2 V / CL`, the AUC of the dose `D / CL`, and the exceedance `P(CL > 1.25 x 4)`.

* Each MANTRA sampler against Stan: each contrast's mean and SD differ by under 4 combined MCSEs
  (the criterion). Metropolis-Gibbs keeps 4000 transitions per chain to NUTS's 1000, as
  `validation/posterior_stan/` does.
* The local Gaussian against Stan: its error in posterior SDs and its SD ratio are reported, the
  approximation's support stated, never gated; where the MAP or `posterior_local` fails, the
  failure is the record.

    uv run python3 validation/scripts/bayesian_design_stan.py . [--workers N]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import posterior_sbc as sbc  # noqa: E402
import posterior_stan as ps  # noqa: E402

STAN_FILE = "validation/posterior_stan/fixtures/iv_bolus.stan"
CHAINS, WARMUP, DRAWS = 4, 1000, 1000
# Kept transitions per chain of each MANTRA sampler (posterior_stan.py's arms).
SAMPLERS = {"nuts": DRAWS, "metropolis-gibbs": 4000}
GAUSSIAN_DRAWS = 40000
CRITERION_Z = 4.0
EXCEEDANCE = 1.25 * 4.0
SCENARIOS = {
    "rich": {"subjects": 24, "times": None, "cl": 4.0, "v": 20.0, "seed": 1},
    "sparse": {"subjects": 6, "times": [0.5, 8.0], "cl": 4.0, "v": 20.0, "seed": 2},
    "conflict": {"subjects": 12, "times": None, "cl": 4.0 * math.exp(3 * 0.3), "v": 20.0, "seed": 3},
    "minimal": {"subjects": 3, "times": [2.0], "cl": 4.0, "v": 20.0, "seed": 4},
}
CONTRASTS = ["CL", "V", "half_life", "auc", "p_cl_exceeds"]


def generate(scenario):
    s = SCENARIOS[scenario]
    times = np.array(s["times"] or sbc.TIMES)
    rng = np.random.default_rng([383, s["seed"]])
    omega = np.array(sbc.IW_M)
    eta = rng.multivariate_normal(np.zeros(2), omega, size=s["subjects"], method="cholesky")
    cl_i, v_i = s["cl"] * np.exp(eta[:, :1]), s["v"] * np.exp(eta[:, 1:])
    c = sbc.DOSE / v_i * np.exp(-cl_i / v_i * times)
    sigma = math.exp(sbc.LOGNORMAL["SIGMA_PROP"][0])
    y = c * (1.0 + sigma * rng.standard_normal(c.shape))
    return times, y


def events(times, y):
    records, row = [], 0
    for i in range(y.shape[0]):
        records.append({"subject": f"s{i:03d}", "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": sbc.DOSE})
        row += 1
        for j, t in enumerate(times):
            records.append({"subject": f"s{i:03d}", "time": float(t), "order": None, "source_row": row,
                            "kind": "observation", "value": float(y[i, j])})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def contrasts(log_cl, log_v):
    cl, v = np.exp(log_cl), np.exp(log_v)
    return {"CL": cl, "V": v, "half_life": math.log(2.0) * v / cl, "auc": sbc.DOSE / cl,
            "p_cl_exceeds": (cl > EXCEEDANCE).astype(float)}


def chain_summary(by_chain):
    """`by_chain`: (chains, n) of one contrast; mean, SD and their MCSEs (posterior_stan's estimator)."""
    x = np.asarray(by_chain)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    if sd == 0.0:
        return {"mean": mean, "sd": 0.0, "mcse_mean": 0.0, "mcse_sd": 0.0}
    e = ps.ess(x)
    squared = (x - mean) ** 2
    return {"mean": mean, "sd": sd, "mcse_mean": sd / math.sqrt(e),
            "mcse_sd": math.sqrt(squared.var(ddof=1) / ps.ess(squared)) / (2 * sd)}


def run_map(binary, model, work):
    out = subprocess.run([binary, "fit", str(model), str(work / "events.json"), "--population-prior",
                          str(work / "prior.json"), "--bundle", str(work / "map"), "--threads", "1", "--overwrite"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return {"failed": (out.stderr.strip().splitlines() or ["no message"])[-1]}
    u = json.loads((work / "map" / "parameter-uncertainty.json").read_text())
    local = u.get("posterior_local")
    if not local or not local.get("coordinate_matrix_summary", {}).get("covariance"):
        reason = (local or {}).get("coordinate_matrix_summary", {}).get("unavailable", "absent")
        return {"failed": f"posterior_local unavailable: {reason}"}
    summary = local["coordinate_matrix_summary"]
    labels = summary["parameters"]
    point = dict(zip(labels, u["fitted_point"]["coordinates"]))
    cov = np.array(summary["covariance"])
    k = [labels.index("log_CL"), labels.index("log_V")]
    return {"outcome": local["metric_spectrum"]["outcome"], "mean": [point["log_CL"], point["log_V"]],
            "cov": cov[np.ix_(k, k)].tolist()}


def run_sampler(binary, model, work, seed, sampler):
    rules = {"seed": seed, "chains": CHAINS, "warmup": WARMUP, "draws": SAMPLERS[sampler], "start": {"kind": "prior"}}
    (work / f"rules-{sampler}.json").write_bytes(json.dumps(rules).encode())
    out = subprocess.run([binary, "fit", str(model), str(work / "events.json"), "--optimizer", sampler,
                          "--population-objective", "bayesian-joint-continuous", "--population-prior",
                          str(work / "prior.json"), "--sampling-request", str(work / f"rules-{sampler}.json"),
                          "--bundle", str(work / sampler), "--threads", "1"], capture_output=True, text=True)
    if out.returncode != 0:
        return {"failed": (out.stderr.strip().splitlines() or ["no message"])[-1]}, None
    sample = json.loads((work / sampler / "stage-result.json").read_text())["payload"]["result"]
    rows = [json.loads(line) for line in (work / sampler / "posterior-draws.ndjson").read_text().splitlines()[1:]]
    chart = np.array([[r["population"] for r in rows if r["chain"] == c] for c in range(CHAINS)])
    meta = {"qualified": sample["qualification"]["qualified"], "reasons": sample["qualification"].get("reasons", []),
            "divergences": sample["counts"].get("divergences", 0)}
    return meta, chart


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = str(root / "target/release/mantra")
    model = root / sbc.MODEL
    stan_env = Path(os.environ.get("MANTRA_STAN_ENV", Path.home() / ".mantra-envs/stan"))
    scratch = Path(tempfile.mkdtemp(prefix="bayesian-design-stan-"))
    cmdstan = sorted((stan_env / "cmdstan").glob("cmdstan-*"))
    if not (stan_env / "bin/python").exists() or not cmdstan:
        sys.exit(f"this study needs cmdstanpy and CmdStan in {stan_env} (set MANTRA_STAN_ENV)")
    report = {"scenarios": {}, "samplers": SAMPLERS,
              "criterion": f"|difference| < {CRITERION_Z} combined MCSE (each MANTRA sampler against Stan's NUTS)"}
    fits, local = [], {}
    for name in SCENARIOS:
        times, y = generate(name)
        work = scratch / name
        work.mkdir()
        (work / "events.json").write_bytes(json.dumps(events(times, y)).encode())
        (work / "prior.json").write_bytes(json.dumps(sbc.prior("mode")).encode())
        started = time.time()
        local[name] = {"map": run_map(binary, model, work)}
        local[name]["samples"] = {sampler: run_sampler(binary, model, work, 20_000 + SCENARIOS[name]["seed"], sampler)
                                  for sampler in SAMPLERS}
        local[name]["seconds"] = time.time() - started
        data = {"N": y.shape[0], "T": len(times), "times": times.tolist(), "dose": sbc.DOSE, "y": y.tolist(),
                "mu": [m for m, _ in sbc.LOGNORMAL.values()], "sd": [s for _, s in sbc.LOGNORMAL.values()],
                "df": sbc.IW_DF, "psi": ((sbc.IW_DF + 3) * np.array(sbc.IW_M)).tolist()}
        inits = []
        for chain in range(CHAINS):
            rng = np.random.default_rng([383, SCENARIOS[name]["seed"], chain])
            inits.append({"log_cl": rng.normal(math.log(4.0), 0.1), "log_v": rng.normal(math.log(20.0), 0.1),
                          "log_sigma": math.log(0.1), "c00": 0.5 * math.log(0.1), "c10": 0.0,
                          "c11": 0.5 * math.log(0.1), "w": np.zeros((y.shape[0], 2)).tolist()})
        fits.append({"name": name, "data": data, "seed": 30_000 + SCENARIOS[name]["seed"], "adapt_delta": 0.95,
                     "max_treedepth": 10, "warmup": WARMUP, "draws": DRAWS, "inits": inits})
    config = scratch / "stan-config.json"
    config.write_bytes(json.dumps({"stan_file": str(root / STAN_FILE), "workers": args.workers, "fits": fits,
                                   "points": []}).encode())
    out = scratch / "stan-out.json"
    subprocess.run([str(stan_env / "bin/python"), str(HERE / "posterior_stan_cmdstan.py"), str(config), str(out)],
                   check=True, env={**os.environ, "CMDSTAN": str(cmdstan[-1])})
    stan = json.loads(out.read_text())
    report["versions"] = stan["versions"]
    gates = []
    for name in SCENARIOS:
        record = {"truth": {k: SCENARIOS[name][k] for k in ("subjects", "cl", "v")},
                  "times": SCENARIOS[name]["times"] or sbc.TIMES, "seconds": local[name]["seconds"]}
        s = stan["fits"][name]
        if "failed" in s:
            record["stan"] = s
            report["scenarios"][name] = record
            continue
        stan_chart = np.array([c["draws"] for c in s["chains"]])
        stan_c = contrasts(stan_chart[..., 0], stan_chart[..., 1])
        record["stan"] = {"divergences": sum(c["divergences"] for c in s["chains"]),
                          "summary": {k: chain_summary(v) for k, v in stan_c.items()}}
        record["mantra"] = {}
        for sampler, (meta, chart) in local[name]["samples"].items():
            record["mantra"][sampler] = meta
            if chart is None:
                continue
            sampled = contrasts(chart[..., 0], chart[..., 1])
            meta["summary"] = {k: chain_summary(v) for k, v in sampled.items()}
            for k in CONTRASTS:
                a, b = meta["summary"][k], record["stan"]["summary"][k]
                for stat in ("mean", "sd"):
                    se = math.hypot(a[f"mcse_{stat}"], b[f"mcse_{stat}"])
                    z = (a[stat] - b[stat]) / se if se > 0 else 0.0
                    gates.append({"scenario": name, "sampler": sampler, "contrast": k, "statistic": stat,
                                  "z": z, "passed": abs(z) < CRITERION_Z})
        m = local[name]["map"]
        record["local_gaussian"] = m
        if "failed" not in m:
            rng = np.random.default_rng([383, 99, SCENARIOS[name]["seed"]])
            draws = rng.multivariate_normal(m["mean"], m["cov"], size=GAUSSIAN_DRAWS, method="cholesky")
            g = contrasts(draws[:, 0], draws[:, 1])
            record["local_gaussian"]["error_in_posterior_sd"] = {}
            record["local_gaussian"]["sd_ratio"] = {}
            for k in CONTRASTS:
                ref = record["stan"]["summary"][k]
                mean, sd = float(g[k].mean()), float(g[k].std(ddof=1))
                record["local_gaussian"]["error_in_posterior_sd"][k] = (mean - ref["mean"]) / ref["sd"] if ref["sd"] else None
                record["local_gaussian"]["sd_ratio"][k] = sd / ref["sd"] if ref["sd"] else None
        report["scenarios"][name] = record
    report["gates"] = gates
    report["passed"] = all(g["passed"] for g in gates)
    path = root / "validation/bayesian_design/reports/nonlinear_reference.json"
    path.write_bytes((json.dumps(evidence_provenance.stamp(report, root), indent=1) + "\n").encode())
    print("wrote", path, "passed" if report["passed"] else "FAILED")


if __name__ == "__main__":
    main()
