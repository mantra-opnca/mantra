#!/usr/bin/env python3
"""Posterior predictive checks of a sampled posterior (issue #304), every commit.

Writes `validation/posterior_predictive/`: its fixtures, `reports/evidence.json`, the three VPC
summaries under `reports/summaries/` and their figures under `assets/`. Every step is the CLI:

1. The VPC layer's design (`vpc_evidence.py`: 45 subjects on 50, 100 or 200 mg orally, eleven
   samples each) simulated once from the basic study's truth model, with no limit of quantification
   (the samplers refuse a censored record).
2. `mantra fit --optimizer metropolis-gibbs --population-objective bayesian-joint-continuous` under
   a weakly informative prior, keeping every subject's effects (`retain_latent`), and again under a
   prior that conflicts with the data on Ka (the control).
3. `mantra simulate --posterior-sample` at 200 of the retained draws (every 40th or 120th of each
   chain): new subjects,
   the sampled subjects at their drawn effects, and the control's new subjects.
4. `mantra vpc` on each simulation, and `mantra plot vpc` to draw it.

A NumPy oracle, sharing no code with the samplers or the simulator, then reads the draws file under
the digest the stage result records and checks: that each replicate is the draw the thinning rule
selects, with its natural values mapped from the draw's chart coordinates; every simulated
prediction from the one-compartment closed form at the replicate's values and the record's effects;
that a sampled subject's effects are its own at that draw; that new subjects' effects follow each
draw's own Omega (a chi-square statistic) and the residuals each draw's own residual parameters; and
every VPC statistic (`vpc_evidence.oracle`). `render_posterior_predictive.py` renders the README and
fails where a bound it states does not hold.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vpc_evidence as vpc  # noqa: E402

LAYER = "validation/posterior_predictive"
MODEL = vpc.INITIAL
SEED = 2304
CHAINS = 4
# Per sample: its prior, its sampling request and the thinning that leaves 200 replicates. The
# control's posterior mixes more slowly (with Ka held, CL and V trade off), so it runs longer and is
# qualified too: a check that flags it is not reading an unconverged sample.
SAMPLES = {
    "posterior": {"prior": "prior.json", "request": "sampling.json", "warmup": 1000, "draws": 2000,
                  "retain_latent": True, "thin": 40},
    "conflict": {"prior": "prior_conflict.json", "request": "sampling_conflict.json", "warmup": 2000,
                 "draws": 6000, "retain_latent": False, "thin": 120},
}
TOLERANCE = 1e-9

PRIOR = {
    "schema_version": "mantra.population-prior/v1alpha1",
    "factors": [
        {"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 1.4, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "V", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "Ka", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 0.0, "sigma": 0.7}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -3.5, "sigma": 1.0}},
        {"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -2.8, "sigma": 1.0}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
         "input": {"convention": "mode", "matrix": [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]],
                   "df": 6.0}},
    ],
}
# The control: Ka held near 0.3 /h by its prior, a quarter of the value the data were simulated at.
CONFLICT_KA = {"kind": "scalar", "parameter": "Ka", "measure": "natural",
               "family": {"kind": "lognormal", "mu": round(math.log(0.3), 6), "sigma": 0.05}}

CHECKS = [
    # name, sample, subjects, simulation seed, what it is
    ("new_subjects", "posterior", "new", 3041, "new subjects at each selected draw"),
    ("sampled_subjects", "posterior", "sampled", 3042, "the sampled subjects at their drawn effects (in-sample)"),
    ("conflict_control", "conflict", "new", 3043, "control: new subjects under a prior in conflict with the data on Ka"),
]


def request():
    """The VPC layer's ordinary check, with no limit of quantification."""
    base = vpc.request()
    del base["simulated_lloq"]
    return base


def population(binary, scratch, fixtures):
    design = scratch / "design.events.json"
    vpc.write_json(design, vpc.events(lambda s, r: 1.0))
    once = scratch / "truth_once.json"
    vpc.run(binary, "simulate", vpc.TRUTH, str(design), "--replicates", "1", "--seed", str(SEED),
            "--output", str(once))
    drawn = {(r["subject"], r["source_row"]): r["simulated_observation"]
             for r in json.loads(once.read_text())["records"]}
    observed = fixtures / "observed.events.json"
    vpc.write_json(observed, vpc.events(lambda s, r: float(f"{drawn[(s, r)]:.6g}")))
    return observed


def sample(binary, observed, prior_path, rules_path, bundle):
    vpc.run(binary, "fit", MODEL, str(observed), "--optimizer", "metropolis-gibbs",
            "--population-objective", "bayesian-joint-continuous", "--population-prior", str(prior_path),
            "--sampling-request", str(rules_path), "--bundle", str(bundle))
    result = json.loads((bundle / "stage-result.json").read_text())
    return result["payload"]["posterior_sample"] if "posterior_sample" in result["payload"] else result["payload"]


def find(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = find(item, key)
            if found is not None:
                return found
    return None


# --- The oracle -------------------------------------------------------------------------------


def read_draws(bundle, recorded_sha256):
    """The draws file, read only if its bytes are the ones the stage result records."""
    data = (bundle / "posterior-draws.ndjson").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    lines = data.decode().splitlines()
    header = json.loads(lines[0])["stream_header"]
    draws = [json.loads(line) for line in lines[1:]]
    return digest == recorded_sha256, digest, header, draws


def omega_of(coordinates, names, q):
    """Omega from its row-major log-Cholesky chart coordinates: `L_jj = exp(c)`, `L_jk = c` below."""
    lower = np.zeros((q, q))
    for value, name in zip(coordinates, names):
        j, k = (int(i) for i in name.split("_")[-2:])
        lower[j, k] = math.exp(value) if j == k else value
    return lower @ lower.T


def natural_of(draw, header):
    """The natural values the predictive report lists, mapped from the draw's chart coordinates by
    hand: the five fixed and residual parameters are on the log chart, Omega on the log-Cholesky."""
    names = header["parameters"]
    population = draw["population"]
    fixed = [math.exp(population[names.index(f"log_{p}")]) for p in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP")]
    omega_names = [n for n in names if n.startswith("omega_log_cholesky_")]
    q = int((math.isqrt(8 * len(omega_names) + 1) - 1) // 2)
    omega = omega_of([population[names.index(n)] for n in omega_names], omega_names, q)
    cells = [omega[j, k] for j in range(omega.shape[0]) for k in range(j + 1)]
    return fixed + cells, omega


def relative(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


def oracle_simulation(report, header, draws, observed_doc, subjects_mode, thin):
    """Everything the oracle recomputes of one posterior predictive simulation."""
    by_key = {(d["chain"], d["draw"]): d for d in draws}
    expected = [(d["chain"], d["draw"]) for d in draws if d["draw"] % thin == 0]
    picked = [(r["chain"], r["draw"]) for r in report["replicate_draws"]]
    natural_gap = 0.0
    omegas, sigmas = [], []
    for replicate in report["replicate_draws"]:
        natural, omega = natural_of(by_key[(replicate["chain"], replicate["draw"])], header)
        natural_gap = max(natural_gap, max(relative(a, b) for a, b in zip(natural, replicate["natural"])))
        omegas.append(omega)
        sigmas.append(natural[3:5])
    doses = {r["subject"]: r["amount"] for r in observed_doc["records"] if r["kind"] == "dose"}
    subject_index = {s: i for i, s in enumerate(header.get("subjects", []))}
    prediction_gap, eta_mismatches = 0.0, 0
    quadratic, quadratic_package, standardized = [], [], []
    package = np.array(json.loads(Path(MODEL).read_text())["scientific_model"]["random_effects"][0]["covariance"])
    package_inverse = np.linalg.inv(package)
    seen = set()
    for record in report["simulation"]["records"]:
        replicate = report["replicate_draws"][record["replicate"]]
        cl, v, ka = replicate["natural"][:3]
        eta = record["eta"]
        expected_prediction = vpc.pred(doses[record["subject"]], record["time"], cl * math.exp(eta[0]),
                                       v * math.exp(eta[1]), ka * math.exp(eta[2]))
        prediction_gap = max(prediction_gap, relative(record["prediction"], expected_prediction))
        sa, sp = sigmas[record["replicate"]]
        standardized.append((record["simulated_observation"] - record["prediction"])
                            / math.sqrt(sa * sa + (sp * record["prediction"]) ** 2))
        key = (record["replicate"], record["subject"])
        if key in seen:
            continue
        seen.add(key)
        if subjects_mode == "sampled":
            drawn = by_key[(replicate["chain"], replicate["draw"])]["eta"][subject_index[record["subject"]]]
            eta_mismatches += int(drawn != eta)
        else:
            x = np.array(eta)
            quadratic.append(float(x @ np.linalg.solve(omegas[record["replicate"]], x)))
            quadratic_package.append(float(x @ package_inverse @ x))
    q = omegas[0].shape[0]
    out = {
        "replicates": len(picked),
        "selection_matches": picked == expected,
        "largest_natural_gap": natural_gap,
        "largest_prediction_gap": prediction_gap,
        "records": len(report["simulation"]["records"]),
        "residual_mean_square": float(np.mean(np.square(standardized))),
        "residual_z": float((np.mean(np.square(standardized)) - 1.0) / math.sqrt(2.0 / len(standardized))),
    }
    if subjects_mode == "sampled":
        out["subject_effects_compared"] = len(seen)
        out["subject_effects_mismatched"] = eta_mismatches
    else:
        n = len(quadratic)
        scale = math.sqrt(2.0 * q / n)
        out["new_subject_effects"] = n
        out["chi_square_mean"] = float(np.mean(quadratic))
        out["chi_square_z"] = float((np.mean(quadratic) - q) / scale)
        out["chi_square_z_package_omega"] = float((np.mean(quadratic_package) - q) / scale)
    return out


def outside(summary):
    """Observed percentiles outside the simulated interval, over every bin and percentile."""
    total = hits = 0
    per_quantile = {}
    for stratum in summary["strata"]:
        for b in stratum["bins"]:
            for o, s in zip(b["observed"], b["simulated"]):
                if o["value"] is None or s["lower"] is None:
                    continue
                miss = not (s["lower"] <= o["value"] <= s["upper"])
                total += 1
                hits += int(miss)
                entry = per_quantile.setdefault(o["probability"], [0, 0])
                entry[0] += int(miss)
                entry[1] += 1
    return {"points": total, "outside": hits,
            "by_percentile": [{"probability": p, "outside": h, "points": n} for p, (h, n) in sorted(per_quantile.items())]}


def summary_rows(sample_payload):
    rows = []
    for entry in find(sample_payload, "natural"):
        s = entry["summary"]
        rows.append({k: s[k] for k in ("name", "mean", "sd", "q05", "q95", "r_hat", "ess_bulk", "ess_tail")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / LAYER
    fixtures, reports, assets = layer / "fixtures", layer / "reports", layer / "assets"
    for d in (fixtures, reports / "summaries", assets):
        d.mkdir(parents=True, exist_ok=True)
    binary = args.binary
    conflict = json.loads(json.dumps(PRIOR))
    conflict["factors"][2] = CONFLICT_KA
    vpc.write_json(fixtures / "prior.json", PRIOR)
    vpc.write_json(fixtures / "prior_conflict.json", conflict)
    for rules in SAMPLES.values():
        vpc.write_json(fixtures / rules["request"], {"seed": 304, "chains": CHAINS, "warmup": rules["warmup"],
                                                      "draws": rules["draws"], "retain_latent": rules["retain_latent"]})
    vpc.write_json(fixtures / "vpc.json", request())
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        observed = population(binary, scratch, fixtures)
        observed_doc = json.loads(observed.read_text())
        samples = {}
        for name, rules in SAMPLES.items():
            bundle = scratch / f"fit-{name}"
            payload = sample(binary, observed, fixtures / rules["prior"], fixtures / rules["request"], bundle)
            record = find(payload, "draws_artifact")
            matches, digest, header, draws = read_draws(bundle, record["sha256"])
            samples[name] = {"bundle": bundle, "payload": payload, "header": header, "draws": draws,
                             "digest_matches": matches, "sha256": digest}
        checks = []
        for name, source, subjects, seed, what in CHECKS:
            s = samples[source]
            thin = SAMPLES[source]["thin"]
            simulated = scratch / f"sim-{name}"
            vpc.run(binary, "simulate", MODEL, str(observed), "--posterior-sample", str(s["bundle"]),
                    "--posterior-subjects", subjects, "--posterior-thin", str(thin), "--seed", str(seed),
                    "--bundle", str(simulated))
            report = json.loads((simulated / "simulation.json").read_text())
            manifest = json.loads((simulated / "manifest.json").read_text())
            summary_path = reports / "summaries" / f"{name}.json"
            # The report inside the bundle, not the bundle: a bundle's id names the time it was written.
            vpc.run(binary, "vpc", MODEL, str(observed), "--simulation", str(simulated / "simulation.json"),
                    "--request", str(fixtures / "vpc.json"), "--output", str(summary_path))
            summary = json.loads(summary_path.read_text())
            # The statistics, recomputed. Without a correction the oracle reads no population
            # prediction, so the posterior mean stands in for the point it would take one at.
            theta = tuple(r["mean"] for r in summary_rows(s["payload"])[:3])
            expected = vpc.oracle(request(), observed_doc, None, report["simulation"], None, theta)
            compared, mismatches, _ = vpc.compare(summary, expected)
            spec = scratch / f"{name}.plot.json"
            vpc.run(binary, "plot", "vpc", str(summary_path), "--unit", "mg/L", "--output", str(spec))
            vpc.run(binary, "plot", "render", str(spec), "--format", "png", "--output", str(assets / f"{name}.png"))
            checks.append({
                "name": name, "what": what, "sample": source, "subjects": subjects, "thin": thin, "seed": seed,
                "bundle_status": manifest["status"],
                "source": {k: report["source"].get(k, []) for k in ("optimizer", "qualified", "qualification_reasons",
                                                                     "draws_sha256", "draws_rows", "request")},
                "notes": summary["notes"],
                "oracle": oracle_simulation(report, s["header"], s["draws"], observed_doc, subjects, thin),
                "vpc_statistics_compared": compared,
                "vpc_statistics_mismatched": len(mismatches),
                "vpc_mismatches": mismatches[:5],
                "outside": outside(summary),
            })
        observations = sum(1 for r in observed_doc["records"] if r["kind"] == "observation")
        evidence = {
            "schema": "mantra.validation/posterior-predictive/v1",
            "issue": 304,
            "population": {"subjects": vpc.SUBJECTS, "doses": vpc.DOSES, "times": vpc.TIMES,
                           "observations": observations, "truth": vpc.TRUTH, "seed": SEED},
            "model": MODEL,
            "sampling": {"optimizer": "metropolis-gibbs", "chains": CHAINS, "seed": 304},
            "tolerance": TOLERANCE,
            "samples": {name: {
                **{k: SAMPLES[name][k] for k in ("prior", "request", "warmup", "draws", "retain_latent", "thin")},
                "qualification": find(s["payload"], "qualification"),
                "draws_sha256": s["sha256"],
                "draws_digest_matches": s["digest_matches"],
                "retained": len(s["draws"]),
                "natural": summary_rows(s["payload"]),
            } for name, s in samples.items()},
            "checks": checks,
        }
    vpc.write_json(reports / "evidence.json", evidence)
    print(f"wrote {LAYER}/reports/evidence.json")


if __name__ == "__main__":
    main()
