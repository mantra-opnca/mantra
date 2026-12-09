#!/usr/bin/env python3
"""Issue #379, on demand: the horseshoe's posterior on the study's 12-subject datasets, by Stan and
by MANTRA's two samplers from two starts each.

    python3 validation/scripts/covariates_bayesian_stan.py ROOT [--cell n12_s50] [--replicates 3]
        [--out PATH]

The recorded study's horseshoe at 12 subjects with half or more of the relationships real put the
largest effects near zero, where the published study has them near 0.9. This asks which of three
things that is: the sampler (MANTRA's chains start at the covariate-free fit, with every coefficient
at zero), the posterior itself under the exported priors, or neither.

For each dataset (regenerated from the study's own seeds, so its bytes are the recorded run's):

- `stan`: the same model and priors written by hand in Stan
  (`validation/covariates_bayesian/fixtures/horseshoe.stan`), two chains from each of the two starts below.
- `gibbs_base`, `nuts_base`: MANTRA's samplers from the exported package, as the study ran them.
- `gibbs_truth`, `nuts_truth`: the same from the generating values (coefficients, typical values,
  variances and error at the truth), a start on the other side of the posterior.

Each arm's summary of every coefficient is recorded with the between-chain R-hat. Stan runs through
cmdstanpy in its own environment (`MANTRA_STAN_ENV`, default `~/.mantra-envs/stan`).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import covariates_bayesian_common as common  # noqa: E402
import covariates_bayesian_study as study  # noqa: E402
import evidence_provenance  # noqa: E402
from covariates_bayesian_common import PARAMETERS, read_json, write_json  # noqa: E402

STAN = {"chains": 4, "warmup": 1000, "draws": 1000, "adapt_delta": 0.99, "max_treedepth": 12}
NUTS_RULES = {"chains": 4, "warmup": 1000, "draws": 1000, "nuts": study.NUTS}
GIBBS_RULES = {"chains": 4, "warmup": 4000, "draws": 8000}
# A proper prior on each between-subject variance, for the second question: an inverse-gamma with
# its mode at 0.1 (an SD of 0.32) and three degrees of freedom, InvGamma(1.5, 0.25), whose mean is
# 0.5 and whose variance is infinite. The exported prior leaves the variances flat.
OMEGA = {"df": 3.0, "mode": 0.1}


def r_hat(chains):
    """Split R-hat of one quantity, `chains` an array (chains, draws)."""
    half = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    within = parts.var(axis=1, ddof=1).mean()
    between = half * parts.mean(axis=1).var(ddof=1)
    if within == 0.0:
        return None
    return float(math.sqrt(((half - 1) / half * within + between / half) / within))


def summary(chains):
    flat = chains.reshape(-1)
    q = np.quantile(flat, [0.025, 0.5, 0.975])
    return {"mean": float(flat.mean()), "sd": float(flat.std(ddof=1)), "lower": float(q[0]),
            "median": float(q[1]), "upper": float(q[2]), "r_hat": r_hat(chains),
            "chain_means": [float(v) for v in chains.mean(axis=1)],
            "selected": bool(q[0] > 0.0 or q[2] < 0.0)}


def events_data(events, count):
    """The Stan data of an events document."""
    names = common.covariates(count)
    subjects = {}
    for record in events["records"]:
        s = subjects.setdefault(record["subject"], {"x": {}, "y": []})
        if record["kind"] == "covariate_value":
            s["x"][record["covariate"]] = record["value"]
        elif record["kind"] == "observation":
            s["y"].append(record["value"])
    order = sorted(subjects)
    return {"N": len(order), "T": len(common.TIMES), "K": count, "times": common.TIMES, "dose": common.DOSE,
            "duration": common.DURATION, "y": [subjects[s]["y"] for s in order],
            "x": [[subjects[s]["x"][n] for n in names] for s in order],
            "tau0": study.RHS["global"]["scale"], "slab_df": study.RHS["slab"]["df"],
            "slab_scale": study.RHS["slab"]["scale"], "omega_shape": 0.0, "omega_scale": 0.0}


def balanced(effects):
    """The same relationships and signs with the sizes dealt so that every parameter has every
    size. The study's generator deals sizes and parameters with the same period of four, so each
    size lands on one parameter: every effect of size one is on clearance."""
    order = sorted((pair for pair, e in effects.items() if e["size"] > 0.0),
                   key=lambda pair: (pair.split("~")[1], [p for p, _ in PARAMETERS].index(pair.split("~")[0])))
    out = {pair: dict(e) for pair, e in effects.items()}
    seen = {}
    for pair in order:
        parameter = pair.split("~")[0]
        j = [p for p, _ in PARAMETERS].index(parameter)
        k = seen.get(parameter, 0)
        seen[parameter] = k + 1
        size = common.SIZES[(j + k) % len(common.SIZES)]
        scale = abs(effects[pair]["effect"]) / effects[pair]["size"]
        out[pair] = {"effect": math.copysign(scale * size, effects[pair]["effect"]), "size": size}
    return out


def stan_inits(package, effects, n, count, chains):
    """Half the chains at the exported package's point (every coefficient at zero), half at the
    generating values: the two starts MANTRA's arms take. Stan's own random starts (uniform in
    [-2, 2] unconstrained, a clearance near 1 and a volume near 1) left every chain where it began,
    with 70% to 100% of its transitions divergent."""
    science = package["scientific_model"]
    values = {p["id"]: p["value"] for p in science["parameters"]}
    covariance = science["random_effects"][0]["covariance"]
    shared = {"w": [[0.0] * 4 for _ in range(n)], "lambda": [[1.0] * count for _ in range(4)], "c2": 0.25}
    base = {**shared, "log_tv": [math.log(values[t]) for _, t in PARAMETERS],
            "log_sigma": math.log(values["SIGMA_PROP"]), "omega_var": [covariance[j][j] for j in range(4)],
            "z": [[0.0] * count for _ in range(4)], "tau": study.RHS["global"]["scale"]}
    # tau = 1 and lambda = 1 with c^2 = 0.25 give s^2 = 0.2.
    scale = math.sqrt(0.2)
    truth = {**shared, "log_tv": [math.log(common.TRUTH[t]) for _, t in PARAMETERS],
             "log_sigma": math.log(common.TRUTH["sigma_prop"]), "omega_var": [common.TRUTH["omega"]] * 4,
             "z": [[effects[f"{p}~{c}"]["effect"] / scale for c in common.covariates(count)] for p, _ in PARAMETERS],
             "tau": 1.0}
    return [base if k < chains // 2 else truth for k in range(chains)]


def with_variance_prior(prior):
    """The exported prior with each variance's flat factor replaced by the inverse-gamma."""
    out = json.loads(json.dumps(prior))
    for j, factor in enumerate(out["factors"]):
        if factor["kind"] == "flat" and "effects" in factor:
            out["factors"][j] = {"kind": "inverse_wishart", "block": "IIV", "effects": factor["effects"],
                                 "input": {"convention": "mode", "matrix": [[OMEGA["mode"]]], "df": OMEGA["df"]}}
    return out


def at_truth(package, coefficients, effects):
    """The exported package with every parameter at its generating value."""
    model = json.loads(json.dumps(package))
    science = model["scientific_model"]
    for parameter in science["parameters"]:
        if parameter["id"] in coefficients:
            parameter["value"] = effects[coefficients[parameter["id"]]]["effect"]
        elif parameter["id"] == "SIGMA_PROP":
            parameter["value"] = common.TRUTH["sigma_prop"]
        else:
            parameter["value"] = common.TRUTH[parameter["id"]]
    block = science["random_effects"][0]
    size = len(block["effects"])
    block["covariance"] = [[common.TRUTH["omega"] if a == b else 0.0 for b in range(size)] for a in range(size)]
    block.pop("covariance_cholesky", None)
    return model


def mantra_arm(replicate, name, model, prior, optimizer, rules, coefficients):
    work = replicate.work
    path = work / f"{name}.sampling.json"
    write_json(path, {"seed": 379, **rules})
    bundle = work / f"{name}.bundle"
    timing = work / f"{name}.seconds.json"
    if not (timing.exists() and (bundle / "stage-result.json").exists()):
        seconds = replicate.mantra(["fit", str(model), str(replicate.events), "--optimizer", optimizer,
                                    "--population-objective", "bayesian-joint-continuous",
                                    "--population-prior", str(prior), "--sampling-request", str(path),
                                    "--bundle", str(bundle), "--overwrite"])
        write_json(timing, seconds)
    seconds = read_json(timing)
    sample = read_json(bundle / "stage-result.json")["payload"]["result"]
    lines = (bundle / "posterior-draws.ndjson").read_text().splitlines()
    header = json.loads(lines[0])["stream_header"]
    rows = [json.loads(line) for line in lines[1:]]
    chains = sorted({row["chain"] for row in rows})
    population = np.array([[row["population"] for row in rows if row["chain"] == c] for c in chains])
    auxiliary = np.array([[row["auxiliary"] for row in rows if row["chain"] == c] for c in chains])
    index = {n: j for j, n in enumerate(header["parameters"])}
    aux = {n: j for j, n in enumerate(header["auxiliary"])}
    quantities = {pair: population[:, :, index[parameter]] for parameter, pair in coefficients.items()}
    for j, (_, typical) in enumerate(PARAMETERS):
        quantities[f"log_{typical}"] = population[:, :, index[f"log_{typical}"]]
        quantities[f"omega_{typical}"] = np.exp(2.0 * population[:, :, index[f"omega_log_cholesky_{j}_{j}"]])
    quantities["log_sigma"] = population[:, :, index["log_SIGMA_PROP"]]
    quantities["ln_tau"] = auxiliary[:, :, aux["ln_tau"]]
    counts = sample["counts"]
    return {"sampler": optimizer, "seconds": seconds, "rules": rules,
            "qualified": sample["qualification"]["qualified"], "divergences": counts.get("divergences", 0),
            "quantities": {n: summary(v) for n, v in quantities.items()}}


def stan_arm(fit, count):
    chains = fit["chains"]
    draws = np.array([chain["draws"] for chain in chains])
    column = {n: j for j, n in enumerate(fit["columns"])}
    quantities = {}
    for p, (parameter, typical) in enumerate(PARAMETERS):
        for k, name in enumerate(common.covariates(count)):
            quantities[f"{parameter}~{name}"] = draws[:, :, column[f"beta[{p + 1},{k + 1}]"]]
        quantities[f"log_{typical}"] = draws[:, :, column[f"log_tv[{p + 1}]"]]
        quantities[f"omega_{typical}"] = draws[:, :, column[f"omega_var[{p + 1}]"]]
    quantities["log_sigma"] = draws[:, :, column["log_sigma"]]
    quantities["ln_tau"] = np.log(draws[:, :, column["tau"]])
    return {"sampler": "stan", "seconds": fit["seconds"], "rules": STAN,
            "divergences": sum(c["divergences"] for c in chains),
            "max_depth_hits": sum(c["max_depth_hits"] for c in chains),
            "quantities": {n: summary(v) for n, v in quantities.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--cell", action="append")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--nuts-replicates", type=int, default=1)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    spec = study.tier("full", root)
    wanted = args.cell or ["n12_s50"]
    cells = [c for c in study.cells_of(spec) if c["cell"] in wanted]
    cells += [{**c, "cell": c["cell"] + "_balanced", "balanced": True} for c in cells if args.balanced]
    env_dir = Path(os.environ.get("MANTRA_STAN_ENV", Path.home() / ".mantra-envs" / "stan"))
    python = env_dir / "bin" / "python"
    if not python.exists():
        sys.exit(f"this study needs cmdstanpy and CmdStan in {env_dir} (set MANTRA_STAN_ENV)")

    datasets, fits = [], []
    for cell in cells:
        for k in range(args.replicates):
            # A rerun keeps the samples it already has (`Replicate` clears its directory).
            kept = root / "target/covariates_bayesian/stan_check" / cell["cell"] / f"r{k:03d}"
            stash = kept.with_suffix(".kept")
            if kept.exists():
                kept.rename(stash)
            r = study.Replicate(root, "stan_check", spec, cell, k, args.threads)
            if stash.exists():
                for item in stash.iterdir():
                    if item.name.endswith((".bundle", ".seconds.json")):
                        item.rename(r.work / item.name)
                shutil.rmtree(stash)
            if cell.get("balanced"):
                r.effects = balanced(r.effects)
            r.events, r.model, r.fit = r.work / "events.json", r.work / "null.model.json", r.work / "fit.json"
            events = common.simulate(r.seed, k, r.n, r.count, r.effects)
            write_json(r.events, events)
            write_json(r.model, common.null_model())
            r.mantra(["fit", str(r.model), str(r.events), "--output", str(r.fit), "--max-iterations", "1000"])
            r.common = [str(r.model), str(r.events), "--fit-result", str(r.fit)]
            exported = r.export("rhs", study.RHS, "free")
            truth_model = r.work / "rhs_truth.model.json"
            write_json(truth_model, at_truth(read_json(exported["model"]), exported["coefficients"], r.effects))
            proper = r.work / "rhs_variance.prior.json"
            write_json(proper, with_variance_prior(read_json(exported["prior"])))
            arms, failures = {}, {}
            plan = [("gibbs_base", exported["model"], exported["prior"], "metropolis-gibbs", GIBBS_RULES),
                    ("gibbs_truth", truth_model, exported["prior"], "metropolis-gibbs", GIBBS_RULES),
                    ("gibbs_base_variance", exported["model"], proper, "metropolis-gibbs", GIBBS_RULES),
                    ("gibbs_truth_variance", truth_model, proper, "metropolis-gibbs", GIBBS_RULES)]
            if k < args.nuts_replicates and not cell.get("balanced"):
                # About 13 minutes a fit on 8 threads, so on the first dataset only.
                plan += [("nuts_base", exported["model"], exported["prior"], "nuts", NUTS_RULES),
                         ("nuts_truth", truth_model, exported["prior"], "nuts", NUTS_RULES)]
            for name, model, prior, optimizer, rules in plan:
                try:
                    arms[name] = mantra_arm(r, name, model, prior, optimizer, rules, exported["coefficients"])
                except RuntimeError as error:
                    failures[name] = str(error)[-400:]
                print(f"{cell['cell']} r{k}: {name} "
                      f"{'failed' if name in failures else round(arms[name]['seconds'])}", file=sys.stderr)
            name = f"{cell['cell']}-r{k:03d}"
            data = events_data(events, r.count)
            inits = stan_inits(read_json(exported["model"]), r.effects, r.n, r.count, STAN["chains"])
            fits.append({"name": name, "data": data, "seed": 379 + k, "inits": inits, **STAN})
            fits.append({"name": name + "-variance", "seed": 379 + k, "inits": inits, **STAN,
                         "data": {**data, "omega_shape": 0.5 * OMEGA["df"],
                                  "omega_scale": 0.5 * (OMEGA["df"] + 2.0) * OMEGA["mode"]}})
            datasets.append({"cell": cell["cell"], "replicate": k, "name": name,
                             "truth": {pair: e["effect"] for pair, e in r.effects.items()},
                             "base_omega": [row[j] for j, row in enumerate(
                                 read_json(exported["model"])["scientific_model"]["random_effects"][0]["covariance"])],
                             "arms": arms, "failures": failures, "count": r.count})

    scratch = root / "target/covariates_bayesian/stan_check"
    config, raw = scratch / "stan.config.json", scratch / "stan.out.json"
    # Compiled beside the scratch output, never in the layer's fixtures.
    stan_file = scratch / "horseshoe.stan"
    shutil.copyfile(root / study.LAYER / "fixtures/horseshoe.stan", stan_file)
    write_json(config, {"stan_file": str(stan_file), "workers": 3, "fits": fits})
    write_json(scratch / "mantra.json", datasets)
    cmdstan = sorted((env_dir / "cmdstan").glob("cmdstan-*"))
    subprocess.run([str(python), str(HERE / "covariates_bayesian_stan_cmdstan.py"), str(config), str(raw)],
                   check=True, env={**os.environ, "CMDSTAN": str(cmdstan[-1])})
    stan = read_json(raw)
    for dataset in datasets:
        name, count = dataset.pop("name"), dataset.pop("count")
        for arm, fit in (("stan", stan["fits"][name]), ("stan_variance", stan["fits"][name + "-variance"])):
            if "failed" in fit:
                dataset["failures"][arm] = fit["failed"]
            else:
                dataset["arms"][arm] = stan_arm(fit, count)
    report = {"schema_version": "mantra.validation.covariates-bayesian-stan/v1alpha1",
              "versions": stan["versions"], "prior": study.RHS, "variance_prior": OMEGA, "datasets": datasets}
    out = Path(args.out) if args.out else root / study.LAYER / "reports/stan.json"
    evidence_provenance.stamp(report, root)
    write_json(out, report)
    print(out, file=sys.stderr)


if __name__ == "__main__":
    main()
