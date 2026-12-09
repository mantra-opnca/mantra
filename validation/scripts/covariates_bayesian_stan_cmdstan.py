#!/usr/bin/env python3
"""The Stan side of `covariates_bayesian_stan.py` (issue #379), run by that script in the Stan
environment (cmdstanpy with CmdStan), never in the repository's `.venv`.

    STAN_ENV/bin/python validation/scripts/covariates_bayesian_stan_cmdstan.py CONFIG.json OUT.json

CONFIG names the Stan file and the fits (data, seed, chains, lengths, adapt_delta, one initial point
per chain). OUT holds, per fit,
each chain's draws of the compared quantities and its sampler statistics.
"""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cmdstanpy


def run_fit(model, fit, scratch):
    out = scratch / fit["name"]
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        mcmc = model.sample(
            data=fit["data"], chains=fit["chains"], parallel_chains=fit["chains"], iter_warmup=fit["warmup"],
            iter_sampling=fit["draws"], seed=fit["seed"], adapt_delta=fit["adapt_delta"],
            max_treedepth=fit["max_treedepth"], inits=fit["inits"], output_dir=str(out), show_progress=False, show_console=False)
    except RuntimeError as error:
        return fit["name"], {"failed": str(error).splitlines()[0]}
    seconds = time.time() - started
    frame = mcmc.draws_pd()
    columns = [c for c in frame.columns
               if c.startswith(("beta[", "log_tv[", "omega_var[")) or c in ("log_sigma", "tau", "c2")]
    chains = []
    for _, rows in frame.groupby("chain__"):
        chains.append({"draws": rows[columns].to_numpy().tolist(),
                       "divergences": int(rows["divergent__"].sum()),
                       "max_depth_hits": int((rows["treedepth__"] >= fit["max_treedepth"]).sum()),
                       "leapfrog_steps": int(rows["n_leapfrog__"].sum())})
    for chain, step in zip(chains, mcmc.step_size.tolist()):
        chain["step_size"] = float(step)
    return fit["name"], {"seconds": seconds, "columns": columns, "chains": chains}


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    model = cmdstanpy.CmdStanModel(stan_file=config["stan_file"])
    scratch = out.parent / "stan-fits"
    with concurrent.futures.ThreadPoolExecutor(config["workers"]) as pool:
        fits = dict(pool.map(lambda fit: run_fit(model, fit, scratch), config["fits"]))
    version = cmdstanpy.cmdstan_version()
    versions = {"cmdstan": ".".join(map(str, version)) if version else None, "cmdstanpy": cmdstanpy.__version__}
    out.write_bytes(json.dumps({"versions": versions, "fits": fits}).encode())


if __name__ == "__main__":
    main()
