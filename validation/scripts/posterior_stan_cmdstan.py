#!/usr/bin/env python3
"""The Stan side of `posterior_stan.py` (issue #304), run by that script in the Stan environment
(cmdstanpy with CmdStan), never in the repository's `.venv`.

    STAN_ENV/bin/python validation/scripts/posterior_stan_cmdstan.py CONFIG.json OUT.json

CONFIG names the Stan file, the fits (data, seed, adapt_delta, one initial point per chain) and the
points to evaluate the log density at. Each fit runs its chains one after another on one thread, so
its wall time is comparable with a `mantra fit --threads 1`. OUT holds each fit's chart draws, its
per-chain sampler statistics and each point's log density to 18 significant figures.
"""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import cmdstanpy

CHART = ["log_cl", "log_v", "log_sigma", "c00", "c10", "c11"]


def run_fit(model, fit, scratch):
    out = scratch / fit["name"].replace("/", "-")
    out.mkdir()
    for k, init in enumerate(fit["inits"]):
        (out / f"init-{k}.json").write_bytes(json.dumps(init).encode())
    started = time.time()
    try:
        mcmc = model.sample(
            data=fit["data"], chains=len(fit["inits"]), parallel_chains=1, iter_warmup=fit["warmup"],
            iter_sampling=fit["draws"], seed=fit["seed"], adapt_delta=fit["adapt_delta"],
            max_treedepth=fit["max_treedepth"], metric="diag_e",
            inits=[str(out / f"init-{k}.json") for k in range(len(fit["inits"]))], output_dir=str(out),
            show_progress=False, show_console=False)
    except RuntimeError as error:
        return fit["name"], {"failed": str(error).splitlines()[0]}
    seconds = time.time() - started
    frame = mcmc.draws_pd()
    chains = []
    for chain, rows in frame.groupby("chain__"):
        chains.append({
            "draws": rows[CHART].to_numpy().tolist(),
            "divergences": int(rows["divergent__"].sum()),
            "max_depth_hits": int((rows["treedepth__"] >= fit["max_treedepth"]).sum()),
            "mean_accept_stat": float(rows["accept_stat__"].mean()),
            "mean_depth": float(rows["treedepth__"].mean()),
            "leapfrog_steps": int(rows["n_leapfrog__"].sum()),
        })
    for chain, step in zip(chains, mcmc.step_size.tolist()):
        chain["step_size"] = float(step)
    return fit["name"], {"seconds": seconds, "chains": chains}


def log_density(model, point):
    frame = model.log_prob(params=point["params"], data=point["data"], jacobian=True, sig_figs=18)
    return point["name"], float(frame["lp__"].iloc[0])


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    model = cmdstanpy.CmdStanModel(stan_file=config["stan_file"])
    scratch = out.parent / "stan-fits"
    scratch.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(config["workers"]) as pool:
        fits = dict(pool.map(lambda fit: run_fit(model, fit, scratch), config["fits"]))
        points = dict(pool.map(lambda point: log_density(model, point), config["points"]))
    version = cmdstanpy.cmdstan_version()
    versions = {"cmdstan": ".".join(map(str, version)) if version else None, "cmdstanpy": cmdstanpy.__version__}
    out.write_bytes(json.dumps({"versions": versions, "fits": fits, "log_density": points}).encode())


if __name__ == "__main__":
    main()
