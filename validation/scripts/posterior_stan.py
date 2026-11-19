#!/usr/bin/env python3
"""MANTRA's posterior samplers against Stan on one declared posterior (issue #304), on demand.

The datasets are the simulation-based calibration's first twenty replicates
(`posterior_sbc.generate`, NumPy and SciPy), under its prior, for its one-compartment IV bolus model.
Stan samples a hand-written model of the same density (`validation/posterior_stan/fixtures/iv_bolus.stan`)
through cmdstanpy in its own environment (`MANTRA_STAN_ENV`, default `~/.mantra-envs/stan`, with
CmdStan under `cmdstan/`), never the repository's `.venv`.

Three things are measured (README "Preregistration"):

1. The density. At MANTRA's own draws, Stan's log density plus MANTRA's potential is a constant
   (`N q ln(2 pi) / 2`, the normal constant MANTRA leaves out of the latent term; for
   Metropolis-within-Gibbs's centred state, after the change of variables `N ln |L|`).
2. The posterior. Each quantity's posterior mean and standard deviation under `nuts` and
   `metropolis-gibbs` against Stan's NUTS, the difference in combined Monte Carlo standard errors,
   every arm's errors from one NumPy estimator that belongs to neither side.
3. The samplers' behaviour, reported and not gated: divergences, step size, tree depth, gradients,
   ESS per gradient and wall time, at the default target acceptance (0.8) and at 0.95.

    uv run python3 validation/scripts/posterior_stan.py . [--workers N] [--redraw]
"""
import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import posterior_sbc as sbc  # noqa: E402

LAYER = "validation/posterior_stan"
STAN_FILE = "validation/posterior_stan/fixtures/iv_bolus.stan"
DATASETS = list(range(20))
CHAINS, WARMUP, MAX_DEPTH = 4, 1000, 10
# name, side, sampler, target acceptance (None: not a NUTS arm), kept transitions per chain
ARMS = [
    ("mantra_nuts", "mantra", "nuts", 0.8, 1000),
    ("mantra_metropolis_gibbs", "mantra", "metropolis-gibbs", None, 4000),
    ("stan_nuts", "stan", "nuts", 0.8, 1000),
    ("mantra_nuts_095", "mantra", "nuts", 0.95, 1000),
    ("stan_nuts_095", "stan", "nuts", 0.95, 1000),
]
# The comparisons the criterion covers: each MANTRA sampler at its default against Stan's default.
PRIMARY = [("mantra_nuts", "stan_nuts"), ("mantra_metropolis_gibbs", "stan_nuts")]
QUANTITIES = sbc.QUANTITIES[:9]
STATISTICS = ["mean", "sd"]
FAMILY_ALPHA = 0.01
# Density points: every `k`-th kept transition of each chain of a dataset's default-arm sample.
DENSITY_EVERY = {"mantra_nuts": 160, "mantra_metropolis_gibbs": 640}
DENSITY_TOLERANCE = 1e-9  # relative to max(1, |log density|)
Q = 2


def stan_data(g):
    return {"N": sbc.SUBJECTS, "T": len(sbc.TIMES), "times": sbc.TIMES, "dose": sbc.DOSE, "y": g["y"].tolist(),
            "mu": [m for m, _ in sbc.LOGNORMAL.values()], "sd": [s for _, s in sbc.LOGNORMAL.values()],
            "df": sbc.IW_DF, "psi": ((sbc.IW_DF + Q + 1) * np.array(sbc.IW_M)).tolist()}


def stan_inits(replicate):
    """One prior draw per chain, as MANTRA's `start: prior` (other draws, the same law)."""
    inits = []
    for chain in range(CHAINS):
        rng = np.random.default_rng([304, replicate, chain])
        logs = [rng.normal(m, s) for m, s in sbc.LOGNORMAL.values()]
        omega = stats.invwishart(df=sbc.IW_DF, scale=(sbc.IW_DF + Q + 1) * np.array(sbc.IW_M)).rvs(random_state=rng)
        lower = np.linalg.cholesky(omega)
        inits.append({"log_cl": logs[0], "log_v": logs[1], "log_sigma": logs[2], "c00": math.log(lower[0, 0]),
                      "c10": lower[1, 0], "c11": math.log(lower[1, 1]),
                      "w": rng.standard_normal((sbc.SUBJECTS, Q)).tolist()})
    return inits


def quantities(chart):
    """The nine quantities of an array of chart points (..., 6): the chart and Omega's cells."""
    l00, l10, l11 = np.exp(chart[..., 3]), chart[..., 4], np.exp(chart[..., 5])
    return np.concatenate([chart, np.stack([l00 ** 2, l00 * l10, l10 ** 2 + l11 ** 2], axis=-1)], axis=-1)


# --- One Monte Carlo estimator for every arm (Vehtari et al. 2021, without rank normalization) ------


def _autocovariance(x):
    n = len(x)
    f = np.fft.rfft(x - x.mean(), 2 * n)
    return np.fft.irfft(f * np.conj(f))[:n] / n


def ess(chains):
    """Multi-chain effective sample size of the mean (Geyer's initial monotone sequence)."""
    m, n = chains.shape
    acov = np.array([_autocovariance(c) for c in chains])
    within = acov[:, 0].mean() * n / (n - 1)
    var_plus = within * (n - 1) / n + chains.mean(axis=1).var(ddof=1)
    rho = 1.0 - (within - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    pairs, t = [], 0
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        pairs.append(min(p, pairs[-1]) if pairs else p)
        t += 2
    tau = max(-1.0 + 2.0 * sum(pairs), 1.0 / math.log10(m * n))
    return m * n / tau


def split_r_hat(chains):
    halves = np.concatenate([chains[:, : chains.shape[1] // 2], chains[:, chains.shape[1] // 2:]])
    n = halves.shape[1]
    within = halves.var(axis=1, ddof=1).mean()
    between = n * halves.mean(axis=1).var(ddof=1)
    return math.sqrt(((n - 1) / n * within + between / n) / within)


def summarize(draws):
    """`draws` (chains, n, 9): each quantity's mean and SD with their MCSEs, ESS and split R-hat."""
    out = {k: [] for k in ("mean", "sd", "mcse_mean", "mcse_sd", "ess", "r_hat")}
    for k in range(draws.shape[2]):
        x = draws[:, :, k]
        mean, sd = x.mean(), x.std(ddof=1)
        e = ess(x)
        squared = (x - mean) ** 2
        out["mean"].append(mean)
        out["sd"].append(sd)
        out["mcse_mean"].append(sd / math.sqrt(e))
        # The delta method on the second central moment, its own ESS.
        out["mcse_sd"].append(math.sqrt(squared.var(ddof=1) / ess(squared)) / (2 * sd))
        out["ess"].append(e)
        out["r_hat"].append(split_r_hat(x))
    return {k: [float(v) for v in vs] for k, vs in out.items()}


# --- MANTRA's side ---------------------------------------------------------------------------------


def run_mantra(binary, root, scratch, arm, replicate):
    name, _, sampler, acceptance, kept = arm
    g = sbc.generate(replicate)
    work = scratch / f"{name}-{replicate:02d}"
    work.mkdir()
    (work / "events.json").write_bytes(json.dumps(sbc.events(g["y"])).encode())
    (work / "prior.json").write_bytes(json.dumps(sbc.prior("mode")).encode())
    rules = {"seed": 10_000 + replicate, "chains": CHAINS, "warmup": WARMUP, "draws": kept, "retain_latent": True,
             "start": {"kind": "prior"}}
    if acceptance is not None and acceptance != 0.8:
        rules["nuts"] = {"target_acceptance": acceptance}
    (work / "rules.json").write_bytes(json.dumps(rules).encode())
    started = time.time()
    completed = subprocess.run(
        [binary, "fit", str(root / sbc.MODEL), str(work / "events.json"), "--optimizer", sampler,
         "--population-objective", "bayesian-joint-continuous", "--population-prior", str(work / "prior.json"),
         "--sampling-request", str(work / "rules.json"), "--bundle", str(work / "bundle"), "--threads", "1"],
        capture_output=True, text=True)
    seconds = time.time() - started
    if completed.returncode != 0:
        return name, replicate, {"failed": (completed.stderr.strip().splitlines() or ["no message"])[-1]}, []
    sample = json.loads((work / "bundle" / "stage-result.json").read_text())["payload"]["result"]
    lines = (work / "bundle" / "posterior-draws.ndjson").read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:]]
    chart = np.array([[r["population"] for r in rows if r["chain"] == c] for c in range(CHAINS)])
    counts = sample["counts"]
    result = {"seconds": seconds, "summary": summarize(quantities(chart)),
              "qualified": sample["qualification"]["qualified"],
              "reasons": sample["qualification"].get("reasons", []),
              "divergences": counts.get("divergences", 0), "failed_transitions": counts.get("failed_transitions", 0),
              "failed_proposals": counts.get("failed_proposals", 0)}
    if sampler == "nuts":
        chains = [c["sampling"] for c in sample["chains"]]
        result.update({"step_size": [c["step_size"] for c in sample["chains"]],
                       "mean_depth": float(np.mean([c["mean_depth"] for c in chains])),
                       "mean_accept_stat": float(np.mean([c["mean_accept_stat"] for c in chains])),
                       "max_depth_hits": sum(c["saturations"] for c in chains),
                       "gradients": sum(c["leapfrog_steps"] for c in chains)})
    points = []
    every = DENSITY_EVERY.get(name)
    if every:
        for r in rows:
            if r["draw"] % every:
                continue
            c = r["population"]
            lower = np.array([[math.exp(c[3]), 0.0], [c[4], math.exp(c[5])]])
            w = np.linalg.solve(lower, np.array(r["eta"]).T).T
            # The centred state's latent term carries N ln|L|, the change of variables from w to eta.
            shift = sbc.SUBJECTS * (c[3] + c[5]) if sampler == "metropolis-gibbs" else 0.0
            points.append({"name": f"{name}/{replicate}/{r['chain']}/{r['draw']}", "arm": name,
                           "replicate": replicate, "potential": sum(r["potential"].values()), "shift": shift,
                           "params": {"log_cl": c[0], "log_v": c[1], "log_sigma": c[2], "c00": c[3], "c10": c[4],
                                      "c11": c[5], "w": w.tolist()}})
    for path in sorted(work.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    work.rmdir()
    return name, replicate, result, points


# --- Stan's side -----------------------------------------------------------------------------------


def run_stan(root, scratch, points, workers):
    env_dir = Path(os.environ.get("MANTRA_STAN_ENV", Path.home() / ".mantra-envs" / "stan"))
    cmdstan = sorted((env_dir / "cmdstan").glob("cmdstan-*"))
    if not (env_dir / "bin" / "python").exists() or not cmdstan:
        sys.exit(f"this study needs cmdstanpy and CmdStan in {env_dir} (set MANTRA_STAN_ENV)")
    fits = []
    for replicate in DATASETS:
        data = scratch / f"data-{replicate:02d}.json"
        data.write_bytes(json.dumps(stan_data(sbc.generate(replicate))).encode())
        for name, side, _, acceptance, kept in ARMS:
            if side == "stan":
                fits.append({"name": f"{name}/{replicate}", "data": str(data), "seed": 304_000 + replicate,
                             "adapt_delta": acceptance, "max_treedepth": MAX_DEPTH, "warmup": WARMUP,
                             "draws": kept, "inits": stan_inits(replicate)})
    config = {"stan_file": str(root / STAN_FILE), "workers": workers, "fits": fits,
              "points": [{"name": p["name"], "data": str(scratch / f"data-{p['replicate']:02d}.json"),
                          "params": p["params"]} for p in points]}
    (scratch / "stan-config.json").write_bytes(json.dumps(config).encode())
    env = {**os.environ, "CMDSTAN": str(cmdstan[-1])}
    subprocess.run([str(env_dir / "bin" / "python"), str(HERE / "posterior_stan_cmdstan.py"),
                    str(scratch / "stan-config.json"), str(scratch / "stan.json")], check=True, env=env)
    return json.loads((scratch / "stan.json").read_text())


def stan_result(fit):
    if "failed" in fit:
        return fit
    chains = fit["chains"]
    chart = np.array([c["draws"] for c in chains])
    return {"seconds": fit["seconds"], "summary": summarize(quantities(chart)),
            "divergences": sum(c["divergences"] for c in chains),
            "step_size": [c["step_size"] for c in chains],
            "mean_depth": float(np.mean([c["mean_depth"] for c in chains])),
            "mean_accept_stat": float(np.mean([c["mean_accept_stat"] for c in chains])),
            "max_depth_hits": sum(c["max_depth_hits"] for c in chains),
            "gradients": sum(c["leapfrog_steps"] for c in chains)}


# --- The comparison --------------------------------------------------------------------------------


def z_scores(a, b):
    out = {}
    for stat in STATISTICS:
        error = "mcse_" + stat
        out[stat] = [(x - y) / math.hypot(ex, ey) for x, y, ex, ey in
                     zip(a["summary"][stat], b["summary"][stat], a["summary"][error], b["summary"][error])]
    return out


def figures(report, assets):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import dashboard_style as style
    style.use()
    colours = {"mantra_nuts": style.SERIES[0], "mantra_metropolis_gibbs": style.SERIES[1]}
    labels = report["labels"]

    # The density identity.
    fig, axis = plt.subplots(figsize=(11, 4.6))
    density = report["density"]
    for name, rows in density["points"].items():
        x = [r["replicate"] + (0.15 if name == "mantra_metropolis_gibbs" else -0.15) + 0.02 * (k % 7)
             for k, r in enumerate(rows)]
        y = [max(abs(r["relative_deviation"]), 1e-17) for r in rows]
        axis.scatter(x, y, s=12, color=colours[name], label=f"{labels[name]} ({len(rows)} draws)")
    axis.axhline(density["tolerance"], color=style.PINK, linewidth=1.2, label="preregistered tolerance")
    axis.set_yscale("log")
    axis.set_ylim(3e-18, 1e-8)
    axis.text(0.995, 0.03, "a deviation of exactly zero is drawn at 1e-17", transform=axis.transAxes,
              ha="right", va="bottom", fontsize=9, color=style.TEXT_MUTED)
    axis.set_xlabel("dataset (calibration replicate)", fontsize=10)
    axis.set_ylabel("|Stan log density + MANTRA potential - constant|\nrelative to max(1, |log density|)",
                    fontsize=10)
    axis.set_xticks(report["replicates"])
    axis.tick_params(labelsize=9)
    fig.legend(loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(assets / "density.png", dpi=110)
    plt.close(fig)

    # The posterior agreement.
    bound = report["criterion"]["z_bound"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [3, 3, 2]})
    names = [q.replace("omega_log_cholesky", "omega") for q in QUANTITIES]
    every = []
    for axis, stat in zip(axes[:2], STATISTICS):
        for j, (arm, _) in enumerate(PRIMARY):
            for d in report["datasets"]:
                z = d["z"].get(arm, {}).get(stat)
                if z is None:
                    continue
                every.extend(z)
                x = np.arange(len(z)) + (j - 0.5) * 0.3 + 0.012 * (d["replicate"] - 10)
                axis.scatter(x, z, s=10, color=colours[arm])
        for level, dash in ((bound, "-"), (2.0, ":")):
            for sign in (1, -1):
                axis.axhline(sign * level, color=style.PINK if dash == "-" else style.TEXT_MUTED,
                             linestyle=dash, linewidth=1.0)
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
        axis.tick_params(axis="y", labelsize=9)
        axis.set_ylabel(f"posterior {'mean' if stat == 'mean' else 'SD'}: MANTRA minus Stan, in MCSEs", fontsize=10)
        axis.set_title(f"posterior {'means' if stat == 'mean' else 'standard deviations'}", fontsize=10)
    grid = np.linspace(-5, 5, 201)
    axes[2].hist(every, bins=np.linspace(-5, 5, 41), density=True, color=style.SERIES[3], alpha=0.7)
    axes[2].plot(grid, stats.norm.pdf(grid), color=style.TEXT_LIGHT, linewidth=1.2)
    axes[2].set_xlabel("difference in MCSEs, every comparison", fontsize=10)
    axes[2].set_ylabel("density", fontsize=10)
    axes[2].tick_params(labelsize=9)
    axes[2].set_title(f"all {len(every)} comparisons", fontsize=10)
    handles = [Line2D([], [], marker="o", linestyle="", color=colours[a], label=f"{labels[a]} against Stan")
               for a, _ in PRIMARY]
    handles += [Line2D([], [], color=style.PINK, label=f"preregistered bound (|z| = {bound:.2f})"),
                Line2D([], [], color=style.TEXT_MUTED, linestyle=":", label="|z| = 2"),
                Line2D([], [], color=style.TEXT_LIGHT, label="standard normal density")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(assets / "agreement.png", dpi=110)
    plt.close(fig)

    # The samplers' behaviour, MANTRA's NUTS against Stan's on each dataset.
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    pairs = [("mantra_nuts", "stan_nuts", "target acceptance 0.8", style.SERIES[0]),
             ("mantra_nuts_095", "stan_nuts_095", "target acceptance 0.95", style.SERIES[2])]

    def value(result, what):
        if "failed" in result:
            return None
        if what == "divergences":
            return result["divergences"] + result.get("failed_transitions", 0)
        if what == "step_size":
            return float(np.mean(result["step_size"]))
        return 1000.0 * min(result["summary"]["ess"]) / result["gradients"]

    titles = {"divergences": "divergent transitions after warm-up (MANTRA: with failed gradients)",
              "step_size": "step size after warm-up (mean over chains)",
              "ess": "smallest ESS per 1000 gradients"}
    for axis, what in zip(axes, ("divergences", "step_size", "ess")):
        top = 0.0
        for mine, theirs, label, colour in pairs:
            xy = [(value(d["arms"][theirs], what), value(d["arms"][mine], what)) for d in report["datasets"]]
            xy = [(x, y) for x, y in xy if x is not None and y is not None]
            axis.scatter([x for x, _ in xy], [y for _, y in xy], s=22, color=colour, label=label)
            top = max([top] + [max(x, y) for x, y in xy])
        axis.plot([0, top * 1.05 or 1], [0, top * 1.05 or 1], color=style.TEXT_MUTED, linewidth=0.9)
        if what == "divergences":
            ticks = [t for t in (0, 1, 10, 100, 1000, 10000) if t <= max(top, 1) * 10]
            for scale, set_ticks in ((axis.set_xscale, axis.set_xticks), (axis.set_yscale, axis.set_yticks)):
                scale("symlog", linthresh=1)
                set_ticks(ticks, [str(t) for t in ticks])
        axis.set_xlabel("Stan", fontsize=10)
        axis.set_ylabel("MANTRA", fontsize=10)
        axis.set_title(titles[what], fontsize=10)
        axis.tick_params(labelsize=9)
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=f"one dataset, {label}")
               for _, _, label, c in pairs]
    handles.append(Line2D([], [], color=style.TEXT_MUTED, label="MANTRA = Stan"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(assets / "behaviour.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--redraw", action="store_true", help="redraw the figures from the report, running nothing")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    if args.redraw:
        figures(json.loads((layer / "reports" / "stan.json").read_text()), layer / "assets")
        return
    binary = str(Path(args.binary).resolve())
    comparisons = len(DATASETS) * len(QUANTITIES) * len(STATISTICS) * len(PRIMARY)
    report = {
        "schema": "mantra.posterior-stan/v1alpha1", "issue": 304, "model": sbc.MODEL, "stan_model": STAN_FILE,
        "subjects": sbc.SUBJECTS, "times": sbc.TIMES, "replicates": DATASETS, "generator_seed": sbc.GENERATOR_SEED,
        "quantities": QUANTITIES,
        "labels": {"mantra_nuts": "MANTRA nuts", "mantra_metropolis_gibbs": "MANTRA metropolis-gibbs",
                   "stan_nuts": "Stan NUTS", "mantra_nuts_095": "MANTRA nuts at 0.95",
                   "stan_nuts_095": "Stan NUTS at 0.95"},
        "arms": {name: {"side": side, "sampler": sampler, "target_acceptance": acceptance, "chains": CHAINS,
                        "warmup": WARMUP, "draws": kept, "max_depth": MAX_DEPTH if sampler == "nuts" else None}
                 for name, side, sampler, acceptance, kept in ARMS},
        "criterion": {"family_alpha": FAMILY_ALPHA, "comparisons": comparisons,
                      "z_bound": float(stats.norm.isf(FAMILY_ALPHA / (2 * comparisons)))},
    }
    with tempfile.TemporaryDirectory(prefix="mantra-posterior-stan-") as tmp:
        scratch = Path(tmp)
        jobs = [(arm, r) for arm in ARMS if arm[1] == "mantra" for r in DATASETS]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            done = list(pool.map(lambda job: run_mantra(binary, root, scratch, job[0], job[1]), jobs))
        print(f"MANTRA: {len(done)} fits", file=sys.stderr)
        points = [p for _, _, _, ps in done for p in ps]
        stan = run_stan(root, scratch, points, args.workers)
    print(f"Stan: {len(stan['fits'])} fits, {len(stan['log_density'])} densities", file=sys.stderr)
    constant = -sbc.SUBJECTS * Q * 0.5 * math.log(2 * math.pi)
    density = {name: [] for name in DENSITY_EVERY}
    for p in points:
        lp = stan["log_density"][p["name"]]
        deviation = lp + p["potential"] - p["shift"] - constant
        density[p["arm"]].append({"replicate": p["replicate"], "log_density": lp, "deviation": deviation,
                                  "relative_deviation": deviation / max(1.0, abs(lp))})
    report["density"] = {"constant": constant, "tolerance": DENSITY_TOLERANCE, "points": density}
    datasets = []
    for replicate in DATASETS:
        arms = {name: result for name, r, result, _ in done if r == replicate}
        for name, side, *_ in ARMS:
            if side == "stan":
                arms[name] = stan_result(stan["fits"][f"{name}/{replicate}"])
        z = {mine: z_scores(arms[mine], arms[theirs]) for mine, theirs in PRIMARY
             if "failed" not in arms[mine] and "failed" not in arms[theirs]}
        datasets.append({"replicate": replicate, "arms": {n: arms[n] for n, *_ in ARMS}, "z": z})
    report["datasets"] = datasets
    report["versions"] = {**stan["versions"], "numpy": np.__version__, "scipy": __import__("scipy").__version__}
    evidence_provenance.stamp(report, root)
    out = layer / "reports" / "stan.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(report, layer / "assets")
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
