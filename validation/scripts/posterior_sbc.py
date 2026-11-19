#!/usr/bin/env python3
"""Simulation-based calibration of the posterior samplers (issue #304; Talts et al. 2018, Modrák et
al. 2023, Säilynoja et al. 2022). Writes `validation/posterior_sbc/reports/sbc[_smoke].json` and its
figures; `render_posterior_sbc.py` renders the README and holds the preregistered criteria.

    uv run python3 validation/scripts/posterior_sbc.py [ROOT] --mode smoke|full [--workers N]

Each replicate draws the parameters from the prior and a dataset from the model **in NumPy and
SciPy**, sharing no code with MANTRA: a one-compartment IV bolus model (`fixtures/iv_bolus.model.json`,
`C = D / V_i exp(-CL_i / V_i t)` with `CL_i = CL exp(eta_CL)`, `V_i = V exp(eta_V)`, a dense Omega
and a proportional error), eight subjects given 100 mg at time 0 and sampled at `t = 0.25, 1, 2, 4,
8, 12` h. The prior is proper and lognormal on every fixed and residual parameter, with an
inverse-Wishart on Omega in the `mode` convention, drawn by `scipy.stats.invwishart` with `scale =
(df + q + 1) M`; the model is defined on its whole support. `mantra fit` then samples the posterior
from that dataset, with every chain started at a prior draw, and the rank of the true value among
99 thinned draws is kept for every quantity.

Arms, every one on the same datasets (replicate `r` is drawn from the generator's stream `r`):
- `metropolis_gibbs` and `nuts`: the declared prior, as generated;
- `control`: `metropolis-gibbs` under the same prior with its inverse-Wishart read in the `nwpri`
  convention (`Psi = df * M`, a convention mistake), which calibration must detect.

A replicate whose sample is not qualified keeps its ranks (dropping it would condition on the data)
and is counted. A failed fit is counted and named, and has no ranks.
"""

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402

LAYER = "validation/posterior_sbc"
MODEL = "validation/posterior_sbc/fixtures/iv_bolus.model.json"
TIMES = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0]
SUBJECTS = 8
DOSE = 100.0
GENERATOR_SEED = 2304
# The preregistered schedules (README "Preregistration"): the same in both tiers, only the replicate
# count differs. Every arm ranks the truth among KEPT draws, every `thin`-th kept draw of each chain;
# Metropolis-within-Gibbs runs four times as long and is thinned four times as much, its residual SD
# mixing more slowly per transition than NUTS's (and each transition costing far less).
CHAINS, KEPT = 4, 99
SCHEDULES = {"nuts": (1000, 1000, 40), "metropolis-gibbs": (1000, 4000, 160)}  # warm-up, kept, thin
ARMS = [
    # name, optimizer, inverse-Wishart convention the fit reads
    ("metropolis_gibbs", "metropolis-gibbs", "mode"),
    ("nuts", "nuts", "mode"),
    ("control", "metropolis-gibbs", "nwpri"),
]
# Replicates per arm and tier. A NUTS replicate costs 35 to 110 s on one thread here, a
# Metropolis-within-Gibbs one about 5 s, so the every-commit smoke leaves NUTS out.
REPLICATES = {"smoke": {"metropolis_gibbs": 12, "control": 12},
              "full": {"metropolis_gibbs": 1000, "nuts": 1000, "control": 1000}}
# The prior: lognormal (`mu`, `sigma` of the log) on the natural measure, and the inverse-Wishart.
LOGNORMAL = {"CL": (math.log(4.0), 0.3), "V": (math.log(20.0), 0.3), "SIGMA_PROP": (math.log(0.1), 0.3)}
IW_M = [[0.1, 0.0], [0.0, 0.1]]
IW_DF = 10.0
QUANTITIES = ["log_CL", "log_V", "log_SIGMA_PROP", "omega_log_cholesky_0_0", "omega_log_cholesky_1_0",
              "omega_log_cholesky_1_1", "omega_variance[ETA_CL]", "omega_covariance[ETA_V,ETA_CL]",
              "omega_variance[ETA_V]", "log_likelihood"]


def prior(convention):
    factors = [{"kind": "scalar", "parameter": name, "measure": "natural",
                "family": {"kind": "lognormal", "mu": mu, "sigma": sd}} for name, (mu, sd) in LOGNORMAL.items()]
    factors.append({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V"],
                    "input": {"convention": convention, "matrix" if convention == "mode" else "omega_p": IW_M,
                              "df": IW_DF}})
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


# --- The generator (NumPy and SciPy only) -----------------------------------------------------


def generate(replicate):
    """One prior draw and one dataset, on the replicate's own stream."""
    rng = np.random.default_rng([GENERATOR_SEED, replicate])
    theta = {name: math.exp(rng.normal(mu, sd)) for name, (mu, sd) in LOGNORMAL.items()}
    q = 2
    omega = stats.invwishart(df=IW_DF, scale=(IW_DF + q + 1) * np.array(IW_M)).rvs(random_state=rng)
    eta = rng.multivariate_normal(np.zeros(q), omega, size=SUBJECTS, method="cholesky")
    c = concentrations(theta["CL"], theta["V"], eta)
    y = c * (1.0 + theta["SIGMA_PROP"] * rng.standard_normal(c.shape))
    return {**theta, "omega": omega, "eta": eta, "y": y}


def concentrations(cl, v, eta):
    t = np.array(TIMES)
    cl_i = cl * np.exp(eta[:, :1])
    v_i = v * np.exp(eta[:, 1:])
    return DOSE / v_i * np.exp(-cl_i / v_i * t)


def events(y):
    records, row = [], 0
    for i in range(SUBJECTS):
        records.append({"subject": f"s{i:03d}", "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for j, t in enumerate(TIMES):
            records.append({"subject": f"s{i:03d}", "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": float(y[i, j])})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def log_likelihood(cl, v, sigma, eta, y):
    """The observation term's log density at `(CL, V, sigma, eta)`, every constant included."""
    c = concentrations(cl, v, eta)
    sd = sigma * c
    return float(np.sum(-0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * ((y - c) / sd) ** 2))


def omega_cells(omega):
    return [omega[0, 0], omega[1, 0], omega[1, 1]]


def truth_quantities(g):
    lower = np.linalg.cholesky(g["omega"])
    return [math.log(g["CL"]), math.log(g["V"]), math.log(g["SIGMA_PROP"]), math.log(lower[0, 0]), lower[1, 0],
            math.log(lower[1, 1]), *omega_cells(g["omega"]),
            log_likelihood(g["CL"], g["V"], g["SIGMA_PROP"], g["eta"], g["y"])]


def draw_quantities(draw, names):
    c = dict(zip(names, draw["population"]))
    lower = np.array([[math.exp(c["omega_log_cholesky_0_0"]), 0.0],
                      [c["omega_log_cholesky_1_0"], math.exp(c["omega_log_cholesky_1_1"])]])
    omega = lower @ lower.T
    return [c["log_CL"], c["log_V"], c["log_SIGMA_PROP"], c["omega_log_cholesky_0_0"], c["omega_log_cholesky_1_0"],
            c["omega_log_cholesky_1_1"], *omega_cells(omega), -draw["potential"]["likelihood"]]


# --- One replicate -----------------------------------------------------------------------------


def run_replicate(binary, scratch, arm, replicate):
    name, optimizer, convention = arm
    warmup, kept_draws, thin = SCHEDULES[optimizer]
    g = generate(replicate)
    work = scratch / f"{name}-{replicate:04d}"
    work.mkdir()
    (work / "events.json").write_bytes((json.dumps(events(g["y"]))).encode())
    (work / "prior.json").write_bytes((json.dumps(prior(convention))).encode())
    (work / "rules.json").write_bytes(json.dumps({
        "seed": 10_000 + replicate, "chains": CHAINS, "warmup": warmup, "draws": kept_draws, "retain_latent": True,
        "start": {"kind": "prior"}}).encode())
    completed = subprocess.run(
        [binary, "fit", MODEL, str(work / "events.json"), "--optimizer", optimizer,
         "--population-objective", "bayesian-joint-continuous", "--population-prior", str(work / "prior.json"),
         "--sampling-request", str(work / "rules.json"), "--bundle", str(work / "bundle"), "--threads", "1"],
        capture_output=True, text=True)
    if completed.returncode != 0:
        return {"replicate": replicate, "failed": completed.stderr.strip().splitlines()[-1:]}
    result = json.loads((work / "bundle" / "stage-result.json").read_text())
    payload = result["payload"]
    sample = payload["result"]
    lines = (work / "bundle" / "posterior-draws.ndjson").read_text().splitlines()
    header = json.loads(lines[0])["stream_header"]
    draws = [json.loads(line) for line in lines[1:]]
    kept = [d for d in draws if d["draw"] % thin == 0][:KEPT]
    truth = truth_quantities(g)
    values = np.array([draw_quantities(d, header["parameters"]) for d in kept])
    ranks = [int(np.sum(values[:, k] < truth[k])) for k in range(len(QUANTITIES))]
    # The oracle's log density against the sampler's at one draw, the same constants included.
    first = draws[0]
    c = dict(zip(header["parameters"], first["population"]))
    oracle = log_likelihood(math.exp(c["log_CL"]), math.exp(c["log_V"]), math.exp(c["log_SIGMA_PROP"]),
                            np.array(first["eta"]), g["y"])
    counts = sample["counts"]
    ess = [c["ess_bulk"] for c in sample["coordinates"] if c.get("ess_bulk") is not None]
    for path in sorted(work.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    work.rmdir()
    return {"replicate": replicate, "ranks": ranks, "qualified": sample["qualification"]["qualified"],
            "reasons": sample["qualification"].get("reasons", []),
            "divergences": counts.get("divergences", 0), "failed_transitions": counts.get("failed_transitions", 0),
            "failed_proposals": counts.get("failed_proposals", 0),
            "smallest_bulk_ess": min(ess) if ess else None,
            # The draw records the potential's part, the negative log density.
            "likelihood_gap": abs(oracle + first["potential"]["likelihood"]) / max(1.0, abs(oracle))}


# --- Uniformity --------------------------------------------------------------------------------


def gamma_for(n, levels, alpha, simulations, rng):
    """Säilynoja et al. (2022)'s simultaneous level: the `alpha` quantile, over uniform samples of
    size `n`, of the smallest two-sided binomial tail probability of the ECDF at the evaluation
    points `z_k = k / levels`."""
    z = np.arange(1, levels) / levels
    smallest = np.empty(simulations)
    for s in range(simulations):
        u = rng.uniform(size=n)
        counts = np.searchsorted(np.sort(u), z, side="right")
        tail = np.minimum(stats.binom.cdf(counts, n, z), stats.binom.sf(counts - 1, n, z))
        smallest[s] = np.min(2 * tail)
    return float(np.quantile(smallest, alpha))


def uniformity(ranks, levels, gamma):
    """The ECDF of `(rank + 1) / levels`-style fractional ranks at `z_k`, its smallest two-sided tail
    probability (fails where below `gamma`), the ECDF difference with its band, and a chi-square on
    twenty equal bins."""
    n = len(ranks)
    z = np.arange(1, levels) / levels
    counts = np.array([np.sum(np.asarray(ranks) < k) for k in range(1, levels)])
    tail = np.minimum(stats.binom.cdf(counts, n, z), stats.binom.sf(counts - 1, n, z))
    lower = stats.binom.ppf(gamma / 2, n, z) / n - z
    upper = stats.binom.ppf(1 - gamma / 2, n, z) / n - z
    bins = np.bincount(np.asarray(ranks) * 20 // levels, minlength=20)
    chi = float(np.sum((bins - n / 20) ** 2 / (n / 20)))
    return {"smallest_tail": float(np.min(2 * tail)), "passes": bool(np.min(2 * tail) >= gamma),
            "ecdf_difference": (counts / n - z).tolist(), "band_lower": lower.tolist(), "band_upper": upper.tolist(),
            "bins": bins.tolist(), "chi_square": chi, "chi_square_p": float(stats.chi2.sf(chi, 19))}


# --- Figures -----------------------------------------------------------------------------------


def figures(report, assets, mode):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import dashboard_style as style
    style.use()
    levels = KEPT + 1
    z = np.arange(1, levels) / levels
    labels = {"metropolis_gibbs": "Metropolis-within-Gibbs", "nuts": "NUTS", "control": "control, nwpri reading"}
    colours = {"metropolis_gibbs": style.SERIES[1], "nuts": style.SERIES[0], "control": style.SERIES[4]}
    present = [a for a in ("metropolis_gibbs", "nuts") if a in report["arms"]]
    for stem, arms in (("ecdf", present), ("ecdf_control", ["control"])):
        # Arms ranked over the same number of replicates share one band: draw it once, in a neutral colour.
        shared = len({report["arms"][a]["ranked"] for a in arms}) == 1 and len(arms) > 1
        fig, axes = plt.subplots(2, 5, figsize=(17, 7), sharex=True)
        for k, (axis, quantity) in enumerate(zip(axes.flat, QUANTITIES)):
            for j, arm in enumerate(arms):
                u = report["arms"][arm]["uniformity"][quantity]
                if not shared or j == 0:
                    axis.fill_between(z, u["band_lower"], u["band_upper"], linewidth=0,
                                      color=style.TEXT_MUTED if shared else colours[arm],
                                      alpha=0.18 if shared else 0.14)
            for arm in arms:
                u = report["arms"][arm]["uniformity"][quantity]
                axis.plot(z, u["ecdf_difference"], color=colours[arm], linewidth=1.4)
            axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
            axis.set_title(quantity.replace("omega_log_cholesky", "omega"), fontsize=10)
            axis.tick_params(labelsize=9)
            if k >= 5:
                axis.set_xlabel("fractional rank", fontsize=10)
        axes[0, 0].set_ylabel("ECDF difference", fontsize=10)
        axes[1, 0].set_ylabel("ECDF difference", fontsize=10)
        handles = [Line2D([], [], color=colours[a], linewidth=1.6, label=labels[a]) for a in arms]
        if shared:
            n = report["arms"][arms[0]]["ranked"]
            handles.append(Patch(color=style.TEXT_MUTED, alpha=0.35,
                                 label=f"simultaneous band ({n} replicates, each arm)"))
        else:
            handles += [Patch(color=colours[a], alpha=0.25, label=f"simultaneous band ({labels[a]})") for a in arms]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=10, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(evidence_tier.asset_path(assets, stem, "png", mode), dpi=110)
        plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), sharex=True)
    for k, (axis, quantity) in enumerate(zip(axes.flat, QUANTITIES)):
        width = 0.4
        for j, arm in enumerate(present):
            u = report["arms"][arm]["uniformity"][quantity]
            axis.bar(np.arange(20) + (j - 0.5) * width, u["bins"], width=width, color=colours[arm])
        n = report["arms"]["metropolis_gibbs"]["ranked"]
        low, high = stats.binom.ppf([0.005, 0.995], n, 1 / 20)
        axis.axhspan(low, high, color=style.TEXT_MUTED, alpha=0.18, linewidth=0)
        axis.set_title(quantity.replace("omega_log_cholesky", "omega"), fontsize=10)
        axis.tick_params(labelsize=9)
        if k >= 5:
            axis.set_xlabel("rank bin (of 20)", fontsize=10)
    handles = [Patch(color=colours[a], label=labels[a]) for a in present]
    handles.append(Patch(color=style.TEXT_MUTED, alpha=0.35, label="99% binomial range of one bin"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(evidence_tier.asset_path(assets, "ranks", "png", mode), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--redraw", action="store_true",
                        help="redraw the figures from the committed report, running nothing")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / LAYER
    if args.redraw:
        report = json.loads(evidence_tier.report_path(layer / "reports", "sbc", args.mode).read_text())
        figures(report, layer / "assets", args.mode)
        return
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    counts = REPLICATES[args.mode]
    workers = args.workers or (4 if args.mode == "smoke" else max(1, (os.cpu_count() or 2) - 2))
    binary = str(Path(args.binary).resolve())
    levels = KEPT + 1
    gammas = {n: gamma_for(n, levels, 0.01 / len(QUANTITIES), 4000, np.random.default_rng(304))
              for n in sorted(set(counts.values()))}
    report = {"issue": 304, "mode": args.mode, "model": MODEL, "subjects": SUBJECTS, "times": TIMES,
              "schedule": {"chains": CHAINS, "kept": KEPT, "start": "prior",
                           "by_sampler": {k: {"warmup": w, "draws": d, "thin": t}
                                          for k, (w, d, t) in SCHEDULES.items()}},
              "replicates": counts, "generator_seed": GENERATOR_SEED, "quantities": QUANTITIES,
              "criterion": {"family_alpha": 0.01, "per_quantity_alpha": 0.01 / len(QUANTITIES),
                            "gamma": {str(n): g for n, g in gammas.items()}, "simulations": 4000},
              "versions": {"numpy": np.__version__, "scipy": __import__("scipy").__version__},
              "arms": {}}
    if args.mode == "full":
        sys.path.insert(0, str(root / "validation" / "scripts"))
        import evidence_provenance
        evidence_provenance.stamp(report, root)
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        scratch = Path(tmp)
        for arm in ARMS:
            if arm[0] not in counts:
                continue
            replicates = counts[arm[0]]
            futures = [pool.submit(run_replicate, binary, scratch, arm, r) for r in range(replicates)]
            results = sorted((f.result() for f in futures), key=lambda r: r["replicate"])
            ranked = [r for r in results if "ranks" in r]
            for r in results:
                if "ranks" not in r:
                    print(f"{arm[0]} replicate {r['replicate']} failed: {r['failed']}", file=sys.stderr)
            print(f"{arm[0]}: {len(ranked)} of {replicates} ranked", file=sys.stderr)
            report["arms"][arm[0]] = {
                "optimizer": arm[1], "convention": arm[2], "replicates": replicates, "ranked": len(ranked),
                "failed": [{"replicate": r["replicate"], "error": r["failed"]} for r in results if "ranks" not in r],
                "unqualified": sum(1 for r in ranked if not r["qualified"]),
                "unqualified_reasons": sorted({reason.split(" is ")[0] for r in ranked for reason in r["reasons"]}),
                "divergences": sum(r["divergences"] for r in ranked),
                "replicates_with_divergences": sum(1 for r in ranked if r["divergences"]),
                "failed_transitions": sum(r["failed_transitions"] for r in ranked),
                "failed_proposals": sum(r["failed_proposals"] for r in ranked),
                "smallest_bulk_ess": [r["smallest_bulk_ess"] for r in ranked],
                "largest_likelihood_gap": max(r["likelihood_gap"] for r in ranked),
                "uniformity": {q: uniformity([r["ranks"][k] for r in ranked], levels,
                                             gamma_for(len(ranked), levels, 0.01 / len(QUANTITIES), 4000,
                                                       np.random.default_rng(304))
                                             if len(ranked) not in gammas else gammas[len(ranked)])
                               for k, q in enumerate(QUANTITIES)},
                "ranks": [r["ranks"] for r in ranked],
            }
    path = evidence_tier.report_path(layer / "reports", "sbc", args.mode)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(report, layer / "assets", args.mode)
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
