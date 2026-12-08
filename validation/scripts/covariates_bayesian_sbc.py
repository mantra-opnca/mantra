#!/usr/bin/env python3
"""Simulation-based calibration of the posterior samplers under the grouped shrinkage priors
(issue #379; Talts et al. 2018, Säilynoja et al. 2022), as `posterior_sbc.py` calibrates them under
the closed-form factors. Writes `validation/covariates_bayesian/reports/sbc[_smoke].json`.

Each replicate draws the hyperparameters, the coefficients and every other parameter from the
prior and a dataset from the model **in NumPy and SciPy**, sharing no code with MANTRA: the
one-compartment IV bolus of `validation/posterior_sbc` with three standardized covariates (fixed
over replicates) acting on clearance and volume through four coefficients in three groups, one of
them a group of two. `mantra fit` then samples the posterior, every chain started at a prior draw,
and the rank of the true value among 99 thinned draws is kept for every coefficient, every
hyperparameter (on its log scale, as the sampler carries it) and every other coordinate.

Arms: each prior family (`rhs`, a regularized horseshoe with a Student-t slab; `bgl`, a Bayesian
group LASSO with a gamma law on `lambda^2`) under each sampler, and a control that fits the
horseshoe data under a global scale ten times too small, which calibration must detect.

A replicate whose sample is not qualified keeps its ranks and is counted; a failed fit is counted
and named, and has no ranks.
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
from posterior_sbc import gamma_for, uniformity  # noqa: E402

LAYER = "validation/covariates_bayesian"
BASE_MODEL = "validation/posterior_sbc/fixtures/iv_bolus.model.json"
TIMES = [0.25, 1.0, 2.0, 4.0, 8.0, 12.0]
SUBJECTS, DOSE = 16, 100.0
GENERATOR_SEED = 2379
CHAINS, KEPT = 4, 99
SCHEDULES = {"nuts": (1000, 1000, 40), "metropolis-gibbs": (2000, 8000, 320)}  # warm-up, kept, thin
# The horseshoe's funnel: a small step, as Stan users set `adapt_delta` for this prior.
NUTS = {"target_acceptance": 0.99}
# Coefficient -> (individual parameter, covariate); groups of coefficients.
COEFFICIENTS = {"B_CL_X1": ("CL_i", "X1"), "B_CL_X2": ("CL_i", "X2"), "B_CL_X3": ("CL_i", "X3"),
                "B_V_X1": ("V_i", "X1")}
GROUPS = [{"id": "CL~X1", "parameters": ["B_CL_X1"]}, {"id": "CL~X23", "parameters": ["B_CL_X2", "B_CL_X3"]},
          {"id": "V~X1", "parameters": ["B_V_X1"]}]
LOGNORMAL = {"CL": (math.log(4.0), 0.3), "V": (math.log(20.0), 0.3), "SIGMA_PROP": (math.log(0.1), 0.3)}
IW_M, IW_DF = [[0.1, 0.0], [0.0, 0.1]], 10.0
RHS = {"tau0": 0.1, "nu": 3.0, "slab": 0.5}
BGL = {"shape": 4.0, "rate": 0.1}
ARMS = [  # name, family the data are drawn under, optimizer, the fit's global scale (control)
    ("rhs_nuts", "rhs", "nuts", RHS["tau0"]),
    ("rhs_gibbs", "rhs", "metropolis-gibbs", RHS["tau0"]),
    ("bgl_nuts", "bgl", "nuts", None),
    ("bgl_gibbs", "bgl", "metropolis-gibbs", None),
    ("control", "rhs", "metropolis-gibbs", RHS["tau0"] / 10.0),
]
REPLICATES = {"smoke": {"rhs_gibbs": 8, "bgl_gibbs": 8},
              "full": {name: 200 for name, *_ in ARMS}}
BASE = ["log_CL", "log_V", "log_SIGMA_PROP", "omega_log_cholesky_0_0", "omega_log_cholesky_1_0",
        "omega_log_cholesky_1_1"]
HYPER = {"rhs": ["ln_tau", *(f"ln_lambda[{g['id']}]" for g in GROUPS), "ln_slab_c2"],
         "bgl": [*(f"ln_tau2[{g['id']}]" for g in GROUPS), "ln_lambda2"]}


def quantities(family):
    return [*COEFFICIENTS, *BASE, *HYPER[family]]


def covariates():
    """The design's covariates, the same in every replicate."""
    return np.random.default_rng([GENERATOR_SEED, 0]).standard_normal((SUBJECTS, 3))


def model():
    package = json.loads(Path(BASE_MODEL).read_text())
    m = package["scientific_model"]
    for name in COEFFICIENTS:
        m["parameters"].append({"id": name, "value": 0.0, "unit": {"symbol": "1"}, "domain": "real",
                                "role": "structural"})
    for k, (parameter, typical, effect) in enumerate((("CL_i", "CL", "ETA_CL"), ("V_i", "V", "ETA_V"))):
        terms = [{"op": "multiply", "args": [{"op": "fixed", "id": name}, {"op": "covariate", "id": covariate}]}
                 for name, (target, covariate) in COEFFICIENTS.items() if target == parameter]
        m["individual_parameters"][k]["expression"] = {"op": "multiply", "args": [
            {"op": "fixed", "id": typical},
            {"op": "exp", "arg": {"op": "add", "args": [*terms, {"op": "random_effect", "id": effect}]}}]}
    m["id"] = "covariates-bayesian-sbc"
    return package


def prior(family, tau0):
    factors = [{"kind": "scalar", "parameter": name, "measure": "natural",
                "family": {"kind": "lognormal", "mu": mu, "sigma": sd}} for name, (mu, sd) in LOGNORMAL.items()]
    factors.append({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V"],
                    "input": {"convention": "mode", "matrix": IW_M, "df": IW_DF}})
    if family == "rhs":
        factors.append({"kind": "regularized_horseshoe", "groups": GROUPS,
                        "global": {"kind": "half_cauchy", "scale": tau0},
                        "local": {"kind": "half_cauchy", "scale": 1.0},
                        "slab": {"kind": "student_t", "df": RHS["nu"], "scale": RHS["slab"]}})
    else:
        factors.append({"kind": "bayesian_group_lasso", "groups": GROUPS,
                        "rate": {"kind": "gamma", "shape": BGL["shape"], "rate": BGL["rate"]}})
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


def generate(family, replicate):
    """One prior draw and one dataset, on the replicate's own stream; the truth of every ranked
    quantity by name."""
    rng = np.random.default_rng([GENERATOR_SEED, 1 if family == "rhs" else 2, replicate])
    theta = {name: math.exp(rng.normal(mu, sd)) for name, (mu, sd) in LOGNORMAL.items()}
    omega = stats.invwishart(df=IW_DF, scale=(IW_DF + 2 + 1) * np.array(IW_M)).rvs(random_state=rng)
    truth, beta = {}, {}
    if family == "rhs":
        tau = abs(RHS["tau0"] * rng.standard_cauchy())
        c2 = (RHS["nu"] * RHS["slab"] ** 2 / 2.0) / rng.gamma(RHS["nu"] / 2.0, 1.0)
        truth["ln_tau"], truth["ln_slab_c2"] = math.log(tau), math.log(c2)
        for group in GROUPS:
            lam = abs(rng.standard_cauchy())
            truth[f"ln_lambda[{group['id']}]"] = math.log(lam)
            scale = tau * lam * math.sqrt(c2) / math.sqrt(c2 + tau * tau * lam * lam)
            for name in group["parameters"]:
                beta[name] = rng.normal(0.0, scale)
    else:
        lam2 = rng.gamma(BGL["shape"], 1.0 / BGL["rate"])
        truth["ln_lambda2"] = math.log(lam2)
        for group in GROUPS:
            m = len(group["parameters"])
            weight2 = float(m)  # the default weight is the root of the group's size
            tau2 = rng.gamma((m + 1) / 2.0, 2.0 / (weight2 * lam2))
            truth[f"ln_tau2[{group['id']}]"] = math.log(tau2)
            for name in group["parameters"]:
                beta[name] = rng.normal(0.0, math.sqrt(tau2))
    x = covariates()
    eta = rng.multivariate_normal(np.zeros(2), omega, size=SUBJECTS, method="cholesky")
    shift = {"CL_i": np.zeros(SUBJECTS), "V_i": np.zeros(SUBJECTS)}
    for name, (parameter, covariate) in COEFFICIENTS.items():
        shift[parameter] = shift[parameter] + beta[name] * x[:, int(covariate[1]) - 1]
    t = np.array(TIMES)
    cl = theta["CL"] * np.exp(shift["CL_i"] + eta[:, 0])[:, None]
    v = theta["V"] * np.exp(shift["V_i"] + eta[:, 1])[:, None]
    c = DOSE / v * np.exp(-cl / v * t)
    y = c * (1.0 + theta["SIGMA_PROP"] * rng.standard_normal(c.shape))
    lower = np.linalg.cholesky(omega)
    truth.update(beta)
    truth.update({"log_CL": math.log(theta["CL"]), "log_V": math.log(theta["V"]),
                  "log_SIGMA_PROP": math.log(theta["SIGMA_PROP"]),
                  "omega_log_cholesky_0_0": math.log(lower[0, 0]), "omega_log_cholesky_1_0": lower[1, 0],
                  "omega_log_cholesky_1_1": math.log(lower[1, 1])})
    return truth, x, y


def events(x, y):
    records, row = [], 0
    for i in range(SUBJECTS):
        sid = f"s{i:03d}"
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for j in range(3):
            records.append({"subject": sid, "time": 0.0, "source_row": row, "kind": "covariate_value",
                            "covariate": f"X{j + 1}", "value": float(x[i, j])})
            row += 1
        for j, t in enumerate(TIMES):
            records.append({"subject": sid, "time": t, "source_row": row, "kind": "observation",
                            "value": float(y[i, j])})
            row += 1
    declared = [{"id": f"X{j + 1}", "value": {"type": "numeric", "unit": "1", "lower": -8.0, "upper": 8.0},
                 "missingness": {"policy": "forbidden"}} for j in range(3)]
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": declared, "records": records}


def run_replicate(binary, scratch, arm, replicate):
    name, family, optimizer, tau0 = arm
    warmup, kept_draws, thin = SCHEDULES[optimizer]
    truth, x, y = generate(family, replicate)
    work = scratch / f"{name}-{replicate:04d}"
    work.mkdir()
    (work / "model.json").write_bytes(json.dumps(model()).encode())
    (work / "events.json").write_bytes(json.dumps(events(x, y)).encode())
    (work / "prior.json").write_bytes(json.dumps(prior(family, tau0)).encode())
    (work / "rules.json").write_bytes(json.dumps({
        "seed": 20_000 + replicate, "chains": CHAINS, "warmup": warmup, "draws": kept_draws,
        "start": {"kind": "prior"}, **({"nuts": NUTS} if optimizer == "nuts" else {})}).encode())
    completed = subprocess.run(
        [binary, "fit", str(work / "model.json"), str(work / "events.json"), "--optimizer", optimizer,
         "--population-objective", "bayesian-joint-continuous", "--population-prior", str(work / "prior.json"),
         "--sampling-request", str(work / "rules.json"), "--bundle", str(work / "bundle"), "--threads", "1"],
        capture_output=True, text=True)
    if completed.returncode != 0:
        return {"replicate": replicate, "failed": completed.stderr.strip().splitlines()[-1:]}
    sample = json.loads((work / "bundle" / "stage-result.json").read_text())["payload"]["result"]
    lines = (work / "bundle" / "posterior-draws.ndjson").read_text().splitlines()
    header = json.loads(lines[0])["stream_header"]
    draws = [json.loads(line) for line in lines[1:]]
    kept = [d for d in draws if d["draw"] % thin == 0][:KEPT]
    names = [*header["parameters"], *header["auxiliary"]]
    values = np.array([[*d["population"], *d["auxiliary"]] for d in kept])
    index = {label: j for j, label in enumerate(names)}
    ranks = [int(np.sum(values[:, index[q]] < truth[q])) for q in quantities(family)]
    counts = sample["counts"]
    ess = [c["ess_bulk"] for c in sample["coordinates"] + sample.get("auxiliary", [])
           if c.get("ess_bulk") is not None]
    for path in sorted(work.rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    work.rmdir()
    return {"replicate": replicate, "ranks": ranks, "kept": len(kept),
            "qualified": sample["qualification"]["qualified"],
            "divergences": counts.get("divergences", 0),
            "failed": counts.get("failed_transitions", 0) + counts.get("failed_proposals", 0),
            "smallest_bulk_ess": min(ess) if ess else None}


def figures(report, assets, mode):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import dashboard_style as style
    style.use()
    levels = KEPT + 1
    z = np.arange(1, levels) / levels
    samplers = {"nuts": ("NUTS", style.SERIES[0]), "gibbs": ("Metropolis-within-Gibbs", style.SERIES[1]),
                "control": ("control, global scale ten times too small", style.SERIES[4])}
    for family in ("rhs", "bgl"):
        arms = [a for a in (f"{family}_nuts", f"{family}_gibbs", *(["control"] if family == "rhs" else []))
                if a in report["arms"]]
        if not arms:
            continue
        names = quantities(family)
        columns = 5
        rows = math.ceil(len(names) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 2.9 * rows), sharex=True, squeeze=False)
        for axis in axes.flat[len(names):]:
            axis.set_visible(False)
        for k, (axis, quantity) in enumerate(zip(axes.flat, names)):
            first = report["arms"][arms[0]]["uniformity"][quantity]
            axis.fill_between(z, first["band_lower"], first["band_upper"], color=style.TEXT_MUTED, alpha=0.18,
                              linewidth=0)
            for arm in arms:
                key = "control" if arm == "control" else arm.split("_")[1]
                axis.plot(z, report["arms"][arm]["uniformity"][quantity]["ecdf_difference"],
                          color=samplers[key][1], linewidth=1.4)
            axis.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
            axis.set_title(quantity.replace("omega_log_cholesky", "omega"), fontsize=9)
            axis.tick_params(labelsize=8)
            if k % columns == 0:
                axis.set_ylabel("ECDF difference", fontsize=9)
            if k >= len(names) - columns:
                axis.set_xlabel("fractional rank", fontsize=9)
        handles = [Line2D([], [], color=samplers["control" if a == "control" else a.split("_")[1]][1], linewidth=1.6,
                          label=samplers["control" if a == "control" else a.split("_")[1]][0]) for a in arms]
        handles.append(Patch(color=style.TEXT_MUTED, alpha=0.35,
                             label=f"simultaneous band ({report['arms'][arms[0]]['ranked']} replicates)"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
        fig.suptitle({"rhs": "regularized horseshoe", "bgl": "Bayesian group LASSO"}[family], fontsize=11)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        fig.savefig(evidence_tier.asset_path(assets, f"sbc_{family}", "png", mode), dpi=110)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--replicates", type=int, default=None, help="override the tier's count (a pilot)")
    parser.add_argument("--redraw", action="store_true")
    parser.add_argument("--arms", nargs="*", help="with --replicates: only these arms")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / LAYER
    path = evidence_tier.report_path(layer / "reports", "sbc", args.mode)
    if args.redraw:
        figures(json.loads(path.read_text()), layer / "assets", args.mode)
        return
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    counts = dict(REPLICATES[args.mode])
    if args.replicates:
        # A pilot: every arm at the given count, written outside the evidence.
        counts = {name: args.replicates for name, *_ in ARMS if not args.arms or name in args.arms}
        path = root / "target/covariates_bayesian/sbc_pilot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
    workers = args.workers or (4 if args.mode == "smoke" else max(1, (os.cpu_count() or 2) - 2))
    binary = str(Path(args.binary).resolve())
    levels = KEPT + 1
    families = {name: family for name, family, *_ in ARMS}
    alpha = {family: 0.01 / len(quantities(family)) for family in ("rhs", "bgl")}
    report = {"issue": 379, "mode": args.mode, "base_model": BASE_MODEL, "subjects": SUBJECTS, "times": TIMES,
              "groups": GROUPS, "priors": {"rhs": RHS, "bgl": BGL},
              "schedule": {"chains": CHAINS, "kept": KEPT, "start": "prior", "nuts": NUTS,
                           "by_sampler": {k: {"warmup": w, "draws": d, "thin": t}
                                          for k, (w, d, t) in SCHEDULES.items()}},
              "replicates": counts, "generator_seed": GENERATOR_SEED,
              "quantities": {family: quantities(family) for family in ("rhs", "bgl")},
              "criterion": {"family_alpha": 0.01, "per_quantity_alpha": alpha, "simulations": 4000},
              "versions": {"numpy": np.__version__, "scipy": __import__("scipy").__version__},
              "arms": {}}
    if args.mode == "full" and not args.replicates:
        import evidence_provenance
        evidence_provenance.stamp(report, root)
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        scratch = Path(tmp)
        for arm in ARMS:
            if arm[0] not in counts:
                continue
            family = families[arm[0]]
            futures = [pool.submit(run_replicate, binary, scratch, arm, r) for r in range(counts[arm[0]])]
            results = sorted((f.result() for f in futures), key=lambda r: r["replicate"])
            ranked = [r for r in results if "ranks" in r]
            for r in results:
                if "ranks" not in r:
                    print(f"{arm[0]} replicate {r['replicate']} failed: {r['failed']}", file=sys.stderr)
            print(f"{arm[0]}: {len(ranked)} of {len(results)} ranked", file=sys.stderr)
            gamma = (gamma_for(len(ranked), levels, alpha[family], 4000, np.random.default_rng(379))
                     if ranked else None)
            report["arms"][arm[0]] = {
                "family": family, "optimizer": arm[1], "fit_global_scale": arm[3],
                "replicates": len(results), "ranked": len(ranked), "gamma": gamma,
                "failed": [{"replicate": r["replicate"], "error": r["failed"]} for r in results if "ranks" not in r],
                "unqualified": sum(1 for r in ranked if not r["qualified"]),
                "divergences": sum(r["divergences"] for r in ranked),
                "failed_transitions_or_proposals": sum(r["failed"] for r in ranked),
                "short_of_kept": sum(1 for r in ranked if r["kept"] < KEPT),
                "uniformity": {q: uniformity([r["ranks"][k] for r in ranked], levels, gamma)
                               for k, q in enumerate(quantities(family))} if ranked else {},
                "ranks": [r["ranks"] for r in ranked],
            }
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(report, path.parent if args.replicates else layer / "assets", "full" if args.replicates else args.mode)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
