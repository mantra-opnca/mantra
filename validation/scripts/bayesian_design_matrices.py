#!/usr/bin/env python3
"""The pediatric, rare-disease and external-to-target matrices of prior-aware design (issue #383).

Every cell is one `mantra design-sampling` run of the same general API: a model, a template, a
design, an `analysis_prior`, a declared truth (parameter values, and for a misspecified cell a
generating `structure`), a posterior `decision`, and for the sampled cells a fixed-design posterior
study. One model family serves all three fixtures: a one-compartment IV bolus with proportional
error and log-normal CL and V. Only the pediatric fixture carries age, weight and maturation; the
rare-disease fixture carries a genotype on CL, the subpopulation fixture a target-population shift.

A cell's record: the design's denominators (every failed replicate kept), each fixed effect's bias,
RMSE and local-posterior interval coverage and width, the decision's rates with Clopper-Pearson
intervals, the target's posterior SD, the prior's split where the data identify only a sum, the
stratum-specific error of the typical clearance (the youngest and lightest stratum reported on its
own, never pooled away) and its dosing loss, and the run's wall time and peak memory.

Cells are a bounded factorial: the pediatric base crosses sampling, cohort size and covariate
support; every other factor departs from the base one at a time (`PLAN` below lists each and why).
"""
import copy
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np

SAMPLES = {"sparse": [0.5, 6.0], "rich": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0], "rare": [0.5, 4.0, 12.0]}
TM50, HILL, TM50_MISSPECIFIED = 47.7, 3.4, 60.0
OMEGA = [[0.09, 0.0], [0.0, 0.04]]


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


# ---- expressions --------------------------------------------------------------------------------

def fixed(i):
    return {"op": "fixed", "id": i}


def cov(i):
    return {"op": "covariate", "id": i}


def const(v):
    return {"op": "constant", "value": v}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def add(*args):
    return {"op": "add", "args": list(args)}


def exp(a):
    return {"op": "exp", "arg": a}


def log(a):
    return {"op": "log", "arg": a}


def div(a, b):
    return {"op": "divide", "numerator": a, "denominator": b}


def pw(a, e):
    return {"op": "pow", "base": a, "exponent": const(e)}


def parameter(i, value, unit, domain="real", role="structural"):
    return {"id": i, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def package(name, parameters, cl_log_terms, cl_factor=None, v_log_terms=()):
    """CL_i = CL exp(sum cl_log_terms + ETA_CL) [* cl_factor], V_i = V exp(sum v_log_terms + ETA_V)."""
    def exponent(terms, effect):
        eta = {"op": "random_effect", "id": effect}
        return exp(add(*terms, eta)) if terms else exp(eta)

    cl = mul(fixed("CL"), exponent(list(cl_log_terms), "ETA_CL"))
    if cl_factor is not None:
        cl = mul(cl, cl_factor)
    v = mul(fixed("V"), exponent(list(v_log_terms), "ETA_V"))
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": name,
            "parameters": [parameter("CL", 5.0, "L/h", "positive"), parameter("V", 35.0, "L", "positive")]
            + parameters + [parameter("SIGMA_PROP", 0.2, "1", "positive", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": OMEGA}],
            "individual_parameters": [{"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl},
                                      {"id": "V_i", "unit": {"symbol": "L"}, "expression": v}],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def maturation(tm50):
    return div(pw(cov("PMA"), HILL), add(const(tm50 ** HILL), pw(cov("PMA"), HILL)))


LOG_WT = log(div(cov("WT"), const(70.0)))
LOG_AGE = log(div(cov("AGE"), const(5.0)))


def pediatric(exponent="uncertain", deviation=False, tm50=TM50):
    """The analysis (or, with another `tm50`, generating) pediatric model."""
    params = [parameter("AGE_CL", 0.0, "1")]
    weight = const(0.75) if exponent == "held" else fixed("EXP_CL")
    if exponent != "held":
        params.insert(0, parameter("EXP_CL", 0.75, "1"))
    if deviation:
        params.append(parameter("DEV_CL", 0.0, "1"))
        weight = add(weight, fixed("DEV_CL"))
    return package(f"bayesian-design-pediatric-{exponent}{'-deviation' if deviation else ''}", params,
                   [mul(weight, LOG_WT), mul(fixed("AGE_CL"), LOG_AGE)], maturation(tm50), [LOG_WT])


def rare_disease():
    return package("bayesian-design-rare-disease", [parameter("BETA_G", 0.0, "1")],
                   [mul(fixed("BETA_G"), cov("G"))])


def subpopulation(deviation=True, shift=0.0):
    """External-to-target: CL's allometry held at 0.75; `deviation` estimates SHIFT on T (every
    target subject has T = 1); without it a generating `shift` is a constant in the structure."""
    terms = [mul(const(0.75), LOG_WT)]
    params = []
    if deviation:
        params.append(parameter("SHIFT", 0.0, "1"))
        terms.append(mul(fixed("SHIFT"), cov("T")))
    elif shift:
        terms.append(const(shift))
    return package(f"bayesian-design-subpopulation{'-deviation' if deviation else ''}", params, terms,
                   v_log_terms=[LOG_WT])


# ---- templates ----------------------------------------------------------------------------------

def pma(age):
    return 40.0 + 52.0 * age


SUPPORT = {
    # (age in years, weight in kg)
    "broad": [(0.1, 4.0), (0.5, 7.0), (2.0, 12.0), (6.0, 20.0), (12.0, 40.0), (16.0, 60.0)],
    "narrow": [(2.0, 12.0), (2.8, 13.5), (3.6, 15.0), (4.4, 16.5), (5.2, 18.0), (6.0, 20.0)],
    # For the ranking check only: age and weight moving together along a growth curve (a wide age
    # range the weight exponent confounds), against age and weight varied apart over a narrow range.
    "growth_curve": [(0.5, 7.0), (1.0, 9.0), (2.0, 12.0), (6.0, 20.0), (12.0, 40.0), (16.0, 60.0)],
    "decorrelated": [(3.0, 12.0), (3.0, 22.0), (4.5, 14.0), (4.5, 24.0), (6.0, 16.0), (6.0, 26.0)],
}


def template(subjects, covariates, times):
    """`subjects`: (id, dose, {covariate: value}); `covariates`: (id, unit, lower, upper)."""
    records, row = [], 0
    for sid, dose, values in subjects:
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": dose})
        row += 1
        for c, v in values.items():
            records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": c, "value": v})
            row += 1
        for t in times:
            records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 1.0})
            row += 1
    records.sort(key=lambda r: (r["subject"], r["time"], r["source_row"]))
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [{"id": c, "value": {"type": "numeric", "unit": u, "lower": lo, "upper": hi},
                            # Every covariate is declared present: a subject with a missing genotype,
                            # age or weight is refused, never imputed (issue #383, README).
                            "missingness": {"policy": "forbidden"}} for c, u, lo, hi in covariates],
            "records": records}


def pediatric_template(support, times):
    subjects = [(f"s{k}_age{a:g}_wt{w:g}", w, {"WT": w, "AGE": a, "PMA": pma(a)})
                for k, (a, w) in enumerate(SUPPORT[support])]
    return subjects, template(subjects, [("WT", "kg", 1.0, 150.0), ("AGE", "a", 0.01, 20.0),
                                         ("PMA", "wk", 20.0, 1200.0)], times)


# ---- priors -------------------------------------------------------------------------------------

def scalar(p, mean, sd, chart="identity_euclidean"):
    return {"kind": "scalar", "parameter": p, "measure": "chart", "chart": chart,
            "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": sd}}}


def clv(cl_mean=5.0, v_mean=35.0, sd=0.2, correlation=0.0):
    if correlation:
        c = correlation * sd * sd
        return [{"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                 "charts": ["log_positive", "log_positive"], "mean": [math.log(cl_mean), math.log(v_mean)],
                 "covariance": [[sd * sd, c], [c, sd * sd]]}]
    return [scalar("CL", math.log(cl_mean), sd, "log_positive"), scalar("V", math.log(v_mean), sd, "log_positive")]


def nuisance_variances():
    return [scalar("SIGMA_PROP", math.log(0.2), 0.5, "log_positive"),
            {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V"],
             "input": {"convention": "mode", "matrix": OMEGA, "df": 10.0}}]


def prior(factors):
    return {"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}


# ---- cells --------------------------------------------------------------------------------------

def local_point(model):
    sm = model["scientific_model"]
    coords = []
    for p in sm["parameters"]:
        label = p["id"] if p["domain"] == "real" else f"log_{p['id']}"
        coords.append((p["role"] == "residual", {"label": label, "natural_value": p["value"]}))
    ordered = [c for r, c in coords if not r] + [c for r, c in coords if r]
    omega = sm["random_effects"][0]["covariance"]
    ordered += [{"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]}
                for a in range(len(omega)) for b in range(a + 1)]
    return {"coordinates": ordered}


def request(model, groups, analysis_prior, truth, decision, replicates, seed, sampling=None, max_iterations=200):
    sim = {"replicates": replicates, "seed": seed, "run_id": "bayesian-design", "start_multiplier": 1.2,
           "max_iterations": max_iterations, "level": 0.95, "parameters": "fixed_effects", "truth": truth}
    if decision:
        sim["decision"] = decision
    if sampling:
        # A posterior study: `(sampler, rules)`, the sampler declared beside its rules.
        sim["posterior_sampler"], sim["posterior_sampling"] = sampling
    return {"schema_version": "mantra.experimental-design-request/v1alpha2",
            "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                            "local_point": local_point(model)},
            "design": {"horizon": {"start": 0.0, "end": 24.0}, "groups": [
                {"id": f"g{k}", "subjects": [sid], "size": size,
                 "samples": [{"id": f"g{k}_{j}", "time": t} for j, t in enumerate(times)]}
                for k, (sid, size, times) in enumerate(groups)]},
            "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1, "max_iterations": 1,
                       "gradient_tolerance": 1e-6, "start_spread": 1.0,
                       "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
            "analysis_prior": analysis_prior,
            "simulation_estimation": sim}


def decision(label, margin, probability=0.9, draws=400):
    return {"id": f"{label.lower()}_beyond_{margin:g}", "target": {"kind": "coordinate", "label": label},
            "null_value": 0.0, "margin": margin, "probability": probability, "draws": draws}


def truth(cell_id, parameters, structure=None, omega=None):
    t = {"id": cell_id, "parameters": parameters}
    if structure is not None:
        t["structure"] = structure
    if omega is not None:
        t["omega"] = omega
    return t


# The target population every pediatric design is judged on, whatever its own support: a narrow
# design's typical clearance at 0.1 years and 4 kg is an extrapolation, and is reported as one.
TARGET_STRATA = [{"id": f"target_age{a:g}_wt{w:g}", "WT": w, "AGE": a, "PMA": pma(a)} for a, w in SUPPORT["broad"]]


def pediatric_cells():
    """The pediatric matrix: a full 2x2x2 base, then one-factor departures, each at both truths of
    the age effect where the question is detection."""
    cells = []

    def cell(cid, why, sampling="rich", cohort=12, support="broad", nuisance_sd=0.2, target_sd=0.3,
             correlation=0.0, exponent="uncertain", deviation=False, cl_mean=5.0, exp_prior=(0.75, 0.1),
             age_prior_mean=0.0, truth_params=None, structure_tm50=None, omega=None, sampled=False):
        model = pediatric(exponent, deviation)
        subjects, events = pediatric_template(support, SAMPLES[sampling])
        per = cohort // len(subjects)
        groups = [(sid, per, SAMPLES[sampling]) for sid, _, _ in subjects]
        factors = clv(cl_mean=cl_mean, sd=nuisance_sd, correlation=correlation) + nuisance_variances()
        factors.append(scalar("AGE_CL", age_prior_mean, target_sd))
        if exponent != "held":
            factors.append(scalar("EXP_CL", exp_prior[0], exp_prior[1]))
        if deviation:
            factors.append(scalar("DEV_CL", 0.0, 0.1))
        params = {"CL": 5.0, "V": 35.0, "AGE_CL": 0.0, "SIGMA_PROP": 0.2}
        if exponent != "held":
            params["EXP_CL"] = 0.75
        params.update(truth_params or {})
        structure = pediatric(exponent, deviation, structure_tm50) if structure_tm50 else None
        cells.append({"fixture": "pediatric", "id": cid, "why": why, "model": model, "events": events,
                      "groups": groups, "prior": prior(factors),
                      "truth": truth(cid, params, structure, omega),
                      "decision": decision("AGE_CL", 0.05), "target": "AGE_CL", "sampled": sampled,
                      "factors": {"sampling": sampling, "cohort": cohort, "support": support,
                                  "nuisance_sd": nuisance_sd, "target_sd": target_sd, "correlation": correlation,
                                  "exponent": exponent, "deviation": deviation, "cl_prior_mean": cl_mean,
                                  "exponent_prior": list(exp_prior), "age_prior_mean": age_prior_mean},
                      "strata": TARGET_STRATA})

    for sampling in ("sparse", "rich"):
        for cohort in (12, 36):
            for support in ("narrow", "broad"):
                for age in (0.0, 0.2):
                    cell(f"ped_{sampling}_{cohort}_{support}_age{age:g}", "base factorial: sampling x cohort x support",
                         sampling, cohort, support, truth_params={"AGE_CL": age})
    for age in (0.0, 0.2):
        tag = f"age{age:g}"
        for label, sd in (("weak", 0.5), ("strong", 0.05)):
            cell(f"ped_nuisance_{label}_{tag}", f"{label} proper nuisance prior on CL and V", nuisance_sd=sd,
                 truth_params={"AGE_CL": age})
        for label, sd in (("weak", 1.0), ("strong", 0.1)):
            cell(f"ped_target_{label}_{tag}", f"{label} proper target prior on the age effect", target_sd=sd,
                 truth_params={"AGE_CL": age})
        cell(f"ped_correlated_{tag}", "correlated historical prior on CL and V (0.5)", correlation=0.5,
             truth_params={"AGE_CL": age})
        cell(f"ped_conflict_cl_{tag}", "conflicting CL prior (mean 1.5 x the truth)", cl_mean=7.5,
             truth_params={"AGE_CL": age})
        cell(f"ped_conflict_weight_{tag}", "conflicting, confident weight-exponent prior (1.0, sd 0.05; truth 0.75)",
             exp_prior=(1.0, 0.05), truth_params={"AGE_CL": age})
        cell(f"ped_held_exponent_{tag}", "exponent held at 0.75 in the analysis model", exponent="held",
             truth_params={"AGE_CL": age})
        cell(f"ped_maturation_misspecified_{tag}", "generating TM50 60 wk; the analysis declares 47.7 wk",
             structure_tm50=TM50_MISSPECIFIED, truth_params={"AGE_CL": age})
        cell(f"ped_variance_boundary_{tag}", "IIV of CL near zero (omega 0.0025)", omega=[[0.0025, 0.0], [0.0, 0.04]],
             truth_params={"AGE_CL": age})
    cell("ped_age_wrong_sign", "age prior centred at +0.1; the truth is -0.2", age_prior_mean=0.1,
         truth_params={"AGE_CL": -0.2})
    for dev in (0.0, 0.15, -0.15):
        cell(f"ped_weight_deviation_{dev:+g}", "reference exponent (prior 0.75, sd 0.1) beside a skeptical deviation "
             "(sd 0.1): the data identify their sum; the split is the prior's", deviation=True,
             truth_params={"AGE_CL": 0.0, "DEV_CL": dev})
    return cells


def rare_disease_cells():
    cells = []
    model = rare_disease()

    def cell(cid, why, n=12, carriers=6, beta=0.0, policy="retained", target="weak", v_mean=35.0, sampled=False):
        subjects = [("noncarrier", 100.0, {"G": 0.0}), ("carrier", 100.0, {"G": 1.0})]
        events = template(subjects, [("G", "1", 0.0, 1.0)], SAMPLES["rare"])
        groups = [("noncarrier", n - carriers, SAMPLES["rare"]), ("carrier", carriers, SAMPLES["rare"])]
        sd = {"retained": 0.15, "weakened": 0.3}[policy]
        factors = clv(v_mean=v_mean, sd=sd) + nuisance_variances()
        factors.append(scalar("BETA_G", 0.0, {"weak": 1.0, "skeptical": 0.2}[target]))
        cells.append({"fixture": "rare_disease", "id": cid, "why": why, "model": model, "events": events,
                      "groups": groups, "prior": prior(factors),
                      "truth": truth(cid, {"CL": 5.0, "V": 35.0, "BETA_G": beta, "SIGMA_PROP": 0.2}),
                      "decision": decision("BETA_G", math.log(1.25), probability=0.8), "target": "BETA_G",
                      "sampled": sampled,
                      "factors": {"n": n, "carriers": carriers, "beta_g": beta, "policy": policy, "target_prior": target,
                                  "v_prior_mean": v_mean},
                      "strata": [{"id": "noncarrier", "G": 0.0}, {"id": "carrier", "G": 1.0}]})

    present = math.log(1.5)
    for n in (6, 12, 24):
        for frac, label in ((1 / 6, "imbalanced"), (1 / 2, "balanced")):
            for beta in (0.0, present):
                cell(f"rare_n{n}_{label}_beta{beta:.3g}", "recruitment limit x subgroup imbalance",
                     n=n, carriers=max(1, round(n * frac)), beta=beta)
    for beta in (0.0, present):
        cell(f"rare_weakened_beta{beta:.3g}", "external prior weakened (sd 0.3)", policy="weakened", beta=beta)
        cell(f"rare_skeptical_beta{beta:.3g}", "skeptical target prior on the genotype effect (sd 0.2)",
             target="skeptical", beta=beta)
        cell(f"rare_v_conflict_beta{beta:.3g}", "nuisance prior conflict (V mean 1.5 x the truth)", v_mean=52.5,
             beta=beta)
    return cells


def subpopulation_cells():
    cells = []

    def cell(cid, why, policy="deviation", n=12, overlap="high", delta=0.0, sampled=False):
        weights = {"high": [60.0, 70.0, 80.0], "low": [25.0, 30.0, 35.0]}[overlap]
        subjects = [(f"wt{w:g}", w, {"WT": w, "T": 1.0}) for w in weights]
        events = template(subjects, [("WT", "kg", 1.0, 150.0), ("T", "1", 0.0, 1.0)], SAMPLES["rare"])
        groups = [(sid, n // len(subjects), SAMPLES["rare"]) for sid, _, _ in subjects]
        if policy == "no_deviation":
            model = subpopulation(deviation=False)
            structure = subpopulation(deviation=False, shift=delta) if delta else None
            params = {"CL": 5.0, "V": 35.0, "SIGMA_PROP": 0.2}
            factors = clv(sd=0.1) + nuisance_variances()
            dec, target = None, None
        else:
            model = subpopulation(deviation=True)
            structure = None
            params = {"CL": 5.0, "V": 35.0, "SHIFT": delta, "SIGMA_PROP": 0.2}
            factors = clv(sd={"deviation": 0.1, "weakened_deviation": 0.2}[policy]) + nuisance_variances()
            factors.append(scalar("SHIFT", 0.0, 0.2))
            dec, target = decision("SHIFT", math.log(1.2), probability=0.8), "SHIFT"
        cells.append({"fixture": "subpopulation", "id": cid, "why": why, "model": model, "events": events,
                      "groups": groups, "prior": prior(factors), "truth": truth(cid, params, structure),
                      "decision": dec, "target": target, "sampled": sampled, "shift": delta,
                      "factors": {"policy": policy, "n": n, "overlap": overlap, "delta": delta},
                      "strata": [{"id": sid, **values} for sid, _, values in subjects]})

    shift = math.log(1.4)
    for policy in ("deviation", "weakened_deviation", "no_deviation"):
        for overlap in ("high", "low"):
            for delta in (0.0, shift):
                cell(f"sub_{policy}_{overlap}_d{delta:.3g}", "policy x covariate overlap x shift", policy=policy,
                     overlap=overlap, delta=delta)
    for delta in (0.0, shift):
        cell(f"sub_deviation_n24_d{delta:.3g}", "a larger target study", n=24, delta=delta)
    return cells


# ---- the typical clearance of a stratum ---------------------------------------------------------

def typical_cl(cell, coords, stratum, generating=False):
    """The typical clearance at a stratum's covariates from natural parameter values `coords`."""
    f = cell["fixture"]
    cl = coords["CL"]
    if f == "pediatric":
        exponent = coords.get("EXP_CL", 0.75) + coords.get("DEV_CL", 0.0)
        tm50 = TM50
        if generating and cell["truth"].get("structure"):
            tm50 = TM50_MISSPECIFIED
        p = stratum["PMA"]
        mf = p ** HILL / (tm50 ** HILL + p ** HILL)
        return cl * math.exp(exponent * math.log(stratum["WT"] / 70.0) + coords["AGE_CL"] * math.log(stratum["AGE"] / 5.0)) * mf
    if f == "rare_disease":
        return cl * math.exp(coords["BETA_G"] * stratum["G"])
    shift = coords.get("SHIFT", 0.0)
    if generating and cell["factors"]["policy"] == "no_deviation":
        shift = cell["shift"]
    return cl * math.exp(0.75 * math.log(stratum["WT"] / 70.0) + shift)


def natural(labels, values):
    out = {}
    for label, v in zip(labels, values):
        out[label[4:] if label.startswith("log_") else label] = math.exp(v) if label.startswith("log_") else v
    return out


# ---- running a cell -----------------------------------------------------------------------------

def run_cell(mantra, work, cell, replicates, seed, threads=None, sampling=None, max_iterations=200):
    work = Path(work)
    paths = {k: work / f"{cell['id']}.{k}.json" for k in ("model", "events", "request")}
    write(paths["model"], cell["model"])
    write(paths["events"], cell["events"])
    req = request(cell["model"], cell["groups"], cell["prior"], cell["truth"], cell["decision"], replicates, seed,
                  sampling, max_iterations)
    write(paths["request"], req)
    command = ["/usr/bin/time", "-l", str(mantra), "design-sampling", str(paths["model"]), str(paths["events"]),
               str(paths["request"])]
    if threads:
        command += ["--threads", str(threads)]
    started = time.perf_counter()
    out = subprocess.run(command, capture_output=True, text=True)
    wall = time.perf_counter() - started
    if out.returncode != 0:
        message = [line for line in out.stderr.splitlines() if line.startswith(("Error", "error"))]
        return {"id": cell["id"], "fixture": cell["fixture"], "why": cell["why"],
                "error": "\n".join(message) or out.stderr.strip()[-3000:]}, None
    rss = re.search(r"(\d+)\s+maximum resident set size", out.stderr)
    report = json.loads(out.stdout)
    return summarize(cell, report, wall, int(rss.group(1)) if rss else None), report


def digest_without_runtime(report):
    """The report's bits with what is timed taken out: what must be equal across threads."""
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in ("runtime", "provenance", "wall_seconds")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(strip(report), sort_keys=True).encode()).hexdigest()


def summarize(cell, report, wall, rss):
    sim = report["simulation_estimation"]
    design = sim["designs"][0]
    labels = sim["parameters"]
    truth = natural(labels, sim["truth"])
    record = {"fixture": cell["fixture"], "id": cell["id"], "why": cell["why"], "factors": cell["factors"],
              "denominators": design["denominators"], "wall_seconds": wall, "runtime_max_rss_bytes": rss,
              "report_digest": digest_without_runtime(report)}
    record["parameters"] = []
    for s in design["summaries"]:
        c = s["converged_only"]
        record["parameters"].append({
            "parameter": s["parameter"], "bias": c.get("bias"), "rmse": c.get("rmse"),
            "fit_coverage": s.get("fit_coverage_all_requested"), "interval_width": s.get("mean_fit_interval_width"),
            "mean_posterior_sd": s.get("mean_fit_se"), "predicted_sd": s.get("predicted_se")})
    if cell["target"]:
        target = next((p for p in record["parameters"] if p["parameter"] == cell["target"]), None)
        record["target"] = target
    record["decision"] = design.get("decision")
    record["posterior_study"] = design.get("posterior_study")
    prior_report = report.get("analysis_prior") or {}
    record["prior_split"] = prior_report.get("prior_split", [])
    shares = []
    for d in prior_report.get("designs", []):
        for w in d.get("worlds", []):
            if w.get("information_share"):
                shares.append(sum(x["share"] for x in w["information_share"]["directions"]))
    record["prior_share_trace"] = shares[0] if shares else None
    record["criterion_data_only"] = (prior_report.get("designs") or [{}])[0].get("criterion_data_only")
    record["criterion_with_prior"] = (prior_report.get("designs") or [{}])[0].get("criterion_with_prior")
    # The typical clearance of each stratum: error of the log and the dosing loss |CL_hat/CL - 1|.
    strata = []
    for stratum in cell["strata"]:
        errors = []
        for o in design["replicates"]:
            if o.get("estimates") is None or o["status"] != "converged":
                continue
            est = natural(labels, o["estimates"])
            gen = natural(labels, o["truth"]) if o.get("truth") else truth
            errors.append(math.log(typical_cl(cell, est, stratum)) - math.log(typical_cl(cell, gen, stratum, True)))
        e = np.asarray(errors)
        strata.append({"stratum": stratum["id"], "n": len(e),
                       "bias_log": float(e.mean()) if len(e) else None,
                       "rmse_log": float(np.sqrt(np.mean(e * e))) if len(e) else None,
                       "mean_dosing_loss": float(np.mean(np.abs(np.exp(e) - 1.0))) if len(e) else None})
    record["strata"] = strata
    return record


PLAN = {
    "pediatric": "A full 2 x 2 x 2 base (sampling sparse/rich, cohort 12/36, support narrow/broad) at both age "
                 "truths (0 and 0.2 per log(AGE/5)), every other factor departing from the base (rich, 12, broad) one "
                 "at a time: nuisance and target prior strength, a correlated historical prior, conflicting CL and "
                 "weight-exponent priors, a held exponent, a misspecified maturation, a variance boundary, a wrong-sign "
                 "age effect, and a reference exponent beside a skeptical deviation at three deviation truths. Every "
                 "stratum's typical clearance is reported on its own, the youngest (0.1 yr, 4 kg) first.",
    "rare_disease": "Recruitment (6, 12, 24) x subgroup imbalance (1 in 6 carriers, half) at both genotype truths "
                    "(none, CL x 1.5), then a weakened external prior, a skeptical target prior and a nuisance prior "
                    "conflict one at a time. The genotype is never missing: a missing one is refused.",
    "subpopulation": "Policy (reference + skeptical deviation; the same with a weakened reference; the reference "
                     "retained with no deviation) x covariate overlap with the external evidence (60-80 kg; 25-35 kg) "
                     "x target shift (none, CL x 1.4), and a larger target study.",
}
