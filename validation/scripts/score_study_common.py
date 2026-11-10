"""Pieces the score-test simulation studies share (issues #85 and #195): the numpy population
simulator (closed-form one-compartment IV bolus; nothing of the engine generates data), the null
model package, the events document and the small helpers around them. Imported by
`covariate_score_evidence.py` and `critical_values_evidence.py`; it parses no arguments and writes
nothing.
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np

TRUTH = {"CL": 4.0, "V": 20.0, "omega_cl": 0.09, "omega_v": 0.04, "sigma_add": 0.05, "sigma_prop": 0.1}
DOSE = 100.0
RICH = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
SPARSE = [0.5, 4.0, 12.0]
GENOTYPES = (["EM", "IM", "PM"], [0.6, 0.3, 0.1])


def write_json(path, value, indent=1):
    Path(path).write_bytes((json.dumps(value, indent=indent) + "\n").encode())


def null_model():
    """The null: no covariate, CL and V log-normal, combined error, a displaced start."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "covariate-score-null",
            "parameters": [
                {"id": "CL", "value": 3.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 25.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.1, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"},
                {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"},
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[0.2, 0.0], [0.0, 0.1]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD",
                                          "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def simulate_population(spec, rng):
    """One population: covariates, individual parameters and observations, by numpy alone.

    `spec` holds `n`, `times`, `effect` (None or `(kind, size)`) and optionally `omega_cl`, the
    variance of the clearance effect (the study's nonlinearity axis); `rng` is the caller's keyed
    generator."""
    n = spec["n"]
    wt = np.clip(np.exp(rng.normal(np.log(70.0), 0.25, n)), 31.0, 199.0)
    age = rng.uniform(20.0, 80.0, n)
    bsa = np.clip(0.215 * wt ** 0.5 * np.exp(rng.normal(0.0, 0.04, n)), 0.6, 2.9)
    sex = rng.choice(["F", "M"], n)
    geno = rng.choice(GENOTYPES[0], n, p=GENOTYPES[1])
    log_effect = np.zeros(n)
    if spec["effect"] is not None:
        kind, size = spec["effect"]
        if kind == "wt_power":
            log_effect = size * np.log(wt / 70.0)
        elif kind == "wt_step":
            log_effect = size * (wt > 85.0)
        elif kind == "sex":
            log_effect = size * (sex == "M")
        elif kind == "geno_pm":
            log_effect = size * (geno == "PM")
    eta_cl = rng.normal(0.0, np.sqrt(spec.get("omega_cl", TRUTH["omega_cl"])), n)
    eta_v = rng.normal(0.0, np.sqrt(TRUTH["omega_v"]), n)
    cl = TRUTH["CL"] * np.exp(log_effect + eta_cl)
    v = TRUTH["V"] * np.exp(eta_v)
    records, row = [], 0
    for i in range(n):
        sid = f"s{i + 1:03d}"
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for cov, value in (("WT", round(float(wt[i]), 3)), ("AGE", round(float(age[i]), 2)),
                           ("BSA", round(float(bsa[i]), 4)), ("SEX", str(sex[i])),
                           ("GENO", str(geno[i])), ("HT", 170.0), ("SITE", 1.0)):
            records.append({"subject": sid, "time": 0.0, "source_row": row, "kind": "covariate_value",
                            "covariate": cov, "value": value})
            row += 1
        for t in spec["times"]:
            mean = DOSE / v[i] * np.exp(-cl[i] / v[i] * t)
            sd = np.sqrt(TRUTH["sigma_add"] ** 2 + (TRUTH["sigma_prop"] * mean) ** 2)
            records.append({"subject": sid, "time": t, "source_row": row, "kind": "observation",
                            "value": float(mean + rng.normal(0.0, sd))})
            row += 1
    numeric = lambda id_, unit, lo, hi: {  # noqa: E731
        "id": id_, "value": {"type": "numeric", "unit": unit, "lower": lo, "upper": hi},
        "missingness": {"policy": "forbidden"}}
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            numeric("WT", "kg", 30.0, 200.0),
            numeric("AGE", "a", 18.0, 90.0),
            numeric("BSA", "m2", 0.5, 3.0),
            {"id": "SEX", "value": {"type": "categorical", "levels": ["F", "M"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "GENO", "value": {"type": "categorical", "levels": GENOTYPES[0]},
             "missingness": {"policy": "forbidden"}},
            {"id": "HT", "value": {"type": "numeric", "unit": "cm", "lower": 100.0, "upper": 220.0},
             "missingness": {"policy": "explicit_states", "states": ["not_measured"]}},
            numeric("SITE", "1", 0.0, 10.0),
        ],
        "records": records,
    }


def run(mantra, argv, cwd):
    """Runs the `mantra` binary; the result and the seconds it took."""
    started = time.perf_counter()
    result = subprocess.run([str(mantra), *argv], capture_output=True, text=True, cwd=cwd)
    return result, time.perf_counter() - started


def rate(flags):
    flags = [f for f in flags if f is not None]
    if not flags:
        return {"rate": None, "count": 0, "monte_carlo_se": None}
    p = sum(flags) / len(flags)
    return {"rate": p, "count": len(flags), "monte_carlo_se": float(np.sqrt(p * (1 - p) / len(flags)))}
