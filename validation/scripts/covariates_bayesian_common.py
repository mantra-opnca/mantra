"""Pieces the Bayesian covariate studies share (issues #379, #368): the NumPy population simulator
(a closed-form two-compartment infusion; nothing of the engine generates data), the null model
package, the events document, the truth of a grid cell and the small helpers around them. It
parses no arguments and writes nothing.

The design follows Pourzanjani and Davis (doi 10.1002/psp4.70198, section 2.2): CL, V1, Q and V2 by
ten standardized covariates, 40 relationships, of which 0, 10, 50 or 70% are non-zero with effects
of 1, 0.5, 0.25 and 0.05 on the log scale, balanced over parameters and covariates; 12, 40 or 300
subjects and a 300-subject test set. Their covariates were NHANES subjects' with simulated
additions; here they are simulated: two correlated blocks (a body-size block of four at 0.7, a
block of three at 0.4) and three independent ones. Their typical values, variances and sampling
times are in their supplement, which is not in `refs/`; the ones here are this study's own.
"""
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

PARAMETERS = [("CL_i", "CL"), ("V1_i", "V1"), ("Q_i", "Q"), ("V2_i", "V2")]
TRUTH = {"CL": 5.0, "V1": 20.0, "Q": 8.0, "V2": 60.0, "omega": 0.09, "sigma_prop": 0.15}
DOSE, DURATION = 500.0, 1.0
TIMES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0, 36.0, 48.0]
SIZES = [1.0, 0.5, 0.25, 0.05]
# Correlated blocks: (size, correlation).
BLOCKS = [(4, 0.7), (3, 0.4), (1, 0.0), (1, 0.0), (1, 0.0)]


def write_json(path, value, indent=1):
    Path(path).write_bytes((json.dumps(value, indent=indent) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def run(binary, argv, cwd, timeout=None):
    started = time.perf_counter()
    result = subprocess.run([str(binary), *argv], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return result, time.perf_counter() - started


def covariates(count):
    return [f"X{k + 1:02d}" for k in range(count)]


def blocks(count):
    """The first `count` covariates' blocks, the layout truncated."""
    out, left = [], count
    for size, rho in BLOCKS:
        if left <= 0:
            break
        out.append((min(size, left), rho))
        left -= size
    return out


def truth(seed, count, share, scale=1.0):
    """Each relationship's effect per standard deviation of its covariate. `share` of the
    relationships are non-zero (rounded), their sizes cycling through `SIZES` so each is equally
    represented, assigned to relationships in a seeded order with a seeded sign; the order is
    balanced over parameters by dealing the relationships round the parameters."""
    rng = np.random.default_rng([seed, 1])
    names = covariates(count)
    order = [f"{parameter}~{names[j]}" for j in rng.permutation(count) for parameter, _ in PARAMETERS]
    # Deal round the parameters with a seeded covariate order per parameter.
    by_parameter = {parameter: [f"{parameter}~{names[j]}" for j in rng.permutation(count)]
                    for parameter, _ in PARAMETERS}
    dealt = [by_parameter[parameter][k] for k in range(count) for parameter, _ in PARAMETERS]
    nonzero = round(share * len(order))
    out = {pair: {"effect": 0.0, "size": 0.0} for pair in sorted(order)}
    for k, pair in enumerate(dealt[:nonzero]):
        size = SIZES[k % len(SIZES)]
        # `size` names the effect's class; a design's `scale` multiplies every effect.
        out[pair] = {"effect": float(scale * size * rng.choice([-1.0, 1.0])), "size": size}
    return out


def concentrations(cl, v1, q, v2, times):
    """Central concentration after a `DOSE` infusion over `DURATION` from time zero, by the
    biexponential disposition's closed form (superposition of the unit impulse response)."""
    k10, k12, k21 = cl / v1, q / v1, q / v2
    total = k10 + k12 + k21
    root = math.sqrt(total * total - 4.0 * k10 * k21)
    alpha, beta = 0.5 * (total + root), 0.5 * (total - root)
    coefficients = [(alpha - k21) / (v1 * (alpha - beta)), (k21 - beta) / (v1 * (alpha - beta))]
    rate = DOSE / DURATION
    out = []
    for t in times:
        value = 0.0
        for a, lam in zip(coefficients, (alpha, beta)):
            if t <= DURATION:
                value += rate * a / lam * (1.0 - math.exp(-lam * t))
            else:
                value += rate * a / lam * (1.0 - math.exp(-lam * DURATION)) * math.exp(-lam * (t - DURATION))
        out.append(value)
    return out


def simulate(seed, stream, n, count, effects, prefix="s"):
    """One population on the stream `(seed, stream)`: covariates, individual parameters and
    observations. Returns the events document."""
    rng = np.random.default_rng([seed, 2, stream])
    names = covariates(count)
    columns = []
    for size, rho in blocks(count):
        covariance = np.full((size, size), rho) + (1.0 - rho) * np.eye(size)
        columns.append(rng.multivariate_normal(np.zeros(size), covariance, n, method="cholesky"))
    x = np.clip(np.hstack(columns), -3.5, 3.5)
    logs = {}
    for parameter, typical in PARAMETERS:
        value = math.log(TRUTH[typical]) + rng.normal(0.0, math.sqrt(TRUTH["omega"]), n)
        for j, name in enumerate(names):
            value = value + effects[f"{parameter}~{name}"]["effect"] * x[:, j]
        logs[parameter] = value
    records, row = [], 0
    for i in range(n):
        sid = f"{prefix}{i + 1:03d}"
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE, "rate": DOSE / DURATION, "duration": DURATION})
        row += 1
        for j, name in enumerate(names):
            records.append({"subject": sid, "time": 0.0, "source_row": row, "kind": "covariate_value",
                            "covariate": name, "value": round(float(x[i, j]), 4)})
            row += 1
        means = concentrations(*(math.exp(logs[parameter][i]) for parameter, _ in PARAMETERS), TIMES)
        for t, mean in zip(TIMES, means):
            records.append({"subject": sid, "time": t, "source_row": row, "kind": "observation",
                            "value": float(mean * (1.0 + TRUTH["sigma_prop"] * rng.standard_normal()))})
            row += 1
    declared = [{"id": name, "value": {"type": "numeric", "unit": "1", "lower": -4.0, "upper": 4.0},
                 "missingness": {"policy": "forbidden"}} for name in names]
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": declared, "records": records}


def null_model():
    """The base model: no covariate, four log-normal parameters with a dense Omega started diagonal, a
    proportional error, a displaced start."""
    start = {"CL": 4.0, "V1": 25.0, "Q": 6.0, "V2": 50.0}
    units = {"CL": "L/h", "V1": "L", "Q": "L/h", "V2": "L"}
    effects = [f"ETA_{typical}" for _, typical in PARAMETERS]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "covariates-bayesian-null",
            "parameters": [
                *({"id": typical, "value": start[typical], "unit": {"symbol": units[typical]},
                   "domain": "positive", "role": "structural"} for _, typical in PARAMETERS),
                {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "positive",
                 "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": effects,
                                "covariance": [[0.1 if a == b else 0.0 for b in effects] for a in effects],
                                # Diagonal, as the data are generated: a dense block of ten
                                # entries is not estimable from the design's 12 subjects.
                                "structure": {"kind": "block_diagonal",
                                              "blocks": [[effect] for effect in effects]}}],
            "individual_parameters": [
                {"id": parameter, "unit": {"symbol": units[typical]}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": typical},
                    {"op": "exp", "arg": {"op": "random_effect", "id": f"ETA_{typical}"}}]}}
                for parameter, typical in PARAMETERS],
            "components": [{"kind": "mammillary_linear", "id": "PK", "dosing": {"mode": "routes", "iv": {}},
                            "central_clearance": "CL_i", "central_volume": "V1_i",
                            "peripherals": [{"clearance": "Q_i", "volume": "V2_i"}]}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def candidate_groups(count):
    return [{"individual_parameter": parameter, "covariate": covariate, "entry": "multiplicative",
             "chart": {"kind": "identity"}, "forms": [{"kind": "linear", "reference": 0.0}]}
            for parameter, _ in PARAMETERS for covariate in covariates(count)]
