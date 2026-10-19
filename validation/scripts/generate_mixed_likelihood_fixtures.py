#!/usr/bin/env python3
"""Small model and event fixtures for the mixture likelihoods (issue #82, stage 5).

Writes validation/mixed_likelihoods/fixtures/: a zero-inflated Poisson and a CUB model package, count and
rating cohorts drawn with numpy from the true mixtures (deterministic seed), and a copy of the
count cohort with one left-censored record, which a mixture must reject by name. The cohorts are
inputs to the CLI test and to `just validation`; the parameter-recovery study simulates its own.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/mixed_likelihoods/fixtures"
OUT.mkdir(parents=True, exist_ok=True)

CL, V, LOGIT_ZERO, LOGIT_UNIFORM = 4.0, 20.0, -0.7, -0.9
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]


def model(name, dose_id, residuals, likelihood):
    parameters = [
        {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
    ] + [
        {"id": i, "value": v, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}
        for i, v in residuals
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": name,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "Y", "component": "PK", "prediction": "central_concentration",
                           "likelihood": likelihood}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


zip_likelihood = {"kind": "mixed_likelihood", "components": [
    {"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {}}}},
    {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": "LOGIT_ZERO"}}},
]}
cub_likelihood = {"kind": "mixed_likelihood", "components": [
    {"kind": "distribution", "family": "shifted_binomial",
     "parameters": {"n": {"constant": {"value": 4.0}}, "theta": {"prediction": {"link": "logit"}}}},
    {"kind": "distribution", "family": "discrete_uniform",
     "parameters": {"lower": {"constant": {"value": 1.0}}, "upper": {"constant": {"value": 5.0}}},
     "weight": {"residual": {"id": "LOGIT_UNIFORM"}}},
]}

(OUT / "zero_inflated_poisson.model.json").write_bytes((json.dumps(
    model("zero-inflated-poisson-fixture", 200.0, [("LOGIT_ZERO", LOGIT_ZERO)], zip_likelihood), indent=2) + "\n").encode())
(OUT / "cub.model.json").write_bytes((json.dumps(
    model("cub-fixture", 60.0, [("LOGIT_UNIFORM", LOGIT_UNIFORM)], cub_likelihood), indent=2) + "\n").encode())


def events(dose, draw, subjects=24, seed=7, censor=None):
    rng = np.random.default_rng(seed)
    records = []
    for s in range(subjects):
        cl = CL * np.exp(rng.normal(0, 0.3))
        row = 0
        records.append({"subject": f"S{s:02d}", "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "iv", "amount": dose})
        for t in TIMES:
            row += 1
            conc = dose / V * np.exp(-cl / V * t)
            record = {"subject": f"S{s:02d}", "time": t, "order": row, "source_row": row}
            if censor == (s, t):
                record.update({"kind": "censored_observation", "direction": "left", "lloq": 1.0})
            else:
                record.update({"kind": "observation", "value": float(draw(rng, conc))})
            records.append(record)
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "1"}, "records": records}


def zip_draw_exact(rng, conc):
    w = np.exp(LOGIT_ZERO) / (1 + np.exp(LOGIT_ZERO))
    return 0 if rng.random() < w else rng.poisson(conc)


def cub_draw(rng, conc):
    theta = 1 / (1 + np.exp(-conc))
    w_uniform = np.exp(LOGIT_UNIFORM) / (1 + np.exp(LOGIT_UNIFORM))
    return rng.integers(1, 6) if rng.random() < w_uniform else 1 + rng.binomial(4, theta)


(OUT / "zero_inflated_poisson.events.json").write_bytes(
    (json.dumps(events(200.0, zip_draw_exact), indent=2) + "\n").encode())
(OUT / "cub.events.json").write_bytes((json.dumps(events(60.0, cub_draw), indent=2) + "\n").encode())
(OUT / "zero_inflated_poisson_censored.events.json").write_bytes(
    (json.dumps(events(200.0, zip_draw_exact, censor=(3, 2.0)), indent=2) + "\n").encode())
print(f"wrote {OUT.relative_to(ROOT)}")
