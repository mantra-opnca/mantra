#!/usr/bin/env python3
"""Fixtures for the identifiability design screen (issue #61).

Writes the amount-readout one-compartment pair whose observable depends on the parameters only
through CL/V (the exact continuous null of the acceptance criteria), plus a request fixture per
operator. The oral model and events are reused from validation/design_sampling.
"""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = root / "validation/identifiability_design/fixtures"
out.mkdir(parents=True, exist_ok=True)


def fixed(pid):
    return {"op": "fixed", "id": pid}


model = {
    "schema_version": "mantra.model-package/v1alpha5",
    "scientific_model": {
        "id": "identifiability-amount-one-compartment",
        "parameters": [
            {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": 2.0, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.04]]}],
        "individual_parameters": [
            {
                "id": "CL_i",
                "unit": {"symbol": "L/h"},
                "expression": {
                    "op": "multiply",
                    "args": [fixed("CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}],
                },
            },
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
            {
                "id": "k10_i",
                "unit": {"symbol": "1/h"},
                "expression": {
                    "op": "divide",
                    "numerator": {"op": "individual", "id": "CL_i"},
                    "denominator": {"op": "individual", "id": "V_i"},
                },
            },
        ],
        "components": [
            {
                "kind": "matrix_exponential",
                "id": "PK",
                "compartments": ["Central"],
                "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "k10_i"}],
                "dose_compartment": "Central",
            }
        ],
        "endpoints": [
            {
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
            }
        ],
    },
    "data_bindings": [],
    "capability_requirements": ["pk.matrix_exponential", "route.iv_bolus", "iiv.lognormal"],
    "extensions": {},
}

records = []
row = 0
for subject in range(1, 9):
    records.append(
        {"subject": f"subject-{subject}", "time": 0.0, "order": 0, "source_row": row,
         "kind": "dose", "administration": "iv", "amount": 100.0}
    )
    row += 1
    for t in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        records.append(
            {"subject": f"subject-{subject}", "time": t, "order": None, "source_row": row,
             "kind": "observation", "value": 100.0 * 0.0 + 0.0}
        )
        row += 1
events = {
    "schema_version": "mantra.events/v1alpha5",
    "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "records": records,
}
(out / "amount_one_compartment.model.json").write_text(json.dumps(model, indent=2) + "\n")
(out / "amount_one_compartment.events.json").write_text(json.dumps(events, indent=2) + "\n")
print("wrote", out)

REQUEST = "mantra.identifiability-request/v1alpha1"


def request(operator, **extra):
    body = {"schema_version": REQUEST, "mode": "pre_fit_design", "operator": operator}
    body.update(extra)
    return body


requests = {
    "oral.eta_zero.request.json": request({"kind": "eta_zero_expected_fim"}),
    "amount_one_compartment.eta_zero.request.json": request({"kind": "eta_zero_expected_fim"}),
    "parent_metabolite.eta_zero.request.json": request(
        {"kind": "eta_zero_expected_fim"},
        censoring="treat_as_observed_design_approximation",
    ),
    "oral.monte_carlo.request.json": request(
        {"kind": "monte_carlo_expected_fim", "samples": 60, "seed": 20261004,
         "interval_half_width_se": 2.0}
    ),
}
for name, body in requests.items():
    (out / name).write_text(json.dumps(body, indent=2) + "\n")
print("wrote requests", sorted(requests))
