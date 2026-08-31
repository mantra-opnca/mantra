#!/usr/bin/env python3
"""Generate a deterministic, recoverable one-compartment oral validation dataset."""

import json
import math
import pathlib
import sys


ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "basic" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

TRUTH = {"cl": 4.0, "v": 20.0, "ka": 1.2}
INITIAL = {"cl": 4.2, "v": 19.0, "ka": 1.1}
OMEGA = [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]]
RESIDUAL = {"kind": "combined", "sigma_add": 0.03, "sigma_prop": 0.06}
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
ETAS = [
    (-0.24, 0.10, -0.12),
    (-0.16, -0.08, 0.08),
    (-0.08, 0.18, -0.04),
    (-0.02, -0.16, 0.16),
    (0.04, 0.04, -0.18),
    (0.10, -0.12, 0.04),
    (0.16, 0.14, 0.12),
    (0.22, -0.04, -0.08),
]
NOISE = [-0.45, 0.20, 0.55, -0.30, 0.10, 0.35, -0.20, 0.05]


def package(identifier, parameters):
    return {
        "schema_version": "mantra.model-package/v1alpha2",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": parameters["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": parameters["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": parameters["ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": RESIDUAL["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": RESIDUAL["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": OMEGA}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "oral_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [
            "pk.one_compartment",
            "route.oral_first_order",
            "iiv.lognormal",
        ],
        "extensions": {"validation_role": identifier},
    }


def concentration(time, eta):
    cl = TRUTH["cl"] * math.exp(eta[0])
    v = TRUTH["v"] * math.exp(eta[1])
    ka = TRUTH["ka"] * math.exp(eta[2])
    k = cl / v
    return 100.0 * ka / (v * (ka - k)) * (math.exp(-k * time) - math.exp(-ka * time))


events = []
source_row = 0
for subject_index, eta in enumerate(ETAS, start=1):
    subject = f"simple-{subject_index:02d}"
    events.append(
        {
            "subject": subject,
            "time": 0.0,
            "order": 0,
            "source_row": source_row,
            "kind": "oral_dose",
            "amount": 100.0,
        }
    )
    source_row += 1
    for time_index, time in enumerate(TIMES):
        prediction = concentration(time, eta)
        sd = RESIDUAL["sigma_add"] + RESIDUAL["sigma_prop"] * prediction
        signed_noise = NOISE[(time_index + 3 * subject_index) % len(NOISE)]
        value = max(1e-6, prediction + signed_noise * sd)
        events.append(
            {
                "subject": subject,
                "time": time,
                "order": None,
                "source_row": source_row,
                "kind": "observation",
                "value": round(value, 8),
            }
        )
        source_row += 1

(FIXTURES / "simple_truth.model.json").write_text(
    json.dumps(package("simple-population-truth", TRUTH), indent=2) + "\n"
)
(FIXTURES / "simple_initial.model.json").write_text(
    json.dumps(package("simple-population-initial", INITIAL), indent=2) + "\n"
)
(FIXTURES / "simple_population.events.json").write_text(
    json.dumps(
        {"schema_version": "mantra.events/v1alpha2", "records": events}, indent=2
    )
    + "\n"
)
