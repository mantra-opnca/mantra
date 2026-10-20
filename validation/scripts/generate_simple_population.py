#!/usr/bin/env python3
"""Generate a deterministic, recoverable one-compartment oral validation dataset.

Etas and residual noise are drawn from the declared Omega/residual distributions with a
fixed seed (not hand-typed sequences) so that, now that the fit also estimates Omega and
the residual scales rather than holding them fixed at truth, "truth" is actually the
generating distribution those draws came from and parameter recovery is a meaningful check
rather than an artifact of a deterministic sequence whose empirical variance never matched
the declared covariance it was labeled with.
"""

import json
import math
import pathlib
import random
import sys


ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "basic" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260831
SUBJECT_COUNT = 8

TRUTH = {"cl": 4.0, "v": 20.0, "ka": 1.2}
INITIAL = {"cl": 4.2, "v": 19.0, "ka": 1.1}
OMEGA = [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]]
RESIDUAL = {"kind": "combined", "sigma_add": 0.03, "sigma_prop": 0.06}
# Deliberately off-truth so the fit exercises Omega/residual recovery on the product
# manifold, not just the fixed effects (which were the only block the original
# fixed-effect-only slice ever moved).
INITIAL_OMEGA = [[0.055, 0.0, 0.0], [0.0, 0.028, 0.0], [0.0, 0.0, 0.075]]
INITIAL_RESIDUAL = {"kind": "combined", "sigma_add": 0.04, "sigma_prop": 0.045}
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]


def cholesky(matrix):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                lower[i][j] = math.sqrt(matrix[i][i] - total)
            else:
                lower[i][j] = (matrix[i][j] - total) / lower[j][j]
    return lower


def sample_mvn(rng, covariance):
    lower = cholesky(covariance)
    n = len(covariance)
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    return [sum(lower[i][k] * z[k] for k in range(n)) for i in range(n)]


def residual_variance(residual, prediction):
    if residual["kind"] == "combined":
        return residual["sigma_add"] ** 2 + (residual["sigma_prop"] * prediction) ** 2
    raise ValueError(f"unsupported residual kind {residual['kind']}")


def package(identifier, parameters, omega, residual):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": parameters["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": parameters["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": parameters["ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": residual["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": residual["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [
            "pk.one_compartment",
            "route.extravascular_first_order",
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


rng = random.Random(SEED)
events = []
source_row = 0
for subject_index in range(1, SUBJECT_COUNT + 1):
    subject = f"simple-{subject_index:02d}"
    eta = sample_mvn(rng, OMEGA)
    events.append(
        {
            "subject": subject,
            "time": 0.0,
            "order": 0,
            "source_row": source_row,
            "kind": "dose",
            "administration": "extravascular",
            "amount": 100.0,
        }
    )
    source_row += 1
    for time in TIMES:
        prediction = concentration(time, eta)
        noise = rng.gauss(0.0, 1.0) * math.sqrt(residual_variance(RESIDUAL, prediction))
        value = max(1e-6, prediction + noise)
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

(FIXTURES / "simple_truth.model.json").write_bytes(
    (json.dumps(package("simple-population-truth", TRUTH, OMEGA, RESIDUAL), indent=2) + "\n").encode()
)
(FIXTURES / "simple_initial.model.json").write_bytes(
    (json.dumps(
        package("simple-population-initial", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL),
        indent=2,
    )
    + "\n").encode()
)
(FIXTURES / "simple_population.events.json").write_bytes(
    (json.dumps(
        {
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": events,
        },
        indent=2,
    )
    + "\n").encode()
)
