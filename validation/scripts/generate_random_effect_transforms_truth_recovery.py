#!/usr/bin/env python3
"""Generates the issue #110 truth-recovery study fixtures across three generating scenarios.

All three scenarios generate via `shash` (Jones & Pewsey 2009) alone, isolating one shape axis
at a time by choice of (epsilon, delta) -- `shash`'s own decomposition already separates skew
(epsilon) from tail-weight (delta) -- rather than switching generating families per scenario:

- `shash_skew_and_kurtosis`: epsilon=0.4, delta=0.7 -- both axes, the exact issue #80/#110
  motivating case. Declared fits tried: `shash` (matching family) and `tukey_gh` (cross-family --
  also a two-shape-parameter family covering the same two axes).
- `shash_kurtosis_only`: epsilon=0.0, delta=0.2 -- pure tail-weight change, no skew. Declared fit
  tried: `heavy_tail_t_dist` (the Cornish-Fisher t construction, cross-family relative to the
  `shash` generator). Petersson's own `heavy_tail` was fit here too until issue #190 RQ3 removed
  it; its evidence is in `validation/random_effect_transforms/heavy_tail_inner/`.
- `shash_skew_only`: epsilon=0.5, delta=1.0 -- pure skew, no tail-weight change. Declared fit
  tried: `box_cox` (Petersson's own skew-specific tool -- cross-family relative to `shash`).

All three start CL/V/Ka/Omega/residual from a perturbed (non-truth) initial guess, matching
`generate_simple_population.py`'s own precedent.
"""

import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "random_effect_transforms" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SUBJECT_COUNT = 150
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]

TRUTH = {"cl": 4.0, "v": 20.0, "ka": 1.2}
INITIAL = {"cl": 4.3, "v": 18.5, "ka": 1.35}
OMEGA = [[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]]
INITIAL_OMEGA = [[0.06, 0.0, 0.0], [0.0, 0.055, 0.0], [0.0, 0.0, 0.08]]
RESIDUAL = {"sigma_add": 0.03, "sigma_prop": 0.06}
INITIAL_RESIDUAL = {"sigma_add": 0.045, "sigma_prop": 0.045}

# Each scenario: a generating (epsilon, delta) under `shash` alone, and the declared-fit
# transform kinds to try against that same simulated dataset (each with its own shape-parameter
# initial guess, matching this project's "start away from truth" precedent).
SCENARIOS = [
    {
        "name": "shash_skew_and_kurtosis",
        "seed": 20260918,
        "generator": {"epsilon": 0.4, "delta": 0.7},
        "declared_fits": [
            {"kind": "shash", "initial": {"epsilon": 0.2, "delta": 0.85}},
            {"kind": "tukey_g_h", "initial": {"g": 0.2, "h": 0.2}},
        ],
    },
    {
        "name": "shash_kurtosis_only",
        "seed": 20260919,
        # delta=0.6 (a magnitude comparable to the skew scenarios) and delta=0.3 both turned out
        # to be too mild a pure-kurtosis shift to reliably trip the #80 diagnostic at N=150 --
        # excess kurtosis is inherently harder to detect than skewness at a given sample size (a
        # real, disclosed finding, not a bug). delta=0.2 was chosen empirically (p=0.0025,
        # comfortably significant) after delta=0.3 (p=0.21) and delta=0.25 (p=0.049, marginal)
        # were tried and found insufficiently robust.
        "generator": {"epsilon": 0.0, "delta": 0.2},
        "declared_fits": [
            {"kind": "heavy_tail_t_dist", "initial": {"df": 30.0}},
        ],
    },
    {
        "name": "shash_skew_only",
        "seed": 20260920,
        "generator": {"epsilon": 0.5, "delta": 1.0},
        "declared_fits": [
            {"kind": "box_cox", "initial": {"lambda": 0.2}},
        ],
    },
]


def cholesky(matrix):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = (
                math.sqrt(matrix[i][i] - total)
                if i == j
                else (matrix[i][j] - total) / lower[j][j]
            )
    return lower


def sample_mvn(rng, covariance):
    lower = cholesky(covariance)
    n = len(covariance)
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    return [sum(lower[i][k] * z[k] for k in range(n)) for i in range(n)]


def shash_forward(z, epsilon, delta):
    return math.sinh((math.asinh(z) + epsilon) / delta)


def residual_variance(residual, prediction):
    return residual["sigma_add"] ** 2 + (residual["sigma_prop"] * prediction) ** 2


def concentration(time, cl, v, ka):
    k = cl / v
    return 100.0 * ka / (v * (ka - k)) * (math.exp(-k * time) - math.exp(-ka * time))


def transform_declaration_json(declared_fit):
    kind = declared_fit["kind"]
    initial = declared_fit["initial"]
    param_ids = {name: f"ETA_CL_{name.upper()}" for name in initial}
    parameters = []
    # Issue #190: each shape parameter's domain must lie inside the set that keeps its transform
    # monotone (`compile()` rejects anything wider) -- `h >= 0`, `df > 1/4`. `h` is
    # `nonnegative` (square chart) rather than `positive`: `h = 0` is legitimate, and a log chart
    # lets the fit run log(h) -> -inf and stop there spuriously.
    admissible_domains = {
        "delta": "positive",
        "s": "positive",
        "h": "nonnegative",
        "df": {"greater_than": {"lower": 0.25}},
    }
    for name, value in initial.items():
        domain = admissible_domains.get(name, "real")
        parameters.append(
            {
                "id": param_ids[name],
                "value": value,
                "unit": {"symbol": "1"},
                "domain": domain,
                "role": "structural",
            }
        )
    transform = {"kind": kind, **{name: param_ids[name] for name in initial}}
    declaration = {"id": "ETA_CL_TRANSFORM", "effect": "ETA_CL", "transform": transform}
    return parameters, declaration


def package(identifier, parameters, omega, residual, declared_fit):
    individual_parameters = [
        {
            "id": "CL_i",
            "unit": {"symbol": "L/h"},
            "expression": {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                ],
            },
        },
        {
            "id": "V_i",
            "unit": {"symbol": "L"},
            "expression": {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
                ],
            },
        },
        {
            "id": "Ka_i",
            "unit": {"symbol": "1/h"},
            "expression": {
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "Ka"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}},
                ],
            },
        },
    ]
    model_parameters = [
        {"id": "CL", "value": parameters["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": parameters["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "Ka", "value": parameters["ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": residual["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": residual["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    scientific_model = {
        "id": identifier,
        "parameters": model_parameters,
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": omega}],
        "individual_parameters": individual_parameters,
        "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
    }
    if declared_fit is not None:
        extra_params, declaration = transform_declaration_json(declared_fit)
        scientific_model["parameters"].extend(extra_params)
        scientific_model["random_effect_transforms"] = [declaration]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": scientific_model,
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": identifier},
    }


def generate_scenario(scenario):
    name = scenario["name"]
    rng = random.Random(scenario["seed"])
    generator = scenario["generator"]
    events = []
    source_row = 0
    raw_etas_cl = []
    for subject_index in range(1, SUBJECT_COUNT + 1):
        subject = f"ret-{name}-{subject_index:03d}"
        eta = sample_mvn(rng, OMEGA)
        raw_etas_cl.append(eta[0])
        transformed_cl_eta = shash_forward(eta[0], generator["epsilon"], generator["delta"])
        cl = TRUTH["cl"] * math.exp(transformed_cl_eta)
        v = TRUTH["v"] * math.exp(eta[1])
        ka = TRUTH["ka"] * math.exp(eta[2])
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
            prediction = concentration(time, cl, v, ka)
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

    (FIXTURES / f"{name}.identity.model.json").write_bytes(
        (json.dumps(package(f"{name}-identity", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL, None), indent=2) + "\n").encode()
    )
    for declared_fit in scenario["declared_fits"]:
        (FIXTURES / f"{name}.declared_{declared_fit['kind']}.model.json").write_bytes(
            (json.dumps(
                package(
                    f"{name}-declared-{declared_fit['kind']}",
                    INITIAL,
                    INITIAL_OMEGA,
                    INITIAL_RESIDUAL,
                    declared_fit,
                ),
                indent=2,
            )
            + "\n").encode()
        )
    (FIXTURES / f"{name}.events.json").write_bytes(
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
    (FIXTURES / f"{name}.truth.json").write_bytes(
        (json.dumps(
            {
                "subject_count": SUBJECT_COUNT,
                "truth": TRUTH,
                "omega": OMEGA,
                "residual": RESIDUAL,
                "generator": {"kind": "shash", **generator},
                "declared_fits": scenario["declared_fits"],
                "raw_etas_cl": raw_etas_cl,
            },
            indent=2,
        )
        + "\n").encode()
    )
    print(f"Wrote {name} fixtures ({len(scenario['declared_fits'])} declared-fit variant(s))")


if __name__ == "__main__":
    for scenario in SCENARIOS:
        generate_scenario(scenario)
    print(f"All fixtures written to {FIXTURES}")
