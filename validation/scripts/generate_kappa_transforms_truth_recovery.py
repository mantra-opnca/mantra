#!/usr/bin/env python3
"""Generates the issue #191 kappa (occasion-level) transform truth-recovery study fixtures.

The eta study (`generate_random_effect_transforms_truth_recovery.py`, issue #110) asks whether a
declared transform absorbs a skewed/heavy-tailed *subject-level* latent so the reported raw EBEs
look Gaussian again. This is the same question for an *occasion-level* kappa, the object
the occasion fitter (`mantra fit` on an occasion-level plan) fits and `mantra diagnostics` reports on.

Design: one-compartment IV bolus, K = 3 dose-triggered occasions per subject, 5 samples each,
`CL_i = CL * exp(T(KAPPA_CL))`, `V_i = V * exp(ETA_V)`. The generating `T` is `shash` (Jones &
Pewsey 2009) at a skew+kurtosis setting, applied to raw `KAPPA_CL ~ N(0, PI_CL)`. Data is
generated here in Python (not through `mantra simulate --with-variability`, which cannot reach an
occasion-level model), so the generator is independent of the Rust simulation path under test.

Fit arms against the *same* simulated data, all starting away from truth:
- `identity`: no transform declared -- the "what the post-hoc SHASH diagnostic flags" baseline.
- `declared_shash`: `shash` declared on `KAPPA_CL` (matching family).
- `declared_tukey_g_h`: `tukey_g_h` declared on `KAPPA_CL` (cross-family).
- `lumped_declared_shash`: the same scientific model as `iov_lumped` (one subject-level eta per
  occasion group, "same"-tied variance) with the *same* `shash` declared on every group eta and
  fit by `mantra fit --optimizer rtr`, the cross-representation check (`iov_lumped_eta`'s design).
"""

import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "random_effect_transforms" / "kappa" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260921
SUBJECTS = 200
K = 4
OCCASION_SPACING_H = 24.0
SAMPLE_OFFSETS_H = [0.5, 1.5, 3.0, 6.0, 12.0, 20.0]
DOSE = 100.0

TRUTH = {"CL": 5.0, "V": 50.0, "SIGMA_ADD": 0.15}
INITIAL = {"CL": 4.4, "V": 44.0, "SIGMA_ADD": 0.25}
OMEGA_V_TRUTH, OMEGA_V_INITIAL = 0.04, 0.03
PI_TRUTH, PI_INITIAL = 0.09, 0.06
GENERATOR = {"epsilon": 0.5, "delta": 0.6}
DECLARED_FITS = [
    {"kind": "shash", "initial": {"epsilon": 0.2, "delta": 0.85}},
    {"kind": "tukey_g_h", "initial": {"g": 0.2, "h": 0.2}},
]
DOSE_RULE = {
    "trigger": {"kind": "dose"},
    "sharing": {"mode": "independent"},
    "before_first_boundary": "own_occasion",
}


def shash_forward(z, epsilon, delta):
    return math.sinh((math.asinh(z) + epsilon) / delta)


def transform_declaration(declared_fit):
    kind = declared_fit["kind"]
    initial = declared_fit["initial"]
    ids = {name: f"KAPPA_CL_{name.upper()}" for name in initial}
    # Issue #190: each shape parameter's domain must lie inside the transform's monotone set.
    domains = {"delta": "positive", "s": "positive", "h": "nonnegative"}
    parameters = [
        {"id": ids[name], "value": value, "unit": {"symbol": "1"}, "domain": domains.get(name, "real"), "role": "structural"}
        for name, value in initial.items()
    ]
    declaration = {
        "id": "KAPPA_CL_TRANSFORM",
        "effect": "KAPPA_CL",
        "transform": {"kind": kind, **{name: ids[name] for name in initial}},
    }
    return parameters, declaration


def package(identifier, values, omega_v, pi_cl, declared_fit):
    model = {
        "id": identifier,
        "parameters": [
            {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [
            {"id": "IIV", "effects": ["ETA_V"], "covariance": [[omega_v]]},
            {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_cl]], "level": {"occasion": DOSE_RULE}},
        ],
        "individual_parameters": [
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_CL"}}]}},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
        ],
        "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
    }
    if declared_fit is not None:
        parameters, declaration = transform_declaration(declared_fit)
        model["parameters"].extend(parameters)
        model["random_effect_transforms"] = [declaration]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": identifier},
    }


def lumped_package(identifier, values, omega_v, pi_cl, declared_fit):
    group_etas = [f"ETA_CL_OCC{g}" for g in range(1, K + 1)]
    shape_parameters, declaration = transform_declaration(declared_fit)
    shape_ids = declaration["transform"]
    model = {
        "id": identifier,
        "parameters": [
            {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            *shape_parameters,
        ],
        "random_effects": [{
            "id": "IIV",
            "effects": ["ETA_V", *group_etas],
            "covariance": [[(omega_v if i == j == 0 else pi_cl if i == j else 0.0) for j in range(K + 1)] for i in range(K + 1)],
            "same": [{"source": [group_etas[0]], "replicas": [[eta] for eta in group_etas[1:]]}],
            # Each occasion eta in a group of its own, so none covaries with ETA_V (issue #506).
            "structure": {"kind": "block_diagonal", "blocks": [["ETA_V"], *([eta] for eta in group_etas)]},
        }],
        "iov_lumped": [{"id": "CL_IOV", "parameter": "CL_i", "rule": DOSE_RULE, "max_groups": K, "group_etas": group_etas}],
        "random_effect_transforms": [
            {"id": f"{eta}_TRANSFORM", "effect": eta, "transform": shape_ids} for eta in group_etas
        ],
        "individual_parameters": [
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "add", "args": [{"op": "random_effect", "id": eta} for eta in group_etas]}},
            ]}},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
        ],
        "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": model,
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": identifier},
    }


def main():
    rng = random.Random(SEED)
    events, raw_kappas = [], []
    source_row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"kappa-transform-{index:03d}"
        v = TRUTH["V"] * math.exp(rng.gauss(0.0, math.sqrt(OMEGA_V_TRUTH)))
        kappas = [rng.gauss(0.0, math.sqrt(PI_TRUTH)) for _ in range(K)]
        raw_kappas.append(kappas)
        cls = [TRUTH["CL"] * math.exp(shash_forward(z, GENERATOR["epsilon"], GENERATOR["delta"])) for z in kappas]
        amount = 0.0
        for occasion in range(K):
            start = occasion * OCCASION_SPACING_H
            events.append({"subject": subject, "time": start, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": DOSE})
            source_row += 1
            amount += DOSE
            # One-compartment IV bolus: this occasion's CL governs its own window; carry-over
            # amount decays under the same window's CL (occasions switch at the dose).
            for offset in SAMPLE_OFFSETS_H:
                decayed = amount * math.exp(-cls[occasion] / v * offset)
                value = max(1e-6, decayed / v + rng.gauss(0.0, TRUTH["SIGMA_ADD"]))
                events.append({"subject": subject, "time": start + offset, "order": None, "source_row": source_row, "kind": "observation", "value": round(value, 8)})
                source_row += 1
            amount *= math.exp(-cls[occasion] / v * OCCASION_SPACING_H)
    (FIXTURES / "identity.model.json").write_bytes((json.dumps(package("kappa-identity", INITIAL, OMEGA_V_INITIAL, PI_INITIAL, None), indent=2) + "\n").encode())
    for declared_fit in DECLARED_FITS:
        (FIXTURES / f"declared_{declared_fit['kind']}.model.json").write_bytes(
            (json.dumps(package(f"kappa-declared-{declared_fit['kind']}", INITIAL, OMEGA_V_INITIAL, PI_INITIAL, declared_fit), indent=2) + "\n").encode()
        )
    (FIXTURES / "lumped_declared_shash.model.json").write_bytes(
        (json.dumps(lumped_package("kappa-lumped-declared-shash", INITIAL, OMEGA_V_INITIAL, PI_INITIAL, DECLARED_FITS[0]), indent=2) + "\n").encode()
    )
    (FIXTURES / "events.json").write_bytes(
        (json.dumps({"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": events}, indent=2) + "\n").encode()
    )
    (FIXTURES / "truth.json").write_bytes(
        (json.dumps(
            {
                "subject_count": SUBJECTS,
                "occasions_per_subject": K,
                "truth": TRUTH,
                "omega_v": OMEGA_V_TRUTH,
                "pi_cl": PI_TRUTH,
                "generator": {"kind": "shash", **GENERATOR},
                "median_cl": TRUTH["CL"] * math.exp(shash_forward(0.0, GENERATOR["epsilon"], GENERATOR["delta"])),
                "declared_fits": DECLARED_FITS,
                "raw_kappas": raw_kappas,
            },
            indent=2,
        )
        + "\n").encode()
    )
    print(f"Wrote kappa-transform fixtures ({SUBJECTS} subjects x {K} occasions) to {FIXTURES}")


if __name__ == "__main__":
    main()
