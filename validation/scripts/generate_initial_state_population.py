#!/usr/bin/env python3
"""Generate a deterministic multi-subject IV cohort with a parameter-valued baseline and a reset (issue #105).

Each subject starts with `A0_i = A0 * exp(ETA_A0)` mg in the central compartment (no dose yet),
receives a 50 mg IV bolus at t = 4 h, and is reset to its baseline at t = 10 h. Concentrations are
simulated from a hand-written piecewise closed form (no MANTRA code), with etas drawn from the declared
Omega and combined residual noise, from a fixed seed. Writes, under validation/initial_state/fixtures/:

- initial_state_truth.model.json    the generating model
- initial_state_initial.model.json  the same structure at displaced starting values (fit input)
- initial_state_population.events.json  the cohort
- initial_state_population_no_reset.events.json  control: the same cohort with the `reset` records
  removed, so a fit of the same model ignores the reset the data contain
"""

import copy
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "initial_state" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260919
SUBJECT_COUNT = 24
TRUTH = {"cl": 4.0, "v": 20.0, "a0": 60.0}
INITIAL = {"cl": 4.8, "v": 16.0, "a0": 48.0}
OMEGA = [[0.04, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.06]]
INITIAL_OMEGA = [[0.07, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.10]]
RESIDUAL = {"sigma_add": 0.05, "sigma_prop": 0.06}
INITIAL_RESIDUAL = {"sigma_add": 0.09, "sigma_prop": 0.035}
DOSE, DOSE_TIME, RESET_TIME = 50.0, 4.0, 10.0
OBSERVATION_TIMES = [0.5, 1.5, 3.0, 4.5, 6.0, 8.0, 10.5, 12.0, 14.0, 18.0]


def sample(rng, variances):
    return [rng.gauss(0.0, math.sqrt(v)) for v in variances]


def package(identifier, values, omega, residual, baseline):
    parameters = [
        {"id": "CL", "value": values["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
    ]
    effects = ["ETA_CL", "ETA_V"]
    individual = [
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
    ]
    component = {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
    covariance = omega
    if baseline:
        parameters.append({"id": "A0", "value": values["a0"], "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"})
        effects.append("ETA_A0")
        individual.append({"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "A0"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_A0"}}]}})
        component["initial_state"] = {"central": {"source": "individual", "id": "A0_i"}}
    else:
        covariance = [row[:2] for row in omega[:2]]
    parameters += [
        {"id": "SIGMA_ADD", "value": residual["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": residual["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": individual,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": identifier},
    }


def concentration(time, eta):
    """Piecewise closed form: baseline decay, a bolus at DOSE_TIME, a reset to baseline at RESET_TIME."""
    cl, v = TRUTH["cl"] * math.exp(eta[0]), TRUTH["v"] * math.exp(eta[1])
    a0 = TRUTH["a0"] * math.exp(eta[2])
    k = cl / v
    if time < DOSE_TIME:
        amount = a0 * math.exp(-k * time)
    elif time < RESET_TIME:
        amount = a0 * math.exp(-k * time) + DOSE * math.exp(-k * (time - DOSE_TIME))
    else:
        amount = a0 * math.exp(-k * (time - RESET_TIME))
    return amount / v


rng = random.Random(SEED)
records, row = [], 0
for index in range(1, SUBJECT_COUNT + 1):
    subject = f"baseline-{index:02d}"
    eta = sample(rng, [OMEGA[0][0], OMEGA[1][1], OMEGA[2][2]])
    timeline = [(DOSE_TIME, "dose"), (RESET_TIME, "reset")] + [(t, "obs") for t in OBSERVATION_TIMES]
    for time, kind in sorted(timeline):
        if kind == "dose":
            records.append({"subject": subject, "time": time, "order": 0, "source_row": row, "kind": "dose", "administration": "iv", "amount": DOSE})
        elif kind == "reset":
            records.append({"subject": subject, "time": time, "order": None, "source_row": row, "kind": "reset"})
        else:
            mean = concentration(time, eta)
            sd = math.sqrt(RESIDUAL["sigma_add"] ** 2 + (RESIDUAL["sigma_prop"] * mean) ** 2)
            records.append({"subject": subject, "time": time, "order": None, "source_row": row, "kind": "observation", "value": round(max(1e-6, mean + rng.gauss(0.0, sd)), 8)})
        row += 1

truth = package("initial-state-truth", TRUTH, OMEGA, RESIDUAL, True)
initial = package("initial-state-initial", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL, True)
for name, document in [("truth", truth), ("initial", initial)]:
    (FIXTURES / f"initial_state_{name}.model.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())
def events_document(kept):
    return json.dumps({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": kept,
    }, indent=2) + "\n"


(FIXTURES / "initial_state_population.events.json").write_bytes(events_document(records).encode())
(FIXTURES / "initial_state_population_no_reset.events.json").write_bytes(
    events_document([r for r in records if r["kind"] != "reset"]).encode())
print(f"wrote {SUBJECT_COUNT} subjects, {len(records)} records")
