#!/usr/bin/env python3
"""Generate a deterministic multi-subject cohort for issue #93 (Savic transit into `generic_ode`)
and confirm the default `Rtr` optimizer recovers the generating parameters -- especially `KTR` and
`N`, the two quantities this issue's capability actually adds.

Each subject receives three 100 mg extravascular doses (t = 0, 12, 24 h) absorbed via continuous
Savic transit (shared population KTR/N, no IIV on either -- a common, more identifiable modeling
choice for absorption-shape parameters, and the cleanest way to pool all subjects' absorption-phase
data onto one KTR/N estimate), disposed by a one-compartment `generic_ode` elimination
(`dCentral/dt = R_in(t) - K_i*Central`) with IIV on `K`. A single elimination-rate parameter, not
separate `CL`/`V`: `generic_ode` endpoints read a compartment's raw state with no implicit
amount/volume conversion (`docs/model-ir.md`), and this component's derivative only ever uses
`CL/V` as one ratio, so declaring them separately would make `CL` and `V` individually
unidentifiable from amount-only data -- a real, pre-existing `generic_ode` characteristic (not
particular to transit dosing) this fixture sidesteps by naming the ratio directly, the same way a
modeler would in practice. Concentrations are simulated from a hand-written adaptive-quadrature
convolution (`scipy.integrate.quad`, algorithmically independent of both mantra-engine's diffsol
solve and its own closed-form series kernel) with combined residual noise, from a fixed seed.

Writes, under validation/transit_absorption/fixtures/:
- transit_population_truth.model.json    the generating model
- transit_population_initial.model.json  the same structure at displaced starting values (fit input)
- transit_population_control.model.json  a naive control: N fixed at 1 (plain first-order
  absorption, no transit shape) at the same displaced starting values -- what a modeler ignorant of
  the true Savic delay would fit
- transit_population.events.json         the cohort
"""

import json
import math
import pathlib
import random
import sys

from scipy.integrate import quad
from scipy.special import gammaln

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "transit_absorption" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260925
SUBJECT_COUNT = 30
TRUTH = {"k": 0.2, "ktr": 1.0, "n": 2.2}
INITIAL = {"k": 0.26, "ktr": 1.4, "n": 1.7}
OMEGA = [[0.09]]
INITIAL_OMEGA = [[0.13]]
RESIDUAL = {"sigma_add": 0.05, "sigma_prop": 0.08}
INITIAL_RESIDUAL = {"sigma_add": 0.1, "sigma_prop": 0.15}
DOSE = 100.0
DOSE_TIMES = [0.0, 12.0, 24.0]
OBSERVATION_TIMES = [1.0, 3.0, 6.0, 9.0, 12.5, 15.0, 18.0, 24.5, 27.0, 33.0, 40.0, 48.0]


def package(identifier, values, omega, residual, fix_n_at_one=False):
    parameters = [
        {"id": "K", "value": values["k"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
        {"id": "KTR", "value": values["ktr"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
    ]
    individual = [
        {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
        {"id": "KTR_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KTR"}},
    ]
    if fix_n_at_one:
        n_spec = 1.0
    else:
        parameters.append({"id": "N", "value": values["n"], "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"})
        individual.append({"id": "N_i", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "N"}})
        n_spec = "N_i"
    parameters += [
        {"id": "SIGMA_ADD", "value": residual["sigma_add"], "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": residual["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    component = {
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Central"],
        "derivatives": [
            {
                "op": "negate",
                "arg": {
                    "op": "multiply",
                    "args": [
                        {"op": "individual", "id": "K_i"},
                        {"op": "state", "id": "Central"},
                    ],
                },
            }
        ],
        "dosing": {"mode": "transit", "target_compartment": "Central", "rate": "KTR_i", "n": n_spec},
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": omega}],
            "individual_parameters": individual,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "route.transit_absorption", "iiv.lognormal"],
        "extensions": {"validation_role": identifier},
    }


def log_gamma_density(elapsed, ktr, n):
    """ln[ktr^n/Gamma(n) * elapsed^(n-1) * exp(-ktr*elapsed)], -inf for elapsed <= 0."""
    if elapsed <= 0.0:
        return float("-inf")
    return n * math.log(ktr) - gammaln(n) + (n - 1.0) * math.log(elapsed) - ktr * elapsed


def mode_convolution(delta_t, k, ktr, n):
    """I(delta_t; k) = integral_0^delta_t g(tau) * exp(-k*(delta_t - tau)) d(tau), g the transit
    density -- via adaptive quadrature (scipy QUADPACK), independent of both mantra-engine's
    diffsol solve and its own closed-form positive-term series kernel."""
    if delta_t <= 0.0:
        return 0.0

    def integrand(tau):
        log_g = log_gamma_density(tau, ktr, n)
        if log_g == float("-inf"):
            return 0.0
        return math.exp(log_g - k * (delta_t - tau))

    value, _ = quad(integrand, 0.0, delta_t, limit=200)
    return value


def amount(time, k_i, ktr, n):
    return sum(
        DOSE * mode_convolution(time - t_dose, k_i, ktr, n)
        for t_dose in DOSE_TIMES
        if t_dose <= time
    )


rng = random.Random(SEED)
records, row = [], 0
for index in range(1, SUBJECT_COUNT + 1):
    subject = f"transit-{index:02d}"
    eta_k = rng.gauss(0.0, math.sqrt(OMEGA[0][0]))
    k_i = TRUTH["k"] * math.exp(eta_k)
    timeline = [(t, "dose") for t in DOSE_TIMES] + [(t, "obs") for t in OBSERVATION_TIMES]
    for time, kind in sorted(timeline):
        if kind == "dose":
            records.append({"subject": subject, "time": time, "order": 0, "source_row": row, "kind": "extravascular_dose", "amount": DOSE})
        else:
            mean = amount(time, k_i, TRUTH["ktr"], TRUTH["n"])
            sd = math.sqrt(RESIDUAL["sigma_add"] ** 2 + (RESIDUAL["sigma_prop"] * mean) ** 2)
            records.append({"subject": subject, "time": time, "order": None, "source_row": row, "kind": "observation", "value": round(max(1e-6, mean + rng.gauss(0.0, sd)), 8)})
        row += 1

truth = package("transit-population-truth", TRUTH, OMEGA, RESIDUAL)
initial = package("transit-population-initial", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL)
control = package("transit-population-control", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL, fix_n_at_one=True)
for name, document in [("truth", truth), ("initial", initial), ("control", control)]:
    (FIXTURES / f"transit_population_{name}.model.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())

events = {
    "schema_version": "mantra.events/v1alpha3",
    "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "records": records,
}
(FIXTURES / "transit_population.events.json").write_bytes((json.dumps(events, indent=2) + "\n").encode())
print(f"wrote {SUBJECT_COUNT} subjects, {len(records)} records")
