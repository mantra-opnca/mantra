#!/usr/bin/env python3
"""Fixtures of the saddle-reset comparison's nonlinear ODE case (issue #286).

An intravenous bolus into a central compartment with Michaelis-Menten elimination and two
peripheral compartments. The model is exactly symmetric under exchanging the two peripherals'
rate pairs `(K12, K21) <-> (K13, K31)`, so the optimum of the tied model (one rate pair for both)
is a stationary point of the full model, and the truth gives the peripherals distinct speeds.
Writes the truth, the full model at the symmetric package start, the tied model, and the
event template the comparison simulates its population on.

    python3 validation/saddle_reset/generate_fixture.py [ROOT]
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
FIXTURES = ROOT / "validation" / "saddle_reset" / "fixtures"
SUBJECTS = 24
TIMES = (0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0, 36.0, 48.0)
DOSE = 100.0
TRUTH = {"VM": 8.0, "KM": 20.0, "K12": 0.3, "K21": 0.1, "K13": 2.0, "K31": 1.0,
         "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.08}
OMEGA = 0.09


def fixed(name):
    return {"op": "fixed", "id": name}


def individual(name):
    return {"op": "individual", "id": name}


def state(name):
    return {"op": "state", "id": name}


def times(*args):
    return {"op": "multiply", "args": list(args)}


def plus(*args):
    return {"op": "add", "args": list(args)}


def minus(arg):
    return {"op": "negate", "arg": arg}


def package(identifier, values, tied=False):
    rates = ["KP", "KQ"] if tied else ["K12", "K21", "K13", "K31"]
    k12, k21, k13, k31 = ("KP_i", "KQ_i", "KP_i", "KQ_i") if tied else ("K12_i", "K21_i", "K13_i", "K31_i")
    parameters = [
        {"id": "VM", "value": values["VM"], "unit": {"symbol": "mg/h"}, "domain": "positive", "role": "structural"},
        {"id": "KM", "value": values["KM"], "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
    ]
    for rate in rates:
        parameters.append({"id": rate, "value": values[rate], "unit": {"symbol": "1/h"},
                           "domain": "positive", "role": "structural"})
    parameters += [
        {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"},
        {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
    ]
    individuals = [{"id": "VM_i", "unit": {"symbol": "mg/h"},
                    "expression": times(fixed("VM"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VM"}})},
                   {"id": "KM_i", "unit": {"symbol": "mg"}, "expression": fixed("KM")}]
    for rate in rates:
        individuals.append({"id": f"{rate}_i", "unit": {"symbol": "1/h"}, "expression": fixed(rate)})
    elimination = {"op": "divide",
                   "numerator": times(individual("VM_i"), state("Central")),
                   "denominator": plus(individual("KM_i"), state("Central"))}
    central = plus(
        minus(elimination),
        minus(times(individual(k12), state("Central"))),
        times(individual(k21), state("Peripheral1")),
        minus(times(individual(k13), state("Central"))),
        times(individual(k31), state("Peripheral2")),
    )
    peripheral1 = plus(times(individual(k12), state("Central")), minus(times(individual(k21), state("Peripheral1"))))
    peripheral2 = plus(times(individual(k13), state("Central")), minus(times(individual(k31), state("Peripheral2"))))
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_VM"], "covariance": [[OMEGA]]}],
            "individual_parameters": individuals,
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Central", "Peripheral1", "Peripheral2"],
                "derivatives": [central, peripheral1, peripheral2],
                "dosing": {"mode": "direct", "dose_compartment": "Central"},
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD",
                                          "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {"validation_role": "saddle_reset_ode_exchange_symmetry"},
    }


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    # The symmetric package start: both peripherals at the truth's geometric-mean rates.
    symmetric = dict(TRUTH)
    symmetric["K12"] = symmetric["K13"] = (TRUTH["K12"] * TRUTH["K13"]) ** 0.5
    symmetric["K21"] = symmetric["K31"] = (TRUTH["K21"] * TRUTH["K31"]) ** 0.5
    tied = dict(TRUTH, KP=symmetric["K12"], KQ=symmetric["K21"])
    documents = {
        "ode_truth.model.json": package("saddle-reset-ode-truth", TRUTH),
        "ode_symmetric.model.json": package("saddle-reset-ode-symmetric", symmetric),
        "ode_tied.model.json": package("saddle-reset-ode-tied", tied, tied=True),
    }
    records = []
    row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"ode-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": row,
                            "kind": "observation", "value": 1.0})
            row += 1
    documents["ode_template.events.json"] = {"schema_version": "mantra.events/v1alpha5",
                                             "units": {"time": "h", "amount": "mg", "concentration": "mg"},
                                             "records": records}
    for name, document in documents.items():
        (FIXTURES / name).write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {len(documents)} saddle-reset ODE fixtures")


if __name__ == "__main__":
    main()
