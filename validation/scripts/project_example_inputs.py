#!/usr/bin/env python3
"""The synthetic inputs of the end-to-end project example (issue #274, the last Stage 2 item).

A two-compartment oral truth generates a 24-subject trial through `mantra simulate` (ChaCha8, a
fixed seed; a thread count never changes a draw). The trial cut as first delivered carries one
transcription error, subject `s07`'s dose entered as 1000 mg where 100 mg was given; the corrected
cut has 100 mg. The one-compartment start the project begins from is off the truth on purpose.

    project_example_inputs.py ROOT [--mantra PATH]
"""

import argparse
import copy
import json
import pathlib
import subprocess
import tempfile

SEED = 20261018
SUBJECTS = 24
DOSE = 100.0
WRONG_DOSE = 1000.0
WRONG_SUBJECT = "s07"
TIMES = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0, 36.0, 48.0]


def parameter(identifier, value, unit, domain, role):
    return {"id": identifier, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def lognormal(identifier, fixed, effect, unit):
    return {
        "id": identifier,
        "unit": {"symbol": unit},
        "expression": {
            "op": "multiply",
            "args": [{"op": "fixed", "id": fixed}, {"op": "exp", "arg": {"op": "random_effect", "id": effect}}],
        },
    }


def one_compartment(identifier, cl, v, ka, omega, sigma_add, sigma_prop):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                parameter("CL", cl, "L/h", "positive", "structural"),
                parameter("V", v, "L", "positive", "structural"),
                parameter("Ka", ka, "1/h", "positive", "structural"),
                parameter("SIGMA_ADD", sigma_add, "mg/L", "nonnegative", "residual"),
                parameter("SIGMA_PROP", sigma_prop, "1", "nonnegative", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": omega}],
            "individual_parameters": [
                lognormal("CL_i", "CL", "ETA_CL", "L/h"),
                lognormal("V_i", "V", "ETA_V", "L"),
                lognormal("Ka_i", "Ka", "ETA_KA", "1/h"),
            ],
            "components": [
                {
                    "kind": "one_compartment_linear",
                    "id": "PK",
                    "administration": "extravascular_first_order",
                    "clearance": "CL_i",
                    "volume": "V_i",
                    "absorption_rate": "Ka_i",
                }
            ],
            "endpoints": [
                {
                    "id": "DV",
                    "component": "PK",
                    "prediction": "central_concentration",
                    "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
                }
            ],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {},
    }


def two_compartment_truth():
    package = one_compartment(
        "project-example-truth",
        4.0,
        20.0,
        1.2,
        [[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.16]],
        0.05,
        0.1,
    )
    model = package["scientific_model"]
    model["parameters"][3:3] = [
        parameter("Q", 3.0, "L/h", "positive", "structural"),
        parameter("VP", 30.0, "L", "positive", "structural"),
    ]
    model["individual_parameters"] += [
        {"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "Q"}},
        {"id": "VP_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "VP"}},
    ]
    model["components"] = [
        {
            "kind": "mammillary_linear",
            "id": "PK",
            "dosing": {"mode": "depot", "depots": [{"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": None}]},
            "central_clearance": "CL_i",
            "central_volume": "V_i",
            "peripherals": [{"clearance": "Q_i", "volume": "VP_i"}],
        }
    ]
    package["capability_requirements"] = ["pk.mammillary_n_compartment", "pk.depot_absorption", "iiv.lognormal"]
    return package


def design():
    records = []
    row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"s{index:02d}"
        records.append(
            {"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose", "administration": "extravascular", "amount": DOSE}
        )
        row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": row, "kind": "observation", "value": 0.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default="target/release/mantra")
    args = parser.parse_args()
    root = pathlib.Path(args.root).resolve()
    inputs = root / "validation" / "project_example" / "inputs"
    mantra = (root / args.mantra).resolve()
    truth = two_compartment_truth()
    start = one_compartment(
        "project-example-base", 3.0, 25.0, 0.8, [[0.12, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.2]], 0.08, 0.15
    )
    events = design()
    write(inputs / "truth.model.json", truth)
    write(inputs / "base.model.json", start)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        write(scratch / "truth.json", truth)
        write(scratch / "design.json", events)
        report = json.loads(
            subprocess.run(
                [str(mantra), "simulate", str(scratch / "truth.json"), str(scratch / "design.json"), "--replicates", "1", "--seed", str(SEED), "-q"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    simulated = {(r["subject"], r["source_row"]): r["simulated_observation"] for r in report["records"]}
    for record in events["records"]:
        if record["kind"] == "observation":
            # Concentrations below zero are what additive noise draws near the end of a profile; the
            # synthetic trial keeps them as observed values rather than inventing a censoring rule.
            record["value"] = round(simulated[(record["subject"], record["source_row"])], 6)
    corrected = copy.deepcopy(events)
    for record in events["records"]:
        if record["subject"] == WRONG_SUBJECT and record["kind"] == "dose":
            record["amount"] = WRONG_DOSE
    write(inputs / "trial.events.json", events)
    write(inputs / "trial_corrected.events.json", corrected)
    # A legacy step: a control stream from an earlier tool and the model someone translated from it
    # by hand, with nothing recording how.
    legacy = one_compartment(
        "legacy-run5", 3.8, 21.0, 1.1, [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]], 0.05, 0.12
    )
    write(inputs / "legacy" / "run5.model.json", legacy)
    (inputs / "legacy" / "run5.ctl").write_bytes(
        "$PROBLEM run5: one-compartment oral, first-order absorption\n"
        "$INPUT ID TIME AMT DV MDV\n"
        "$SUBROUTINES ADVAN2 TRANS2\n"
        "$PK\n"
        "  CL = THETA(1) * EXP(ETA(1))\n"
        "  V  = THETA(2) * EXP(ETA(2))\n"
        "  KA = THETA(3) * EXP(ETA(3))\n"
        "  S2 = V\n"
        "$ERROR\n"
        "  IPRED = F\n"
        "  Y = IPRED + SQRT(THETA(4)**2 + (THETA(5)*IPRED)**2) * EPS(1)\n"
        "$THETA (0, 3.8) (0, 21) (0, 1.1) (0, 0.05) (0, 0.12)\n"
        "$OMEGA 0.1 0.1 0.1\n"
        "$SIGMA 1 FIX\n"
        "$ESTIMATION METHOD=COND INTER\n".encode()
    )


if __name__ == "__main__":
    main()
