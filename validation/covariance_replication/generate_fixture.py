#!/usr/bin/env python3
"""Generate the simulate-estimate population for the "same" covariance-replication worked
example (issues #98/#186): ETA_KA is declared `same` as ETA_CL (a shared, single fitted
between-subject variance for clearance and absorption rate), while ETA_V stays independent.

This is a genuinely identifiable use of "same": CL and Ka each drive a distinguishable part of
the concentration-time curve (terminal decline/AUC vs. the absorption phase), so tying their
*variance* is a real, testable claim, unlike summing several etas into one individual parameter
(which only identifies their sum, not the tie itself) -- the shape issue #183 will eventually need
once its own occasion-switching machinery lands.
"""

import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "covariance_replication" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260917
SUBJECTS = 60
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
INITIAL = {"CL": 3.6, "V": 18.0, "Ka": 1.0, "SIGMA_ADD": 0.045, "SIGMA_PROP": 0.09}
# effects order: ETA_CL, ETA_V, ETA_KA -- ETA_KA is a `same` replica of ETA_CL.
OMEGA_TRUTH = [[0.09, 0.0, 0.0], [0.0, 0.16, 0.0], [0.0, 0.0, 0.09]]
OMEGA_INITIAL = [[0.07, 0.0, 0.0], [0.0, 0.13, 0.0], [0.0, 0.0, 0.07]]


def package(identifier, values, omega, same):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": values["Ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{
                "id": "IIV",
                "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                "covariance": omega,
                **({"same": same} if same else {}),
            }],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": "covariance_replication_same_worked_example"},
    }


SAME = [{"source": ["ETA_CL"], "replicas": [["ETA_KA"]]}]


def main():
    truth = package("covariance-replication-truth", TRUTH, OMEGA_TRUTH, SAME)
    initial = package("covariance-replication-initial", INITIAL, OMEGA_INITIAL, SAME)
    # Same structural/dosing design and Omega shape, but *without* `same` -- ETA_KA is an
    # ordinary independent effect. Fit from the identical initial values so the only difference
    # between the two fits is whether the tie is declared, isolating exactly what "same" buys.
    initial_untied = package("covariance-replication-initial-untied", INITIAL, OMEGA_INITIAL, None)
    for name, value in (
        ("truth.model.json", truth),
        ("initial.model.json", initial),
        ("initial_untied.model.json", initial_untied),
    ):
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())

    records = []
    source_row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"covrep-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": source_row, "kind": "dose", "administration": "extravascular", "amount": 100.0})
        source_row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
    template = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    template_path = FIXTURES / "template.events.json"
    simulation_path = FIXTURES / "simulation.json"
    template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    subprocess.run([
        "cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", "simulate",
        str(FIXTURES / "truth.model.json"), str(template_path), "--replicates", "1",
        "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
    ], cwd=ROOT, check=True)
    simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    (FIXTURES / "population.events.json").write_bytes((json.dumps({**template, "records": records}, indent=2) + "\n").encode())
    template_path.unlink()
    simulation_path.unlink()
    print(f"wrote {SUBJECTS}-subject covariance-replication fixture")


if __name__ == "__main__":
    main()
