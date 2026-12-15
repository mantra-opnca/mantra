#!/usr/bin/env python3
"""Generate the adequately powered population used by geometric-uncertainty validation."""

import json
import pathlib
import subprocess
import sys
import tempfile


ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "geometric_uncertainty" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260908
SUBJECTS = 48
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.5, 25.0, 30.0, 48.0, 72.0]
TRUTH = {"CL": 1.8, "V": 16.0, "Ka": 1.0, "SIGMA_ADD": 0.04, "SIGMA_PROP": 0.08}
INITIAL = {"CL": 1.85, "V": 16.2, "Ka": 1.02, "SIGMA_ADD": 0.042, "SIGMA_PROP": 0.082}
OMEGA_TRUTH = [[0.09, 0.018], [0.018, 0.04]]
OMEGA_INITIAL = [[0.09, 0.01], [0.01, 0.04]]


def package(identifier, values, omega, mixed=False):
    cl_id = "LOG_CL" if mixed else "CL"
    cl_value = __import__("math").log(values["CL"]) if mixed else values["CL"]
    cl_expression = (
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "fixed", "id": "LOG_CL"},
            {"op": "random_effect", "id": "ETA_CL"},
        ]}}
        if mixed
        else {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
        ]}
    )
    v_expression = {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
        ],
    }
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": cl_id, "value": cl_value, "unit": {"symbol": "1" if mixed else "L/h"}, "domain": "real" if mixed else "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": values["Ka"], "unit": {"symbol": "1/h"}, "domain": {"bounded": {"lower": 0.05, "upper": 3.0}} if mixed else "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_expression},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_expression},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": "geometric_uncertainty_well_characterized_population"},
    }


def main():
    truth = package("geometric-uncertainty-truth", TRUTH, OMEGA_TRUTH)
    positive = package("geometric-uncertainty-positive-initial", INITIAL, OMEGA_INITIAL)
    mixed = package("geometric-uncertainty-mixed-initial", INITIAL, OMEGA_INITIAL, mixed=True)
    for name, value in (("truth.model.json", truth), ("positive_initial.model.json", positive), ("mixed_domain_initial.model.json", mixed)):
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())

    records = []
    source_row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"geometry-{index:03d}"
        for time in (0.0, 24.0):
            records.append({"subject": subject, "time": time, "order": 0, "source_row": source_row, "kind": "dose", "administration": "extravascular", "amount": 100.0})
            source_row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
    template = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    # The template and the simulation are scratch: they are written outside `fixtures/`, where a
    # study that reads the fixture directory while this one runs would find them.
    with tempfile.TemporaryDirectory() as scratch:
        template_path = pathlib.Path(scratch) / "template.events.json"
        simulation_path = pathlib.Path(scratch) / "simulation.json"
        template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
        subprocess.run([
            sys.executable, str(ROOT / "validation/scripts/release.py"), "run", "-p", "mantra-cli", "--bin", "mantra",
            "--", "simulate",
            str(FIXTURES / "truth.model.json"), str(template_path), "--replicates", "1",
            "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
        ], cwd=ROOT, check=True)
        simulation = json.loads(simulation_path.read_text())
    observed = {(record["subject"], record["time"]): record["simulated_observation"] for record in simulation["records"]}
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    (FIXTURES / "population.events.json").write_bytes((json.dumps({**template, "records": records}, indent=2) + "\n").encode())
    print(f"wrote {SUBJECTS}-subject geometric-uncertainty fixture")


if __name__ == "__main__":
    main()
