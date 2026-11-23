#!/usr/bin/env python3
"""Builds the two runnable neural-network example packages (issue #56) and their data.

Both are written through the authoring commands a user runs (`mantra model add-network`,
`mantra model set-expression`, ...), never by hand, and their observations are a seeded
`mantra simulate` of the package itself:

- `fixtures/neural_covariate.model.json`: oral one-compartment model whose clearance is
  `CL * network(EFF, [WT, AGE], EFFECT) * exp(ETA_CL)`, a 2 -> 4 tanh -> 1 positive network of
  two baseline covariates;
- `fixtures/neural_hybrid_ode.model.json`: the routed two-compartment `generic_ode` whose central
  balance gains `network(FLUX, [Central, RENAL], RATE)`, a 2 -> 3 tanh -> 1 term reading the
  central amount and a time-varying renal-function covariate, with intravenous and extravascular
  doses.

Run from the repository root with the debug binary built: `uv run python3
validation/scripts/neural_network_examples.py`. The output is deterministic.
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/debug/mantra"


def mantra(*args):
    done = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"mantra {' '.join(map(str, args))} failed:\n{done.stderr}")
    return done.stdout


def write(path, document):
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def events(records, covariates=(), series=()):
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }
    if covariates:
        document["covariates"] = list(covariates)
    if series:
        document["series"] = list(series)
    return document


def numeric(covariate, unit, lower, upper):
    return {
        "id": covariate,
        "value": {"type": "numeric", "unit": unit, "lower": lower, "upper": upper},
        "missingness": {"policy": "forbidden"},
    }


def simulated(model, design, seed):
    """`design` with every observation's value replaced by a seeded simulation of `model`."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "design.events.json"
        write(path, design)
        report = json.loads(mantra("simulate", model, path, "--seed", seed))
    values = {(r["subject"], r["source_row"]): r["simulated_observation"] for r in report["records"]}
    for record in design["records"]:
        if record["kind"] == "observation":
            record["value"] = round(values[(record["subject"], record["source_row"])], 6)
    return design


def covariate_design():
    records, row = [], 0
    for i in range(24):
        subject = f"s{i + 1:02d}"
        weight = round(50.0 + 45.0 * ((i * 37) % 24) / 23.0, 1)
        age = round(22.0 + 50.0 * ((i * 11) % 24) / 23.0, 1)
        for covariate, value in (("WT", weight), ("AGE", age)):
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": covariate, "value": value})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": 100.0})
        row += 1
        for time in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0):
            records.append({"subject": subject, "time": time, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return events(records, [numeric("WT", "kg", 30.0, 150.0), numeric("AGE", "a", 18.0, 90.0)])


def hybrid_design():
    records, row = [], 0
    for i in range(16):
        subject = f"s{i + 1:02d}"
        renal = 90.0 - 4.0 * i
        # Renal function falls by a third at 12 h: a step-forward series.
        for time, value in ((0.0, renal), (12.0, round(renal * 2.0 / 3.0, 1))):
            records.append({"subject": subject, "time": time, "order": 0, "source_row": row,
                            "kind": "series_event", "series": "RENAL", "value": value})
            row += 1
        for time, administration in ((0.0, "iv"), (12.0, "extravascular")):
            records.append({"subject": subject, "time": time, "order": 1, "source_row": row,
                            "kind": "dose", "administration": administration, "amount": 100.0})
            row += 1
        for time in (0.5, 2.0, 6.0, 11.0, 13.0, 16.0, 20.0, 24.0):
            records.append({"subject": subject, "time": time, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return events(records, series=[numeric("RENAL", "mL/min", 5.0, 150.0)])


def build_covariate(model):
    shutil.copy(ROOT / "fixtures/one_compartment_oral.model.json", model)
    mantra("model", "add-network", model, "EFF", "--input", "WT:kg:70:15", "--input", "AGE:a:45:15",
           "--hidden", "4:tanh", "--network-output", "EFFECT:1:positive", "--seed", 17)
    mantra("model", "set-expression", model, "CL_i",
           "--expression", "CL * network(EFF, [covariate(WT), covariate(AGE)], EFFECT) * exp(ETA_CL)")
    document = json.loads(model.read_text())
    document["scientific_model"]["id"] = "neural-covariate-oral-one-compartment"
    document["capability_requirements"] = [
        "pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal",
        "covariate.time_invariant", "model.neural_network"]
    write(model, document)


def build_hybrid(model):
    shutil.copy(ROOT / "fixtures/generic_ode_multi_route.model.json", model)
    mantra("model", "add-network", model, "FLUX", "--input", "A1:mg:20:40",
           "--input", "RENAL:mL/min:60:30", "--hidden", "3:tanh",
           "--network-output", "RATE:mg/h:identity:0:2", "--seed", 23)
    document = json.loads(model.read_text())
    derivatives = document["scientific_model"]["components"][0]["derivatives"]
    derivatives[1] = {"op": "add", "args": [derivatives[1], {
        "op": "network", "network": "FLUX",
        "inputs": [{"op": "state", "id": "Central"}, {"op": "covariate", "id": "RENAL"}],
        "output": "RATE"}]}
    document["scientific_model"]["covariates"] = [{"id": "RENAL", "imputation": "step_forward"}]
    document["scientific_model"]["id"] = "neural-hybrid-two-compartment-generic-ode"
    document["capability_requirements"] = [
        "pk.generic_ode", "route.iv_bolus", "route.extravascular", "iiv.lognormal",
        "covariate.time_varying", "model.neural_network"]
    write(model, document)


def main():
    if not BINARY.exists():
        sys.exit(f"{BINARY} is missing: run `cargo build -p mantra-cli` first")
    fixtures = ROOT / "fixtures"
    covariate = fixtures / "neural_covariate.model.json"
    build_covariate(covariate)
    write(fixtures / "neural_covariate.events.json", simulated(covariate, covariate_design(), 56))
    hybrid = fixtures / "neural_hybrid_ode.model.json"
    build_hybrid(hybrid)
    write(fixtures / "neural_hybrid_ode.events.json", simulated(hybrid, hybrid_design(), 103))
    assert all(math.isfinite(r.get("value", 0.0)) for r in
               json.loads((fixtures / "neural_hybrid_ode.events.json").read_text())["records"]
               if r["kind"] == "observation")


if __name__ == "__main__":
    main()
