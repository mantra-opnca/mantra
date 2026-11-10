#!/usr/bin/env python3
"""Fixtures for holding one interior covariance cell (issue #209).

A 60-subject oral one-compartment population with three correlated random effects (ETA_CL, ETA_V,
ETA_KA): the truth has `Cov(CL, V) = 0.03` and every other cell zero. The study holds one cell of the
three-effect Omega while the variances stay free, which no whole-block, diagonal-sub-block, `same` or
block-diagonal declaration can say. It reuses `generate_fixture.py`'s package builder and event
template (one model shape for the whole study) and writes its own population, simulated by
`mantra simulate` from the three-effect truth.

    python3 validation/parameter_holding/generate_cell_fixture.py .
"""

import copy
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.argv = [sys.argv[0], str(ROOT)]
sys.path.insert(0, str(HERE))
import generate_fixture as base  # noqa: E402

FIXTURES = HERE / "fixtures"
SEED = 20261110
OMEGA_TRUTH = [[0.09, 0.03, 0.0], [0.03, 0.16, 0.0], [0.0, 0.0, 0.25]]
# The start: variances perturbed, the held cell at the truth's value.
OMEGA_INITIAL = [[0.07, 0.03, 0.0], [0.03, 0.13, 0.0], [0.0, 0.0, 0.20]]


def three_effect(identifier, values, omega, order=(0, 1, 2)):
    """`full_package` with `ETA_KA` on `Ka`, the effects in `order` (a permutation of the
    declaration order, which moves which factor entry a held cell solves for)."""
    package = base.full_package(identifier, values, omega)
    model = package["scientific_model"]
    names = ["ETA_CL", "ETA_V", "ETA_KA"]
    block = model["random_effects"][0]
    block["effects"] = [names[i] for i in order]
    block["covariance"] = [[omega[a][b] for b in order] for a in order]
    model["individual_parameters"][2] = {
        "id": "Ka_i",
        "unit": {"symbol": "1/h"},
        "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]},
    }
    package["extensions"]["validation_role"] = "parameter_holding_interior_cell"
    return package


def request(*cells):
    return {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "covariance_cell", "block": "IIV", "effects": list(cell)} for cell in cells],
    }


def correlation_request(*cells):
    """The held-correlation request (issue #325): each cell a pair whose second effect is the
    block's first (the chart's one global form)."""
    return {
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "correlation_cell", "block": "IIV", "effects": list(cell)} for cell in cells],
    }


def write(name, value):
    (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())


def main():
    truth = three_effect("interior-cell-truth", base.TRUTH, OMEGA_TRUTH)
    initial = three_effect("interior-cell-initial", base.INITIAL, OMEGA_INITIAL)
    permuted = three_effect("interior-cell-initial-permuted", base.INITIAL, OMEGA_INITIAL, order=(2, 1, 0))
    write("cell_truth.model.json", truth)
    write("cell_initial.model.json", initial)
    write("cell_initial_permuted.model.json", permuted)
    write("held-cell-cl-v-request.json", request(["ETA_CL", "ETA_V"]))
    write("held-cell-ka-cl-request.json", request(["ETA_KA", "ETA_CL"]))
    write("held-correlation-cl-v-request.json", correlation_request(["ETA_CL", "ETA_V"]))

    template = base.events_template()
    template_path = FIXTURES / "cell_template.events.json"
    simulation_path = FIXTURES / "cell_simulation.json"
    template_path.write_bytes((json.dumps(template, indent=2) + "\n").encode())
    subprocess.run([
        "cargo", "run", "-q", "--release", "-p", "mantra-cli", "--", "simulate",
        str(FIXTURES / "cell_truth.model.json"), str(template_path), "--replicates", "1",
        "--seed", str(SEED), "--with-variability", "--output", str(simulation_path),
    ], cwd=ROOT, check=True)
    simulation = json.loads(simulation_path.read_text())
    observed = {(r["subject"], r["time"]): r["simulated_observation"] for r in simulation["records"]}
    records = copy.deepcopy(template["records"])
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    write("cell_population.events.json", {**template, "records": records})
    template_path.unlink()
    simulation_path.unlink()
    print("wrote the interior-cell fixture")


if __name__ == "__main__":
    main()
