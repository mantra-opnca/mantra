#!/usr/bin/env python3
"""Generate the shared-truth population for issue #183 round 2's RQ-a equivalence study: does the
`iov_lumped` representation (one eta per occasion group, tied via "same" covariance replication)
recover the same clearance/variance-component structure as the occasion-level kappa/Pi
representation, from *one* simulated truth?

Design: one-compartment IV bolus, K = 3 occasion groups (one per dose, "every dose" trigger,
independent sharing — the same rule shape `iov_lumped`'s own test fixtures use), 50 subjects, 5
samples/occasion. `truth.model.json` declares the occasion-level (kappa/Pi) representation with a
single shared occasion-level variance (Pi is one 1x1 matrix applied independently to each
occasion instance, exactly analogous to `iov_lumped`'s own "same"-tied single shared variance
across occasion groups — the two representations encode the same generative assumption:
occasion-to-occasion clearance shifts are i.i.d. draws from one shared variance). Two initial
models are then fit against the *same* simulated population: `initial_occasion.model.json` (kappa/
Pi) via `mantra fit` (the occasion fitter), and `initial_iov_lumped.model.json` (`iov_lumped`, "same"-tied) via
the real `mantra fit --optimizer rtr` (reachable now that issue #183 round 2 wired masked-eta
sensitivities into the shared dispatch points `mantra fit` uses).
"""

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "iov_lumped_eta" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260917
SUBJECTS = 50
OCCASION_SPACING_H = 24.0
SAMPLE_OFFSETS_H = [1.0, 3.0, 6.0, 12.0, 20.0]
K = 3

TRUTH = {"CL": 5.0, "V": 50.0, "SIGMA_ADD": 0.3}
INITIAL = {"CL": 4.3, "V": 44.0, "SIGMA_ADD": 0.25}
OMEGA_V_TRUTH = 0.04
OMEGA_V_INITIAL = 0.03
OCCASION_VARIANCE_TRUTH = 0.05
OCCASION_VARIANCE_INITIAL = 0.035

DOSE_RULE = {
    "trigger": {"kind": "dose"},
    "sharing": {"mode": "independent"},
    "before_first_boundary": "own_occasion",
}


def parameters(values):
    return [
        {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
    ]


def endpoint_and_components():
    return (
        [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
        [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
    )


def diagonal(*variances):
    n = len(variances)
    return [[variances[i] if i == j else 0.0 for j in range(n)] for i in range(n)]


def occasion_package(identifier, values, omega_v, pi_cl):
    components, endpoints = endpoint_and_components()
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters(values),
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_V"], "covariance": [[omega_v]]},
                {
                    "id": "IOV",
                    "effects": ["KAPPA_CL"],
                    "covariance": [[pi_cl]],
                    "level": {"occasion": DOSE_RULE},
                },
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
            ],
            "components": components,
            "endpoints": endpoints,
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": "iov_lumped_eta_round2_rq_a_occasion_arm"},
    }


def iov_lumped_package(identifier, values, omega_v, omega_occ):
    components, endpoints = endpoint_and_components()
    group_etas = [f"ETA_CL_OCC{g}" for g in range(1, K + 1)]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": parameters(values),
            "random_effects": [{
                "id": "IIV",
                "effects": ["ETA_V", *group_etas],
                "covariance": diagonal(omega_v, *([omega_occ] * K)),
                "same": [{"source": [group_etas[0]], "replicas": [[eta] for eta in group_etas[1:]]}],
                # Each occasion eta in a group of its own, so none covaries with ETA_V (issue #506).
                "structure": {"kind": "block_diagonal", "blocks": [["ETA_V"], *([eta] for eta in group_etas)]},
            }],
            "iov_lumped": [{
                "id": "CL_IOV",
                "parameter": "CL_i",
                "rule": DOSE_RULE,
                "max_groups": K,
                "group_etas": group_etas,
            }],
            "individual_parameters": [
                {
                    "id": "CL_i",
                    "unit": {"symbol": "L/h"},
                    "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [{"op": "random_effect", "id": eta} for eta in group_etas]}},
                    ]},
                },
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
            ],
            "components": components,
            "endpoints": endpoints,
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": "iov_lumped_eta_round2_rq_a_lumped_arm"},
    }


def main():
    # Truth is generated via the `iov_lumped` representation, not the occasion-level one: `mantra
    # simulate --with-variability`'s stochastic path cannot reach an occasion-level model at all
    # (`simulate_population_stochastic` rejects `occasion_block.is_some()` outright — a
    # pre-existing limitation, not something round 2 introduced), whereas `iov_lumped` models
    # reach it transitively via `simulate_subject`'s own masked-eta dispatch, wired in round 2
    # Phase 1. Both arms are then fit against this one shared simulated population and compared
    # against the same known generative CL/V/omega_v/occasion-variance values.
    truth = iov_lumped_package("iov-lumped-rq-a-truth", TRUTH, OMEGA_V_TRUTH, OCCASION_VARIANCE_TRUTH)
    initial_occasion = occasion_package("iov-lumped-rq-a-initial-occasion", INITIAL, OMEGA_V_INITIAL, OCCASION_VARIANCE_INITIAL)
    initial_iov_lumped = iov_lumped_package("iov-lumped-rq-a-initial-lumped", INITIAL, OMEGA_V_INITIAL, OCCASION_VARIANCE_INITIAL)
    for name, value in (
        ("truth.model.json", truth),
        ("initial_occasion.model.json", initial_occasion),
        ("initial_iov_lumped.model.json", initial_iov_lumped),
    ):
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())

    records = []
    source_row = 0
    for index in range(1, SUBJECTS + 1):
        subject = f"iov-lumped-rq-a-{index:03d}"
        for occasion in range(K):
            dose_time = occasion * OCCASION_SPACING_H
            records.append({"subject": subject, "time": dose_time, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": 100.0})
            source_row += 1
            for offset in SAMPLE_OFFSETS_H:
                records.append({"subject": subject, "time": dose_time + offset, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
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
    print(f"wrote {SUBJECTS}-subject iov_lumped_eta RQ-a fixture (K={K})")


if __name__ == "__main__":
    main()
