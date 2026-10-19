#!/usr/bin/env python3
"""Generate the simulate-and-fit worked example for time-invariant declared covariates
(issue #60, Stage 1).

A 60-subject population simulated from `truth.model.json`: a one-compartment IV model whose
`CL_i` is scaled by a declared `WT` covariate via the standard allometric form
`CL_i = CL_pop * (WT / 70)^theta_alloc * exp(eta_CL)`, `theta_alloc = 0.75`. Each subject's `WT`
(lognormal around 70 kg, genuine spread) is drawn once, declared in the event document
(`covariates`), and supplied as exactly one `covariate_value` record per subject -- never a
per-row column read.

Two fits from the same simulated data, both from the same perturbed starting point:

- `initial_covariate.model.json`: `CL_i` reads `covariate("WT")`, exactly like the truth model.
- `initial_naive.model.json`: an *independently reduced* model -- the covariate term dropped from
  `CL_i` entirely (`CL_i = CL_pop * exp(eta_CL)`), the same "holding a structural quantity and
  removing it from the grammar are the same operation when it has no distribution" logic
  `validation/parameter_holding/README.md` uses, applied here to a covariate term instead of a
  held parameter.

The covariate model should recover `theta_alloc` and leave the fitted `omega(ETA_CL)` close to its
generative-truth value; the naive model, having nowhere to put the weight-driven part of each
subject's true clearance, should absorb it into `omega(ETA_CL)` instead -- inflated relative to
truth -- and/or bias `CL_pop`. Both are the primary evidence (parameter recovery), not merely a
round trip.
"""

import json
import math
import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "covariates" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)

SEED = 20260923
SUBJECTS = 60
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
REFERENCE_WEIGHT = 70.0
TRUTH = {
    "CL": 4.0,
    "V": 20.0,
    "THETA_ALLO": 0.75,
    "SIGMA_ADD": 0.05,
    "SIGMA_PROP": 0.1,
}
# Perturbed starting point shared by both fits, so a difference in the fitted result is
# attributable only to whether the covariate term is present -- never a different start.
INITIAL = {
    "CL": 3.4,
    "V": 17.5,
    "THETA_ALLO": 0.5,
    "SIGMA_ADD": 0.045,
    "SIGMA_PROP": 0.09,
}
OMEGA_TRUTH = [[0.09]]
OMEGA_INITIAL = [[0.06]]

WT_DECLARATION = {
    "id": "WT",
    "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
    "missingness": {"policy": "forbidden"},
}


def covariate_package(identifier, values, omega):
    """`CL_i` reads `covariate("WT")`: `CL_pop * (WT/70)^theta_alloc * exp(eta_CL)`. Used for
    both `truth.model.json` and `initial_covariate.model.json` (different `values`/`omega`)."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "THETA_ALLO", "value": values["THETA_ALLO"], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": [
                {
                    "id": "CL_i",
                    "unit": {"symbol": "L/h"},
                    "expression": {
                        "op": "multiply",
                        "args": [
                            {"op": "fixed", "id": "CL"},
                            {
                                "op": "pow",
                                "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"}, "denominator": {"op": "constant", "value": REFERENCE_WEIGHT}},
                                "exponent": {"op": "fixed", "id": "THETA_ALLO"},
                            },
                            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                        ],
                    },
                },
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal", "covariate.time_invariant"],
        "extensions": {},
    }


def naive_package(identifier, values, omega):
    """The independently-reduced oracle/control: `CL_i` drops the covariate term entirely
    (`CL_pop * exp(eta_CL)`), never reads `WT`, and has no `THETA_ALLO` parameter at all -- the
    same operation as never having declared the covariate term, not merely a different starting
    point."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {"validation_role": "covariates_naive_reduced_control"},
    }


def events_template(weights):
    records = []
    source_row = 0
    for index, weight in enumerate(weights, start=1):
        subject = f"cov-{index:03d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": source_row, "kind": "dose", "administration": "iv", "amount": 100.0})
        source_row += 1
        for time in TIMES:
            records.append({"subject": subject, "time": time, "order": None, "source_row": source_row, "kind": "observation", "value": 1.0})
            source_row += 1
        records.append({"subject": subject, "time": 0.0, "order": None, "source_row": source_row, "kind": "covariate_value", "covariate": "WT", "value": round(weight, 3)})
        source_row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [WT_DECLARATION],
        "records": records,
    }


def main():
    rng = random.Random(SEED)
    # Lognormal weights around 70 kg, genuine between-subject spread (SD ~ +-30% on the natural
    # scale) -- not a degenerate near-constant covariate, since the whole point is to give the
    # naive model's IIV something real to (wrongly) absorb.
    weights = [REFERENCE_WEIGHT * math.exp(rng.gauss(0.0, 0.28)) for _ in range(SUBJECTS)]

    truth = covariate_package("covariates-truth", TRUTH, OMEGA_TRUTH)
    initial_covariate = covariate_package("covariates-initial-covariate", INITIAL, OMEGA_INITIAL)
    initial_naive = naive_package("covariates-initial-naive", INITIAL, OMEGA_INITIAL)

    for name, value in (
        ("truth.model.json", truth),
        ("initial_covariate.model.json", initial_covariate),
        ("initial_naive.model.json", initial_naive),
    ):
        (FIXTURES / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())

    template = events_template(weights)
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
    records = template["records"]
    for record in records:
        if record["kind"] == "observation":
            record["value"] = max(1e-6, observed[(record["subject"], record["time"])])
    (FIXTURES / "population.events.json").write_bytes((json.dumps({**template, "records": records}, indent=2) + "\n").encode())
    template_path.unlink()
    simulation_path.unlink()
    print(f"wrote {SUBJECTS}-subject covariates fixture (mean WT {sum(weights) / len(weights):.1f} kg)")


if __name__ == "__main__":
    main()
