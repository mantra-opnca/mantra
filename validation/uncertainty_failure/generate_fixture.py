#!/usr/bin/env python3
"""Write the model variants of the uncertainty-failure study (issue #106).

Every scenario but S4 is fitted to the 48-subject population of
`validation/geometric_uncertainty` (its events, unchanged), so the positive control and the
failures share one dataset. The generator only writes model packages; the events are read in
place.

- S0 `positive`: the well-characterized positive control, the geometric_uncertainty package.
- S1 `oral_bioavailability`: the same model with an absolute bioavailability `F` on the oral
  route. With oral doses only, scaling `F`, `CL` and `V` together leaves every concentration
  unchanged: `(log F, log CL, log V)` along `(1, 1, 1)` is an exact null direction.
- S2 `absent_ka_iiv`: the same model with an inter-individual variance on `Ka`, which the data
  were simulated without (truth variance zero).
- S3 `symmetric_flip_flop`: the one-compartment oral model written in a parameterization that
  is exactly symmetric under exchanging the absorption and elimination rates: `KA`, `KE` and the
  per-unit-dose amplitude `A = KA / V`, with `V_i = KA / A_i`, `CL_i = KE V_i`, and IIV on `A`
  only. On the diagonal `KA = KE` the gradient has no antisymmetric component (the objective is
  symmetric) and the antisymmetric direction carries no first-order information.
  `symmetric_flip_flop_tied` is the same model with one rate `K` for both; S3's full fit starts
  at its optimum, a stationary point of the full model.
"""

import copy
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "uncertainty_failure" / "fixtures"
SOURCE = ROOT / "validation" / "geometric_uncertainty" / "generate_fixture.py"

spec = importlib.util.spec_from_file_location("geometric_uncertainty_fixture", SOURCE)
geometric = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometric)


def lognormal(parameter, eta, symbol):
    return {
        "id": f"{parameter}_i",
        "unit": {"symbol": symbol},
        "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": parameter},
            {"op": "exp", "arg": {"op": "random_effect", "id": eta}},
        ]},
    }


def oral_bioavailability():
    model = geometric.package("uncertainty-failure-oral-bioavailability", geometric.INITIAL, geometric.OMEGA_INITIAL)
    scientific = model["scientific_model"]
    scientific["parameters"].append(
        {"id": "F", "value": 0.7, "unit": {"symbol": "1"}, "domain": {"bounded": {"lower": 0.0, "upper": 1.0}}, "role": "structural"}
    )
    scientific["individual_parameters"].append(
        {"id": "F_i", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "F"}}
    )
    scientific["components"] = [{
        "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
        "routes": {"extravascular": {
            "absorption_rate": "Ka_i",
            "dose_values": {"bioavailability": {"source": "individual", "id": "F_i"}},
        }},
    }]
    model["extensions"] = {"validation_role": "uncertainty_failure_exact_structural_null"}
    return model


def absent_ka_iiv():
    model = geometric.package("uncertainty-failure-absent-ka-iiv", geometric.INITIAL, geometric.OMEGA_INITIAL)
    scientific = model["scientific_model"]
    # One dense block (the executable subset has one subject-level block, and a declared
    # block-diagonal structure would give SIR fixed-zero cells it refuses): the Ka row starts
    # uncorrelated and every covariance is estimated.
    block = scientific["random_effects"][0]
    block["effects"].append("ETA_KA")
    block["covariance"] = [row + [0.0] for row in block["covariance"]] + [[0.0, 0.0, 0.05]]
    scientific["individual_parameters"] = [
        parameter if parameter["id"] != "Ka_i" else lognormal("Ka", "ETA_KA", "1/h")
        for parameter in scientific["individual_parameters"]
    ]
    model["extensions"] = {"validation_role": "uncertainty_failure_absent_variance"}
    return model


def symmetric_flip_flop():
    model = geometric.package("uncertainty-failure-symmetric-flip-flop", geometric.INITIAL, geometric.OMEGA_INITIAL)
    scientific = model["scientific_model"]
    # The geometric-mean rate of the truth's Ka = 1.0 and k = CL/V = 0.1125, on the diagonal.
    rate = (geometric.TRUTH["Ka"] * geometric.TRUTH["CL"] / geometric.TRUTH["V"]) ** 0.5
    amplitude = geometric.TRUTH["Ka"] / geometric.TRUTH["V"]
    scientific["parameters"] = [
        {"id": "KA", "value": rate, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
        {"id": "KE", "value": rate, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
        {"id": "A", "value": amplitude, "unit": {"symbol": "1/(L.h)"}, "domain": "positive", "role": "structural"},
        *[p for p in scientific["parameters"] if p["role"] == "residual"],
    ]
    scientific["random_effects"] = [{"id": "IIV", "effects": ["ETA_A"], "covariance": [[0.1]]}]
    scientific["individual_parameters"] = [
        lognormal("A", "ETA_A", "1/(L.h)"),
        {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KA"}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "divide",
            "numerator": {"op": "fixed", "id": "KA"}, "denominator": {"op": "individual", "id": "A_i"}}},
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "KE"}, {"op": "individual", "id": "V_i"}]}},
    ]
    model["extensions"] = {"validation_role": "uncertainty_failure_symmetric_stationary_point"}
    return model


def symmetric_flip_flop_tied():
    """S3's constrained model: one rate `K` for both absorption and elimination. Its optimum is a
    stationary point of the full symmetric model (the full model's gradient there has no
    antisymmetric component), which is where S3's full fit is started."""
    model = symmetric_flip_flop()
    model["scientific_model"]["id"] = "uncertainty-failure-symmetric-flip-flop-tied"
    scientific = model["scientific_model"]
    scientific["parameters"] = [p for p in scientific["parameters"] if p["id"] != "KE"]
    for parameter in scientific["parameters"]:
        if parameter["id"] == "KA":
            parameter["id"] = "K"
    scientific["individual_parameters"] = json.loads(
        json.dumps(scientific["individual_parameters"]).replace('"KA"', '"K"').replace('"KE"', '"K"')
    )
    model["extensions"] = {"validation_role": "uncertainty_failure_symmetric_stationary_point_start"}
    return model


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, model in (
        ("oral_bioavailability.model.json", oral_bioavailability()),
        ("absent_ka_iiv.model.json", absent_ka_iiv()),
        ("symmetric_flip_flop.model.json", symmetric_flip_flop()),
        ("symmetric_flip_flop_tied.model.json", symmetric_flip_flop_tied()),
    ):
        (FIXTURES / name).write_bytes((json.dumps(model, indent=2) + "\n").encode())
    print("wrote uncertainty-failure model fixtures")


if __name__ == "__main__":
    main()
