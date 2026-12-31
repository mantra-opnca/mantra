#!/usr/bin/env python3
"""Fixtures for the identifiability design screen (issue #61).

Writes the amount-readout one-compartment pair whose observable depends on the parameters only
through CL/V (the exact continuous null of the acceptance criteria), plus a request fixture per
operator. The oral model and events are reused from validation/design_sampling.
"""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = root / "validation/identifiability_design/fixtures"
out.mkdir(parents=True, exist_ok=True)


def fixed(pid):
    return {"op": "fixed", "id": pid}


model = {
    "schema_version": "mantra.model-package/v1alpha5",
    "scientific_model": {
        "id": "identifiability-amount-one-compartment",
        "parameters": [
            {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": 2.0, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.04]]}],
        "individual_parameters": [
            {
                "id": "CL_i",
                "unit": {"symbol": "L/h"},
                "expression": {
                    "op": "multiply",
                    "args": [fixed("CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}],
                },
            },
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
            {
                "id": "k10_i",
                "unit": {"symbol": "1/h"},
                "expression": {
                    "op": "divide",
                    "numerator": {"op": "individual", "id": "CL_i"},
                    "denominator": {"op": "individual", "id": "V_i"},
                },
            },
        ],
        "components": [
            {
                "kind": "matrix_exponential",
                "id": "PK",
                "compartments": ["Central"],
                "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "k10_i"}],
                "dose_compartment": "Central",
            }
        ],
        "endpoints": [
            {
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
            }
        ],
    },
    "data_bindings": [],
    "capability_requirements": ["pk.matrix_exponential", "route.iv_bolus", "iiv.lognormal"],
    "extensions": {},
}

records = []
row = 0
for subject in range(1, 9):
    records.append(
        {"subject": f"subject-{subject}", "time": 0.0, "order": 0, "source_row": row,
         "kind": "dose", "administration": "iv", "amount": 100.0}
    )
    row += 1
    for t in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        records.append(
            {"subject": f"subject-{subject}", "time": t, "order": None, "source_row": row,
             "kind": "observation", "value": 100.0 * 0.0 + 0.0}
        )
        row += 1
events = {
    "schema_version": "mantra.events/v1alpha5",
    "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "records": records,
}
(out / "amount_one_compartment.model.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())
(out / "amount_one_compartment.events.json").write_bytes((json.dumps(events, indent=2) + "\n").encode())
print("wrote", out)

REQUEST = "mantra.identifiability-request/v1alpha2"
ORAL = root / "validation/design_sampling/fixtures"


def request(operator, **extra):
    body = {"schema_version": REQUEST, "mode": "pre_fit_design", "operator": operator}
    body.update(extra)
    return body


def oral_events(times, name):
    """The design_sampling oral cohort with its observation times replaced (values are a
    placeholder: pre-fit mode never reads them)."""
    doc = json.loads((ORAL / "oral.events.json").read_text())
    doses = [r for r in doc["records"] if r["kind"] == "dose"]
    records, row = [], 0
    for dose in doses:
        records.append({**dose, "source_row": row})
        row += 1
        for t in times:
            records.append({"subject": dose["subject"], "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 1.0})
            row += 1
    doc["records"] = records
    (out / name).write_bytes((json.dumps(doc, indent=2) + "\n").encode())


oral_events([1.0, 2.0, 6.0, 12.0, 24.0], "oral_rich.events.json")
oral_events([18.0, 24.0, 36.0, 48.0], "oral_late.events.json")
oral_events([0.25, 0.5], "oral_early_two.events.json")
oral_events([2.0], "oral_single_time.events.json")

base = json.loads((ORAL / "oral.model.json").read_text())


def variant(name, edit):
    model = json.loads(json.dumps(base))
    edit(model["scientific_model"])
    (out / name).write_bytes((json.dumps(model, indent=2) + "\n").encode())


def special(sm):
    next(p for p in sm["parameters"] if p["id"] == "Ka")["value"] = 0.2  # Ka = CL / V


def proportional(sm):
    sm["parameters"] = [p for p in sm["parameters"] if p["id"] != "SIGMA_ADD"] + [
        {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}]
    sm["endpoints"][0]["likelihood"] = {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}


variant("oral_special_point.model.json", special)
variant("oral_proportional.model.json", proportional)

# Two-compartment oral model: a three-exponential curve whose absorption rate can trade places
# with the fast disposition rate (the oral flip-flop generalized beyond one compartment). The
# oracle derives the partner(s) in closed form from the curve's exponents and coefficients.
TWO_TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0]


def two_compartment_oral():
    def pid(i, v, u, d="positive"):
        return {"id": i, "value": v, "unit": {"symbol": u}, "domain": d, "role": "structural"}

    individual = [
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {
            "op": "multiply", "args": [fixed("CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
        {"id": "Q1_i", "unit": {"symbol": "L/h"}, "expression": fixed("Q1")},
        {"id": "V2_i", "unit": {"symbol": "L"}, "expression": fixed("V2")},
        {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": fixed("Ka")},
    ]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "identifiability-two-compartment-oral",
            "parameters": [
                pid("CL", 4.0, "L/h"), pid("V", 20.0, "L"), pid("Q1", 6.0, "L/h"),
                pid("V2", 30.0, "L"), pid("Ka", 1.2, "1/h"),
                {"id": "SIGMA_ADD", "value": 0.25, "unit": {"symbol": "mg/L"}, "domain": "nonnegative",
                 "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.04]]}],
            "individual_parameters": individual,
            "components": [{
                "kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "routes", "iv": {}, "extravascular": {
                    "kind": "depot", "depots": [{"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": None}]}},
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": [{"clearance": "Q1_i", "volume": "V2_i"}]}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.mammillary_n_compartment", "pk.depot_absorption", "iiv.lognormal",
                                   "route.iv"],
        "extensions": {},
    }


(out / "two_compartment_oral.model.json").write_bytes((json.dumps(two_compartment_oral(), indent=2) + "\n").encode())
doc = json.loads((ORAL / "oral.events.json").read_text())
doses = [r for r in doc["records"] if r["kind"] == "dose"][:12]
records, row = [], 0
for dose in doses:
    records.append({**dose, "source_row": row})
    row += 1
    for t in TWO_TIMES:
        records.append({"subject": dose["subject"], "time": t, "order": None, "source_row": row,
                        "kind": "observation", "value": 1.0})
        row += 1
doc["records"] = records
(out / "two_compartment_oral.events.json").write_bytes((json.dumps(doc, indent=2) + "\n").encode())

PROBE = {"starts": 48, "seed": 20261004, "chart_radius": 3.0, "discrepancy_tolerance": 0.01,
         "min_separation": 0.5, "cluster_radius": 0.1, "barrier_ratio": 5.0, "max_iterations": 300,
         "verification_points": 40}
# five chart coordinates and a partner 0.63 away in the log chart
PROBE_TWO = {"starts": 96, "seed": 20261004, "chart_radius": 2.5, "discrepancy_tolerance": 0.01,
             "min_separation": 0.3, "cluster_radius": 0.1, "barrier_ratio": 5.0, "max_iterations": 400,
             "verification_points": 40}
EXPECTED = {"kind": "eta_zero_expected_fim"}
requests = {
    "oral.eta_zero.request.json": request(EXPECTED),
    "amount_one_compartment.eta_zero.request.json": request(EXPECTED),
    "parent_metabolite.eta_zero.request.json": request(EXPECTED, censoring="treat_as_observed_design_approximation"),
    "oral.monte_carlo.request.json": request(
        {"kind": "monte_carlo_expected_fim", "samples": 60, "seed": 20261004, "interval_half_width_se": 2.0}),
    "oral.flip_flop_probe.request.json": request(EXPECTED, ambiguity_probe=PROBE),
    "oral.flip_flop_probe_lm.request.json": request(
        EXPECTED, ambiguity_probe={**PROBE, "inner_solver": "levenberg_marquardt"}),
    "two_compartment_oral.probe.request.json": request(EXPECTED, ambiguity_probe=PROBE_TWO),
    "two_compartment_oral.probe_lm.request.json": request(
        EXPECTED, ambiguity_probe={**PROBE_TWO, "inner_solver": "levenberg_marquardt"}),
    "amount_one_compartment.probe.request.json": request(EXPECTED, ambiguity_probe=PROBE),
    "oral.ensemble.request.json": request(EXPECTED, evaluation_points=[
        {"kind": "anchor"}, {"kind": "sobol_ensemble", "count": 8, "seed": 20261004, "chart_radius": 0.5}]),
    "amount_one_compartment.ensemble.request.json": request(EXPECTED, evaluation_points=[
        {"kind": "anchor"}, {"kind": "sobol_ensemble", "count": 8, "seed": 20261004, "chart_radius": 0.5}]),
    "parent_metabolite.post_fit.request.json": request(
        {"kind": "laplace_observed_hessian", "block": "full_theta"}, mode="post_fit",
        censoring="treat_as_observed_design_approximation",
        post_fit={"directional_probe": {"directions": 3, "steps": [-2.0, -1.0, 1.0, 2.0]}}),
}
for name, body in requests.items():
    (out / name).write_bytes((json.dumps(body, indent=2) + "\n").encode())
print("wrote fixtures and requests:", len(requests))
