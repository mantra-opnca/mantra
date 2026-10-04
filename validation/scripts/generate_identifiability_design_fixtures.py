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
(out / "amount_one_compartment.model.json").write_text(json.dumps(model, indent=2) + "\n")
(out / "amount_one_compartment.events.json").write_text(json.dumps(events, indent=2) + "\n")
print("wrote", out)

REQUEST = "mantra.identifiability-request/v1alpha1"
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
    (out / name).write_text(json.dumps(doc, indent=2) + "\n")


oral_events([1.0, 2.0, 6.0, 12.0, 24.0], "oral_rich.events.json")
oral_events([18.0, 24.0, 36.0, 48.0], "oral_late.events.json")
oral_events([0.25, 0.5], "oral_early_two.events.json")
oral_events([2.0], "oral_single_time.events.json")

base = json.loads((ORAL / "oral.model.json").read_text())


def variant(name, edit):
    model = json.loads(json.dumps(base))
    edit(model["scientific_model"])
    (out / name).write_text(json.dumps(model, indent=2) + "\n")


def special(sm):
    next(p for p in sm["parameters"] if p["id"] == "Ka")["value"] = 0.2  # Ka = CL / V


def proportional(sm):
    sm["parameters"] = [p for p in sm["parameters"] if p["id"] != "SIGMA_ADD"] + [
        {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}]
    sm["endpoints"][0]["likelihood"] = {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}


variant("oral_special_point.model.json", special)
variant("oral_proportional.model.json", proportional)

PROBE = {"starts": 48, "seed": 20261004, "chart_radius": 3.0, "discrepancy_tolerance": 0.01,
         "min_separation": 0.5, "cluster_radius": 0.1, "barrier_ratio": 5.0, "max_iterations": 300,
         "verification_points": 40}
EXPECTED = {"kind": "eta_zero_expected_fim"}
requests = {
    "oral.eta_zero.request.json": request(EXPECTED),
    "amount_one_compartment.eta_zero.request.json": request(EXPECTED),
    "parent_metabolite.eta_zero.request.json": request(EXPECTED, censoring="treat_as_observed_design_approximation"),
    "oral.monte_carlo.request.json": request(
        {"kind": "monte_carlo_expected_fim", "samples": 60, "seed": 20261004, "interval_half_width_se": 2.0}),
    "oral.flip_flop_probe.request.json": request(EXPECTED, ambiguity_probe=PROBE),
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
    (out / name).write_text(json.dumps(body, indent=2) + "\n")
print("wrote fixtures and requests:", len(requests))
