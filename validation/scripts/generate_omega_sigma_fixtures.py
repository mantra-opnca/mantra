#!/usr/bin/env python3
"""Small worked fixtures for the omega/sigma expression leaves (issue #97).

`python3 validation/scripts/generate_omega_sigma_fixtures.py .` writes, under
validation/omega_sigma_leaves/fixtures/, model packages that use each leaf in each form and the two
cohorts (40 subjects) they are meant to be fitted to. The models sit at the generating truth's
*shape* but a start value off it, so `mantra fit` has something to do. The recovery study itself
(many seeds, controls) is `examples/omega_sigma_evidence`; these files are for reading and running.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation" / "omega_sigma_leaves" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
DOSE = 100.0


def cell(row, col, form):
    return {"op": "omega", "block": "IIV", "row": row, "col": col, "form": form}


def times(factor, node):
    return {"op": "multiply", "args": [{"op": "constant", "value": factor}, node]}


def package(model_id, parameters, omega, individual, likelihood):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": omega}],
            "individual_parameters": individual,
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "conc", "component": "PK", "prediction": "central_concentration",
                           "likelihood": likelihood}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


def param(pid, value, unit, domain, role):
    return {"id": pid, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def omega_model(name, correction):
    """K is the population MEAN of k = CL / V; `correction` is exp(-Var(eta_CL - eta_V) / 2)."""
    cl = [{"op": "fixed", "id": "K"}, {"op": "fixed", "id": "V"},
          {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]
    if correction is not None:
        cl.append({"op": "exp", "arg": times(-0.5, correction)})
    return package(
        name,
        [param("V", 16.0, "L", "positive", "structural"), param("K", 0.3, "1/h", "positive", "structural"),
         param("SIGMA_ADD", 0.1, "1", "nonnegative", "residual"),
         param("SIGMA_PROP", 0.2, "1", "nonnegative", "residual")],
        [[0.12, 0.0], [0.0, 0.10]],
        [{"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": cl}},
         {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
             {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}],
        {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
    )


def sigma_model(name, exponent):
    """V is the population MEAN volume under a lognormal residual; median volume is V exp(sigma^2 / 2)."""
    v = [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]
    if exponent is not None:
        v.append({"op": "exp", "arg": times(0.5, exponent)})
    return package(
        name,
        [param("CL", 5.6, "L/h", "positive", "structural"), param("V", 14.0, "L", "positive", "structural"),
         param("SIGMA_LN", 0.8, "1", "positive", "residual")],
        [[0.15, 0.0], [0.0, 0.15]],
        [{"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
         {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": v}}],
        {"kind": "log_normal", "sigma_log": "SIGMA_LN"},
    )


variance_form = {"op": "add", "args": [
    cell("ETA_CL", "ETA_CL", "variance"), cell("ETA_V", "ETA_V", "variance"),
    times(-2.0, cell("ETA_CL", "ETA_V", "variance"))]}
s_c, s_v, rho = cell("ETA_CL", "ETA_CL", "sd"), cell("ETA_V", "ETA_V", "sd"), cell("ETA_CL", "ETA_V", "sd")
sd_form = {"op": "add", "args": [
    {"op": "multiply", "args": [s_c, s_c]}, {"op": "multiply", "args": [s_v, s_v]},
    times(-2.0, {"op": "multiply", "args": [rho, s_c, s_v]})]}

models = {
    "omega_mean_scale_variance_form": omega_model("omega-mean-scale-variance-form", variance_form),
    "omega_mean_scale_sd_form": omega_model("omega-mean-scale-sd-form", sd_form),
    "omega_median_scale_naive": omega_model("omega-median-scale-naive", None),
    "sigma_mean_scale_variance_form": sigma_model(
        "sigma-mean-scale-variance-form", {"op": "sigma", "id": "SIGMA_LN", "form": "variance"}),
    "sigma_median_scale_naive": sigma_model("sigma-median-scale-naive", None),
}
for name, document in models.items():
    (OUT / f"{name}.model.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())


def events(subjects, draw):
    records = []
    for index in range(subjects):
        subject = f"S{index + 1:02d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        for row, (t, y) in enumerate(draw(), start=1):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": round(y, 6)})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


rng = random.Random(97)
omega = [[0.25, 0.04], [0.04, 0.16]]
l00 = math.sqrt(omega[0][0]); l10 = omega[1][0] / l00; l11 = math.sqrt(omega[1][1] - l10 ** 2)
half_var = 0.5 * (omega[0][0] + omega[1][1] - 2 * omega[0][1])


def omega_subject():
    z0, z1 = rng.gauss(0, 1), rng.gauss(0, 1)
    eta_c, eta_v = l00 * z0, l10 * z0 + l11 * z1
    v = 20.0 * math.exp(eta_v)
    k = 0.20 * math.exp(eta_c - eta_v - half_var)
    return [(t, max(DOSE / v * math.exp(-k * t) * (1 + 0.1 * rng.gauss(0, 1)) + 0.05 * rng.gauss(0, 1), 1e-6))
            for t in TIMES]


median_volume = 20.0 * math.exp(0.5 * 0.5 ** 2)


def sigma_subject():
    cl = 4.0 * math.exp(0.3 * rng.gauss(0, 1))
    v = median_volume * math.exp(0.3 * rng.gauss(0, 1))
    return [(t, DOSE / v * math.exp(-cl / v * t) * math.exp(0.5 * rng.gauss(0, 1))) for t in TIMES]


(OUT / "omega_mean_scale.events.json").write_bytes((json.dumps(events(40, omega_subject), indent=1) + "\n").encode())
(OUT / "sigma_mean_scale.events.json").write_bytes((json.dumps(events(40, sigma_subject), indent=1) + "\n").encode())
print(f"wrote {len(models)} models and 2 event cohorts to {OUT}")


# --- A covariate effect measured in units of the between-subject SD -------------------------------
# CL_i = CL exp(eta_CL) exp(B z sd(eta_CL)), z = (WT - 70) / 20. B is "SDs of clearance IIV per SD of
# weight". The naive model estimates b = B sd(eta_CL) in log-CL per z, which changes whenever the IIV
# does; only the leaf model can hold B itself fixed (or bound it, or report its standard error).
def covariate_model(name, effect):
    z = {"op": "divide", "numerator": {"op": "subtract", "left": {"op": "covariate", "id": "WT"},
                                       "right": {"op": "constant", "value": 70.0}},
         "denominator": {"op": "constant", "value": 20.0}}
    return package(
        name,
        [param("CL", 3.0, "L/h", "positive", "structural"), param("V", 16.0, "L", "positive", "structural"),
         param("B" if "leaf" in name else "b", 0.1, "1", "real", "structural"),
         param("SIGMA_ADD", 0.1, "1", "nonnegative", "residual"),
         param("SIGMA_PROP", 0.2, "1", "nonnegative", "residual")],
        [[0.15, 0.0], [0.0, 0.10]],
        [{"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
            {"op": "exp", "arg": effect(z)}]}},
         {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
             {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}],
        {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
    )


leaf = covariate_model("omega-standardized-effect-leaf", lambda z: {"op": "multiply", "args": [
    {"op": "fixed", "id": "B"}, cell("ETA_CL", "ETA_CL", "sd"), z]})
naive = covariate_model("omega-standardized-effect-naive", lambda z: {"op": "multiply", "args": [
    {"op": "fixed", "id": "b"}, z]})
(OUT / "omega_standardized_covariate_effect.model.json").write_bytes((json.dumps(leaf, indent=2) + "\n").encode())
(OUT / "omega_covariate_effect_naive.model.json").write_bytes((json.dumps(naive, indent=2) + "\n").encode())
import copy
at_half = copy.deepcopy(leaf)
for q in at_half["scientific_model"]["parameters"]:
    if q["id"] == "B":
        q["value"] = 0.6
(OUT / "omega_standardized_covariate_effect.B_at_0.6.model.json").write_bytes((json.dumps(at_half, indent=2) + "\n").encode())
(OUT / "omega_standardized_covariate_effect.held-request.json").write_bytes((json.dumps(
    {"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [{"kind": "parameter", "id": "B"}]},
    indent=2) + "\n").encode())

TRUE_B, SD_CL = 0.6, 0.5
recs = []
for index in range(80):
    subject = f"S{index + 1:02d}"
    wt = rng.gauss(70, 20)
    z = (wt - 70) / 20
    cl = 4.0 * math.exp(SD_CL * rng.gauss(0, 1) + TRUE_B * SD_CL * z)
    v = 20.0 * math.exp(0.3 * rng.gauss(0, 1))
    recs.append({"subject": subject, "time": 0.0, "order": None, "source_row": 0, "kind": "covariate_value",
                 "covariate": "WT", "value": round(max(wt, 30.0), 3)})
    recs.append({"subject": subject, "time": 0.0, "order": 0, "source_row": 1, "kind": "dose",
                 "administration": "iv", "amount": DOSE})
    for row, t in enumerate(TIMES, start=2):
        f = DOSE / v * math.exp(-cl / v * t)
        recs.append({"subject": subject, "time": t, "order": None, "source_row": row, "kind": "observation",
                     "value": round(max(f * (1 + 0.1 * rng.gauss(0, 1)) + 0.05 * rng.gauss(0, 1), 1e-6), 6)})
(OUT / "omega_covariate_effect.events.json").write_bytes((json.dumps({
    "schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
    "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                    "missingness": {"policy": "forbidden"}}], "records": recs}, indent=1) + "\n").encode())
print("wrote the standardized covariate-effect fixtures")
