#!/usr/bin/env python3
"""Fixtures for the design information operators (issue #49).

* `oral_<error>`: first-order absorption one-compartment model, exponential IIV on CL, V and Ka with a
  correlated CL/V block, under combined, proportional and log-normal residual error. The first-order
  (FO) law's covariance depends on the fixed effects through the latent Jacobian and, except for the
  log-normal case, through the residual variance of the mean: the `full` and `block_diagonal` FO
  variants differ.
* `lmm`: a linear mixed model `y = (A + eta_A) + (B + eta_B) t + eps` written as a one-state
  `generic_ode` (`x' = B_i`, `x(0) = A_i`). Its marginal law is exactly Gaussian and exactly the FO
  law, so the FO information is the exact Fisher information, `full` equals `block_diagonal`, and
  the Laplace marginal is exact.

Template observation values are the noise-free typical predictions; information never reads them.
"""
import json, math, pathlib, sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_information/fixtures"
OUT.mkdir(parents=True, exist_ok=True)

DOSE = 100.0
ORAL = {"CL": 4.0, "V": 20.0, "Ka": 1.2}
ORAL_OMEGA = [[0.09, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.25]]
ORAL_ERRORS = {
    "combined": ({"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
                 {"SIGMA_ADD": 0.1, "SIGMA_PROP": 0.15}),
    "proportional": ({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}, {"SIGMA_PROP": 0.2}),
    "lognormal": ({"kind": "log_normal", "sigma_log": "SIGMA_LOG"}, {"SIGMA_LOG": 0.2}),
}
ORAL_SCHEDULES = {"subject-1": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0], "subject-2": [1.0, 6.0], "subject-3": [0.25, 3.0, 24.0]}
LMM = {"A": 10.0, "B": 0.5, "SIGMA_ADD": 0.3}
LMM_OMEGA = [[1.0, 0.05], [0.05, 0.04]]
LMM_SCHEDULES = {"subject-1": [0.5, 2.0, 4.0, 8.0], "subject-2": [1.0, 10.0]}


def unit(s):
    return {"symbol": s}


def exp_eta(fixed, eta):
    return {"op": "multiply", "args": [{"op": "fixed", "id": fixed},
                                       {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}


def oral_model(error):
    likelihood, sigmas = ORAL_ERRORS[error]
    params = [{"id": k, "value": v, "unit": unit(u), "domain": "positive", "role": "structural"}
              for (k, v), u in zip(ORAL.items(), ["L/h", "L", "1/h"])]
    params += [{"id": k, "value": v, "unit": unit("1" if k != "SIGMA_ADD" else "mg/L"),
                "domain": "nonnegative", "role": "residual"} for k, v in sigmas.items()]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"design-information-oral-{error}",
            "parameters": params,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": ORAL_OMEGA}],
            "individual_parameters": [
                {"id": "CL_i", "unit": unit("L/h"), "expression": exp_eta("CL", "ETA_CL")},
                {"id": "V_i", "unit": unit("L"), "expression": exp_eta("V", "ETA_V")},
                {"id": "Ka_i", "unit": unit("1/h"), "expression": exp_eta("Ka", "ETA_KA")},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
                            "administration": "extravascular_first_order", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": likelihood}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {},
    }


def oral_pred(t):
    k = ORAL["CL"] / ORAL["V"]
    ka = ORAL["Ka"]
    return DOSE * ka / (ORAL["V"] * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def oral_events():
    recs, row = [], 0
    for sid, times in ORAL_SCHEDULES.items():
        recs.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                     "administration": "extravascular", "amount": DOSE}); row += 1
        for t in times:
            recs.append({"subject": sid, "time": t, "order": None, "source_row": row,
                         "kind": "observation", "value": round(oral_pred(t), 6)}); row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": recs}


def lmm_model():
    add = lambda f, e: {"op": "add", "args": [{"op": "fixed", "id": f}, {"op": "random_effect", "id": e}]}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "design-information-lmm",
            "parameters": [
                {"id": "A", "value": LMM["A"], "unit": unit("mg"), "domain": "real", "role": "structural"},
                {"id": "B", "value": LMM["B"], "unit": unit("mg/h"), "domain": "real", "role": "structural"},
                {"id": "SIGMA_ADD", "value": LMM["SIGMA_ADD"], "unit": unit("mg"), "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_A", "ETA_B"], "covariance": LMM_OMEGA}],
            "individual_parameters": [
                {"id": "A_i", "unit": unit("mg"), "expression": add("A", "ETA_A")},
                {"id": "B_i", "unit": unit("mg/h"), "expression": add("B", "ETA_B")},
            ],
            "components": [{"kind": "generic_ode", "id": "LINE", "compartments": ["X"],
                            "derivatives": [{"op": "individual", "id": "B_i"}],
                            "dosing": {"mode": "direct", "dose_compartment": "X"},
                            "initial_state": {"X": {"source": "individual", "id": "A_i"}}}],
            "endpoints": [{"id": "DV", "component": "LINE", "prediction": {"compartment": {"id": "X"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


def lmm_events():
    recs, row = [], 0
    for sid, times in LMM_SCHEDULES.items():
        for t in times:
            recs.append({"subject": sid, "time": t, "order": None, "source_row": row,
                         "kind": "observation", "value": LMM["A"] + LMM["B"] * t}); row += 1
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": recs}


def write(name, doc):
    (OUT / name).write_bytes((json.dumps(doc, indent=2) + "\n").encode())


for error in ORAL_ERRORS:
    write(f"oral_{error}.model.json", oral_model(error))
write("oral.events.json", oral_events())
write("lmm.model.json", lmm_model())
write("lmm.events.json", lmm_events())
print("wrote fixtures to", OUT)
