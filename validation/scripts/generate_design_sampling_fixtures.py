#!/usr/bin/env python3
"""Fixtures for the sampling-design (observation-time) D-optimization slice (issue #45).

Two single-endpoint, additive-error models with IIV on CL only (the compiler requires one
subject-level random-effect block; the eta-zero FIM does not depend on its variance) with N identical subjects:

* `oral` (primary): first-order absorption, CL/V/Ka. Its D-optimal K=3 schedule is interior to
  (0, T_max), so the optimizer's ordered-simplex chart is exercised away from its boundary.
* `iv_bolus`: CL/V only. Closed-form FIM; D-optimality over K=2 is a *boundary supremum*
  (t_1 -> 0, t_2 -> V/CL), so it is used for fixed-schedule FIM checks and a boundary-behaviour
  test, not as the optimum comparator.

Template observation values are the noise-free closed-form predictions; the information object
never reads them (expected information is a design property), but keeping them consistent makes
the template a valid dataset.
"""
import json, math, pathlib, sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/design_sampling/fixtures"
OUT.mkdir(parents=True, exist_ok=True)

N_SUBJECTS = 24
DOSE = 100.0
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.25}
T_MAX = 24.0
OMEGA_CL = 0.04
BASELINE = {"oral": [2.0, 6.0, 12.0], "iv_bolus": [1.0, 6.0]}


def oral_pred(t):
    k = TRUTH["CL"] / TRUTH["V"]
    ka = TRUTH["Ka"]
    return DOSE * ka / (TRUTH["V"] * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def iv_pred(t):
    return DOSE / TRUTH["V"] * math.exp(-TRUTH["CL"] / TRUTH["V"] * t)


def model(kind):
    params = [
        {"id": "CL", "value": TRUTH["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": TRUTH["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
    ]
    comp = {"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i"}
    if kind == "oral":
        params.append({"id": "Ka", "value": TRUTH["Ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"})
        comp.update(administration="extravascular_first_order", absorption_rate="Ka_i")
    else:
        comp.update(administration="iv_bolus", absorption_rate=None)
    params.append({"id": "SIGMA_ADD", "value": TRUTH["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"})
    ind = [
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
    ]
    if kind == "oral":
        ind.append({"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}})
    caps = ["pk.one_compartment", "route." + ("extravascular_first_order" if kind == "oral" else "iv_bolus"), "iiv.lognormal"]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"design-sampling-{kind.replace('_', '-')}",
            "parameters": params,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA_CL]]}],
            "individual_parameters": ind,
            "components": [comp],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [], "capability_requirements": caps, "extensions": {},
    }


def events(kind):
    pred = oral_pred if kind == "oral" else iv_pred
    recs, row = [], 0
    for s in range(1, N_SUBJECTS + 1):
        sid = f"subject-{s}"
        dose = {"subject": sid, "time": 0.0, "order": 0, "source_row": row}
        dose.update(kind="dose", administration="extravascular" if kind == "oral" else "iv", amount=DOSE)
        recs.append(dose); row += 1
        for t in BASELINE[kind]:
            recs.append({"subject": sid, "time": t, "order": None, "source_row": row,
                         "kind": "observation", "value": round(pred(t), 6)}); row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": recs}


for kind in ("oral", "iv_bolus"):
    (OUT / f"{kind}.model.json").write_bytes((json.dumps(model(kind), indent=2) + "\n").encode())
    (OUT / f"{kind}.events.json").write_bytes((json.dumps(events(kind), indent=2) + "\n").encode())
print("wrote fixtures to", OUT)
