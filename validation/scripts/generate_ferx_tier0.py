#!/usr/bin/env python3
"""Author the issue #23 Tier 0 analytic control in both formats (MANTRA and FeRx).

Model: y_ij = 1 + (MU + eta_i) * t_j + eps_ij, eta_i ~ N(0, OMEGA), eps_ij ~ N(0, SIGMA^2). A
one-state ODE dx/dt = MU + eta with a unit bolus into x gives x(t) = 1 + (MU+eta) t, so the
conditional density is exactly Gaussian in eta and the Laplace approximation is exact. The
closed-form values the runner checks both tools against are in `analytic.py`.

Usage: generate_ferx_tier0.py REPO_ROOT
"""
import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
case = root / "validation/ferx/cases/tier0_random_slope"
(case / "mantra").mkdir(parents=True, exist_ok=True)
(case / "ferx").mkdir(parents=True, exist_ok=True)

TIMES = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
N_SUBJECTS = 8
TRUTH = {"MU": 0.5, "OMEGA": 0.04, "SIGMA": 0.3}

rng = random.Random(23)
data = []
for i in range(1, N_SUBJECTS + 1):
    eta = rng.gauss(0.0, TRUTH["OMEGA"] ** 0.5)
    ys = [1.0 + (TRUTH["MU"] + eta) * t + rng.gauss(0.0, TRUTH["SIGMA"]) for t in TIMES]
    data.append((str(i), [round(y, 6) for y in ys]))

unit = {"symbol": "1"}
model = {
    "schema_version": "mantra.model-package/v1alpha5",
    "scientific_model": {
        "id": "ferx-tier0-random-slope",
        "parameters": [
            {"id": "MU", "value": TRUTH["MU"], "unit": unit, "domain": "real", "role": "structural"},
            {"id": "SIGMA_ADD", "value": TRUTH["SIGMA"], "unit": unit, "domain": "nonnegative", "role": "residual"},
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_B"], "covariance": [[TRUTH["OMEGA"]]]}],
        "individual_parameters": [
            {"id": "B_i", "unit": unit, "expression": {"op": "add", "args": [
                {"op": "fixed", "id": "MU"}, {"op": "random_effect", "id": "ETA_B"}]}}
        ],
        "components": [{
            "kind": "generic_ode", "id": "X", "compartments": ["X"],
            "derivatives": [{"op": "individual", "id": "B_i"}],
            "dosing": {"mode": "direct", "dose_compartment": "X"},
        }],
        "endpoints": [{"id": "DV", "component": "X", "prediction": {"compartment": {"id": "X"}},
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
    },
    "data_bindings": [],
    "capability_requirements": ["pk.generic_ode", "route.iv_bolus"],
    "extensions": {},
}
(case / "mantra/model.template.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())

records, row = [], 0
for sid, ys in data:
    records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                    "administration": "iv", "amount": 1.0})
    row += 1
    for t, y in zip(TIMES, ys):
        records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                        "kind": "observation", "value": y})
        row += 1
(case / "mantra/events.json").write_bytes(
    (json.dumps({"schema_version": "mantra.events/v1alpha5", "records": records}, indent=2) + "\n").encode())

with open(case / "ferx/data.csv", "w", newline="\n") as f:
    f.write("ID,TIME,DV,EVID,AMT,CMT,RATE,MDV\n")
    for sid, ys in data:
        f.write(f"{sid},0,.,1,1,1,0,1\n")
        for t, y in zip(TIMES, ys):
            f.write(f"{sid},{t},{y},0,.,1,0,0\n")

(case / "ferx/model.ferx").write_bytes(f"""# Tier 0 analytic control (issue #23): x(t) = 1 + (MU + ETA_B) t.
[parameters]
  theta MU({TRUTH['MU']}, -10.0, 10.0)
  omega ETA_B ~ {TRUTH['OMEGA']}
  sigma ADD_ERR ~ {TRUTH['SIGMA']} (sd)

[individual_parameters]
  B = MU + ETA_B

[structural_model]
  ode(obs_cmt=x, states=[x])

[odes]
  d/dt(x) = B

[error_model]
  DV ~ additive(ADD_ERR)

[fit_options]
  method     = laplace
  n_agq      = 1
  maxiter    = 1
  covariance = false
""".encode())

points = []
for pid, mu, om, sg, eta in [
    ("truth_eta0", 0.5, 0.04, 0.3, "zero"),
    ("truth_mode", 0.5, 0.04, 0.3, "mode"),
    ("shifted_mode", 0.8, 0.09, 0.2, "mode"),
    ("wide_mode", 0.2, 0.25, 0.5, "mode"),
]:
    points.append({
        "id": pid, "eta": eta,
        "mantra": {"parameters": {"MU": mu, "SIGMA_ADD": sg}, "covariance": [[om]]},
        "ferx": {"theta": [mu], "omega": [[om]], "sigma": [sg], "eta": eta, "agq_nodes": [3, 5, 9]},
        "analytic": {"mu": mu, "omega": om, "sigma": sg},
    })
(case / "points.json").write_bytes((json.dumps(points, indent=2) + "\n").encode())
(case / "data.json").write_bytes((json.dumps({"times": TIMES, "subjects": data, "truth": TRUTH}, indent=2) + "\n").encode())
print(f"wrote {case}")

mapping = {
    "case": "tier0_random_slope",
    "tier": 0,
    "upstream": {"repo": "FeRx-NLME/ferx-core", "commit": "4a9510fedd1b99a809cd037e2af4b9020a58a778",
                 "source": "authored independently in both formats (no upstream model/data copied)"},
    "mantra_artifacts": {"model_template": "mantra/model.template.json", "events": "mantra/events.json"},
    "ferx_artifacts": {"model": "ferx/model.ferx", "data": "ferx/data.csv"},
    "parameters": [
        {"name": "MU", "natural_scale": "identity", "unit": "1", "mantra": "MU", "ferx": {"theta": 0}},
        {"name": "SIGMA_ADD", "form": "sd", "mantra": "SIGMA_ADD", "ferx": {"sigma": 0}},
    ],
    "omega": {"form": "variance", "random_effect_order": ["ETA_B"], "structure": "diagonal",
              "ferx_omega_order": ["ETA_B"]},
    "residual_error": "additive_normal, SD parameterised in both tools",
    "record_mapping": {"observation": "observation / EVID=0 MDV=0", "dose": "iv bolus 1.0 into X at t=0 / EVID=1 CMT=1",
                       "missing": "none in this case", "censored": "none", "excluded": "none", "aggregate": "none"},
    "event_semantics": "single bolus at t=0, no lag/ADDL/SS/reset/occasions",
    "covariates": "none",
    "ode": "generic_ode (MANTRA diffsol default) / FeRx ode(); dx/dt is constant in time so any solver is exact",
    "objective": {
        "objective_id": "laplace_exact_hessian_n1",
        "normalization": {
            "mantra": "full negative log joint density, all 2*pi constants included",
            "ferx": "individual_nll drops (n_obs + q)/2*log(2*pi) per subject and the Laplace total drops "
                    "-q/2*log(2*pi) as well: ferx_total + sum_i n_obs_i/2*log(2*pi) == Laplace objective",
        },
    },
    "constructs": {"exact": ["structure", "omega", "sigma", "events", "objective"], "transformed": [],
                   "unsupported": [], "rejected": []},
}
(case / "mapping.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
