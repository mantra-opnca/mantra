#!/usr/bin/env python3
"""Fixtures for the `FirstOrderGaussianContinuous` objective's evidence (issue #305).

Writes `validation/first_order_gaussian/fixtures/`:

* `oral_<kind>.model.json`: the one-compartment oral model with exponential IIV on CL, V and Ka
  (`validation/design_information/fixtures/oral_combined.model.json`'s structure), under each
  residual family the objective supports: additive, proportional, combined, power, SD-additive
  combined and log-normal;
* `oral_ill.model.json`: the combined-error model with an ill-conditioned Omega (CL/V correlation
  0.999 and a Ka variance 1e-6 of CL's);
* `oral.events.json`: eight subjects with 1 to 12 observations each (unequal sizes), observations
  simulated here from the closed-form oral concentration with log-normal noise (so every value is
  positive and the log-normal model reads the same data);
* `lmm.model.json` / `lmm.events.json`: the linear mixed model `y = (A + eta_A) + (B + eta_B) t`
  with additive error, ten subjects of 2 to 7 observations, simulated here;
* `oral_occasion_cl.model.json` / `oral_occasion_ka_v.model.json` with `oral_occasion.events.json`
  (issue #315): the oral model with an occasion at every dose (`independent` sharing), an
  occasion-level `KAPPA_CL` (combined error) or a correlated `[KAPPA_KA, KAPPA_V]` pair
  (proportional error); eight subjects of two or three doses 12 h apart, with drug carried over
  between occasions, observations simulated here by propagating depot and central amounts through
  each dosing interval at that occasion's parameters.

The simulation is deterministic (`numpy.random.default_rng(305)`) and shares nothing with mantra.
"""
import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
SOURCE = ROOT / "validation/design_information/fixtures"
FIX = ROOT / "validation/first_order_gaussian/fixtures"
FIX.mkdir(parents=True, exist_ok=True)

LIKELIHOODS = {
    "additive": ({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}, ["SIGMA_ADD"]),
    "proportional": ({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}, ["SIGMA_PROP"]),
    "combined": (
        {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        ["SIGMA_ADD", "SIGMA_PROP"],
    ),
    "power": (
        {"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"},
        ["SIGMA_PROP", "POWER"],
    ),
    "combined_sd": (
        {"kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        ["SIGMA_ADD", "SIGMA_PROP"],
    ),
    "lognormal": ({"kind": "log_normal", "sigma_log": "SIGMA_LOG"}, ["SIGMA_LOG"]),
}
RESIDUALS = {
    "SIGMA_ADD": (0.1, "mg/L", "nonnegative"),
    "SIGMA_PROP": (0.15, "1", "nonnegative"),
    "POWER": (1.2, "1", "real"),
    "SIGMA_LOG": (0.2, "1", "nonnegative"),
}
DOSE = 100.0
TIMES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 24.0]
SIZES = [1, 2, 3, 4, 5, 6, 8, 12]


def write(name, value):
    (FIX / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())


def oral_concentration(cl, v, ka, t):
    k = cl / v
    return DOSE * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def main():
    base = json.loads((SOURCE / "oral_combined.model.json").read_text())
    structural = [p for p in base["scientific_model"]["parameters"] if p["role"] != "residual"]
    for kind, (likelihood, names) in LIKELIHOODS.items():
        model = copy.deepcopy(base)
        model["scientific_model"]["id"] = f"first-order-gaussian-oral-{kind}"
        model["scientific_model"]["parameters"] = structural + [
            {"id": n, "value": RESIDUALS[n][0], "unit": {"symbol": RESIDUALS[n][1]},
             "domain": RESIDUALS[n][2], "role": "residual"}
            for n in names
        ]
        model["scientific_model"]["endpoints"][0]["likelihood"] = likelihood
        write(f"oral_{kind}.model.json", model)
    ill = json.loads((FIX / "oral_combined.model.json").read_text())
    ill["scientific_model"]["id"] = "first-order-gaussian-oral-ill-conditioned"
    v_cl, v_v = 0.09, 0.04
    c = 0.999 * np.sqrt(v_cl * v_v)
    ill["scientific_model"]["random_effects"][0]["covariance"] = [
        [v_cl, float(c), 0.0], [float(c), v_v, 0.0], [0.0, 0.0, v_cl * 1e-6]
    ]
    write("oral_ill.model.json", ill)

    rng = np.random.default_rng(305)
    omega = np.array(base["scientific_model"]["random_effects"][0]["covariance"])
    values = {p["id"]: p["value"] for p in structural}
    records, row = [], 0
    for s, size in enumerate(SIZES):
        subject = f"subject-{s + 1}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": DOSE})
        row += 1
        eta = rng.multivariate_normal(np.zeros(3), omega)
        cl, v, ka = (values[n] * np.exp(e) for n, e in zip(("CL", "V", "Ka"), eta))
        times = sorted(rng.choice(TIMES, size=size, replace=False).tolist())
        for t in times:
            f = oral_concentration(cl, v, ka, t)
            y = f * np.exp(0.15 * rng.standard_normal())
            records.append({"subject": subject, "time": float(t), "order": None,
                            "source_row": row, "kind": "observation", "value": round(float(y), 6)})
            row += 1
    events = json.loads((SOURCE / "oral.events.json").read_text())
    events["records"] = records
    write("oral.events.json", events)

    lmm = json.loads((SOURCE / "lmm.model.json").read_text())
    lmm["scientific_model"]["id"] = "first-order-gaussian-lmm"
    write("lmm.model.json", lmm)
    sm = lmm["scientific_model"]
    a, b = (p["value"] for p in sm["parameters"][:2])
    sigma = sm["parameters"][2]["value"]
    lmm_omega = np.array(sm["random_effects"][0]["covariance"])
    records, row = [], 0
    for s, size in enumerate([2, 3, 4, 5, 6, 7, 2, 3, 4, 5]):
        subject = f"subject-{s + 1}"
        eta = rng.multivariate_normal(np.zeros(2), lmm_omega)
        times = sorted(rng.choice([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0], size=size, replace=False).tolist())
        for t in times:
            y = (a + eta[0]) + (b + eta[1]) * t + sigma * rng.standard_normal()
            records.append({"subject": subject, "time": float(t), "order": None,
                            "source_row": row, "kind": "observation", "value": round(float(y), 6)})
            row += 1
    lmm_events = json.loads((SOURCE / "lmm.events.json").read_text())
    lmm_events["records"] = records
    write("lmm.events.json", lmm_events)

    occasion_fixtures(rng, base)


OCCASION_RULE = {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                              "before_first_boundary": "own_occasion"}}


def with_kappa(expression, kappa):
    """`exp(ETA)` of an individual expression with `kappa` added inside the exponential."""
    out = copy.deepcopy(expression)
    out["args"][1]["arg"] = {"op": "add", "args": [out["args"][1]["arg"], {"op": "random_effect", "id": kappa}]}
    return out


def occasion_fixtures(rng, base):
    """Issue #315: the oral model with an occasion-level block at every dose, and its data."""
    combined = json.loads((FIX / "oral_combined.model.json").read_text())
    proportional = json.loads((FIX / "oral_proportional.model.json").read_text())
    cases = {
        "oral_occasion_cl": (combined, ["KAPPA_CL"], [[0.09]]),
        "oral_occasion_ka_v": (proportional, ["KAPPA_KA", "KAPPA_V"], [[0.16, 0.02], [0.02, 0.04]]),
    }
    target = {"KAPPA_CL": "CL_i", "KAPPA_KA": "Ka_i", "KAPPA_V": "V_i"}
    for name, (source, kappas, pi) in cases.items():
        model = copy.deepcopy(source)
        sm = model["scientific_model"]
        sm["id"] = f"first-order-gaussian-{name.replace('_', '-')}"
        sm["random_effects"].append({"id": "IOV", "effects": kappas, "covariance": pi, "level": OCCASION_RULE})
        for kappa in kappas:
            individual = next(i for i in sm["individual_parameters"] if i["id"] == target[kappa])
            individual["expression"] = with_kappa(individual["expression"], kappa)
        write(f"{name}.model.json", model)

    omega = np.array(base["scientific_model"]["random_effects"][0]["covariance"])
    values = {p["id"]: p["value"] for p in base["scientific_model"]["parameters"] if p["role"] != "residual"}
    pi_cl, pi_ka_v = 0.09, np.array([[0.16, 0.02], [0.02, 0.04]])
    records, row = [], 0
    for s, doses in enumerate([2, 3, 2, 3, 3, 2, 3, 2]):
        subject = f"subject-{s + 1}"
        eta = rng.multivariate_normal(np.zeros(3), omega)
        depot, central = 0.0, 0.0
        for k in range(doses):
            start = 12.0 * k
            records.append({"subject": subject, "time": start, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "extravascular", "amount": DOSE})
            row += 1
            depot += DOSE
            kappa_cl = rng.normal(0.0, np.sqrt(pi_cl))
            kappa_ka, kappa_v = rng.multivariate_normal(np.zeros(2), pi_ka_v)
            cl = values["CL"] * np.exp(eta[0] + kappa_cl)
            v = values["V"] * np.exp(eta[1] + kappa_v)
            ka = values["Ka"] * np.exp(eta[2] + kappa_ka)
            k_el = cl / v
            times = sorted(rng.choice([0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 11.5], size=int(rng.integers(1, 4)),
                                      replace=False).tolist())
            for offset in times:
                c_t = (central * np.exp(-k_el * offset)
                       + depot * ka / (ka - k_el) * (np.exp(-k_el * offset) - np.exp(-ka * offset))) / v
                y = c_t * np.exp(0.15 * rng.standard_normal())
                records.append({"subject": subject, "time": start + offset, "order": None, "source_row": row,
                                "kind": "observation", "value": round(float(y), 6)})
                row += 1
            # Carried into the next occasion at this occasion's parameters.
            central = (central * np.exp(-k_el * 12.0)
                       + depot * ka / (ka - k_el) * (np.exp(-k_el * 12.0) - np.exp(-ka * 12.0)))
            depot = depot * np.exp(-ka * 12.0)
    events = json.loads((FIX / "oral.events.json").read_text())
    events["records"] = records
    write("oral_occasion.events.json", events)


if __name__ == "__main__":
    main()
