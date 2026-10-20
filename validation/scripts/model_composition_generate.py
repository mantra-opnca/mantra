#!/usr/bin/env python3
"""Fixtures and data for `validation/model_composition/` (issue #34).

The models are written here directly, never by `mantra compose`: they are the oracles the
composition evidence compares the flattener against. The data are drawn from the models' closed
forms with numpy, sharing nothing with the engine.

The compositions pin their children's semantic hashes, read with `target/release/mantra
inspect-model`, so build the CLI first.

Usage: python3 validation/scripts/model_composition_generate.py ROOT
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

SEED = 34

# The disconnected pair: an oral PK system observed as the central amount, and a biomarker that
# builds up from zero toward `KIN / KOUT` whatever the drug does.
PK_TRUTH = {"KA": 1.2, "KE": 0.15, "SIGMA_PK_PROP": 0.1}
BIO_TRUTH = {"KIN": 2.0, "KOUT": 0.25, "SIGMA_BIO_ADD": 0.2}
PK_OMEGA = [[0.09, 0.02], [0.02, 0.04]]  # ETA_KA, ETA_KE
BIO_OMEGA = [[0.05, -0.01], [-0.01, 0.06]]  # ETA_KIN, ETA_KOUT
SUBJECTS = 40
DOSE = 100.0
PK_TIMES = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
BIO_TIMES = [2.0, 6.0, 12.0, 24.0, 36.0, 48.0]


def parameter(pid: str, value: float, unit: str, role: str = "structural") -> dict:
    return {"id": pid, "value": value, "unit": {"symbol": unit}, "domain": "positive", "role": role}


def fixed(pid: str) -> dict:
    return {"op": "fixed", "id": pid}


def individual(pid: str) -> dict:
    return {"op": "individual", "id": pid}


def state(sid: str) -> dict:
    return {"op": "state", "id": sid}


def lognormal(pid: str, unit: str, eta: str) -> dict:
    return {
        "id": f"{pid}_i",
        "unit": {"symbol": unit},
        "expression": {
            "op": "multiply",
            "args": [fixed(pid), {"op": "exp", "arg": {"op": "random_effect", "id": eta}}],
        },
    }


def times(*args: dict) -> dict:
    return {"op": "multiply", "args": list(args)}


def pk_derivatives() -> list[dict]:
    return [
        {"op": "negate", "arg": times(individual("KA_i"), state("Depot"))},
        {
            "op": "subtract",
            "left": times(individual("KA_i"), state("Depot")),
            "right": times(individual("KE_i"), state("Central")),
        },
    ]


def bio_derivative() -> dict:
    return {
        "op": "subtract",
        "left": individual("KIN_i"),
        "right": times(individual("KOUT_i"), state("Biomarker")),
    }


PK_PARAMETERS = [
    parameter("KA", PK_TRUTH["KA"], "1/h"),
    parameter("KE", PK_TRUTH["KE"], "1/h"),
    parameter("SIGMA_PK_PROP", PK_TRUTH["SIGMA_PK_PROP"], "1", "residual"),
]
BIO_PARAMETERS = [
    parameter("KIN", BIO_TRUTH["KIN"], "U/h"),
    parameter("KOUT", BIO_TRUTH["KOUT"], "1/h"),
    parameter("SIGMA_BIO_ADD", BIO_TRUTH["SIGMA_BIO_ADD"], "U", "residual"),
]
PK_INDIVIDUAL = [lognormal("KA", "1/h", "ETA_KA"), lognormal("KE", "1/h", "ETA_KE")]
BIO_INDIVIDUAL = [lognormal("KIN", "U/h", "ETA_KIN"), lognormal("KOUT", "1/h", "ETA_KOUT")]
PK_ENDPOINT = {
    "id": "PK_AMOUNT",
    "component": "ODE",
    "prediction": {"compartment": {"id": "Central"}},
    "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PK_PROP"},
}
BIO_ENDPOINT = {
    "id": "BIOMARKER",
    "component": "ODE",
    "prediction": {"compartment": {"id": "Biomarker"}},
    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_BIO_ADD"},
}
PK_DOSING = {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}


def package(model_id: str, parameters, effects, covariance, individuals, compartments,
            derivatives, dosing, endpoints, structure=None) -> dict:
    block = {"id": "IIV", "effects": effects, "covariance": covariance}
    if structure is not None:
        block["structure"] = {"kind": "block_diagonal", "blocks": structure}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters,
            "random_effects": [block],
            "individual_parameters": individuals,
            "components": [
                {
                    "kind": "generic_ode",
                    "id": "ODE",
                    "compartments": compartments,
                    "derivatives": derivatives,
                    "dosing": dosing,
                }
            ],
            "endpoints": endpoints,
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {},
    }


def block_diagonal(*blocks: list[list[float]]) -> list[list[float]]:
    n = sum(len(b) for b in blocks)
    out = [[0.0] * n for _ in range(n)]
    offset = 0
    for b in blocks:
        for i, row in enumerate(b):
            for j, value in enumerate(row):
                out[offset + i][offset + j] = value
        offset += len(b)
    return out


def models() -> dict[str, dict]:
    pk = package(
        "pk-oral-amount", PK_PARAMETERS, ["ETA_KA", "ETA_KE"], PK_OMEGA, PK_INDIVIDUAL,
        ["Depot", "Central"], pk_derivatives(), PK_DOSING, [PK_ENDPOINT],
    )
    # A biomarker on its own has no dose route of interest; its doses never reach it, so its data
    # carry none.
    bio = package(
        "biomarker-buildup", BIO_PARAMETERS, ["ETA_KIN", "ETA_KOUT"], BIO_OMEGA, BIO_INDIVIDUAL,
        ["Biomarker"], [bio_derivative()],
        {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Biomarker"}},
        [BIO_ENDPOINT],
    )
    pair = package(
        "disconnected-pk-biomarker", PK_PARAMETERS + BIO_PARAMETERS,
        ["ETA_KA", "ETA_KE", "ETA_KIN", "ETA_KOUT"], block_diagonal(PK_OMEGA, BIO_OMEGA),
        PK_INDIVIDUAL + BIO_INDIVIDUAL, ["Depot", "Central", "Biomarker"],
        pk_derivatives() + [bio_derivative()], PK_DOSING, [PK_ENDPOINT, BIO_ENDPOINT],
        structure=[["ETA_KA", "ETA_KE"], ["ETA_KIN", "ETA_KOUT"]],
    )
    return {
        "pk_oral_amount.model.json": pk,
        "biomarker_buildup.model.json": bio,
        "disconnected_pk_biomarker.model.json": pair,
    }


def pk_amount(t: float, ka: float, ke: float) -> float:
    return DOSE * ka / (ka - ke) * (math.exp(-ke * t) - math.exp(-ka * t))


def biomarker(t: float, kin: float, kout: float) -> float:
    return kin / kout * (1.0 - math.exp(-kout * t))


def data() -> dict[str, dict]:
    rng = np.random.default_rng(SEED)
    pair, pk_only, bio_only = [], [], []
    for s in range(SUBJECTS):
        subject = f"S{s + 1:02d}"
        eta_ka, eta_ke = rng.multivariate_normal([0.0, 0.0], PK_OMEGA)
        eta_kin, eta_kout = rng.multivariate_normal([0.0, 0.0], BIO_OMEGA)
        ka, ke = PK_TRUTH["KA"] * math.exp(eta_ka), PK_TRUTH["KE"] * math.exp(eta_ke)
        kin, kout = BIO_TRUTH["KIN"] * math.exp(eta_kin), BIO_TRUTH["KOUT"] * math.exp(eta_kout)
        dose = {"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                "administration": "extravascular", "amount": DOSE}
        pk_records = [dict(dose)]
        for t in PK_TIMES:
            prediction = pk_amount(t, ka, ke)
            value = prediction * (1.0 + PK_TRUTH["SIGMA_PK_PROP"] * rng.standard_normal())
            pk_records.append({"subject": subject, "time": t, "order": None,
                               "kind": "observation", "endpoint": "PK_AMOUNT", "value": value})
        bio_records = []
        for t in BIO_TIMES:
            prediction = biomarker(t, kin, kout)
            value = prediction + BIO_TRUTH["SIGMA_BIO_ADD"] * rng.standard_normal()
            bio_records.append({"subject": subject, "time": t, "order": None,
                                "kind": "observation", "endpoint": "BIOMARKER", "value": value})
        merged = sorted(pk_records + bio_records, key=lambda r: (r["time"], r["kind"] != "dose"))
        pair.extend(merged)
        pk_only.extend(pk_records)
        bio_only.extend(bio_records)

    def document(records):
        rows = []
        for row, record in enumerate(records):
            rows.append({**record, "source_row": row})
        return {
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": rows,
        }

    return {
        "disconnected_pk_biomarker.events.json": document(pair),
        "pk_oral_amount.events.json": document(pk_only),
        "biomarker_buildup.events.json": document(bio_only),
    }


# --- Linked PK/PD: an analytical PK child feeding a PD child through a port ----------------------

PKPD_TRUTH = {"CL": 4.0, "V": 30.0, "KA": 1.1, "SIGMA_CONC": 0.1,
              "KE0": 0.35, "E0": 5.0, "EMAX": 40.0, "EC50": 1.2, "SIGMA_EFFECT": 1.5,
              "KIN": 12.0, "KOUT": 0.4, "IMAX": 0.8, "IC50": 0.9, "SIGMA_RESP": 1.0}
PKPD_PK_OMEGA = [[0.09, 0.03], [0.03, 0.06]]  # ETA_CL, ETA_V
PKPD_PD_OMEGA = [[0.08]]  # ETA_EC50 / ETA_IC50
PKPD_SUBJECTS = 30
PKPD_DOSE = 200.0
PKPD_PK_TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
PKPD_PD_TIMES = [1.0, 3.0, 6.0, 10.0, 16.0, 24.0, 36.0]


def ratio(n, d):
    return {"op": "divide", "numerator": n, "denominator": d}


def plus(*args):
    return {"op": "add", "args": list(args)}


def minus(a, b):
    return {"op": "subtract", "left": a, "right": b}


def covariate(cid):
    return {"op": "covariate", "id": cid}


def parameters(names, units, prefix=""):
    out = []
    for name in names:
        role = "residual" if name.startswith("SIGMA") else "structural"
        out.append(parameter(prefix + name, PKPD_TRUTH[name], units[name], role))
    return out


PKPD_UNITS = {"CL": "L/h", "V": "L", "KA": "1/h", "SIGMA_CONC": "1", "KE0": "1/h", "E0": "1",
              "EMAX": "1", "EC50": "mg/L", "SIGMA_EFFECT": "1", "KIN": "1/h", "KOUT": "1/h",
              "IMAX": "1", "IC50": "mg/L", "SIGMA_RESP": "1"}


def pkpd_pk_child() -> dict:
    """An analytical one-compartment oral PK model observed as a concentration, with the
    concentration declared as an output port another model may read."""
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "pk-oral",
            "parameters": parameters(["CL", "V", "KA", "SIGMA_CONC"], PKPD_UNITS),
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": PKPD_PK_OMEGA}],
            "individual_parameters": [lognormal("CL", "L/h", "ETA_CL"),
                                      lognormal("V", "L", "ETA_V"),
                                      {"id": "KA_i", "unit": {"symbol": "1/h"},
                                       "expression": fixed("KA")}],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "extravascular_first_order",
                            "clearance": "CL_i", "volume": "V_i", "absorption_rate": "KA_i"}],
            "endpoints": [{"id": "CONC", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "proportional_normal",
                                          "sigma_prop": "SIGMA_CONC"}}],
            "interface": {"outputs": [{"id": "CP", "unit": {"symbol": "mg/L"},
                                       "expression": ratio(state("central"), individual("V_i"))}]},
        },
        "data_bindings": [], "capability_requirements": ["pk.one_compartment_linear"],
        "extensions": {},
    }


def pd_package(model_id, names, eta, compartments, derivatives, initial_state, outputs, endpoint,
               individuals) -> dict:
    component = {"kind": "generic_ode", "id": "PD", "compartments": compartments,
                 "derivatives": derivatives,
                 "dosing": {"mode": "routes", "iv": {"compartment": compartments[0]}}}
    if initial_state:
        component["initial_state"] = initial_state
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters(names, PKPD_UNITS),
            "random_effects": [{"id": "IIV", "effects": [eta], "covariance": PKPD_PD_OMEGA}],
            "individual_parameters": individuals,
            "components": [component],
            "endpoints": [endpoint],
            "interface": {"inputs": [{"id": "CP_IN", "covariate": "CP",
                                      "unit": {"symbol": "mg/L"}}],
                          "outputs": outputs},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def emax_of(concentration, ec50):
    return plus(fixed("E0"), ratio(times(fixed("EMAX"), concentration), plus(ec50, concentration)))


def pd_effect_child() -> dict:
    """An effect-compartment Emax model: its input is a plasma concentration, read as the covariate
    CP when standalone (observed concentrations) and replaced by a link when composed."""
    ce = state("Ce")
    effect = emax_of(ce, individual("EC50_i"))
    return pd_package(
        "pd-effect-emax", ["KE0", "E0", "EMAX", "EC50", "SIGMA_EFFECT"], "ETA_EC50", ["Ce"],
        [times(fixed("KE0"), minus(covariate("CP"), ce))], None,
        [{"id": "EFFECT", "unit": {"symbol": "1"}, "expression": effect}],
        {"id": "EFFECT", "component": "PD", "prediction": {"output": {"id": "EFFECT"}},
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_EFFECT"}},
        [lognormal("EC50", "mg/L", "ETA_EC50")],
    )


def pd_irm_child() -> dict:
    """An indirect response with inhibited production, baseline at steady state."""
    r = state("R")
    inhibition = minus({"op": "constant", "value": 1.0},
                       ratio(times(fixed("IMAX"), covariate("CP")),
                             plus(individual("IC50_i"), covariate("CP"))))
    return pd_package(
        "pd-irm", ["KIN", "KOUT", "IMAX", "IC50", "SIGMA_RESP"], "ETA_IC50", ["R"],
        [minus(times(fixed("KIN"), inhibition), times(fixed("KOUT"), r))],
        {"R": {"source": "individual", "id": "R0_i"}},
        [{"id": "RESPONSE", "unit": {"symbol": "1"}, "expression": r}],
        {"id": "RESP", "component": "PD", "prediction": {"compartment": {"id": "R"}},
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_RESP"}},
        [lognormal("IC50", "mg/L", "ETA_IC50"),
         {"id": "R0_i", "unit": {"symbol": "1"}, "expression": ratio(fixed("KIN"), fixed("KOUT"))}],
    )


def monolith(model_id, pd_names, pd_eta, pd_states, pd_derivatives, pd_outputs, pd_endpoint,
             pd_individuals, initial_state=None) -> dict:
    """The PK and the PD written together by hand as one generic_ode, with the ids a flattening
    gives them (`pk.`, `pd.`): the oracle for the flattener, never produced by it."""
    q = lambda prefix, name: f"{prefix}.{name}"  # noqa: E731
    pk_individuals = [
        {"id": "pk.CL_i", "unit": {"symbol": "L/h"}, "expression": times(
            fixed("pk.CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "pk.ETA_CL"}})},
        {"id": "pk.V_i", "unit": {"symbol": "L"}, "expression": times(
            fixed("pk.V"), {"op": "exp", "arg": {"op": "random_effect", "id": "pk.ETA_V"}})},
        {"id": "pk.KA_i", "unit": {"symbol": "1/h"}, "expression": fixed("pk.KA")},
    ]
    depot, central = state("pk.depot"), state("pk.central")
    absorbed = times(individual("pk.KA_i"), depot)
    pk_derivatives = [
        minus(absorbed, times(ratio(individual("pk.CL_i"), individual("pk.V_i")), central)),
        {"op": "negate", "arg": absorbed},
    ]
    cp = ratio(central, individual("pk.V_i"))
    component = {"kind": "generic_ode", "id": model_id,
                 "compartments": ["pk.central", "pk.depot"] + pd_states,
                 "derivatives": pk_derivatives + pd_derivatives(cp),
                 "dosing": {"mode": "routes", "extravascular": {
                     "kind": "direct", "compartment": "pk.depot",
                     "shapes": {"instantaneous": True, "finite": False}}}}
    if initial_state:
        component["initial_state"] = initial_state
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters(["CL", "V", "KA", "SIGMA_CONC"], PKPD_UNITS, "pk.")
            + parameters(pd_names, PKPD_UNITS, "pd."),
            "random_effects": [{"id": "IIV", "effects": ["pk.ETA_CL", "pk.ETA_V", pd_eta],
                                "covariance": block_diagonal(PKPD_PK_OMEGA, PKPD_PD_OMEGA),
                                "structure": {"kind": "block_diagonal", "blocks": [
                                    ["pk.ETA_CL", "pk.ETA_V"], [pd_eta]]}}],
            "individual_parameters": pk_individuals + pd_individuals,
            "components": [component],
            "endpoints": [
                {"id": "pk.CONC", "component": model_id,
                 "prediction": {"output": {"id": "pk.CP"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "pk.SIGMA_CONC"}},
                pd_endpoint(model_id)],
            "interface": {"outputs": [{"id": "pk.CP", "unit": {"symbol": "mg/L"}, "expression": cp}]
                          + pd_outputs(cp)},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def pkpd_effect_monolith() -> dict:
    ce = state("pd.Ce")
    return monolith(
        "pkpd-effect-emax", ["KE0", "E0", "EMAX", "EC50", "SIGMA_EFFECT"], "pd.ETA_EC50", ["pd.Ce"],
        lambda cp: [times(fixed("pd.KE0"), minus(cp, ce))],
        lambda cp: [{"id": "pd.EFFECT", "unit": {"symbol": "1"},
                     "expression": plus(fixed("pd.E0"), ratio(times(fixed("pd.EMAX"), ce),
                                                              plus(individual("pd.EC50_i"), ce)))}],
        lambda mid: {"id": "pd.EFFECT", "component": mid,
                     "prediction": {"output": {"id": "pd.EFFECT"}},
                     "likelihood": {"kind": "additive_normal", "sigma_add": "pd.SIGMA_EFFECT"}},
        [{"id": "pd.EC50_i", "unit": {"symbol": "mg/L"}, "expression": times(
            fixed("pd.EC50"), {"op": "exp", "arg": {"op": "random_effect", "id": "pd.ETA_EC50"}})}],
    )


def pkpd_irm_monolith() -> dict:
    r = state("pd.R")
    return monolith(
        "pkpd-irm", ["KIN", "KOUT", "IMAX", "IC50", "SIGMA_RESP"], "pd.ETA_IC50", ["pd.R"],
        lambda cp: [minus(times(fixed("pd.KIN"), minus(
            {"op": "constant", "value": 1.0},
            ratio(times(fixed("pd.IMAX"), cp), plus(individual("pd.IC50_i"), cp)))),
            times(fixed("pd.KOUT"), r))],
        lambda cp: [{"id": "pd.RESPONSE", "unit": {"symbol": "1"}, "expression": r}],
        lambda mid: {"id": "pd.RESP", "component": mid,
                     "prediction": {"compartment": {"id": "pd.R"}},
                     "likelihood": {"kind": "additive_normal", "sigma_add": "pd.SIGMA_RESP"}},
        [{"id": "pd.IC50_i", "unit": {"symbol": "mg/L"}, "expression": times(
            fixed("pd.IC50"), {"op": "exp", "arg": {"op": "random_effect", "id": "pd.ETA_IC50"}})},
         {"id": "pd.R0_i", "unit": {"symbol": "1"},
          "expression": ratio(fixed("pd.KIN"), fixed("pd.KOUT"))}],
        initial_state={"pd.R": {"source": "individual", "id": "pd.R0_i"}},
    )


def pkpd_data(kind: str) -> dict:
    """Independent of the engine: scipy integrates the same system from the truth."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(SEED + (1 if kind == "effect" else 2))
    t = PKPD_TRUTH
    records = []
    endpoint = "EFFECT" if kind == "effect" else "RESP"
    for s in range(PKPD_SUBJECTS):
        subject = f"S{s + 1:02d}"
        eta_cl, eta_v = rng.multivariate_normal([0.0, 0.0], PKPD_PK_OMEGA)
        eta_pd = rng.normal(0.0, math.sqrt(PKPD_PD_OMEGA[0][0]))
        cl, v, ka = t["CL"] * math.exp(eta_cl), t["V"] * math.exp(eta_v), t["KA"]
        potency = (t["EC50"] if kind == "effect" else t["IC50"]) * math.exp(eta_pd)

        def rhs(_, y):
            depot, central, pd = y
            cp = central / v
            if kind == "effect":
                dpd = t["KE0"] * (cp - pd)
            else:
                dpd = t["KIN"] * (1 - t["IMAX"] * cp / (potency + cp)) - t["KOUT"] * pd
            return [-ka * depot, ka * depot - cl / v * central, dpd]

        start = 0.0 if kind == "effect" else t["KIN"] / t["KOUT"]
        times_all = sorted(set(PKPD_PK_TIMES + PKPD_PD_TIMES))
        solution = solve_ivp(rhs, (0.0, max(times_all)), [PKPD_DOSE, 0.0, start],
                             t_eval=times_all, rtol=1e-10, atol=1e-12, method="LSODA")
        at = dict(zip(times_all, solution.y.T))
        records.append({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                        "administration": "extravascular", "amount": PKPD_DOSE})
        for time in times_all:
            depot, central, pd = at[time]
            if time in PKPD_PK_TIMES:
                cp = central / v
                records.append({"subject": subject, "time": time, "order": None,
                                "kind": "observation", "endpoint": "CONC",
                                "value": cp * (1 + t["SIGMA_CONC"] * rng.standard_normal())})
            if time in PKPD_PD_TIMES:
                if kind == "effect":
                    mean = t["E0"] + t["EMAX"] * pd / (potency + pd)
                    sigma = t["SIGMA_EFFECT"]
                else:
                    mean, sigma = pd, t["SIGMA_RESP"]
                records.append({"subject": subject, "time": time, "order": None,
                                "kind": "observation", "endpoint": endpoint,
                                "value": mean + sigma * rng.standard_normal()})
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


# --- Feedback, chains and processing (stage S5) ---------------------------------------------------

S5_TRUTH = {"KENZ": 0.05, "EMAX_E": 2.0, "EC50_E": 2.0, "SIGMA_ENZ": 0.05,
            "KIN_M": 0.2, "KOUT_M": 0.1, "SIGMA_MARKER": 0.5,
            "KM": 0.3, "EMAX_T": 10.0, "AUC50": 40.0, "SIGMA_TOX": 0.5}
S5_UNITS = {"KENZ": "1/h", "EMAX_E": "1", "EC50_E": "mg/L", "SIGMA_ENZ": "1", "KIN_M": "1/h",
            "KOUT_M": "1/h", "SIGMA_MARKER": "1", "KM": "1/h", "EMAX_T": "1", "AUC50": "mg.h/L",
            "SIGMA_TOX": "1"}
PKPD_TRUTH.update(S5_TRUTH)
PKPD_UNITS.update(S5_UNITS)
CONSTANT_ONE = {"op": "constant", "value": 1.0}


def generic_child(model_id, names, eta, states, derivatives, inputs, outputs, endpoint,
                  individuals, initial_state=None) -> dict:
    component = {"kind": "generic_ode", "id": "PD", "compartments": states,
                 "derivatives": derivatives,
                 "dosing": {"mode": "routes", "iv": {"compartment": states[0]}}}
    if initial_state:
        component["initial_state"] = initial_state
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id, "parameters": parameters(names, PKPD_UNITS),
            "random_effects": [{"id": "IIV", "effects": [eta], "covariance": PKPD_PD_OMEGA}],
            "individual_parameters": individuals, "components": [component],
            "endpoints": [endpoint], "interface": {"inputs": inputs, "outputs": outputs},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def input_port(pid, cid, unit):
    return {"id": pid, "covariate": cid, "unit": {"symbol": unit}}


def additive(eid, prediction, sigma):
    return {"id": eid, "component": "PD", "prediction": prediction,
            "likelihood": {"kind": "additive_normal", "sigma_add": sigma}}


def pk_autoinduction_child() -> dict:
    """The analytical oral PK with clearance proportional to an enzyme level it reads as the
    covariate ENZ: standalone, a measured enzyme; composed, the enzyme child's state."""
    child = pkpd_pk_child()
    model = child["scientific_model"]
    model["id"] = "pk-autoinduction"
    model["individual_parameters"][0]["expression"] = times(
        model["individual_parameters"][0]["expression"], covariate("ENZ"))
    model["interface"]["inputs"] = [input_port("ENZ_IN", "ENZ", "1")]
    return child


def enzyme_child() -> dict:
    """Enzyme turnover induced by the plasma concentration (input CP), starting at one."""
    e = state("E")
    induction = plus(CONSTANT_ONE, ratio(times(fixed("EMAX_E"), covariate("CP")),
                                         plus(individual("EC50_E_i"), covariate("CP"))))
    return generic_child(
        "enzyme-turnover", ["KENZ", "EMAX_E", "EC50_E", "SIGMA_ENZ"], "ETA_EC50_E", ["E"],
        [minus(times(fixed("KENZ"), induction), times(fixed("KENZ"), e))],
        [input_port("CP_IN", "CP", "mg/L")],
        [{"id": "ENZYME", "unit": {"symbol": "1"}, "expression": e}],
        additive("ENZ", {"compartment": {"id": "E"}}, "SIGMA_ENZ"),
        [lognormal("EC50_E", "mg/L", "ETA_EC50_E")],
        initial_state={"E": {"source": "literal", "value": 1.0}},
    )


def effect_with_ce_child() -> dict:
    """The effect-compartment Emax child, also exposing its biophase concentration."""
    child = pd_effect_child()
    child["scientific_model"]["id"] = "pd-effect-biophase"
    child["scientific_model"]["interface"]["outputs"].append(
        {"id": "CE", "unit": {"symbol": "mg/L"}, "expression": state("Ce")})
    return child


def marker_child() -> dict:
    """A downstream marker produced in proportion to an upstream response (input RIN)."""
    m = state("M")
    return generic_child(
        "marker", ["KIN_M", "KOUT_M", "SIGMA_MARKER"], "ETA_KOUT_M", ["M"],
        [minus(times(fixed("KIN_M"), covariate("RIN")), times(individual("KOUT_M_i"), m))],
        [input_port("R_IN", "RIN", "1")],
        [{"id": "MARKER", "unit": {"symbol": "1"}, "expression": m}],
        additive("MARKER", {"compartment": {"id": "M"}}, "SIGMA_MARKER"),
        [lognormal("KOUT_M", "1/h", "ETA_KOUT_M")],
    )


def exposure_child() -> dict:
    """A response driven by cumulative exposure (input AUC), relaxing toward Emax AUC/(AUC50+AUC)."""
    y = state("Y")
    drive = ratio(times(fixed("EMAX_T"), covariate("AUC")), plus(individual("AUC50_i"), covariate("AUC")))
    return generic_child(
        "cumulative-exposure", ["KM", "EMAX_T", "AUC50", "SIGMA_TOX"], "ETA_AUC50", ["Y"],
        [times(fixed("KM"), minus(drive, y))],
        [input_port("AUC_IN", "AUC", "mg.h/L")],
        [{"id": "TOX", "unit": {"symbol": "1"}, "expression": y}],
        additive("TOX", {"compartment": {"id": "Y"}}, "SIGMA_TOX"),
        [lognormal("AUC50", "mg.h/L", "ETA_AUC50")],
    )


def q_lognormal(qid, unit, population, eta):
    return {"id": qid, "unit": {"symbol": unit}, "expression": times(
        fixed(population), {"op": "exp", "arg": {"op": "random_effect", "id": eta}})}


def hand_monolith(model_id, extra_parameters, extra_etas, extra_individuals, pk_cl_extra,
                  extra_states, extra_derivatives, extra_endpoints, extra_outputs,
                  initial_state=None) -> dict:
    """A monolith written by hand with the flattened ids: the oral PK (optionally with a factor on
    clearance) plus the given states, endpoints and outputs."""
    cl = times(fixed("pk.CL"), {"op": "exp", "arg": {"op": "random_effect", "id": "pk.ETA_CL"}})
    if pk_cl_extra is not None:
        cl = times(cl, pk_cl_extra)
    depot, central = state("pk.depot"), state("pk.central")
    absorbed = times(individual("pk.KA_i"), depot)
    cp = ratio(central, individual("pk.V_i"))
    component = {"kind": "generic_ode", "id": model_id,
                 "compartments": ["pk.central", "pk.depot"] + extra_states,
                 "derivatives": [minus(absorbed, times(ratio(cl, individual("pk.V_i")), central)),
                                 {"op": "negate", "arg": absorbed}] + extra_derivatives(cp),
                 "dosing": {"mode": "routes", "extravascular": {
                     "kind": "direct", "compartment": "pk.depot",
                     "shapes": {"instantaneous": True, "finite": False}}}}
    if initial_state:
        component["initial_state"] = initial_state
    etas = ["pk.ETA_CL", "pk.ETA_V"] + extra_etas
    blocks = [PKPD_PK_OMEGA] + [PKPD_PD_OMEGA] * len(extra_etas)
    individuals = [
        q_lognormal("pk.V_i", "L", "pk.V", "pk.ETA_V"),
        {"id": "pk.KA_i", "unit": {"symbol": "1/h"}, "expression": fixed("pk.KA")},
    ] + extra_individuals
    if pk_cl_extra is None:
        individuals.insert(0, {"id": "pk.CL_i", "unit": {"symbol": "L/h"}, "expression": cl})
        component["derivatives"][0] = minus(absorbed, times(
            ratio(individual("pk.CL_i"), individual("pk.V_i")), central))
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": parameters(["CL", "V", "KA", "SIGMA_CONC"], PKPD_UNITS, "pk.")
            + extra_parameters,
            "random_effects": [{"id": "IIV", "effects": etas, "covariance": block_diagonal(*blocks),
                                "structure": {"kind": "block_diagonal", "blocks": [
                                    ["pk.ETA_CL", "pk.ETA_V"]] + [[e] for e in extra_etas]}}],
            "individual_parameters": individuals,
            "components": [component],
            "endpoints": [{"id": "pk.CONC", "component": model_id,
                           "prediction": {"output": {"id": "pk.CP"}},
                           "likelihood": {"kind": "proportional_normal",
                                          "sigma_prop": "pk.SIGMA_CONC"}}]
            + [dict(e, component=model_id) for e in extra_endpoints],
            "interface": {"outputs": [{"id": "pk.CP", "unit": {"symbol": "mg/L"}, "expression": cp}]
                          + extra_outputs(cp)},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def q_additive(eid, prediction, sigma):
    return {"id": eid, "prediction": prediction,
            "likelihood": {"kind": "additive_normal", "sigma_add": sigma}}


def autoinduction_monolith() -> dict:
    e = state("enz.E")
    return hand_monolith(
        "autoinduction", parameters(["KENZ", "EMAX_E", "EC50_E", "SIGMA_ENZ"], PKPD_UNITS, "enz."),
        ["enz.ETA_EC50_E"], [q_lognormal("enz.EC50_E_i", "mg/L", "enz.EC50_E", "enz.ETA_EC50_E")],
        e, ["enz.E"],
        lambda cp: [minus(times(fixed("enz.KENZ"), plus(CONSTANT_ONE, ratio(
            times(fixed("enz.EMAX_E"), cp), plus(individual("enz.EC50_E_i"), cp)))),
            times(fixed("enz.KENZ"), e))],
        [q_additive("enz.ENZ", {"compartment": {"id": "enz.E"}}, "enz.SIGMA_ENZ")],
        lambda cp: [{"id": "enz.ENZYME", "unit": {"symbol": "1"}, "expression": e}],
        initial_state={"enz.E": {"source": "literal", "value": 1.0}},
    )


def chain_monolith(four: bool) -> dict:
    ce, r, m = state("pd.Ce"), state("irm.R"), state("marker.M")
    names_pd = parameters(["KE0", "E0", "EMAX", "EC50", "SIGMA_EFFECT"], PKPD_UNITS, "pd.")
    names_irm = parameters(["KIN", "KOUT", "IMAX", "IC50", "SIGMA_RESP"], PKPD_UNITS, "irm.")
    names_marker = parameters(["KIN_M", "KOUT_M", "SIGMA_MARKER"], PKPD_UNITS, "marker.")
    etas = ["pd.ETA_EC50", "irm.ETA_IC50"] + (["marker.ETA_KOUT_M"] if four else [])
    individuals = [q_lognormal("pd.EC50_i", "mg/L", "pd.EC50", "pd.ETA_EC50"),
                   q_lognormal("irm.IC50_i", "mg/L", "irm.IC50", "irm.ETA_IC50"),
                   {"id": "irm.R0_i", "unit": {"symbol": "1"},
                    "expression": ratio(fixed("irm.KIN"), fixed("irm.KOUT"))}]
    if four:
        individuals.append(q_lognormal("marker.KOUT_M_i", "1/h", "marker.KOUT_M",
                                       "marker.ETA_KOUT_M"))

    def derivatives(cp):
        out = [times(fixed("pd.KE0"), minus(cp, ce)),
               minus(times(fixed("irm.KIN"), minus(CONSTANT_ONE, ratio(
                   times(fixed("irm.IMAX"), ce), plus(individual("irm.IC50_i"), ce)))),
                   times(fixed("irm.KOUT"), r))]
        if four:
            out.append(minus(times(fixed("marker.KIN_M"), r),
                             times(individual("marker.KOUT_M_i"), m)))
        return out

    effect = plus(fixed("pd.E0"), ratio(times(fixed("pd.EMAX"), ce), plus(individual("pd.EC50_i"), ce)))
    endpoints = [q_additive("pd.EFFECT", {"output": {"id": "pd.EFFECT"}}, "pd.SIGMA_EFFECT"),
                 q_additive("irm.RESP", {"compartment": {"id": "irm.R"}}, "irm.SIGMA_RESP")]
    outputs = [{"id": "pd.EFFECT", "unit": {"symbol": "1"}, "expression": effect},
               {"id": "pd.CE", "unit": {"symbol": "mg/L"}, "expression": ce},
               {"id": "irm.RESPONSE", "unit": {"symbol": "1"}, "expression": r}]
    if four:
        endpoints.append(q_additive("marker.MARKER", {"compartment": {"id": "marker.M"}},
                                    "marker.SIGMA_MARKER"))
        outputs.append({"id": "marker.MARKER", "unit": {"symbol": "1"}, "expression": m})
    return hand_monolith(
        "chain-four" if four else "chain-three",
        names_pd + names_irm + (names_marker if four else []), etas, individuals, None,
        ["pd.Ce", "irm.R"] + (["marker.M"] if four else []), derivatives, endpoints,
        lambda cp: outputs, initial_state={"irm.R": {"source": "individual", "id": "irm.R0_i"}},
    )


def exposure_monolith() -> dict:
    auc, y = state("processing.AUC"), state("tox.Y")
    drive = ratio(times(fixed("tox.EMAX_T"), auc), plus(individual("tox.AUC50_i"), auc))
    return hand_monolith(
        "auc-driven", parameters(["KM", "EMAX_T", "AUC50", "SIGMA_TOX"], PKPD_UNITS, "tox."),
        ["tox.ETA_AUC50"], [q_lognormal("tox.AUC50_i", "mg.h/L", "tox.AUC50", "tox.ETA_AUC50")],
        None, ["tox.Y", "processing.AUC"],
        lambda cp: [times(fixed("tox.KM"), minus(drive, y)), cp],
        [q_additive("tox.TOX", {"compartment": {"id": "tox.Y"}}, "tox.SIGMA_TOX")],
        lambda cp: [{"id": "tox.TOX", "unit": {"symbol": "1"}, "expression": y},
                    {"id": "processing.AUC", "unit": {"symbol": "mg.h/L"}, "expression": auc}],
    )


def s5_data(kind: str) -> dict:
    """Engine-independent data for the S5 systems (scipy), observed at the PK and PD times."""
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(SEED + {"autoinduction": 3, "chain3": 4, "chain4": 5,
                                        "auc": 6}[kind])
    t = PKPD_TRUTH
    times_all = sorted(set(PKPD_PK_TIMES + PKPD_PD_TIMES + [48.0, 72.0]))
    records = []
    for s_ in range(PKPD_SUBJECTS):
        subject = f"S{s_ + 1:02d}"
        eta_cl, eta_v = rng.multivariate_normal([0.0, 0.0], PKPD_PK_OMEGA)
        extra = rng.normal(0.0, math.sqrt(PKPD_PD_OMEGA[0][0]), size=3)
        cl0, v, ka = t["CL"] * math.exp(eta_cl), t["V"] * math.exp(eta_v), t["KA"]

        def rhs(_, y):
            depot, central = y[0], y[1]
            cp = central / v
            if kind == "autoinduction":
                e = y[2]
                ec50 = t["EC50_E"] * math.exp(extra[0])
                return [-ka * depot, ka * depot - cl0 * e / v * central,
                        t["KENZ"] * (1 + t["EMAX_E"] * cp / (ec50 + cp)) - t["KENZ"] * e]
            if kind == "auc":
                yy, auc = y[2], y[3]
                auc50 = t["AUC50"] * math.exp(extra[0])
                return [-ka * depot, ka * depot - cl0 / v * central,
                        t["KM"] * (t["EMAX_T"] * auc / (auc50 + auc) - yy), cp]
            ce, r = y[2], y[3]
            ec50, ic50 = t["EC50"] * math.exp(extra[0]), t["IC50"] * math.exp(extra[1])
            out = [-ka * depot, ka * depot - cl0 / v * central, t["KE0"] * (cp - ce),
                   t["KIN"] * (1 - t["IMAX"] * ce / (ic50 + ce)) - t["KOUT"] * r]
            if kind == "chain4":
                kout_m = t["KOUT_M"] * math.exp(extra[2])
                out.append(t["KIN_M"] * r - kout_m * y[4])
            return out

        start = {"autoinduction": [PKPD_DOSE, 0.0, 1.0], "auc": [PKPD_DOSE, 0.0, 0.0, 0.0],
                 "chain3": [PKPD_DOSE, 0.0, 0.0, t["KIN"] / t["KOUT"]],
                 "chain4": [PKPD_DOSE, 0.0, 0.0, t["KIN"] / t["KOUT"], 0.0]}[kind]
        solution = solve_ivp(rhs, (0.0, max(times_all)), start, t_eval=times_all, rtol=1e-10,
                             atol=1e-12, method="LSODA")
        records.append({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                        "administration": "extravascular", "amount": PKPD_DOSE})
        for k, time in enumerate(times_all):
            y = solution.y[:, k]
            observe = [("CONC", y[1] / v * (1 + t["SIGMA_CONC"] * rng.standard_normal()))]
            if kind == "autoinduction":
                observe.append(("ENZ", y[2] + t["SIGMA_ENZ"] * rng.standard_normal()))
            elif kind == "auc":
                observe.append(("TOX", y[2] + t["SIGMA_TOX"] * rng.standard_normal()))
            else:
                ec50 = t["EC50"] * math.exp(extra[0])
                effect = t["E0"] + t["EMAX"] * y[2] / (ec50 + y[2])
                observe.append(("EFFECT", effect + t["SIGMA_EFFECT"] * rng.standard_normal()))
                observe.append(("RESP", y[3] + t["SIGMA_RESP"] * rng.standard_normal()))
                if kind == "chain4":
                    observe.append(("MARKER", y[4] + t["SIGMA_MARKER"] * rng.standard_normal()))
            for endpoint, value in observe:
                records.append({"subject": subject, "time": time, "order": None,
                                "kind": "observation", "endpoint": endpoint, "value": value})
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def semantic_hash(root: Path, path: Path) -> str:
    out = subprocess.run([str(root / "target/release/mantra"), "inspect-model", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["semantic_hash"]


def compositions(root: Path, fixtures: Path) -> dict[str, dict]:
    def child(namespace, name):
        path = fixtures / name
        return {"namespace": namespace, "semantic_hash": semantic_hash(root, path),
                "source": f"validation/model_composition/fixtures/{name}"}

    def link(source, target):
        return {"from": {"child": "pk", "port": source}, "to": {"child": "pd", "port": target}}

    def link_of(source_child, source, target_child, target):
        return {"from": {"child": source_child, "port": source},
                "to": {"child": target_child, "port": target}}

    chain3 = [child("pk", "pk_oral_concentration.model.json"),
              child("pd", "pd_effect_biophase.model.json"), child("irm", "pd_irm.model.json")]
    chain_links = [link_of("pk", "CP", "pd", "CP_IN"), link_of("pd", "CE", "irm", "CP_IN")]
    return {
        "autoinduction.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "autoinduction",
            "children": [child("pk", "pk_autoinduction.model.json"),
                         child("enz", "enzyme_turnover.model.json")],
            "links": [link_of("pk", "CP", "enz", "CP_IN"), link_of("enz", "ENZYME", "pk", "ENZ_IN")],
            "dosing": {"child": "pk"}},
        "chain_three.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "chain-three",
            "children": chain3, "links": chain_links, "dosing": {"child": "pk"}},
        "chain_four.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "chain-four",
            "children": chain3 + [child("marker", "marker.model.json")],
            "links": chain_links + [link_of("irm", "RESPONSE", "marker", "R_IN")],
            "dosing": {"child": "pk"}},
        "auc_driven.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "auc-driven",
            "children": [child("pk", "pk_oral_concentration.model.json"),
                         child("tox", "cumulative_exposure.model.json")],
            "processing": [{"kind": "integral", "id": "AUC",
                            "from": {"child": "pk", "port": "CP"},
                            "unit": {"symbol": "mg.h/L"}}],
            "links": [link_of("processing", "AUC", "tox", "AUC_IN")],
            "dosing": {"child": "pk"}},
        "disconnected_pk_biomarker.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "disconnected-pair",
            "children": [child("pk", "pk_oral_amount.model.json"),
                         child("bio", "biomarker_buildup.model.json")],
            "dosing": {"child": "pk"}},
        "pkpd_effect_emax.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "pkpd-effect-emax",
            "children": [child("pk", "pk_oral_concentration.model.json"),
                         child("pd", "pd_effect_emax.model.json")],
            "links": [link("CP", "CP_IN")], "dosing": {"child": "pk"}},
        "pkpd_irm.composition.json": {
            "schema_version": "mantra.model-composition/v1alpha1", "id": "pkpd-irm",
            "children": [child("pk", "pk_oral_concentration.model.json"),
                         child("pd", "pd_irm.model.json")],
            "links": [link("CP", "CP_IN")], "dosing": {"child": "pk"}},
    }


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    fixtures = root / "validation" / "model_composition" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    documents = {
        **models(), **data(),
        "pk_oral_concentration.model.json": pkpd_pk_child(),
        "pd_effect_emax.model.json": pd_effect_child(),
        "pd_irm.model.json": pd_irm_child(),
        "pkpd_effect_emax_monolith.model.json": pkpd_effect_monolith(),
        "pkpd_irm_monolith.model.json": pkpd_irm_monolith(),
        "pkpd_effect_emax.events.json": pkpd_data("effect"),
        "pkpd_irm.events.json": pkpd_data("irm"),
        "pk_autoinduction.model.json": pk_autoinduction_child(),
        "enzyme_turnover.model.json": enzyme_child(),
        "pd_effect_biophase.model.json": effect_with_ce_child(),
        "marker.model.json": marker_child(),
        "cumulative_exposure.model.json": exposure_child(),
        "autoinduction_monolith.model.json": autoinduction_monolith(),
        "chain_three_monolith.model.json": chain_monolith(False),
        "chain_four_monolith.model.json": chain_monolith(True),
        "auc_driven_monolith.model.json": exposure_monolith(),
        "autoinduction.events.json": s5_data("autoinduction"),
        "chain_three.events.json": s5_data("chain3"),
        "chain_four.events.json": s5_data("chain4"),
        "auc_driven.events.json": s5_data("auc"),
    }
    for name, document in documents.items():
        (fixtures / name).write_bytes((json.dumps(document, indent=2) + "\n").encode())
        print(f"wrote {fixtures / name}")
    for name, document in compositions(root, fixtures).items():
        (fixtures / name).write_bytes((json.dumps(document, indent=2) + "\n").encode())
        print(f"wrote {fixtures / name}")


if __name__ == "__main__":
    main()
