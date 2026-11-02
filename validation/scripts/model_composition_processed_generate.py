#!/usr/bin/env python3
"""Fixtures and data for `validation/model_composition/` section 6 (issue #317): processed
composition endpoints.

Four compositions (`mantra.model-composition/v1alpha2`), each with a monolith written here by hand
with the flattened ids (never by `mantra compose`), and engine-independent data simulated with
scipy:

- `auc_window_driven`: the oral PK child's concentration integrated over the first 24 h after
  the first dose drives the cumulative-exposure child, read as 0 before the window closes. The
  same data under the `v1alpha1` cumulative `auc_driven` composition is the control.
- `cmax_driven`: the peak concentration of the first dose interval drives an exposure-response
  child.
- `cavg_ss_driven`: the steady-state average concentration of a reference regimen built from the
  subject's own first dose (every 24 h, certified) drives the same child from the state start.
- `biomarker_duration_er`: a previously flattened PKPD composition (PK and an indirect response)
  is a child; the time its response spends below a threshold over the first 72 h drives a
  clinical-score child.
- `lagged_auc_driven`: a `generic_ode` oral PK child whose dose lag the model supplies
  (`ALAG exp(ETA_ALAG)`); the AUC over the 24 h after the first dose's administration drives the
  cumulative-exposure child. Both window edges move with the lag, and the window closes where the
  third dose arrives, moving with it.

The processed values in the data are computed here by dense `solve_ivp` output with
`scipy.optimize` and `scipy.integrate.quad`, sharing nothing with the engine; the same functions
are the section's oracle (`model_composition_processed_oracle.py`).

The compositions pin their children's semantic hashes, read with `target/release/mantra
inspect-model`; the nested child is flattened with `target/release/mantra compose`. Build the CLI
first.

Usage: python3 validation/scripts/model_composition_processed_generate.py ROOT
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_composition_generate as base  # noqa: E402

SEED = 317
SUBJECTS = 30
DOSE = base.PKPD_DOSE
TRUTH = dict(base.PKPD_TRUTH)
TRUTH.update({"KR": 0.25, "E0R": 10.0, "EMAXR": 30.0, "EC50R": 2.0, "SIGMA_R": 1.0,
              "KS": 0.1, "SMAX": 8.0, "TB50": 20.0, "SIGMA_S": 0.5})
UNITS = dict(base.PKPD_UNITS)
UNITS.update({"KR": "1/h", "E0R": "1", "EMAXR": "1", "EC50R": "mg/L", "SIGMA_R": "1",
              "KS": "1/h", "SMAX": "1", "TB50": "h", "SIGMA_S": "1"})
TRUTH["ALAG"] = 0.5
UNITS["ALAG"] = "h"
OMEGA_ALAG = 0.04
PK_OMEGA = base.PKPD_PK_OMEGA
PD_OMEGA = base.PKPD_PD_OMEGA
THRESHOLD = 16.0  # the indirect response starts at KIN / KOUT = 30 and dips to ~11 each cycle
RTOL, ATOL = 1e-11, 1e-12

COMPOSITIONS = ["auc_window_driven", "cmax_driven", "cavg_ss_driven", "biomarker_duration_er",
                "lagged_auc_driven"]
DOSING = {  # dose times (h) and observation times (h) per composition
    "auc_window_driven": ([0.0, 12.0, 24.0, 36.0, 48.0, 60.0],
                          [1.0, 4.0, 8.0, 12.0, 20.0, 28.0, 36.0, 48.0, 60.0, 72.0, 96.0]),
    "cmax_driven": ([0.0, 12.0, 24.0, 36.0], [1.0, 3.0, 6.0, 11.0, 14.0, 24.0, 30.0, 48.0, 60.0]),
    "cavg_ss_driven": ([0.0, 24.0, 48.0], [1.0, 3.0, 6.0, 12.0, 24.0, 30.0, 48.0, 60.0, 72.0]),
    "biomarker_duration_er": ([0.0, 24.0, 48.0],
                              [2.0, 6.0, 12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 96.0, 120.0]),
    # The first sample after every lag: a concentration of zero has no proportional density.
    "lagged_auc_driven": ([0.0, 12.0, 24.0, 36.0, 48.0, 60.0],
                          [3.0, 6.0, 9.0, 12.0, 20.0, 28.0, 36.0, 48.0, 60.0, 72.0, 96.0]),
}


def parameters(names, prefix=""):
    out = []
    for name in names:
        role = "residual" if name.startswith("SIGMA") else "structural"
        out.append(base.parameter(prefix + name, TRUTH[name], UNITS[name], role))
    return out


# --- children -------------------------------------------------------------------------------


def er_child() -> dict:
    """An exposure-response child: a response relaxing toward an Emax function of its input."""
    r, expo = base.state("R"), base.covariate("EXPO")
    target = base.plus(base.fixed("E0R"), base.ratio(base.times(base.fixed("EMAXR"), expo),
                                                    base.plus(base.individual("EC50R_i"), expo)))
    child = base.generic_child(
        "exposure-response", [], "ETA_EC50R", ["R"],
        [base.times(base.fixed("KR"), base.minus(target, r))],
        [base.input_port("EXPO_IN", "EXPO", "mg/L")],
        [{"id": "RESPONSE", "unit": {"symbol": "1"}, "expression": r}],
        base.additive("RESPONSE", {"compartment": {"id": "R"}}, "SIGMA_R"),
        [base.lognormal("EC50R", "mg/L", "ETA_EC50R")],
        initial_state={"R": {"source": "individual", "id": "R0_i"}},
    )
    model = child["scientific_model"]
    model["parameters"] = parameters(["KR", "E0R", "EMAXR", "EC50R", "SIGMA_R"])
    model["individual_parameters"].append(
        {"id": "R0_i", "unit": {"symbol": "1"}, "expression": base.fixed("E0R")})
    return child


def clinical_child() -> dict:
    """A clinical-score child: a score relaxing toward a saturating function of time below."""
    s, tb = base.state("S"), base.covariate("TBELOW")
    target = base.ratio(base.times(base.fixed("SMAX"), tb), base.plus(base.individual("TB50_i"), tb))
    child = base.generic_child(
        "clinical-score", [], "ETA_TB50", ["S"],
        [base.times(base.fixed("KS"), base.minus(target, s))],
        [base.input_port("TB_IN", "TBELOW", "h")],
        [{"id": "SCORE", "unit": {"symbol": "1"}, "expression": s}],
        base.additive("SCORE", {"compartment": {"id": "S"}}, "SIGMA_S"),
        [base.lognormal("TB50", "h", "ETA_TB50")],
    )
    child["scientific_model"]["parameters"] = parameters(["KS", "SMAX", "TB50", "SIGMA_S"])
    return child


# --- processed declarations -----------------------------------------------------------------


def first_dose_window(end):
    return {"kind": "anchored", "anchor": {"kind": "dose", "basis": "record"}, "select": "first",
            "start_offset": 0.0, "end_offset": end, "start_side": "after", "end_side": "before"}


FIRST_INTERVAL = {"kind": "anchor_interval", "anchor": {"kind": "dose", "basis": "record"},
                  "select": "first", "start_side": "after", "end_side": "before"}
SS_REGIMEN = {"cycle": [{"kind": "from_dose", "offset": 0.0,
                         "anchor": {"kind": "dose", "basis": "record"}, "select": "first"}],
              "period": 24.0,
              "burn_in": {"kind": "periodic_convergence", "absolute_tolerance": 1e-8,
                          "relative_tolerance": 1e-8, "consecutive_cycles": 2,
                          "maximum_cycles": 40}}
AFTER_ZERO = {"kind": "after_window", "before": {"kind": "value", "value": 0.0}}
# The 24 h after the first dose's administration, which the model's lag moves.
LAGGED_WINDOW = {"kind": "anchored", "anchor": {"kind": "dose", "basis": "administration"},
                 "select": "first", "start_offset": 0.0, "end_offset": 24.0,
                 "start_side": "after", "end_side": "before"}

NODES = {
    "auc_window_driven": ("AUC24", "pk", "CP", {"kind": "integral"}, first_dose_window(24.0),
                          AFTER_ZERO, "mg.h/L", "tox", "AUC_IN"),
    "cmax_driven": ("CMAX1", "pk", "CP", {"kind": "maximum"}, FIRST_INTERVAL, AFTER_ZERO,
                    "mg/L", "er", "EXPO_IN"),
    "cavg_ss_driven": ("CAVGSS", "pk", "CP", {"kind": "time_weighted_average"},
                       {"kind": "literal", "start": 0.0, "end": 24.0, "start_side": "after",
                        "end_side": "before"},
                       {"kind": "reference", "regimen": SS_REGIMEN}, "mg/L", "er", "EXPO_IN"),
    "biomarker_duration_er": ("TBELOW", "inner", "pd.RESPONSE",
                              {"kind": "duration_below", "threshold": THRESHOLD,
                               "boundary": "strict"},
                              first_dose_window(72.0), AFTER_ZERO, "h", "clinical", "TB_IN"),
    "lagged_auc_driven": ("AUC24L", "pk", "CP", {"kind": "integral"}, LAGGED_WINDOW, AFTER_ZERO,
                          "mg.h/L", "tox", "AUC_IN"),
}


def lagged_pk_child() -> dict:
    """One-compartment oral PK as a `generic_ode` whose dose lag the model supplies,
    `ALAG exp(ETA_ALAG)`, observed as a concentration with the concentration as an output port."""
    depot, central = base.state("depot"), base.state("central")
    absorbed = base.times(base.individual("KA_i"), depot)
    cp = base.ratio(central, base.individual("V_i"))
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "pk-oral-lagged",
            "parameters": parameters(["CL", "V", "KA", "ALAG", "SIGMA_CONC"]),
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_ALAG"],
                                "covariance": base.block_diagonal(PK_OMEGA, [[OMEGA_ALAG]]),
                                "structure": {"kind": "block_diagonal", "blocks": [
                                    ["ETA_CL", "ETA_V"], ["ETA_ALAG"]]}}],
            "individual_parameters": [base.lognormal("CL", "L/h", "ETA_CL"),
                                      base.lognormal("V", "L", "ETA_V"),
                                      {"id": "KA_i", "unit": {"symbol": "1/h"},
                                       "expression": base.fixed("KA")},
                                      base.lognormal("ALAG", "h", "ETA_ALAG")],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["central", "depot"],
                "derivatives": [base.minus(absorbed, base.times(
                    base.ratio(base.individual("CL_i"), base.individual("V_i")), central)),
                    {"op": "negate", "arg": absorbed}],
                "dosing": {"mode": "routes", "extravascular": {
                    "kind": "direct", "compartment": "depot",
                    "shapes": {"instantaneous": True, "finite": False},
                    "dose_values": {"lag": {"source": "individual", "id": "ALAG_i"}}}},
                "state_units": {"central": {"symbol": "mg"}, "depot": {"symbol": "mg"}}}],
            "endpoints": [{"id": "CONC", "component": "PK", "prediction": {"output": {"id": "CP"}},
                           "likelihood": {"kind": "proportional_normal",
                                          "sigma_prop": "SIGMA_CONC"}}],
            "interface": {"outputs": [{"id": "CP", "unit": {"symbol": "mg/L"}, "expression": cp}]},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


def node(name):
    pid, child, port, metric, window, availability, unit, _, _ = NODES[name]
    return {"kind": "processed", "id": pid, "from": {"child": child, "port": port},
            "metric": metric, "window": window, "availability": availability,
            "unit": {"symbol": unit}}


# --- monoliths (written by hand with the flattened ids) ---------------------------------------


def processed_value(pid, source, metric, window, availability, unit, label):
    return {"id": f"processing.{pid}",
            "source": {"expression": source, "unit": {"symbol": "mg/L" if label.endswith("CP")
                                                      else "1"},
                       "estimand": "continuous_prediction", "label": label},
            "metric": metric, "window": window, "availability": availability,
            "unit": {"symbol": unit}}


def read_value(pid, availability):
    value = {"op": "processed", "id": f"processing.{pid}"}
    if availability.get("kind") == "after_window" and availability["before"]["kind"] == "value":
        return {"op": "select", "cmp": "gt",
                "lhs": {"op": "has_processed", "id": f"processing.{pid}"},
                "rhs": {"op": "constant", "value": 0.5}, "then": value,
                "otherwise": {"op": "constant", "value": availability["before"]["value"]}}
    return value


def with_processed(monolith, name, source, label):
    pid, _, _, metric, window, availability, unit, _, _ = NODES[name]
    model = monolith["scientific_model"]
    model["processed_values"] = [processed_value(pid, source, metric, window, availability, unit,
                                                 label)]
    model["interface"]["outputs"].append({"id": f"processing.{pid}", "unit": {"symbol": unit},
                                          "expression": {"op": "processed",
                                                         "id": f"processing.{pid}"}})
    return monolith


def auc_window_monolith() -> dict:
    y = base.state("tox.Y")
    auc = read_value("AUC24", AFTER_ZERO)
    drive = base.ratio(base.times(base.fixed("tox.EMAX_T"), auc),
                       base.plus(base.individual("tox.AUC50_i"), auc))
    monolith = base.hand_monolith(
        "auc-window-driven",
        base.parameters(["KM", "EMAX_T", "AUC50", "SIGMA_TOX"], base.PKPD_UNITS, "tox."),
        ["tox.ETA_AUC50"],
        [base.q_lognormal("tox.AUC50_i", "mg.h/L", "tox.AUC50", "tox.ETA_AUC50")],
        None, ["tox.Y"], lambda cp: [base.times(base.fixed("tox.KM"), base.minus(drive, y))],
        [base.q_additive("tox.TOX", {"compartment": {"id": "tox.Y"}}, "tox.SIGMA_TOX")],
        lambda cp: [{"id": "tox.TOX", "unit": {"symbol": "1"}, "expression": y}],
    )
    cp = base.ratio(base.state("pk.central"), base.individual("pk.V_i"))
    return with_processed(monolith, "auc_window_driven", cp, "pk.CP")


def auc_window_clock_monolith() -> dict:
    """The same system with no processed value at all: the window's AUC is an ordinary state
    integrating the concentration while `time_since` the first dose is under 24 h (#303 clocks),
    and the response reads it from 24 h on. An independent construction of the same estimand."""
    since = {"op": "time_since", "anchor": {"kind": "dose", "basis": "record"},
             "select": "first", "side": "after", "unit": {"symbol": "h"}}
    defined = {"op": "has_time_anchor", "clock": since}

    def after_24(then, otherwise):
        inside = {"op": "select", "cmp": "ge", "lhs": since,
                  "rhs": {"op": "constant", "value": 24.0}, "then": then, "otherwise": otherwise}
        return {"op": "select", "cmp": "ge", "lhs": defined, "rhs": {"op": "constant", "value": 1.0},
                "then": inside, "otherwise": otherwise}

    q, y = base.state("processing.AUC24"), base.state("tox.Y")
    zero = {"op": "constant", "value": 0.0}
    auc = after_24(q, zero)
    drive = base.ratio(base.times(base.fixed("tox.EMAX_T"), auc),
                       base.plus(base.individual("tox.AUC50_i"), auc))
    return base.hand_monolith(
        "auc-window-driven",
        base.parameters(["KM", "EMAX_T", "AUC50", "SIGMA_TOX"], base.PKPD_UNITS, "tox."),
        ["tox.ETA_AUC50"],
        [base.q_lognormal("tox.AUC50_i", "mg.h/L", "tox.AUC50", "tox.ETA_AUC50")],
        None, ["tox.Y", "processing.AUC24"],
        lambda cp: [base.times(base.fixed("tox.KM"), base.minus(drive, y)), after_24(zero, cp)],
        [base.q_additive("tox.TOX", {"compartment": {"id": "tox.Y"}}, "tox.SIGMA_TOX")],
        lambda cp: [{"id": "tox.TOX", "unit": {"symbol": "1"}, "expression": y}],
    )


def lagged_monolith() -> dict:
    """`lagged_auc_driven` written by hand with the flattened ids: the lagged oral PK, the
    processed AUC over the 24 h after the first administration, and the cumulative-exposure
    response it drives."""
    depot, central, y = base.state("pk.depot"), base.state("pk.central"), base.state("tox.Y")
    absorbed = base.times(base.individual("pk.KA_i"), depot)
    cp = base.ratio(central, base.individual("pk.V_i"))
    auc = read_value("AUC24L", AFTER_ZERO)
    drive = base.ratio(base.times(base.fixed("tox.EMAX_T"), auc),
                       base.plus(base.individual("tox.AUC50_i"), auc))
    pk = [base.parameter("pk." + n, TRUTH[n], UNITS[n],
                         "residual" if n.startswith("SIGMA") else "structural")
          for n in ["CL", "V", "KA", "ALAG", "SIGMA_CONC"]]
    etas = ["pk.ETA_CL", "pk.ETA_V", "pk.ETA_ALAG", "tox.ETA_AUC50"]
    monolith = {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "lagged-auc-driven",
            "parameters": pk + base.parameters(["KM", "EMAX_T", "AUC50", "SIGMA_TOX"],
                                               base.PKPD_UNITS, "tox."),
            "random_effects": [{"id": "IIV", "effects": etas,
                                "covariance": base.block_diagonal(PK_OMEGA, [[OMEGA_ALAG]],
                                                                  PD_OMEGA),
                                "structure": {"kind": "block_diagonal", "blocks": [
                                    ["pk.ETA_CL", "pk.ETA_V"], ["pk.ETA_ALAG"],
                                    ["tox.ETA_AUC50"]]}}],
            "individual_parameters": [
                base.q_lognormal("pk.CL_i", "L/h", "pk.CL", "pk.ETA_CL"),
                base.q_lognormal("pk.V_i", "L", "pk.V", "pk.ETA_V"),
                {"id": "pk.KA_i", "unit": {"symbol": "1/h"}, "expression": base.fixed("pk.KA")},
                base.q_lognormal("pk.ALAG_i", "h", "pk.ALAG", "pk.ETA_ALAG"),
                base.q_lognormal("tox.AUC50_i", "mg.h/L", "tox.AUC50", "tox.ETA_AUC50")],
            "components": [{
                "kind": "generic_ode", "id": "lagged-auc-driven",
                "compartments": ["pk.central", "pk.depot", "tox.Y"],
                "derivatives": [
                    base.minus(absorbed, base.times(
                        base.ratio(base.individual("pk.CL_i"), base.individual("pk.V_i")),
                        central)),
                    {"op": "negate", "arg": absorbed},
                    base.times(base.fixed("tox.KM"), base.minus(drive, y))],
                "dosing": {"mode": "routes", "extravascular": {
                    "kind": "direct", "compartment": "pk.depot",
                    "shapes": {"instantaneous": True, "finite": False},
                    "dose_values": {"lag": {"source": "individual", "id": "pk.ALAG_i"}}}}}],
            "endpoints": [
                {"id": "pk.CONC", "component": "lagged-auc-driven",
                 "prediction": {"output": {"id": "pk.CP"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "pk.SIGMA_CONC"}},
                dict(base.q_additive("tox.TOX", {"compartment": {"id": "tox.Y"}},
                                     "tox.SIGMA_TOX"), component="lagged-auc-driven")],
            "interface": {"outputs": [
                {"id": "pk.CP", "unit": {"symbol": "mg/L"}, "expression": cp},
                {"id": "tox.TOX", "unit": {"symbol": "1"}, "expression": y}]},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }
    return with_processed(monolith, "lagged_auc_driven", cp, "pk.CP")


def er_monolith(name, model_id) -> dict:
    pid, _, _, _, _, availability, _, _, _ = NODES[name]
    r = base.state("er.R")
    expo = read_value(pid, availability)
    target = base.plus(base.fixed("er.E0R"), base.ratio(
        base.times(base.fixed("er.EMAXR"), expo), base.plus(base.individual("er.EC50R_i"), expo)))
    monolith = base.hand_monolith(
        model_id,
        [base.parameter("er." + n, TRUTH[n], UNITS[n], "residual" if n.startswith("SIGMA")
                        else "structural") for n in ["KR", "E0R", "EMAXR", "EC50R", "SIGMA_R"]],
        ["er.ETA_EC50R"],
        [base.q_lognormal("er.EC50R_i", "mg/L", "er.EC50R", "er.ETA_EC50R"),
         {"id": "er.R0_i", "unit": {"symbol": "1"}, "expression": base.fixed("er.E0R")}],
        None, ["er.R"], lambda cp: [base.times(base.fixed("er.KR"), base.minus(target, r))],
        [base.q_additive("er.RESPONSE", {"compartment": {"id": "er.R"}}, "er.SIGMA_R")],
        lambda cp: [{"id": "er.RESPONSE", "unit": {"symbol": "1"}, "expression": r}],
        initial_state={"er.R": {"source": "individual", "id": "er.R0_i"}},
    )
    cp = base.ratio(base.state("pk.central"), base.individual("pk.V_i"))
    return with_processed(monolith, name, cp, "pk.CP")


def nested_monolith() -> dict:
    """The PK child and the indirect response under `inner`, and the clinical score, by hand."""
    p = lambda name: base.fixed(f"inner.{name}")  # noqa: E731
    depot, central = base.state("inner.pk.depot"), base.state("inner.pk.central")
    r, s = base.state("inner.pd.R"), base.state("clinical.S")
    cl = base.individual("inner.pk.CL_i")
    v = base.individual("inner.pk.V_i")
    cp = base.ratio(central, v)
    absorbed = base.times(base.individual("inner.pk.KA_i"), depot)
    inhibition = base.minus(base.CONSTANT_ONE, base.ratio(
        base.times(p("pd.IMAX"), cp), base.plus(base.individual("inner.pd.IC50_i"), cp)))
    tb = read_value("TBELOW", AFTER_ZERO)
    target = base.ratio(base.times(base.fixed("clinical.SMAX"), tb),
                        base.plus(base.individual("clinical.TB50_i"), tb))
    pk_names = ["CL", "V", "KA", "SIGMA_CONC"]
    pd_names = ["KIN", "KOUT", "IMAX", "IC50", "SIGMA_RESP"]
    model = {
        "id": "biomarker-duration-er",
        "parameters": base.parameters(pk_names, base.PKPD_UNITS, "inner.pk.")
        + base.parameters(pd_names, base.PKPD_UNITS, "inner.pd.")
        + parameters(["KS", "SMAX", "TB50", "SIGMA_S"], "clinical."),
        "random_effects": [{
            "id": "IIV",
            "effects": ["inner.pk.ETA_CL", "inner.pk.ETA_V", "inner.pd.ETA_IC50",
                        "clinical.ETA_TB50"],
            "covariance": base.block_diagonal(PK_OMEGA, PD_OMEGA, PD_OMEGA),
            "structure": {"kind": "block_diagonal", "blocks": [
                ["inner.pk.ETA_CL", "inner.pk.ETA_V"], ["inner.pd.ETA_IC50"],
                ["clinical.ETA_TB50"]]}}],
        "individual_parameters": [
            base.q_lognormal("inner.pk.CL_i", "L/h", "inner.pk.CL", "inner.pk.ETA_CL"),
            base.q_lognormal("inner.pk.V_i", "L", "inner.pk.V", "inner.pk.ETA_V"),
            {"id": "inner.pk.KA_i", "unit": {"symbol": "1/h"}, "expression": p("pk.KA")},
            base.q_lognormal("inner.pd.IC50_i", "mg/L", "inner.pd.IC50", "inner.pd.ETA_IC50"),
            {"id": "inner.pd.R0_i", "unit": {"symbol": "1"},
             "expression": base.ratio(p("pd.KIN"), p("pd.KOUT"))},
            base.q_lognormal("clinical.TB50_i", "h", "clinical.TB50", "clinical.ETA_TB50"),
        ],
        "components": [{
            "kind": "generic_ode", "id": "biomarker-duration-er",
            "compartments": ["inner.pk.central", "inner.pk.depot", "inner.pd.R", "clinical.S"],
            "derivatives": [
                base.minus(absorbed, base.times(base.ratio(cl, v), central)),
                {"op": "negate", "arg": absorbed},
                base.minus(base.times(p("pd.KIN"), inhibition), base.times(p("pd.KOUT"), r)),
                base.times(base.fixed("clinical.KS"), base.minus(target, s)),
            ],
            "dosing": {"mode": "routes", "extravascular": {
                "kind": "direct", "compartment": "inner.pk.depot",
                "shapes": {"instantaneous": True, "finite": False}}},
            "initial_state": {"inner.pd.R": {"source": "individual", "id": "inner.pd.R0_i"}},
        }],
        "endpoints": [
            {"id": "inner.pk.CONC", "component": "biomarker-duration-er",
             "prediction": {"output": {"id": "inner.pk.CP"}},
             "likelihood": {"kind": "proportional_normal", "sigma_prop": "inner.pk.SIGMA_CONC"}},
            {"id": "inner.pd.RESP", "component": "biomarker-duration-er",
             "prediction": {"compartment": {"id": "inner.pd.R"}},
             "likelihood": {"kind": "additive_normal", "sigma_add": "inner.pd.SIGMA_RESP"}},
            {"id": "clinical.SCORE", "component": "biomarker-duration-er",
             "prediction": {"compartment": {"id": "clinical.S"}},
             "likelihood": {"kind": "additive_normal", "sigma_add": "clinical.SIGMA_S"}},
        ],
        "interface": {"outputs": [
            {"id": "inner.pk.CP", "unit": {"symbol": "mg/L"}, "expression": cp},
            {"id": "inner.pd.RESPONSE", "unit": {"symbol": "1"}, "expression": r},
            {"id": "clinical.SCORE", "unit": {"symbol": "1"}, "expression": s},
        ]},
    }
    monolith = {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model,
                "data_bindings": [], "capability_requirements": ["pk.generic_ode"],
                "extensions": {}}
    return with_processed(monolith, "biomarker_duration_er", r, "inner.pd.RESPONSE")


# --- the truth, by scipy ----------------------------------------------------------------------


def subject_parameters(rng):
    eta_cl, eta_v = rng.multivariate_normal([0.0, 0.0], PK_OMEGA)
    eta_pd = rng.normal(0.0, math.sqrt(PD_OMEGA[0][0]), size=2)
    return {"eta": [eta_cl, eta_v, *eta_pd]}


def pk_rates(eta):
    return TRUTH["CL"] * math.exp(eta[0]), TRUTH["V"] * math.exp(eta[1]), TRUTH["KA"]


def lag_of(name, eta):
    """The dose lag: the model's `ALAG exp(ETA_ALAG)` on the lagged composition, else none."""
    return TRUTH["ALAG"] * math.exp(eta[4]) if name == "lagged_auc_driven" else 0.0


def simulate(name, eta, dose_times, amount=DOSE):
    """The system of composition `name` for one subject: a callable `y(t)` of the state on the
    whole time axis, the processed value and the time it becomes available.

    Doses are applied as jumps of the depot; each stretch between doses is one dense solve. The
    processed value is computed from the PK (or response) solution alone, then the downstream
    state is solved with its input 0 before the window closes and the value after it.
    """
    cl, v, ka = pk_rates(eta)
    # Each dose enters at its administration instant: its record time plus the lag.
    lag = lag_of(name, eta)
    dose_times = [t + lag for t in dose_times]

    def upstream_rhs(_, y):
        depot, central = y[0], y[1]
        out = [-ka * depot, ka * depot - cl / v * central]
        if name == "biomarker_duration_er":
            cp = central / v
            ic50 = TRUTH["IC50"] * math.exp(eta[2])
            out.append(TRUTH["KIN"] * (1 - TRUTH["IMAX"] * cp / (ic50 + cp)) - TRUTH["KOUT"] * y[2])
        return out

    def upstream(times_of_doses, until, dose=amount):
        start = [0.0, 0.0] + ([TRUTH["KIN"] / TRUTH["KOUT"]] if name == "biomarker_duration_er"
                              else [])
        pieces, state, t0 = [], np.array(start, dtype=float), 0.0
        doses = sorted(t for t in set(times_of_doses) if t < until)
        for edge in doses + [until]:
            if edge > t0:
                solution = solve_ivp(upstream_rhs, (t0, edge), state, dense_output=True,
                                     rtol=RTOL, atol=ATOL, method="LSODA")
                pieces.append((t0, edge, solution.sol))
                state, t0 = solution.y[:, -1].copy(), edge
            if edge < until:
                state[0] += dose
        return pieces

    def signal(pieces):
        def at(t):
            for a, b, sol in pieces:
                if a <= t <= b:
                    y = sol(t)
                    return y[1] / v if name != "biomarker_duration_er" else y[2]
            raise ValueError(t)
        return at

    horizon = max(DOSING[name][1]) + 1.0
    if name == "cavg_ss_driven":
        # The reference regimen: the subject's first dose every 24 h, run 40 cycles.
        pieces = upstream([24.0 * k for k in range(40)], 40 * 24.0)
        f = signal(pieces)
        value = quad(f, 39 * 24.0, 40 * 24.0, limit=200, epsabs=1e-12, epsrel=1e-12)[0] / 24.0
        available = 0.0
    else:
        pieces = upstream(dose_times, horizon)
        f = signal(pieces)
        if name in ("auc_window_driven", "lagged_auc_driven"):
            # From the first administration to 24 h later, split at the doses inside.
            start = lag
            edges = [start] + [t for t in dose_times if start < t < start + 24.0] + [start + 24.0]
            value = sum(quad(f, a, b, limit=200, epsabs=1e-12, epsrel=1e-12)[0]
                        for a, b in zip(edges, edges[1:]))
            available = start + 24.0
        elif name == "cmax_driven":
            # The peak of the first interval: interior, by bounded minimization of -C.
            result = minimize_scalar(lambda t: -f(t), bounds=(0.0, 12.0), method="bounded",
                                     options={"xatol": 1e-12})
            value = max(-result.fun, f(0.0), f(12.0))
            available = 12.0
        else:
            # Time below the threshold over [0, 72): roots of response - threshold.
            grid = np.linspace(0.0, 72.0, 7201)
            g = [f(t) - THRESHOLD for t in grid]
            roots = [brentq(lambda t: f(t) - THRESHOLD, grid[k], grid[k + 1], xtol=1e-13)
                     for k in range(len(grid) - 1) if g[k] * g[k + 1] < 0]
            inside, last, total = g[0] < 0, 0.0, 0.0
            for root in roots:
                if inside:
                    total += root - last
                last, inside = root, not inside
            if inside:
                total += 72.0 - last
            value = total
            available = 72.0

    def downstream_rhs(t, z):
        u = value if t >= available else 0.0
        if name in ("auc_window_driven", "lagged_auc_driven"):
            auc50 = TRUTH["AUC50"] * math.exp(eta[2])
            return [TRUTH["KM"] * (TRUTH["EMAX_T"] * u / (auc50 + u) - z[0])]
        if name == "biomarker_duration_er":
            tb50 = TRUTH["TB50"] * math.exp(eta[3])
            return [TRUTH["KS"] * (TRUTH["SMAX"] * u / (tb50 + u) - z[0])]
        ec50 = TRUTH["EC50R"] * math.exp(eta[2])
        return [TRUTH["KR"] * (TRUTH["E0R"] + TRUTH["EMAXR"] * u / (ec50 + u) - z[0])]

    main = upstream(dose_times, horizon)

    def upstream_at(t):
        for a, b, sol in main:
            if a <= t <= b:
                return sol(t)
        raise ValueError(t)

    z0 = [TRUTH["E0R"]] if name in ("cmax_driven", "cavg_ss_driven") else [0.0]
    pieces_z = []
    stops = [0.0] + ([available] if 0.0 < available < horizon else []) + [horizon]
    z = np.array(z0, dtype=float)
    for a, b in zip(stops, stops[1:]):
        solution = solve_ivp(downstream_rhs, (a, b), z,
                             dense_output=True, rtol=RTOL, atol=ATOL, method="LSODA")
        pieces_z.append((a, b, solution.sol))
        z = solution.y[:, -1]

    def observed(t):
        x = upstream_at(t)
        zz = next(sol(t) for a, b, sol in pieces_z if a <= t <= b)
        return x, zz
    return observed, value, available, (cl, v)


def endpoints(name):
    return {"auc_window_driven": ["CONC", "TOX"], "lagged_auc_driven": ["CONC", "TOX"],
            "cmax_driven": ["CONC", "RESPONSE"],
            "cavg_ss_driven": ["CONC", "RESPONSE"],
            "biomarker_duration_er": ["CONC", "RESP", "SCORE"]}[name]


def observations(name, observed, v, t):
    x, z = observed(t)
    values = {"CONC": x[1] / v}
    if name == "biomarker_duration_er":
        values["RESP"] = x[2]
        values["SCORE"] = z[0]
    elif name in ("auc_window_driven", "lagged_auc_driven"):
        values["TOX"] = z[0]
    else:
        values["RESPONSE"] = z[0]
    return values


SIGMAS = {"CONC": ("prop", TRUTH["SIGMA_CONC"]), "TOX": ("add", TRUTH["SIGMA_TOX"]),
          "RESPONSE": ("add", TRUTH["SIGMA_R"]), "RESP": ("add", TRUTH["SIGMA_RESP"]),
          "SCORE": ("add", TRUTH["SIGMA_S"])}


def data(name) -> dict:
    rng = np.random.default_rng(SEED + COMPOSITIONS.index(name))
    dose_times, obs_times = DOSING[name]
    records = []
    for k in range(SUBJECTS):
        subject = f"S{k + 1:02d}"
        eta = subject_parameters(rng)["eta"]
        if name == "lagged_auc_driven":
            eta.append(rng.normal(0.0, math.sqrt(OMEGA_ALAG)))
        observed, _, _, (_, v) = simulate(name, eta, dose_times)
        for t in dose_times:
            records.append({"subject": subject, "time": t, "order": 0, "kind": "dose",
                            "administration": "extravascular", "amount": DOSE})
        # A sample due at a dose is taken just before it (a pre-dose trough).
        for t in [t - 0.25 if t in dose_times else t for t in obs_times]:
            for endpoint, value in observations(name, observed, v, t).items():
                kind, sigma = SIGMAS[endpoint]
                noisy = value * (1 + sigma * rng.standard_normal()) if kind == "prop" \
                    else value + sigma * rng.standard_normal()
                records.append({"subject": subject, "time": t, "order": None, "kind": "observation",
                                "endpoint": endpoint, "value": noisy})
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


# --- writing ----------------------------------------------------------------------------------


def composition(root, fixtures, name):
    pid, child, _, _, _, _, _, consumer, port = NODES[name]

    def pinned(namespace, file):
        path = (fixtures / file) if not file.startswith("validation/") else root / file
        return {"namespace": namespace, "semantic_hash": base.semantic_hash(root, path),
                "source": file if file.startswith("validation/")
                else f"validation/model_composition/fixtures/{file}"}

    children = {
        "auc_window_driven": [pinned("pk", "pk_oral_concentration.model.json"),
                              pinned("tox", "cumulative_exposure.model.json")],
        "cmax_driven": [pinned("pk", "pk_oral_concentration.model.json"),
                        pinned("er", "exposure_response.model.json")],
        "cavg_ss_driven": [pinned("pk", "pk_oral_concentration.model.json"),
                           pinned("er", "exposure_response.model.json")],
        "biomarker_duration_er": [
            pinned("inner", "validation/model_composition/flattened/pkpd_biomarker.model.json"),
            pinned("clinical", "clinical_score.model.json")],
        "lagged_auc_driven": [pinned("pk", "pk_oral_lagged.model.json"),
                              pinned("tox", "cumulative_exposure.model.json")],
    }[name]
    document = {"schema_version": "mantra.model-composition/v1alpha2",
                "id": name.replace("_", "-"), "children": children,
                "processing": [node(name)],
                "links": [{"from": {"child": "processing", "port": pid},
                           "to": {"child": consumer, "port": port}}]}
    document["dosing"] = {"child": "inner" if name == "biomarker_duration_er" else "pk"}
    return document


def write(path: Path, document) -> None:
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    fixtures = root / "validation/model_composition/fixtures"
    flattened = root / "validation/model_composition/flattened"
    write(fixtures / "exposure_response.model.json", er_child())
    write(fixtures / "pk_oral_lagged.model.json", lagged_pk_child())
    write(fixtures / "clinical_score.model.json", clinical_child())
    # The nested child: PK and an indirect response, composed (v1alpha2, no processing) and
    # flattened first.
    inner = {"schema_version": "mantra.model-composition/v1alpha2", "id": "pkpd-biomarker",
             "children": [
                 {"namespace": "pk", "semantic_hash": base.semantic_hash(
                     root, fixtures / "pk_oral_concentration.model.json"),
                  "source": "validation/model_composition/fixtures/pk_oral_concentration.model.json"},
                 {"namespace": "pd", "semantic_hash": base.semantic_hash(
                     root, fixtures / "pd_irm.model.json"),
                  "source": "validation/model_composition/fixtures/pd_irm.model.json"}],
             "links": [{"from": {"child": "pk", "port": "CP"}, "to": {"child": "pd", "port": "CP_IN"}}],
             "dosing": {"child": "pk"}}
    write(fixtures / "pkpd_biomarker.composition.json", inner)
    subprocess.run([str(root / "target/release/mantra"), "compose",
                    str(fixtures / "pkpd_biomarker.composition.json"),
                    "--child", f"pk={fixtures / 'pk_oral_concentration.model.json'}",
                    "--child", f"pd={fixtures / 'pd_irm.model.json'}",
                    "--output", str(flattened / "pkpd_biomarker.model.json"),
                    "--record", str(flattened / "pkpd_biomarker.record.json")],
                   check=True, cwd=root)
    write(fixtures / "auc_window_driven_monolith.model.json", auc_window_monolith())
    write(fixtures / "auc_window_driven_clock_monolith.model.json", auc_window_clock_monolith())
    write(fixtures / "cmax_driven_monolith.model.json", er_monolith("cmax_driven", "cmax-driven"))
    write(fixtures / "cavg_ss_driven_monolith.model.json",
          er_monolith("cavg_ss_driven", "cavg-ss-driven"))
    write(fixtures / "biomarker_duration_er_monolith.model.json", nested_monolith())
    write(fixtures / "lagged_auc_driven_monolith.model.json", lagged_monolith())
    for name in COMPOSITIONS:
        write(fixtures / f"{name}.composition.json", composition(root, fixtures, name))
        write(fixtures / f"{name}.events.json", data(name))
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
