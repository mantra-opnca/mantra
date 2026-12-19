#!/usr/bin/env python3
"""Port FeRx's three exact-Laplace anchor fixtures (issue #23, Tier 1) into MANTRA artifacts.

Needs a FeRx checkout at the pinned commit: FERX_CHECKOUT=/path generate_ferx_tier1.py REPO_ROOT.
The upstream .ferx files and data/warfarin.csv are MIT (ferx-core LICENSE) and are copied
verbatim with their SHA-256 recorded in each mapping.json.
Cases: warfarin_laplace (analytical), warfarin_ode_laplace (generic_ode), and
warfarin_block_omega_laplace (dense omega).
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PIN = "4a9510fedd1b99a809cd037e2af4b9020a58a778"
root = Path(sys.argv[1])
ck = Path(os.environ["FERX_CHECKOUT"])
head = subprocess.run(["git", "-C", str(ck), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == PIN, f"FeRx checkout is at {head}, expected {PIN}"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
unit = {"symbol": "1"}

INIT = {"TVCL": 0.2, "TVV": 10.0, "TVKA": 1.5, "PROP_ERR": 0.02}
DIAG = [[0.09, 0, 0], [0, 0.04, 0], [0, 0, 0.30]]
BLOCK = [[0.09, 0.02, 0.01], [0.02, 0.04, 0.01], [0.01, 0.01, 0.30]]
PERT = {"TVCL": 0.26, "TVV": 8.5, "TVKA": 1.2, "PROP_ERR": 0.05}
PERT_DIAG = [[0.12, 0, 0], [0, 0.06, 0], [0, 0, 0.2]]
PERT_BLOCK = [[0.12, 0.03, 0.01], [0.03, 0.06, 0.02], [0.01, 0.02, 0.2]]


U = {"CL": {"symbol": "L/h"}, "V": {"symbol": "L"}, "KA": {"symbol": "1/h"}}


def individual(name, expr_id, unit_sym):
    return {"id": f"{name}_i", "unit": U[name], "expression": {"op": "multiply", "args": [
        {"op": "fixed", "id": expr_id}, {"op": "exp", "arg": {"op": "random_effect", "id": f"ETA_{name}"}}]}}


def model(ode):
    ind = lambda n, p: individual(n, p, "1")  # noqa: E731
    if ode:
        iv = lambda i: {"op": "individual", "id": i}  # noqa: E731
        st = lambda i: {"op": "state", "id": i}  # noqa: E731
        # Same state convention as FeRx's ODE fixture: Depot is an amount, Central a concentration.
        comp = {"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"], "derivatives": [
            {"op": "negate", "arg": {"op": "multiply", "args": [iv("KA_i"), st("Depot")]}},
            {"op": "subtract",
             "left": {"op": "divide", "numerator": {"op": "multiply", "args": [iv("KA_i"), st("Depot")]}, "denominator": iv("V_i")},
             "right": {"op": "multiply", "args": [{"op": "divide", "numerator": iv("CL_i"), "denominator": iv("V_i")}, st("Central")]}}],
            "dosing": {"mode": "direct", "dose_compartment": "Depot"}}
        prediction = {"compartment": {"id": "Central"}}
        caps = ["pk.generic_ode", "route.extravascular_first_order", "iiv.lognormal"]
    else:
        comp = {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                "clearance": "CL_i", "volume": "V_i", "absorption_rate": "KA_i"}
        prediction = "central_concentration"
        caps = ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "ferx-warfarin-laplace",
            "parameters": [
                {"id": "TVCL", "value": INIT["TVCL"], "unit": U["CL"], "domain": "positive", "role": "structural"},
                {"id": "TVV", "value": INIT["TVV"], "unit": U["V"], "domain": "positive", "role": "structural"},
                {"id": "TVKA", "value": INIT["TVKA"], "unit": U["KA"], "domain": "positive", "role": "structural"},
                {"id": "PROP_ERR", "value": INIT["PROP_ERR"], "unit": unit, "domain": "nonnegative", "role": "residual"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": DIAG}],
            "individual_parameters": [ind("CL", "TVCL"), ind("V", "TVV"), ind("KA", "TVKA")],
            "components": [comp],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP_ERR"}}]},
        "data_bindings": [], "capability_requirements": caps, "extensions": {}}


def events(csv_path, admin):
    recs, row = [], 0
    for r in csv.DictReader(open(csv_path)):
        sid, t = r["ID"], float(r["TIME"])
        if r["EVID"] == "1":
            recs.append({"subject": sid, "time": t, "order": 0, "source_row": row, "kind": "dose",
                         "administration": admin, "amount": float(r["AMT"])})
        else:
            assert r["MDV"] == "0" and r["DV"] != "."
            recs.append({"subject": sid, "time": t, "order": None, "source_row": row, "kind": "observation",
                         "value": float(r["DV"])})
        row += 1
    return {"schema_version": "mantra.events/v1alpha5", "records": recs}


def points(block):
    om, pom = (BLOCK, PERT_BLOCK) if block else (DIAG, PERT_DIAG)
    out = []
    for pid, th, omega, eta in [("init_eta0", INIT, om, "zero"), ("init_mode", INIT, om, "mode"),
                                ("perturbed_eta0", PERT, pom, "zero"), ("perturbed_mode", PERT, pom, "mode")]:
        out.append({"id": pid, "eta": eta,
                    "mantra": {"parameters": {"TVCL": th["TVCL"], "TVV": th["TVV"], "TVKA": th["TVKA"],
                                              "PROP_ERR": th["PROP_ERR"]}, "covariance": omega},
                    "ferx": {"theta": [th["TVCL"], th["TVV"], th["TVKA"]], "omega": omega,
                             "sigma": [th["PROP_ERR"]], "eta": eta, "agq_nodes": [3, 5, 9]}})
    return out


# (case, upstream fixture, ode, block, tight_ode_tolerance, gated)
CASES = [("warfarin_laplace", "warfarin_laplace", False, False, False, True),
         ("warfarin_ode_laplace", "warfarin_ode_laplace", True, False, True, True),
         ("warfarin_ode_laplace_as_shipped", "warfarin_ode_laplace", True, False, False, False),
         ("warfarin_block_omega_laplace", "warfarin_block_omega_laplace", False, True, False, True)]
data_src = ck / "data/warfarin.csv"
for name, fixture, ode, block, tight, gated in CASES:
    case = root / "validation/ferx/cases" / name
    (case / "mantra").mkdir(parents=True, exist_ok=True)
    (case / "ferx").mkdir(parents=True, exist_ok=True)
    src = ck / f"plans/laplace-sensitivity-speed/{fixture}.ferx"
    text = src.read_text()
    if tight:
        # Declared modification: the verbatim file sets no ODE tolerance, so FeRx would integrate at
        # its default ode_reltol/ode_abstol (1e-4/1e-6 at 4a9510fe and at f636379), looser than
        # MANTRA's fixed 1e-8, and the gate would measure solver tolerance, not the objective. At
        # f636379 the affine warfarin ODE takes FeRx's exact linear route (`ode_method = auto`), so
        # neither tolerance enters it; the cases keep 4a9510fe's files. The as-shipped arm keeps
        # the verbatim file.
        assert "[fit_options]" in text
        text = text.rstrip("\n") + "\n  ode_reltol  = 1e-11\n  ode_abstol  = 1e-13\n"
    (case / "ferx/model.ferx").write_bytes(text.encode())
    shutil.copy(data_src, case / "ferx/data.csv")
    (case / "mantra/model.template.json").write_bytes((json.dumps(model(ode), indent=2) + "\n").encode())
    (case / "mantra/events.json").write_bytes((json.dumps(events(data_src, "iv" if ode else "extravascular"), indent=2) + "\n").encode())
    (case / "points.json").write_bytes((json.dumps(points(block), indent=2) + "\n").encode())
    mapping = {
        "case": name, "tier": 1, "gated": gated, "tolerance_class": "ode" if ode else "default",
        "ferx_modification": "ode_reltol=1e-11, ode_abstol=1e-13 appended to [fit_options]; verbatim file hash is under upstream.files" if tight else "none (verbatim upstream file)",
        "upstream": {"repo": "FeRx-NLME/ferx-core", "commit": PIN, "license": "MIT (ferx-core LICENSE)",
                     "files": {f"plans/laplace-sensitivity-speed/{fixture}.ferx": sha(src), "data/warfarin.csv": sha(data_src)}},
        "mantra_artifacts": {"model_template": "mantra/model.template.json", "events": "mantra/events.json"},
        "ferx_artifacts": {"model": "ferx/model.ferx", "data": "ferx/data.csv"},
        "parameters": [
            {"name": "TVCL", "natural_scale": "log", "unit": "L/h", "mantra": "TVCL", "ferx": {"theta": 0}},
            {"name": "TVV", "natural_scale": "log", "mantra": "TVV", "ferx": {"theta": 1}},
            {"name": "TVKA", "natural_scale": "log", "mantra": "TVKA", "ferx": {"theta": 2}},
            {"name": "PROP_ERR", "form": "sd", "mantra": "PROP_ERR", "ferx": {"sigma": 0}}],
        "omega": {"form": "variance/covariance", "random_effect_order": ["ETA_CL", "ETA_V", "ETA_KA"],
                  "structure": "dense (block_omega lower triangle row-wise, entries are covariances)" if block else "diagonal",
                  "ferx_omega_order": ["ETA_CL", "ETA_V", "ETA_KA"]},
        "residual_error": "proportional: sd = PROP_ERR * pred (FeRx proportional(SD) / MANTRA proportional_normal)",
        "record_mapping": {"observation": "EVID=0, MDV=0, numeric DV -> observation", "dose": "EVID=1 CMT=1 AMT -> amount into the depot (MANTRA: extravascular event on the analytical kernel; bolus `iv` event with dose_compartment=Depot on generic_ode, which rejects extravascular events)",
                           "missing": "none in this dataset", "censored": "none", "excluded": "none", "aggregate": "none"},
        "event_semantics": "single oral dose at t=0 per subject; no lag/ADDL/SS/reset/occasions; RATE=0",
        "covariates": "none",
        "ode": "FeRx ode() with concentration-valued central state; MANTRA generic_ode with amount states and prediction central/V (diffsol default policy)" if ode else "analytical one-compartment first-order absorption in both tools",
        "objective": {"objective_id": "laplace_exact_hessian_n1", "normalization": {
            "mantra": "full negative log joint density, all 2*pi constants included",
            "ferx": "drops (n_obs+q)/2*log(2*pi) per subject in Q and n_obs/2*log(2*pi) in the Laplace total"}},
        "constructs": {"exact": ["structure", "omega", "sigma", "events", "objective"], "transformed": [], "unsupported": [], "rejected": []},
    }
    (case / "mapping.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
    print("wrote", case)
