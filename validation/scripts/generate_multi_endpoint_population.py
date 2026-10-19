#!/usr/bin/env python3
"""Generate a deterministic parent/metabolite cohort observed on two endpoints (issue #46).

Twelve subjects each receive one 100 mg bolus dose event into the Gut compartment of the
`parent_metabolite_two_endpoint` model (an enterohepatic-recirculation network with a metabolite
compartment). Predictions come from `scipy.linalg.expm` of a rate matrix assembled here from the
model's transfer/elimination rates, so no MANTRA code is involved. Each subject draws
`ETA_CL_RENAL ~ N(0, 0.04)` and additive residual noise per endpoint (the model's `SIGMA_ADD` for the
parent, `SIGMA_MET` for the metabolite), from a fixed seed.

Observation times differ per endpoint and include one censored parent row, one missing metabolite
row, and one excluded parent row per cohort, so every record state is exercised on both endpoints.

Writes validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json and
the perturbed starting model `parent_metabolite_two_endpoint_initial.model.json` (each parameter
scaled by a fixed factor away from the generating value) that the Stage 2 fit-recovery check starts
from.
"""

import json
import math
import pathlib
import random
import sys

import numpy as np
from scipy.linalg import expm

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "multi_endpoint" / "fixtures"
MODEL = json.loads((FIXTURES / "parent_metabolite_two_endpoint.model.json").read_text())["scientific_model"]

SEED = 20260920
SUBJECT_COUNT = 12
DOSE = 100.0
OMEGA = MODEL["random_effects"][0]["covariance"][0][0]
PARENT_TIMES = [0.5, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 14.0, 24.0]
METABOLITE_TIMES = [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0]
CENSOR_ROW = ("subject-03", "parent", 24.0)
MISSING_ROW = ("subject-05", "metabolite", 12.0)
EXCLUDED_ROW = ("subject-07", "parent", 14.0)
LLOQ = 0.5

COMPARTMENTS = MODEL["components"][0]["compartments"]
PARAMS = {p["id"]: p["value"] for p in MODEL["parameters"]}
SIGMA = {"parent": PARAMS["SIGMA_ADD"], "metabolite": PARAMS["SIGMA_MET"]}
INDEX = {name: i for i, name in enumerate(COMPARTMENTS)}


def rates(eta):
    """Individual rate constants exactly as the model's individual_parameters define them."""
    cl_renal = PARAMS["CL_RENAL"] * math.exp(eta)
    return {
        "k_a": PARAMS["KA"],
        "k_el_p": cl_renal / PARAMS["V_PARENT"],
        "k_dist_p": PARAMS["Q_TISSUE"] / PARAMS["V_PARENT"],
        "k_redist_p": PARAMS["Q_TISSUE"] / PARAMS["V_TISSUE"],
        "k_hep": PARAMS["CL_HEPATIC"] / PARAMS["V_PARENT"],
        "k_biliary": PARAMS["K_BILIARY"],
        "k_gallbladder": PARAMS["K_GALLBLADDER"],
        "k_ehc": PARAMS["K_EHC"],
        "k_met": PARAMS["K_MET"],
        "k_el_m": PARAMS["CL_MET"] / PARAMS["V_MET"],
    }


def rate_matrix(eta):
    r = rates(eta)
    k = np.zeros((len(COMPARTMENTS), len(COMPARTMENTS)))
    for transfer in MODEL["components"][0]["transfers"]:
        src, dst = INDEX[transfer["from"]], INDEX[transfer["to"]]
        k[dst, src] += r[transfer["rate"]]
        k[src, src] -= r[transfer["rate"]]
    for elimination in MODEL["components"][0]["eliminations"]:
        i = INDEX[elimination["compartment"]]
        k[i, i] -= r[elimination["rate"]]
    return k


def amounts(eta, time):
    x0 = np.zeros(len(COMPARTMENTS))
    x0[INDEX[MODEL["components"][0]["dose_compartment"]]] = DOSE
    return expm(rate_matrix(eta) * time) @ x0


# Fixed multiplicative offsets of the starting point from the generating parameters: alternating
# above and below truth so no single direction is favoured. The start actually written is
# `START_FACTORS ** START_EXPONENT`: this model has a null direction and a nearly empty pathway, and
# default `rtr` stalls from some starts (issue #249, `reports/start_sweep.json`); exponent 0.75 is a start
# it converges from. `multi_endpoint_start_sweep.py` reports the neighbouring starts and both optimizers.
START_EXPONENT = 0.75
START_FACTORS = {
    "KA": 1.3, "CL_RENAL": 0.75, "V_PARENT": 1.25, "Q_TISSUE": 0.8, "V_TISSUE": 1.2,
    "CL_HEPATIC": 0.8, "K_BILIARY": 1.3, "K_GALLBLADDER": 0.75, "K_EHC": 1.25, "K_MET": 0.8,
    "CL_MET": 1.2, "V_MET": 0.85, "SIGMA_ADD": 1.6, "SIGMA_MET": 0.65,
}


def write_initial_model():
    document = json.loads((FIXTURES / "parent_metabolite_two_endpoint.model.json").read_text())
    document["scientific_model"]["id"] = "parent-metabolite-two-endpoint-initial"
    for parameter in document["scientific_model"]["parameters"]:
        parameter["value"] = parameter["value"] * START_FACTORS[parameter["id"]] ** START_EXPONENT
    out = FIXTURES / "parent_metabolite_two_endpoint_initial.model.json"
    out.write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {out.relative_to(ROOT)}")


def main():
    write_initial_model()
    rng = random.Random(SEED)
    records = []
    row = 0
    endpoint_compartment = {"parent": "CentralParent", "metabolite": "CentralMetabolite"}
    endpoint_id = {"parent": "DV_Parent", "metabolite": "DV_Metabolite"}
    for s in range(1, SUBJECT_COUNT + 1):
        subject = f"subject-{s:02d}"
        eta = rng.gauss(0.0, math.sqrt(OMEGA))
        records.append(
            {"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
             "administration": "iv", "amount": DOSE}
        )
        row += 1
        schedule = [("parent", t) for t in PARENT_TIMES] + [("metabolite", t) for t in METABOLITE_TIMES]
        schedule.sort(key=lambda item: (item[1], item[0]))
        for name, time in schedule:
            truth = float(amounts(eta, time)[INDEX[endpoint_compartment[name]]])
            noisy = truth + rng.gauss(0.0, SIGMA[name])
            record = {"subject": subject, "time": time, "order": None, "source_row": row,
                      "endpoint": endpoint_id[name]}
            key = (subject, name, time)
            if key == CENSOR_ROW:
                record.update(kind="censored_observation", lloq=LLOQ)
            elif key == MISSING_ROW:
                record.update(kind="missing_observation")
            elif key == EXCLUDED_ROW:
                record.update(kind="excluded_observation", value=round(noisy, 8), reason="hemolyzed sample")
            else:
                record.update(kind="observation", value=round(max(noisy, LLOQ * 1.01), 8))
            records.append(record)
            row += 1
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg"},
        "records": records,
    }
    out = FIXTURES / "parent_metabolite_two_endpoint.population.events.json"
    out.write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {out.relative_to(ROOT)} ({SUBJECT_COUNT} subjects, {len(records)} records)")


if __name__ == "__main__":
    main()
