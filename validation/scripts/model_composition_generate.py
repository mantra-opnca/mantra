#!/usr/bin/env python3
"""Fixtures and data for `validation/model_composition/` (issue #34).

The models are written here directly, never by `mantra compose`: they are the oracles the
composition evidence compares the flattener against. The data are drawn from the models' closed
forms with numpy, sharing nothing with the engine.

Usage: python3 validation/scripts/model_composition_generate.py ROOT
"""

from __future__ import annotations

import json
import math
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


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    fixtures = root / "validation" / "model_composition" / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    for name, document in {**models(), **data()}.items():
        (fixtures / name).write_text(json.dumps(document, indent=2) + "\n")
        print(f"wrote {fixtures / name}")


if __name__ == "__main__":
    main()
