#!/usr/bin/env python3
"""Generates issue #190 RQ3's heavy_tail-generated datasets.

Same N=150 one-compartment oral design, truth, Omega, and residual model as the #110
truth-recovery study (reusing its helpers), but the CL random effect is generated through
`heavy_tail` itself -- `T(z) = z*|z|^nu` (Petersson et al. 2009 Eq. 3) -- at `nu = 0.36` (the
#110 fitted value, inside the non-C^2 range `0 < nu < 1`) and `nu = 1.5` (C^2 range). A failure
that persists when heavy_tail is the true generating family points at the transform, not at
misspecification. Writes, per dataset, the events, the truth model at the generating
parameters, and the #110-style perturbed start (initial CL/V/Ka/Omega/residual, `nu = 0.3`),
under `validation/random_effect_transforms/heavy_tail_inner/fixtures/`.

`heavy_tail` is no longer a supported `random_effect_transforms` kind (issue #190 RQ3 gate), so
the models carry it in composed form: `CL_i = CL * exp(ETA_CL * exp(NU * log(max(abs(ETA_CL),
1e-6))))`, exactly what the removed primitive evaluated.
"""

import importlib.util
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SPEC = importlib.util.spec_from_file_location(
    "truth_recovery",
    ROOT / "validation" / "scripts" / "generate_random_effect_transforms_truth_recovery.py",
)
base = importlib.util.module_from_spec(SPEC)
sys.argv = [sys.argv[0], str(ROOT)]
SPEC.loader.exec_module(base)

OUT = ROOT / "validation" / "random_effect_transforms" / "heavy_tail_inner" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    {"name": "htt_nu_0p36", "nu": 0.36, "seed": 20260931},
    {"name": "htt_nu_1p5", "nu": 1.5, "seed": 20260932},
]
START_NU = 0.3


def heavy_tail_forward(z, nu):
    return z * abs(z) ** nu


def composed_htt(eta):
    return {
        "op": "multiply",
        "args": [
            eta,
            {
                "op": "exp",
                "arg": {
                    "op": "multiply",
                    "args": [
                        {"op": "fixed", "id": "ETA_CL_NU"},
                        {
                            "op": "log",
                            "arg": {
                                "op": "max",
                                "left": {"op": "abs", "arg": eta},
                                "right": {"op": "constant", "value": 1e-6},
                            },
                        },
                    ],
                },
            },
        ],
    }


def htt_package(identifier, parameters, omega, residual, nu):
    """`base.package` with `heavy_tail` on ETA_CL in composed form (see module docstring)."""
    document = base.package(identifier, parameters, omega, residual, None)
    model = document["scientific_model"]
    model["parameters"].append(
        {
            "id": "ETA_CL_NU",
            "value": nu,
            "unit": {"symbol": "1"},
            "domain": {"greater_than": {"lower": -1.0}},
            "role": "structural",
        }
    )
    clearance = next(p for p in model["individual_parameters"] if p["id"] == "CL_i")
    clearance["expression"] = {
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": composed_htt({"op": "random_effect", "id": "ETA_CL"})},
        ],
    }
    return document


def write(path, document):
    path.write_bytes((json.dumps(document, indent=2) + "\n").encode())


for dataset in DATASETS:
    name, nu = dataset["name"], dataset["nu"]
    rng = random.Random(dataset["seed"])
    records = []
    source_row = 0
    raw_etas_cl = []
    for subject_index in range(1, base.SUBJECT_COUNT + 1):
        subject = f"hti-{name}-{subject_index:03d}"
        eta = base.sample_mvn(rng, base.OMEGA)
        raw_etas_cl.append(eta[0])
        cl = base.TRUTH["cl"] * math.exp(heavy_tail_forward(eta[0], nu))
        v = base.TRUTH["v"] * math.exp(eta[1])
        ka = base.TRUTH["ka"] * math.exp(eta[2])
        records.append(
            {
                "subject": subject,
                "time": 0.0,
                "order": 0,
                "source_row": source_row,
                "kind": "dose",
                "administration": "extravascular",
                "amount": 100.0,
            }
        )
        source_row += 1
        for time in base.TIMES:
            prediction = base.concentration(time, cl, v, ka)
            noise = rng.gauss(0.0, 1.0) * math.sqrt(base.residual_variance(base.RESIDUAL, prediction))
            records.append(
                {
                    "subject": subject,
                    "time": time,
                    "order": None,
                    "source_row": source_row,
                    "kind": "observation",
                    "value": round(max(1e-6, prediction + noise), 8),
                }
            )
            source_row += 1
    write(
        OUT / f"{name}.events.json",
        {
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
        },
    )
    write(
        OUT / f"{name}.truth.model.json",
        htt_package(f"{name}-truth", base.TRUTH, base.OMEGA, base.RESIDUAL, nu),
    )
    write(
        OUT / f"{name}.start.model.json",
        htt_package(f"{name}-start", base.INITIAL, base.INITIAL_OMEGA, base.INITIAL_RESIDUAL, START_NU),
    )
    write(OUT / f"{name}.truth.json", {"generator": {"kind": "heavy_tail", "nu": nu}, "raw_etas_cl": raw_etas_cl})
    print(f"Wrote {name} (nu={nu})")
