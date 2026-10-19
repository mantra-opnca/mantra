#!/usr/bin/env python3
"""Generate the synthetic Omega-scale sweep datasets for the DampedNewton high-omega spike (#190).

Ordinary identity one-compartment oral model (no random_effect_transforms), 150 subjects with the
same design as the #110 `shash_kurtosis_only` study (one 100 mg dose, eight observations). Two
datasets are written, differing only in the generating raw Omega_CL: 0.09 (much smaller than the
largest model prior in the sweep) and 3.26 (matched to the failing #190 base point). The spike
example re-scales the model's Omega over the sweep grid, so only one model file is needed.
"""

import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation" / "damped_newton_high_omega_spike" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)

SUBJECTS = 150
TIMES = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
TRUTH = {"cl": 4.55, "v": 20.16, "ka": 1.28}
RESIDUAL = {"sigma_add": 0.0224, "sigma_prop": 0.0579}
OMEGA_V, OMEGA_KA = 0.0476, 0.0635
SEED = 20260918


def concentration(time, eta):
    cl = TRUTH["cl"] * math.exp(eta[0])
    v = TRUTH["v"] * math.exp(eta[1])
    ka = TRUTH["ka"] * math.exp(eta[2])
    k = cl / v
    return 100.0 * ka / (v * (ka - k)) * (math.exp(-k * time) - math.exp(-ka * time))


def model(omega_cl):
    def fixed(name):
        return {"op": "fixed", "id": name}

    def individual(name, unit, base, eta):
        return {
            "id": name,
            "unit": {"symbol": unit},
            "expression": {
                "op": "multiply",
                "args": [fixed(base), {"op": "exp", "arg": {"op": "random_effect", "id": eta}}],
            },
        }

    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "damped-newton-omega-sweep",
            "parameters": [
                {"id": "CL", "value": TRUTH["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUTH["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": TRUTH["ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": RESIDUAL["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": RESIDUAL["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [
                {
                    "id": "IIV",
                    "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                    "covariance": [[omega_cl, 0.0, 0.0], [0.0, OMEGA_V, 0.0], [0.0, 0.0, OMEGA_KA]],
                }
            ],
            "individual_parameters": [
                individual("CL_i", "L/h", "CL", "ETA_CL"),
                individual("V_i", "L", "V", "ETA_V"),
                individual("Ka_i", "1/h", "Ka", "ETA_KA"),
            ],
            "components": [
                {
                    "kind": "one_compartment_linear",
                    "id": "PK",
                    "administration": "extravascular_first_order",
                    "clearance": "CL_i",
                    "volume": "V_i",
                    "absorption_rate": "Ka_i",
                }
            ],
            "endpoints": [
                {
                    "id": "DV",
                    "component": "PK",
                    "prediction": "central_concentration",
                    "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
                }
            ],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"],
        "extensions": {"validation_role": "damped_newton_omega_sweep"},
    }


def events(omega_cl, seed):
    rng = random.Random(seed)
    records, row = [], 0
    for index in range(1, SUBJECTS + 1):
        subject = f"sweep-{index:03d}"
        eta = [
            rng.gauss(0.0, math.sqrt(omega_cl)),
            rng.gauss(0.0, math.sqrt(OMEGA_V)),
            rng.gauss(0.0, math.sqrt(OMEGA_KA)),
        ]
        records.append(
            {"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose", "administration": "extravascular", "amount": 100.0}
        )
        row += 1
        for time in TIMES:
            prediction = concentration(time, eta)
            sd = math.sqrt(RESIDUAL["sigma_add"] ** 2 + (RESIDUAL["sigma_prop"] * prediction) ** 2)
            value = max(1e-6, prediction + rng.gauss(0.0, 1.0) * sd)
            records.append(
                {"subject": subject, "time": time, "order": None, "source_row": row, "kind": "observation", "value": round(value, 8)}
            )
            row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    }


(OUT / "sweep.model.json").write_bytes((json.dumps(model(0.09), indent=2) + "\n").encode())
for label, omega_cl, seed in [("data_omega_0p09", 0.09, SEED), ("data_omega_3p26", 3.26, SEED + 1)]:
    (OUT / f"sweep_{label}.events.json").write_bytes((json.dumps(events(omega_cl, seed), indent=2) + "\n").encode())
print("wrote", OUT)
