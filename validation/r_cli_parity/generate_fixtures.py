#!/usr/bin/env python3
"""Fixtures the R/CLI parity study needs and no other study commits (issue #43).

- `group_chain.model.json` / `group_chain.events.json`: a two-tier group chain (SITE nested in
  STUDY) for the group-chain fit's path, which no committed model reaches. It has the structure of
  `crates/mantra-fit/tests/support/group_chain.rs`, at 3 studies x 2 sites x 3 subjects, with
  observations from a fixed-seed generator so the file is reproducible.
- `simultaneous.stage-request.json`: a `compose-stage` request for the one mode that needs no
  upstream fit.
- `oral.evaluation-point.json`: an `evaluate-point` point of the oral fixture (issue #248).
- `oral.prior-policy.json`: a `prior policy` request on the oral fixture's prior (issue #383).

    python3 validation/r_cli_parity/generate_fixtures.py [ROOT] [--check]
"""

import argparse
import json
import math
from pathlib import Path

CL, V, SIGMA_ADD = 5.0, 20.0, 0.3
OMEGA_VAR, SITE_VAR, STUDY_VAR = 0.04, 0.03, 0.09
STUDIES, SITES_PER_STUDY, SUBJECTS_PER_SITE = 3, 2, 3
SAMPLE_TIMES = (0.5, 1.0, 4.0)
DOSE = 100.0


class Rng:
    """A 64-bit linear congruential generator with Box-Muller normals."""

    def __init__(self, seed):
        self.state = seed

    def uniform(self):
        self.state = (6364136223846793005 * self.state + 1442695040888963407) % 2**64
        return ((self.state >> 11) + 0.5) / 2**53

    def normal(self):
        u1, u2 = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def parameter(identifier, value, unit, domain, role):
    return {"id": identifier, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def effect(identifier):
    return {"op": "random_effect", "id": identifier}


def model():
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "r-cli-parity-group-chain",
            "parameters": [
                parameter("CL", CL, "L/h", "positive", "structural"),
                parameter("V", V, "L", "positive", "structural"),
                parameter("SIGMA_ADD", SIGMA_ADD, "mg/L", "nonnegative", "residual"),
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA_VAR]]},
                {
                    "id": "IOG_SITE",
                    "effects": ["KAPPA_SITE"],
                    "covariance": [[SITE_VAR]],
                    "level": {"group": {"covariate": "SITE", "parent": "STUDY"}},
                },
                {
                    "id": "IOG_STUDY",
                    "effects": ["KAPPA_STUDY"],
                    "covariance": [[STUDY_VAR]],
                    "level": {"group": {"covariate": "STUDY"}},
                },
            ],
            "individual_parameters": [
                {
                    "id": "CL_i",
                    "unit": {"symbol": "L/h"},
                    "expression": {
                        "op": "multiply",
                        "args": [
                            {"op": "fixed", "id": "CL"},
                            {
                                "op": "exp",
                                "arg": {
                                    "op": "add",
                                    "args": [effect("ETA_CL"), effect("KAPPA_SITE"), effect("KAPPA_STUDY")],
                                },
                            },
                        ],
                    },
                },
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [
                {
                    "kind": "one_compartment_linear",
                    "id": "PK",
                    "administration": "iv_bolus",
                    "clearance": "CL_i",
                    "volume": "V_i",
                }
            ],
            "endpoints": [
                {
                    "id": "DV",
                    "component": "PK",
                    "prediction": "central_concentration",
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
                }
            ],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def events():
    rng = Rng(20261016)
    records, sites = [], []
    row = 0

    def record(subject, time, kind, **fields):
        nonlocal row
        entry = {"subject": subject, "time": time, "order": None, "source_row": row, "kind": kind, **fields}
        row += 1
        records.append(entry)

    for study in range(STUDIES):
        study_label = f"T{study}"
        kappa_study = math.sqrt(STUDY_VAR) * rng.normal()
        for site_in_study in range(SITES_PER_STUDY):
            site_label = f"T{study}S{site_in_study}"
            sites.append(site_label)
            kappa_site = math.sqrt(SITE_VAR) * rng.normal()
            for member in range(SUBJECTS_PER_SITE):
                subject = f"t{study}s{site_in_study}m{member}"
                cl = CL * math.exp(math.sqrt(OMEGA_VAR) * rng.normal() + kappa_site + kappa_study)
                record(subject, 0.0, "covariate_value", value=site_label, covariate="SITE")
                record(subject, 0.0, "covariate_value", value=study_label, covariate="STUDY")
                record(subject, 0.0, "dose", administration="iv", amount=DOSE)
                for time in SAMPLE_TIMES:
                    prediction = DOSE / V * math.exp(-cl / V * time)
                    value = max(prediction + SIGMA_ADD * rng.normal(), 0.01)
                    record(subject, time, "observation", value=round(value, 6))
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
        "covariates": [
            {"id": "SITE", "value": {"type": "categorical", "levels": sites},
             "missingness": {"policy": "forbidden"}},
            {"id": "STUDY", "value": {"type": "categorical", "levels": [f"T{s}" for s in range(STUDIES)]},
             "missingness": {"policy": "forbidden"}},
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fixtures = Path(args.root) / "validation" / "r_cli_parity" / "fixtures"
    documents = {
        "group_chain.model.json": model(),
        "group_chain.events.json": events(),
        "simultaneous.stage-request.json": {
            "schema_version": "mantra.composition-stage/v1alpha1",
            "mode": "simultaneous",
        },
        # `evaluate-point` (issue #248) on the oral fixture, away from its declared values.
        "oral.evaluation-point.json": {
            "schema_version": "mantra.evaluation-point/v1alpha1",
            "parameters": {"CL": 4.4, "SIGMA_PROP": 0.12},
            "covariance": [[0.1, 0.02, 0.0], [0.02, 0.08, 0.0], [0.0, 0.0, 0.15]],
            "eta": "mode",
        },
        # `prior policy` (issue #383): weaken the correlated V/Ka block, release CL and hold the
        # residual SD, which writes a held-parameter request beside the derived prior.
        "oral.prior-policy.json": {
            "schema_version": "mantra.prior-policy/v1alpha1",
            "label": "weaken V and Ka, release CL, hold SIGMA_ADD",
            "steps": [
                {"kind": "weaken", "parameters": ["V", "Ka"], "precision_multiplier": 0.25},
                {"kind": "release", "parameters": ["CL"]},
                {"kind": "hold", "parameters": ["SIGMA_ADD"]},
            ],
        },
    }
    stale = []
    for name, document in documents.items():
        text = json.dumps(document, indent=2) + "\n"
        path = fixtures / name
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
        else:
            fixtures.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
    if stale:
        raise SystemExit(f"stale r_cli_parity fixtures: {', '.join(stale)}; rerun generate_fixtures.py")


if __name__ == "__main__":
    main()
