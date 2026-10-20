#!/usr/bin/env python3
"""Generate reproducible multi-tier PK models and datasets for population optimizer scaling benchmarks (Issue #75).

Features:
- 5 parameter dimension tiers isolating fixed, random, and residual effect scaling:
    * Tier 1: 1-compartment additive (p=3, q=1, dim(Omega)=1, r=1, total D=5)
    * Tier 2: 1-compartment combined (p=3, q=2, dim(Omega)=3, r=2, total D=8)
    * Tier 3: 1-compartment full IIV (p=3, q=3, dim(Omega)=6, r=2, total D=11)
    * Tier 4: 2-compartment mammillary (p=5, q=3, dim(Omega)=6, r=2, total D=13)
    * Tier 5: 3-compartment mammillary (p=7, q=4, dim(Omega)=10, r=2, total D=19) — added for
      issue #89 round 2's unconfounded higher-dimension read; not consumed by
      optimizer_scaling_benchmark.rs (issue #75) unless a future round adds it there too.
- 16 subjects with repeated extravascular doses (t=0, 24 h) and rich multi-phase PK sampling
  (absorption, distribution alpha, disposition beta, terminal elimination gamma).
- Uses MANTRA's native deterministic simulation engine (`mantra simulate --seed ... --with-variability`)
  to ensure 100% scientific fidelity and exact compatibility with the model grammar.
"""

import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES_DIR = ROOT / "validation" / "optimizer_scaling" / "fixtures"
FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260906
NUM_SUBJECTS = 16
DOSE_AMOUNT = 100.0
OBS_TIMES = [
    0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.9, 25.0, 48.0, 72.0
]


def build_cov_matrix(dim, diag_vals, cov_cl_v=0.018):
    mat = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        mat[i][i] = diag_vals[i]
    if dim >= 2 and cov_cl_v != 0.0:
        mat[0][1] = cov_cl_v
        mat[1][0] = cov_cl_v
    return mat


TIERS = {
    1: {
        "name": "tier1_1cmt_add",
        "description": "1-compartment extravascular (p=3 fixed, q=1 random, r=1 residual -> D=5)",
        "fixed_truth": {"CL": 1.8, "V": 16.0, "Ka": 1.0},
        "fixed_init":  {"CL": 2.1, "V": 14.0, "Ka": 0.85},
        "omega_diag_truth": [0.09],
        "omega_diag_init":  [0.11],
        "effects": ["ETA_CL"],
        "sigma_truth": {"SIGMA_ADD": 0.08},
        "sigma_init":  {"SIGMA_ADD": 0.10},
        "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "kind": "one_compartment",
    },
    2: {
        "name": "tier2_1cmt_comb",
        "description": "1-compartment extravascular (p=3 fixed, q=2 random, r=2 residual -> D=8)",
        "fixed_truth": {"CL": 1.8, "V": 16.0, "Ka": 1.0},
        "fixed_init":  {"CL": 2.1, "V": 14.0, "Ka": 0.85},
        "omega_diag_truth": [0.09, 0.04],
        "omega_diag_init":  [0.11, 0.05],
        "effects": ["ETA_CL", "ETA_V"],
        "sigma_truth": {"SIGMA_ADD": 0.04, "SIGMA_PROP": 0.08},
        "sigma_init":  {"SIGMA_ADD": 0.05, "SIGMA_PROP": 0.10},
        "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        "kind": "one_compartment",
    },
    3: {
        "name": "tier3_1cmt_full_iiv",
        "description": "1-compartment extravascular (p=3 fixed, q=3 random, r=2 residual -> D=11)",
        "fixed_truth": {"CL": 1.8, "V": 16.0, "Ka": 1.0},
        "fixed_init":  {"CL": 2.1, "V": 14.0, "Ka": 0.85},
        "omega_diag_truth": [0.09, 0.04, 0.04],
        "omega_diag_init":  [0.11, 0.05, 0.05],
        "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
        "sigma_truth": {"SIGMA_ADD": 0.04, "SIGMA_PROP": 0.08},
        "sigma_init":  {"SIGMA_ADD": 0.05, "SIGMA_PROP": 0.10},
        "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        "kind": "one_compartment",
    },
    4: {
        "name": "tier4_2cmt_mammillary",
        "description": "2-compartment mammillary (p=5 fixed, q=3 random, r=2 residual -> D=13)",
        "fixed_truth": {"CL": 1.8, "V": 16.0, "Q1": 2.4, "V2": 24.0, "Ka": 1.0},
        "fixed_init":  {"CL": 2.1, "V": 14.0, "Q1": 2.8, "V2": 20.0, "Ka": 0.85},
        "omega_diag_truth": [0.09, 0.04, 0.04],
        "omega_diag_init":  [0.11, 0.05, 0.05],
        "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
        "sigma_truth": {"SIGMA_ADD": 0.04, "SIGMA_PROP": 0.08},
        "sigma_init":  {"SIGMA_ADD": 0.05, "SIGMA_PROP": 0.10},
        "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        "kind": "mammillary_linear",
        "peripherals": [{"clearance": "Q1_i", "volume": "V2_i"}],
    },
    5: {
        "name": "tier5_3cmt_mammillary",
        "description": "3-compartment mammillary (p=7 fixed, q=4 random, r=2 residual -> D=19)",
        "fixed_truth": {"CL": 1.8, "V": 16.0, "Q1": 2.4, "V2": 24.0, "Q2": 1.2, "V3": 40.0, "Ka": 1.0},
        "fixed_init":  {"CL": 2.1, "V": 14.0, "Q1": 2.8, "V2": 20.0, "Q2": 1.5, "V3": 34.0, "Ka": 0.85},
        "omega_diag_truth": [0.09, 0.04, 0.03, 0.04],
        "omega_diag_init":  [0.11, 0.05, 0.04, 0.05],
        "effects": ["ETA_CL", "ETA_V", "ETA_Q1", "ETA_KA"],
        "sigma_truth": {"SIGMA_ADD": 0.04, "SIGMA_PROP": 0.08},
        "sigma_init":  {"SIGMA_ADD": 0.05, "SIGMA_PROP": 0.10},
        "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"},
        "kind": "mammillary_linear",
        "peripherals": [
            {"clearance": "Q1_i", "volume": "V2_i"},
            {"clearance": "Q2_i", "volume": "V3_i"},
        ],
    },
}


def create_model_package(tier_idx, is_truth=True):
    tier = TIERS[tier_idx]
    fixed_map = tier["fixed_truth"] if is_truth else tier["fixed_init"]
    omega_diag = tier["omega_diag_truth"] if is_truth else tier["omega_diag_init"]
    sigma_map = tier["sigma_truth"] if is_truth else tier["sigma_init"]
    cov_cl_v = 0.018 if is_truth else 0.010

    omega_mat = build_cov_matrix(len(tier["effects"]), omega_diag, cov_cl_v)

    params = []
    indiv_params = []

    for k, v in fixed_map.items():
        unit_sym = "1/h" if k.startswith("Ka") else ("L/h" if k.startswith("CL") or k.startswith("Q") else "L")
        params.append({
            "id": k,
            "value": v,
            "unit": {"symbol": unit_sym},
            "domain": "positive",
            "role": "structural"
        })

    for k, v in sigma_map.items():
        unit_sym = "mg/L" if k.endswith("ADD") else "1"
        params.append({
            "id": k,
            "value": v,
            "unit": {"symbol": unit_sym},
            "domain": "nonnegative",
            "role": "residual"
        })

    # Individual parameters with IIV where defined, or pure fixed where IIV is absent
    for k in fixed_map.keys():
        eta_name = f"ETA_{k.upper()}"
        unit_sym = "1/h" if k.startswith("Ka") else ("L/h" if k.startswith("CL") or k.startswith("Q") else "L")
        if eta_name in tier["effects"]:
            indiv_params.append({
                "id": f"{k}_i",
                "unit": {"symbol": unit_sym},
                "expression": {
                    "op": "multiply",
                    "args": [
                        {"op": "fixed", "id": k},
                        {"op": "exp", "arg": {"op": "random_effect", "id": eta_name}}
                    ]
                }
            })
        else:
            indiv_params.append({
                "id": f"{k}_i",
                "unit": {"symbol": unit_sym},
                "expression": {"op": "fixed", "id": k}
            })

    if tier["kind"] == "one_compartment":
        components = [{
            "kind": "one_compartment_linear",
            "id": "PK",
            "administration": "extravascular_first_order",
            "clearance": "CL_i",
            "volume": "V_i",
            "absorption_rate": "Ka_i"
        }]
        capabilities = ["pk.one_compartment", "route.extravascular_first_order", "iiv.lognormal"]
    else:
        components = [{
            "kind": "mammillary_linear",
            "id": "PK",
            "dosing": {
                "mode": "depot",
                "depots": [{"rate_constant": "Ka_i", "dosing": "bolus", "dose_fraction": None}],
            },
            "central_clearance": "CL_i",
            "central_volume": "V_i",
            "peripherals": tier["peripherals"],
        }]
        capabilities = ["pk.mammillary_n_compartment", "pk.depot_absorption", "iiv.lognormal"]

    model_id = f"{tier['name']}_{'truth' if is_truth else 'initial'}"

    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": model_id,
            "parameters": params,
            "random_effects": [{"id": "IIV", "effects": tier["effects"], "covariance": omega_mat}],
            "individual_parameters": indiv_params,
            "components": components,
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": "central_concentration",
                "likelihood": tier["likelihood"]
            }]
        },
        "data_bindings": [],
        "capability_requirements": capabilities,
        "extensions": {"tier": tier_idx, "description": tier["description"]}
    }


def generate_template_events():
    records = []
    row_idx = 0
    for subj_idx in range(1, NUM_SUBJECTS + 1):
        subj = f"subject-{subj_idx:02d}"
        # Dosing at t = 0.0 and 24.0
        records.append({
            "subject": subj,
            "time": 0.0,
            "order": 0,
            "source_row": row_idx,
            "kind": "extravascular_dose",
            "amount": DOSE_AMOUNT
        })
        row_idx += 1

        records.append({
            "subject": subj,
            "time": 24.0,
            "order": 0,
            "source_row": row_idx,
            "kind": "extravascular_dose",
            "amount": DOSE_AMOUNT
        })
        row_idx += 1

        # Observations
        for t in OBS_TIMES:
            records.append({
                "subject": subj,
                "time": t,
                "order": None,
                "source_row": row_idx,
                "kind": "observation",
                "value": 1.0  # Placeholder, will be replaced by simulated value
            })
            row_idx += 1

    return {
        "schema_version": "mantra.events/v1alpha3",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    }


def main():
    print(f"Generating Multi-Tier Optimizer Scaling Fixtures in {FIXTURES_DIR}...")
    template_events = generate_template_events()

    for tier_idx in sorted(TIERS.keys()):
        tier = TIERS[tier_idx]
        tier_name = tier["name"]
        print(f"\nProcessing {tier['description']}...")

        truth_pkg = create_model_package(tier_idx, is_truth=True)
        init_pkg = create_model_package(tier_idx, is_truth=False)

        truth_path = FIXTURES_DIR / f"{tier_name}_truth.model.json"
        init_path = FIXTURES_DIR / f"{tier_name}_initial.model.json"
        template_events_path = FIXTURES_DIR / f"{tier_name}_template.events.json"
        final_events_path = FIXTURES_DIR / f"{tier_name}.events.json"
        sim_output_path = FIXTURES_DIR / f"{tier_name}_sim_report.json"

        with open(truth_path, "w", newline="\n") as f:
            json.dump(truth_pkg, f, indent=2)
            f.write("\n")
        with open(init_path, "w", newline="\n") as f:
            json.dump(init_pkg, f, indent=2)
            f.write("\n")
        with open(template_events_path, "w", newline="\n") as f:
            json.dump(template_events, f, indent=2)

        print(f"  Simulating true observations via `mantra simulate` (seed={SEED + tier_idx})...")
        cmd = [
            "cargo", "run", "-q", "--release", "-p", "mantra-cli", "--",
            "simulate",
            str(truth_path),
            str(template_events_path),
            "--replicates", "1",
            "--seed", str(SEED + tier_idx),
            "--with-variability",
            "--output", str(sim_output_path)
        ]
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"Simulation failed for {tier_name}: {res.stderr}")
            sys.exit(1)

        with open(sim_output_path) as f:
            sim_report = json.load(f)

        # Map (subject, time) -> simulated observation
        sim_map = {}
        for rec in sim_report.get("records", []):
            key = (rec["subject"], round(rec["time"], 4))
            sim_map[key] = max(rec["simulated_observation"], 0.001)

        final_records = []
        for rec in template_events["records"]:
            if rec["kind"] == "observation":
                key = (rec["subject"], round(rec["time"], 4))
                val = sim_map.get(key, 0.1)
                final_records.append({
                    "subject": rec["subject"],
                    "time": rec["time"],
                    "order": None,
                    "source_row": rec["source_row"],
                    "kind": "observation",
                    "value": round(val, 4)
                })
            else:
                final_records.append(rec)

        final_events_doc = {
            "schema_version": "mantra.events/v1alpha3",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": final_records
        }

        with open(final_events_path, "w", newline="\n") as f:
            json.dump(final_events_doc, f, indent=2)

        # Cleanup temporary files
        if template_events_path.exists():
            template_events_path.unlink()
        if sim_output_path.exists():
            sim_output_path.unlink()

        print(f"  Wrote {truth_path.name}")
        print(f"  Wrote {init_path.name}")
        print(f"  Wrote {final_events_path.name} ({len(final_records)} records across {NUM_SUBJECTS} subjects)")

    print("\nAll multi-tier fixtures generated successfully!")


if __name__ == "__main__":
    main()
