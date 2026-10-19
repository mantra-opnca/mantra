#!/usr/bin/env python3
"""Generate a reproducible, large-scale multi-study pooled clinical PK dataset (Issue #16).

Features:
- 300 patients across 180 days (4,320 hours) of chronic once-daily (QD) oral administration (181 doses/patient).
- Realistic multi-study pooling across three distinct clinical protocols:
    * Study 1 (Intensive PK Cohort, N=50): multi-level dosing (50, 100, 200 mg), rich PK sampling
      on Day 1 and Day 90 (steady state) plus monthly predose troughs.
    * Study 2 (Clinical Trough Monitoring Cohort, N=100): subset of doses (100, 200 mg), jittered
      predose clinic visits across scheduled weeks 2, 4, 8, 12, 16, 20, 24.
    * Study 3 (Opportunistic / Sparse Sampling Cohort, N=150): single dose level (100 mg), highly sparse
      unscheduled random opportunistic samples (2-4 samples per patient across 6 months).
- Covariance structure: Pearson correlation r = 0.3 between eta_CL and eta_V (Cov = 0.018).
- Generates canonical CSV, data binding profile, truth model package, initial model package,
  and canonical events JSON document.
"""

import csv
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUTPUT_DIR = ROOT / "validation" / "large_scale"
FIXTURES_DIR = OUTPUT_DIR / "fixtures"
REPORTS_DIR = OUTPUT_DIR / "reports"
ASSETS_DIR = OUTPUT_DIR / "assets"

FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260905
TOTAL_DAYS = 180
DOSING_INTERVAL = 24.0  # Once daily QD (hours)
TOTAL_DOSES = TOTAL_DAYS + 1  # t=0, 24, ..., 4320 (181 doses)

# True parameters
TRUTH = {
    "cl": 1.0,   # L/h
    "v": 10.0,   # L
    "ka": 0.8,   # 1/h
}

# Baseline initial estimates for fitting
INITIAL = {
    "cl": 1.2,
    "v": 9.0,
    "ka": 0.7,
}

# Covariance: omega_CL = 0.3, omega_V = 0.2, corr = 0.3 => cov = 0.3 * 0.3 * 0.2 = 0.018
# omega_Ka = 0.2 (independent)
OMEGA = [
    [0.090, 0.018, 0.000],
    [0.018, 0.040, 0.000],
    [0.000, 0.000, 0.040],
]

INITIAL_OMEGA = [
    [0.100, 0.010, 0.000],
    [0.010, 0.050, 0.000],
    [0.000, 0.000, 0.050],
]

RESIDUAL = {
    "kind": "combined",
    "sigma_add": 0.02,  # 0.02 mg/L additive
    "sigma_prop": 0.10, # 10% proportional
}

INITIAL_RESIDUAL = {
    "kind": "combined",
    "sigma_add": 0.03,
    "sigma_prop": 0.12,
}


def cholesky(matrix):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                diff = matrix[i][i] - total
                lower[i][j] = math.sqrt(max(diff, 1e-12))
            else:
                lower[i][j] = (matrix[i][j] - total) / lower[j][j]
    return lower


def sample_mvn(rng, covariance):
    lower = cholesky(covariance)
    n = len(covariance)
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    return [sum(lower[i][k] * z[k] for k in range(n)) for i in range(n)]


def calculate_multidose_concentration(obs_time, dose_history, cl_i, v_i, ka_i):
    """Exact analytical 1-compartment oral multi-dose superposition."""
    k_i = cl_i / v_i
    c = 0.0
    for dose_time, dose_amount in dose_history:
        if dose_time > obs_time:
            continue
        dt = obs_time - dose_time
        if abs(ka_i - k_i) < 1e-5:
            # Taylor series limit near ka == k
            c += (dose_amount / v_i) * ka_i * dt * math.exp(-k_i * dt)
        else:
            c += (dose_amount * ka_i / (v_i * (ka_i - k_i))) * (math.exp(-k_i * dt) - math.exp(-ka_i * dt))
    return max(c, 0.0)


def create_model_package(identifier, parameters, omega, residual):
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": identifier,
            "parameters": [
                {"id": "CL", "value": parameters["cl"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": parameters["v"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": parameters["ka"], "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": residual["sigma_add"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": residual["sigma_prop"], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": omega}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "Ka"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order", "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}],
        },
        "data_bindings": [],
        "capability_requirements": [
            "pk.one_compartment",
            "route.extravascular_first_order",
            "iiv.dense_covariance",
        ],
        "extensions": {"validation_suite": "large_scale_sparse_multidose"},
    }


def main():
    rng = random.Random(SEED)

    # 300 patients specification:
    # Study 1 (N=50): 15 at 50mg, 20 at 100mg, 15 at 200mg
    # Study 2 (N=100): 50 at 100mg, 50 at 200mg
    # Study 3 (N=150): 150 at 100mg
    cohorts = []
    
    # Study 1: IDs 1..50
    for idx in range(1, 51):
        if idx <= 15:
            dose = 50.0
        elif idx <= 35:
            dose = 100.0
        else:
            dose = 200.0
        cohorts.append(("STUDY1", f"SUBJ-{idx:03d}", dose))

    # Study 2: IDs 51..150
    for idx in range(51, 151):
        dose = 100.0 if idx <= 100 else 200.0
        cohorts.append(("STUDY2", f"SUBJ-{idx:03d}", dose))

    # Study 3: IDs 151..300
    for idx in range(151, 301):
        cohorts.append(("STUDY3", f"SUBJ-{idx:03d}", 100.0))

    csv_rows = []
    canonical_records = []
    source_row = 0

    print(f"Generating synthetic clinical trial dataset across {len(cohorts)} patients...")

    for study, subject_id, dose_amount in cohorts:
        eta = sample_mvn(rng, OMEGA)
        cl_i = TRUTH["cl"] * math.exp(eta[0])
        v_i = TRUTH["v"] * math.exp(eta[1])
        ka_i = TRUTH["ka"] * math.exp(eta[2])

        # 1. Dosing schedule: daily doses at t = 0, 24, 48, ..., 4320 hours
        doses = [(d * DOSING_INTERVAL, dose_amount) for d in range(TOTAL_DOSES)]

        # 2. Observation schedule according to study protocol
        obs_times = []
        if study == "STUDY1":
            # Day 1 intensive: 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.9 (predose of next day)
            day1_times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.9]
            obs_times.extend(day1_times)
            # Day 90 intensive (t = 90 * 24 = 2160)
            t_d90 = 90 * DOSING_INTERVAL
            day90_times = [t_d90 + dt for dt in [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.9]]
            obs_times.extend(day90_times)
            # Monthly predose troughs at days 30, 60, 120, 150, 180
            for d in [30, 60, 120, 150, 180]:
                obs_times.append(d * DOSING_INTERVAL - 0.1)

        elif study == "STUDY2":
            # Scheduled clinic visits at weeks 2, 4, 8, 12, 16, 20, 24 (days 14, 28, 56, 84, 112, 140, 168)
            # Actual visit jitter: t_nominal - Uniform(0.2, 2.5) hours
            for week_day in [14, 28, 56, 84, 112, 140, 168]:
                jitter = rng.uniform(0.2, 2.5)
                obs_time = max(0.1, week_day * DOSING_INTERVAL - jitter)
                obs_times.append(obs_time)

        elif study == "STUDY3":
            # Opportunistic sparse sampling: 2 to 4 random unscheduled samples over the 6 months
            n_samples = rng.randint(2, 4)
            for _ in range(n_samples):
                # Ensure opportunistic samples don't land exactly on daily dose times (multiples of 24h)
                t_rand = rng.uniform(2.0, TOTAL_DAYS * DOSING_INTERVAL - 1.0)
                nearest_dose = round(t_rand / DOSING_INTERVAL) * DOSING_INTERVAL
                if abs(t_rand - nearest_dose) < 0.5:
                    t_rand += 1.0  # Shift 1 hour away from the dose
                obs_times.append(round(t_rand, 2))

        # Sort and deduplicate observation times
        obs_times = sorted(set(obs_times))

        # Combine doses and observations into a time-ordered sequence of events
        all_events = []
        for d_time, d_amt in doses:
            all_events.append((d_time, "dose", d_amt))
        for o_time in obs_times:
            all_events.append((o_time, "obs", None))

        # Sort: at identical times, dose precedes observation (order 0 then order 1)
        all_events.sort(key=lambda item: (item[0], 0 if item[1] == "dose" else 1))

        dose_history = []
        for t, kind, payload in all_events:
            if kind == "dose":
                dose_history.append((t, payload))
                csv_rows.append({
                    "STUDY": study,
                    "ID": subject_id,
                    "TIME": f"{t:.3f}",
                    "EVID": "1",
                    "AMT": f"{payload:.1f}",
                    "DV": ".",
                    "ORDER": "0",
                })
                canonical_records.append({
                    "subject": subject_id,
                    "time": round(t, 4),
                    "order": 0,
                    "source_row": source_row,
                    "kind": "extravascular_dose",
                    "amount": payload,
                })
            else:
                pred = calculate_multidose_concentration(t, dose_history, cl_i, v_i, ka_i)
                # Combined residual error: sqrt(sigma_add^2 + (sigma_prop * pred)^2)
                var = RESIDUAL["sigma_add"] ** 2 + (RESIDUAL["sigma_prop"] * pred) ** 2
                noise = rng.gauss(0.0, 1.0) * math.sqrt(var)
                dv = max(0.001, pred + noise)

                csv_rows.append({
                    "STUDY": study,
                    "ID": subject_id,
                    "TIME": f"{t:.3f}",
                    "EVID": "0",
                    "AMT": "0",
                    "DV": f"{dv:.6f}",
                    "ORDER": "1",
                })
                canonical_records.append({
                    "subject": subject_id,
                    "time": round(t, 4),
                    "order": 1,
                    "source_row": source_row,
                    "kind": "observation",
                    "value": round(dv, 6),
                })
            source_row += 1

    # Write CSV
    csv_file = FIXTURES_DIR / "sparse_multidose_study.csv"
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["STUDY", "ID", "TIME", "EVID", "AMT", "DV", "ORDER"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {len(csv_rows)} records to {csv_file}")

    # Write DataBindingProfile
    binding_profile = {
        "schema_version": "mantra.data-binding/v1alpha2",
        "id": "sparse-multidose-binding",
        "columns": {
            "id": "ID",
            "time": "TIME",
            "evid": "EVID",
            "amt": "AMT",
            "dv": "DV",
            "order": "ORDER",
        },
        "event_codes": {
            "0": "observation",
            "1": "dose",
        },
        "default_route": "extravascular",
        "units": {
            "time": {"source_unit": "h", "canonical_unit": "h", "factor": 1.0},
            "amount": {"source_unit": "mg", "canonical_unit": "mg", "factor": 1.0},
            "concentration": {"source_unit": "mg/L", "canonical_unit": "mg/L", "factor": 1.0},
            "rate": {"source_unit": "mg/h", "canonical_unit": "mg/h", "factor": 1.0},
        },
    }
    binding_file = FIXTURES_DIR / "sparse_multidose_study.binding.json"
    binding_file.write_bytes((json.dumps(binding_profile, indent=2) + "\n").encode())
    print(f"Wrote data binding profile to {binding_file}")

    # Write CanonicalEventDocument
    events_doc = {
        "schema_version": "mantra.events/v1alpha3",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": canonical_records,
    }
    events_file = FIXTURES_DIR / "sparse_multidose_study.events.json"
    events_file.write_bytes((json.dumps(events_doc, indent=2) + "\n").encode())
    print(f"Wrote canonical events document ({len(canonical_records)} records) to {events_file}")

    # Write Truth and Initial Model Packages
    truth_pkg = create_model_package("sparse-multidose-truth", TRUTH, OMEGA, RESIDUAL)
    (FIXTURES_DIR / "sparse_multidose_study.model.json").write_bytes((json.dumps(truth_pkg, indent=2) + "\n").encode())

    initial_pkg = create_model_package("sparse-multidose-initial", INITIAL, INITIAL_OMEGA, INITIAL_RESIDUAL)
    (FIXTURES_DIR / "sparse_multidose_study_initial.model.json").write_bytes((json.dumps(initial_pkg, indent=2) + "\n").encode())
    print("Wrote model packages successfully.")


if __name__ == "__main__":
    main()
