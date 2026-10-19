#!/usr/bin/env python3
"""The deterministic synthetic trial of the project storage benchmark (issue #291).

Writes a long-form source CSV and its binding profile: an oral one-compartment trial with a
time-invariant weight covariate (`WT`, kg) on every row and a time-varying creatinine clearance
series (`CRCL`, mL/min) measured on every row, so the payload is events and covariates. The
subjects are written until the CSV reaches `--source-bytes`; `mantra bind-data` then makes the
canonical event document and the binding report, the representations the project stores.
Everything follows from `--seed`: the same arguments write the same bytes.

    python3 validation/scripts/project_storage_payload.py OUT_DIR --source-bytes N [--seed S]
"""

import argparse
import json
import math
import random
from pathlib import Path

TIMES = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 23.5)
DOSES = 4
INTERVAL = 24.0
HEADER = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,WT,CRCL\n"
LLOQ = 0.05


def binding():
    with open(Path(__file__).resolve().parents[2] / "fixtures/one_compartment_oral.binding.json") as f:
        profile = json.load(f)
    profile["id"] = "project-storage-benchmark-long-form"
    profile["covariate_columns"] = [{
        "column": "WT",
        "declaration": {"id": "weight", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                        "missingness": {"policy": "forbidden"}},
        "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0},
    }]
    profile["series_columns"] = [{
        "column": "CRCL",
        "declaration": {"id": "creatinine_clearance",
                        "value": {"type": "numeric", "unit": "mL/min", "lower": 0.0},
                        "missingness": {"policy": "forbidden"}},
        "unit_conversion": {"source_unit": "mL/min", "canonical_unit": "mL/min", "factor": 1.0},
    }]
    return profile


def subject_rows(index, rng):
    sid = f"subject-{index:07d}"
    weight = round(rng.uniform(45.0, 110.0), 1)
    ka, ke, v = 1.2 * math.exp(rng.gauss(0, 0.3)), 0.12 * math.exp(rng.gauss(0, 0.3)), 30.0 * math.exp(rng.gauss(0, 0.2))
    crcl = rng.uniform(40.0, 130.0)
    rows = []
    for dose in range(DOSES):
        start = dose * INTERVAL
        rows.append(f"{sid},{start:g},1,100,,1,0,,0,{weight},{crcl:.2f}\n")
        for t in TIMES:
            # Superposition of every dose given so far, with 15% proportional noise.
            conc = sum(100.0 / v * ka / (ka - ke) * (math.exp(-ke * (start + t - d * INTERVAL)) - math.exp(-ka * (start + t - d * INTERVAL)))
                       for d in range(dose + 1))
            crcl = max(10.0, crcl + rng.gauss(0, 2.0))
            observed = conc * (1.0 + 0.15 * rng.gauss(0, 1))
            if observed < LLOQ:
                rows.append(f"{sid},{start + t:g},0,,,0,1,{LLOQ},0,{weight},{crcl:.2f}\n")
            else:
                rows.append(f"{sid},{start + t:g},0,,{observed:.4f},0,0,,0,{weight},{crcl:.2f}\n")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--source-bytes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=291)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    written, subjects, rows = 0, 0, 0
    with open(args.out / "source.csv", "w", newline="") as f:
        f.write(HEADER)
        written += len(HEADER)
        while written < args.source_bytes:
            subjects += 1
            chunk = subject_rows(subjects, rng)
            text = "".join(chunk)
            f.write(text)
            written += len(text)
            rows += len(chunk)
    with open(args.out / "binding.json", "w", newline="\n") as f:
        json.dump(binding(), f, indent=2)
        f.write("\n")
    print(json.dumps({"subjects": subjects, "rows": rows, "source_bytes": written, "seed": args.seed}))


if __name__ == "__main__":
    main()
