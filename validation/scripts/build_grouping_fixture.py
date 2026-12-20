#!/usr/bin/env python3
"""Builds the two-arm grouping fixture of issue #441 (`validation/plotting/fixtures/grouping/`).

Sixteen subjects of the oral one-compartment fixture model (`fixtures/one_compartment_oral.model.json`):
two studies (`STUDY`: S1, S2) by two arms (`ARM`: A at 100 mg, B at 200 mg), four subjects each,
with a body weight (`WT`, kg) the model does not read. Seven samples per subject; a sample below
0.3 mg/L is written censored at that limit, and the last subject's 12 h sample is missing. The
observations are one simulated replicate (`mantra simulate`, seed 441) at the package's values.
The files are frozen: nothing `just validation` runs rewrites them.

    build_grouping_fixture.py [ROOT] [BINARY]    (BINARY defaults to ROOT/target/release/mantra)
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = "fixtures/one_compartment_oral.model.json"
OUT = Path("validation/plotting/fixtures/grouping")
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
LLOQ = 0.3
WEIGHTS = [52.0, 61.0, 68.0, 74.0, 79.0, 83.0, 88.0, 95.0,
           57.0, 64.0, 70.0, 72.0, 77.0, 85.0, 91.0, 99.0]


def design():
    records, row = [], 0
    subjects = []
    for study in ["S1", "S2"]:
        for arm, amount in [("A", 100.0), ("B", 200.0)]:
            for k in range(4):
                subjects.append((f"{study}-{arm}{k + 1}", study, arm, amount))
    for i, (subject, study, arm, amount) in enumerate(subjects):
        for covariate, value in [("STUDY", study), ("ARM", arm), ("WT", WEIGHTS[i])]:
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": covariate, "value": value})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": amount})
        row += 1
        for t in TIMES:
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 1.0})
            row += 1
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "STUDY", "value": {"type": "categorical", "levels": ["S1", "S2"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "ARM", "value": {"type": "categorical", "levels": ["A", "B"]},
             "missingness": {"policy": "forbidden"}},
            {"id": "WT", "value": {"type": "numeric", "unit": "kg"},
             "missingness": {"policy": "forbidden"}},
        ],
        "records": records,
    }


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    binary = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "target" / "release" / "mantra"
    document = design()
    with tempfile.TemporaryDirectory() as scratch:
        events = Path(scratch) / "design.events.json"
        events.write_bytes((json.dumps(document, indent=1) + "\n").encode())
        done = subprocess.run([str(binary), "simulate", MODEL, str(events), "--seed", "441",
                               "--replicates", "1"], cwd=root, capture_output=True, text=True, check=True)
        simulated = {(r["subject"], r["source_row"]): r["simulated_observation"]
                     for r in json.loads(done.stdout)["records"]}
    last = document["records"][-1]["subject"]
    for record in document["records"]:
        if record["kind"] != "observation":
            continue
        y = simulated[(record["subject"], record["source_row"])]
        if record["subject"] == last and record["time"] == 12.0:
            record.pop("value")
            record["kind"] = "missing_observation"
        elif y < LLOQ:
            record.pop("value")
            record["kind"] = "censored_observation"
            record["lloq"] = LLOQ
        else:
            record["value"] = round(y, 6)
    (root / OUT).mkdir(parents=True, exist_ok=True)
    (root / OUT / "two_arm.events.json").write_bytes((json.dumps(document, indent=1) + "\n").encode())
    print(f"wrote {OUT / 'two_arm.events.json'}")


if __name__ == "__main__":
    main()
