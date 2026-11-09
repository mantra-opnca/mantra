#!/usr/bin/env python3
"""Writes the tuning sweep evidence's inputs (issue #176, validation/tuning/README.md).

A 30-subject population: the eight-subject design of validation/basic/fixtures/
simple_population.events.json dealt round-robin to 30 subjects with their own source rows, its
observations simulated once from simple_truth.model.json by `mantra simulate` (seed 176). Thirty
subjects let a three-fold leave-subjects-out protocol train every fold on twenty, more than the
base model's six covariance coordinates.

Usage: python3 validation/scripts/tuning_inputs.py ROOT [--mantra PATH]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SUBJECTS = 30
SEED = 176


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--mantra", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    mantra = args.mantra or root / "target" / "release" / "mantra"
    basic = root / "validation" / "basic" / "fixtures"
    out = root / "fixtures" / "tuning"
    out.mkdir(parents=True, exist_ok=True)

    source = json.loads((basic / "simple_population.events.json").read_text())
    templates = sorted({r["subject"] for r in source["records"]})
    document = {k: v for k, v in source.items() if k != "records"}
    records = []
    row = 0
    for n in range(SUBJECTS):
        template = templates[n % len(templates)]
        for record in source["records"]:
            if record["subject"] != template:
                continue
            record = dict(record)
            record["subject"] = f"s{n + 1:02d}"
            record["source_row"] = row
            row += 1
            records.append(record)
    document["records"] = records

    with tempfile.TemporaryDirectory() as scratch:
        design = Path(scratch) / "design.events.json"
        design.write_bytes(json.dumps(document, indent=1).encode())
        simulated = Path(scratch) / "simulated.json"
        subprocess.run(
            [
                str(mantra),
                "simulate",
                str(basic / "simple_truth.model.json"),
                str(design),
                "--seed",
                str(SEED),
                "--replicates",
                "1",
                "--threads",
                "1",
                "--output",
                str(simulated),
            ],
            check=True,
            capture_output=True,
        )
        values = {
            (r["subject"], r["source_row"]): r["simulated_observation"]
            for r in json.loads(simulated.read_text())["records"]
            if r["record_state"] == "observed"
        }
    for record in records:
        if record["kind"] == "observation":
            record["value"] = round(values[(record["subject"], record["source_row"])], 8)
    target = out / "population30.events.json"
    target.write_bytes((json.dumps(document, indent=2) + "\n").encode())
    print(f"wrote {target.relative_to(root)} ({SUBJECTS} subjects, {len(records)} records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
