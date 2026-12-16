#!/usr/bin/env python3
"""Issue #425: time `generic_ode` tapes run as recorded programs, interpreted and compiled by
Cranelift, against the engine's tape walk, one call at a time and inside whole solves, under
`validation/kernel_program/tape_protocol.json`.

Builds and runs two release examples of `mantra-kernel-jit`, `tape_cost` and `tape_solve_cost`;
each asserts that every result of every arm is the walk's bit for bit before it times anything.
Writes `validation/kernel_program/reports/tape_program_cost.json`. `--quick OUT` runs each once
and writes OUT instead.

    python3 validation/scripts/tape_program_cost.py ROOT [--quick OUT]
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from kernel_program_cost import cpu  # noqa: E402

STUDY = "validation/kernel_program"
CALL_TIMES = ("walk_nanoseconds", "compiled_nanoseconds", "interpreted_nanoseconds", "heap_walk_nanoseconds",
              "compile_milliseconds")


def run(root, example, *args):
    out = subprocess.run([str(root / "target/release/examples" / example), str(root), *args], check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out)


def least(lists):
    return [min(values) for values in zip(*lists)]


def calls(runs):
    rows = []
    for index, row in enumerate(runs[0]):
        best = dict(row)
        for key in CALL_TIMES:
            best[key] = min(one[index][key] for one in runs)
        rows.append(best)
    return rows


def solves(runs):
    rows = []
    for index, row in enumerate(runs[0]):
        best = dict(row)
        best["walk_seconds"] = least([one[index]["walk_seconds"] for one in runs])
        for arm in ("interpreter", "cranelift"):
            best[arm] = dict(row[arm])
            best[arm]["seconds"] = least([one[index][arm]["seconds"] for one in runs])
            best[arm]["whole_seconds"] = min(one[index][arm]["whole_seconds"] for one in runs)
        rows.append(best)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--quick")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    protocol_bytes = (root / STUDY / "tape_protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-kernel-jit", "--example", "tape_cost",
                    "--example", "tape_solve_cost"], check=True, cwd=root)
    repeats = 1 if args.quick else protocol["workload"]["repeats"]
    report = {
        "issue": 425,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "machine": {"cpu": cpu(), "logical_cores": os.cpu_count(), "system": platform.system(),
                    "state": "a personal machine, not idle; the least of the repeats is kept"},
        "bitwise": "every result of every arm equals the tape walk's, asserted in the binaries before timing",
        "calls": calls([run(root, "tape_cost") for _ in range(repeats)]),
        "solves": solves([run(root, "tape_solve_cost", "--repeats", "5", "--subjects", "12") for _ in range(repeats)]),
    }
    evidence_provenance.stamp(report, root)
    out = Path(args.quick) if args.quick else root / STUDY / "reports/tape_program_cost.json"
    out.write_bytes((json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
