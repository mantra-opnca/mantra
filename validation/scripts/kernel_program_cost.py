#!/usr/bin/env python3
"""Issue #425: time kernel programs, and the same programs with their steps compiled by Cranelift,
against the engine's per-subject functions and the #88 spike's hand-lowered kernel, under
`validation/kernel_program/protocol.json`.

Builds and runs two release examples of `mantra-kernel-jit`: `kernel_program_cost`, which asserts
inside each timed run that every program result, compiled steps or not, is the engine's bit for
bit; and `step_cost`, one step at a time on each arm. Writes
`validation/kernel_program/reports/kernel_program_cost.json`. `--quick OUT` runs one small size
once and writes OUT instead, for looking at the figure before a recorded run.

    python3 validation/scripts/kernel_program_cost.py ROOT [--quick OUT]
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

STUDY = "validation/kernel_program"
BINARY = "target/release/examples/kernel_program_cost"
STEP_BINARY = "target/release/examples/step_cost"
OPERATIONS = ("value", "first_order", "second_order", "simulation")


def run(root, *args):
    return json.loads(subprocess.run([str(root / BINARY), str(root), *args], check=True, capture_output=True,
                                     text=True).stdout)


def seconds_of(operation):
    """Every `*_seconds` entry of one operation's block, lanes flattened."""
    out = {key: value for key, value in operation.items() if key.endswith("_seconds")}
    for lanes, entry in operation.get("engine_lanes", {}).items():
        out[f"engine_lanes_{lanes}_seconds"] = entry["seconds"]
    return out


def steps(root, repeats):
    """One step at a time on each arm: the fastest of the repeats of each row."""
    runs = [json.loads(subprocess.run([str(root / STEP_BINARY)], check=True, capture_output=True, text=True).stdout)
            for _ in range(repeats)]
    rows = []
    for index, row in enumerate(runs[0]):
        best = dict(row)
        for key in ("engine_nanoseconds", "compiled_nanoseconds", "interpreted_nanoseconds", "compile_milliseconds",
                    "every_arm_nanoseconds"):
            best[key] = min(run[index][key] for run in runs)
        best.pop("compiled_over_engine")
        rows.append(best)
    return rows


def cpu():
    if platform.system() == "Darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--quick")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    protocol_bytes = (root / STUDY / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-kernel-jit", "--example", "kernel_program_cost",
                    "--example", "step_cost"], check=True, cwd=root)
    all_threads = os.cpu_count()
    if args.quick:
        sizes, threads, repeats = [4], [1], 1
    else:
        sizes = protocol["workload"]["sizes"]
        threads = [all_threads if t == "all" else t for t in protocol["workload"]["threads"]]
        repeats = protocol["workload"]["repeats"]
    runs = []
    for draws in sizes:
        for count in threads:
            raw = [run(root, "--draws", str(draws), "--threads", str(count)) for _ in range(repeats)]
            best = {}
            for operation in OPERATIONS:
                samples = [seconds_of(one[operation]) for one in raw]
                best[operation] = {key: min(sample[key] for sample in samples) for key in samples[0]}
                items = raw[0][operation].get("items", raw[0]["items"])
                in_program = {one[operation]["fused_in_program"] for one in raw}
                if in_program != {items}:
                    raise SystemExit(f"{operation}: {in_program} of {items} items ran in the program")
                best[operation]["items"] = items
                # The compile cost and what the timed run's steps were run by, from the first repeat:
                # the counts are the same in each, the compile time is a single measurement.
                best[operation]["jit"] = raw[0][operation]["jit"]
            runs.append({
                "draws_per_subject": draws,
                "threads": count,
                "items": raw[0]["items"],
                "records": raw[0]["records"],
                "best_seconds": best,
                "repeats": [{operation: seconds_of(one[operation]) for operation in OPERATIONS} for one in raw],
                "ceiling_largest_relative_value_error": max(
                    one["first_order"]["ceiling_largest_relative_value_error"] for one in raw),
            })
    report = {
        "issue": 425,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "machine": {"cpu": cpu(), "logical_cores": all_threads, "system": platform.system(),
                    "state": "a personal machine, not idle; the fastest of the repeats is kept"},
        "bitwise": "every program result of every timed run equals the engine's, asserted in the binary",
        "breadth": run(root, "--breadth"),
        "steps": steps(root, 1 if args.quick else protocol["workload"]["repeats"]),
        "runs": runs,
    }
    evidence_provenance.stamp(report, root)
    out = Path(args.quick) if args.quick else root / STUDY / "reports/kernel_program_cost.json"
    out.write_bytes((json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
