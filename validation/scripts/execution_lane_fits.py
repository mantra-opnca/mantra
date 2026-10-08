#!/usr/bin/env python3
"""Issue #17, stage 3: wall time of fits with their kernel passes in lanes against the same fits
without.

`mantra fit --lanes N` asks the runtime to carry N subjects through one kernel pass. It may not
change a result, and this script checks that it does not while it measures what it does to wall
time: one build (the working tree's release binary), each fit run with no lanes and with 2, 4 and
8, interleaved within a repetition, medians with the raw samples kept. The outputs are compared
with the record of lane use removed, so a row cannot be faster by computing something else, and
that record (passes offered to lanes, passes taken in them) is kept per row: a fit whose kernel
has no lane form is in the table as what a request costs where it reaches nothing.

The fits are those of `execution_prepared_timing.py`, so a row here reads against the rows of the
earlier steps. Run it on an idle machine.

Usage: execution_lane_fits.py ROOT
Writes ROOT/validation/execution/reports/execution_lane_fits.json.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402
from execution_prepared_timing import CASES  # noqa: E402

LANES = [None, 2, 4, 8]
THREADS = [1, 8]


def without_lane_records(result):
    """A fit result without what records its use of lanes."""
    result.pop("lanes", None)
    for iteration in result["iterations"]:
        evaluations = iteration.get("evaluations", {})
        evaluations.pop("passes_offered_to_lanes", None)
        evaluations.pop("passes_in_lanes", None)
    return result


def main():
    root = Path(sys.argv[1]).resolve()
    binary = base.build(root, root / "target")[1]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "fit.json"
        for name, (binds, arguments, _, repetitions) in CASES.items():
            if arguments[0] != "fit":
                continue
            for threads in THREADS:
                samples = {lanes: [] for lanes in LANES}
                results = {}
                for _ in range(repetitions):
                    for lanes in LANES:
                        output.unlink(missing_ok=True)
                        command = [str(binary), *arguments, "--threads", str(threads),
                                   "--output", str(output)]
                        if lanes is not None:
                            command += ["--lanes", str(lanes)]
                        start = time.perf_counter()
                        done = subprocess.run(command, cwd=root, capture_output=True,
                                              env=dict(os.environ))
                        samples[lanes].append(time.perf_counter() - start)
                        if done.returncode or not output.exists():
                            sys.exit(f"{name} failed with {lanes} lanes: "
                                     f"{done.stderr.decode()[-400:]}")
                        results[lanes] = json.loads(output.read_text())
                use = {lanes: results[lanes].get("lanes") for lanes in LANES}
                plain = without_lane_records(results[None])
                row = {
                    "case": name,
                    "binds": binds,
                    "arguments": " ".join(arguments),
                    "threads": threads,
                    "repetitions": repetitions,
                    "per_subject_s": statistics.median(samples[None]),
                    "lanes": [{
                        "lanes": lanes,
                        "time_s": statistics.median(samples[lanes]),
                        "samples_s": samples[lanes],
                        "passes_offered": use[lanes]["passes_offered"],
                        "passes_in_lanes": use[lanes]["passes_in_lanes"],
                        "output_identical": without_lane_records(results[lanes]) == plain,
                    } for lanes in LANES[1:]],
                    "per_subject_samples_s": samples[None],
                    "per_subject_reports_no_lanes": use[None] is None,
                }
                rows.append(row)
                print(f"{name:42s} threads {threads}  per subject {row['per_subject_s']:7.3f} s  "
                      + "  ".join(f"{cell['lanes']} lanes {cell['time_s']:7.3f} s "
                                  f"({row['per_subject_s'] / cell['time_s']:.2f}x, "
                                  f"{cell['passes_in_lanes']}/{cell['passes_offered']}, "
                                  f"identical {cell['output_identical']})"
                                  for cell in row["lanes"]), flush=True)
    report = {
        "issue": 17,
        "stage": 3,
        "head": base.sh(["git", "rev-parse", "HEAD"], root, capture=True),
        "working_tree_dirty": bool(base.sh(["git", "status", "--porcelain", "--", "crates"], root,
                                           capture=True)),
        "logical_cores": os.cpu_count(),
        "method": "one release build; each fit with no lanes and with 2, 4 and 8, interleaved "
                  "within a repetition; medians, raw samples kept; outputs compared without the "
                  "record of lane use",
        "rows": rows,
    }
    out = root / "validation/execution/reports/execution_lane_fits.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
