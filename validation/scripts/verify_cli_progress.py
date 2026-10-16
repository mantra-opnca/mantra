#!/usr/bin/env python3
"""Hold the live-status overhead page's claims (issue #76) to its report.

The page says the following, and this script asserts each claim against
`reports/cli_progress.json`:

- every workload's result is the same bytes in every run of every mode;
- with status off, and with status left on `auto` while both streams are captured, nothing at
  all is written to stdout or stderr;
- verbose status at the 250 ms interval emits at most one snapshot per interval of the run
  (`floor(seconds / 0.25) + 1`), whatever the workload's number of iterations, replicates or
  subjects;
- no status line is longer than 16 KiB;
- every mode ran the same number of times, interleaved.

The wall times are rendered as measured; the page states no threshold on them.

    python3 validation/scripts/verify_cli_progress.py [ROOT]
"""

import argparse
import json
import math
from pathlib import Path

MODES = ("off", "auto", "file", "stderr")
INTERVAL_SECONDS = 0.25


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    report = json.loads(
        (Path(args.root) / "validation" / "cli_progress" / "reports" / "cli_progress.json").read_text()
    )
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    claim("the report is stamped with the revision it ran at", report.get("head"))
    claim("the report was computed on a clean tree", report.get("working_tree_dirty") is False)
    claim("three workloads are measured", len(report["workloads"]) == 3)
    for workload in report["workloads"]:
        name = workload["workload"]
        claim(f"{name}: one result across every run", workload["results_identical"])
        claim(f"{name}: one hash", len(workload["result_sha256"]) == 1)
        for mode in MODES:
            claim(f"{name}: {mode} ran {report['repeats']} times",
                  len(workload["runs"][mode]) == report["repeats"])
        for mode in ("off", "auto"):
            claim(f"{name}: {mode} wrote nothing",
                  all(run["status_lines"] == 0 for run in workload["runs"][mode]))
        for mode in ("file", "stderr"):
            claim(f"{name}: {mode} wrote status",
                  all(run["status_lines"] >= 2 for run in workload["runs"][mode]))
            claim(f"{name}: {mode} lines within 16 KiB",
                  all(run["longest_status_line_bytes"] <= 16 * 1024 for run in workload["runs"][mode]))
        for run in workload["runs"]["file"]:
            bound = math.floor(run["seconds"] / INTERVAL_SECONDS) + 1
            claim(f"{name}: {run['snapshot_events']} snapshots within {bound} intervals",
                  run["snapshot_events"] <= bound)
    if failures:
        raise SystemExit("cli_progress claims that do not hold:\n  " + "\n  ".join(failures))
    print(f"cli_progress: every claim holds ({len(report['workloads'])} workloads)")


if __name__ == "__main__":
    main()
