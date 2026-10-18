"""Asserts what validation/jobs/README.md states about reports/byte_identity.json.

    python3 validation/scripts/verify_jobs.py [ROOT]
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    report = json.loads((Path(args.root) / "validation" / "jobs" / "reports" / "byte_identity.json").read_text())
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    workloads = report["workloads"]
    claim("two workloads, one writing a bundle and one an output file",
          sorted(w["result"] for w in workloads) == ["bundle", "output"])
    for w in workloads:
        name = w["workload"]
        modes = w["modes"]
        claim(f"{name}: cli, job, monitored and r ran", all(modes[m]["ran"] for m in ("cli", "job", "monitored", "r")))
        claim(f"{name}: the project mode ran for the bundle workload and was skipped by name for the other",
              modes["project"]["ran"] == (w["result"] == "bundle"))
        claim(f"{name}: every mode that ran wrote the same bytes", w["identical"])
        claim(f"{name}: something was compared", w["files_compared"] > 0)
        for m in ("job", "monitored", "r", "project"):
            if modes[m]["ran"]:
                claim(f"{name}: the {m} job completed", modes[m].get("job_state") == "completed")
        claim(f"{name}: the feed the supervisor injected ended in run_completed",
              modes["job"].get("feed_last_event") == "run_completed")
        claim(f"{name}: the monitor drew frames and saw the run end",
              (modes["monitored"].get("monitor_redraws") or 0) > 0 and modes["monitored"].get("monitor_saw_outcome"))
        claim(f"{name}: the monitor exited cleanly", modes["monitored"].get("monitor_exit") == 0)
    claim("R ran against the same CLI version", report["r"]["available"] and report["r"]["package_cli_version"] == report["cli_version"])
    claim("the report is stamped with its revision", bool(report.get("head")))
    if failures:
        raise SystemExit("validation/jobs: " + "; ".join(failures))
    print("validation/jobs: every claim holds")


if __name__ == "__main__":
    main()
