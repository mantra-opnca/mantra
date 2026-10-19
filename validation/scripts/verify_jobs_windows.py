"""Asserts what validation/jobs/README.md states about reports/windows_detachment.json (issue #292).

    python3 validation/scripts/verify_jobs_windows.py [ROOT]
"""

import argparse
import json
from pathlib import Path

CANCELLED_EXIT_CODE = 0xC000013A - (1 << 32)  # STATUS_CONTROL_C_EXIT as an i32


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    report = json.loads((Path(args.root) / "validation" / "jobs" / "reports" / "windows_detachment.json").read_text())
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    arms = report["arms"]
    claim("measured on Windows", report["machine"].startswith("Windows"))

    submitter = arms["submitter_killed"]
    claim("a killed submitter leaves the supervisor running", submitter["supervisor_alive_after"])
    claim("a job whose submitter was killed completes", submitter["state"] == "completed")

    terminal = arms["terminal_closed"]
    claim("closing a terminal's job object that allows breakaway leaves the supervisor running",
          terminal["supervisor_alive_after"] and not terminal["supervisor_log_notes_no_breakaway"])
    claim("that job completes", terminal["state"] == "completed")

    forbids = arms["terminal_forbids_breakaway"]
    claim("a job object that forbids breakaway is named in supervisor.log", forbids["supervisor_log_notes_no_breakaway"])
    claim("closing it ends the supervisor and the command", not forbids["supervisor_alive_after"] and not forbids["command_alive_after"])
    claim("that job reads unknown, never a success or failure", forbids["state"] == "unknown")
    claim("it is reconciled as lost and stays unknown",
          forbids["reconciled"] and forbids["after_reconcile"]["state"] == "unknown"
          and (forbids["after_reconcile"]["outcome"] or {}).get("kind") == "lost")

    cancel = arms["cancel_tree"]
    claim("the cancelled command's tree is three processes, all alive before",
          len(cancel["tree"]) >= 3 and cancel["alive_before_cancel"] == len(cancel["tree"]))
    claim("no process of the tree is alive after the cancel", cancel["alive_after_cancel"] == 0)
    claim("the cancelled job reads cancelled", cancel["state"] == "cancelled" and cancel["cancelled"] is True)
    claim("it exited with STATUS_CONTROL_C_EXIT",
          cancel["outcome"] == {"kind": "exited", "code": CANCELLED_EXIT_CODE})
    claim("a cancelled command writes no result", not cancel["output_written"] and cancel["result_present"] is False)
    claim("the supervisor ended after writing the exit record", not cancel["supervisor_alive_after"])

    supervisor = arms["supervisor_killed"]
    claim("a killed supervisor reads unknown with supervisor_alive false",
          supervisor["state"] == "unknown" and supervisor["supervisor_alive"] is False)
    claim("the command outlives a dead supervisor, as on unix", supervisor["command_alive_after"])
    claim("it is reconciled as lost and stays unknown",
          supervisor["reconciled"] and supervisor["after_reconcile"]["state"] == "unknown"
          and supervisor["after_reconcile"]["lost_reason"] == "the supervisor was killed")

    for w in report["workloads"]:
        name = w["workload"]
        modes = w["modes"]
        claim(f"{name}: cli, job and monitored ran", all(modes[m]["ran"] for m in ("cli", "job", "monitored")))
        claim(f"{name}: every mode that ran wrote the same bytes", w["identical"])
        for m in ("job", "monitored", "r", "project"):
            if modes[m]["ran"]:
                claim(f"{name}: the {m} job completed", modes[m].get("job_state") == "completed")
    claim("the report is stamped with its revision", bool(report.get("head")))
    if failures:
        raise SystemExit("validation/jobs (Windows): " + "; ".join(failures))
    print("validation/jobs (Windows): every claim holds")


if __name__ == "__main__":
    main()
