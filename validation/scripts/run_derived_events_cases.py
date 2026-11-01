#!/usr/bin/env python3
"""Runs every derived-events validation case through the real `mantra` CLI (issue #255).

`python3 validation/scripts/run_derived_events_cases.py .` (binary: $MANTRA_BIN or
./target/release/mantra). First writes the EBE artifacts the `individual`/`ebe` cases read
(`mantra evaluate-population` and `mantra diagnostics` on the oral fixture) and the explicit-eta
twin of those cases, then runs each case: a report lands in validation/derived_events/reports/;
a case that must be refused records the refusal (exit status and message) instead. The thread
invariance case is run twice, at one and four threads.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

STUDY = "validation/derived_events"


def run(binary, root, arguments, check=True):
    result = subprocess.run([binary, *arguments], cwd=root, check=False, capture_output=True,
                            text=True)
    if check and result.returncode != 0:
        raise SystemExit(f"`mantra {' '.join(arguments[:4])}` failed:\n{result.stderr}")
    return result


def main(root):
    root = Path(root)
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    reports = root / STUDY / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    oral = ["fixtures/one_compartment_oral.model.json", "fixtures/one_compartment_oral.events.json"]
    run(binary, root, ["evaluate-population", *oral, "--output",
                       f"{STUDY}/reports/ebe_evaluation.json"])
    run(binary, root, ["diagnostics", *oral, "--output", f"{STUDY}/reports/ebe_diagnostics.json"])
    evaluation = json.loads((reports / "ebe_evaluation.json").read_text())
    eta = next(s["eta"] for s in evaluation["subjects"] if s["subject"] == "subject-2")

    manifest = json.loads((root / STUDY / "fixtures/cases.json").read_text())
    for case in manifest["cases"]:
        request_path = root / case["request_path"]
        if case["oracle"] == "ebe_explicit":
            # The explicit twin of the EBE cases carries the same vector, written here from the
            # evaluation so the two are compared on identical numbers.
            request = json.loads(request_path.read_text())
            request["population"]["source"]["eta"] = eta
            request_path.write_bytes((json.dumps(request, indent=2) + "\n").encode())
        output = root / case["report_path"]
        arguments = [case["command"], case["model"], case["events"], case["request_path"],
                     *case["cli_args"], "--output", str(output)]
        if case["expect_error"]:
            result = run(binary, root, arguments, check=False)
            output.write_bytes((json.dumps({
                "refused": result.returncode != 0,
                "exit_status": result.returncode,
                "message": result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "",
            }, indent=2) + "\n").encode())
            continue
        run(binary, root, arguments)
        if case["oracle"] == "threads":
            again = [case["command"], case["model"], case["events"], case["request_path"],
                     "--threads", "4", "--output", str(output.with_name(output.stem + "_threads4.json"))]
            run(binary, root, again)
    print(f"ran {len(manifest['cases'])} derived-event cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
