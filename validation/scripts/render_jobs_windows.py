"""Renders the Windows section of validation/jobs/README.md from reports/windows_detachment.json.

`--check` writes nothing and fails when the page is out of date. A tree without the report (it is
measured on Windows, on demand) leaves the page as it is.

    python3 validation/scripts/render_jobs_windows.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import readme_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Detached jobs change no byte of a result (issue #189, Stage 2)"
MODES = ["cli", "job", "monitored", "r", "project"]


def yes(value):
    return "yes" if value else "no"


def ended(arm):
    outcome = arm.get("outcome") or {}
    if outcome.get("kind") == "exited":
        return f"`{arm['state']}`, exited {outcome.get('code')}"
    if outcome.get("kind") == "lost":
        return f"`{arm['state']}`, lost"
    return f"`{arm['state']}`"


def arms_block(report):
    arms = report["arms"]
    submitter, terminal, forbids = arms["submitter_killed"], arms["terminal_closed"], arms["terminal_forbids_breakaway"]
    cancel, supervisor = arms["cancel_tree"], arms["supervisor_killed"]
    rows = [
        ["The submitter (`job submit --wait`) is killed",
         f"supervisor alive after: {yes(submitter['supervisor_alive_after'])}", ended(submitter)],
        ["The submitter's kill-on-close job object is closed, breakaway allowed (a terminal closing)",
         f"supervisor alive after: {yes(terminal['supervisor_alive_after'])}", ended(terminal)],
        ["The same, breakaway forbidden",
         f"supervisor alive after: {yes(forbids['supervisor_alive_after'])}; "
         f"`supervisor.log` says so: {yes(forbids['supervisor_log_notes_no_breakaway'])}",
         f"{ended(forbids)}; reconciled: {ended(forbids['after_reconcile'])}"],
        [f"`job cancel --wait` of a command whose tree is {len(cancel['tree'])} processes",
         f"alive before: {cancel['alive_before_cancel']}, after: {cancel['alive_after_cancel']}; "
         f"cancelled in {cancel['cancel_seconds']} s",
         f"{ended(cancel)}, `cancelled: {str(cancel['cancelled']).lower()}`, output written: {yes(cancel['output_written'])}"],
        ["The supervisor alone is killed",
         f"`supervisor_alive`: {str(supervisor['supervisor_alive']).lower()}; command alive after: "
         f"{yes(supervisor['command_alive_after'])}",
         f"{ended(supervisor)}; reconciled: {ended(supervisor['after_reconcile'])}"],
    ]
    return table(["What happens", "Observed", "The job reads"], ["---", "---", "---"], rows)


def identity_block(report):
    rows = []
    for w in report["workloads"]:
        cells = []
        for m in MODES:
            mode = w["modes"][m]
            if not mode["ran"]:
                cells.append(f"skipped: {mode['reason']}")
            else:
                word = "✓ identical" if m in w["modes_identical"] else "✕ differs"
                state = mode.get("job_state")
                cells.append(f"{word} ({state})" if state else word)
        rows.append([f"`{w['workload']}`", *cells])
    return table(["Workload", *MODES], ["---", *["---"] * len(MODES)], rows)


def summary_block(report):
    rows = [
        ["Machine", f"{report['machine']} ({report['windows_version']})"],
        ["R", "ran" if report["r"]["available"] else f"skipped: {report['r']['reason']}"],
        ["MANTRA revision", f"`{report['head']}`" + (" (dirty tree)" if report.get("working_tree_dirty") else "")],
    ]
    return table(["", ""], ["---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "jobs"
    source = layer / "reports" / "windows_detachment.json"
    if not source.exists():
        return
    report = json.loads(source.read_text())
    blocks = {
        "windows-summary": summary_block(report),
        "windows-arms": arms_block(report),
        "windows-identity": identity_block(report),
        "windows-provenance": describe(report),
    }
    path = readme_path(layer, "full")
    before = path.read_text()
    splice_readme_blocks(layer, "full", blocks, TITLE, "jobs-evidence")
    if args.check:
        after = path.read_text()
        path.write_bytes(before.encode())
        if after != before:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_jobs_windows.py")


if __name__ == "__main__":
    main()
