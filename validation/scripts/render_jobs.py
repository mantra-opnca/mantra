"""Renders validation/jobs/README.md's tables from reports/byte_identity.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_jobs.py [ROOT] [--check]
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


def cell_of(mode, identical):
    if not mode["ran"]:
        return f"skipped: {mode['reason']}"
    word = "✓ identical" if identical else "✕ differs"
    state = mode.get("job_state")
    return f"{word} ({state})" if state else word


def summary_block(report):
    workloads = report["workloads"]
    identical = sum(1 for w in workloads if w["identical"])
    r = report["r"]
    rows = [
        ["Workloads whose every mode wrote the same bytes", f"{identical} / {len(workloads)}"],
        ["Modes compared", ", ".join(MODES)],
        ["R", "ran" if r["available"] else f"skipped: {r['reason']}"],
        ["Machine", report["machine"]],
        ["MANTRA revision", f"`{report['head']}`" + (" (dirty tree)" if report.get("working_tree_dirty") else "")],
    ]
    return table(["", ""], ["---", "---"], rows)


def workloads_block(report):
    rows = []
    for w in report["workloads"]:
        rows.append([
            f"`{w['workload']}`",
            f"{w['files_compared']} {'files of the bundle' if w['result'] == 'bundle' else 'output file'}",
            *[cell_of(w["modes"][m], m in w["modes_identical"]) for m in MODES],
        ])
    header = ["Workload", "Compared", *MODES]
    return table(header, ["---", "---", *["---"] * len(MODES)], rows)


def monitor_block(report):
    rows = []
    for w in report["workloads"]:
        m = w["modes"]["monitored"]
        rows.append([
            f"`{w['workload']}`",
            str(m.get("monitor_frames")),
            str(m.get("monitor_redraws")),
            "✓ run ended on screen" if m.get("monitor_saw_outcome") else "✕ the outcome was not on the last frame",
            str(m.get("monitor_exit")),
        ])
    return table(["Workload", "Frames", "Redraws", "Last frame", "Exit"], ["---", "---:", "---:", "---", "---:"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "jobs"
    report = json.loads((layer / "reports" / "byte_identity.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "workloads": workloads_block(report),
        "monitor": monitor_block(report),
        "provenance": describe(report),
    }
    path = readme_path(layer, "full")
    before = path.read_text()
    splice_readme_blocks(layer, "full", blocks, TITLE, "jobs-evidence")
    if args.check:
        after = path.read_text()
        path.write_bytes(before.encode())
        if after != before:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_jobs.py")


if __name__ == "__main__":
    main()
