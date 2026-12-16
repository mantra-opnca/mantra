#!/usr/bin/env python3
"""Render the coverage tables of `validation/coverage/README.md` from `reports/coverage.json` and
`floors.json` (issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_coverage.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from readme_blocks import render, table  # noqa: E402

WORST_FILES = 20
SLOWEST_BINARIES = 15


def crates_block(report, floors):
    rows = []
    for crate, block in report["crates"].items():
        lines, regions, functions = block["lines"], block["regions"], block["functions"]
        floor = floors["crates"].get(crate)
        rows.append([
            f"`{crate}`", f"{lines['covered']:,} / {lines['total']:,}", f"{lines['percent']:.2f}%",
            f"{regions['percent']:.2f}%", f"{functions['percent']:.2f}%", "none" if floor is None else f"{floor:.2f}%",
        ])
    total = report["workspace"]
    rows.append([
        "**workspace**", f"{total['lines']['covered']:,} / {total['lines']['total']:,}", f"**{total['lines']['percent']:.2f}%**",
        f"{total['regions']['percent']:.2f}%", f"{total['functions']['percent']:.2f}%", "",
    ])
    return "\n".join([
        f"Measured at {evidence_provenance.describe(report)}.",
        "",
        table(["Crate", "Lines covered", "Lines", "Regions", "Functions", "Floor (lines)"], ["---", "---:", "---:", "---:", "---:", "---:"], rows),
    ])


def files_block(report):
    ranked = sorted(
        ((f["lines"]["total"] - f["lines"]["covered"], f["lines"]["percent"], path) for path, f in report["files"].items()),
        reverse=True,
    )[:WORST_FILES]
    rows = [[f"`{path}`", f"{missed:,}", f"{percent:.2f}%"] for missed, percent, path in ranked]
    return table(["File", "Uncovered lines", "Lines covered"], ["---", "---:", "---:"], rows)


def binaries_block(report):
    """The slowest test binaries of the run (issue #431): what bounds its wall time."""
    run = report.get("run")
    binaries = report.get("binaries", [])
    if run is None:
        return "No per-binary times were recorded for this report (it predates `coverage_run.py`, issue #431)."
    total = sum(b["seconds"] for b in binaries)
    rows = [[f"`{b['name']}`", f"{b['seconds']:,.0f}", "passed" if b["status"] == 0 else f"exit {b['status']}"]
            for b in binaries[:SLOWEST_BINARIES]]
    return "\n".join([
        f"{len(binaries)} test binaries, {run['jobs']} at a time: {run['wall_seconds'] / 60:,.0f} minutes of wall time "
        f"for {total / 60:,.0f} minutes of binary time.",
        "",
        table(["Test binary", "Seconds", "Status"], ["---", "---:", "---"], rows),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = json.loads((root / "validation/coverage/reports/coverage.json").read_text())
    floors = json.loads((root / "validation/coverage/floors.json").read_text())
    render(
        root / "validation/coverage/README.md",
        {"crates": crates_block(report, floors), "files": files_block(report), "binaries": binaries_block(report)},
        arguments.check,
        "python3 validation/scripts/render_coverage.py .",
    )


if __name__ == "__main__":
    main()
