#!/usr/bin/env python3
"""Per-crate and per-file test coverage of the workspace (issue #174).

    coverage_summary.py ROOT LLVM_COV.json [--out validation/coverage/reports/coverage.json]

`just coverage` runs the tests `just check` runs (library, binary and integration tests, and the one
example with a test) under `cargo llvm-cov`, merges every test binary's coverage (`coverage_merge.py`, so
no binary's unused record of a function hides another's counts) and hands the merged summary here. This keeps
the production sources of `crates/*/src`, groups them by crate, and writes lines, functions and regions
(covered, total, percent) for each crate and each file, stamped with the revision it ran at
(`evidence_provenance.py`), with each test binary's time from `coverage_run.py` (issue #431).

What the number means: the share of production lines and regions that the tests `just check` runs execute.
It leaves out the `#[ignore]`d heavy tests (`just check-heavy`) and the on-demand studies, so a path only
they reach reads as uncovered here. Tests, examples and `crates/support` are not production code and are not
counted.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

OUT = "validation/coverage/reports/coverage.json"
TIMES = "target/llvm-cov/binary_times.json"


def share(block):
    return {"covered": block["covered"], "total": block["count"], "percent": round(block["percent"], 2)}


def totals(blocks):
    out = {}
    for kind in ("lines", "functions", "regions"):
        covered = sum(block[kind]["covered"] for block in blocks)
        total = sum(block[kind]["count"] for block in blocks)
        out[kind] = {"covered": covered, "total": total, "percent": round(100.0 * covered / total, 2) if total else 100.0}
    return out


def summarize(root, export):
    root = Path(root).resolve()
    crates, files = {}, {}
    for entry in export["data"][0]["files"]:
        path = Path(entry["filename"])
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            continue
        parts = relative.parts
        if len(parts) < 4 or parts[0] != "crates" or parts[2] != "src":
            continue
        crate = parts[1]
        crates.setdefault(crate, []).append(entry["summary"])
        files[str(relative)] = {kind: share(entry["summary"][kind]) for kind in ("lines", "functions", "regions")}
    return {
        "tool": "cargo llvm-cov (lines, functions, regions of crates/*/src)",
        "scope": "the tests `just check` runs; not the heavy or on-demand tests",
        "workspace": totals([s for blocks in crates.values() for s in blocks]),
        "crates": {name: totals(blocks) for name, blocks in sorted(crates.items())},
        "files": dict(sorted(files.items())),
    }


def run_times(path):
    """What `coverage_run.py` recorded (issue #431): the concurrency, the wall time of the test runs
    and each test binary's time and exit status, slowest first. Nothing when it did not run."""
    try:
        times = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return {"run": {"jobs": times["jobs"], "wall_seconds": times["wall_seconds"]}, "binaries": times["binaries"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("export")
    parser.add_argument("--out", default=OUT)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = summarize(root, json.loads(Path(arguments.export).read_text()))
    report.update(run_times(root / TIMES))
    evidence_provenance.stamp(report, root)
    out = root / arguments.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"{'crate':24} {'lines':>8} {'regions':>8} {'functions':>10}")
    for name, block in report["crates"].items():
        print(f"{name:24} {block['lines']['percent']:7.2f}% {block['regions']['percent']:7.2f}% {block['functions']['percent']:9.2f}%")
    block = report["workspace"]
    print(f"{'workspace':24} {block['lines']['percent']:7.2f}% {block['regions']['percent']:7.2f}% {block['functions']['percent']:9.2f}%")


if __name__ == "__main__":
    main()
