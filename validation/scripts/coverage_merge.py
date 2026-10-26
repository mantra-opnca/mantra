#!/usr/bin/env python3
"""Coverage of the workspace merged binary by binary, so no binary's record of a function hides another's.

    coverage_merge.py ROOT REPORT_COMMAND --out target/llvm-cov/merged.json [--jobs N]

`cargo llvm-cov report` hands every test binary to one `llvm-cov` call, and `llvm-cov` keeps the first record
of a function it meets in each source file. A binary that links a crate without calling one of its
inlinable functions (`#[inline]`, or small enough that rustc inlines it across crates) carries an *unused*
record of that function with no counts, and when that binary comes first the function reads as never run,
however many tests ran it: the TUI's `compare` test binary hid `transport_coordinate_tangent` from the
manifolds test that calls it three times. Which record comes first depends on the binaries' names and on
what the linker kept, so a crate's coverage moved with tests added to other crates.

The profile's counts are global (merged by function and structural hash over every process), so a binary
whose record of a function was used reports that function's whole count. This script therefore exports each
binary separately and takes, for every line, region and function of `crates/*/src`, the largest count any
binary reports. REPORT_COMMAND is the verbose output of `cargo llvm-cov report -v`: the binaries and the
profile are the ones `cargo llvm-cov` chose. The output has the shape of `cargo llvm-cov report --json
--summary-only` (`data[0].files[].summary`), which `coverage_summary.py` reads.

What is counted is what `llvm-cov` counts within one binary, merged the way it merges the instantiations of
one function: a function is an instantiation group (one source position), covered when any instantiation
ran; its regions and lines (`llvm-cov report -show-functions`) are those of its best-covered instantiation;
a file's lines and regions are the sums over its functions. For one binary the result equals `llvm-cov`'s
own summary file by file (checked on the manifolds and TUI test binaries when this was written).
"""

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path


def parse_command(text):
    """The `llvm-cov` binary, the profile and the objects of `cargo llvm-cov report -v` (which runs
    `llvm-cov export` for a JSON report and `llvm-cov report` otherwise)."""
    for line in text.splitlines():
        match = re.search(r"Running `(.*llvm-cov (?:report|export) .*)`\s*$", line)
        if match:
            words = shlex.split(match.group(1))
            tool = words[0]
            profile = next(w.split("=", 1)[1] for w in words if w.startswith("-instr-profile="))
            objects = [words[i + 1] for i, w in enumerate(words) if w == "-object"]
            return tool, profile, objects
    sys.exit("coverage_merge: no `llvm-cov report` or `llvm-cov export` command in the report output (run it with -v)")


def under(root, filename):
    try:
        relative = Path(filename).resolve().relative_to(root)
    except ValueError:
        return None
    parts = relative.parts
    if len(parts) < 4 or parts[0] != "crates" or parts[2] != "src":
        return None
    return str(relative)


def function_lines(tool, profile, obj, sources):
    """Each function record's (covered, mapped) lines, by name, from `llvm-cov report -show-functions`:
    `llvm-cov`'s own line count of a function, which a file's line count is the sum of."""
    run = subprocess.run([tool, "report", "-show-functions", "-use-color=0", obj, f"-instr-profile={profile}", *sources],
                         capture_output=True, text=True)
    if run.returncode != 0:
        # A binary that holds none of the sources (a test that only spawns the `mantra` binary) has no
        # function of them; `llvm-cov` says so as this error.
        if "source files must be specified" in run.stderr:
            return {}
        raise RuntimeError(f"llvm-cov report failed on {obj}: {run.stderr.strip()}")
    text = run.stdout
    lines = {}
    for row in text.splitlines():
        words = row.split()
        # Name, regions, missed, cover, lines, missed, cover, branches, missed, cover.
        if len(words) == 10 and words[0] not in ("Name", "TOTAL") and words[4].isdigit() and words[5].isdigit():
            total, missed = int(words[4]), int(words[5])
            lines[words[0]] = (total - missed, total)
    return lines


def export(job):
    """One binary's function groups under `crates/*/src`: (executed, covered regions, regions, covered
    lines, lines), each the largest over the group's instantiations, as `llvm-cov` merges a group."""
    tool, profile, obj, root, sources = job
    root = Path(root)
    lines = function_lines(tool, profile, obj, sources)
    data = json.loads(subprocess.run([tool, "export", "-skip-expansions", obj, f"-instr-profile={profile}"],
                                     capture_output=True, text=True, check=True).stdout)
    groups = {}
    for function in data["data"][0]["functions"]:
        filename = under(root, function["filenames"][0])
        if filename is None or not function["regions"]:
            continue
        first = function["regions"][0]
        key = (filename, first[0], first[1])
        code = [r for r in function["regions"] if r[7] == 0]
        covered_lines, total_lines = lines.get(function["name"], (0, 0))
        found = (function["count"], sum(1 for r in code if r[4] > 0), len(code), covered_lines, total_lines)
        groups[key] = tuple(max(a, b) for a, b in zip(groups.get(key, (0,) * 5), found))
    return groups


def merge(root, tool, profile, objects, jobs):
    sources = sorted(str(p) for p in root.glob("crates/*/src/**/*.rs"))
    groups = {}
    work = [(tool, profile, obj, str(root), sources) for obj in objects]
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
        for found in pool.map(export, work):
            for key, values in found.items():
                groups[key] = tuple(max(a, b) for a, b in zip(groups.get(key, (0,) * 5), values))
    files = {}
    for (name, _, _), (executed, covered_regions, regions, covered_lines, lines) in groups.items():
        block = files.setdefault(name, {kind: {"count": 0, "covered": 0} for kind in ("lines", "functions", "regions")})
        block["functions"]["count"] += 1
        block["functions"]["covered"] += executed > 0
        block["regions"]["count"] += regions
        block["regions"]["covered"] += covered_regions
        block["lines"]["count"] += lines
        block["lines"]["covered"] += covered_lines
    for block in files.values():
        for kind in block.values():
            kind["percent"] = 100.0 * kind["covered"] / kind["count"] if kind["count"] else 0.0
    return {
        "type": "mantra.merged-coverage",
        "objects": len(objects),
        "data": [{"files": [{"filename": str(root / name), "summary": block} for name, block in sorted(files.items())]}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("report_command")
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    tool, profile, objects = parse_command(Path(arguments.report_command).read_text())
    result = merge(root, tool, profile, objects, arguments.jobs)
    Path(arguments.out).write_bytes((json.dumps(result) + "\n").encode())
    print(f"coverage_merge: {len(objects)} binaries merged into {arguments.out}")


if __name__ == "__main__":
    main()
