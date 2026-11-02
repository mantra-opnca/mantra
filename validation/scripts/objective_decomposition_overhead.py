#!/usr/bin/env python3
"""What recording the objective decomposition costs (issue #225), on demand.

Builds `mantra` at the revision before issue #225 (`BASELINE`, in a worktree under `target/`) and
at the working tree, then runs both on #46's parent/metabolite cohort: `evaluate-population`
(repeated) and a 100-iteration `fit`, alternating the two binaries so a drift of the machine falls
on both. Each run's wall time and peak resident set are read from the child's own resource usage.
The objective each run reports must be the same bits at both revisions: the decomposition is
recorded beside the objective's fold and never changes it.

Writes `validation/multi_endpoint_likelihood_contributions/reports/overhead.json`, stamped with
the revision it ran at.

Usage: objective_decomposition_overhead.py [ROOT] [--baseline REV] [--repeats N]
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASELINE = "497742c6"  # the last commit before issue #225's changes
EVENTS = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
MODEL = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json"
INITIAL = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json"
OUT = "validation/multi_endpoint_likelihood_contributions/reports/overhead.json"


def sh(command, cwd):
    subprocess.run(command, cwd=cwd, check=True)


def baseline_binary(root, revision):
    worktree = root / "target/objective-decomposition-baseline"
    if not worktree.exists():
        sh(["git", "worktree", "add", "-q", "--detach", str(worktree), revision], root)
    else:
        sh(["git", "checkout", "-q", "--detach", revision], worktree)
    target = root / "target/objective-decomposition-baseline-target"
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-cli", "--target-dir", str(target)], worktree)
    return target / "release/mantra"


def measured(binary, arguments, root):
    """Wall seconds, peak resident bytes and stdout-free output of one child run."""
    start = time.perf_counter()
    child = subprocess.Popen([str(binary), *arguments], cwd=root, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    _, status, usage = os.wait4(child.pid, 0)
    seconds = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"{binary} {' '.join(arguments)} failed")
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    peak = usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024
    return seconds, peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "validation/scripts"))
    import evidence_provenance

    sh(["cargo", "build", "-q", "--release", "-p", "mantra-cli"], root)
    binaries = {"baseline": baseline_binary(root, args.baseline), "current": root / "target/release/mantra"}
    rows = {}
    objectives = {}
    with tempfile.TemporaryDirectory() as tmp:
        cases = {
            "evaluate-population": lambda out: ["evaluate-population", MODEL, EVENTS, "--output", out],
            "fit": lambda out: ["fit", INITIAL, EVENTS, "--max-iterations", "100", "--no-uncertainty",
                                "--output", out],
        }
        for case, command in cases.items():
            repeats = args.repeats if case == "evaluate-population" else max(3, args.repeats // 5)
            samples = {name: {"seconds": [], "peak_bytes": []} for name in binaries}
            for repeat in range(repeats):
                for name, binary in binaries.items():
                    out = str(Path(tmp) / f"{case}-{name}-{repeat}.json")
                    seconds, peak = measured(binary, command(out), root)
                    samples[name]["seconds"].append(seconds)
                    samples[name]["peak_bytes"].append(peak)
                    objectives.setdefault(case, {})[name] = json.loads(Path(out).read_text())["objective"]
            rows[case] = {
                name: {
                    "repeats": repeats,
                    "median_seconds": statistics.median(s["seconds"]),
                    "min_seconds": min(s["seconds"]),
                    "median_peak_bytes": statistics.median(s["peak_bytes"]),
                }
                for name, s in samples.items()
            }
            rows[case]["time_ratio"] = rows[case]["current"]["median_seconds"] / rows[case]["baseline"]["median_seconds"]
            rows[case]["peak_ratio"] = rows[case]["current"]["median_peak_bytes"] / rows[case]["baseline"]["median_peak_bytes"]
            rows[case]["same_objective_bits"] = objectives[case]["baseline"] == objectives[case]["current"]
    report = {
        "schema": "mantra.validation.objective-decomposition-overhead/v1",
        "baseline": args.baseline,
        "machine": {"platform": sys.platform, "cpu_count": os.cpu_count()},
        "cases": rows,
    }
    evidence_provenance.stamp(report, root)
    (root / OUT).write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(rows, indent=2))
    if not all(rows[case]["same_objective_bits"] for case in rows):
        raise SystemExit("the objective moved between the revisions")


if __name__ == "__main__":
    main()
