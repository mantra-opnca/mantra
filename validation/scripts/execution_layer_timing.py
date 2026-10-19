#!/usr/bin/env python3
"""Issue #17, stage 1: wall time of the commands the execution layer rescheduled, before and after.

`mantra-exec` moved every thread pool in the workspace behind one layer: a nested region inherits
the enclosing pool instead of building its own, and an outer axis (replicate fits, importance
sampling draws, exploration points, decision candidates) runs on independent workers inside the
requested thread count. Neither may change a result, which is the invariance gate's business. This
script measures what it did to wall time, per command and per thread request, against the build of
a baseline revision.

Both builds run here, interleaved, on whatever else the machine is doing: run it on an idle
machine. Each cell is the median of its repetitions and the raw samples are kept. The outputs of
the two builds are also compared (wall-clock fields removed), so a row cannot be faster by
computing something else.

`before_outer_width` records, per case, how many threads the baseline's *outer* loop used when a
thread count was requested: `request` where it honoured the request, `machine` where it ignored it
and ran on every core. A row that reads as a slowdown at `--threads 1` on a `machine` case is the
request being honoured for the first time, not a regression.

Usage: execution_layer_timing.py ROOT BASELINE_REV
Writes ROOT/validation/execution/reports/execution_layer_timing.json.
"""

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402
from execution_invariance import scrub  # noqa: E402

BASIC = "validation/basic/fixtures"
EXPLORE = "validation/explore/fixtures"
DECISION = "validation/decision/fixtures"
SAMPLING = "validation/design_sampling/fixtures"
GEOMETRIC = "validation/geometric_uncertainty"
LARGE = "validation/large_scale/fixtures"
SIMPLE = [f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json"]

# name -> (what the outer loop is, arguments, thread requests, repetitions, the baseline's outer
# width under a thread request). `None` is no `--threads`: the ambient pool, every core.
CASES = {
    "design-sampling, oral": (
        "400 replicate fits per schedule",
        ["design-sampling", f"{SAMPLING}/oral.model.json", f"{SAMPLING}/oral.events.json",
         f"{SAMPLING}/oral.design-request.json"],
        [None, 2, 4, 8], 1, "request"),
    "design-sampling, iv bolus": (
        "replicate fits",
        ["design-sampling", f"{SAMPLING}/iv_bolus.model.json", f"{SAMPLING}/iv_bolus.events.json",
         f"{SAMPLING}/iv_bolus.design-request.json"],
        [None, 1, 4], 3, "request"),
    "sir": (
        "200 candidate draws per stage",
        ["sir", f"{GEOMETRIC}/fixtures/positive_initial.model.json",
         f"{GEOMETRIC}/fixtures/population.events.json",
         "--fit-result", f"{GEOMETRIC}/reports/positive_fit.json",
         "--request", "validation/sir/fixtures/conventional.sir-request.json"],
        [None, 1, 4, 8], 5, "machine"),
    "explore, Sobol' points": (
        "exploration points",
        ["explore", f"{EXPLORE}/simple.model.json", f"{EXPLORE}/simple.events.json",
         f"{EXPLORE}/sobol_held.request.json"],
        [None, 1, 4], 5, "request"),
    "design, Sobol' scan": (
        "128 decision candidates",
        ["design", f"{DECISION}/decision_oral.model.json", f"{DECISION}/decision_oral.events.json",
         "validation/execution/fixtures/sobol_scan.decision-request.json"],
        [None, 1, 4], 5, "machine"),
    "fit, 8 subjects": (
        "none: one fit",
        ["fit", *SIMPLE, "--no-uncertainty"],
        [None, 1, 4, 8], 5, "request"),
    "fit, 8 subjects, AGQ 5 nodes": (
        "none: one fit",
        ["fit", *SIMPLE, "--agq-nodes", "5", "--max-iterations", "6", "--no-uncertainty"],
        [None, 4, 8], 5, "request"),
    "fit, 300 subjects": (
        "none: one fit",
        ["fit", f"{LARGE}/sparse_multidose_study_initial.model.json",
         f"{LARGE}/sparse_multidose_study.events.json", "--no-uncertainty",
         "--max-iterations", "10"],
        [None, 1, 4, 8, 14], 3, "request"),
}


def measure(root, baseline, cases, cap_ambient_pool=False):
    """Times `cases` on the build of `baseline` and on the working tree, interleaved.

    `cases` maps a name to `(arguments, thread requests, repetitions)`; `None` among the requests
    is no `--threads`. Returns the baseline's full revision and one row per case and request,
    holding the medians, the raw samples and whether the two builds wrote identical outputs.

    `cap_ambient_pool` also holds the ambient pool of both builds to the request
    (`RAYON_NUM_THREADS`). A build that maps a loop outside every region runs that loop on the
    ambient pool whatever `--threads` says; capped, both builds use the cores the row names.
    """
    baseline_rev = base.sh(["git", "rev-parse", "--verify", f"{baseline}^{{commit}}"], root,
                           capture=True)
    worktree = base.baseline_worktree(root, baseline_rev)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Copied aside, as in the gate: the comparison is of the tree as it stood at the start.
        print("building working tree ...", flush=True)
        after = tmp / "mantra-after"
        shutil.copy2(base.build(root, root / "target")[1], after)
        print(f"building baseline {baseline_rev[:10]} ...", flush=True)
        before = tmp / "mantra-before"
        shutil.copy2(base.build(worktree, root / "target/consolidation-baseline-target")[1], before)
        # Both builds read the working tree's fixtures: the inputs are the same by construction.
        binaries = {"before": before, "after": after}

        for name, (arguments, requests, repetitions) in cases.items():
            for threads in requests:
                samples = {side: [] for side in binaries}
                digests = {side: set() for side in binaries}
                for _ in range(repetitions):
                    for side, binary in binaries.items():
                        output = tmp / f"{side}.json"
                        output.unlink(missing_ok=True)
                        command = [str(binary), *arguments, "--output", str(output)]
                        environment = dict(os.environ)
                        if threads is not None:
                            command += ["--threads", str(threads)]
                            if cap_ambient_pool:
                                environment["RAYON_NUM_THREADS"] = str(threads)
                        start = time.perf_counter()
                        done = subprocess.run(command, cwd=root, capture_output=True,
                                              env=environment)
                        samples[side].append(time.perf_counter() - start)
                        if done.returncode or not output.exists():
                            sys.exit(f"{name} ({side}, threads {threads}) failed:\n"
                                     f"{done.stderr.decode()[-2000:]}")
                        digests[side].add(hashlib.sha256(scrub(output.read_bytes())).hexdigest())
                identical = digests["before"] == digests["after"] and len(digests["after"]) == 1
                row = {
                    "case": name,
                    "arguments": arguments,
                    "threads": threads,
                    "repetitions": repetitions,
                    "before_s": statistics.median(samples["before"]),
                    "after_s": statistics.median(samples["after"]),
                    "samples_s": samples,
                    "outputs_identical": identical,
                    "ambient_pool_capped": cap_ambient_pool and threads is not None,
                }
                rows.append(row)
                print(f"{name:40s} threads {str(threads):>4s}  before {row['before_s']:8.3f} s  "
                      f"after {row['after_s']:8.3f} s  identical {identical}", flush=True)
    return baseline_rev, rows


def write_report(root, name, stage, baseline_rev, rows):
    """Writes the timing report and fails if any command's output differs between the builds."""
    report = {
        "issue": 17,
        "stage": stage,
        "baseline": baseline_rev,
        "head": base.sh(["git", "rev-parse", "HEAD"], root, capture=True),
        "working_tree_dirty": bool(base.sh(["git", "status", "--porcelain", "--untracked-files=no"],
                                           root, capture=True)),
        "logical_cores": os.cpu_count(),
        "method": "wall time of the release CLI, both builds interleaved, median of the "
                  "repetitions; outputs compared with wall-clock fields removed",
        "rows": rows,
    }
    out = root / "validation/execution/reports" / name
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    if not all(row["outputs_identical"] for row in rows):
        sys.exit("a command's output differs between the two builds")
    print(f"wrote {out.relative_to(root)}")


def main():
    root = Path(sys.argv[1]).resolve()
    baseline_rev, rows = measure(
        root, sys.argv[2],
        {name: (arguments, requests, repetitions)
         for name, (_, arguments, requests, repetitions, _) in CASES.items()})
    for row in rows:
        outer, _, _, _, before_outer_width = CASES[row["case"]]
        row["outer_axis"] = outer
        row["before_outer_width"] = "machine" if row["threads"] is None else before_outer_width
    write_report(root, "execution_layer_timing.json", 1, baseline_rev, rows)


if __name__ == "__main__":
    main()
