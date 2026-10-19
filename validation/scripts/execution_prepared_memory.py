#!/usr/bin/env python3
"""Issue #17: peak heap of an evaluation and a closure before and after a run kept its streams.

A prepared population holds every subject's lowered event stream for the length of the run, where
each pass used to build one subject's stream, read it and drop it. That is memory traded for time,
and this script measures the memory: the allocator-instrumented pass of
`crates/mantra-fit/examples/execution_baseline.rs` (peak live Rust heap above what was live when
the operation began, on the seeded 300 / 1,000 / 10,000-subject cohorts), run on the build of a
baseline revision and on the working tree.

The example writes `execution_baseline_memory.json`, the stage 0 report. This script leaves that
file as it found it and writes the two runs side by side instead.

Usage: execution_prepared_memory.py ROOT BASELINE_REV
Writes ROOT/validation/execution/reports/execution_prepared_population_memory.json.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402

REPORT = "validation/execution/reports/execution_baseline_memory.json"


def memory_run(tree, target):
    """The example's report for the sources in `tree`, with `tree`'s own copy left as it was."""
    report = tree / REPORT
    with tempfile.TemporaryDirectory() as tmp:
        kept = Path(tmp) / "kept.json"
        shutil.copy2(report, kept)
        try:
            base.sh(["cargo", "run", "-q", "--release", "-p", "mantra-fit", "--features",
                     "memory-benchmark", "--example", "execution_baseline"], tree,
                    dict(os.environ, CARGO_TARGET_DIR=str(target)))
            return json.loads(report.read_text())["cohorts"]
        finally:
            shutil.copy2(kept, report)


def main():
    root = Path(sys.argv[1]).resolve()
    baseline_rev = base.sh(["git", "rev-parse", "--verify", f"{sys.argv[2]}^{{commit}}"], root,
                           capture=True)
    worktree = base.baseline_worktree(root, baseline_rev)
    print(f"measuring baseline {baseline_rev[:10]} ...", flush=True)
    before = memory_run(worktree, root / "target/consolidation-baseline-target")
    print("measuring working tree ...", flush=True)
    after = memory_run(root, root / "target")
    if [c["records"] for c in before] != [c["records"] for c in after]:
        sys.exit("the two builds measured different cohorts")
    report = {
        "issue": 17,
        "description": "Peak incremental Rust heap of one single-thread evaluation and closure, "
                       "before and after a run kept its subjects' lowered streams.",
        "baseline": baseline_rev,
        "head": base.sh(["git", "rev-parse", "HEAD"], root, capture=True),
        "cohorts": [{"subjects": b["subjects"], "records": b["records"],
                     "population": a["population"],
                     "before": {"evaluation": b["evaluation"], "closure": b["closure"]},
                     "after": {"evaluation": a["evaluation"], "closure": a["closure"]}}
                    for b, a in zip(before, after)],
    }
    out = root / "validation/execution/reports/execution_prepared_population_memory.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
