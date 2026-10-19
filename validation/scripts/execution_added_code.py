#!/usr/bin/env python3
"""Issue #17: what a step's added code costs commands whose own code it does not change.

A step that instantiates a kernel loop for more carriers grows the binary, and under the release
profile (thin LTO, one codegen unit) that can move the code of everything else. The step-timing
table shows it as rows of untouched fits a few percent either side of 1x, at a handful of
repetitions each, which cannot tell a shift from scatter. This script times a few such fits on the
build of BASELINE and on the working tree with many interleaved repetitions, and times a byte
copy of the working tree's binary beside them: the copy against the original is the resolution of
the measurement, and a difference between the builds counts only where it exceeds that.

Usage: execution_added_code.py ROOT BASELINE [REPORT_NAME]
Writes ROOT/validation/execution/reports/REPORT_NAME (default execution_added_code.json).
"""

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
from execution_prepared_timing import CASES  # noqa: E402

REPETITIONS = 41
# Fits no carrier step changes the path of beyond the closed-form passes of stage 3's first step,
# at one thread and at several.
SELECTED = [
    ("fit, no covariate, 48 subjects", 1),
    ("fit, no covariate, 48 subjects", 8),
    ("fit, numeric covariate, 60 subjects", 8),
    ("fit, no covariate, 8 subjects", 8),
]


def main():
    root = Path(sys.argv[1]).resolve()
    name = sys.argv[3] if len(sys.argv) > 3 else "execution_added_code.json"
    baseline_rev = base.sh(["git", "rev-parse", "--verify", f"{sys.argv[2]}^{{commit}}"], root,
                           capture=True)
    worktree = base.baseline_worktree(root, baseline_rev)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("building working tree ...", flush=True)
        after = tmp / "mantra-after"
        shutil.copy2(base.build(root, root / "target")[1], after)
        print(f"building baseline {baseline_rev[:10]} ...", flush=True)
        before = tmp / "mantra-before"
        shutil.copy2(base.build(worktree, root / "target/consolidation-baseline-target")[1], before)
        copy = tmp / "mantra-after-copy"
        shutil.copy2(after, copy)
        binaries = {"before": before, "after": after, "after_copy": copy}
        sizes = {side: binary.stat().st_size for side, binary in binaries.items()}

        for case, threads in SELECTED:
            arguments = CASES[case][1]
            environment = dict(os.environ, RAYON_NUM_THREADS=str(threads))
            samples = {side: [] for side in binaries}
            sides = list(binaries.items())
            for repetition in range(REPETITIONS):
                # Rotated, so that no build always runs after the same other one.
                shift = repetition % len(sides)
                for side, binary in sides[shift:] + sides[:shift]:
                    command = [str(binary), *arguments, "--threads", str(threads)]
                    start = time.perf_counter()
                    done = subprocess.run(command, cwd=root, capture_output=True, env=environment)
                    samples[side].append(time.perf_counter() - start)
                    if done.returncode:
                        sys.exit(f"{case} ({side}, threads {threads}) failed:\n"
                                 f"{done.stderr.decode()[-2000:]}")
            row = {"case": case, "threads": threads, "repetitions": REPETITIONS,
                   "samples_s": samples,
                   **{f"{side}_s": statistics.median(values) for side, values in samples.items()}}
            rows.append(row)
            print(f"{case:40s} threads {threads:>2d}  before {row['before_s'] * 1e3:7.2f} ms  "
                  f"after {row['after_s'] * 1e3:7.2f} ms  copy {row['after_copy_s'] * 1e3:7.2f} ms",
                  flush=True)

    report = {
        "issue": 17,
        "baseline": baseline_rev,
        "head": base.sh(["git", "rev-parse", "HEAD"], root, capture=True),
        "working_tree_dirty": bool(base.sh(["git", "status", "--porcelain", "--untracked-files=no"],
                                           root, capture=True)),
        "logical_cores": os.cpu_count(),
        "method": "wall time of the release CLI on three binaries in rotation: the baseline's "
                  "build, the working tree's, and a byte copy of the working tree's (the control: "
                  "its distance from the original is what the measurement resolves). Median of "
                  "the repetitions, raw samples kept; the ambient pool is held to the request.",
        "binary_bytes": {"before": sizes["before"], "after": sizes["after"]},
        "rows": rows,
    }
    out = root / "validation/execution/reports" / name
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
