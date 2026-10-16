#!/usr/bin/env python3
"""Issue #17: only `mantra-exec` schedules parallel work.

Library code cannot use rayon at all, because no other crate depends on it. This closes the two
remaining doors: a crate re-adding the dependency, and an example or test reaching rayon through a
dev-dependency. A thread pool or a parallel iterator outside the execution layer is how an outer
loop ends up nested on one worker stack, ignoring the requested thread count, or reporting a
scheduling-dependent error, so it is a gate failure rather than a review comment.

The allow-list is the two examples that measure what a raw pool costs.

Issue #174 adds two rules that keep `mantra_exec::recording` exact. Library code starts no thread
of its own outside the execution layer and the CLI's status thread: work on such a thread carries
no task context, so a recording would silently miss it. And no test takes a process-wide lock
(`static NAME: Mutex<()>`): a recording counts its own work, so a test that needs one is reading
counters that are not its own.

Usage: check_execution_layer.py [ROOT]
"""

import re
import sys
from pathlib import Path

LAYER = "crates/mantra-exec"
RAW_POOL_MEASUREMENTS = {
    "crates/mantra-fit/examples/execution_baseline.rs",
    "crates/mantra-fit/examples/agq_parallel_scaling.rs",
}
USE = re.compile(r"\brayon::|\.(?:into_)?par_(?:iter|iter_mut|chunks|bridge)\(|\bThreadPoolBuilder\b")
DEPENDENCY = re.compile(r"^\s*rayon\b", re.M)
THREAD = re.compile(r"\bthread::(?:spawn|scope|Builder)\b")
THREADS_ALLOWED = ("crates/mantra-cli/src/progress/",)
TEST_LOCK = re.compile(r"\bstatic\s+\w+\s*:\s*(?:std::sync::)?Mutex<\(\)>")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    problems = []
    for manifest in sorted((root / "crates").glob("*/Cargo.toml")):
        crate = manifest.parent.relative_to(root).as_posix()
        if crate == LAYER:
            continue
        text = manifest.read_text()
        runtime = text.split("[dev-dependencies]")[0]
        if DEPENDENCY.search(runtime):
            problems.append(f"{crate}/Cargo.toml: rayon is a dependency; use mantra-exec")
        allowed = any(path.startswith(crate + "/") for path in RAW_POOL_MEASUREMENTS)
        if DEPENDENCY.search(text[len(runtime):]) and not allowed:
            problems.append(f"{crate}/Cargo.toml: rayon is a dev-dependency; use mantra-exec")
    for source in sorted((root / "crates").rglob("*.rs")):
        relative = source.relative_to(root).as_posix()
        if "/target/" in relative:
            continue
        lines = source.read_text().splitlines()
        for number, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            if TEST_LOCK.search(code):
                problems.append(f"{relative}:{number}: a process-wide test lock; record instead")
        if relative.startswith(LAYER + "/") or relative in RAW_POOL_MEASUREMENTS:
            continue
        library = "/src/" in relative and "/src/tests/" not in relative
        library = library and not relative.startswith(THREADS_ALLOWED)
        in_tests = False
        for number, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            if USE.search(code):
                problems.append(f"{relative}:{number}: {line.strip()}")
            # A file's test module runs under the test harness, not as library code.
            if line.startswith("#[cfg(test)]"):
                in_tests = True
            if library and not in_tests and THREAD.search(code):
                problems.append(f"{relative}:{number}: a thread outside mantra-exec: {line.strip()}")
    if problems:
        sys.exit("parallel work scheduled outside mantra-exec:\n  " + "\n  ".join(problems))
    print(
        "execution layer: no thread pool, parallel iterator or library thread outside mantra-exec,"
        " and no process-wide test lock"
    )


if __name__ == "__main__":
    main()
