#!/usr/bin/env python3
"""Rank `just validation`'s per-step wall-clock time from a `set -x` trace log (Issue #168).

`just validation` grew from "a slightly longer second arm after `just check`" into a ~10-minute
run with no per-step timing evidence to say which jobs actually cost the most. This is a
one-time/on-demand diagnostic, not part of `just validation` itself (permanent `-x` trace noise on
every commit would be confusing in its own right — the same complaint this issue raises about raw
error text). To capture a trace:

    1. Add `#!/usr/bin/env bash`, `set -euxo pipefail`, and `PS4='+[$(date +%s)] '` as the first
       three lines of the `validation:` recipe body in `justfile` (temporarily).
    2. Run `just validation 2> /path/to/trace.log`.
    3. Revert the three lines added in step 1.
    4. Run this script: `python3 validation/scripts/profile_validation_timing.py /path/to/trace.log`.

Parses consecutive `+[<epoch>] <command>` trace lines, computes each command's wall time as the
gap to the next traced line, and prints a ranked table (slowest first) plus a cumulative total.
"""

import pathlib
import re
import sys

TRACE_LINE = re.compile(r"^\+\[(\d+)\] (.*)$")


def parse_trace(path: pathlib.Path):
    entries = []
    with path.open() as f:
        for line in f:
            match = TRACE_LINE.match(line.rstrip("\n"))
            if match:
                entries.append((int(match.group(1)), match.group(2)))
    return entries


def main():
    if len(sys.argv) != 2:
        print("Usage: profile_validation_timing.py <trace.log>", file=sys.stderr)
        sys.exit(1)

    trace_path = pathlib.Path(sys.argv[1])
    if not trace_path.exists():
        print(f"Error: trace file does not exist: {trace_path}", file=sys.stderr)
        sys.exit(1)

    entries = parse_trace(trace_path)
    if len(entries) < 2:
        print(
            f"Error: found {len(entries)} timestamped trace lines in {trace_path}; "
            "expected the recipe to have been run with the PS4 timestamp prefix described in "
            "this script's docstring",
            file=sys.stderr,
        )
        sys.exit(1)

    durations = []
    for (t_start, cmd), (t_end, _) in zip(entries, entries[1:]):
        durations.append((t_end - t_start, cmd))
    # The last traced command's own duration isn't observable (no following trace line marks its
    # end) - report it separately rather than silently dropping or mis-attributing it.
    last_cmd = entries[-1][1]

    durations.sort(reverse=True)
    total = sum(d for d, _ in durations)

    print(f"Parsed {len(entries)} trace lines ({len(durations)} timed commands) from {trace_path}")
    print(f"Total measured wall time: {total}s ({total / 60:.1f} min)\n")
    print("Slowest steps (seconds, descending):")
    for seconds, cmd in durations:
        print(f"  {seconds:>5d}s  {cmd}")
    print(f"\n(unmeasured: final command's own duration not captured — {last_cmd})")


if __name__ == "__main__":
    main()
