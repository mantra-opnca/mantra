#!/usr/bin/env python3
"""Issue #17: how often a fit lowers a subject's event stream.

Runs the `mantra-fit` test that holds every fit family to one lowering per subject
(`tests/fit_lowers_once.rs`) and records the counts it prints: the subjects of the population, the
event-stream lowerings of the whole fit, and the conditional-objective calls the fit made, which
is the scale of what the count was when every kernel pass lowered its subject's stream.

Usage: execution_stream_lowerings.py ROOT
Writes ROOT/validation/execution/reports/execution_stream_lowerings.json.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROW = re.compile(r"^(?P<family>.+): (?P<subjects>\d+) subjects, (?P<lowerings>\d+) lowerings, "
                 r"(?P<calls>\d+) objective calls$")


def main():
    root = Path(sys.argv[1]).resolve()
    done = subprocess.run(
        ["cargo", "test", "-q", "-p", "mantra-fit", "--test", "fit_lowers_once", "--",
         "--nocapture"], cwd=root, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"the test failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    rows = [{"family": match["family"], "subjects": int(match["subjects"]),
             "event_stream_lowerings": int(match["lowerings"]),
             "conditional_objective_calls": int(match["calls"])}
            for match in map(ROW.match, (done.stdout + done.stderr).splitlines()) if match]
    if len(rows) < 20:
        sys.exit(f"only {len(rows)} fit families were reported")
    report = {
        "issue": 17,
        "description": "Event-stream lowerings of one short fit per fit family (2 threads, 3 "
                       "iterations), as counted and printed by the mantra-fit test "
                       "fit_lowers_once. The conditional-objective calls are those the "
                       "telemetry counts (the plain conditional objective and its derivative "
                       "orders); the occasion and group fitters evaluate through other entry "
                       "points and report zero.",
        "rows": rows,
    }
    out = root / "validation/execution/reports/execution_stream_lowerings.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
