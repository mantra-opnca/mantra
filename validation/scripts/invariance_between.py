#!/usr/bin/env python3
"""Two committed revisions compared through the invariance gates' own cached outputs.

`consolidation_invariance.py` and `execution_invariance.py` keep the outputs of every case at a
baseline revision under `target/`, once per revision, since a commit's outputs do not change. A
change made in stages has run each gate at each stage's commit, so the stages can be compared
with one another without building anything: this reads the two revisions' cached outputs for
each gate, applies the gate's own scrub, and counts the cases that differ.

Usage: invariance_between.py ROOT FROM_REV TO_REV OUTPUT.json
Fails if either revision has not been a baseline of both gates on this machine.
"""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as consolidation  # noqa: E402
import execution_invariance as execution  # noqa: E402


def cached(root, suite, revision):
    files = sorted((root / suite["cache"]).glob(f"{revision}-all*.json"))
    if len(files) != 1:
        raise SystemExit(f"{revision[:10]}: {len(files)} cached case files under {suite['cache']}")
    scrub = suite.get("scrub", lambda data: data)
    return {name: scrub(text.encode()) for name, text in json.loads(files[0].read_text()).items()}


def main():
    root, output = Path(sys.argv[1]).resolve(), Path(sys.argv[4])
    revisions = [subprocess.run(["git", "rev-parse", "--verify", f"{rev}^{{commit}}"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
                 for rev in sys.argv[2:4]]
    report = {"from": revisions[0], "to": revisions[1],
              "method": "the gates' cached outputs of each revision as a baseline, scrubbed as "
                        "each gate scrubs them, compared byte for byte"}
    for name, suite in (("consolidation", consolidation.SUITE), ("execution", execution.SUITE)):
        before, after = (cached(root, suite, revision) for revision in revisions)
        names = sorted(set(before) | set(after))
        differing = [case for case in names if before.get(case) != after.get(case)]
        report[name] = {"cases": len(names), "identical": len(names) - len(differing),
                        "differing": differing}
        print(f"{name}: {len(names) - len(differing)} of {len(names)} identical")
    output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
