#!/usr/bin/env python3
"""Runs every decision-analysis validation case through the real `mantra design` CLI (issue #66).

`python3 validation/scripts/run_decision_cases.py .` (binary: $MANTRA_BIN or
./target/release/mantra). Reports land in validation/decision/reports/.
"""
import os
import subprocess
import sys
from pathlib import Path

CASES = ["shared_auc_target", "multi_target", "infeasible", "group_dose", "attainment_joint",
         "interval", "banded_separable", "band_dp", "collision"]


def main(root):
    root = Path(root)
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    fx = "validation/decision/fixtures"
    out = root / "validation/decision/reports"
    out.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        subprocess.run([binary, "design", f"{fx}/decision_oral.model.json", f"{fx}/decision_oral.events.json",
                        f"{fx}/{case}.decision-request.json", "--output", str(out / f"{case}.json")],
                       check=True, cwd=root)
    print(f"ran {len(CASES)} decision cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
