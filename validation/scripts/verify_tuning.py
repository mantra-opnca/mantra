#!/usr/bin/env python3
"""Asserts what `validation/tuning/README.md` states of `reports/tuning.json` (issue #176): every
claim holds, and the prose's facts are the report's.

    python3 validation/scripts/verify_tuning.py [ROOT]
"""

import json
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    layer = root / "validation" / "tuning"
    report = json.loads((layer / "reports" / "tuning.json").read_text())
    readme = (layer / "README.md").read_text()
    failures = []

    def check(what, holds):
        if not holds:
            failures.append(what)

    scenarios = {s["key"]: s for s in report["scenarios"]}
    check("every claim holds", report["held"] == report["claims"] > 0)
    check("nine scenarios", set(scenarios) == {"dry_run", "sweep", "rerun_export", "storage",
                                                "determinism", "selection_rules", "stopping",
                                                "mixture_count", "cancelled"})
    dry = scenarios["dry_run"]["facts"]
    check("the dry run's tuples reconcile", dry["counts"]["tuples"] == 12)
    sweep = scenarios["sweep"]["facts"]
    statuses = [c["status"] for c in sweep["candidates"]]
    check("the broken transform's candidates fail", statuses[4:] == ["failed", "failed"])
    check("one candidate is selected", statuses.count("selected") == 1)
    check("the held-out score is named after its law, 3 folds",
          all(c["metrics"]["held_out_objective"]["name"] == "held_out(LaplaceContinuous, 3 folds)"
              for c in sweep["candidates"] if "held_out_objective" in c["metrics"]))
    check("the README says three-fold and 1e300",
          "three-fold" in readme and "`1e300`" in readme)
    stopping = scenarios["stopping"]["facts"]["cases"]
    check("the concurrent stopped run's digest is the serial run's",
          stopping["stop_concurrent"]["digest"] == stopping["stop_serial"]["digest"])
    check("the budget ran three candidates",
          list(stopping["budget"]["statuses"].values()).count("not_run_budget") == 3)
    resume = scenarios["determinism"]["facts"]["resume"]
    check("no completed trial was duplicated by the resume", resume["duplicated_completed_trials"] == 0)
    check("the cancelled candidate is cancelled",
          scenarios["cancelled"]["facts"]["statuses"].get("c2") == "cancelled")
    check("the figure exists", (layer / "assets" / "tuning-sweep.svg").exists())
    if failures:
        for f in failures:
            print(f"verify_tuning: {f}", file=sys.stderr)
        return 1
    print(f"verify_tuning: {report['held']}/{report['claims']} claims hold; the prose agrees")
    return 0


if __name__ == "__main__":
    sys.exit(main())
