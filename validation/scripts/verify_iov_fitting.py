#!/usr/bin/env python3
"""Checks the invariants of validation/iov_fitting/reports/iov_fitting_inner_treatments.json.

Every arm must be present in the report (failures included, so nothing drops out of the
denominator); every converging finite-difference-log-det arm on a cohort must reach the same
objective; the warm-started treatments must not need more inner Newton work than the cold start;
and no accepted step may raise the objective.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation" / "iov_fitting" / "reports" / "iov_fitting_inner_treatments.json"
if not REPORT.exists():
    sys.exit(f"missing {REPORT}; run `just iov-fitting-spike` first")
report = json.loads(REPORT.read_text())
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


for case in report["iov"]:
    label = f"{case['subjects']}x{case['occasions_per_subject']}"
    arms = {arm["arm"]: arm for arm in case["arms"]}
    expected = {
        "cold_start/fd_logdet",
        "warm_start/fd_logdet",
        "warm_start_with_predictor/fd_logdet",
        "inexact_inner_1/fd_logdet",
        "inexact_inner_3/fd_logdet",
        "warm_start/logdet_excluded",
    }
    check(set(arms) == expected, f"{label}: IOV arms missing: {expected ^ set(arms)}")
    fd_arms = [arm for name, arm in arms.items() if name.endswith("/fd_logdet") and arm.get("converged")]
    check(len(fd_arms) == 5, f"{label}: not every finite-difference-log-det arm converged")
    objectives = [arm["objective"] for arm in fd_arms]
    if objectives:
        check(max(objectives) - min(objectives) < 1e-3, f"{label}: converged IOV arms disagree on the objective: {objectives}")
    cold = arms.get("cold_start/fd_logdet", {})
    for name in ("warm_start/fd_logdet", "warm_start_with_predictor/fd_logdet", "inexact_inner_1/fd_logdet"):
        arm = arms.get(name, {})
        if cold.get("converged") and arm.get("converged"):
            check(
                arm["counters"]["inner_newton_iterations"] <= cold["counters"]["inner_newton_iterations"],
                f"{label}: {name} did more inner Newton work than the cold start",
            )
    for arm in case["arms"]:
        if "trace" in arm:
            values = [step["objective"] for step in arm["trace"]]
            check(all(b <= a + 1e-9 for a, b in zip(values, values[1:])), f"{label}/{arm['arm']}: objective rose along the trace")

if failures:
    print("verify_iov_fitting: FAILED")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("verify_iov_fitting: ok")
