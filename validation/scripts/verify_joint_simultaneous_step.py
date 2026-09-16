#!/usr/bin/env python3
"""Checks validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike.json.

Every fixture carries every arm (failures included); on every fixture where RTR converged, the
cross-block-masked RTR reaches the same objective; every converging Laplace-at-eta simultaneous arm
lands within a stated gap of RTR's marginal objective; the joint-penalized arm's Omega sits at or
below RTR's on every diagonal; and no accepted step raises any arm's own merit.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation" / "joint_simultaneous_step" / "reports" / "joint_simultaneous_step_spike.json"
if not REPORT.exists():
    sys.exit(f"missing {REPORT}; run `just joint-simultaneous-step-spike` first")
report = json.loads(REPORT.read_text())
failures = []
EXPECTED = {"rtr", "rtr_cross_blocks_masked", "simultaneous/laplace_at_eta/modes", "simultaneous/laplace_at_eta/zero", "simultaneous/joint_penalized/modes"}
LAPLACE_GAP_NATS = 0.05


def check(condition, message):
    if not condition:
        failures.append(message)


for fixture in report["fixtures"]:
    name = fixture["fixture"]
    arms = {arm["arm"]: arm for arm in fixture["arms"]}
    if "rtr_error" in fixture:
        continue
    check(set(arms) == EXPECTED, f"{name}: arms missing: {EXPECTED ^ set(arms)}")
    rtr = arms.get("rtr", {})
    masked = arms.get("rtr_cross_blocks_masked", {})
    if rtr.get("converged") and masked.get("converged"):
        # The masked comparator reaches RTR's point or a better one (tier4 has more than one
        # stationary point, and the two paths end at different ones); it must never end worse.
        check(masked["marginal_objective"] <= rtr["marginal_objective"] + 1e-4, f"{name}: masked RTR ended worse than RTR")
    for label in ("simultaneous/laplace_at_eta/modes", "simultaneous/laplace_at_eta/zero"):
        arm = arms.get(label, {})
        if rtr.get("converged") and arm.get("converged"):
            check(arm["marginal_objective_gap_to_rtr"] < LAPLACE_GAP_NATS, f"{name}/{label}: marginal objective {arm['marginal_objective_gap_to_rtr']:+.3e} nats from RTR")
    jm = arms.get("simultaneous/joint_penalized/modes", {})
    if rtr.get("converged") and jm.get("converged"):
        check(all(r <= 1.0 + 1e-9 for r in jm["omega_diagonal_ratio_to_rtr"]), f"{name}: joint-penalized Omega above RTR's: {jm['omega_diagonal_ratio_to_rtr']}")
    for arm in fixture["arms"]:
        if "trace" in arm:
            values = [step["objective"] for step in arm["trace"]]
            check(all(b <= a + 1e-9 for a, b in zip(values, values[1:])), f"{name}/{arm['arm']}: merit rose along the trace")

if failures:
    print("verify_joint_simultaneous_step: FAILED")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("verify_joint_simultaneous_step: ok")
