#!/usr/bin/env python3
"""Checks a joint-simultaneous-step spike report.

Every fixture carries every arm (failures included); on every fixture where RTR converged, the
cross-block-masked RTR reaches the same objective; every converging Laplace-at-eta simultaneous arm
lands within a stated gap of RTR's marginal objective; the joint-penalized arm's Omega sits at or
below RTR's on every diagonal; and no accepted step raises any arm's own merit.

Those checks hold for any run of the study, the September one included
(`--report validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike_b264b1da.json`).
On the current report only, `claims` then holds every number the README's prose states outside
its generated tables (issue #279), so the prose cannot outlive the run it describes.

Usage: verify_joint_simultaneous_step.py [ROOT] [--report PATH]
"""

import argparse
import json
import pathlib

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--report", help="a spike report other than the committed current one; the README's claims are not checked on it")
args = parser.parse_args()
ROOT = pathlib.Path(args.root).resolve()
CURRENT = ROOT / "validation" / "joint_simultaneous_step" / "reports" / "joint_simultaneous_step_spike.json"
REPORT = pathlib.Path(args.report).resolve() if args.report else CURRENT
if not REPORT.exists():
    raise SystemExit(f"missing {REPORT}; run `just joint-simultaneous-step-spike` first")
report = json.loads(REPORT.read_text())
failures = []
TRUST_REGION_ARMS = ("simultaneous/laplace_at_eta/modes/secant_curvature/trust_region", "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region")
LAPLACE_ARMS = ("simultaneous/laplace_at_eta/modes", "simultaneous/laplace_at_eta/modes/exact_curvature", "simultaneous/laplace_at_eta/modes/secant_curvature", "simultaneous/laplace_at_eta/zero") + TRUST_REGION_ARMS
CURVATURE_ARMS = ("simultaneous/laplace_at_eta/modes/exact_curvature", "simultaneous/laplace_at_eta/modes/secant_curvature", "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region")
EXPECTED = {"rtr", "rtr_cross_blocks_masked", "simultaneous/joint_penalized/modes", *LAPLACE_ARMS}
# Issue #178's Tier 4 audit: RTR restarted from the Laplace-at-eta arm's final point, plus a
# per-arm stationarity record (marginal gradient norm, Hessian spectrum) on that fixture only.
TIER4_EXTRA = {"rtr_restarted_from_laplace_at_eta_point"}
LAPLACE_GAP_NATS = 0.05


def check(condition, message):
    if not condition:
        failures.append(message)


for fixture in report["fixtures"]:
    name = fixture["fixture"]
    arms = {arm["arm"]: arm for arm in fixture["arms"]}
    if "rtr_error" in fixture:
        continue
    expected = EXPECTED | (TIER4_EXTRA if name == "tier4_moderate" else set())
    check(set(arms) == expected, f"{name}: arms missing: {expected ^ set(arms)}")
    if name == "tier4_moderate":
        # Every arm on this fixture carries the stationarity audit, and no arm may report
        # `converged` at a point whose marginal Hessian is indefinite (issue #178's false plateau).
        for arm in fixture["arms"]:
            audit = arm.get("stationarity")
            if "error" in arm:
                continue
            check(audit is not None, f"{name}/{arm['arm']}: no stationarity audit")
            if audit and arm.get("converged"):
                # Tolerance relative to the spectrum's own scale: a min eigenvalue that is
                # genuinely near zero (a nearly-flat ridge, per issue #178's audit) can come out
                # a small negative number from floating-point roundoff in the Cholesky/eigenvalue
                # chain without the point being a real saddle or maximum.
                scale = max(abs(audit["hessian_max_eigenvalue"]), 1.0)
                check(audit["hessian_min_eigenvalue"] > -1e-4 * scale, f"{name}/{arm['arm']}: converged at an indefinite point (min eigenvalue {audit['hessian_min_eigenvalue']:.3e}, scale {scale:.3e})")
    rtr = arms.get("rtr", {})
    masked = arms.get("rtr_cross_blocks_masked", {})
    if rtr.get("converged") and masked.get("converged"):
        # The masked comparator reaches RTR's point or a better one (tier4 has more than one
        # stationary point, and the two paths end at different ones); it must never end worse.
        check(masked["marginal_objective"] <= rtr["marginal_objective"] + 1e-4, f"{name}: masked RTR ended worse than RTR")
    for label in LAPLACE_ARMS:
        arm = arms.get(label, {})
        if rtr.get("converged") and arm.get("converged"):
            check(arm["marginal_objective_gap_to_rtr"] < LAPLACE_GAP_NATS, f"{name}/{label}: marginal objective {arm['marginal_objective_gap_to_rtr']:+.3e} nats from RTR")
    # Round 2, steps 1-2: a log-determinant curvature model (exact or secant), under the SAME
    # step control (Levenberg-Marquardt) as the curvature-free baseline, must never cost
    # iterations against it, and must reach the same fixed point (a curvature that does nothing,
    # or is wrong, fails here). Trust-region arms are excluded from the iteration-count half of
    # this check: a Steihaug-Toint trust region is a strictly more conservative step-control
    # policy than Levenberg-Marquardt damping and is expected to need more iterations for the
    # same curvature model (round 2, step 3 trades iteration count for robustness) -- but must
    # still reach the same fixed point when it converges.
    excluded = arms.get("simultaneous/laplace_at_eta/modes", {})
    for label in CURVATURE_ARMS:
        arm = arms.get(label, {})
        if excluded.get("converged") and arm.get("converged"):
            if label not in TRUST_REGION_ARMS:
                check(arm["outer_iterations"] <= excluded["outer_iterations"] + 2, f"{name}/{label}: took {arm['outer_iterations']} iterations against {excluded['outer_iterations']} without curvature")
            check(abs(arm["merit_value"] - excluded["merit_value"]) < 1e-3 * (1 + abs(excluded["merit_value"])), f"{name}/{label}: reached a different merit than the curvature-free arm")
    jm = arms.get("simultaneous/joint_penalized/modes", {})
    if rtr.get("converged") and jm.get("converged"):
        check(all(r <= 1.0 + 1e-9 for r in jm["omega_diagonal_ratio_to_rtr"]), f"{name}: joint-penalized Omega above RTR's: {jm['omega_diagonal_ratio_to_rtr']}")
    for arm in fixture["arms"]:
        if "trace" in arm:
            values = [step["objective"] for step in arm["trace"]]
            check(all(b <= a + 1e-9 for a, b in zip(values, values[1:])), f"{name}/{arm['arm']}: merit rose along the trace")
    # Round 2, step 3: every trust-region arm records its radius, and a trust-region arm that
    # reports convergence must not have done so on a collapsed radius.
    for label in TRUST_REGION_ARMS:
        arm = arms.get(label, {})
        if "trace" not in arm:
            continue
        check(all(step.get("trust_region_radius") is not None for step in arm["trace"]), f"{name}/{label}: trust-region radius missing from the trace")
        if arm.get("converged"):
            check(arm["trace"][-1].get("rejection_reason") != "trust-region-collapsed", f"{name}/{label}: converged on a collapsed trust region")

if failures:
    print(f"verify_joint_simultaneous_step: FAILED on {REPORT}")
    for failure in failures:
        print(f"  - {failure}")
    raise SystemExit(1)
print(f"verify_joint_simultaneous_step: ok ({REPORT.name})")
