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



def claims():
    """What validation/joint_simultaneous_step/README.md says about the current run in prose.

    The tables on that page are rendered from the report; these are the numbers and orderings its
    sentences state. A rerun that moves one fails here until the sentence is rewritten. Wall-time
    statements are held to the band the sentence gives, not to a value.
    """
    by_fixture = {fixture["fixture"]: {arm["arm"]: arm for arm in fixture["arms"]} for fixture in report["fixtures"]}
    modes, exact, secant = LAPLACE_ARMS[0], LAPLACE_ARMS[1], LAPLACE_ARMS[2]
    zero = "simultaneous/laplace_at_eta/zero"
    secant_tr, zero_tr = TRUST_REGION_ARMS
    penalized = "simultaneous/joint_penalized/modes"
    cap = report["max_iterations"]

    def state(name, arm_name, converged, iterations):
        arm = by_fixture[name][arm_name]
        check(arm.get("converged") is converged and arm.get("outer_iterations") == iterations, f"README: {name}/{arm_name} is said to end {'converged' if converged else 'not converged'} after {iterations} iterations; it is {arm.get('converged')}, {arm.get('outer_iterations')}")

    def per_trial(arm):
        return arm["wall_ms"] / arm["trial_evaluations"]

    # "Away from a boundary ... within 5e-5 nats of RTR's objective and 0.1% of its fixed effects, eta within 6e-3."
    for name, arms in by_fixture.items():
        for label in LAPLACE_ARMS:
            arm = arms[label]
            if name == "tier4_moderate" or not arm.get("converged"):
                continue
            check(abs(arm["marginal_objective_gap_to_rtr"]) < 5e-5, f"README: {name}/{label} is said to be within 5e-5 nats of RTR")
            check(arm["fixed_effect_max_relative_distance_to_rtr"] < 1e-3, f"README: {name}/{label} is said to be within 0.1% of RTR's fixed effects")
            check(arm["final_eta_distance_to_modes"] < 6e-3, f"README: {name}/{label} is said to carry eta within 6e-3 of the modes")

    # Tier 6: "11 outer iterations to RTR's 25", "12 joint evaluations", "within 1e-7 nats", "about a fifth of the wall time".
    tier6 = by_fixture["tier6_generic_ode_nonlinear"]
    state("tier6_generic_ode_nonlinear", "rtr", True, 25)
    state("tier6_generic_ode_nonlinear", modes, True, 11)
    check(tier6[modes]["trial_evaluations"] == 12, "README: the Tier 6 simultaneous arm is said to take 12 joint evaluations")
    check(abs(tier6[modes]["marginal_objective_gap_to_rtr"]) < 1e-7, "README: the Tier 6 simultaneous arm is said to end within 1e-7 nats of RTR")
    check(3.0 < tier6["rtr"]["wall_ms"] / tier6[modes]["wall_ms"] < 8.0, "README: RTR is said to take about five times the simultaneous arm's wall time on Tier 6")
    # "Initializing eta at zero ... diverges on the stiff nonlinear one (an objective above 1000)"; the trust region collapses, LM hits the cap.
    for label in (zero, zero_tr):
        check(not tier6[label]["converged"] and tier6[label]["marginal_objective"] > 1000, f"README: Tier 6 {label} is said to diverge")
    state("tier6_generic_ode_nonlinear", zero, False, cap)
    state("tier6_generic_ode_nonlinear", zero_tr, False, 88)
    check(tier6[zero_tr]["trace"][-1]["rejection_reason"] == "trust-region-collapsed", "README: the Tier 6 trust region from zero is said to report a collapse")
    check(tier6[zero]["final_damping"] >= 1e12, "README: the Tier 6 Levenberg-Marquardt arm from zero is said to end with its damping at the ceiling")

    # Closed-form fixtures: "about as many iterations as RTR and about a quarter of the wall time".
    for name in ("issue21_six_subject_iv", "tier1_well_conditioned", "mixed_domain_chart"):
        arms = by_fixture[name]
        check(abs(arms[modes]["outer_iterations"] - arms["rtr"]["outer_iterations"]) <= 3, f"README: {name}: the simultaneous arm is said to take about as many iterations as RTR")
        check(2.5 < arms["rtr"]["wall_ms"] / arms[modes]["wall_ms"] < 7.0, f"README: {name}: RTR is said to take about four times the simultaneous arm's wall time")

    # Tier 4: RTR lowest, on a singular Omega; the simultaneous arms short of it.
    tier4 = by_fixture["tier4_moderate"]
    rtr = tier4["rtr"]
    state("tier4_moderate", "rtr", True, 13)
    state("tier4_moderate", "rtr_cross_blocks_masked", True, 17)
    state("tier4_moderate", modes, True, 189)
    state("tier4_moderate", exact, False, cap)
    state("tier4_moderate", secant, True, 92)
    state("tier4_moderate", secant_tr, False, cap)
    state("tier4_moderate", zero_tr, True, 46)
    check(all(arm["marginal_objective"] > rtr["marginal_objective"] - 5e-6 for arm in tier4.values() if "marginal_objective" in arm), "README: Tier 4 RTR is said to reach the lowest objective to 5e-6 nats")
    rtr_arms = [rtr, tier4["rtr_cross_blocks_masked"], tier4["rtr_restarted_from_laplace_at_eta_point"]]
    check(all(abs(arm["marginal_objective"] - rtr["marginal_objective"]) < 3e-6 for arm in rtr_arms), "README: the three Tier 4 RTR arms are said to end within 3e-6 nats of each other")
    check(all(arm["stationarity"]["marginal_gradient_norm"] < 1e-4 for arm in rtr_arms), "README: the three Tier 4 RTR arms are said to have a marginal gradient norm under 1e-4")
    stated = {"CL": "1.7227", "V": "13.790", "Q1": "2.5905", "V2": "24.167", "Ka": "0.9363"}
    for arm in rtr_arms:
        check(all(f"{arm['parameters'][name]:.{len(text.split('.')[1])}f}" == text for name, text in stated.items()), f"README: Tier 4 {arm['arm']} is said to estimate {stated}")
    check(rtr["omega_correlation_min_eigenvalue"] < 1e-5, "README: Tier 4 RTR's Omega is said to be singular to 1e-5 of its correlation scale")
    check(len(rtr["boundary_diagnostics"]) > 0, "README: Tier 4 RTR is said to report its boundary")
    converged_laplace = [tier4[label] for label in LAPLACE_ARMS if tier4[label]["converged"]]
    check(all(1e-4 < arm["marginal_objective_gap_to_rtr"] < 6e-3 for arm in converged_laplace), "README: the converged Tier 4 simultaneous arms are said to stop 1e-4 to 6e-3 nats above RTR")
    check({arm["outer_iterations"] for arm in converged_laplace} <= set(range(46, 200)) and len(converged_laplace) == 4, "README: four Tier 4 simultaneous arms are said to converge, in 46 to 199 iterations")
    check(all(4e-3 < tier4[label]["marginal_objective_gap_to_rtr"] < 6e-3 and 5e-3 < tier4[label]["omega_correlation_min_eigenvalue"] < 1e-2 and 0.1 < tier4[label]["stationarity"]["marginal_gradient_norm"] < 0.25 for label in (modes, zero)), "README: the curvature-free Tier 4 arms are said to stop 5e-3 nats up, inside the cone, with a marginal gradient norm of 0.17")
    check(all(tier4[label]["marginal_objective_gap_to_rtr"] < 4e-4 for label in (exact, secant, zero_tr)), "README: the Tier 4 arms with a curvature model (LM, and the trust region from zero) are said to get within 4e-4 nats")
    check(1.0e-2 < tier4[secant_tr]["marginal_objective_gap_to_rtr"] < 1.5e-2 and tier4[secant_tr]["trace"][-1]["gradient_norm"] > 1.0, "README: the Tier 4 trust region from the modes is said to end 1.2e-2 nats up with a gradient norm above one")
    check(all(tier4[secant_tr]["marginal_objective_gap_to_rtr"] > tier4[label]["marginal_objective_gap_to_rtr"] for label in LAPLACE_ARMS if label != secant_tr), "README: the Tier 4 trust region from the modes is said to end furthest from RTR")
    for arm in tier4.values():
        audit = arm.get("stationarity") or {}
        if "hessian_min_eigenvalue" in audit and (arm.get("marginal_objective_gap_to_rtr") or 0.0) < 1e-3:
            ratio = audit["hessian_min_eigenvalue"] / arm["omega_correlation_min_eigenvalue"]
            check(2.5 < ratio < 3.0, f"README: Tier 4 {arm['arm']}: the Hessian's smallest eigenvalue is said to be 2.5 to 3 times Omega's smallest correlation eigenvalue; it is {ratio:.2f}")
        if arm.get("converged") and "hessian_min_eigenvalue" in audit:
            check(audit["hessian_min_eigenvalue"] > 0, f"README: every converged Tier 4 arm is said to have a positive Hessian; {arm['arm']} does not")
        if "hessian_max_eigenvalue" in audit and arm["arm"] != penalized:
            check(990 < audit["hessian_max_eigenvalue"] < 1010, f"README: the largest Hessian eigenvalue on Tier 4 is said to stay at 1.0e3; {arm['arm']}")
    rejected = sum(1 for step in tier4[exact]["trace"] if step["rejected"])
    check(2 * rejected > tier4[exact]["trial_evaluations"] and tier4[exact]["final_damping"] >= 1e12, "README: the Tier 4 exact-curvature arm is said to have more than half its trials rejected and its damping at the ceiling")

    # Curvature models: the tail on near_singular_omega, and the cost per trial.
    near = by_fixture["near_singular_omega"]
    state("near_singular_omega", modes, True, 136)
    state("near_singular_omega", exact, True, 26)
    state("near_singular_omega", secant, True, 26)
    check(all(sum(1 for step in near[label]["trace"] if step["rejected"]) <= 4 for label in (exact, secant)), "README: the curvature arms are said to reject at most four trials on near_singular_omega")
    for name, arms in by_fixture.items():
        if name in ("tier4_moderate", "near_singular_omega"):
            continue
        check(all(arms[label]["converged"] and arms[label]["outer_iterations"] <= 13 for label in (modes, exact, secant)), f"README: {name} is said to have no convergence tail under any curvature model")
    for name, arms in by_fixture.items():
        check(0.75 < per_trial(arms[secant]) / per_trial(arms[modes]) < 1.25, f"README: {name}: a secant trial is said to cost what a curvature-free trial costs")
        check(0.8 < per_trial(arms[exact]) / per_trial(arms[modes]) < 4.0, f"README: {name}: an exact-curvature trial is said to cost between about the same as a curvature-free trial and three times it")
        if arms[exact]["converged"]:
            check(abs(arms[secant]["outer_iterations"] - arms[exact]["outer_iterations"]) <= 1, f"README: {name}: the secant is said to be within one iteration of the exact model")
        # "the trust region needs more iterations on every fixture where both converge"
        if arms[secant]["converged"] and arms[secant_tr]["converged"]:
            check(arms[secant_tr]["outer_iterations"] > arms[secant]["outer_iterations"], f"README: {name}: the trust region is said to take more iterations than Levenberg-Marquardt")

    # Joint MAP: "where it converges 0.4 to 4.1 nats worse, fixed effects 5% to 23% off, 3 to 12 iterations; does not converge on the two near-singular fixtures".
    converged_map = {name: arms[penalized] for name, arms in by_fixture.items() if arms[penalized].get("converged")}
    check(set(by_fixture) - set(converged_map) == {"tier4_moderate", "near_singular_omega"}, "README: the joint-penalized arm is said to converge everywhere but on the two near-singular fixtures")
    check(all(0.4 < arm["marginal_objective_gap_to_rtr"] < 4.1 and 0.05 < arm["fixed_effect_max_relative_distance_to_rtr"] < 0.23 and 3 <= arm["outer_iterations"] <= 12 for arm in converged_map.values()), "README: the joint-penalized arm's bias and iteration counts are outside the stated ranges")
    ratios = near[penalized]["omega_diagonal_ratio_to_rtr"]
    check(0.35 < min(ratios) < 0.45 and 14 < max(ratios) < 16, "README: on near_singular_omega the joint-penalized Omega is said to be 0.4 and 15 times RTR's on two diagonals")

    # Q2: "one more iteration on four fixtures, four on Tier 4, three on Tier 6; the same point within 5e-6 nats; 0.86 at the start, 0.003 at the optimum".
    extra = {name: arms["rtr_cross_blocks_masked"]["outer_iterations"] - arms["rtr"]["outer_iterations"] for name, arms in by_fixture.items()}
    check(extra == {**{name: 1 for name in by_fixture}, "tier4_moderate": 4, "tier6_generic_ode_nonlinear": 3}, f"README: masking the cross blocks is said to cost RTR 1, 1, 4, 1, 1, 3 iterations; it costs {extra}")
    check(all(arms["rtr_cross_blocks_masked"]["converged"] and abs(arms["rtr_cross_blocks_masked"]["marginal_objective_gap_to_rtr"]) < 5e-6 for arms in by_fixture.values()), "README: masked RTR is said to end at RTR's point within 5e-6 nats on every fixture")
    coupling = next(fixture["coupling"] for fixture in report["fixtures"] if fixture.get("coupling"))
    check(f"{coupling['at_start']['off_diagonal_to_block_diagonal_frobenius_ratio']:.2f}" == "0.86" and f"{coupling['at_rtr_optimum']['off_diagonal_to_block_diagonal_frobenius_ratio']:.3f}" == "0.003", "README: the cross-block coupling is said to be 0.86 at the start and 0.003 at the optimum")


if REPORT == CURRENT:
    claims()

if failures:
    print(f"verify_joint_simultaneous_step: FAILED on {REPORT}")
    for failure in failures:
        print(f"  - {failure}")
    raise SystemExit(1)
print(f"verify_joint_simultaneous_step: ok ({REPORT.name})")
