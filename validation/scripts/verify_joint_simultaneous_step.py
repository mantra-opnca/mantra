#!/usr/bin/env python3
"""Checks a joint-simultaneous-step spike report.

Every fixture carries every arm (failures included); on every fixture where RTR converged, the
cross-block-masked RTR reaches the same objective; every converging Laplace-at-eta simultaneous arm
lands within a stated gap of RTR's marginal objective; the joint-penalized arm's Omega sits at or
below RTR's on every diagonal; and no accepted step raises any arm's own merit.

Those checks hold for any run of the study, the earlier ones included
(`--report validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike_b264b1da.json`,
or `..._360e4956.json`). A run from before issue #282 has none of that issue's arms (the
non-centered state, and Tier 4's arms that can end only on their gradient tolerance); a run that
has any has all of them. On the current report only, `claims` then holds every number the
README's prose states outside its generated tables (issue #279), so the prose cannot outlive the
run it describes.

Usage: verify_joint_simultaneous_step.py [ROOT] [--report PATH]
"""

import argparse
import json
import math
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
# Issue #282: the four arms from the conditional modes with the random effects carried as `w`
# (the non-centered state), and on Tier 4 the three curvature-model arms in each state with the
# objective tolerance at 1e-14, which can end only on the gradient tolerance.
FROM_MODES = ("simultaneous/laplace_at_eta/modes", *CURVATURE_ARMS)
NON_CENTERED = tuple(f"{arm}/non_centered" for arm in FROM_MODES)
GRADIENT_TEST = tuple(f"{arm}{state}/gradient_test_only" for state in ("", "/non_centered") for arm in CURVATURE_ARMS)
BEFORE_282 = CURRENT.with_name("joint_simultaneous_step_spike_360e4956.json")
# Issue #282's own run (`1026cbe9`): what the README says that issue's change did is held to the
# pair of runs on either side of it, which the commits since (issue #50's mammillary kernel among
# them) cannot move.
RUN_282 = CURRENT.with_name("joint_simultaneous_step_spike_1026cbe9.json")
SEPTEMBER = CURRENT.with_name("joint_simultaneous_step_spike_b264b1da.json")
REAUDIT = CURRENT.with_name("stationarity_reaudit.json")
REAUDIT_275 = CURRENT.with_name("stationarity_reaudit_68ed316c.json")
BISECT = CURRENT.with_name("drift_bisect.json")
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
    added = set(NON_CENTERED) | (set(GRADIENT_TEST) if name == "tier4_moderate" else set())
    if set(arms) & added or REPORT == CURRENT:
        expected |= added
    check(set(arms) == expected, f"{name}: arms missing or unexpected: {expected ^ set(arms)}")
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
    for label in (*LAPLACE_ARMS, *NON_CENTERED, *GRADIENT_TEST):
        arm = arms.get(label, {})
        if rtr.get("converged") and arm.get("converged"):
            check(arm["marginal_objective_gap_to_rtr"] < LAPLACE_GAP_NATS, f"{name}/{label}: marginal objective {arm['marginal_objective_gap_to_rtr']:+.3e} nats from RTR")
    # Issue #282: an arm that can end only on its gradient tolerance and reports convergence
    # met that tolerance.
    for label in GRADIENT_TEST:
        arm = arms.get(label, {})
        if arm.get("converged"):
            check(arm["trace"][-1]["gradient_norm"] < 1e-4, f"{name}/{label}: converged with a gradient norm of {arm['trace'][-1]['gradient_norm']:.1e}")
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
    for label in (*TRUST_REGION_ARMS, *(arm for arm in (*NON_CENTERED, *GRADIENT_TEST) if "trust_region" in arm)):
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
    state("tier4_moderate", exact, True, 28)
    state("tier4_moderate", secant, True, 45)
    state("tier4_moderate", secant_tr, True, 47)
    state("tier4_moderate", zero, True, 198)
    state("tier4_moderate", zero_tr, True, 87)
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
    gap = lambda label: tier4[label]["marginal_objective_gap_to_rtr"]  # noqa: E731
    check(all(1.5e-4 < arm["marginal_objective_gap_to_rtr"] < 5.5e-3 for arm in converged_laplace), "README: the converged Tier 4 simultaneous arms are said to stop 1.5e-4 to 5.5e-3 nats above RTR")
    check({arm["outer_iterations"] for arm in converged_laplace} <= set(range(28, 199)) and len(converged_laplace) == 6, "README: all six Tier 4 simultaneous arms are said to converge, in 28 to 198 iterations")
    check(all(4e-3 < gap(label) < 6e-3 and 5e-3 < tier4[label]["omega_correlation_min_eigenvalue"] < 1e-2 for label in (modes, zero)), "README: the curvature-free Tier 4 arms are said to stop 5e-3 nats up, inside the cone")
    check(1.4e-3 < gap(exact) < 1.6e-3 and 3.0e-3 < gap(secant) < 3.2e-3 and 1.4e-3 < gap(secant_tr) < 1.6e-3 and 1.4e-4 < gap(zero_tr) < 1.7e-4, "README: the Tier 4 Levenberg-Marquardt arms with a curvature model are said to stop 1.5e-3 and 3e-3 nats up, the trust region from the modes 1.5e-3 and from zero 1.5e-4")
    converged_simultaneous = [tier4[label] for label in (*LAPLACE_ARMS, *NON_CENTERED, *GRADIENT_TEST) if tier4[label]["converged"]]
    check(all(0.16 < arm["stationarity"]["marginal_gradient_norm"] < 0.18 for arm in converged_simultaneous), "README: every converged Tier 4 simultaneous arm is said to have a marginal gradient norm of 0.17")
    for arm in tier4.values():
        audit = arm.get("stationarity") or {}
        if "hessian_min_eigenvalue" in audit and (arm.get("marginal_objective_gap_to_rtr") or 0.0) < 1e-3:
            ratio = audit["hessian_min_eigenvalue"] / arm["omega_correlation_min_eigenvalue"]
            check(2.5 < ratio < 3.0, f"README: Tier 4 {arm['arm']}: the Hessian's smallest eigenvalue is said to be 2.5 to 3 times Omega's smallest correlation eigenvalue; it is {ratio:.2f}")
        if arm.get("converged") and "hessian_min_eigenvalue" in audit:
            check(audit["hessian_min_eigenvalue"] > 0, f"README: every converged Tier 4 arm is said to have a positive Hessian; {arm['arm']} does not")
        if "hessian_max_eigenvalue" in audit and arm["arm"] != penalized:
            check(990 < audit["hessian_max_eigenvalue"] < 1010, f"README: the largest Hessian eigenvalue on Tier 4 is said to stay at 1.0e3; {arm['arm']}")

    # Issue #282, section 3c. "No path changed at issue #282": every arm of the run before it
    # takes the same iterations in that issue's own run for as long as both last.
    before = {fixture["fixture"]: {arm["arm"]: arm for arm in fixture["arms"]} for fixture in json.loads(BEFORE_282.read_text())["fixtures"]}
    at_282 = {fixture["fixture"]: {arm["arm"]: arm for arm in fixture["arms"]} for fixture in json.loads(RUN_282.read_text())["fixtures"]}
    check(json.loads(RUN_282.read_text())["head"].startswith("1026cbe9"), "README: issue #282's own run is said to be kept as 1026cbe9")
    for name, arms in at_282.items():
        for label, was in before[name].items():
            now = arms[label]
            if "trace" not in was or "trace" not in now:
                continue
            check(all(a["objective"] == b["objective"] and a["step"] == b["step"] and a["rejected"] == b["rejected"] for a, b in zip(was["trace"], now["trace"])), f"README: {name}/{label} is said to take the iterations it took before issue #282 for as long as both runs last")
            moved = now["outer_iterations"] - was["outer_iterations"]
            if name != "tier4_moderate":
                check(-2 <= moved <= 0 and now["converged"] == was["converged"], f"README: {name}/{label} is said to stop within two iterations of where it did, never later")
    check(before["tier4_moderate"][zero_tr]["outer_iterations"] == 46, "README: the Tier 4 trust region from zero is said to have taken 46 iterations before issue #282")
    was_exact, was_secant = before["tier4_moderate"][exact], before["tier4_moderate"][secant]
    check(not was_exact["converged"] and was_exact["outer_iterations"] == cap and was_secant["converged"] and was_secant["outer_iterations"] == 92, "README: before issue #282 the Tier 4 exact arm is said to have run to the cap and the secant to 92 iterations")
    check(all(1.3e-4 < arm["marginal_objective_gap_to_rtr"] < 1.5e-4 for arm in (was_exact, was_secant)), "README: both are said to have reached 1.4e-4 nats above RTR in that run")
    check(all(tier4[label]["trace"][-1]["gradient_norm"] < 1e-2 for label in (exact, secant)) and f"{tier4[exact]['final_eta_gradient_norm']:.1f}" == "0.6" and tier4[secant]["final_eta_gradient_norm"] < 1e-2, "README: the Tier 4 Levenberg-Marquardt arms with a curvature model are said to stop with their gradient over (theta, w) under 1e-2 and a largest subject gradient in eta of 0.6 and under 1e-2")
    check(1.15e-3 < 1e-4 * (1 + abs(tier4[exact]["merit_value"])) < 1.25e-3, "README: the plateau rule's bound on Tier 4 is said to be 1.2e-3 nats")

    # The non-centered state on Tier 4.
    modes_nc, exact_nc, secant_nc, secant_tr_nc = NON_CENTERED
    state("tier4_moderate", secant_tr_nc, True, 63)
    state("tier4_moderate", exact_nc, True, 21)
    state("tier4_moderate", secant_nc, True, 33)
    state("tier4_moderate", modes_nc, False, cap)
    check(1.5e-4 < gap(secant_tr_nc) < 1.7e-4 and 1.5e-4 < gap(exact_nc) < 2.5e-4 and 3.5e-3 < gap(secant_nc) < 4.5e-3, "README: the non-centered Tier 4 arms are said to end 1.6e-4 (trust region), 2e-4 (exact) and 4e-3 (secant) nats above RTR")
    check(all(1.5e-4 < gap(label) < 8e-3 for label in NON_CENTERED), "README: the non-centered Tier 4 arms are said to end 1.6e-4 to 8e-3 nats up")
    check(all(gap(zero_tr) <= gap(label) for label in (*LAPLACE_ARMS, *NON_CENTERED)), "README: the centered trust region from zero is said to be the closest to RTR of the arms under the default stopping policy on Tier 4")
    # Issue #282's own run: the shipped configuration did not converge carrying eta and did in 48 carried as w.
    t4_282 = at_282["tier4_moderate"]
    check(not t4_282[secant_tr]["converged"] and t4_282[secant_tr]["outer_iterations"] == cap and t4_282[secant_tr_nc]["converged"] and t4_282[secant_tr_nc]["outer_iterations"] == 48, "README: at issue #282's run the Tier 4 trust region from the modes is said to have reached the cap carrying eta and converged in 48 carried as w")
    check(t4_282[f"{secant_tr}/gradient_test_only"]["trace"][-1]["gradient_norm"] > 1.0, "README: at issue #282's run the centered trust region is said to have stalled with a gradient above one")
    # ... and away from the boundary.
    tier6_nc = [tier6[label]["outer_iterations"] for label in (modes_nc, exact_nc, secant_nc)]
    check(all(tier6[label]["converged"] for label in NON_CENTERED) and min(tier6_nc) == 32 and max(tier6_nc) == 36 and all(tier6[label]["outer_iterations"] == 11 for label in (modes, exact, secant)), "README: on Tier 6 the non-centered Levenberg-Marquardt arms are said to take 32 to 36 iterations to the centered 11")
    state("tier6_generic_ode_nonlinear", secant_tr_nc, True, 50)
    state("tier6_generic_ode_nonlinear", secant_tr, True, 23)
    state("near_singular_omega", secant_nc, True, 57)
    state("near_singular_omega", secant_tr_nc, True, 50)
    state("near_singular_omega", secant_tr, True, 33)
    state("near_singular_omega", modes_nc, True, 55)
    differences = [arms[f"{label}/non_centered"]["outer_iterations"] - arms[label]["outer_iterations"] for name, arms in by_fixture.items() if name in ("issue21_six_subject_iv", "tier1_well_conditioned", "mixed_domain_chart") for label in FROM_MODES]
    check(min(differences) == -2 and max(differences) == 10, f"README: on the closed-form fixtures the non-centered state is said to take between two fewer and ten more iterations; it is {min(differences)} to {max(differences)}")
    for name, arms in by_fixture.items():
        if name != "tier4_moderate":
            check(all(arms[label]["converged"] and abs(arms[label]["marginal_objective_gap_to_rtr"]) < 5e-5 for label in NON_CENTERED), f"README: {name}: every non-centered arm is said to converge within 5e-5 nats of RTR")

    # Tier 4 to the gradient tolerance alone.
    met = [tier4[label] for label in GRADIENT_TEST if tier4[label]["converged"]]
    check(len(met) == 6, "README: all six gradient-test-only arms are said to meet the gradient tolerance")
    check(min(arm["outer_iterations"] for arm in met) == 30 and max(arm["outer_iterations"] for arm in met) == 146, "README: they are said to take 30 to 146 iterations")
    state("tier4_moderate", f"{exact}/gradient_test_only", True, 46)
    state("tier4_moderate", f"{secant}/gradient_test_only", True, 66)
    state("tier4_moderate", f"{secant_tr}/gradient_test_only", True, 146)
    state("tier4_moderate", f"{secant_tr_nc}/gradient_test_only", True, 78)
    check(all(1.355e-4 <= arm["marginal_objective_gap_to_rtr"] <= 1.445e-4 for arm in met), "README: they are said to end between 1.36e-4 and 1.44e-4 nats above RTR")
    check(all(1e-2 < arm["final_eta_gradient_norm"] < 1.35 for arm in met), "README: their largest subject gradient in eta is said to be between 1e-2 and 1.3")
    check(all(9e-10 < arm["omega_correlation_min_eigenvalue"] < 1.3e-5 for arm in met) and 2.5e-6 < rtr["omega_correlation_min_eigenvalue"] < 3.5e-6, "README: their Omega is said to have a smallest correlation eigenvalue of 1.2e-5 to 1e-9, and RTR's 3e-6")
    paths = sum(1 for name, arms in by_fixture.items() for label, was in before[name].items() if "trace" in was and "trace" in arms[label] and all(a["objective"] == b["objective"] and a["step"] == b["step"] and a["rejected"] == b["rejected"] for a, b in zip(was["trace"], arms[label]["trace"])))
    check(paths == 0, f"README: none of the October run's paths is said to be identical in this run; {paths} are")

    # Curvature models: the tail on near_singular_omega, and the cost per trial.
    near = by_fixture["near_singular_omega"]
    state("near_singular_omega", modes, True, 134)
    state("near_singular_omega", exact, True, 25)
    state("near_singular_omega", secant, True, 26)
    check(all(sum(1 for step in near[label]["trace"] if step["rejected"]) <= 4 for label in (exact, secant)), "README: the curvature arms are said to reject at most four trials on near_singular_omega")
    for name, arms in by_fixture.items():
        if name in ("tier4_moderate", "near_singular_omega"):
            continue
        check(all(arms[label]["converged"] and arms[label]["outer_iterations"] <= 13 for label in (modes, exact, secant)), f"README: {name} is said to have no convergence tail under any curvature model")
    for name, arms in by_fixture.items():
        check(0.75 < per_trial(arms[secant]) / per_trial(arms[modes]) < 1.25, f"README: {name}: a secant trial is said to cost what a curvature-free trial costs")
        check(0.8 < per_trial(arms[exact]) / per_trial(arms[modes]) < 4.5, f"README: {name}: an exact-curvature trial is said to cost between about the same as a curvature-free trial and four times it")
        if name != "tier4_moderate":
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

    september_claims()
    reaudit_and_bisect_claims()


def september_claims():
    """What the README says of September's run (`b264b1da`), the report it keeps beside this one."""
    september = {fixture["fixture"]: {arm["arm"]: arm for arm in fixture["arms"]} for fixture in json.loads(SEPTEMBER.read_text())["fixtures"]}
    modes, exact, secant = LAPLACE_ARMS[0], LAPLACE_ARMS[1], LAPLACE_ARMS[2]
    zero_tr = TRUST_REGION_ARMS[1]

    def iterations(name, arm, count, converged=True):
        found = september[name][arm]
        check(found.get("outer_iterations") == count and found.get("converged") is converged, f"README: September's {name}/{arm} is said to take {count} iterations; it is {found.get('outer_iterations')}")

    # "11 against 65, a twenty-eighth of the wall time"; "the masked model 36 against 65".
    iterations("tier6_generic_ode_nonlinear", "rtr", 65)
    iterations("tier6_generic_ode_nonlinear", "rtr_cross_blocks_masked", 36)
    iterations("tier6_generic_ode_nonlinear", modes, 11)
    ratio = september["tier6_generic_ode_nonlinear"]["rtr"]["wall_ms"] / september["tier6_generic_ode_nonlinear"][modes]["wall_ms"]
    check(27.5 < ratio < 28.5, f"README: September's Tier 6 RTR is said to take 28 times the simultaneous arm's wall time; it is {ratio:.1f}")
    iterations("tier6_generic_ode_nonlinear", TRUST_REGION_ARMS[1], 60, converged=False)
    # "136 -> 26, 189 -> 72" (exact curvature), "the secant 66", "128" (trust region from zero).
    iterations("near_singular_omega", modes, 136)
    iterations("near_singular_omega", exact, 26)
    iterations("tier4_moderate", modes, 189)
    iterations("tier4_moderate", exact, 72)
    iterations("tier4_moderate", secant, 66)
    iterations("tier4_moderate", zero_tr, 128)
    # "RTR stalled at -9.79 and the simultaneous arms at -10.88"; "36 iterations" is the masked Tier 6 arm above.
    tier4 = september["tier4_moderate"]
    check(f"{tier4['rtr']['marginal_objective']:.2f}" == "-9.79" and not tier4["rtr"]["converged"], "README: September's Tier 4 RTR is said to stall at -9.79")
    check(f"{tier4[secant]['marginal_objective']:.2f}" == "-10.88", "README: September's Tier 4 simultaneous arms are said to reach -10.88")
    # §5 item 2: "within one iteration of the exact model on five fixtures (66 against 72 on Tier 4)".
    within = [name for name, arms in september.items() if name != "tier4_moderate" and abs(arms[secant]["outer_iterations"] - arms[exact]["outer_iterations"]) <= 1]
    check(len(within) == 5, f"README: September's secant is said to be within one iteration of the exact model on five fixtures; it is on {len(within)}")


def reaudit_and_bisect_claims():
    """Section 3b's prose about the re-audit and the bisect, held to `stationarity_reaudit*.json` and `drift_bisect.json`."""
    now = {arm["arm"]: arm for arm in json.loads(REAUDIT.read_text())["arms"]}
    then = {arm["arm"]: arm for arm in json.loads(REAUDIT_275.read_text())["arms"]}
    stalls = ("rtr", "rtr_cross_blocks_masked")
    # "gradient norms of 17 and 13 where there were 48 and 1180"; "correlation eigenvalues 1.5e-9 and 3.9e-10".
    check([round(now[arm]["rebuilt_point"]["marginal_gradient_norm"]) for arm in stalls] == [17, 13], "README: the two RTR stall points are said to have gradient norms of 17 and 13 now")
    check([round(then[arm]["committed"]["marginal_gradient_norm"]) for arm in stalls] == [48, 1180], "README: the two RTR stall points are said to have had gradient norms of 48 and 1180 at 68ed316c")
    check([f"{now[arm]['omega_correlation_min_eigenvalue']:.1e}" for arm in stalls] == ["1.5e-09", "3.9e-10"], "README: the two RTR stall points are said to have Omega correlation eigenvalues of 1.5e-9 and 3.9e-10")
    check(all(now[arm]["rebuilt_point"]["converged_solver"]["hessian_min_eigenvalue"] > 0 for arm in stalls), "README: the Hessian at both RTR stall points is said to be positive semidefinite now")

    bisect = json.loads(BISECT.read_text())
    moves = {move["id"]: [(boundary["old_value"], boundary["new_value"], boundary["first_new"]["commit"][:8]) for boundary in move["boundaries"]] for move in bisect["moves"]}
    # "RTR converges in 13 iterations at 31c7687d"; "Tier 6 65 -> 38 (#190) -> 25 (#253)".
    last = moves["tier4_rtr"][-1]
    check(last[2] == "31c7687d" and last[1][0] == "converged" and last[1][1] == 13, "README: Tier 4 RTR is said to converge in 13 iterations at 31c7687d")
    check([(old[1], new[1], commit) for old, new, commit in moves["tier6_rtr"]] == [(65, 38, "9b2ea40d"), (38, 25, "409f5ac6")], "README: Tier 6 RTR is said to go 65 -> 38 at 9b2ea40d and 38 -> 25 at 409f5ac6")
    # "the trust region from the conditional modes converged for the first time, in 48 iterations, at 6bb5ae14".
    histories = {entry["arm"]: entry["history"] for entry in bisect["arm_histories"]}
    history = histories["tier4_moderate/simultaneous/laplace_at_eta/modes/secant_curvature/trust_region"]
    check(history[1]["value"][1] == 48 and history[1]["first_seen"][:8] == "6bb5ae14", "README: the Tier 4 trust region from the modes is said to converge in 48 iterations at 6bb5ae14")
    # The trace on either side of f0ca19fc: "the same path for 64 iterations ... step of length 2.6e-9 ... 19 to 5e-7 ... 1.4e-8 ... 0.13 ... 9e-9 ... five orders ... 119 ... ceiling".
    divergence = bisect["trace_divergences"][-1]
    old, new = divergence["old"], divergence["new"]
    check(divergence["identical_iterations"] == 64 and divergence["first_new"][:8] == "f0ca19fc", "README: the builds on either side of f0ca19fc are said to follow the same path for 64 iterations")
    check(f"{old['first_differing_iteration']['step']:.1e}" == "2.6e-09" and round(old["gradient_norm_before_first_differing_iteration"]) == 19 and f"{old['first_differing_iteration']['gradient_norm']:.0e}" == "5e-07", "README: the earlier build is said to take a step of 2.6e-9 that brings the gradient norm from 19 to 5e-7")
    check(f"{old['omega_correlation_min_eigenvalue']:.1e}" == "1.4e-08" and f"{new['first_differing_iteration']['step']:.2f}" == "0.13", "README: the earlier build is said to stop with Omega at 1.4e-8, the later one to take a step of 0.13")
    check(8e-9 < old["merit_value"] - new["merit_value"] < 1e-8 and new["rejected_trials"] == 119 and new["final_damping"] >= 1e12 and not new["converged"], "README: the later build is said to lower the merit by another 9e-9, reject 119 trials and end with its damping at the ceiling")
    check(4.4 < math.log10(old["omega_correlation_min_eigenvalue"] / new["omega_correlation_min_eigenvalue"]) < 4.6, "README: Omega is said to collapse four and a half more orders of magnitude")
    # "The Tier 6 RTR fit takes a fiftieth of what September's code takes, and the simultaneous arm on Tier 6 and on Tier 4 about an eighth."
    walls = bisect["controls"]["end_wall_ms"]
    ratios = {key: walls["good"][key] / walls["bad"][key] for key in walls["good"]}
    check(45 < ratios["tier6_generic_ode_nonlinear/rtr"] < 55, "README: the Tier 6 RTR fit is said to take about a fiftieth of September's wall time")
    check(all(7 < ratios[f"{name}/simultaneous/laplace_at_eta/modes"] < 9 for name in ("tier6_generic_ode_nonlinear", "tier4_moderate")), "README: the simultaneous arm on Tiers 6 and 4 is said to take about an eighth of September's wall time")


if REPORT == CURRENT:
    claims()

if failures:
    print(f"verify_joint_simultaneous_step: FAILED on {REPORT}")
    for failure in failures:
        print(f"  - {failure}")
    raise SystemExit(1)
print(f"verify_joint_simultaneous_step: ok ({REPORT.name})")
