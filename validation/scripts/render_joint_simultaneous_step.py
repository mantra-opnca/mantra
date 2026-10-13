#!/usr/bin/env python3
"""Renders the tables of validation/joint_simultaneous_step/README.md from its reports (issue #279).

The README's tables were typed by hand from a report the study had stopped reproducing, and from
earlier runs than the one committed. Every table of §§1-5 is now a generated block
(`<!-- generated:NAME:begin -->`), a function of committed files only:

    reports/joint_simultaneous_step_spike.json            the study at the revision it is stamped with
    reports/joint_simultaneous_step_spike_b264b1da.json   the run of September 2026 (history)
    reports/stationarity_reaudit.json                     September's points, evaluated at a stamped revision
    reports/stationarity_reaudit_68ed316c.{json,md}       the same at issue #275's resolution (history)
    reports/drift_bisect.json                             which commits moved the study (history)

The prose between the blocks is written by hand; what it states beyond the tables is asserted by
`verify_joint_simultaneous_step.py`. `--check` writes nothing and fails if the README is not what
the reports render to; `just validation` runs it, so the page cannot drift from its reports.

Usage: render_joint_simultaneous_step.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/joint_simultaneous_step")
RTR, MASKED = "rtr", "rtr_cross_blocks_masked"
MODES = "simultaneous/laplace_at_eta/modes"
EXACT = f"{MODES}/exact_curvature"
SECANT = f"{MODES}/secant_curvature"
SECANT_TR = f"{SECANT}/trust_region"
ZERO = "simultaneous/laplace_at_eta/zero"
ZERO_TR = f"{ZERO}/secant_curvature/trust_region"
JOINT_MAP = "simultaneous/joint_penalized/modes"
RESTART = "rtr_restarted_from_laplace_at_eta_point"
LAPLACE_ARMS = (MODES, EXACT, SECANT, SECANT_TR, ZERO, ZERO_TR)
# Issue #282: the four arms from the conditional modes, each also with the random effects carried
# as `w`, `eta = B(c) w` (the non-centered state).
FROM_MODES = ((MODES, "curvature excluded, LM"), (EXACT, "exact curvature, LM"), (SECANT, "secant, LM"), (SECANT_TR, "secant, trust region"))
NON_CENTERED = "non_centered"
# The run before issue #282 changed what the simultaneous step stops on: the newer end of the
# drift bisect, and the run section 3b sets against September's.
BEFORE_282 = "joint_simultaneous_step_spike_360e4956.json"
OVERVIEW = ((RTR, "RTR"), (MASKED, "RTR, cross blocks masked"), (MODES, "modes"), (EXACT, "modes, exact curvature"), (SECANT, "modes, secant"), (SECANT_TR, "modes, secant, trust region"), (ZERO, "zero"), (ZERO_TR, "zero, secant, trust region"))
CLOSED_FORM = ("issue21_six_subject_iv", "tier1_well_conditioned", "mixed_domain_chart")
NONLINEAR = ("tier4_moderate", "near_singular_omega", "tier6_generic_ode_nonlinear")


def sci(value, digits=1, signed=False):
    """`1.7e-7`: scientific with the exponent as a plain integer and an ASCII minus."""
    if value is None:
        return ""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:{'+' if signed else ''}.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def milliseconds(value):
    return "" if value is None else (f"{value:.0f} ms" if value >= 10 else f"{value:.1f} ms")


def arms_of(fixture):
    return {arm["arm"]: arm for arm in fixture["arms"]}


def fixture_named(report, name):
    return next(fixture for fixture in report["fixtures"] if fixture["fixture"] == name)


def last_rejection(arm):
    trace = arm.get("trace") or []
    return trace[-1].get("rejection_reason") if trace else None


def convergence(arm, max_iterations):
    """What the arm reported, never inferred from its iteration count."""
    if "error" in arm:
        return "error"
    if arm["converged"]:
        return "yes"
    if last_rejection(arm) == "trust-region-collapsed":
        return "no (trust region collapsed)"
    if arm["outer_iterations"] >= max_iterations:
        return "no (iteration cap)"
    return "no"


def final_gradient_norm(arm):
    """The arm's own gradient norm where it stopped: the last entry of its trace."""
    trace = arm.get("trace") or []
    return trace[-1]["gradient_norm"] if trace else None


def result_rows(report, fixtures):
    rows = []
    for name in fixtures:
        fixture = fixture_named(report, name)
        for index, arm in enumerate(fixture["arms"]):
            lead = [name if index == 0 else "", f"`{arm['arm']}`", convergence(arm, report["max_iterations"])]
            if "error" in arm:
                rows.append(lead + [""] * 7 + [arm["error"][:90]])
                continue
            gap, fixed = arm.get("marginal_objective_gap_to_rtr"), arm.get("fixed_effect_max_relative_distance_to_rtr")
            rows.append(lead + [
                arm["outer_iterations"],
                f"{arm['marginal_objective']:.5f}",
                sci(gap, signed=True),
                "" if fixed is None else f"{100 * fixed:.2f}%",
                ", ".join(f"{ratio:.3f}" for ratio in arm.get("omega_diagonal_ratio_to_rtr", [])),
                sci(arm.get("final_eta_distance_to_modes")),
                milliseconds(arm["wall_ms"]),
                sci(final_gradient_norm(arm)),
            ])
    header = ["fixture", "arm", "converged", "outer", "marginal", "gap to RTR", "fixed", "Omega ratio", "eta distance to modes", "wall", "g"]
    return table(header, ["---", "---", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---:"], rows)


def overview(report):
    rows = []
    for fixture in report["fixtures"]:
        arms, row = arms_of(fixture), [fixture["fixture"]]
        for name, _ in OVERVIEW:
            arm = arms.get(name, {})
            if "outer_iterations" not in arm:
                row.append("error" if "error" in arm else "")
                continue
            row.append(f"{arm['outer_iterations']} it, {milliseconds(arm['wall_ms'])}" + ("" if arm["converged"] else ", **no**"))
        rows.append(row)
    return table(["fixture", *(label for _, label in OVERVIEW)], ["---"] + ["---:"] * len(OVERVIEW), rows)


def cost(report):
    rows = []
    for name in NONLINEAR:
        arms = arms_of(fixture_named(report, name))
        for index, label in enumerate((*LAPLACE_ARMS, *(f"{name}/{NON_CENTERED}" for name, _ in FROM_MODES))):
            arm = arms.get(label, {})
            if "trace" not in arm:
                rows.append([name if index == 0 else "", f"`{label}`", convergence(arm, report["max_iterations"]) if arm else "", "", "", "", "", "", ""])
                continue
            trials = arm["trial_evaluations"]
            rows.append([
                name if index == 0 else "",
                f"`{label}`",
                convergence(arm, report["max_iterations"]),
                arm["outer_iterations"],
                sum(1 for step in arm["trace"] if step["rejected"]),
                trials,
                arm["mode_searches"],
                sci(arm.get("final_damping")),
                f"{arm['wall_ms'] / trials:.2f} ms",
            ])
    header = ["fixture", "arm", "converged", "outer", "rejected trials", "trial evaluations", "mode searches", "final damping (trust-region arms: final radius)", "wall per trial"]
    return table(header, ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def joint_map_bias(report):
    rows = []
    for fixture in report["fixtures"]:
        arm = arms_of(fixture).get(JOINT_MAP, {})
        if "marginal_objective" not in arm:
            rows.append([fixture["fixture"], convergence(arm, report["max_iterations"]) if arm else "", "", "", "", ""])
            continue
        rows.append([
            fixture["fixture"],
            convergence(arm, report["max_iterations"]),
            arm["outer_iterations"],
            sci(arm["marginal_objective_gap_to_rtr"], digits=2, signed=True),
            f"{100 * arm['fixed_effect_max_relative_distance_to_rtr']:.1f}%",
            ", ".join(f"{ratio:.2f}" for ratio in arm["omega_diagonal_ratio_to_rtr"]),
        ])
    header = ["fixture", "converged", "outer", "marginal objective above RTR's (nats)", "largest fixed-effect distance to RTR", "Omega diagonal over RTR's"]
    return table(header, ["---", "---", "---:", "---:", "---:", "---"], rows)


def tier4_stationarity(report):
    rows = []
    for arm in fixture_named(report, "tier4_moderate")["arms"]:
        audit = arm.get("stationarity") or {}
        if "error" in arm:
            rows.append([f"`{arm['arm']}`", "error", "", "", "", "", "", ""])
            continue
        low, high = audit.get("hessian_min_eigenvalue"), audit.get("hessian_max_eigenvalue")
        rows.append([
            f"`{arm['arm']}`",
            convergence(arm, report["max_iterations"]),
            f"{arm['marginal_objective']:.6f}",
            sci(audit.get("marginal_gradient_norm")),
            sci(low) if low is not None else audit.get("error", ""),
            sci(high),
            sci(low / high) if low is not None and high else "",
            sci(arm.get("omega_correlation_min_eigenvalue")),
        ])
    header = ["arm", "converged", "marginal", "marginal gradient norm", "Hessian smallest eigenvalue", "largest", "smallest over largest", "smallest eigenvalue of Omega's correlation matrix"]
    return table(header, ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def boundary_diagnostics(report):
    arm = arms_of(fixture_named(report, "tier4_moderate"))[RTR]
    lines = [f"- {diagnostic}" for diagnostic in arm.get("boundary_diagnostics", [])]
    return "\n".join(lines) if lines else "- (none)"


def q2_iterations(report):
    rows = []
    for fixture in report["fixtures"]:
        arms = arms_of(fixture)
        rtr, masked = arms[RTR], arms.get(MASKED, {})
        if "outer_iterations" not in masked:
            rows.append([fixture["fixture"], rtr["outer_iterations"], "error", ""])
            continue
        shown = lambda arm: f"{arm['outer_iterations']}" + ("" if arm["converged"] else f" ({convergence(arm, report['max_iterations'])})")  # noqa: E731
        rows.append([fixture["fixture"], shown(rtr), shown(masked), sci(masked["marginal_objective_gap_to_rtr"], signed=True)])
    return table(["fixture", "`rtr` iterations", "masked iterations", "masked objective minus `rtr`'s (nats)"], ["---", "---:", "---:", "---:"], rows)


def q2_coupling(report):
    coupling = next(fixture["coupling"] for fixture in report["fixtures"] if fixture.get("coupling"))
    start, optimum = coupling["at_start"], coupling["at_rtr_optimum"]
    rows = [
        ["Frobenius norm of the off-diagonal blocks over that of the diagonal blocks", f"{start['off_diagonal_to_block_diagonal_frobenius_ratio']:.3f}", f"{optimum['off_diagonal_to_block_diagonal_frobenius_ratio']:.3f}"],
        ["cosine between the full and the block-diagonal Newton directions", f"{start['newton_direction_cosine_full_vs_block_diagonal']:.3f}", f"{optimum['newton_direction_cosine_full_vs_block_diagonal']:.3f}"],
    ]
    return table(["coupling of the exact IFT Hessian, issue #21's fixture", "at the start", "at the RTR optimum"], ["---", "---:", "---:"], rows)


def largest_relative_change(then, now):
    values = [(then["parameters"][name], now["parameters"][name]) for name in then["parameters"] if name in now["parameters"]]
    values += [(a, b) for row_then, row_now in zip(then["omega"], now["omega"]) for a, b in zip(row_then, row_now)]
    return max((abs(b - a) / max(abs(a), 1e-300) for a, b in values), default=0.0)


def drift(september, report):
    """Every arm then and now. `moved` is the largest relative change over the fixed effects,
    residual parameters and Omega cells; an arm is unchanged only if nothing it reports moved."""
    rows, unchanged, late_digits, total = [], 0, 0, 0
    for fixture in report["fixtures"]:
        then_arms = arms_of(fixture_named(september, fixture["fixture"]))
        for index, now in enumerate(fixture["arms"]):
            then = then_arms.get(now["arm"])
            if then is None:
                continue
            total += 1
            lead = [fixture["fixture"] if index == 0 else "", f"`{now['arm']}`"]
            side = lambda arm, cap: ([convergence(arm, cap), "", "", ""] if "marginal_objective" not in arm else [convergence(arm, cap), arm["outer_iterations"], f"{arm['marginal_objective']:.5f}", milliseconds(arm["wall_ms"])])  # noqa: E731
            if "marginal_objective" in then and "marginal_objective" in now:
                change = largest_relative_change(then, now)
                same_run = then["converged"] == now["converged"] and then["outer_iterations"] == now["outer_iterations"]
                if same_run and change == 0 and then["marginal_objective"] == now["marginal_objective"]:
                    unchanged += 1
                    moved = "nothing"
                else:
                    late_digits += same_run and change < 1e-6
                    moved = sci(change)
            else:
                moved = "" if "error" in then and "error" in now else "ran then" if "error" in now else "runs now"
            rows.append(lead + side(then, september["max_iterations"]) + side(now, report["max_iterations"]) + [moved])
    then_label, now_label = "September", f"`{report['head'][:8]}`"
    header = ["fixture", "arm", f"{then_label}: converged", "outer", "marginal", "wall", f"{now_label}: converged", "outer", "marginal", "wall", "largest relative change of an estimate"]
    summary = (
        f"Arms unchanged in convergence, iteration count, objective and every estimate: {unchanged} of {total}. "
        f"Same convergence and iteration count with every estimate within 1e-6 (relative) of September's: {late_digits} more. "
        f"Different in convergence, in iteration count or by more than that: {total - unchanged - late_digits}."
    )
    return summary + "\n\n" + table(header, ["---", "---", "---", "---:", "---:", "---:", "---", "---:", "---:", "---:", "---:"], rows)


def drift_points(reaudit_then, reaudit_now):
    """September's final points on Tier 4, evaluated when issue #275 was resolved and now."""
    then_arms = {arm["arm"]: arm for arm in reaudit_then["arms"]}
    rows = []
    for now in reaudit_now["arms"]:
        then = then_arms.get(now["arm"], {})
        if "rebuilt_point" not in now or "rebuilt_point" not in then:
            continue
        tight = lambda arm: arm["rebuilt_point"]["mode_tolerance_sensitivity"][-1].get("hessian_min_eigenvalue")  # noqa: E731
        rows.append([
            f"`{now['arm']}`",
            sci(now.get("omega_correlation_min_eigenvalue")),
            sci(then["rebuilt_point"]["marginal_gradient_norm"], digits=2),
            sci(now["rebuilt_point"]["marginal_gradient_norm"], digits=2),
            sci(then["rebuilt_point"]["converged_solver"]["hessian_min_eigenvalue"], digits=2),
            sci(tight(then), digits=2),
            sci(now["rebuilt_point"]["converged_solver"]["hessian_min_eigenvalue"], digits=2),
            sci(tight(now), digits=2),
            sci(now["rebuilt_point"]["converged_solver"]["hessian_max_eigenvalue"], digits=2),
        ])
    header = [
        "September's final point of",
        "smallest eigenvalue of its Omega's correlation matrix",
        "gradient norm at 68ed316c",
        "now",
        "Hessian smallest eigenvalue at 68ed316c",
        "with the modes 10^4 times tighter",
        "now",
        "with the modes 10^4 times tighter",
        "largest, now",
    ]
    return table(header, ["---"] + ["---:"] * 8, rows)


def same_path(then, now):
    """Whether two runs of an arm take the same iterations for as long as both run: the merit,
    step length and rejection of every iteration either has, to the bit."""
    a, b = then.get("trace"), now.get("trace")
    if a is None or b is None:
        return None
    return all(x["objective"] == y["objective"] and x["step"] == y["step"] and x["rejected"] == y["rejected"] for x, y in zip(a, b))


def coordinates(before, report):
    """Issue #282: each arm from the conditional modes before the change, with the centered state
    now, and with the non-centered state."""
    cap = report["max_iterations"]

    def cells(arm, gradient=True):
        if arm is None or "marginal_objective" not in arm:
            return ["" if arm is None else convergence(arm, cap), "", ""] + ([""] if gradient else [])
        shown = [convergence(arm, cap), arm["outer_iterations"], sci(arm["marginal_objective_gap_to_rtr"], signed=True)]
        return shown + ([sci(final_gradient_norm(arm))] if gradient else [])

    rows, identical, compared = [], 0, 0
    for fixture in report["fixtures"]:
        arms, before_arms = arms_of(fixture), arms_of(fixture_named(before, fixture["fixture"]))
        for index, (name, label) in enumerate(FROM_MODES):
            centered, moving, was = arms.get(name), arms.get(f"{name}/{NON_CENTERED}"), before_arms.get(name)
            path = same_path(was or {}, centered or {})
            if path is not None:
                compared += 1
                identical += path
            eta_gradient = (centered or {}).get("final_eta_gradient_norm")
            rows.append([fixture["fixture"] if index == 0 else "", label, *cells(was, gradient=False), *cells(centered), sci(eta_gradient), *cells(moving)])
    for fixture in report["fixtures"]:
        before_arms = arms_of(fixture_named(before, fixture["fixture"]))
        for arm in fixture["arms"]:
            if arm["arm"] in before_arms and arm["arm"] not in {name for name, _ in FROM_MODES}:
                path = same_path(before_arms[arm["arm"]], arm)
                if path is not None:
                    compared += 1
                    identical += path
    header = [
        "fixture", "curvature model, step control",
        "before: converged", "outer", "gap to RTR",
        "centered: converged", "outer", "gap to RTR", "gradient over (theta, w)", "largest subject gradient in eta",
        "non-centered: converged", "outer", "gap to RTR", "gradient over (theta, w)",
    ]
    summary = (
        f"Simultaneous arms of `{before['head'][:8]}` that take the same iterations in this run for as long as both run "
        f"(merit, step length and rejection of every iteration, to the bit): {identical} of {compared}. "
        "What differs is where each stops."
    )
    return summary + "\n\n" + table(header, ["---", "---", "---", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---:"], rows)


def stop_test(before, report):
    """Tier 4's exact-curvature arm: the gradient the old test read and the one the new one reads,
    at the iterations the two runs share."""
    name = "tier4_moderate"
    was, now = arms_of(fixture_named(before, name))[EXACT], arms_of(fixture_named(report, name))[EXACT]
    rows = []
    last = len(now["trace"]) - 1
    for index in sorted({0, 5, 10, 15, 20, 25, last} & set(range(len(now["trace"])))):
        rows.append([
            now["trace"][index]["iteration"],
            f"{now['trace'][index]['objective']:.8f}",
            sci(was["trace"][index]["gradient_norm"]),
            sci(now["eta_gradient_norms"][index]),
            sci(now["trace"][index]["gradient_norm"]),
        ])
    header = ["iteration", "merit", f"gradient over (theta, eta), which `{before['head'][:8]}` stopped on", "largest subject gradient in eta", "gradient over (theta, w), which the fit stops on"]
    return table(header, ["---:"] * 5, rows)


GRADIENT_TEST_ONLY = "gradient_test_only"


def gradient_test(report):
    """Tier 4's curvature-model arms where only the gradient tolerance can end the fit."""
    arms = arms_of(fixture_named(report, "tier4_moderate"))
    rows = []
    for state, suffix in (("centered", ""), ("non-centered", f"/{NON_CENTERED}")):
        for index, (name, label) in enumerate(FROM_MODES[1:]):
            arm = arms[f"{name}{suffix}/{GRADIENT_TEST_ONLY}"]
            rows.append([
                state if index == 0 else "",
                label,
                convergence(arm, report["max_iterations"]),
                arm["outer_iterations"],
                sci(arm["marginal_objective_gap_to_rtr"], digits=2, signed=True),
                sci(final_gradient_norm(arm)),
                sci(arm["final_eta_gradient_norm"]),
                sci(arm["omega_correlation_min_eigenvalue"]),
                sci(arm["stationarity"]["marginal_gradient_norm"]),
            ])
    header = ["state", "curvature model, step control", "converged", "outer", "gap to RTR", "gradient over (theta, w)", "largest subject gradient in eta", "smallest eigenvalue of Omega's correlation matrix", "marginal gradient norm"]
    return table(header, ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


MOVES = {
    "tier4_rtr": "Tier 4 `rtr` (convergence, iterations, last rejection, objective)",
    "tier6_rtr": "Tier 6 `rtr`",
    "tier4_joint_penalized": "Tier 4 joint-penalized arm",
    "tier4_exact_curvature": "Tier 4 exact-curvature arm",
    "september_rtr_point": "Hessian and gradient norm at September's Tier 4 `rtr` stall point",
    "september_restart_point": "Hessian and gradient norm at September's restarted-RTR point",
}


def shown_value(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(shown_value(item) for item in value if item is not None)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def drift_bisect(bisect):
    """One row per commit at which a named result moved, oldest first."""
    span = bisect["range"]
    controls = bisect["controls"]
    lines = [
        f"Recorded {bisect['recorded']} by `validation/scripts/joint_step_drift_bisect.py` at {evidence_provenance.describe(bisect)}: "
        f"{len(bisect['commits'])} of the {span['candidate_commits']} candidate commits between `{span['good'][:10]}` and `{span['bad'][:10]}` "
        f"were built and run ({span['first_parent_commits']} first-parent commits in all; {len(bisect['unbuildable'])} of those tried could not be built or run).",
        "",
        f"- The build of `{span['good'][:10]}` reproduces the September report: " + ("every leaf but the wall times is identical." if controls["good_reproduces_september_report"] else f"**no**, {controls['good_differing_leaves']} leaves differ."),
        f"- The build of `{span['bad'][:10]}` reproduces the report computed at that revision (`reports/{BEFORE_282}`): " + ("every leaf but the wall times is identical." if controls["bad_reproduces_current_report"] else f"**no**, {controls['bad_differing_leaves']} leaves differ."),
        "- One thread gives the same numbers as the default at both ends: " + ("yes." if all(controls["single_thread_identical"].values()) else f"**no** ({controls['single_thread_identical']})."),
        "",
    ]
    position = {commit["commit"]: commit["position"] for commit in bisect["commits"]}
    by_commit, unresolved = {}, []
    for move in bisect["moves"]:
        label = MOVES.get(move["id"], move["reads"])
        for boundary in move["boundaries"]:
            change = f"{label}: {shown_value(boundary['old_value'])} → {shown_value(boundary['new_value'])}"
            if boundary["resolved"]:
                by_commit.setdefault(boundary["first_new"]["commit"], (boundary, []))[1].append(change)
            else:
                unresolved.append(f"- {change}: not resolved, somewhere in the {boundary['unvisited_between']} unvisited commits up to `{boundary['first_new']['commit'][:10]}`.")
    rows = []
    for commit in sorted(by_commit, key=position.get):
        boundary, changes = by_commit[commit]
        first = boundary["first_new"]
        rows.append([f"`{commit[:10]}` {first['date']}", boundary.get("cause") or first["subject"], "<br>".join(changes)])
    lines.append(table(["commit", "what it changed", "what moved at it"], ["---"] * 3, rows))
    if unresolved:
        lines += ["", *unresolved]
    histories = [entry for entry in bisect.get("arm_histories", []) if entry["arm"].split("/", 1)[0] in NONLINEAR]
    if histories:
        lines += ["", "Convergence and iteration count of every arm on the three nonlinear fixtures that changed along the visited commits, with the first visited commit at each new value (in brackets where the change is not narrowed to that one commit):", ""]
        shape = lambda value: value if isinstance(value, str) else f"{value[1]}" + ("" if value[0] == "converged" else " (no)")  # noqa: E731
        arm_rows = []
        for entry in histories:
            fixture, arm = entry["arm"].split("/", 1)
            steps = [shape(entry["history"][0]["value"])]
            for step in entry["history"][1:]:
                commit = f"`{step['first_seen'][:8]}`"
                steps.append(f"{shape(step['value'])} at {commit}" if step["resolved"] else f"{shape(step['value'])} [by {commit}]")
            arm_rows.append([fixture, f"`{arm}`", " → ".join(steps)])
        lines.append(table(["fixture", "arm", f"outer iterations, September to `{span['bad'][:8]}` ((no): did not converge)"], ["---"] * 3, arm_rows))
    walls = controls.get("end_wall_ms") or {}
    if walls.get("good") and walls.get("bad"):
        lines += ["", f"Wall time of six fits at the two ends, both rebuilt and run back to back on {bisect['recorded']}:", ""]
        timed = [[f"`{key.split('/', 1)[1]}` on {key.split('/', 1)[0]}", milliseconds(walls["good"][key]), milliseconds(walls["bad"][key]), f"{walls['good'][key] / walls['bad'][key]:.1f}"] for key in walls["good"]]
        lines.append(table(["fit", f"`{span['good'][:10]}`", f"`{span['bad'][:10]}`", "ratio"], ["---", "---:", "---:", "---:"], timed))
    return "\n".join(lines)


def drift_trace(bisect):
    """The exact-curvature Tier 4 arm on either side of each commit it moved at."""
    rows = []
    for entry in bisect.get("trace_divergences", []):
        for index, (side, commit) in enumerate((("old", entry["last_old"]), ("new", entry["first_new"]))):
            arm = entry[side]
            first = arm["first_differing_iteration"] or {}
            rows.append([
                f"`{entry['first_new'][:10]}`" if index == 0 else "",
                entry["identical_iterations"] if index == 0 else "",
                f"`{commit[:10]}`" + (" (before)" if side == "old" else " (at it)"),
                sci(arm["gradient_norm_before_first_differing_iteration"]),
                sci(first.get("step")),
                sci(first.get("gradient_norm")),
                f"{arm['outer_iterations']}" + ("" if arm["converged"] else " (no)"),
                f"{arm['merit_value']:.10f}",
                sci(arm["omega_correlation_min_eigenvalue"]),
                arm["rejected_trials"],
                sci(arm["final_damping"]),
                sci(arm["final_gradient_norm"]),
            ])
    header = ["boundary", "iterations on which the two traces agree to six digits", "build", "gradient norm going into the first differing iteration", "its step length", "gradient norm after it", "outer iterations ((no): not converged)", "final merit", "final smallest eigenvalue of Omega's correlation matrix", "rejected trials", "final damping", "final gradient norm"]
    return table(header, ["---", "---:", "---"] + ["---:"] * 9, rows)


def blocks(root):
    layer = root / LAYER
    load = lambda name: json.loads((layer / "reports" / name).read_text())  # noqa: E731
    report = load("joint_simultaneous_step_spike.json")
    september = load("joint_simultaneous_step_spike_b264b1da.json")
    before = load(BEFORE_282)
    out = {
        "revision": (
            f"Computed at {evidence_provenance.describe(report)}: "
            "[`reports/joint_simultaneous_step_spike.json`](reports/joint_simultaneous_step_spike.json), "
            f"at most {report['max_iterations']} outer iterations per arm, {report['total_wall_ms'] / 1000:.1f} s for the whole study "
            f"in release on {report['logical_cores']} logical cores."
        ),
        "overview": overview(report),
        "results-closed-form": result_rows(report, CLOSED_FORM),
        "results-nonlinear": result_rows(report, NONLINEAR),
        "cost": cost(report),
        "joint-map-bias": joint_map_bias(report),
        "tier4-stationarity": tier4_stationarity(report),
        "tier4-boundary-diagnostics": boundary_diagnostics(report),
        "reaudit": (layer / "reports" / "stationarity_reaudit_68ed316c.md").read_text().strip(),
        "q2-iterations": q2_iterations(report),
        "q2-coupling": q2_coupling(report),
        "drift": drift(september, before),
        "coordinates": coordinates(before, report),
        "stop-test": stop_test(before, report),
        "gradient-test": gradient_test(report),
    }
    reaudit_now = load("stationarity_reaudit.json")
    out["drift-points"] = f"September's points evaluated at {evidence_provenance.describe(reaudit_now)} (`reports/stationarity_reaudit.json`):\n\n" + drift_points(load("stationarity_reaudit_68ed316c.json"), reaudit_now)
    if (layer / "reports" / "drift_bisect.json").exists():
        out["drift-bisect"] = drift_bisect(load("drift_bisect.json"))
        out["drift-trace"] = drift_trace(load("drift_bisect.json"))
    return out


def render(root):
    path = root / LAYER / "README.md"
    text = path.read_text()
    for name, body in blocks(root).items():
        text = replace_block(text, name, body, path)
    return path, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true", help="write nothing; fail if the README is not what the reports render to")
    args = parser.parse_args()
    path, text = render(Path(args.root).resolve())
    if args.check:
        if path.read_text() != text:
            sys.exit(f"{path} is not what its reports render to; run `python3 validation/scripts/render_joint_simultaneous_step.py .`")
        print(f"render_joint_simultaneous_step: {path.name} matches its reports")
        return
    path.write_text(text)
    print(f"rendered {path}")


if __name__ == "__main__":
    main()
