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

Sections 9 to 11 (issue #174) rest on the Tier 2 diagnostics that the heavy tests of
`crates/mantra-fit/src/joint_simultaneous.rs` write (`just joint-step-diagnostics`):
`schur_metric_tier2.json`, `eta_runaway_traces.json`, `per_subject_safeguard_replicate_0.json` and
`per_subject_safeguard_tier2.json`. Each block asserts the conclusion its prose draws and stops
the renderer when a rerun contradicts it.

Sections 6, 8, 10 and 12 (issue #174) rest on the calibration ladder's reports of the joint arm
(`validation/calibration_ladder/reports/joint_simultaneous_comparison_*.json` and the raw and
verification reports beside them) and are generated blocks too: the ladder tables and their
measured lines, the knob sweep, the replicate overlap and the safeguard sweep.

The prose between the blocks is written by hand; what it states beyond the tables is asserted by
`verify_joint_simultaneous_step.py`. `--check` writes nothing and fails if the README is not what
the reports render to; `just validation` runs it, so the page cannot drift from its reports.

Usage: render_joint_simultaneous_step.py [ROOT] [--check]
"""

import argparse
import json
import math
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


LADDER = Path("validation/calibration_ladder/reports")
LADDER_SMOKE = "joint_simultaneous_comparison_smoke.json"
LADDER_FULL = "joint_simultaneous_comparison_full.json"
SWEEP = tuple((control, curvature, init) for control in ("tr", "lm") for curvature in ("secant", "exact") for init in ("cm", "zero"))
SWEEP_LABELS = {"tr": "trust-region", "lm": "levenberg-marquardt", "secant": "secant", "exact": "exact", "cm": "conditional-modes", "zero": "zero"}
SAFEGUARD = tuple((control, state) for control in ("tr", "lm") for state in ("disabled", "enabled"))
NOMINAL = 0.95


def wilson(successes, n, z=1.959964):
    """The Wilson interval the ladder's own scripts use (`wilson_interval` in
    `compare_calibration_ladder_arms.py`)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denominator = 1 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - spread) / denominator, (center + spread) / denominator


def ladder_tier(report, tier):
    return next(entry for entry in report["tiers"] if entry["tier"] == tier)


def ladder_table(comparison):
    rows = []
    for tier in comparison["tiers"]:
        for index, arm in enumerate(("rtr", "joint_simultaneous")):
            stats = tier[arm]
            rows.append([f"{tier['tier']} (`{tier['name']}`)" if index == 0 else "", f"`{arm}`", f"{stats['converged']}/{stats['replicates_requested']}", f"{stats['mean_wall_ms']:.0f} ms", f"{stats['mean_iterations']:.1f}"])
    return table(["tier", "arm", "converged", "mean wall", "mean outer it."], ["---", "---", "---:", "---:", "---:"], rows)


def paired_both(tier):
    return [row for row in tier["paired_replicates"] if row["rtr_converged"] and row["joint_converged"]]


def pair_facts(tier):
    """What the paired replicates that both arms converged on say about the two fixed points."""
    both = paired_both(tier)
    gaps = [abs(row["objective_gap_joint_minus_rtr"]) for row in both]
    differences = [abs(value) for row in both for value in row["estimate_diffs"].values()]
    bias = max(abs(tier["rtr"]["mean_absolute_relative_bias_percent"][name] - tier["joint_simultaneous"]["mean_absolute_relative_bias_percent"][name]) for name in tier["rtr"]["mean_absolute_relative_bias_percent"])
    same = all(tier["rtr"]["coverage_95"][name]["successes"] == tier["joint_simultaneous"]["coverage_95"][name]["successes"] for name in tier["rtr"]["coverage_95"])
    return {"n": len(both), "gap_low": min(gaps), "gap_high": max(gaps), "difference": max(differences), "bias": bias, "same_coverage": same}


def listed(names):
    return " (" + ", ".join(f"`{name}`" for name in names) + ")" if names else ""


def verification_failures(root, name, tier):
    checks = json.loads((root / LADDER / name).read_text())["checks"]
    wanted = [check for check in checks if check["test"].startswith(f"tier{tier}_coverage_wilson_ci_contains_nominal_")]
    return [check["test"].split("nominal_", 1)[1] for check in wanted if not check["passed"]], len(wanted)


def ladder_facts(root, comparison, verification, mode):
    """The numbers of section 6's bullets, for either scale: every tier from the paired report."""
    lines = []
    for number in (0, 1, 6):
        tier = ladder_tier(comparison, number)
        facts = pair_facts(tier)
        lines.append(
            f"- Tier {number}: {facts['n']} of {tier['joint_simultaneous']['replicates_requested']} replicates converged under both arms; their largest estimate difference is {sci(facts['difference'])} in absolute value and their objective gaps are between {sci(facts['gap_low'])} and {sci(facts['gap_high'])} nats in absolute value. "
            f"The 95% coverage counts are {'identical' if facts['same_coverage'] else '**not** identical'} on every parameter and the mean absolute relative bias differs by at most {facts['bias']:.4f} percentage points."
        )
    two = ladder_tier(comparison, 2)
    rtr, joint = two["rtr"], two["joint_simultaneous"]
    stuck = [row for row in two["paired_replicates"] if not row["joint_converged"]]
    both = pair_facts(two)
    lines.append(
        f"- Tier 2: the joint arm does not confirm convergence on {len(stuck)} of {joint['replicates_requested']} replicates (RTR on {rtr['replicates_requested'] - rtr['converged']}); "
        f"it takes {joint['mean_iterations']:.1f} mean outer iterations against RTR's {rtr['mean_iterations']:.1f}."
    )
    if mode == "smoke":
        lines.append(
            "- Tier 2, the replicates the joint arm does not confirm ("
            + ", ".join(str(row["replicate"]) for row in stuck)
            + "): objective gaps "
            + ", ".join(f"{row['objective_gap_joint_minus_rtr']:.2f}" for row in stuck)
            + f" nats, `V` off by up to {max(abs(row['estimate_diffs']['V']) for row in stuck):.1f}, joint evaluations "
            + ", ".join(str(row["trial_evaluations"]) for row in stuck)
            + "."
        )
    converged = [row for row in two["paired_replicates"] if row["joint_converged"]]
    low, high = min(row["trial_evaluations"] for row in converged), max(row["trial_evaluations"] for row in converged)
    lines.append(
        f"- Tier 2, the {both['n']} replicates both arms converged on: objective gaps between {sci(both['gap_low'])} and {sci(both['gap_high'])} nats, "
        f"largest estimate difference {both['difference']:.3f}; joint evaluations of the joint arm's converged replicates {low} to {high}; "
        f"`final_eta_distance_to_modes` {min(row['final_eta_distance_to_modes'] for row in converged):.3f} to {max(row['final_eta_distance_to_modes'] for row in converged):.3f}."
    )
    name = "omega_covariance[ETA_V,ETA_CL]"
    lines.append(f"- Tier 2, mean absolute relative bias of `{name}`: {rtr['mean_absolute_relative_bias_percent'][name]:.2f}% for RTR and {joint['mean_absolute_relative_bias_percent'][name]:.2f}% for the joint arm.")
    cl, cl_joint = rtr["coverage_95"]["CL"], joint["coverage_95"]["CL"]
    lines.append(f"- Tier 2, `CL` empirical 95% coverage: {cl['successes']}/{cl['n']} for RTR and {cl_joint['successes']}/{cl_joint['n']} for the joint arm, whose Wilson interval is [{cl_joint['wilson_95_interval'][0]:.3f}, {cl_joint['wilson_95_interval'][1]:.3f}].")
    failed, total = verification_failures(root, verification["joint"], 2)
    lines.append(f"- `verify_calibration_ladder.py` on the joint arm's report fails {len(failed)} of Tier 2's {total} coverage gates{listed(failed)}.")
    if "rtr" in verification:
        failed, total = verification_failures(root, verification["rtr"], 2)
        lines.append(f"- The same check on RTR's own report fails {len(failed)} of {total}{listed(failed)}.")
    six = ladder_tier(comparison, 6)
    lines.append(f"- Tier 6 mean wall time: {six['rtr']['mean_wall_ms']:.0f} ms for RTR and {six['joint_simultaneous']['mean_wall_ms']:.0f} ms for the joint arm, {six['rtr']['mean_wall_ms'] / six['joint_simultaneous']['mean_wall_ms']:.1f} times faster.")
    return "\n".join(lines)


def tier2_parameters(comparison):
    two = ladder_tier(comparison, 2)
    rows = []
    for name, rtr_cover in two["rtr"]["coverage_95"].items():
        joint_cover = two["joint_simultaneous"]["coverage_95"][name]
        rows.append([
            f"`{name}`",
            f"{rtr_cover['successes']}/{rtr_cover['n']}",
            f"{joint_cover['successes']}/{joint_cover['n']}",
            f"{two['rtr']['mean_absolute_relative_bias_percent'][name]:.2f}%",
            f"{two['joint_simultaneous']['mean_absolute_relative_bias_percent'][name]:.2f}%",
        ])
    return table(["Tier 2 parameter", "coverage, RTR", "coverage, joint", "mean absolute bias, RTR", "mean absolute bias, joint"], ["---", "---:", "---:", "---:", "---:"], rows)


def eta_displacement_closed_form(report):
    """The carried eta's distance to the modes of every converged simultaneous Laplace arm on the
    three closed-form fixtures of this study's current run."""
    values = [
        arm["final_eta_distance_to_modes"]
        for fixture in report["fixtures"]
        if fixture["fixture"] in CLOSED_FORM
        for arm in fixture["arms"]
        if arm["arm"].startswith("simultaneous/laplace") and arm.get("converged")
    ]
    return min(values), max(values)


def raw_smoke(root, tag):
    return json.loads((root / LADDER / f"calibration_ladder_joint_simultaneous_smoke{tag}.json").read_text())


def comparison_smoke(root, tag):
    return json.loads((root / LADDER / f"joint_simultaneous_comparison_smoke{tag}.json").read_text())


def honest_coverage(raw, tier):
    """Tier coverage with every non-success replicate counted as a miss on every parameter, which
    the arm comparison script does since issue #179; recomputed from the raw replicates for the
    comparison reports computed before it."""
    replicates = next(entry for entry in raw["tiers"] if entry["tier"] == tier)["replicates"]
    parameters = []
    for replicate in replicates:
        for entry in replicate.get("per_parameter", []):
            if entry["parameter"] not in parameters:
                parameters.append(entry["parameter"])
    passing, per_parameter = 0, {}
    for parameter in parameters:
        successes = n = 0
        for replicate in replicates:
            if replicate.get("status") != "success":
                n += 1
                continue
            for entry in replicate["per_parameter"]:
                if entry["parameter"] == parameter:
                    covered = entry.get("covered_95_empirical", entry.get("covered_95"))
                    if covered is not None:
                        n += 1
                        successes += bool(covered)
        low, high = wilson(successes, n)
        passing += low <= NOMINAL <= high
        per_parameter[parameter] = (successes, n)
    return passing, len(parameters), per_parameter


def fit_errors(raw, tier):
    replicates = next(entry for entry in raw["tiers"] if entry["tier"] == tier)["replicates"]
    failed = [replicate for replicate in replicates if replicate.get("status") != "success"]
    return len(failed), len(replicates), sorted({replicate["error"] for replicate in failed})


def sweep_table(root):
    rows = []
    for control, curvature, init in SWEEP:
        tag = f"_{control}_{curvature}_{init}"
        raw, comparison = raw_smoke(root, tag), comparison_smoke(root, tag)
        joint = ladder_tier(comparison, 2)["joint_simultaneous"]
        errors, n, _ = fit_errors(raw, 2)
        passing, total, _ = honest_coverage(raw, 2)
        rows.append([SWEEP_LABELS[control], SWEEP_LABELS[curvature], SWEEP_LABELS[init], f"{errors}/{n}", f"{joint['converged']}/{joint['replicates_requested']}", f"{joint['mean_iterations']:.1f}", f"{passing}/{total}"])
    return table(["step control", "logdet curvature", "eta init", "fit errors", "converged/20", "mean outer it.", "coverage gates passing/8"], ["---", "---", "---", "---:", "---:", "---:", "---:"], rows)


def sweep_facts(root):
    cells = {}
    for control, curvature, init in SWEEP:
        tag = f"_{control}_{curvature}_{init}"
        raw, comparison = raw_smoke(root, tag), comparison_smoke(root, tag)
        two = ladder_tier(comparison, 2)["joint_simultaneous"]
        cells[(control, curvature, init)] = {"converged": two["converged"], "wall": two["mean_wall_ms"], "iterations": two["mean_iterations"], "gates": honest_coverage(raw, 2)[0], "errors": fit_errors(raw, 2)[0], "bias": max(two["mean_absolute_relative_bias_percent"].values())}
    default_key = ("tr", "secant", "cm")
    best = max(cell["converged"] for cell in cells.values())
    best_keys = [key for key, cell in cells.items() if cell["converged"] == best]
    top_gates = max(cell["gates"] for cell in cells.values())
    gate_keys = [key for key, cell in cells.items() if cell["gates"] == top_gates]
    name = lambda key: " + ".join(SWEEP_LABELS[part] for part in key)  # noqa: E731
    default = cells[default_key]
    lines = [
        f"- The best convergence is {best}/20, reached by {len(best_keys)} of the {len(cells)} combinations (the default among them: {'yes' if default_key in best_keys else 'no'}). The best coverage-gate count is {top_gates}/8, reached by {len(gate_keys)}: {'; '.join(name(key) for key in gate_keys)}.",
        "- Fit errors of Levenberg-Marquardt: " + "; ".join(f"{name(key)} {cell['errors']}/20" for key, cell in cells.items() if key[0] == "lm") + f". Trust-region: {', '.join(str(v) for v in sorted({cell['errors'] for key, cell in cells.items() if key[0] == 'tr'}))} of 20 on every combination.",
        f"- Mean outer iterations among completed replicates: default {default['iterations']:.1f}; " + "; ".join(f"{name(key)} {cells[key]['iterations']:.1f}" for key in SWEEP if key != default_key) + ".",
        f"- Mean wall per Tier 2 replicate, trust region: default {default['wall']:.0f} ms; " + "; ".join(f"{name(key)} {cells[key]['wall']:.0f} ms" for key in SWEEP if key[0] == "tr" and key != default_key) + ".",
        f"- The worst parameter's mean absolute relative bias across the eight combinations is between {min(cell['bias'] for cell in cells.values()):.1f}% and {max(cell['bias'] for cell in cells.values()):.1f}%.",
    ]
    return "\n".join(lines)


def safeguard_table(root):
    rows = []
    for control, state in SAFEGUARD:
        tag = f"_{control}_{state}"
        comparison, raw = comparison_smoke(root, tag), raw_smoke(root, tag)
        verification = json.loads((root / LADDER / f"calibration_ladder_joint_simultaneous_smoke{tag}_verification_smoke.json").read_text())["checks"]
        coverage = [check for check in verification if check["test"].startswith("tier2_coverage_wilson_ci_contains_nominal_")]
        cl = honest_coverage(raw, 2)[2]["CL"]

        def converged(number):
            stats = ladder_tier(comparison, number)["joint_simultaneous"]
            return f"{stats['converged']}/{stats['replicates_requested']}"

        rows.append([SWEEP_LABELS[control], state, converged(0), converged(1), converged(2), f"{sum(check['passed'] for check in coverage)}/{len(coverage)} (CL: {cl[0] / cl[1]:.2f})", converged(6)])
    return table(["step control", "per-subject safeguard", "Tier 0", "Tier 1", "Tier 2 converged/20", "Tier 2 coverage gates/8", "Tier 6"], ["---", "---", "---", "---", "---:", "---:", "---"], rows)


def safeguard_facts(root):
    lines = []
    for control, state in SAFEGUARD:
        tag = f"_{control}_{state}"
        comparison, raw = comparison_smoke(root, tag), raw_smoke(root, tag)
        two, six = ladder_tier(comparison, 2)["joint_simultaneous"], ladder_tier(comparison, 6)["joint_simultaneous"]
        errors, n, _ = fit_errors(raw, 2)
        lines.append(f"- {SWEEP_LABELS[control]}, safeguard {state}: Tier 2 completes {n - errors}/{n} replicates at {two['mean_iterations']:.1f} mean outer iterations; Tier 6 converges {six['converged']}/{six['replicates_requested']} at {six['mean_iterations']:.1f} mean outer iterations.")
    verification = json.loads((root / LADDER / "calibration_ladder_joint_simultaneous_smoke_lm_enabled_verification_smoke.json").read_text())["checks"]
    check = next(entry for entry in verification if entry["test"] == "tier6_conditional_relative_bias_SIGMA_ADD")
    lines.append(f"- Levenberg-Marquardt with the safeguard enabled, Tier 6 `SIGMA_ADD`: mean absolute relative bias {check['mean_absolute_relative_bias_percent']:.1f}% against a bound of {check['bound_percent']:.0f}%, over {check['n']} replicates.")
    return "\n".join(lines)


def step_control_facts(root):
    errors, n, messages = fit_errors(raw_smoke(root, "_lm_secant_cm"), 2)
    tr_errors, tr_n, _ = fit_errors(raw_smoke(root, "_tr_secant_cm"), 2)
    return (
        f"Measured at smoke scale on Tier 2: Levenberg-Marquardt fails {errors} of {n} replicates outright"
        + (" (" + "; ".join(f"`{message}`" for message in messages) + ")" if messages else "")
        + f"; the trust region completes {tr_n - tr_errors} of {tr_n}."
    )


def overlap_facts(comparison):
    two = ladder_tier(comparison, 2)["paired_replicates"]
    rtr_failed = {row["replicate"] for row in two if not row["rtr_converged"]}
    joint_failed = {row["replicate"] for row in two if not row["joint_converged"]}
    both = sorted(rtr_failed & joint_failed)
    return (
        f"Measured at full scale on Tier 2: RTR fails on {len(rtr_failed)} of {len(two)} replicates, the joint arm on {len(joint_failed)}, and {len(both)} replicates ({', '.join(str(r) for r in both)}) fail under both. "
        f"{len(joint_failed - rtr_failed)} of the joint arm's {len(joint_failed)} failures converge under RTR, and {len(rtr_failed - joint_failed)} of RTR's {len(rtr_failed)} converge under the joint arm."
    )


def header_ladder(comparison):
    two, others = ladder_tier(comparison, 2), [ladder_tier(comparison, n) for n in (0, 1, 6)]
    rtr, joint = two["rtr"], two["joint_simultaneous"]
    n_others = "/".join(str(tier["joint_simultaneous"]["replicates_requested"]) for tier in others)
    same = all(pair_facts(tier)["same_coverage"] for tier in others)
    bias = max(pair_facts(tier)["bias"] for tier in others)
    cl, cl_joint = rtr["coverage_95"]["CL"], joint["coverage_95"]["CL"]
    return (
        "- **On the calibration ladder (September 2026, not re-run here; §6) the method matches RTR's coverage on "
        "three of four tiers and has a real, non-noise gap on the fourth.** "
        f"On Tiers 0, 1 and 6 (n = {n_others}) the 95% coverage counts are {'identical to' if same else '**not** identical to'} RTR's on every parameter and the mean absolute relative bias differs by at most {bias:.4f} percentage points. "
        f"**Tier 2 does not confirm convergence on {joint['replicates_requested'] - joint['converged']}/{joint['replicates_requested']} replicates "
        f"({100 * joint['converged'] / joint['replicates_requested']:.1f}% converged against RTR's {100 * rtr['converged'] / rtr['replicates_requested']:.1f}%), at {joint['mean_iterations']:.1f} mean outer iterations against RTR's {rtr['mean_iterations']:.1f}, "
        f"and coverage is lower across every parameter** (`CL` {cl_joint['successes']}/{cl_joint['n']} against RTR's {cl['successes']}/{cl['n']}). "
        "The ladder's wall-time ratios are against September's RTR, which has since become several times faster on the `generic_ode` tier (§3b)."
    )


def ladder_blocks(root):
    reports = root / LADDER
    load = lambda name: json.loads((reports / name).read_text())  # noqa: E731
    smoke, full = load(LADDER_SMOKE), load(LADDER_FULL)
    spike = json.loads((root / LAYER / "reports" / "joint_simultaneous_step_spike.json").read_text())
    low, high = eta_displacement_closed_form(spike)
    return {
        "ladder-header": header_ladder(full),
        "ladder-smoke": ladder_table(smoke),
        "ladder-smoke-facts": ladder_facts(root, smoke, {"joint": "calibration_ladder_joint_simultaneous_smoke_verification_smoke.json", "rtr": "calibration_ladder_verification_smoke.json"}, "smoke")
        + f"\n- The converged simultaneous Laplace arms on this study's closed-form fixtures carry eta {sci(low)} to {sci(high)} from the modes (current run of §§1-5).",
        "ladder-full": ladder_table(full),
        "ladder-full-facts": ladder_facts(root, full, {"joint": "calibration_ladder_joint_simultaneous_full_verification_full.json", "rtr": "calibration_ladder_verification_full.json"}, "full"),
        "ladder-full-tier2": tier2_parameters(full),
        "ladder-step-control": step_control_facts(root),
        "ladder-overlap": overlap_facts(full),
        "sweep": sweep_table(root),
        "sweep-facts": sweep_facts(root),
        "safeguard": safeguard_table(root),
        "safeguard-facts": safeguard_facts(root),
    }


# Sections 9 to 11 (issue #174): the Tier 2 diagnostics the heavy tests of
# `crates/mantra-fit/src/joint_simultaneous.rs` write when MANTRA_JOINT_STEP_REPORT_DIR is set
# (`just joint-step-diagnostics`). Each block states what its report holds and asserts the
# conclusion the prose draws from it, so a rerun that contradicts the page stops the renderer.
DIAGNOSTIC_ROLES = {"joint_only_failure": "joint-only failure", "rtr_shared_failure": "RTR-shared failure", "known_converged_control": "known-converged control"}
RUNAWAY_FACTOR = 10.0


def diagnostic_report(root, name):
    path = root / LAYER / "reports" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `just joint-step-diagnostics` (heavy: writes the Tier 2 diagnostics of sections 9 to 11)")
    return json.loads(path.read_text())


def diagnostic_header(report, name):
    return (
        f"Computed at {evidence_provenance.describe(report)} from {report['replicates_simulated']} simulated replicates "
        f"(seed {report['seed']}), at most {report['max_iterations']} outer iterations per fit: "
        f"[`reports/{name}.json`](reports/{name}.json)."
    )


def diagnostic_outcome(run, max_iterations):
    """What the fit reported, from its own last rejection and length."""
    if "error" in run:
        return "error"
    if run["converged"]:
        return "converged"
    if run["last_rejection"] == "trust-region-collapsed":
        return "not converged, trust region collapsed"
    if run["outer_iterations"] >= max_iterations:
        return "not converged, iteration cap"
    return "not converged"


def schur_block(root):
    name = "schur_metric_tier2"
    report = diagnostic_report(root, name)
    rows, differences, newly_converged = [], [], []
    for row in report["rows"]:
        block, schur = row["block_jacobi"], row["schur_corrected"]
        if "error" in block or "error" in schur:
            raise SystemExit(f"{name}.json: replicate {row['replicate']} ended in an error; section 9 states none")
        slow = row["replicate"] in report["known_slow"]
        difference = ""
        if block["converged"] and schur["converged"]:
            differences.append(abs(block["merit_value"] - schur["merit_value"]))
            difference = sci(differences[-1])
        if slow and schur["converged"] and not block["converged"]:
            newly_converged.append(row["replicate"])
        rows.append([
            row["replicate"],
            "known slow" if slow else "known converged",
            f"{block['outer_iterations']} ({str(block['converged']).lower()})",
            f"{schur['outer_iterations']} ({str(schur['converged']).lower()})",
            difference,
        ])
    if newly_converged or any(difference >= 1e-4 for difference in differences):
        raise SystemExit(f"{name}.json: SchurCorrected newly converges replicates {newly_converged} or moves a fixed point; section 9's conclusion needs rewriting")
    more = sum(row["schur_corrected"]["outer_iterations"] > row["block_jacobi"]["outer_iterations"] for row in report["rows"])
    fewer = sum(row["schur_corrected"]["outer_iterations"] < row["block_jacobi"]["outer_iterations"] for row in report["rows"])
    total = len(report["rows"])
    return "\n".join([
        diagnostic_header(report, name),
        "",
        table(
            ["replicate", "set", "block_jacobi: outer it. (converged)", "schur_corrected: outer it. (converged)", "merit difference where both converge"],
            ["---:", "---", "---:", "---:", "---:"],
            rows,
        ),
        "",
        f"`SchurCorrected` needed more outer iterations than `BlockJacobi` on {more} of {total} replicates and fewer on {fewer}; "
        f"none of the known-slow replicates ({', '.join(str(r) for r in report['known_slow'])}) newly converges. "
        + (f"Where both converge the merit values differ by at most {sci(max(differences))}." if differences else "No replicate converges under both."),
    ])


def eta_growth(run):
    """The largest one-step growth of the carried eta's gradient, and where it happened."""
    gradients, iterations = run["eta_gradient_norms"], run["iterations"]
    best = None
    for i in range(1, min(len(gradients), len(iterations))):
        if gradients[i - 1] and gradients[i] is not None and gradients[i - 1] > 0:
            ratio = gradients[i] / gradients[i - 1]
            if best is None or ratio > best[0]:
                best = (ratio, i)
    return best


def runaway_block(root):
    name = "eta_runaway_traces"
    report = diagnostic_report(root, name)
    cap = report["max_iterations"]
    rows, peaks = [], {role: [] for role in DIAGNOSTIC_ROLES}
    collapsed, now_converge = [], []
    for row in report["rows"]:
        run = row["run"]
        if "error" in run:
            raise SystemExit(f"{name}.json: replicate {row['replicate']} ended in an error; section 10 states none")
        if row["role"] == "joint_only_failure" and run["converged"]:
            # chosen as a joint-only failure when the set was found; the step now converges
            now_converge.append(row["replicate"])
        else:
            peaks[row["role"]].append(run["max_eta_gradient_norm"])
        if row["role"] == "joint_only_failure" and run["last_rejection"] == "trust-region-collapsed":
            collapsed.append(row["replicate"])
        growth = eta_growth(run)
        if growth is None:
            at = factor = objective = accepted = ""
        else:
            ratio, i = growth
            before, after = run["iterations"][i - 1], run["iterations"][i]
            factor, at = sci(ratio), after["iteration"]
            objective = f"{before['objective']:.2f} to {after['objective']:.2f}"
            accepted = "accepted" if after.get("rejection_reason") is None else after["rejection_reason"]
        rows.append([
            row["replicate"], DIAGNOSTIC_ROLES[row["role"]], run["outer_iterations"], diagnostic_outcome(run, cap),
            sci(run["max_eta_gradient_norm"]), factor, at, objective, accepted,
        ])
    failures, controls = peaks["joint_only_failure"], peaks["known_converged_control"]
    if not failures or not controls or min(failures) < RUNAWAY_FACTOR * max(controls):
        raise SystemExit(f"{name}.json: a joint-only failure does not carry an eta gradient {RUNAWAY_FACTOR:g} times the controls'; section 10's mechanism needs rewriting")
    return "\n".join([
        diagnostic_header(report, name),
        "",
        table(
            ["replicate", "set", "outer it.", "outcome", "largest eta gradient", "largest one-step growth of it", "at iteration", "objective over that step", "that step"],
            ["---:", "---", "---:", "---", "---:", "---:", "---:", "---", "---"],
            rows,
        ),
        "",
        f"The largest eta gradient is between {sci(min(failures))} and {sci(max(failures))} on the joint-only failures and between "
        f"{sci(min(controls))} and {sci(max(controls))} on the known-converged controls. "
        f"Of the {len(failures)} joint-only failures that still fail, {len(collapsed)} end with the trust region collapsed."
        + (
            f" The set was found when {len(failures) + len(now_converge)} replicates failed; "
            f"replicate{'s' if len(now_converge) > 1 else ''} {', '.join(map(str, now_converge))} now converge"
            f"{'' if len(now_converge) > 1 else 's'} (their eta gradient peaks at "
            f"{sci(max(r['run']['max_eta_gradient_norm'] for r in report['rows'] if r['replicate'] in now_converge))} and is excluded from the range above)."
            if now_converge else ""
        ),
    ])


def safeguard_rows(root):
    """Each replicate with and without the safeguard, from the reports of sections 10 and 11."""
    traces = diagnostic_report(root, "eta_runaway_traces")
    replicate_0 = diagnostic_report(root, "per_subject_safeguard_replicate_0")
    tier2 = diagnostic_report(root, "per_subject_safeguard_tier2")
    disabled = {row["replicate"]: row["run"] for row in traces["rows"]}
    enabled = {}
    for row in tier2["rows"]:
        if row["safeguard"] == "disabled":
            disabled[row["replicate"]] = row["run"]
        else:
            enabled[row["replicate"]] = row["run"]
    disabled[0], enabled[0] = replicate_0["disabled"], replicate_0["enabled"]
    roles = {row["replicate"]: row["role"] for row in traces["rows"]}
    return traces, replicate_0, tier2, roles, disabled, enabled


def safeguard_replicates_block(root):
    traces, replicate_0, tier2, roles, disabled, enabled = safeguard_rows(root)
    ceiling, cap = tier2["eta_gradient_ceiling"], tier2["max_iterations"]
    rows = []
    for replicate in (0, 6, 23, 40, 90, 101, 5, 10):
        off, on = disabled[replicate], enabled[replicate]
        if "error" in off or "error" in on:
            raise SystemExit(f"replicate {replicate} ended in an error; section 11 states none")
        if on["max_eta_gradient_norm"] > ceiling + 1e-6:
            raise SystemExit(f"replicate {replicate}: the safeguard did not hold the eta gradient under its ceiling {ceiling:g}")
        rows.append([
            replicate, DIAGNOSTIC_ROLES[roles[replicate]],
            sci(off["max_eta_gradient_norm"]), diagnostic_outcome(off, cap),
            sci(on["max_eta_gradient_norm"]), diagnostic_outcome(on, cap),
        ])
    for replicate in (5, 10):
        off, on = disabled[replicate], enabled[replicate]
        if not (off["converged"] and on["converged"]) or abs(off["merit_value"] - on["merit_value"]) >= 1e-4:
            raise SystemExit(f"replicate {replicate}: the safeguard moves a converging control's fixed point; section 11 needs rewriting")
    # A replicate that converges without the safeguard is no longer a failure to recover (its fixed
    # point must still not move); one that converges only with it would contradict the section.
    for replicate in (0, 6, 23, 40, 90):
        off, on = disabled[replicate], enabled[replicate]
        if on["converged"] and not off["converged"]:
            raise SystemExit(f"replicate {replicate} converges only under the safeguard; section 11's title and prose need rewriting")
        if on["converged"] and abs(off["merit_value"] - on["merit_value"]) >= 1e-4:
            raise SystemExit(f"replicate {replicate}: the safeguard moves a converging run's fixed point; section 11 needs rewriting")
    listed = (0, 6, 23, 40, 90)
    failures = tuple(r for r in listed if not disabled[r]["converged"])
    recovered = tuple(r for r in listed if disabled[r]["converged"])
    bounded = max(enabled[r]["max_eta_gradient_norm"] for r in listed)
    unbounded = max(disabled[r]["max_eta_gradient_norm"] for r in failures)
    collapsed = [r for r in failures if enabled[r]["last_rejection"] == "trust-region-collapsed"]
    capped = [r for r in failures if enabled[r]["last_rejection"] != "trust-region-collapsed" and enabled[r]["outer_iterations"] >= cap]
    drift = max(abs(disabled[r]["merit_value"] - enabled[r]["merit_value"]) for r in (5, 10))
    revisions = ", ".join(
        f"[`reports/{n}.json`](reports/{n}.json) at {evidence_provenance.describe(r)}"
        for n, r in (("per_subject_safeguard_replicate_0", replicate_0), ("per_subject_safeguard_tier2", tier2), ("eta_runaway_traces", traces))
    )
    return "\n".join([
        f"Computed from {tier2['replicates_simulated']} simulated replicates (seed {tier2['seed']}), at most {cap} outer iterations per fit, in {revisions}; "
        "the columns without the safeguard are the section 10 runs.",
        "",
        table(
            ["replicate", "set", "disabled: largest eta gradient", "disabled: outcome", "enabled: largest eta gradient", "enabled: outcome"],
            ["---:", "---", "---:", "---", "---:", "---"],
            rows,
        ),
        "",
        f"With the safeguard no fit's eta gradient exceeds {sci(bounded)} (the ceiling is {ceiling:g}); without it the joint-only failures reach {sci(unbounded)}. "
        f"Of the {len(failures)} joint-only failures that still fail without the safeguard, {len(collapsed)} end with the trust region collapsed "
        f"under it ({', '.join(str(r) for r in collapsed) or 'none'}) and {len(capped)} at the iteration cap ({', '.join(str(r) for r in capped) or 'none'}); none converges. "
        + (f"Replicate{'s' if len(recovered) > 1 else ''} {', '.join(str(r) for r in recovered)} of the set converge{'' if len(recovered) > 1 else 's'} without it and with it, at the same merit value. " if recovered else "")
        +
        f"The two converging controls reach merit values that differ by at most {sci(drift)} with and without the safeguard.",
    ])


def diagnostics_blocks(root):
    return {"schur-metric": schur_block(root), "runaway": runaway_block(root), "safeguard-replicates": safeguard_replicates_block(root)}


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
    if (root / LADDER / LADDER_FULL).exists():
        out.update(ladder_blocks(root))
    out.update(diagnostics_blocks(root))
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
    path.write_bytes(text.encode())
    print(f"rendered {path}")


if __name__ == "__main__":
    main()
