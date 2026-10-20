#!/usr/bin/env python3
"""`render_joint_simultaneous_step.py` (issue #279): the cells that were once read by hand."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_joint_simultaneous_step as render  # noqa: E402

ARMS = (render.RTR, render.MASKED, *render.LAPLACE_ARMS, render.JOINT_MAP)
FIXTURES = (*render.CLOSED_FORM, *render.NONLINEAR)
# Issue #282's arms, which a run from before it does not have.
NON_CENTERED = tuple(f"{name}/{render.NON_CENTERED}" for name, _ in render.FROM_MODES)
GRADIENT_TEST = tuple(f"{name}{state}/{render.GRADIENT_TEST_ONLY}" for state in ("", f"/{render.NON_CENTERED}") for name, _ in render.FROM_MODES[1:])


def arm(name, converged=True, iterations=7, objective=-1.25, gradients=(4.0, 0.5, 3e-6), last_rejection=None):
    trace = [{"iteration": i, "objective": objective, "gradient_norm": g, "step": 0.1, "rejected": False, "rejection_reason": None, "trust_region_radius": 1.0} for i, g in enumerate(gradients)]
    trace[-1]["rejection_reason"] = last_rejection
    trace[-1]["rejected"] = last_rejection is not None
    out = {
        "arm": name,
        "converged": converged,
        "outer_iterations": iterations,
        "wall_ms": 12.0,
        "marginal_objective": objective,
        "marginal_objective_gap_to_rtr": None if name == render.RTR else 2.5e-7,
        "fixed_effect_max_relative_distance_to_rtr": None if name == render.RTR else 0.001,
        "parameters": {"CL": 2.0, "V": 10.0},
        "omega": [[0.04, 0.0], [0.0, 0.09]],
        "omega_correlation_min_eigenvalue": 1.0,
        "boundary_diagnostics": [],
        "stationarity": {"marginal_gradient_norm": 1e-5, "hessian_min_eigenvalue": 2.0, "hessian_max_eigenvalue": 50.0, "failed_subjects": 0},
        "trace": trace,
    }
    if name.startswith("simultaneous"):
        out |= {"trial_evaluations": iterations + 1, "mode_searches": 3, "final_damping": 0.5, "omega_diagonal_ratio_to_rtr": [1.0, 0.999], "final_eta_distance_to_modes": 4e-4, "merit_value": objective, "final_eta_gradient_norm": 0.25, "eta_gradient_norms": [0.5] * len(gradients)}
    return out


def report(overrides=None, cap=200, issue_282=False):
    """A run of the study; with `issue_282`, one that has that issue's arms as well."""
    overrides = overrides or {}
    fixtures = []
    for name in FIXTURES:
        labels = ARMS + ((NON_CENTERED + (GRADIENT_TEST if name == "tier4_moderate" else ())) if issue_282 else ())
        arms = [overrides.get((name, label)) or arm(label) for label in labels]
        coupling = None
        if name == "issue21_six_subject_iv":
            point = {"off_diagonal_to_block_diagonal_frobenius_ratio": 0.8, "newton_direction_cosine_full_vs_block_diagonal": 0.9, "gradient_norm": 1.0}
            coupling = {"at_start": point, "at_rtr_optimum": point}
        fixtures.append({"fixture": name, "description": "", "subjects": 4, "coupling": coupling, "arms": arms})
    return {"spike": "joint_simultaneous_step_spike", "issue": 21, "max_iterations": cap, "logical_cores": 4, "total_wall_ms": 1500.0, "head": "a" * 40, "working_tree_dirty": False, "fixtures": fixtures}


def reaudit():
    point = {"marginal_gradient_norm": 1.0, "failed_subjects": 0, "converged_solver": {"hessian_min_eigenvalue": 1e-7, "hessian_max_eigenvalue": 1e3}, "mode_tolerance_sensitivity": [{"hessian_min_eigenvalue": 1e-7}, {"hessian_min_eigenvalue": 1e-7}]}
    return {"head": "b" * 40, "working_tree_dirty": False, "arms": [{"arm": render.RTR, "omega_correlation_min_eigenvalue": 1e-9, "rebuilt_point": point}]}


def cells(table_text, row_starts_with):
    row = next(line for line in table_text.splitlines() if line.startswith(row_starts_with))
    return [cell.strip() for cell in row.strip("|").split("|")]


def layer(root, current, readme=None):
    directory = Path(root) / render.LAYER
    (directory / "reports").mkdir(parents=True)
    write = lambda name, value: (directory / "reports" / name).write_bytes(json.dumps(value).encode())  # noqa: E731
    write("joint_simultaneous_step_spike.json", current)
    write("joint_simultaneous_step_spike_b264b1da.json", report())
    write(render.BEFORE_282, report())
    write("stationarity_reaudit.json", reaudit())
    write("stationarity_reaudit_68ed316c.json", reaudit())
    (directory / "reports" / "stationarity_reaudit_68ed316c.md").write_bytes("| arm |\n|---|\n| `rtr` |\n".encode())
    # The Tier 2 diagnostics sections render from the committed heavy-run reports: copy them, they are only read.
    committed = Path(__file__).resolve().parents[2] / render.LAYER / "reports"
    for name in ("schur_metric_tier2", "eta_runaway_traces", "per_subject_safeguard_replicate_0", "per_subject_safeguard_tier2"):
        shutil.copy(committed / f"{name}.json", directory / "reports" / f"{name}.json")
    names = render.blocks(Path(root))
    text = readme or "# Study\n\nProse.\n\n" + "".join(f"<!-- generated:{name}:begin -->\nstale\n<!-- generated:{name}:end -->\n\nProse between.\n\n" for name in names)
    (directory / "README.md").write_bytes(text.encode())
    return directory / "README.md"


class RenderTests(unittest.TestCase):
    def test_g_is_the_gradient_norm_where_the_arm_stopped(self):
        # The column was once read off traces by eye; an arm's first entry is its start, not its end.
        row = cells(render.result_rows(report(), render.CLOSED_FORM), "| issue21_six_subject_iv | `rtr` ")
        self.assertEqual(row[-1], "3.0e-6")

    def test_convergence_is_what_the_arm_reported_not_its_iteration_count(self):
        at_cap_converged = arm(render.MODES, converged=True, iterations=200)
        early_not_converged = arm(render.SECANT, converged=False, iterations=31)
        collapsed = arm(render.SECANT_TR, converged=False, iterations=60, last_rejection="trust-region-collapsed")
        at_cap = arm(render.ZERO, converged=False, iterations=200)
        failed = {"arm": render.JOINT_MAP, "converged": False, "error": "numerical failure: subject | 14"}
        overrides = {("tier4_moderate", a["arm"]): a for a in (at_cap_converged, early_not_converged, collapsed, at_cap, failed)}
        text = render.result_rows(report(overrides), render.NONLINEAR)
        tier4 = text.split("| near_singular_omega")[0]
        status = {label: cells(tier4, f"|  | `{label}` ")[2] for label in (render.MODES, render.SECANT, render.SECANT_TR, render.ZERO, render.JOINT_MAP)}
        self.assertEqual(status, {render.MODES: "yes", render.SECANT: "no", render.SECANT_TR: "no (trust region collapsed)", render.ZERO: "no (iteration cap)", render.JOINT_MAP: "error"})
        # An error message with a pipe in it must not add a column.
        self.assertEqual({line.count(" | ") for line in tier4.splitlines()[2:] if "\\|" not in line}, {10})
        self.assertEqual(len(cells(tier4.replace("\\|", "/"), f"|  | `{render.JOINT_MAP}` ")), 11)

    def test_an_arm_counts_as_unchanged_only_if_nothing_it_reports_moved(self):
        moved = arm(render.MODES)
        moved["omega"] = [[0.04, 0.0], [0.0, 0.09 * (1 + 1e-9)]]
        slower = arm(render.SECANT, iterations=9)
        now = report({("tier1_well_conditioned", render.MODES): moved, ("tier1_well_conditioned", render.SECANT): slower})
        text = render.drift(report(), now)
        total = len(FIXTURES) * len(ARMS)
        self.assertIn(f"every estimate: {total - 2} of {total}.", text)
        self.assertIn("of September's: 1 more.", text)
        self.assertIn("or by more than that: 1.", text)

    def test_an_arm_of_one_run_only_is_not_counted_as_drift(self):
        # The current run has arms September's did not; they are neither changed nor unchanged.
        text = render.drift(report(), report(issue_282=True))
        total = len(FIXTURES) * len(ARMS)
        self.assertIn(f"every estimate: {total} of {total}.", text)
        self.assertNotIn(render.NON_CENTERED, text)

    def test_the_states_table_sets_the_earlier_run_beside_both_states_of_this_one(self):
        # Three different runs of one arm; each column must come from its own.
        centered = arm(render.SECANT_TR, converged=False, iterations=200)
        moving = arm(f"{render.SECANT_TR}/{render.NON_CENTERED}", iterations=48)
        was = arm(render.SECANT_TR, converged=False, iterations=199)
        now = report({("tier4_moderate", centered["arm"]): centered, ("tier4_moderate", moving["arm"]): moving}, issue_282=True)
        before = report({("tier4_moderate", was["arm"]): was})
        text = render.coordinates(before, now)
        row = cells(text.split("| tier4_moderate")[1].split("| mixed_domain_chart")[0], "|  | secant, trust region ")
        self.assertEqual((row[2], row[3]), ("no", "199"))
        self.assertEqual((row[5], row[6]), ("no (iteration cap)", "200"))
        self.assertEqual((row[10], row[11]), ("yes", "48"))
        self.assertEqual((row[8], row[9]), ("3.0e-6", "2.5e-1"))  # where it stopped, and in eta

    def test_a_path_is_the_same_only_if_every_shared_iteration_is(self):
        simultaneous = [label for label in ARMS if label not in (render.RTR, render.MASKED)]
        compared = len(FIXTURES) * len(ARMS)
        self.assertIn(f"{compared} of {compared}.", render.coordinates(report(), report(issue_282=True)))
        # One step of one arm differs in its last digit; a longer or shorter run does not count.
        stepped = arm(simultaneous[0])
        stepped["trace"][1]["step"] = 0.1 * (1 + 1e-15)
        longer = arm(simultaneous[1], iterations=9, gradients=(4.0, 0.5, 3e-6, 1e-6))
        now = report({("tier1_well_conditioned", stepped["arm"]): stepped, ("tier1_well_conditioned", longer["arm"]): longer}, issue_282=True)
        self.assertIn(f"{compared - 1} of {compared}.", render.coordinates(report(), now))

    def test_the_gradient_test_table_reads_the_arms_that_can_end_only_on_the_gradient(self):
        stalled = arm(f"{render.SECANT_TR}/{render.GRADIENT_TEST_ONLY}", converged=False, iterations=200)
        text = render.gradient_test(report({("tier4_moderate", stalled["arm"]): stalled}, issue_282=True))
        rows = [cells(text, start) for start in ("| centered | exact curvature, LM ", "|  | secant, trust region ", "| non-centered | exact curvature, LM ")]
        self.assertEqual([row[2] for row in rows], ["yes", "no (iteration cap)", "yes"])
        self.assertEqual(len(text.splitlines()), 2 + 6)

    def test_check_passes_on_a_rendered_page_and_fails_on_an_edited_cell(self):
        with tempfile.TemporaryDirectory() as root:
            readme = layer(root, report(issue_282=True))
            _, text = render.render(Path(root))
            self.assertNotEqual(readme.read_text(), text)  # the stale page does not pass
            readme.write_bytes(text.encode())
            self.assertEqual(render.render(Path(root))[1], text)  # rendering is idempotent
            self.assertIn("Prose between.", text)  # and leaves the hand-written parts alone
            edited = text.replace("| 7 | -1.25000 |", "| 6 | -1.25000 |", 1)
            self.assertNotEqual(edited, text)
            readme.write_bytes(edited.encode())
            self.assertNotEqual(render.render(Path(root))[1], edited)

    def test_a_replicate_with_no_estimate_is_a_miss_on_every_parameter(self):
        # Issue #179: a fit_error has no per-parameter block and still counts in the denominator.
        covered = {"status": "success", "per_parameter": [{"parameter": "CL", "covered_95_empirical": True}, {"parameter": "V", "covered_95_empirical": False}]}
        failed = {"status": "fit_error", "error": "numerical failure"}
        raw = {"tiers": [{"tier": 2, "replicates": [covered] * 18 + [failed] * 2}]}
        passing, parameters, per_parameter = render.honest_coverage(raw, 2)
        self.assertEqual((parameters, per_parameter["CL"], per_parameter["V"]), (2, (18, 20), (0, 20)))
        self.assertEqual(passing, 1)  # 18/20 contains the nominal 0.95; 0/20 does not
        self.assertEqual(render.fit_errors(raw, 2), (2, 20, ["numerical failure"]))

    def test_the_wilson_interval_is_the_ladders(self):
        low, high = render.wilson(17, 20)
        self.assertAlmostEqual(low, 0.6396, places=3)
        self.assertAlmostEqual(high, 0.9476, places=3)

    def test_pair_facts_read_only_replicates_both_arms_converged_on(self):
        arms = {"mean_absolute_relative_bias_percent": {"CL": 4.0}, "coverage_95": {"CL": {"successes": 10, "n": 12}}}
        tier = {
            "rtr": arms,
            "joint_simultaneous": {"mean_absolute_relative_bias_percent": {"CL": 4.5}, "coverage_95": {"CL": {"successes": 10, "n": 12}}},
            "paired_replicates": [
                {"rtr_converged": True, "joint_converged": True, "objective_gap_joint_minus_rtr": -1e-6, "estimate_diffs": {"CL": 1e-3}},
                {"rtr_converged": True, "joint_converged": False, "objective_gap_joint_minus_rtr": 20.0, "estimate_diffs": {"CL": 5.0}},
            ],
        }
        facts = render.pair_facts(tier)
        self.assertEqual((facts["n"], facts["gap_high"], facts["difference"], facts["same_coverage"]), (1, 1e-6, 1e-3, True))
        self.assertAlmostEqual(facts["bias"], 0.5)

    def test_a_page_missing_a_block_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            layer(root, report(issue_282=True), readme="# Study\n\nNo markers.\n")
            with self.assertRaises(SystemExit):
                render.render(Path(root))


if __name__ == "__main__":
    unittest.main()
