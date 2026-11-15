#!/usr/bin/env python3
"""Render the population screening campaign's tables (issue #50) into its README.

Full tier: the generated blocks of the hand-written `validation/population_screening/README.md`.
Smoke tier: `README.smoke.md`, the same blocks under the smoke notice. `--check` writes nothing
and fails when the page differs from what the report renders.

    python3 validation/scripts/render_population_screening.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Population screening campaign (issue #50)"
FULL_RECIPE = "population-screening-full"
POLICY_LABELS = {
    "objective_only/1": "objective only",
    "condition_eigenvalue_only/1": "rank only",
}


def label_policies(study):
    """Each geometric version's label, the report's main one (the highest listed) marked."""
    versions = [p for p in study["protocol"]["policies"] if p.startswith("population_screening_policy/")]
    main = max(versions, key=lambda p: int(p.rsplit("/", 1)[1])) if versions else None
    for name in versions:
        POLICY_LABELS[name] = f"geometric v{name.rsplit('/', 1)[1]}" + (" (main)" if name == main else "")


def policies(study):
    """The policies the report ran, in the protocol's order, with their labels."""
    return {name: POLICY_LABELS.get(name, name) for name in study["protocol"]["policies"]}


def pct(rate):
    return f"{100 * rate['rate']:.0f}% ({rate['count']}/{rate['denominator']}, ±{100 * rate['half_width']:.0f})"


def number(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}g}"


def info(cell):
    return f"{cell['information']['subjects']} x {cell['information']['samples']}"


def with_se(value, se, digits=3):
    """A mean with its Monte Carlo standard error (fourth amendment), or the mean alone."""
    if value is None:
        return "—"
    return number(value, digits) if se is None else f"{number(value, digits)} ± {number(se, 2)}"


def mean_se(entry, digits=3):
    return with_se(entry.get("mean"), entry.get("se"), digits) if entry else "—"


NOT_RECORDED = ("Not recorded: this report was made before the fourth amendment added it; "
                "the next full run carries it.")


def recorded(study, key):
    return all(key in cell for scenario in study["scenarios"] for cell in scenario["cells"])


def rates_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            for policy, label in policies(study).items():
                p = cell["policies"][policy]
                rows.append([
                    scenario["id"], info(cell), label,
                    pct(p["preferred"]), pct(p["plausible_alternatives"]), pct(p["geometrically_indeterminate"]),
                    pct(p["recovery"]), pct(p["false_certainty"]),
                    with_se(p.get("mean_leader_margin"), p.get("mean_leader_margin_se")),
                    with_se(p.get("mean_leader_separation"), p.get("mean_leader_separation_se")),
                ])
    return table(
        ["Scenario", "Subjects x samples", "Policy", "Preferred", "Plausible alternatives", "Indeterminate",
         "Recovery", "False certainty", "Mean leader margin", "Mean leader separation"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def counts_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            counts = cell["counts"]
            failures = ", ".join(f"{k} {v}" for k, v in cell["failures_by_class"].items()) or "—"
            rows.append([
                scenario["id"], info(cell),
                str(counts["planned"]), str(counts["generated"]), str(counts["evaluable"]), str(counts["failed"]),
                pct(cell["truth_fitted"]), pct(cell["truth_converged"]), pct(cell["truth_uncertainty_qualified"]),
                number(cell["mean_stability_transitions"], 2), failures,
            ])
    return table(
        ["Scenario", "Subjects x samples", "Planned", "Generated", "Evaluable", "Failed", "Truth fitted",
         "Truth converged", "Truth uncertainty qualified", "Mean arms moving", "Failures by class"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


ARM_KINDS = ("multistart", "subject_fold", "residual_stratum", "leave_one_proposal_out", "time_window_thinning")


def arms_block(study):
    """The stability arms that moved each geometric version's decision, by the arm's declared kind,
    the subject-fold arms whose training refits did not converge, and the arms reported and not
    counted, by reason (absent in a report made before the study counted them; a report made
    before the third amendment counted a fold arm with an unconverged refit instead)."""
    rows = []
    versions = [p for p in study["protocol"]["policies"] if p.startswith("population_screening_policy/")]
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            fold_arms = cell.get("fold_arms")
            unconverged = cell.get("fold_arms_with_unconverged_refit")
            for policy in versions:
                p = cell["policies"][policy]
                by_kind = p.get("transitions_by_arm_kind")
                not_counted = p.get("arms_not_counted")
                rows.append([
                    scenario["id"], info(cell), POLICY_LABELS.get(policy, policy),
                    "—" if fold_arms is None else str(fold_arms),
                    "—" if unconverged is None else str(unconverged),
                    *(["—"] * len(ARM_KINDS) if by_kind is None else [str(by_kind.get(k, 0)) for k in ARM_KINDS]),
                    *(["—", "—"] if not_counted is None else
                      [str(sum(not_counted.get(reason, {}).values())) for reason in ("unconverged_refit", "leader_absent")]),
                ])
    return table(
        ["Scenario", "Subjects x samples", "Policy", "Fold arms", "Fold arms with an unconverged refit",
         *[f"Moved: {k.replace('_', ' ')}" for k in ARM_KINDS],
         "Reported, not counted: unconverged refit", "Reported, not counted: leader absent"],
        ["---", "---", "---"] + ["---:"] * (2 + len(ARM_KINDS) + 2),
        rows,
    )


def ladder_block(layer, mode):
    """The fit-budget ladder (`screening_budget_ladder.py`): what every extension candidate's fit says
    at its stop, per budget, where the truth is the nested subset."""
    path = layer / "reports" / "budget_ladder.json"
    if mode != "full" or not path.exists():
        return "The fit-budget ladder is on-demand evidence (`just population-screening-budget-ladder`); no report is checked in."
    ladder = json.loads(path.read_text())
    rows = []
    for scenario in ladder["scenarios"]:
        for cell in scenario["cells"]:
            for ext in cell["extensions"]:
                s = ext["summary"]
                medians = "; ".join(f"{k} {v:.3g}" for k, v in s["added_parameter_medians"].items()) or "—"
                stops = ", ".join(f"{k} {v}" for k, v in s.get("unconverged_stops", {}).items()) or "—"
                rows.append([
                    scenario["id"], ", ".join(f"{a} {m}" for a, m in ext["mechanisms"].items()), str(cell["budget"]),
                    f"{s['meets_gate']}/{s['replicates']}", f"{s['converged']}/{s['replicates']}",
                    f"{s['stopped_at_noise_floor']}/{s['replicates']}", stops, f"{s['rank_deficient']}/{s['replicates']}",
                    f"{s['uncertainty_qualified']}/{s['replicates']}",
                    number(s["mean_iterations"], 3), number(s["max_fitted_gradient_norm"], 2),
                    ", ".join(s["null_coordinates"]) or "—", medians,
                ])
    head = (ladder.get("head") or "")[:8]
    intro = (f"Ladder at {ladder['information']['subjects']} x {ladder['information']['samples']}, "
             f"{ladder['replicates']} replicates per scenario, budgets {', '.join(str(b) for b in ladder['budgets'])} "
             f"(the campaign's budget is {ladder['campaign_budget']}; report revision {head}). "
             "The truth candidate's own fit is byte-identical across budgets in every scenario: "
             + ("yes" if all(s["truth_fit_identical_across_budgets"] for s in ladder["scenarios"]) else "**no**") + ".\n\n")
    return intro + table(
        ["Scenario", "Extension", "Budget", "Meets the converged gate", "Converged", "At the noise floor",
         "Unconverged stops", "Rank deficient at the stop", "Uncertainty qualified", "Mean iterations",
         "Max gradient norm at the stop", "Null coordinates", "Median of the added parameters"],
        ["---", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---", "---"],
        rows,
    )


def design_check_block(layer):
    """The design checks behind the declared equivalence classes (fifth amendment), from
    `reports/design_check.json` where it exists."""
    path = layer / "reports" / "design_check.json"
    if not path.exists():
        return "The design-check report (`just population-screening-design-check`) is not checked in."
    check = json.loads(path.read_text())
    rows = []
    for scenario in check["scenarios"]:
        for cell in scenario["cells"]:
            rows.append([
                scenario["id"], f"{cell['information']['subjects']} x {cell['information']['samples']}",
                scenario["rule"].replace("_", " "), "—" if scenario["effect"] is None else f"`{scenario['effect']}`",
                cell["fixed_effect_fim"]["state"].replace("_", " "),
                number(cell["fixed_effect_fim"].get("smallest_relative_eigenvalue"), 2),
                number(cell.get("target_omega_block_log_sd_se"), 2), number(cell.get("target_joint_log_sd_se"), 2),
                number(cell.get("target_coefficient_se"), 2),
                "—" if not cell.get("censored_fraction") else f"{100 * cell['censored_fraction']:.0f}%",
                "yes" if cell["class_declared"] else "no", "yes" if cell["declaration_follows_rule"] else "**no**",
            ])
    return (f"Design-check report at `{check.get('head', '?')[:8]}`"
            f"{' (dirty tree)' if check.get('working_tree_dirty') else ''}; a variance class is declared where the joint "
            f"standard error of the effect's log standard deviation is at least 0.3, a covariate class where the joint "
            f"standard error of the coefficient is at least half the true coefficient, a structural class at every level.\n\n") + table(
        ["Scenario", "Subjects x samples", "Rule", "Effect", "Fixed-effect FIM state", "Smallest relative eigenvalue",
         "Omega block: SE of log SD", "Joint observed Hessian: SE of log SD", "Joint observed Hessian: SE of the coefficient",
         "Censored records", "Class declared", "Follows the rule"],
        ["---", "---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---", "---"],
        rows,
    )


def external_block(layer, study):
    """The external comparison at commensurate points (sixth amendment), from
    `reports/external_comparison.json` where it exists."""
    path = layer / "reports" / "external_comparison.json"
    if not path.exists():
        return "The external-comparison report (`just population-screening-external`) is not checked in."
    ext = json.loads(path.read_text())
    s = ext["summary"]
    f = s["ferx"]
    head = ext.get("campaign_head") or "?"
    lines = [
        f"External-comparison report at `{ext.get('head', '?')[:8]}`{' (dirty tree)' if ext.get('working_tree_dirty') else ''}, "
        f"commensurate with the campaign at `{head[:8]}`"
        f"{'' if head == study.get('head') else ' (**not this campaign**)'}; the first {ext['selection']['replicates']} replicates at "
        f"{ext['selection']['information']['subjects']} x {ext['selection']['information']['samples']} of {len(ext['selection']['scenarios'])} scenarios "
        f"({', '.join(f'`{k}` excluded: {v}' for k, v in ext['selection']['excluded'].items())}). FeRx `ferx-core` at "
        f"`{(ext['tools'].get('ferx_core_commit') or '?')[:8]}`; nlmixr2 {ext['tools'].get('nlmixr2') or '—'}, rxode2 {ext['tools'].get('rxode2') or '—'}.",
        "",
        f"- **FeRx, the same objective at the same point:** {f['within_tolerance']} of {f['candidates'] - f['unsupported']} evaluated "
        f"candidates within the fixed-point tolerance (|difference| <= {number(ext['tolerance']['atol'], 2)} + {number(ext['tolerance']['rtol'], 2)} |value|; "
        f"largest |difference| {number(f['max_abs_difference'], 3)}); {f['unsupported']} unsupported by name, {f['errors']} evaluation errors; "
        f"{f['modes_converged']} of {f['subjects']} conditional modes converged in FeRx; {f['same_margin_verdict']} of {f['pairs']} candidate pairs "
        f"with the same ahead-by-{number(ext['margin'])} verdict (largest margin difference {number(f['max_abs_margin_difference'], 3)}).",
    ]
    n = s.get("nlmixr2")
    if n:
        lines.append(f"- **nlmixr2 FOCEI, a different estimator:** {n['fits_converged']} refits converged and {n['fits_failed']} failed "
                     f"(a refit that returns its starting values, or whose objective is more than {number(ext.get('commensurate_gap_nats'))} nats from MANTRA's own "
                     f"optimum after nlmixr2's dropped constant, is failed, whatever its message); {n.get('comparable', '—')} of {n['replicates']} replicates "
                     f"have every refit converged, and on those the likelihood-only rule on the campaign's units agrees with `objective_only/1` in "
                     f"{n['agreements']} and names the same leading unit in {n.get('same_leader', '—')}. Converged refits' objectives are within "
                     f"{number(n.get('largest_objective_gap_after_constant_converged'), 2)} nats of MANTRA's after nlmixr2's dropped `0.5 n log(2 pi)`.")
    diagnosed = []
    for r in ext["records"]:
        for c in r["candidates"]:
            diag = (c.get("ferx") or {}).get("diagnosis")
            if diag:
                differing = diag["differing_at_the_same_point"]
                diagnosed.append([
                    r["scenario"], str(r["replicate"]), ", ".join(f"{k} {v}" for k, v in c["tuple"].items()) or "base",
                    number(c["ferx"]["difference"], 3), f"{c['ferx']['modes_converged']}/{c['ferx']['subjects']}",
                    f"{len(differing)}/{diag['subjects']}", str(diag["below_ferx_variance_floor"]),
                    number(diag.get("largest_exchange_rate_per_h"), 3),
                ])
    rows = []
    for r in ext["records"]:
        for c in r["candidates"]:
            fx = c.get("ferx") or {}
            rows.append([
                r["scenario"], str(r["replicate"]), ", ".join(f"{k} {v}" for k, v in c["tuple"].items()) or "base",
                number(c["mantra_objective"], 8),
                "—" if "objective" not in fx else number(fx["objective"], 8),
                c["unsupported_by_name"] or ("error" if "error" in fx else ("—" if "difference" not in fx else number(fx["difference"], 2))),
                "—" if "within_tolerance" not in fx else ("yes" if fx["within_tolerance"] else "**no**"),
            ])
    differences = []
    for d in (n or {}).get("differences", []):
        differences.append([d["scenario"], str(d["replicate"]), f"{d['campaign']['outcome']} ({d['campaign'].get('leader') or '—'})",
                            "—" if d["nlmixr2"] is None else f"{d['nlmixr2']['outcome']} ({d['nlmixr2'].get('leader') or '—'})"])
    out = "\n".join(lines) + "\n\n" + table(
        ["Scenario", "Replicate", "Candidate", "MANTRA `LaplaceContinuous`", "FeRx `laplace_exact_hessian_n1` + normalization",
         "Difference", "Within tolerance"],
        ["---", "---:", "---", "---:", "---:", "---:", "---"], rows)
    if diagnosed:
        out += "\n\nFeRx outside the tolerance, diagnosed:\n\n" + table(
            ["Scenario", "Replicate", "Candidate", "Difference", "FeRx modes converged", "Subjects scored differently at MANTRA's modes",
             "Of those, smallest residual variance below FeRx's floor", "Largest Q/V (1/h)"],
            ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:"], diagnosed)
    not_comparable = [[d["scenario"], str(d["replicate"]), "; ".join(d["failed"])] for d in (n or {}).get("not_comparable", [])]
    if not_comparable:
        out += "\n\nnlmixr2 replicates not comparable (a refit failed, or a candidate the port refuses by name never reached nlmixr2):\n\n" + table(
            ["Scenario", "Replicate", "Failed or unported candidates"], ["---", "---:", "---"], not_comparable)
    if differences:
        out += "\n\nnlmixr2 differences:\n\n" + table(["Scenario", "Replicate", "Campaign objective-only", "nlmixr2 likelihood-only"],
                                                         ["---", "---:", "---", "---"], differences)
    return out


def truth_gates_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            failed = ", ".join(f"{k} {v}" for k, v in cell["truth_failed_gate_counts"].items()) or "—"
            metrics = ", ".join(f"{k} {v}" for k, v in cell["truth_metric_outcomes"].items()) or "—"
            rows.append([
                scenario["id"], info(cell), pct(cell["truth_passes_all_gates"]), pct(cell["truth_locally_identified"]),
                pct(cell["truth_uncertainty_qualified"]), failed, metrics,
            ])
    return table(
        ["Scenario", "Subjects x samples", "Truth passes every gate", "Truth locally identified",
         "Truth uncertainty qualified", "Gates the truth failed (replicates)", "Truth metric outcomes"],
        ["---", "---", "---:", "---:", "---:", "---", "---"],
        rows,
    )


def recovery_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            for name in ("cl", "v"):
                r = cell[name]
                rows.append([
                    scenario["id"], info(cell), name.upper(), number(r["truth"]), str(r["estimates"]),
                    number(r.get("bias")), number(r.get("rmse")), number(r.get("empirical_sd")),
                    number(r.get("mean_reported_sd")), pct(r["coverage_95"]),
                ])
    return table(
        ["Scenario", "Subjects x samples", "Parameter", "Truth", "Estimates", "Bias", "RMSE", "Empirical SD",
         "Mean reported SD", "95% coverage"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def held_out_block(study):
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            rows.append([
                scenario["id"], info(cell),
                with_se(cell.get("mean_held_out_truth"), cell.get("mean_held_out_truth_se"), 5),
                with_se(cell.get("mean_held_out_leader"), cell.get("mean_held_out_leader_se"), 5),
            ])
    return table(
        ["Scenario", "Subjects x samples", "Truth candidate, mean held-out objective",
         "Leader, mean held-out objective"],
        ["---", "---", "---:", "---:"],
        rows,
    )


def parameters_block(study, conditional):
    """Every parameter of the truth from the truth candidate's own fit (fourth amendment):
    unconditional over planned replicates, or conditional on a qualified uncertainty report."""
    key = "parameters_conditional" if conditional else "parameters"
    if not recorded(study, key):
        return NOT_RECORDED
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            for name, r in cell[key].items():
                row = [
                    scenario["id"], info(cell), f"`{name}`", number(r["truth"]), str(r["estimates"]),
                    with_se(r.get("bias"), r.get("bias_se")), number(r.get("rmse")), number(r.get("empirical_sd")),
                    number(r.get("mean_reported_sd")), number(r.get("mean_interval_width")), pct(r["coverage_95"]),
                ]
                if not conditional:
                    row.append("—" if r.get("collapsed") is None else pct(r["collapsed"]))
                rows.append(row)
    header = ["Scenario", "Subjects x samples", "Parameter", "Truth", "Estimates", "Bias ± SE", "RMSE", "Empirical SD",
              "Mean reported SD", "Mean 95% interval width", "95% coverage"]
    if not conditional:
        header.append("Collapsed or uninformed")
    return table(header, ["---", "---", "---"] + ["---:"] * (len(header) - 3), rows)


def proposals_block(study):
    """Proposal-level confusion per axis, false inclusion, overfit and underfit per policy, and the
    duplicate-derivation rate of the candidate graph (fourth amendment)."""
    if not recorded(study, "duplicate_rate"):
        return NOT_RECORDED
    rows = []
    for scenario in study["scenarios"]:
        axes = list(scenario["space"])
        for cell in scenario["cells"]:
            for policy, label in policies(study).items():
                p = cell["policies"][policy]
                confusion = "; ".join(
                    f"{axis} {c['tp']}/{c['fp']}/{c['fn']}" for axis, c in p["proposal_confusion"].items()
                ) or "—"
                rows.append([
                    scenario["id"], info(cell), label, confusion, pct(p["false_inclusion"]), pct(p["overfit"]),
                    pct(p["underfit"]), pct(p["preferred_equals_held_out_best"]),
                    f"{cell['duplicate_derivations']}/{cell['tuples_planned']}",
                ])
        del axes
    return table(
        ["Scenario", "Subjects x samples", "Policy", "Per axis: TP/FP/FN (replicates)", "False inclusion", "Overfit",
         "Underfit", "Preferred holds the held-out best", "Duplicate derivations / tuples"],
        ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def predictive_block(study):
    """The in-sample NPDE of the truth candidate and the leader, and the held-out agreement rates
    (fourth amendment)."""
    if not recorded(study, "npde"):
        return NOT_RECORDED
    rows = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            n = cell["npde"]
            rows.append([
                scenario["id"], info(cell), mean_se(n["truth_mean"]), mean_se(n["truth_variance"]),
                mean_se(n["leader_mean"]), mean_se(n["leader_variance"]),
                pct(cell["held_out_leader_not_worse"]), pct(cell["held_out_best_is_truth"]),
            ])
    return table(
        ["Scenario", "Subjects x samples", "Truth NPDE mean ± SE", "Truth NPDE variance ± SE", "Leader NPDE mean ± SE",
         "Leader NPDE variance ± SE", "Leader held-out not worse than truth", "Held-out best is the truth"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def intended_use_block(study):
    """The fixture's intended-use summary: the truth's value, the truth fit's recovery of it, and
    the spread over each policy's retained set (fourth amendment)."""
    if not all(s.get("intended_use") for s in study["scenarios"]) or not recorded(study, "intended_use_truth_fit"):
        return NOT_RECORDED
    declared = []
    for scenario in study["scenarios"]:
        u = scenario["intended_use"]
        declared.append([
            scenario["id"], u["summary"].replace("_", " "), number(u["time_h"]), number(u["dose_mg"]), u["route"],
            number(u.get("envelope_factor", 1.1)), number(u.get("truth_value"), 4),
        ])
    fits = []
    spreads = []
    for scenario in study["scenarios"]:
        for cell in scenario["cells"]:
            f = cell.get("intended_use_truth_fit")
            fits.append([
                scenario["id"], info(cell), "—" if f is None else str(f["estimates"]),
                "—" if f is None else with_se(f.get("bias"), f.get("bias_se"), 3),
                "—" if f is None else number(f.get("rmse")),
            ])
            for policy, label in policies(study).items():
                r = cell["policies"][policy]["retained_intended_use"]
                spreads.append([
                    scenario["id"], info(cell), label, str(r["replicates_with_a_set"]), mean_se(r["spread_ratio"]),
                    pct(r["truth_within_envelope"]), pct(r["single_candidate"]),
                ])
    return "\n\n".join([
        table(["Scenario", "Summary", "Time (h)", "Dose (mg)", "Route", "Envelope factor", "Truth value (mg/L)"],
              ["---", "---", "---:", "---:", "---", "---:", "---:"], declared),
        table(["Scenario", "Subjects x samples", "Truth fits", "Truth fit bias ± SE (mg/L)", "RMSE (mg/L)"],
              ["---", "---", "---:", "---:", "---:"], fits),
        table(["Scenario", "Subjects x samples", "Policy", "Replicates with a retained set", "Spread ratio (max/min) ± SE",
               "Truth within the retained envelope", "Retained set is one candidate"],
              ["---", "---", "---", "---:", "---:", "---:", "---:"], spreads),
    ])


def limits_block(study):
    if not study.get("limits_apply"):
        return ("The smoke tier runs two replicates per cell: its rates have no operating-characteristic "
                "meaning and are not held to the preregistered limits (`PROTOCOL.md`).")
    rows = []
    for limit in study["limits"]:
        rows.append([
            limit["scenario"], POLICY_LABELS.get(limit["policy"], limit["policy"]), limit["limit"].replace("_", " "),
            number(limit["threshold"]), number(limit["value"]), number(limit["half_width"], 2),
            "met" if limit["met"] else "**not met**",
        ])
    by_policy = {}
    for limit in study["limits"]:
        by_policy.setdefault(limit["policy"], []).append(limit)
    objective = by_policy.get("objective_only/1", [])
    lines = []
    declared = {g["policy"]: g for g in study.get("graduation", {}).get("under_declared_criterion", [])}
    every = {g["policy"]: g for g in study.get("graduation", {}).get("under_every_limit", [])}
    criterion = study.get("graduation", {}).get("criterion")
    for policy, limits in by_policy.items():
        met = sum(l["met"] for l in limits)
        if policy in declared:
            # The declared criterion (ninth amendment) beside every limit.
            d, e = declared[policy], every[policy]
            # Since the eleventh amendment the comparison with the reference is reported, not required.
            reference = criterion.get("false_certainty_reference") or criterion.get("false_certainty_reported_against")
            compared = ("false certainty "
                        f"{'no higher' if d['false_certainty_no_higher_than_reference'] else 'higher'} than {reference}'s")
            if criterion.get("false_certainty") == "preregistered_ceilings":
                compared = f"the preregistered false-certainty ceilings deciding; reported: {compared}"
            verdict = (f"under the declared criterion ({criterion['limits']} limits, {d['limits_met']} of "
                       f"{d['limits_counted']} met, {compared}) it "
                       f"{'graduates' if d['graduates'] else 'stays experimental'}; under every limit it "
                       f"{'graduates' if e['graduates'] else 'stays experimental'}")
            lines.append(f"- {POLICY_LABELS.get(policy, policy)}: {met} of {len(limits)} limits met; {verdict}.")
        elif policy.startswith("population_screening_policy/"):
            # The protocol's graduation criterion: every limit, and a false certainty no higher than
            # objective-only's on every scenario.
            fc = lambda ls, scenario: max((l["value"] for l in ls if l["scenario"] == scenario and l["limit"] == "false_certainty_ceiling"), default=0.0)  # noqa: E731
            scenarios = sorted({l["scenario"] for l in limits})
            graduates = met == len(limits) and all(fc(limits, sc) <= fc(objective, sc) for sc in scenarios)
            verdict = ("meets the protocol's graduation criterion (every limit, false certainty no higher than objective-only's on every scenario)"
                       if graduates else "stays experimental")
            lines.append(f"- {POLICY_LABELS.get(policy, policy)}: {met} of {len(limits)} limits met; {verdict}.")
        else:
            lines.append(f"- {POLICY_LABELS.get(policy, policy)}: {met} of {len(limits)} limits met.")
    verdict = ("every listed policy meets every preregistered limit" if study["all_limits_met"]
               else "not every listed policy meets every preregistered limit (`all_limits_met` is their conjunction)")
    return f"Full tier: {verdict}.\n\n" + "\n".join(lines) + "\n\n" + table(
        ["Scenario", "Policy", "Limit", "Threshold", "Value", "Half-width", "Outcome"],
        ["---", "---", "---", "---:", "---:", "---:", "---"],
        rows,
    )


ARCHIVED_RUNS = ["b2161dbd", "947c9691", "cf975acf", "3ebe250f", "1f84d892", "35d7dce9", "88548415", "abefab67", "396bb6c5"]
SHORT_LIMIT = {
    "false_certainty_ceiling": "false-certainty ceiling",
    "recovery_floor_at_highest_information": "recovery floor",
    "intended_use_truth_within_retained_envelope_floor_at_highest_information": "72 h envelope",
    "false_indeterminacy_ceiling_at_highest_information": "false-indeterminacy ceiling",
    "class_or_indeterminate_floor_at_lowest_information": "class-or-indeterminate floor",
    "paired_information_recovery_does_not_fall": "recovery falls with information",
    "paired_information_indeterminacy_does_not_rise": "indeterminacy rises with information",
    "failure_fraction_ceiling": "failure ceiling",
}


def main_policy(study):
    versions = [p for p in study["protocol"]["policies"] if p.startswith("population_screening_policy/")]
    return max(versions, key=lambda p: int(p.rsplit("/", 1)[1]))


def totals(study, policy):
    cells = [c for s in study["scenarios"] for c in s["cells"]]
    return {name: sum(c["policies"][policy][name]["count"] for c in cells)
            for name in ("recovery", "false_certainty", "false_indeterminacy")}, \
        sum(c["policies"][policy]["recovery"]["denominator"] for c in cells)


def progress_block(layer, study, mode):
    """The condensed view: every policy on this run, then the main policy run by run."""
    counted = {g["policy"]: (g["limits_met"], g["limits_counted"])
               for g in study.get("graduation", {}).get("under_declared_criterion", [])}
    by_policy = {}
    for limit in study["limits"]:
        by_policy.setdefault(limit["policy"], []).append(limit)
    rows = []
    for name, label in policies(study).items():
        limits = by_policy.get(name, [])
        sums, n = totals(study, name)
        misses = [l for l in limits if not l["met"]]
        grouped = {}
        for l in misses:
            grouped.setdefault(l["scenario"], []).append(SHORT_LIMIT.get(l["limit"], l["limit"]))
        listed = "; ".join(f"`{scenario}` ({', '.join(names)})" for scenario, names in grouped.items()) \
            if len(misses) <= 5 else f"{len(misses)} limits"
        met = counted.get(name)
        rows.append([label, f"{sum(l['met'] for l in limits)} of {len(limits)}",
                     f"{met[0]} of {met[1]}" if met else "—",
                     f"{sums['recovery']:,}", f"{sums['false_certainty']:,}", f"{sums['false_indeterminacy']:,}",
                     listed or "none"])
    first = table(["Policy", "Limits met", "Counted limits met", f"Recoveries (of {n:,})",
                   "False certainties", "False indeterminacies", "Limits missed"], ["---", "---:", "---:", "---:", "---:", "---:", "---"], rows)
    run = f"the latest full run (`{study['head'][:8]}`)" if mode == "full" else "this smoke run"
    lead = f"Every policy on {run}, over its {n:,} cell-replicates (each policy decides the same fits):\n\n{first}"
    if mode != "full":
        return lead
    runs = []
    reports = [(rev, json.loads((layer / "reports" / f"study_{rev}.json").read_text())) for rev in ARCHIVED_RUNS
               if (layer / "reports" / f"study_{rev}.json").exists()] + [(study["head"][:8], study)]
    for ordinal, (rev, report) in enumerate(reports, start=2):  # the first kept report is the second run
        policy = main_policy(report)
        limits = [l for l in report["limits"] if l.get("policy", policy) == policy]
        sums, n = totals(report, policy)
        runs.append([str(ordinal), f"`{rev}`", f"v{policy.rsplit('/', 1)[1]}", str(len(report["scenarios"])),
                     f"{sum(l['met'] for l in limits)} of {len(limits)}",
                     f"{sums['recovery']:,} of {n:,}", str(sums["false_certainty"])])
    second = table(["Run", "Revision", "Main policy", "Scenarios", "Its limits met", "Recoveries",
                    "False certainties"], ["---:", "---", "---", "---:", "---:", "---:", "---:"], runs)
    return (f"{lead}\n\nThe main policy on each full run. The scenario set and its limits grew over the runs, "
            f"so a later row is a harder test, not the same one:\n\n{second}")


def screen_block(layer, mode):
    """The screen's prediction of a twenty-replicate campaign, per policy (sixteenth and seventeenth
    amendments): the probability of graduating between its two bounds, and the counted limits most
    at risk under the optimistic one."""
    if mode != "full":
        return "The screen is an on-demand tier; its prediction is on the full page."
    rows = []
    for stem in ("screen_prediction", "screen_v6_prediction"):
        path = layer / "reports" / f"{stem}.json"
        if not path.exists():
            continue
        prediction = json.loads(path.read_text())
        for policy, high in prediction["methods"]["resample"].items():
            if any(r[0] == policy for r in rows):
                continue
            low = prediction["methods"]["jeffreys"][policy]
            risks = [x for x in high["limits_at_risk"] if x["probability_met"] > 0][:3]
            rows.append([policy, f"{low['probability_graduates']:.2f} to {high['probability_graduates']:.2f}",
                         f"{high['expected_counted_misses']:.2f} to {low['expected_counted_misses']:.2f}",
                         "; ".join(f"`{x['scenario']}` {SHORT_LIMIT.get(x['limit'], x['limit'])} "
                                   f"({x['probability_met']:.2f})" for x in risks) or "none"])
    if not rows:
        return "No screen has been run."
    rows.sort(key=lambda r: r[0])
    return table(["Policy", "Probability of graduating", "Expected counted misses",
                  "Counted limits most at risk (probability met)"],
                 ["---", "---:", "---:", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    label_policies(study)
    blocks = {
        "progress": progress_block(layer, study, args.mode),
        "screen": screen_block(layer, args.mode),
        "rates": rates_block(study),
        "limits": limits_block(study),
        "counts": counts_block(study),
        "arms": arms_block(study),
        "ladder": ladder_block(layer, args.mode),
        "design_check": design_check_block(layer),
        "external": external_block(layer, study),
        "truth_gates": truth_gates_block(study),
        "recovery": recovery_block(study),
        "parameters": parameters_block(study, conditional=False),
        "parameters_conditional": parameters_block(study, conditional=True),
        "held_out": held_out_block(study),
        "predictive": predictive_block(study),
        "proposals": proposals_block(study),
        "intended_use": intended_use_block(study),
    }
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, "render_population_screening.py")
        return
    path = splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
