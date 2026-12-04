"""The preregistered limits of the sparse-library effect study applied to its reports (issue
#227, `validation/sindy_effect_functions/protocol.json`). Shared by the renderer, which prints
the gate table, and the verifier, which recounts every denominator.

The primary arm is the LASSO path under the `teacher_discrepancy` rule (the `one_se` rule where
a teacher is exact and so carries no uncertainty), named in the protocol's amendment of
2026-12-04, before any full-tier run. The thresholding solver and the `one_se` rule on an
uncertain teacher are reported against the same limits and gate nothing.
"""
import statistics

PRIMARY_SOLVER = "lasso"
PRIMARY_RULE = "teacher_discrepancy"
CONVENTIONAL = ("allometric", "power_both", "linear_both")


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def fraction(flags):
    flags = [f for f in flags if f is not None]
    return (sum(bool(f) for f in flags) / len(flags), len(flags)) if flags else (None, 0)


def primary_rule(row):
    return row["rule"] == (PRIMARY_RULE if row["noise"] > 0 else "one_se")


def solver_of(row, solver=PRIMARY_SOLVER):
    return next((s for s in row.get("solvers", []) if s["solver"] == solver), None)


def engine_rows(engine, *, kinds, noisy, solver=PRIMARY_SOLVER, rule=None):
    """The solver's results over the engine rows of the named kinds; a failed row gives None."""
    out = []
    for row in engine["rows"]:
        if row["kind"] not in kinds or (row["noise"] > 0) != noisy:
            continue
        if not (primary_rule(row) if rule is None else row["rule"] == rule):
            continue
        out.append((row, solver_of(row, solver) if row["status"] == "completed" else None))
    return out


def population_primary(row):
    """The primary solver's summary and its refit entry in a population replicate."""
    if row["status"] != "completed":
        return None, None
    summary = next(s for s in row["proposal"]["solvers"] if s["solver"] == PRIMARY_SOLVER)
    entry = next((e for e in row["entries"] if e["name"] == f"proposal_{summary['proposal']}"), None)
    return summary, entry


def entry_of(row, name):
    return next((e for e in row.get("entries", []) if e["name"] == name), None)


def held_out_difference(row, name):
    """The primary proposal's held-out score less the named entry's, in nats per subject."""
    _, entry = population_primary(row)
    other = entry_of(row, name)
    if entry is None or other is None:
        return None
    if entry["held_out_score"] is None or other["held_out_score"] is None:
        return None
    return entry["held_out_score"] - other["held_out_score"]


def best_conventional(cell):
    """The conventional form with the lowest mean held-out score over the cell's replicates."""
    means = {}
    for name in CONVENTIONAL:
        scores = [entry_of(r, name)["held_out_score"] for r in cell["rows"]
                  if r["status"] == "completed" and entry_of(r, name)
                  and entry_of(r, name)["held_out_score"] is not None]
        if scores:
            means[name] = sum(scores) / len(scores)
    return min(means, key=means.get) if means else None


def gate(group, name, declared, value, passed, n=None, note=None):
    verdict = "not_evaluated" if passed is None else ("pass" if passed else "fail")
    return {"group": group, "gate": name, "declared": declared, "value": value,
            "verdict": verdict, "n": n, "note": note}


def evaluate(reports, protocol):
    """The gate rows and the decision. A gate whose report or rows are absent is
    `not_evaluated`, never passed."""
    engine, population = reports.get("engine"), reports.get("population")
    limits = protocol
    gates = []

    # Engine limits.
    e = limits["engine_limits"]
    if engine:
        done = [r for r in engine["rows"] if r["status"] == "completed"]
        worst = max((r["oracle"]["coefficient_rel"] for r in done), default=None)
        mismatches = sum(len(r["oracle"]["path_mismatches"]) for r in done)
        gates.append(gate("engine", "oracle_coefficient_rel", f"<= {e['oracle_coefficient_rel']}",
                          worst, None if worst is None else worst <= e["oracle_coefficient_rel"],
                          len(done), f"{mismatches} path settings differ from the oracle"))
        rows = engine_rows(engine, kinds=("well_specified", "null"), noisy=False)
        share, n = fraction([s["class_support_recovered"] if s else False for _, s in rows])
        gates.append(gate("engine", "noiseless_planted_class_support_recovered_fraction",
                          f"= {e['noiseless_planted_class_support_recovered_fraction']}", share,
                          None if share is None else share >= 1.0, n))
        units = [next(s for s in r["solvers"] if s["solver"] == PRIMARY_SOLVER)
                 for r in engine["units_change"]]
        share, n = fraction([u["identical_support"] for u in units])
        gates.append(gate("engine", "units_change_identical_support_fraction",
                          f"= {e['units_change_identical_support_fraction']}", share,
                          None if share is None else share >= 1.0, n))
        worst = max((u["coefficient_rel"] for u in units), default=None)
        gates.append(gate("engine", "units_change_coefficient_rel",
                          f"<= {e['units_change_coefficient_rel']}", worst,
                          None if worst is None else worst <= e["units_change_coefficient_rel"], n))
        same = engine["thread_invariance"]["bitwise_identical"]
        gates.append(gate("engine", "thread_invariance", e["thread_invariance"], same, same, 3))
    else:
        gates.append(gate("engine", "engine report", "present", None, None))

    # Proposal limits: non-adversarial fixtures with an uncertain teacher, and well-specified cells.
    p = limits["proposal_limits"]
    well = [(name, cell) for name, cell in (population or {"cells": {}})["cells"].items()
            if cell["well_specified"]]
    analytic = engine_rows(engine, kinds=("well_specified",), noisy=True) if engine else []
    summaries = [s for _, s in analytic] + [
        population_primary(r)[0] for _, cell in well for r in cell["rows"]]
    if summaries:
        share, n = fraction([s["error_vs_teacher"] <= p["relative_function_error_vs_teacher_max"]
                             if s else False for s in summaries])
        gates.append(gate("proposal", "relative_function_error_vs_teacher_met_fraction",
                          f">= {p['relative_function_error_vs_teacher_met_fraction_min']} within "
                          f"{p['relative_function_error_vs_teacher_max']}", share,
                          share >= p["relative_function_error_vs_teacher_met_fraction_min"], n))
        value = median([s["selected_class_support_frequency"] for s in summaries if s])
        gates.append(gate("proposal", "selected_class_support_bootstrap_frequency_median",
                          f">= {p['selected_class_support_bootstrap_frequency_median_min']}", value,
                          value >= p["selected_class_support_bootstrap_frequency_median_min"],
                          len(summaries)))
        value = median([s["class_support_jaccard_median"] for s in summaries if s])
        gates.append(gate("proposal", "class_support_jaccard_under_resampling_median",
                          f">= {p['class_support_jaccard_under_resampling_median_min']}", value,
                          value >= p["class_support_jaccard_under_resampling_median_min"],
                          len(summaries)))
    nulls = [s for _, s in engine_rows(engine, kinds=("null",), noisy=True)] if engine else []
    if population and "null" in population["cells"]:
        nulls += [population_primary(r)[0] for r in population["cells"]["null"]["rows"]]
    if nulls:
        share, n = fraction([s["nonconstant"] if s else True for s in nulls])
        gates.append(gate("proposal", "null_nonconstant_proposal_rate",
                          f"<= {p['null_nonconstant_proposal_rate_max']}", share,
                          share <= p["null_nonconstant_proposal_rate_max"], n))
    absent = [s for row, s in (engine_rows(engine, kinds=("adversarial",), noisy=True)
                               if engine else []) if row["fixture"] == "truth_absent"]
    if absent:
        share, n = fraction([s["selected_class_support_frequency"] > 0.9
                             and s["error_vs_truth"] > 0.25 if s else False for s in absent])
        gates.append(gate("proposal", "confident_wrong_equation_rate (truth absent)", "<= 0.1",
                          share, share <= 0.1, n))

    # Refit limits: well-specified cells.
    r = limits["refit_limits"]
    if population:
        planned = sum(row["fits"]["planned"] for cell in population["cells"].values()
                      for row in cell["rows"])
        bad = sum(row["fits"]["failed"] + row["fits"]["unconverged"]
                  for cell in population["cells"].values() for row in cell["rows"])
        lost = sum(row["status"] != "completed" for cell in population["cells"].values()
                   for row in cell["rows"])
        share = None if planned == 0 else 1.0 - bad / planned
        gates.append(gate("refit", "refit_converged_fraction",
                          f">= {r['refit_converged_fraction_min']}", share,
                          None if share is None else share >= r["refit_converged_fraction_min"]
                          and lost == 0, planned, f"{lost} replicates did not complete"))
        rows = [row for _, cell in well for row in cell["rows"]]
        value = median([held_out_difference(row, "true_form") for row in rows])
        declared = r["held_out_deficit_vs_true_form_nats_per_subject_median_max"]
        gates.append(gate("refit", "held_out_deficit_vs_true_form_median", f"<= {declared}", value,
                          None if value is None else value <= declared, len(rows)))
        differences = []
        for _, cell in well:
            form = best_conventional(cell)
            differences += [held_out_difference(row, form) for row in cell["rows"]] if form else []
        value = median(differences)
        declared = r["held_out_noninferiority_margin_vs_best_conventional_form_nats_per_subject"]
        gates.append(gate("refit", "held_out_vs_best_conventional_form_median", f"<= {declared}",
                          value, None if value is None else value <= declared, len(differences)))
        value = median([held_out_difference(row, "teacher") for row in rows])
        declared = r["held_out_noninferiority_margin_vs_teacher_nats_per_subject"]
        gates.append(gate("refit", "held_out_vs_teacher_median", f"<= {declared}", value,
                          None if value is None else value <= declared, len(rows)))
        errors = [population_primary(row)[1] for row in rows]
        share, n = fraction([e is not None and e["error_vs_truth"] is not None
                             and e["error_vs_truth"] <= r["relative_function_error_vs_truth_after_refit_max"]
                             for e in errors])
        gates.append(gate("refit", "relative_function_error_vs_truth_after_refit_met_fraction",
                          f">= {r['relative_function_error_vs_truth_after_refit_met_fraction_min']} "
                          f"within {r['relative_function_error_vs_truth_after_refit_max']}", share,
                          None if share is None else share
                          >= r["relative_function_error_vs_truth_after_refit_met_fraction_min"], n))
        split = population["cells"].get("confirmation_split")
        if split:
            covered = [c for row in split["rows"] for c in (
                (population_primary(row)[1] or {}).get("coverage") or [])]
            share, n = fraction(covered)
            low, high = r["confirmation_split_interval_coverage_range"]
            gates.append(gate("refit", "confirmation_split_interval_coverage", f"in [{low}, {high}]",
                              share, None if share is None else low <= share <= high, n))
        else:
            gates.append(gate("refit", "confirmation_split_interval_coverage",
                              "in [0.88, 0.99]", None, None, 0, "the cell is not in this tier"))

        # Operational.
        o = limits["operational_limits"]
        enumeration = population.get("enumeration")
        base = population["cells"].get("base")
        if enumeration and enumeration["status"] == "completed" and base:
            discovery = median([sum(v for k, v in row["seconds"].items() if k != "total")
                                for row in base["rows"] if row["status"] == "completed"])
            ratio = None if discovery is None else discovery / enumeration["enumeration_seconds"]
            undecided = ratio is not None and abs(ratio - o["wall_time_ratio_vs_enumeration_max"]) \
                <= 0.2 * o["wall_time_ratio_vs_enumeration_max"]
            gates.append(gate("operational", "wall_time_ratio_vs_enumeration",
                              f"<= {o['wall_time_ratio_vs_enumeration_max']}", ratio,
                              None if ratio is None or undecided
                              else ratio <= o["wall_time_ratio_vs_enumeration_max"],
                              enumeration["supports"],
                              "undecided: within 20% of the limit" if undecided else
                              ("enumeration extrapolated from a sample" if enumeration["extrapolated"]
                               else None)))
    else:
        gates.append(gate("refit", "population report", "present", None, None))

    verdicts = {g["gate"]: g["verdict"] for g in gates}
    groups = {name: [g["verdict"] for g in gates if g["group"] == name]
              for name in ("engine", "proposal", "refit", "operational")}
    value_of = {g["gate"]: g["value"] for g in gates}
    no_go = []
    if verdicts.get("units_change_identical_support_fraction") == "fail":
        no_go.append("the support changes under a change of units")
    jaccard = value_of.get("class_support_jaccard_under_resampling_median")
    if jaccard is not None and jaccard < 0.5:
        no_go.append("the support changes materially under resampling")
    if verdicts.get("held_out_vs_best_conventional_form_median") == "fail":
        no_go.append("the gain over the conventional forms is gone after the refit")
    if verdicts.get("confirmation_split_interval_coverage") == "fail":
        no_go.append("the confirmation-split coverage is outside its range")
    every = [v for vs in groups.values() for v in vs]
    if no_go:
        decision = "no_go"
    elif every and all(v == "pass" for v in every):
        decision = "promote"
    elif any(v == "not_evaluated" for v in every) or not every:
        decision = "not_decided"
    else:
        # A limit was not met and no no_go condition holds (the protocol's amendment of
        # 2026-12-04 covers a failed engine or proposal limit).
        decision = "research_only"

    # Stage C: only where every limit is met and a material gap remains in enough cells.
    trigger = limits["stage_c_trigger"]
    exceeding = [name for name, cell in well
                 if (median([held_out_difference(row, "true_form") for row in cell["rows"]]) or 0.0)
                 > trigger["held_out_deficit_vs_true_form_nats_per_subject"]]
    stage_c = {"cells": len(well), "cells_exceeding": exceeding,
               "triggered": decision == "promote" and bool(well)
               and len(exceeding) / len(well) >= trigger["cells_exceeding_fraction_min"]}
    return {"gates": gates, "decision": decision, "no_go": no_go, "stage_c": stage_c,
            "not_met": [g["gate"] for g in gates if g["verdict"] == "fail"],
            "rule_met": fraction([s["rule_met"] if s else False for s in summaries])
            if summaries else (None, 0)}
