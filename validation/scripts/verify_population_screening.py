#!/usr/bin/env python3
"""Hold the population screening campaign's report (issue #50) to its protocol and to itself.

The report's scenarios are the tier's, every cell counts its planned replicates in every
denominator, every rate is its count over its denominator inside its Wilson interval, every
limit's `met` flag is what the recorded value and threshold say, and a smoke report claims no
operating characteristic. The README is held to the report by the renderer's `--check`.

    python3 validation/scripts/verify_population_screening.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

RATES = ("preferred", "plausible_alternatives", "geometrically_indeterminate", "recovery", "exact_recovery",
         "false_certainty", "false_indeterminacy", "class_or_indeterminate", "three_compartment_preferred")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "population_screening"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    protocol = json.loads((layer / "protocol.json").read_text())
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    claim("the report's mode is the tier", study["mode"] == args.mode)
    # The report echoes the protocol it ran under. A later amendment adds a policy and a dated
    # entry, changes a request setting it records as `request: {field: {from, to}}`, adds
    # scenarios it records as `scenarios_added` (to the scenario list and to the tiers), or adds
    # reporting fields it records as `fields_added: {block: [field, ...]}` (on every scenario, the
    # generator or the request), or changes a declared value it records as `changed: {block: {field:
    # {from, to}}}`, and changes nothing else; so a report is held to the protocol
    # minus the policies and the amendment list, with every such change of an amendment it does
    # not echo undone.
    strip = lambda p: {k: v for k, v in p.items() if k not in ("policies", "amendments")}  # noqa: E731

    def protocol_as_of(echoed):
        as_of = json.loads(json.dumps(strip(protocol)))
        for amendment in reversed(protocol.get("amendments", [])):
            if amendment in echoed:
                continue
            for field, change in amendment.get("request", {}).items():
                claim(f"the amendment of {amendment['date']} records the request's {field} it changed from",
                      as_of["request"].get(field) == change["to"])
                if change["from"] is None:
                    as_of["request"].pop(field, None)
                else:
                    as_of["request"][field] = change["from"]
            added = set(amendment.get("scenarios_added", []))
            if added:
                claim(f"the amendment of {amendment['date']} adds scenarios the protocol declares",
                      added <= {s["id"] for s in as_of["scenarios"]})
                as_of["scenarios"] = [s for s in as_of["scenarios"] if s["id"] not in added]
                for tier_spec in as_of["tiers"].values():
                    tier_spec["scenarios"] = [s for s in tier_spec["scenarios"] if s not in added]
            for tier_name in amendment.get("tiers_added", []):
                claim(f"the amendment of {amendment['date']} adds a tier the protocol declares",
                      tier_name in as_of["tiers"])
                as_of["tiers"].pop(tier_name, None)
            for block, fields in amendment.get("changed", {}).items():
                for field, change in fields.items():
                    claim(f"the amendment of {amendment['date']} records the {block} {field} it changed from",
                          as_of[block].get(field) == change["to"])
                    as_of[block][field] = change["from"]
            for block, fields in amendment.get("fields_added", {}).items():
                targets = as_of["scenarios"] if block == "scenarios" else [as_of[block]]
                for target in targets:
                    for field in fields:
                        target.pop(field, None)
        return as_of

    as_of = protocol_as_of(study["protocol"].get("amendments", []))
    tier = as_of["tiers"][args.mode]
    claim("the report echoes the protocol's limits, tiers, seeds, request and scenarios as of its amendments",
          strip(study["protocol"]) == as_of)
    policies = study["protocol"]["policies"]
    claim("the report's policies are among the protocol's", set(policies) <= set(protocol["policies"]))
    claim("the report's policies are in the protocol's order",
          [p for p in policies if p in policies] == policies)
    seed_sets = [("the campaign", set(protocol["seeds"].values()))] + [
        (name, set(spec["seeds"].values())) for name, spec in protocol["tiers"].items() if spec.get("seeds")]
    claim("every tier with seeds of its own draws from seeds the campaign and every other such tier do not use",
          all(not (a & b) for i, (_, a) in enumerate(seed_sets) for _, b in seed_sets[i + 1:]))
    claim("every amendment changed no limit",
          all(a.get("limits_changed") is False for a in protocol.get("amendments", [])))
    claim("every amendment the report echoes is the protocol's",
          all(a in protocol.get("amendments", []) for a in study["protocol"].get("amendments", [])))
    claim("the scenarios are the tier's", [s["id"] for s in study["scenarios"]] == tier["scenarios"])
    graduation = study.get("graduation")
    if graduation:
        # Graduation follows the criterion the report declares: every counted limit met and, unless
        # the criterion is the preregistered ceilings (the eleventh amendment), a false certainty no
        # higher than the reference's; the counted limits are the attainable ones or every one.
        criterion = graduation["criterion"]
        relative = criterion.get("false_certainty") != "preregistered_ceilings"
        attained = {(l["scenario"], l["limit"]) for l in study["limits"] if l["met"]}
        for key, rule in (("under_declared_criterion", criterion["limits"]), ("under_every_limit", "every")):
            for g in graduation[key]:
                counted = [l for l in study["limits"] if l["policy"] == g["policy"]
                           and (rule == "every" or (l["scenario"], l["limit"]) in attained)]
                claim(f"{g['policy']} {key}: its counts and graduation follow the declared criterion",
                      g["limits_counted"] == len(counted) and g["limits_met"] == sum(l["met"] for l in counted)
                      and g["graduates"] == (g["limits_met"] == g["limits_counted"]
                                             and (g["false_certainty_no_higher_than_reference"] or not relative)))
    claim("limits apply on the full tier only", study["limits_apply"] == (args.mode == "full"))
    claim("the report is stamped", "head" in study and "working_tree_dirty" in study)
    for scenario in study["scenarios"]:
        declared = next(s for s in protocol["scenarios"] if s["id"] == scenario["id"])
        claim(f"{scenario['id']}: the declared limits are the protocol's", scenario["limits_declared"] == declared["limits"])
        claim(f"{scenario['id']}: the cells are the tier's information levels",
              [c["information"] for c in scenario["cells"]] == tier["information"])
        for cell in scenario["cells"]:
            counts = cell["counts"]
            label = f"{scenario['id']} {cell['information']}"
            claim(f"{label}: planned replicates are the tier's", counts["planned"] == tier["replicates"])
            claim(f"{label}: planned = evaluable + failed", counts["planned"] == counts["evaluable"] + counts["failed"])
            claim(f"{label}: generated <= planned", counts["generated"] <= counts["planned"])
            claim(f"{label}: one row per planned replicate", len(cell["replicates"]) == counts["planned"])
            claim(f"{label}: evaluable rows", sum(r["evaluable"] for r in cell["replicates"]) == counts["evaluable"])
            claim(f"{label}: one summary per policy the report ran", sorted(cell["policies"]) == sorted(policies))
            for policy in policies:
                summary = cell["policies"][policy]
                for name in RATES:
                    rate = summary[name]
                    claim(f"{label} {policy} {name}: denominator is planned", rate["denominator"] == counts["planned"])
                    expected = rate["count"] / rate["denominator"] if rate["denominator"] else 0.0
                    claim(f"{label} {policy} {name}: rate is count over denominator", abs(rate["rate"] - expected) < 1e-12)
                    claim(f"{label} {policy} {name}: the interval holds the rate",
                          rate["wilson_low"] - 1e-12 <= rate["rate"] <= rate["wilson_high"] + 1e-12)
                outcomes = summary["preferred"]["count"] + summary["plausible_alternatives"]["count"] \
                    + summary["geometrically_indeterminate"]["count"]
                claim(f"{label} {policy}: outcomes sum to evaluable", outcomes == counts["evaluable"])
                claim(f"{label} {policy}: recovery implies preferred",
                      summary["recovery"]["count"] <= summary["preferred"]["count"])
                claim(f"{label} {policy}: false certainty implies preferred",
                      summary["false_certainty"]["count"] <= summary["preferred"]["count"])
                # Per row: recovery and false certainty are exclusive for a recoverable scenario.
                for row in cell["replicates"]:
                    outcome = row["policies"].get(policy)
                    if outcome and scenario["equivalence_class"] is None:
                        claim(f"{label} {policy} replicate {row['replicate']}: recovered xor false certainty when preferred",
                              not (outcome["recovered"] and outcome["false_certainty"]))
            claim(f"{label}: CL coverage denominator is planned", cell["cl"]["coverage_95"]["denominator"] == counts["planned"])
            # Since the fourth amendment: the added reporting is held to its own denominators and
            # arithmetic.
            if "parameters" in cell:
                qualified = cell["truth_uncertainty_qualified"]["count"]
                for name, r in cell["parameters"].items():
                    claim(f"{label} {name}: unconditional coverage denominator is planned",
                          r["coverage_95"]["denominator"] == counts["planned"])
                    claim(f"{label} {name}: collapse denominator is planned",
                          r.get("collapsed") is None or r["collapsed"]["denominator"] == counts["planned"])
                    claim(f"{label} {name}: bias SE present iff two or more estimates",
                          (r.get("bias_se") is not None) == (r["estimates"] >= 2))
                for name, r in cell["parameters_conditional"].items():
                    claim(f"{label} {name}: conditional coverage denominator is the qualified count",
                          r["coverage_95"]["denominator"] == qualified and r["estimates"] <= qualified)
                claim(f"{label}: the parameters are the conditional parameters",
                      sorted(cell["parameters"]) == sorted(cell["parameters_conditional"]))
                claim(f"{label}: CL and V are among the parameters", {"CL", "V"} <= set(cell["parameters"]))
                claim(f"{label}: duplicate rate is derivations over tuples",
                      0.0 <= cell["duplicate_rate"] <= 1.0
                      and (cell["tuples_planned"] == 0 or abs(cell["duplicate_rate"] - cell["duplicate_derivations"] / cell["tuples_planned"]) < 1e-12))
                for entry in cell["npde"].values():
                    claim(f"{label}: an NPDE mean's SE is present iff two or more values", (entry.get("se") is not None) == (entry["n"] >= 2))
                for name in ("held_out_leader_not_worse", "held_out_best_is_truth", "truth_collapsed"):
                    claim(f"{label} {name}: denominator is planned", cell[name]["denominator"] == counts["planned"])
                if scenario.get("intended_use"):
                    claim(f"{label}: the truth's intended-use value is recorded", scenario["intended_use"].get("truth_value") is not None)
                for policy in policies:
                    p = cell["policies"][policy]
                    for name in ("false_inclusion", "overfit", "underfit", "preferred_equals_held_out_best"):
                        claim(f"{label} {policy} {name}: denominator is planned", p[name]["denominator"] == counts["planned"])
                    r = p["retained_intended_use"]
                    claim(f"{label} {policy}: retained-set rates over planned replicates",
                          r["truth_within_envelope"]["denominator"] == counts["planned"] and r["single_candidate"]["denominator"] == counts["planned"]
                          and r["truth_within_envelope"]["count"] <= r["replicates_with_a_set"] and r["single_candidate"]["count"] <= r["replicates_with_a_set"])
                    claim(f"{label} {policy}: the spread ratio's SE is present iff two or more values",
                          (r["spread_ratio"].get("se") is not None) == (r["spread_ratio"]["n"] >= 2))
                    claim(f"{label} {policy}: the confusion sums over the space's axes",
                          sorted(p["proposal_confusion"]) == sorted(scenario["space"]))
                    for row in cell["replicates"]:
                        o = row["policies"].get(policy)
                        if o is None:
                            continue
                        preferred = o["outcome"] == "preferred"
                        for axis, c in o["proposal_confusion"].items():
                            claim(f"{label} {policy} replicate {row['replicate']} {axis}: TP/FN/FP arithmetic",
                                  (c["tp"] in (0, 1) and c["fn"] == 1 - c["tp"] and c["fp"] <= len(scenario["space"][axis]) - 1) if preferred
                                  else (c["tp"], c["fp"], c["fn"]) == (0, 0, 0))
                        claim(f"{label} {policy} replicate {row['replicate']}: false inclusion is any FP",
                              o["false_inclusion"] == any(c["fp"] > 0 for c in o["proposal_confusion"].values()))
                        claim(f"{label} {policy} replicate {row['replicate']}: never both overfit and underfit, and an overfit is not exact",
                              not (o["overfit"] and o["underfit"]) and not (o["overfit"] and o["exact"]) and not (o["underfit"] and o["exact"]))
                        claim(f"{label} {policy} replicate {row['replicate']}: overfit or underfit only when preferred",
                              preferred or not (o["overfit"] or o["underfit"]))
                        claim(f"{label} {policy} replicate {row['replicate']}: held-out agreement only when preferred",
                              preferred or o.get("preferred_equals_held_out_best") is None)
                        spread = o.get("retained_intended_use")
                        claim(f"{label} {policy} replicate {row['replicate']}: a retained spread has a candidate and an ordered envelope",
                              spread is None or (spread["candidates"] >= 1 and spread["minimum"] <= spread["maximum"]))
            # Since the third amendment: an arm reported and not counted never moved a decision,
            # and the fold arms with an unconverged refit are those reported for it.
            for policy in policies:
                if not policy.startswith("population_screening_policy/"):
                    continue  # a baseline is not held to the arms and has none
                for row in cell["replicates"]:
                    outcome = row["policies"].get(policy)
                    if outcome is None or "arms_not_counted" not in outcome:
                        continue
                    not_counted = outcome["arms_not_counted"]
                    claim(f"{label} {policy} replicate {row['replicate']}: the fold arms with an unconverged refit are the fold arms reported for it",
                          not_counted.get("unconverged_refit", {}).get("subject_fold", 0) == row["fold_arms_with_unconverged_refit"])
                    claim(f"{label} {policy} replicate {row['replicate']}: only counted fold arms moved the decision",
                          outcome["transitions_by_arm_kind"].get("subject_fold", 0)
                          <= row["fold_arms"] - row["fold_arms_with_unconverged_refit"])
        for limit in scenario["limits"]:
            name = limit["limit"]
            if name.startswith("paired_information"):
                continue
            threshold = declared["limits"][name]
            claim(f"{scenario['id']} {limit['policy']} {name}: threshold is the protocol's", limit["threshold"] == threshold)
            if "floor" in name:
                expected = limit["value"] >= threshold
            else:
                expected = limit["value"] <= threshold
            claim(f"{scenario['id']} {limit['policy']} {name}: met is what the value says", limit["met"] == expected)
    claim("all_limits_met is the conjunction", study["all_limits_met"] == all(l["met"] for l in study["limits"]))
    if args.mode == "full":
        # The README's findings of the fifth full run (3ebe250f, archived as study_3ebe250f.json
        # when the third amendment was preregistered), held to that report.
        main = "population_screening_policy/1"
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        fifth = json.loads((layer / "reports" / "study_3ebe250f.json").read_text())
        claim("the archived fifth run is the run the third amendment followed",
              fifth["head"].startswith("3ebe250f") and fifth["protocol"]["request"]["max_iterations"] == 200
              and len(fifth["protocol"].get("amendments", [])) == 2)
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in fifth["scenarios"] for c in s["cells"]}
        unchanged = ("iv_truth_1cmt", "residual_truth_proportional", "iiv_truth_no_ka", "negative_3cmt_on_1cmt")
        claim("the geometric policy prefers nothing in the one-compartment, residual, IIV and negative scenarios",
              all(c["policies"][main]["preferred"]["count"] == 0 for (sid, _, _), c in cells.items() if sid in unchanged))
        claim("the geometric policy is indeterminate in at least 95% of every cell of iv_truth_1cmt, iiv_truth_no_ka and the negative challenge",
              all(c["policies"][main]["geometrically_indeterminate"]["rate"] >= 0.95
                  for (sid, _, _), c in cells.items() if sid in ("iv_truth_1cmt", "iiv_truth_no_ka", "negative_3cmt_on_1cmt")))
        claim("version 1 reaches plausible alternatives in 9, 8, 8, 7 and 4 of 20 of residual_truth_proportional and prefers nothing there",
              [cells[("residual_truth_proportional", i["subjects"], i["samples"])]["policies"][main]["plausible_alternatives"]["count"]
               for i in tier["information"]] == [9, 8, 8, 7, 4])
        six = [(12, 6), (24, 6), (48, 6)]
        v2 = "population_screening_policy/2"
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]
        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]
        # The third and fourth runs, archived, are the record of version 2's preregistration: the
        # fourth was the same screenings on folds the amended request had redrawn (the draws were
        # keyed by the request hash until the fifth run), and version 1 moved in 14 replicates.
        third = json.loads((layer / "reports" / "study_947c9691.json").read_text())
        fourth = json.loads((layer / "reports" / "study_cf975acf.json").read_text())
        by_cell = lambda report: {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c  # noqa: E731
                                 for s in report["scenarios"] for c in s["cells"]}
        third_cells, fourth_cells = by_cell(third), by_cell(fourth)
        claim("the archived third run is the run before version 2 was preregistered",
              third["head"].startswith("947c9691") and third["protocol"]["policies"] == [main, objective, rank])
        claim("the archived fourth run is the first with version 2, at the request's original budget of 40",
              fourth["head"].startswith("cf975acf") and v2 in fourth["protocol"]["policies"]
              and fourth["protocol"]["request"]["max_iterations"] == 40)
        claim("the truth candidate's main fit was the same in every replicate of the third and fourth runs",
              all(ra["truth_cl"] == rb["truth_cl"] and ra["truth_v"] == rb["truth_v"] and ra["truth_converged"] == rb["truth_converged"]
                  for key in cells for ra, rb in zip(third_cells[key]["replicates"], fourth_cells[key]["replicates"])))
        moved = [(key, ra["replicate"]) for key in cells
                 for ra, rb in zip(third_cells[key]["replicates"], fourth_cells[key]["replicates"])
                 if ra["policies"].get(main) != rb["policies"].get(main)]
        claim("version 1's decision moved in 14 of the 600 replicates between the third and fourth runs, each by a subject-fold arm",
              len(moved) == 14
              and all({third_cells[key]["replicates"][r]["policies"][main]["outcome"], fourth_cells[key]["replicates"][r]["policies"][main]["outcome"]}
                      == {"preferred", "geometrically_indeterminate"}
                      and "StabilityTransition" in third_cells[key]["replicates"][r]["policies"][main]["reasons"]
                      + fourth_cells[key]["replicates"][r]["policies"][main]["reasons"]
                      for key, r in moved))
        claim("the fourth run met 95 of its 120 limits, version 2 27 of 30, and missed the one-compartment floors and the two-compartment floor by one replicate",
              sum(l["met"] for l in fourth["limits"]) == 95
              and sum(l["met"] for l in fourth["limits"] if l["policy"] == v2) == 27
              and sorted((l["scenario"], l["limit"]) for l in fourth["limits"] if l["policy"] == v2 and not l["met"])
              == [("iv_truth_1cmt", "false_indeterminacy_ceiling_at_highest_information"),
                  ("iv_truth_1cmt", "recovery_floor_at_highest_information"),
                  ("iv_truth_2cmt", "recovery_floor_at_highest_information")])
        claim("in the fourth run the one-compartment superset's unconverged fit blocked version 2 in 10 replicates at 48 x 6",
              fourth_cells[("iv_truth_1cmt", 48, 6)]["policies"][v2]["reasons"].get("FitNotConverged", 0) == 10)
        # The fifth run: the second amendment (budget 200), the kernel's elimination eigenvalue and
        # the draws keyed by the data.
        one_compartment_truths = ("iv_truth_1cmt", "residual_truth_proportional", "iiv_truth_no_ka", "negative_3cmt_on_1cmt")
        claim("the truth candidate's main fit is the fourth run's in all but six replicates of the one-compartment truths (the budget), and moves in 198 of the 200 where the truth is two-compartment (the kernel's eigenvalue)",
              sum(1 for key in cells if key[0] in one_compartment_truths
                  for ra, rb in zip(fourth_cells[key]["replicates"], cells[key]["replicates"]) if ra["truth_cl"] != rb["truth_cl"]) == 6
              and sum(1 for key in cells if key[0] in ("iv_truth_2cmt", "tiny_peripheral_sparse")
                      for ra, rb in zip(fourth_cells[key]["replicates"], cells[key]["replicates"]) if ra["truth_cl"] != rb["truth_cl"]) == 198)
        by_policy = {}
        for l in fifth["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 2 meets every one of its 30 limits; version 1 21, objective-only 26, rank-only 24: 101 of 120",
              [sum(l["met"] for l in by_policy[p]) for p in (main, v2, objective, rank)] == [21, 30, 26, 24]
              and all(len(by_policy[p]) == 30 for p in (main, v2, objective, rank)) and sum(l["met"] for l in fifth["limits"]) == 101)
        claim("version 2 is never falsely certain anywhere",
              all(c["policies"][v2]["false_certainty"]["count"] == 0 for c in cells.values()))
        claim("version 2's false certainty is no higher than objective-only's on every scenario",
              all(max(c["policies"][v2]["false_certainty"]["rate"] for c in s["cells"])
                  <= max(c["policies"][objective]["false_certainty"]["rate"] for c in s["cells"]) for s in fifth["scenarios"]))
        claim("version 2 meets the protocol's graduation criterion and no other policy does",
              all(l["met"] for l in by_policy[v2]) and not any(all(l["met"] for l in by_policy[p]) for p in (main, objective, rank)))
        claim("the report's all_limits_met is false: the limits hold every listed policy, and version 1 and the baselines miss some",
              not fifth["all_limits_met"])
        claim("version 2 recovers the one-compartment truth in 5, 17, 8, 19 and 20 of 20",
              counts("iv_truth_1cmt", v2, "recovery") == [5, 17, 8, 19, 20])
        claim("at 48 x 6 version 2 prefers the one-compartment truth in every replicate, with no reason left",
              cells[("iv_truth_1cmt", 48, 6)]["policies"][v2]["reasons"] == {})
        claim("version 2 recovers the two-compartment truth in 0, 7, 0, 10 and 13 of 20, identically to version 1 in every replicate",
              counts("iv_truth_2cmt", v2, "recovery") == [0, 7, 0, 10, 13]
              and all(all(r["policies"][main][k] == r["policies"][v2][k] for k in ("outcome", "preferred", "retained", "reasons", "recovered"))
                      for key, c in cells.items() if key[0] == "iv_truth_2cmt" for r in c["replicates"]))
        claim("the two-compartment truth is preferred only where it is admissible, and it is admissible in 10, 10 and 13 of the six-sample replicates and never at three",
              all(cells[("iv_truth_2cmt", n, k)]["policies"][p]["preferred"]["count"]
                  <= cells[("iv_truth_2cmt", n, k)]["truth_passes_all_gates"]["count"] for n, k in six for p in (main, v2))
              and [cells[("iv_truth_2cmt", n, 6)]["truth_passes_all_gates"]["count"] for n in (12, 24, 48)] == [10, 10, 13]
              and all(cells[("iv_truth_2cmt", n, 3)]["truth_passes_all_gates"]["count"] == 0 for n in (12, 24)))
        claim("version 2 recovers the no-IIV-on-Ka truth in 3, 17, 11, 15 and 18 of 20",
              counts("iiv_truth_no_ka", v2, "recovery") == [3, 17, 11, 15, 18])
        claim("version 2 recovers the proportional-error truth in 4, 11, 8, 9 and 11 of 20, with the additive candidate a plausible alternative in 12, 7, 6, 9 and 6",
              counts("residual_truth_proportional", v2, "recovery") == [4, 11, 8, 9, 11]
              and counts("residual_truth_proportional", v2, "plausible_alternatives") == [12, 7, 6, 9, 6])
        claim("version 2 never prefers a single candidate in the ambiguous scenario and is class-or-indeterminate in every replicate",
              counts("tiny_peripheral_sparse", v2, "false_certainty") == [0] * 5
              and counts("tiny_peripheral_sparse", v2, "class_or_indeterminate") == [20] * 5)
        claim("version 1 prefers the class on one passing member in 7, 19, 13, 20 and 20 of the ambiguous scenario's replicates, all but one false certainty",
              counts("tiny_peripheral_sparse", main, "preferred") == [7, 19, 13, 20, 20]
              and counts("tiny_peripheral_sparse", main, "false_certainty") == [7, 18, 13, 20, 20])
        claim("version 2 prefers the one-compartment truth of the negative challenge in 0, 4, 0, 3 and 10 of 20 and never the three-compartment candidate",
              counts("negative_3cmt_on_1cmt", v2, "recovery") == [0, 4, 0, 3, 10]
              and counts("negative_3cmt_on_1cmt", v2, "three_compartment_preferred") == [0] * 5)
        claim("objective-only prefers the three-compartment candidate once, at 24 x 3, within its ceiling",
              counts("negative_3cmt_on_1cmt", objective, "three_compartment_preferred") == [0, 0, 1, 0, 0]
              and all(l["met"] for l in by_policy[objective] if l["scenario"] == "negative_3cmt_on_1cmt"))
        claim("version 1 prefers nothing in the one-compartment, residual, IIV and negative scenarios",
              all(c["policies"][main]["preferred"]["count"] == 0 for (sid, _, _), c in cells.items() if sid in one_compartment_truths))
        claim("no replicate failed", all(c["counts"]["failed"] == 0 for c in cells.values()))
        claim("objective-only recovers iv_truth_2cmt in at least 90% at 48 x 6 and 60% at 12 x 3, and never iv_truth_1cmt",
              cells[("iv_truth_2cmt", 48, 6)]["policies"][objective]["recovery"]["rate"] >= 0.9
              and cells[("iv_truth_2cmt", 12, 3)]["policies"][objective]["recovery"]["rate"] >= 0.6
              and all(cells[("iv_truth_1cmt", i["subjects"], i["samples"])]["policies"][objective]["recovery"]["count"] == 0
                      for i in tier["information"]))
        claim("rank-only recovers iv_truth_1cmt in every replicate and is falsely certain in 95 to 100% of the ambiguous scenario's",
              all(cells[("iv_truth_1cmt", i["subjects"], i["samples"])]["policies"][rank]["recovery"]["rate"] == 1.0
                  for i in tier["information"])
              and all(cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][rank]["false_certainty"]["rate"] >= 0.95
                      for i in tier["information"]))
        claim("the one-compartment truth is admissible in every six-sample replicate",
              all(cells[("iv_truth_1cmt", n, 6)]["truth_passes_all_gates"]["rate"] == 1.0 for n in (12, 24, 48)))
        claim("the tiny-peripheral truth is never locally identified at three samples",
              all(cells[("tiny_peripheral_sparse", n, 3)]["truth_locally_identified"]["count"] == 0 for n in (12, 24)))
        by_kind = {}
        for c in cells.values():
            for kind, n in c["policies"][v2]["transitions_by_arm_kind"].items():
                by_kind[kind] = by_kind.get(kind, 0) + n
        claim("the arms that moved a preferred decision of version 2 are 77 subject-fold arms and 3 multistart arms, of no other kind",
              by_kind == {"subject_fold": 77, "multistart": 3})
        claim("52 of those subject-fold arms had an unconverged training refit: every one of the one-compartment scenario's 7, 35 of the negative challenge's 45",
              sum(c["policies"][v2]["fold_transitions_with_unconverged_refit"] for c in cells.values()) == 52
              and sum(c["policies"][v2]["fold_transitions_with_unconverged_refit"] for key, c in cells.items() if key[0] == "iv_truth_1cmt") == 7
              and sum(c["policies"][v2]["transitions_by_arm_kind"].get("subject_fold", 0) for key, c in cells.items() if key[0] == "iv_truth_1cmt") == 7
              and sum(c["policies"][v2]["fold_transitions_with_unconverged_refit"] for key, c in cells.items() if key[0] == "negative_3cmt_on_1cmt") == 35
              and sum(c["policies"][v2]["transitions_by_arm_kind"].get("subject_fold", 0) for key, c in cells.items() if key[0] == "negative_3cmt_on_1cmt") == 45)
        claim("the negative challenge's three-compartment training refit does not converge in 20 to 30 of each cell's 40 subject-fold arms",
              all(20 <= c["fold_arms_with_unconverged_refit"] <= 30 and c["fold_arms"] == 40
                  for key, c in cells.items() if key[0] == "negative_3cmt_on_1cmt"))
    if args.mode == "full" and len(study["protocol"].get("amendments", [])) == 6:
        # The seventh full run (the third to sixth amendments, after the mammillary kernel's
        # arrowhead decomposition): what the README's findings state. The sixth run, on the old
        # kernel, is kept as study_1f84d892.json.
        v2 = "population_screening_policy/2"
        main = "population_screening_policy/1"
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in study["scenarios"] for c in s["cells"]}
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]
        original = ("iv_truth_1cmt", "iv_truth_2cmt", "residual_truth_proportional", "iiv_truth_no_ka",
                    "tiny_peripheral_sparse", "negative_3cmt_on_1cmt")

        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]
        by_policy = {}
        for l in study["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 2 meets 44 of its 47 limits, version 1 30, objective-only 40, rank-only 35: 149 of 188",
              [sum(l["met"] for l in by_policy[p]) for p in (main, v2, objective, rank)] == [30, 44, 40, 35]
              and sum(l["met"] for l in study["limits"]) == 149 and len(study["limits"]) == 188)
        claim("version 2 meets every limit of the six earlier scenarios and misses three of the seventeen new ones",
              all(l["met"] for l in by_policy[v2] if l["scenario"] in original)
              and sorted((l["scenario"], l["limit"]) for l in by_policy[v2] if not l["met"])
              == [("deep_peripheral_extrapolation", "intended_use_truth_within_retained_envelope_floor_at_highest_information"),
                  ("iiv_v_vs_proportional_sparse", "false_certainty_ceiling"),
                  ("iiv_v_vs_proportional_sparse", "recovery_floor_at_highest_information")])
        claim("version 2's false certainty exceeds objective-only's on the V-variance scenario alone, so it stays experimental",
              [s["id"] for s in study["scenarios"]
               if max(c["policies"][v2]["false_certainty"]["rate"] for c in s["cells"])
               > max(c["policies"][objective]["false_certainty"]["rate"] for c in s["cells"])] == ["iiv_v_vs_proportional_sparse"])
        fifth = json.loads((layer / "reports" / "study_3ebe250f.json").read_text())
        sixth = json.loads((layer / "reports" / "study_1f84d892.json").read_text())
        by_key = lambda report: {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c  # noqa: E731
                                 for s in report["scenarios"] for c in s["cells"]}
        fifth_cells, sixth_cells = by_key(fifth), by_key(sixth)
        sixth_counts = lambda scenario, policy, name: [sixth_cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]  # noqa: E731
        claim("the archived sixth run is the run before the kernel's arrowhead decomposition, under the same six amendments",
              sixth["head"].startswith("1f84d892") and len(sixth["protocol"].get("amendments", [])) == 6)
        claim("in the sixth run the truth candidate's main fit was the fifth run's in every replicate of the six earlier scenarios",
              all(ra["truth_cl"] == rb["truth_cl"] and ra["truth_v"] == rb["truth_v"] and ra["truth_converged"] == rb["truth_converged"]
                  for key in fifth_cells for ra, rb in zip(fifth_cells[key]["replicates"], sixth_cells[key]["replicates"])))
        claim("the sixth run's fold-arm release: one-compartment 6, 19, 10, 20, 20; two-compartment 0, 10, 0, 10, 13; negative 3, 12, 5, 8, 17; 342 fold arms not counted",
              sixth_counts("iv_truth_1cmt", v2, "recovery") == [6, 19, 10, 20, 20]
              and sixth_counts("iv_truth_2cmt", v2, "recovery") == [0, 10, 0, 10, 13]
              and sixth_counts("negative_3cmt_on_1cmt", v2, "recovery") == [3, 12, 5, 8, 17]
              and sum(c["policies"][v2]["arms_not_counted"].get("unconverged_refit", {}).get("subject_fold", 0) for c in sixth_cells.values()) == 342)
        two_compartment = ("iv_truth_2cmt", "tiny_peripheral_sparse", "deep_peripheral_extrapolation")
        moved = lambda keep: sum(1 for key in cells if (key[0] in two_compartment) == keep  # noqa: E731
                                 for ra, rb in zip(sixth_cells[key]["replicates"], cells[key]["replicates"]) if ra["truth_cl"] != rb["truth_cl"])
        claim("the truth candidate's main fit is the sixth run's in every replicate whose truth has no peripheral, and moves in 298 of the 300 whose truth has one",
              moved(False) == 0 and moved(True) == 298)
        claim("the seventh run: one-compartment 6, 18, 10, 19, 20; two-compartment 0, 10, 0, 10, 13; residual 4, 11, 8, 9, 12; IIV 5, 17, 14, 15, 18; negative 7, 19, 11, 13, 18",
              counts("iv_truth_1cmt", v2, "recovery") == [6, 18, 10, 19, 20]
              and counts("iv_truth_2cmt", v2, "recovery") == [0, 10, 0, 10, 13]
              and counts("residual_truth_proportional", v2, "recovery") == [4, 11, 8, 9, 12]
              and counts("iiv_truth_no_ka", v2, "recovery") == [5, 17, 14, 15, 18]
              and counts("negative_3cmt_on_1cmt", v2, "recovery") == [7, 19, 11, 13, 18])
        claim("the negative challenge's subject-fold arms with an unconverged refit fall from 20 to 30 per cell to 11, 9, 11, 5 and 2",
              all(20 <= sixth_cells[("negative_3cmt_on_1cmt", n, k)]["fold_arms_with_unconverged_refit"] <= 30 for n, k in levels)
              and [cells[("negative_3cmt_on_1cmt", n, k)]["fold_arms_with_unconverged_refit"] for n, k in levels] == [11, 9, 11, 5, 2])
        not_counted = sum(c["policies"][v2]["arms_not_counted"].get("unconverged_refit", {}).get("subject_fold", 0) for c in cells.values())
        moved = {}
        for c in cells.values():
            for kind, n in c["policies"][v2]["transitions_by_arm_kind"].items():
                moved[kind] = moved.get(kind, 0) + n
        claim("255 of the 2000 subject-fold arms are reported and not counted; 28 subject-fold and 2 multistart arms still move a preferred decision of version 2",
              not_counted == 255 and sum(c["fold_arms"] for c in cells.values()) == 2000 and moved == {"subject_fold": 28, "multistart": 2})
        claim("transit: version 2 recovers 0, 18, 0, 20, 20 with zero false certainty; nothing passes the gates at three samples; objective-only 4, 20, 1, 20, 20; rank-only falsely certain in 10 and 13 at three samples",
              counts("absorption_truth_transit", v2, "recovery") == [0, 18, 0, 20, 20]
              and counts("absorption_truth_transit", v2, "false_certainty") == [0] * 5
              and all(cells[("absorption_truth_transit", n, 3)]["policies"][v2]["reasons"] == {"NoCandidatePassedGates": 20} for n in (12, 24))
              and [cells[("absorption_truth_transit", n, 3)]["truth_converged"]["count"] for n in (12, 24)] == [4, 1]
              and counts("absorption_truth_transit", objective, "recovery") == [4, 20, 1, 20, 20]
              and counts("absorption_truth_transit", rank, "false_certainty") == [10, 0, 13, 0, 0])
        claim("weak Ka variance: version 2 class-or-indeterminate everywhere with the class in 0, 7, 0, 12, 11 and zero false certainty; version 1 falsely certain in 12, 13, 14, 8, 9; objective-only in 4, 0, 2, 0, 0; rank-only once",
              counts("weak_iiv_ka_near_boundary", v2, "class_or_indeterminate") == [20] * 5
              and counts("weak_iiv_ka_near_boundary", v2, "recovery") == [0, 7, 0, 12, 11]
              and counts("weak_iiv_ka_near_boundary", v2, "false_certainty") == [0] * 5
              and counts("weak_iiv_ka_near_boundary", main, "false_certainty") == [12, 13, 14, 8, 9]
              and counts("weak_iiv_ka_near_boundary", objective, "false_certainty") == [4, 0, 2, 0, 0]
              and counts("weak_iiv_ka_near_boundary", rank, "false_certainty") == [1, 0, 0, 0, 0])
        ka = cells[("weak_iiv_ka_near_boundary", 48, 6)]["parameters"]["omega_variance[ETA_KA]"]
        claim("the Ka variance at 48 x 6: bias -0.0003, RMSE 0.0105, collapsed in 6 of 20",
              abs(ka["bias"] + 0.0003) < 5e-5 and abs(ka["rmse"] - 0.0105) < 5e-5 and ka["collapsed"]["count"] == 6)
        claim("V variance vs proportional: class in 11, 14, 14 where declared with zero false certainty; at 24 x 6 and 48 x 6 preferred 5, 6, plausible 8, 10, indeterminate 7, 4; truth recovered 2, 5; no-IIV-on-V alone in 3, 1; objective-only 15, 18",
              counts("iiv_v_vs_proportional_sparse", v2, "recovery")[:3] == [11, 14, 14]
              and counts("iiv_v_vs_proportional_sparse", v2, "false_certainty") == [0, 0, 0, 3, 1]
              and counts("iiv_v_vs_proportional_sparse", v2, "preferred")[3:] == [5, 6]
              and counts("iiv_v_vs_proportional_sparse", v2, "plausible_alternatives")[3:] == [8, 10]
              and counts("iiv_v_vs_proportional_sparse", v2, "geometrically_indeterminate")[3:] == [7, 4]
              and counts("iiv_v_vs_proportional_sparse", v2, "recovery")[3:] == [2, 5]
              and counts("iiv_v_vs_proportional_sparse", objective, "recovery")[3:] == [15, 18])
        deep = "deep_peripheral_extrapolation"
        claim("deep peripheral: version 2 class-or-indeterminate everywhere with zero false certainty; the truth fails the rank gate in every replicate; the envelope holds the 72 h truth in 0 (v2), 6 (objective-only, which prefers the two-compartment candidate in all 20 at 48 x 6), 0 and 0 of 20; objective-only falsely certain in 3, 1, 1, 0, 0",
              counts(deep, v2, "class_or_indeterminate") == [20] * 5 and counts(deep, v2, "false_certainty") == [0] * 5
              and all(c["truth_failed_gate_counts"].get("expected_information_full_rank", 0) == 20 for key, c in cells.items() if key[0] == deep)
              and [cells[(deep, 48, 6)]["policies"][p]["retained_intended_use"]["truth_within_envelope"]["count"] for p in (v2, objective, main, rank)] == [0, 6, 0, 0]
              and cells[(deep, 48, 6)]["policies"][objective]["recovery"]["count"] == 20
              and counts(deep, objective, "false_certainty") == [3, 1, 1, 0, 0]
              and all(not l["met"] for l in study["limits"] if l["scenario"] == deep and l["limit"].startswith("intended_use")))
        fit = cells[(deep, 48, 6)]["intended_use_truth_fit"]
        truth_values = sorted(r["truth_fit_intended_use"] for r in cells[(deep, 48, 6)]["replicates"])
        claim("the two-compartment fit's own 72 h prediction is below 1e-4 in 10 of 20 and between 0.0027 and 0.012 in the rest, bias -0.0028, RMSE 0.0048, against 0.0061",
              sum(1 for v in truth_values if v < 1e-4) == 10 and 0.0027 <= truth_values[10] and truth_values[-1] <= 0.0122
              and abs(fit["bias"] + 0.0028) < 5e-5 and abs(fit["rmse"] - 0.0048) < 5e-5 and abs(fit["truth"] - 0.0061) < 5e-5)
        claim("the earlier scenarios decide as on the fifth run: additive plausible in 12, 7, 6, 9, 6; version 1 falsely certain on the ambiguous scenario in 8, 18, 14, 20, 20; no three-compartment preference under either version, objective-only once at 24 x 3; no replicate failed",
              counts("residual_truth_proportional", v2, "plausible_alternatives") == [12, 7, 6, 9, 6]
              and counts("tiny_peripheral_sparse", main, "false_certainty") == [8, 18, 14, 20, 20]
              and counts("tiny_peripheral_sparse", v2, "false_certainty") == [0] * 5
              and counts("negative_3cmt_on_1cmt", v2, "three_compartment_preferred") == [0] * 5
              and counts("negative_3cmt_on_1cmt", main, "three_compartment_preferred") == [0] * 5
              and counts("negative_3cmt_on_1cmt", objective, "three_compartment_preferred") == [0, 0, 1, 0, 0]
              and all(c["counts"]["failed"] == 0 for c in cells.values()))
    if args.mode == "full":
        # The fit-budget ladder behind the second amendment (`screening_budget_ladder.py`): what the
        # amendment's text says of it, held to its report.
        ladder_path = layer / "reports" / "budget_ladder.json"
        claim("the fit-budget ladder's report is checked in beside the full campaign", ladder_path.exists())
        if ladder_path.exists():
            ladder = json.loads(ladder_path.read_text())
            claim("the ladder is stamped", "head" in ladder and "working_tree_dirty" in ladder)
            claim("the ladder's budgets are 40, 100, 200 and 400 at 48 x 6 with 20 replicates",
                  ladder["budgets"] == [40, 100, 200, 400] and ladder["information"] == {"subjects": 48, "samples": 6}
                  and ladder["replicates"] == 20)
            claim("the ladder's campaign budget is the protocol's request budget",
                  ladder["campaign_budget"] == protocol["request"]["max_iterations"])
            amendment = next((a for a in protocol.get("amendments", []) if "request" in a), None)
            claim("the second amendment raised the budget from 40 to 200",
                  amendment is not None and amendment["request"] == {"max_iterations": {"from": 40, "to": 200}})

            def extension(scenario, mechanism, budget):
                cell = next(c for c in next(s for s in ladder["scenarios"] if s["id"] == scenario)["cells"] if c["budget"] == budget)
                return next(e["summary"] for e in cell["extensions"] if mechanism in e["mechanisms"].values())
            claim("the two-compartment superset of the one-compartment truth meets the converged gate in 11, 20, 20 and 20 of 20",
                  [extension("iv_truth_1cmt", "two_compartment", b)["meets_gate"] for b in ladder["budgets"]] == [11, 20, 20, 20])
            claim("the one-compartment truth's own fit is byte-identical across the budgets",
                  next(s for s in ladder["scenarios"] if s["id"] == "iv_truth_1cmt")["truth_fit_identical_across_budgets"])
            claim("the full-IIV superset of the no-IIV-on-Ka truth converges in every replicate at every budget",
                  all(extension("iiv_truth_no_ka", "base", b)["converged"] == 20 for b in ladder["budgets"]))
            claim("the negative challenge's two-compartment candidate converges in 11, 18, 20 and 20 of 20",
                  [extension("negative_3cmt_on_1cmt", "two_compartment", b)["converged"] for b in ladder["budgets"]] == [11, 18, 20, 20])
            claim("the negative challenge's three-compartment candidate converges in 2, 16, 17 and 17 of 20: three stop short at 200 and at 400",
                  [extension("negative_3cmt_on_1cmt", "three_compartment", b)["converged"] for b in ladder["budgets"]] == [2, 16, 17, 17])
            claim("every unconverged three-compartment fit at 200 and 400 stopped at the trust region's collapse",
                  all(set(extension("negative_3cmt_on_1cmt", "three_compartment", b).get("unconverged_stops", {})) <= {"trust-region-collapsed"}
                      for b in (200, 400)))
            claim("200 is the smallest budget at which every extension the ladder could converge converges",
                  all(extension(s, m, 200)["converged"] == 20 for s, m in
                      (("iv_truth_1cmt", "two_compartment"), ("iiv_truth_no_ka", "base"), ("negative_3cmt_on_1cmt", "two_compartment"),
                       ("residual_truth_proportional", "base"), ("residual_truth_proportional", "additive_normal")))
                  and extension("negative_3cmt_on_1cmt", "two_compartment", 100)["converged"] < 20)
    # The design checks behind the fifth amendment's declared classes, where the report is in.
    check_path = layer / "reports" / "design_check.json"
    if check_path.exists():
        check = json.loads(check_path.read_text())
        claim("the design-check report is stamped", "head" in check and "working_tree_dirty" in check)
        by_id = {s["id"]: s for s in protocol["scenarios"]}
        for scenario in check["scenarios"]:
            declared = by_id[scenario["id"]].get("equivalence_class")
            claim(f"{scenario['id']}: the design check names the protocol's class",
                  scenario["equivalence_class"] == (None if declared is None else declared["id"])
                  and scenario["declared_at"] == (None if declared is None else declared.get("declared_at")))
            claim(f"{scenario['id']}: every cell of the full tier is checked",
                  [c["information"] for c in scenario["cells"]] == protocol["tiers"]["full"]["information"])
            claim(f"{scenario['id']}: the declaration follows the recorded rule",
                  scenario["declaration_follows_rule"] and all(c["declaration_follows_rule"] for c in scenario["cells"]))
    if args.mode == "full" and len(study["protocol"].get("amendments", [])) == 10:
        # The eighth full run (the seventh to tenth amendments): what the README's findings state.
        # The seventh run is kept as study_35d7dce9.json.
        v3, v2, v1 = (f"population_screening_policy/{n}" for n in (3, 2, 1))
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in study["scenarios"] for c in s["cells"]}
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]

        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]
        by_policy = {}
        for l in study["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 3 meets 82 of its 86 limits, version 2 81, version 1 63, objective-only 77, rank-only 69",
              [sum(l["met"] for l in by_policy[p]) for p in (v3, v2, v1, objective, rank)] == [82, 81, 63, 77, 69]
              and all(len(by_policy[p]) == 86 for p in (v3, v2, v1, objective, rank)))
        claim("version 3's four misses: the V-variance scenario's recovery floor and false-certainty ceiling, the strong covariate's recovery floor, the deep peripheral's envelope",
              sorted((l["scenario"], l["limit"]) for l in by_policy[v3] if not l["met"])
              == [("covariate_wt_on_cl", "recovery_floor_at_highest_information"),
                  ("deep_peripheral_extrapolation", "intended_use_truth_within_retained_envelope_floor_at_highest_information"),
                  ("iiv_v_vs_proportional_sparse", "false_certainty_ceiling"),
                  ("iiv_v_vs_proportional_sparse", "recovery_floor_at_highest_information")])
        claim("no policy graduates under the declared criterion or under every limit",
              study["graduation"]["criterion"] == {"limits": "attainable", "false_certainty_reference": objective}
              and not any(g["graduates"] for key in ("under_declared_criterion", "under_every_limit") for g in study["graduation"][key]))
        claim("under the declared criterion the deep peripheral's envelope is the one limit not counted, met by no policy",
              all(g["limits_counted"] == 85 for g in study["graduation"]["under_declared_criterion"])
              and not any(l["met"] for l in study["limits"]
                          if l["scenario"] == "deep_peripheral_extrapolation" and l["limit"].startswith("intended_use")))
        worst = lambda policy, sid: max(cells[(sid, n, k)]["policies"][policy]["false_certainty"]["rate"] for n, k in levels)  # noqa: E731
        claim("version 3's false certainty exceeds objective-only's on three nested scenarios, each a weak extension: the V variance, the strong covariate, the weak occasion variance",
              sorted(s["id"] for s in study["scenarios"] if worst(v3, s["id"]) > worst(objective, s["id"]))
              == ["covariate_wt_on_cl", "iiv_v_vs_proportional_sparse", "iiv_vs_iov_sparse"])
        seventh = json.loads((layer / "reports" / "study_35d7dce9.json").read_text())
        seventh_cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                         for s in seventh["scenarios"] for c in s["cells"]}
        claim("the archived seventh run is the run before the seventh to tenth amendments",
              seventh["head"].startswith("35d7dce9") and len(seventh["protocol"].get("amendments", [])) == 6)
        claim("on the ten earlier scenarios every truth fit and every version 2 decision is the seventh run's",
              all(ra["truth_cl"] == rb["truth_cl"] and ra["truth_v"] == rb["truth_v"]
                  and ra["policies"][v2]["outcome"] == rb["policies"][v2]["outcome"]
                  for key in seventh_cells for ra, rb in zip(seventh_cells[key]["replicates"], cells[key]["replicates"])))
        claim("version 3 recovers the proportional error in 0, 18, 10, 18, 18 (version 2 4, 11, 8, 9, 12)",
              counts("residual_truth_proportional", v3, "recovery") == [0, 18, 10, 18, 18]
              and counts("residual_truth_proportional", v2, "recovery") == [4, 11, 8, 9, 12])
        claim("the V variance: version 3's plausible alternatives at 24 x 6 and 48 x 6 fall from 8 and 10 to 1 and 0, its stability transitions rise",
              counts("iiv_v_vs_proportional_sparse", v2, "plausible_alternatives")[3:] == [8, 10]
              and counts("iiv_v_vs_proportional_sparse", v3, "plausible_alternatives")[3:] == [1, 0]
              and counts("iiv_v_vs_proportional_sparse", v3, "recovery") == [11, 14, 14, 2, 7]
              and counts("iiv_v_vs_proportional_sparse", v3, "false_certainty") == [0, 0, 0, 3, 1]
              and cells[("iiv_v_vs_proportional_sparse", 48, 6)]["policies"][v3]["transitions_by_arm_kind"] == {"subject_fold": 11})
        claim("inter-occasion variability: version 3 recovers the lumped truth in 16, 20, 20, 20, 20 and the occasion block in every replicate (version 2 5, 18, 17, 17, 19 and 5, 14, 13, 20, 20)",
              counts("iov_cl_lumped", v3, "recovery") == [16, 20, 20, 20, 20]
              and counts("iov_cl_occasion", v3, "recovery") == [20] * 5
              and counts("iov_cl_lumped", v2, "recovery") == [5, 18, 17, 17, 19]
              and counts("iov_cl_occasion", v2, "recovery") == [5, 14, 13, 20, 20])
        claim("the weak occasion variance: version 3 7, 19, 11, 20, 20, version 2 1, 8, 1, 11, 11",
              counts("iiv_vs_iov_sparse", v3, "recovery") == [7, 19, 11, 20, 20]
              and counts("iiv_vs_iov_sparse", v2, "recovery") == [1, 8, 1, 11, 11])
        claim("the strong covariate: version 3 0, 20, 1, 2, 7 with every 48 x 6 indeterminacy a subject-fold transition; objective-only 6, 20, 13, 13, 19",
              counts("covariate_wt_on_cl", v3, "recovery") == [0, 20, 1, 2, 7]
              and counts("covariate_wt_on_cl", objective, "recovery") == [6, 20, 13, 13, 19]
              and cells[("covariate_wt_on_cl", 48, 6)]["policies"][v3]["reasons"] == {"StabilityTransition": 12})
        claim("censoring: version 3 recovers the one-compartment truth in 10, 18, 10, 16, 20 with no false certainty",
              counts("blq_censored_1cmt", v3, "recovery") == [10, 18, 10, 16, 20]
              and counts("blq_censored_1cmt", v3, "false_certainty") == [0] * 5)
        claim("the loop and the peripheral are never one preferred candidate under version 3; objective-only prefers one in 4, 0, 4, 2, 1",
              counts("recirculation_vs_peripheral_iv", v3, "false_certainty") == [0] * 5
              and counts("recirculation_vs_peripheral_iv", v3, "class_or_indeterminate") == [20] * 5
              and counts("recirculation_vs_peripheral_iv", objective, "false_certainty") == [4, 0, 4, 2, 1])
        claim("the loop is never preferred on one-compartment data by any geometric version",
              all(c["policies"][p]["negative_candidate_preferred"]["count"] == 0
                  for (sid, _, _), c in cells.items() if sid == "recirculation_negative_1cmt" for p in (v1, v2, v3)))
        claim("no replicate failed", all(c["counts"]["failed"] == 0 for c in cells.values()))
    if args.mode == "full" and len(study["protocol"].get("amendments", [])) == 13:
        # The ninth full run (version 4 at contradiction_only, the thirteenth amendment): what the
        # README's findings state. The eighth run is kept as study_88548415.json.
        v4, v3, v2, v1 = (f"population_screening_policy/{n}" for n in (4, 3, 2, 1))
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in study["scenarios"] for c in s["cells"]}
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]

        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]

        def total(policy, name):
            return sum(c["policies"][policy][name]["count"] for c in cells.values())
        by_policy = {}
        for l in study["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 4 meets 83 of its 86 limits, version 3 82, version 2 81, version 1 63, objective-only 77, rank-only 69",
              [sum(l["met"] for l in by_policy[p]) for p in (v4, v3, v2, v1, objective, rank)] == [83, 82, 81, 63, 77, 69]
              and all(len(by_policy[p]) == 86 for p in (v4, v3, v2, v1, objective, rank)))
        claim("version 4's three misses: the false-certainty ceilings of the V variance and the strong covariate, and the deep peripheral's envelope",
              sorted((l["scenario"], l["limit"]) for l in by_policy[v4] if not l["met"])
              == [("covariate_wt_on_cl", "false_certainty_ceiling"),
                  ("deep_peripheral_extrapolation", "intended_use_truth_within_retained_envelope_floor_at_highest_information"),
                  ("iiv_v_vs_proportional_sparse", "false_certainty_ceiling")])
        claim("under the declared criterion version 4 meets 83 of the 85 counted limits and no policy graduates",
              study["graduation"]["criterion"] == {"limits": "attainable", "false_certainty": "preregistered_ceilings",
                                                   "false_certainty_reported_against": objective}
              and {g["policy"]: (g["limits_met"], g["limits_counted"]) for g in study["graduation"]["under_declared_criterion"]}[v4] == (83, 85)
              and not any(g["graduates"] for key in ("under_declared_criterion", "under_every_limit") for g in study["graduation"][key]))
        claim("each of version 4's two counted misses is 3 of 20 in one cell against a ceiling of 2",
              max(counts("iiv_v_vs_proportional_sparse", v4, "false_certainty")) == 3
              and max(counts("covariate_wt_on_cl", v4, "false_certainty")) == 3)
        claim("version 4 recovers the V variance in 11, 14, 14, 12, 18 (version 3 11, 14, 14, 2, 7) with the same false certainties, 0, 0, 0, 3, 1",
              counts("iiv_v_vs_proportional_sparse", v4, "recovery") == [11, 14, 14, 12, 18]
              and counts("iiv_v_vs_proportional_sparse", v3, "recovery") == [11, 14, 14, 2, 7]
              and counts("iiv_v_vs_proportional_sparse", v4, "false_certainty") == counts("iiv_v_vs_proportional_sparse", v3, "false_certainty") == [0, 0, 0, 3, 1])
        claim("version 4 recovers the strong covariate in 2, 20, 10, 13, 19 (version 3 0, 20, 1, 2, 7; objective-only 6, 20, 13, 13, 19), one more false certainty at 12 x 3",
              counts("covariate_wt_on_cl", v4, "recovery") == [2, 20, 10, 13, 19]
              and counts("covariate_wt_on_cl", v3, "recovery") == [0, 20, 1, 2, 7]
              and counts("covariate_wt_on_cl", objective, "recovery") == [6, 20, 13, 13, 19]
              and counts("covariate_wt_on_cl", v4, "false_certainty") == [3, 0, 2, 1, 0]
              and counts("covariate_wt_on_cl", v3, "false_certainty") == [2, 0, 2, 1, 0])
        claim("the weak occasion variance: version 4 14, 19, 20, 20, 20 against version 3's 7, 19, 11, 20, 20",
              counts("iiv_vs_iov_sparse", v4, "recovery") == [14, 19, 20, 20, 20]
              and counts("iiv_vs_iov_sparse", v3, "recovery") == [7, 19, 11, 20, 20])
        claim("over every cell version 4 recovers the truth 1054 times with 12 false certainties and 316 false indeterminacies (version 3 959, 10, 413; objective-only 1094, 43, 159)",
              [(total(p, "recovery"), total(p, "false_certainty"), total(p, "false_indeterminacy")) for p in (v4, v3, objective)]
              == [(1054, 12, 316), (959, 10, 413), (1094, 43, 159)])
        eighth = json.loads((layer / "reports" / "study_88548415.json").read_text())
        eighth_cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                        for s in eighth["scenarios"] for c in s["cells"]}
        claim("the archived eighth run is the run before the eleventh to thirteenth amendments",
              eighth["head"].startswith("88548415") and len(eighth["protocol"].get("amendments", [])) == 10)
        claim("every policy but version 4 decides every replicate as in the eighth run",
              all(ra["policies"][p] == rb["policies"][p] for p in (v3, v2, v1, objective, rank)
                  for key in eighth_cells for ra, rb in zip(eighth_cells[key]["replicates"], cells[key]["replicates"])))
        claim("versions 3 and 4 decide 97 replicates differently",
              sum(1 for c in cells.values() for r in c["replicates"]
                  if (r["policies"][v4]["outcome"], r["policies"][v4]["retained"]) != (r["policies"][v3]["outcome"], r["policies"][v3]["retained"])) == 97)
        claim("no replicate failed", all(c["counts"]["failed"] == 0 for c in cells.values()))
    # The sixteenth and seventeenth amendments add the screen and pilot_v6 tiers and change nothing
    # the full tier runs, so a full run under them is the tenth's protocol (the eleventh, issue #330).
    tenth_protocol = len(study["protocol"].get("amendments", [])) in (15, 17)
    if args.mode == "full" and tenth_protocol:
        # The tenth and eleventh full runs (version 5 at nested_extension_band 1, the fourteenth and
        # fifteenth amendments): what the README's findings state. The ninth run is kept as
        # study_abefab67.json.
        v5, v4, v3, v2, v1 = (f"population_screening_policy/{n}" for n in (5, 4, 3, 2, 1))
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in study["scenarios"] for c in s["cells"]}
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]

        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]

        def total(policy, name):
            return sum(c["policies"][policy][name]["count"] for c in cells.values())
        by_policy = {}
        for l in study["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 5 meets 84 of its 86 limits, version 4 83, version 3 82, version 2 81, version 1 63, objective-only 77, rank-only 69",
              [sum(l["met"] for l in by_policy[p]) for p in (v5, v4, v3, v2, v1, objective, rank)] == [84, 83, 82, 81, 63, 77, 69]
              and all(len(by_policy[p]) == 86 for p in (v5, v4, v3, v2, v1, objective, rank)))
        claim("version 5's two misses: the V variance's false-certainty ceiling and the deep peripheral's envelope",
              sorted((l["scenario"], l["limit"]) for l in by_policy[v5] if not l["met"])
              == [("deep_peripheral_extrapolation", "intended_use_truth_within_retained_envelope_floor_at_highest_information"),
                  ("iiv_v_vs_proportional_sparse", "false_certainty_ceiling")])
        claim("under the declared criterion version 5 meets 84 of the 85 counted limits and no policy graduates",
              {g["policy"]: (g["limits_met"], g["limits_counted"]) for g in study["graduation"]["under_declared_criterion"]}[v5] == (84, 85)
              and not any(g["graduates"] for key in ("under_declared_criterion", "under_every_limit") for g in study["graduation"][key]))
        claim("the V variance's false certainty under version 5 is 0, 0, 0, 3, 0 (version 4 0, 0, 0, 3, 1) at the same recovery, 11, 14, 14, 12, 18",
              counts("iiv_v_vs_proportional_sparse", v5, "false_certainty") == [0, 0, 0, 3, 0]
              and counts("iiv_v_vs_proportional_sparse", v4, "false_certainty") == [0, 0, 0, 3, 1]
              and counts("iiv_v_vs_proportional_sparse", v5, "recovery") == counts("iiv_v_vs_proportional_sparse", v4, "recovery") == [11, 14, 14, 12, 18])
        claim("the strong weight effect's false certainty under version 5 is 2, 0, 1, 1, 0 (version 4 3, 0, 2, 1, 0) at the same recovery, 2, 20, 10, 13, 19",
              counts("covariate_wt_on_cl", v5, "false_certainty") == [2, 0, 1, 1, 0]
              and counts("covariate_wt_on_cl", v4, "false_certainty") == [3, 0, 2, 1, 0]
              and counts("covariate_wt_on_cl", v5, "recovery") == counts("covariate_wt_on_cl", v4, "recovery") == [2, 20, 10, 13, 19])
        claim("the subset truths' recovery under version 5: no IIV on Ka 7, 14, 15, 16, 17 (version 4 8, 18, 15, 16, 18), censored 12, 17, 12, 18, 18 (12, 19, 12, 18, 20)",
              counts("iiv_truth_no_ka", v5, "recovery") == [7, 14, 15, 16, 17]
              and counts("iiv_truth_no_ka", v4, "recovery") == [8, 18, 15, 16, 18]
              and counts("blq_censored_1cmt", v5, "recovery") == [12, 17, 12, 18, 18]
              and counts("blq_censored_1cmt", v4, "recovery") == [12, 19, 12, 18, 20])
        claim("over every cell version 5 recovers the truth 1039 times with 8 false certainties and 335 false indeterminacies (version 4 1054, 12, 316; objective-only 1094, 43, 159)",
              [(total(p, "recovery"), total(p, "false_certainty"), total(p, "false_indeterminacy")) for p in (v5, v4, objective)]
              == [(1039, 8, 335), (1054, 12, 316), (1094, 43, 159)])
        ninth = json.loads((layer / "reports" / "study_abefab67.json").read_text())
        ninth_cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                       for s in ninth["scenarios"] for c in s["cells"]}
        claim("the archived ninth run is the run before the fourteenth and fifteenth amendments",
              ninth["head"].startswith("abefab67") and len(ninth["protocol"].get("amendments", [])) == 13)
        # A decision, not the arms a policy left uncounted: on the eleventh run one replicate's
        # subject-fold refit converged where it had not (claimed against the tenth below).
        decision = lambda record: {k: v for k, v in record.items() if k != "arms_not_counted"}
        claim("every policy but version 5 decides every replicate as in the ninth run",
              all(decision(ra["policies"][p]) == decision(rb["policies"][p]) for p in (v4, v3, v2, v1, objective, rank)
                  for key in ninth_cells for ra, rb in zip(ninth_cells[key]["replicates"], cells[key]["replicates"])))
        changed = [(key, r) for key, c in cells.items() for r in c["replicates"]
                   if (r["policies"][v5]["outcome"], r["policies"][v5]["retained"]) != (r["policies"][v4]["outcome"], r["policies"][v4]["retained"])]
        claim("versions 4 and 5 decide 27 replicates differently, and version 5 recovers none that version 4 does not",
              len(changed) == 27 and not any(r["policies"][v5]["recovered"] and not r["policies"][v4]["recovered"] for _, r in changed))
        claim("of those, version 5 withdraws four false certainties and fifteen recoveries",
              sum(1 for _, r in changed if r["policies"][v4]["false_certainty"] and not r["policies"][v5]["false_certainty"]) == 4
              and sum(1 for _, r in changed if r["policies"][v4]["recovered"] and not r["policies"][v5]["recovered"]) == 15)
        claim("no replicate failed", all(c["counts"]["failed"] == 0 for c in cells.values()))
    tenth_path = layer / "reports" / "study_396bb6c5.json"
    if args.mode == "full" and tenth_path.exists() and not study["head"].startswith("396bb6c5"):
        # The eleventh full run (issue #330, the marginal fixed block): what the README states of it
        # against the tenth, kept as study_396bb6c5.json.
        tenth = json.loads(tenth_path.read_text())
        later = study["protocol"]["amendments"][15:]
        claim("the archived tenth run is under the same protocol, which the sixteenth and seventeenth amendments extend only by the screen and pilot_v6 tiers",
              tenth["head"].startswith("396bb6c5") and tenth["protocol"]["amendments"] == study["protocol"]["amendments"][:15]
              and sorted(t for a in later for t in a.get("tiers_added", [])) == ["pilot_v6", "screen"]
              and set(study["protocol"]["tiers"]) - set(tenth["protocol"]["tiers"]) == {"pilot_v6", "screen"}
              and all(study["protocol"]["tiers"][t] == tenth["protocol"]["tiers"][t] for t in tenth["protocol"]["tiers"])
              and all(study["protocol"][k] == tenth["protocol"][k] for k in tenth["protocol"] if k not in ("amendments", "tiers")))
        claim("every limit has the tenth run's outcome", tenth["limits"] == study["limits"] and tenth["graduation"] == study["graduation"])
        pairs = [(sa["id"], ca, cb) for sa, sb in zip(tenth["scenarios"], study["scenarios"])
                 for ca, cb in zip(sa["cells"], sb["cells"])]
        decided = lambda p: {k: v for k, v in p.items() if k != "arms_not_counted"}
        claim("every policy decides every replicate as on the tenth run",
              all(decided(ra["policies"][p]) == decided(rb["policies"][p])
                  for _, ca, cb in pairs for ra, rb in zip(ca["replicates"], cb["replicates"]) for p in ra["policies"]))
        moved = [(sid, ca["information"]["subjects"], ca["information"]["samples"], i)
                 for sid, ca, cb in pairs for i, (ra, rb) in enumerate(zip(ca["replicates"], cb["replicates"]))
                 if ra["policies"] != rb["policies"]]
        claim("one replicate's uncounted arms moved: a subject-fold refit of iiv_truth_no_ka at 12 x 3 that now converges, its two predictive-simulation failures gone",
              moved == [("iiv_truth_no_ka", 12, 3, 3)]
              and [(ra.get("fold_arms_with_unconverged_refit"), rb.get("fold_arms_with_unconverged_refit"),
                    ra["failures_by_class"].get("predictive_simulation"), rb["failures_by_class"].get("predictive_simulation"))
                   for sid, ca, cb in pairs for i, (ra, rb) in enumerate(zip(ca["replicates"], cb["replicates"]))
                   if (sid, ca["information"]["subjects"], ca["information"]["samples"], i) == moved[0]] == [(1, 0, 2, None)])
        sd_moved = {sid for sid, ca, cb in pairs for ra, rb in zip(ca["replicates"], cb["replicates"])
                    if (ra.get("truth_cl_sd"), ra.get("truth_v_sd")) != (rb.get("truth_cl_sd"), rb.get("truth_v_sd"))}
        claim("only the occasion truth's reported standard errors moved", sd_moved == {"iov_cl_occasion"})
        coverage = lambda report, name: [c["parameters"][name]["coverage_95"]["rate"]
                                         for s in report["scenarios"] if s["id"] == "iov_cl_occasion" for c in s["cells"]]
        before = coverage(tenth, "CL") + coverage(tenth, "V")
        after = coverage(study, "CL") + coverage(study, "V")
        claim("the occasion truth's CL and V coverage rose from 10 to 45% to 90 to 100%",
              (round(min(before), 2), round(max(before), 2)) == (0.1, 0.45)
              and (round(min(after), 2), round(max(after), 2)) == (0.9, 1.0))
    # The version 4 pilot (twelfth amendment) and the rule the thirteenth preregistered from it.
    pilot_path = layer / "reports" / "pilot_v4.json"
    decision_path = layer / "reports" / "pilot_v4_decision.json"
    if pilot_path.exists() and decision_path.exists():
        pilot = json.loads(pilot_path.read_text())
        decision = json.loads(decision_path.read_text())
        claim("the version 4 pilot ran on its own tier's seeds", pilot["mode"] == "pilot_v4"
              and pilot["protocol"]["tiers"]["pilot_v4"]["seeds"] == protocol["tiers"]["pilot_v4"]["seeds"])
        claim("the pilot decision is the pilot report's", decision["pilot_head"] == pilot["head"])
        chosen = decision["chosen_stability_arm_rule"]
        preregistered = protocol["request"].get("stability_arm_rule")
        departure = [a for a in protocol["amendments"] if "stability_arm_rule" in a.get("request", {})]
        claim("the preregistered stability arm rule is the pilot rule's choice, or a dated amendment names the departure from it",
              preregistered is None or preregistered == chosen
              or any(chosen in a["change"] and preregistered in a["change"] and "departs" in a["change"] for a in departure))
        totals = {}
        for scenario in pilot["scenarios"]:
            for cell in scenario["cells"]:
                for name, outcome in cell["policies"].items():
                    t = totals.setdefault(name, [0, 0])
                    t[0] += outcome["recovery"]["count"]
                    t[1] += outcome["false_indeterminacy"]["count"]
        for name, (recovery, indeterminate) in totals.items():
            if name.startswith("population_screening_policy/3") or name.startswith("population_screening_policy/4@"):
                claim(f"the amendment quotes the pilot's recovery and false indeterminacy of {name}",
                      all(f"{recovery}" in a["change"] and f"{indeterminate}" in a["change"] for a in departure))
    # The version 5 diagnostic and pilot (fourteenth amendment), and the band preregistered from it.
    diagnostic_path = layer / "reports" / "diagnostic_v5.json"
    fourteenth = next((a for a in protocol["amendments"] if "diagnostic_v5" in a.get("tiers_added", [])), None)
    if diagnostic_path.exists():
        diagnostic = json.loads(diagnostic_path.read_text())
        claim("the version 5 diagnostic ran on its own tier's seeds", diagnostic["mode"] == "diagnostic_v5"
              and diagnostic["protocol"]["tiers"]["diagnostic_v5"]["seeds"] == protocol["tiers"]["diagnostic_v5"]["seeds"])
        # The fourteenth amendment's "of 83" is every limit of the tier, the deep peripheral's
        # envelope (met by no policy) included; of the 82 the criterion counts, version 4 met 80 and
        # version 5 82 at bands 0.5 to 1 (the fifteenth amendment corrects the word).
        attained = {(l["scenario"], l["limit"]) for l in diagnostic["limits"] if l["met"]}
        claim("the diagnostic's criterion counts 82 of its 83 limits, all but the deep peripheral's envelope",
              len(attained) == 82 and {(s, l) for _, s, l in {(x["policy"], x["scenario"], x["limit"]) for x in diagnostic["limits"]}} - attained
              == {("deep_peripheral_extrapolation", "intended_use_truth_within_retained_envelope_floor_at_highest_information")})
        quoted = {}
        for name in diagnostic["protocol"]["tiers"]["diagnostic_v5"]["policies"]:
            if not name.startswith("population_screening_policy/"):
                continue
            limits = [l for l in diagnostic["limits"] if l["policy"] == name]
            quoted[name] = (sum(l["met"] for l in limits), len(limits),
                            sum(c["policies"][name]["false_certainty"]["count"] for sc in diagnostic["scenarios"] for c in sc["cells"]),
                            sum(c["policies"][name]["recovery"]["count"] for sc in diagnostic["scenarios"] for c in sc["cells"]))
        v5 = "population_screening_policy/5@contradiction_only@"
        claim("the fourteenth amendment quotes the diagnostic's counts over every limit: version 4 80 of 83 at a false certainty of 10, version 5 82 of 83 at bands 0.5, 0.75 and 1, 81 at 1.5 and 3.84",
              quoted["population_screening_policy/4@contradiction_only"] == (80, 83, 10, 978)
              and [quoted[v5 + b][:3] for b in ("0.5", "0.75", "1")] == [(82, 83, 1), (82, 83, 1), (82, 83, 2)]
              and [quoted[v5 + b][3] for b in ("0.5", "0.75", "1")] == [950, 960, 964]
              and [quoted[v5 + b][0] for b in ("1.5", "3.84")] == [81, 81]
              and fourteenth is not None and all(f"{n}" in fourteenth["change"] for n in (978, 950, 960, 964)))
    pilot5_path = layer / "reports" / "pilot_v5.json"
    decision5_path = layer / "reports" / "pilot_v5_decision.json"
    if pilot5_path.exists() and decision5_path.exists():
        pilot5 = json.loads(pilot5_path.read_text())
        decision5 = json.loads(decision5_path.read_text())
        claim("the version 5 pilot ran on its own tier's seeds", pilot5["mode"] == "pilot_v5"
              and pilot5["protocol"]["tiers"]["pilot_v5"]["seeds"] == protocol["tiers"]["pilot_v5"]["seeds"])
        claim("the version 5 pilot decision is the pilot report's", decision5["pilot_head"] == pilot5["head"])
        preregistered = protocol["request"].get("nested_extension_band")
        claim("the preregistered nested extension band is the pilot rule's choice",
              preregistered is None or preregistered == decision5["chosen_nested_extension_band"])
    # The external comparison (sixth amendment), where its report is in: stamped, commensurate with
    # this campaign, its counts its own.
    external_path = layer / "reports" / "external_comparison.json"
    if external_path.exists() and args.mode == "full":
        ext = json.loads(external_path.read_text())
        claim("the external-comparison report is stamped", "head" in ext and "working_tree_dirty" in ext)
        archived = layer / "reports" / f"study_{ext['campaign_head'][:8]}.json"
        campaign = study
        if ext["campaign_head"] != study["head"]:
            # A campaign rerun before the comparison is: the comparison is held to the archived run
            # it was made against until `just population-screening-external` runs again.
            claim("an external comparison older than the campaign is of an archived run", archived.exists())
            campaign = json.loads(archived.read_text())
        claim("the external comparison is commensurate with this campaign's report", ext["campaign_head"] == campaign["head"])
        f = ext["summary"]["ferx"]
        candidates = [c for r in ext["records"] for c in r["candidates"]]
        evaluated = [c for c in candidates if c["ferx"] and "objective" in c["ferx"]]
        claim("every FeRx candidate is evaluated, unsupported by name or an error",
              f["candidates"] == len(candidates) and f["unsupported"] + f["errors"] + len(evaluated) == f["candidates"])
        claim("the FeRx within-tolerance count is its own", f["within_tolerance"] == sum(1 for c in evaluated if c["ferx"]["within_tolerance"]))
        claim("every FeRx candidate outside the tolerance carries a diagnosis",
              all("diagnosis" in c["ferx"] for c in evaluated if not c["ferx"]["within_tolerance"]))
        claim("every excluded scenario has a reason and no record",
              all(reason for reason in ext["selection"]["excluded"].values())
              and not {r["scenario"] for r in ext["records"]} & set(ext["selection"]["excluded"]))
        claim("the transit scenario is excluded by name", "absorption_truth_transit" in ext["selection"]["excluded"]
              and all(r["scenario"] != "absorption_truth_transit" for r in ext["records"]))
        claim("every record is at the full tier's highest information level",
              all(r["information"] == protocol["tiers"]["full"]["information"][-1] for r in ext["records"]))
        n = ext["summary"].get("nlmixr2")
        if n:
            claim("the nlmixr2 agreement count is its own, over the comparable replicates", n["agreements"] == sum(1 for r in ext["records"] if r["nlmixr2"] and r["nlmixr2"]["agrees"])
                  and len(n["differences"]) == n["comparable"] - n["agreements"]
                  and len(n["not_comparable"]) == n["replicates"] - n["comparable"])
            # The external findings the README states, for the seventh run's comparison, the
            # eighth's (the same ten earlier scenarios, and the eighth's own refused candidates)
            # and the ninth's, tenth's and eleventh's (the eighth's, unchanged: the comparison reads the
            # fits, not the policy, and issue #330 moved only uncertainty reports).
            expected = {"35d7dce9": {"within": 36, "candidates": 40, "unsupported": 0, "comparable": 14, "replicates": 18},
                        "88548415": {"within": 42, "candidates": 64, "unsupported": 18, "comparable": 14, "replicates": 28},
                        "abefab67": {"within": 42, "candidates": 64, "unsupported": 18, "comparable": 14, "replicates": 28},
                        "396bb6c5": {"within": 42, "candidates": 64, "unsupported": 18, "comparable": 14, "replicates": 28},
                        "0b065831": {"within": 42, "candidates": 64, "unsupported": 18, "comparable": 14, "replicates": 28}}.get(ext["campaign_head"][:8])
            if expected:
                records = {(r["scenario"], r["replicate"]): r for r in ext["records"]}
                diagnosed = [(r["scenario"], c) for r in ext["records"] for c in r["candidates"] if c["ferx"] and not c["ferx"]["within_tolerance"]]
                claim(f"the README's external findings: {expected['within']} of {expected['candidates'] - expected['unsupported']} within tolerance, {expected['unsupported']} refused by name, 24 of 26 pair verdicts, four diagnosed outside",
                      f["within_tolerance"] == expected["within"] and f["candidates"] == expected["candidates"] and f["unsupported"] == expected["unsupported"]
                      and f["same_margin_verdict"] == 24 and f["pairs"] == 26 and len(diagnosed) == 4)
                floor = [c for sc, c in diagnosed if sc == "residual_truth_proportional"]
                claim("two residual candidates differ by two subjects each, every one below FeRx's variance floor",
                      len(floor) == 2 and all(len(c["ferx"]["diagnosis"]["differing_at_the_same_point"]) == 2
                                              and c["ferx"]["diagnosis"]["below_ferx_variance_floor"] == 2 for c in floor))
                weak = [c for sc, c in diagnosed if sc == "weak_iiv_ka_near_boundary"]
                claim("one weak-Ka candidate has FeRx's modes converged in 26 of 48", len(weak) == 1 and weak[0]["ferx"]["modes_converged"] == 26 and weak[0]["ferx"]["subjects"] == 48)
                fast = [c for sc, c in diagnosed if sc == "negative_3cmt_on_1cmt"]
                claim("one three-compartment candidate differs in every subject at an exchange rate near 5e5 per hour",
                      len(fast) == 1 and len(fast[0]["ferx"]["diagnosis"]["differing_at_the_same_point"]) == 48
                      and 3e5 < fast[0]["ferx"]["diagnosis"]["largest_exchange_rate_per_h"] < 7e5)
                refits = [ref for r in ext["records"] for ref in r["nlmixr2"]["refits"].values()]
                failed = [ref for ref in refits if not ref.get("converged")]
                claim("nlmixr2 fails six refits, two at their starting values and four 1100 to 3800 nats below, every other within 22 nats",
                      len(failed) == 6 and sum(1 for ref in failed if ref.get("failure") == "returned its starting values") == 2
                      and all(1100 < -ref["objective_gap_to_mantra_after_constant"] < 3800 for ref in failed if ref.get("failure") != "returned its starting values")
                      and all(abs(ref["objective_gap_to_mantra_after_constant"]) < 22 for ref in refits if ref.get("converged")))
                claim(f"{expected['comparable']} of {expected['replicates']} replicates comparable, 11 agreements, three differences",
                      n["comparable"] == expected["comparable"] and n["replicates"] == expected["replicates"] and n["agreements"] == 11 and len(n["differences"]) == 3)
                claim("the replicates not comparable are the four with a failed refit and those with a candidate refused by name",
                      sum(1 for d in n["not_comparable"] if not any("unsupported by name" in x for x in d["failed"])) == 4
                      and sum(1 for r in ext["records"] if any(c["unsupported_by_name"] for c in r["candidates"])) == expected["replicates"] - expected["comparable"] - 4)
                swaps = [d for d in n["differences"] if d["campaign"]["outcome"] == d["nlmixr2"]["outcome"] == "plausible_alternatives"
                         and sorted(d["campaign"]["retained"]) == sorted(d["nlmixr2"]["retained"]) and d["campaign"]["leader"] != d["nlmixr2"]["leader"]]
                claim("two differences are a leader swap within the margin over the same retained set", len(swaps) == 2)
                negative = records[("negative_3cmt_on_1cmt", 0)]["nlmixr2"]["refits"].values()
                claim("FOCEI puts the negative challenge's three candidates within 0.06 nats", max(r["objf"] for r in negative) / 2 - min(r["objf"] for r in negative) / 2 < 0.06)
                last = records[("negative_3cmt_on_1cmt", 1)]
                claim("in the last difference every candidate sits at one objective and objective-only is indeterminate",
                      last["nlmixr2"]["campaign_objective_only"]["outcome"] == "geometrically_indeterminate"
                      and max(c["mantra_objective"] for c in last["candidates"]) - min(c["mantra_objective"] for c in last["candidates"]) < 1e-3)
            claim("no replicate with a candidate the port refuses by name is comparable",
                  all(not r["nlmixr2"]["comparable"] for r in ext["records"] if r["nlmixr2"] and any(c["unsupported_by_name"] for c in r["candidates"]))
                  or not any("unsupported_by_name" in r["nlmixr2"] for r in ext["records"] if r["nlmixr2"]))
            claim("no refit at its starting values, or further than the stated gap from MANTRA's optimum, counts as converged",
                  all(not ref.get("converged") for r in ext["records"] for ref in r["nlmixr2"]["refits"].values() if ref.get("failure") == "returned its starting values")
                  and all(abs(ref["objective_gap_to_mantra_after_constant"]) <= ext["commensurate_gap_nats"]
                          for r in ext["records"] for ref in r["nlmixr2"]["refits"].values() if ref.get("converged")))
    # The screen (sixteenth amendment) and the figures it quotes from the tenth run's prediction.
    sixteenth = next((a for a in protocol["amendments"] if "screen" in a.get("tiers_added", [])), None)
    if sixteenth and args.mode == "full" and tenth_protocol:
        import screening_predict as sp
        tenth = sp.predict(study, 4000, 20, 50, "resample")
        v5, v4 = "population_screening_policy/5", "population_screening_policy/4"
        at = {x["scenario"]: x["probability_met"] for x in tenth[v5]["limits_at_risk"] if x["limit"] == "false_certainty_ceiling"}
        claim("the sixteenth amendment quotes the tenth run's resampled prediction: version 5 graduates in 0.16, version 4 in 0.05, the two ceilings met in 0.41 and 0.58",
              f"{tenth[v5]['probability_graduates']:.2f}" == "0.16" and f"{tenth[v4]['probability_graduates']:.2f}" == "0.05"
              and f"{at['iiv_v_vs_proportional_sparse']:.2f}" == "0.41" and f"{at['covariate_wt_on_cl']:.2f}" == "0.58"
              and all(x in sixteenth["change"] for x in ("0.16", "0.05", "0.41", "0.58")))
    screen_path = layer / "reports" / "screen.json"
    prediction_path = layer / "reports" / "screen_prediction.json"
    if sixteenth and screen_path.exists():
        screen = json.loads(screen_path.read_text())
        claim("the screen ran on its own tier's seeds and scenarios", screen["mode"] == "screen"
              and screen["protocol"]["tiers"]["screen"] == protocol["tiers"]["screen"]
              and [s["id"] for s in screen["scenarios"]] == protocol["tiers"]["screen"]["scenarios"])
        claim("the screen's prediction is its report's", prediction_path.exists()
              and json.loads(prediction_path.read_text())["report_head"] == screen["head"])
    # The version 6 pilot (seventeenth amendment) and the margins it chose.
    pilot6_path = layer / "reports" / "pilot_v6.json"
    decision6_path = layer / "reports" / "pilot_v6_decision.json"
    if pilot6_path.exists() and decision6_path.exists():
        pilot6 = json.loads(pilot6_path.read_text())
        decision6 = json.loads(decision6_path.read_text())
        claim("the version 6 pilot ran on its own tier's seeds", pilot6["mode"] == "pilot_v6"
              and pilot6["protocol"]["tiers"]["pilot_v6"]["seeds"] == protocol["tiers"]["pilot_v6"]["seeds"])
        claim("the version 6 pilot decision is the pilot report's", decision6["pilot_head"] == pilot6["head"])
        preregistered6 = protocol["request"].get("extension_equivalence")
        claim("the preregistered extension equivalence margins are the version 6 pilot rule's choice",
              preregistered6 is None or preregistered6 == decision6["chosen_extension_equivalence"])
    # Version 6 at the pilot's margins, re-decided on the screen's saved screenings (seventeenth
    # amendment): the same screenings, so every other policy's decisions are the screen's own.
    screen_v6_path = layer / "reports" / "screen_v6.json"
    if screen_v6_path.exists() and screen_path.exists() and decision6_path.exists():
        screen_v6 = json.loads(screen_v6_path.read_text())
        screen = json.loads(screen_path.read_text())
        chosen6 = json.loads(decision6_path.read_text())["chosen_extension_equivalence"]
        v6_name = (f"population_screening_policy/6@contradiction_only@1@"
                   f"{chosen6['coefficient_margin']:g}@{chosen6['standard_deviation_margin']:g}")
        tier6 = screen_v6["protocol"]["tiers"]["screen"]
        claim("the version 6 re-decision is of the screen tier's scenarios and seeds, at the pilot's margins",
              screen_v6["mode"] == "screen" and tier6["seeds"] == protocol["tiers"]["screen"]["seeds"]
              and tier6["scenarios"] == protocol["tiers"]["screen"]["scenarios"] and tier6["policies"][0] == v6_name)
        shared = [p for p in tier6["policies"] if p in screen["protocol"]["tiers"]["screen"]["policies"]]
        claim("the re-decision reproduces every decision the screen made of the same screenings",
              len(shared) >= 3 and all(
                  ra["policies"][p] == rb["policies"][p]
                  for sa, sb in zip(screen["scenarios"], screen_v6["scenarios"])
                  for ca, cb in zip(sa["cells"], sb["cells"])
                  for ra, rb in zip(ca["replicates"], cb["replicates"]) for p in shared))
        def screen_totals(report, policy):
            cells = [c for sc in report["scenarios"] for c in sc["cells"]]
            return (sum(c["policies"][policy]["recovery"]["count"] for c in cells),
                    sum(c["policies"][policy]["false_certainty"]["count"] for c in cells))
        claim("the page's screen totals: version 6 2,901 recoveries and 10 false certainties, version 5 2,947 and 20",
              screen_totals(screen_v6, v6_name) == (2901, 10)
              and screen_totals(screen_v6, "population_screening_policy/5@contradiction_only@1") == (2947, 20))
        two = next(sc for sc in screen["scenarios"] if sc["id"] == "iv_truth_2cmt")
        top = next(c for c in two["cells"] if (c["information"]["subjects"], c["information"]["samples"]) == (48, 6))
        failed = [r["truth_failed_gates"] for r in top["replicates"] if r["truth_failed_gates"]]
        claim("the two-compartment truth fails its own gates in 22 of 60 at 48 x 6: uncertainty in 14, the rank gate in 8",
              len(failed) == 22 and sum("uncertainty_qualified" in g for g in failed) == 14
              and sum(g == ["expected_information_full_rank"] for g in failed) == 8)
        prediction6_path = layer / "reports" / "screen_v6_prediction.json"
        claim("the version 6 prediction is the re-decision's", prediction6_path.exists()
              and json.loads(prediction6_path.read_text())["report_head"] == screen_v6["head"])
        p6 = json.loads(prediction6_path.read_text())["methods"]
        p5 = json.loads((layer / "reports" / "screen_prediction.json").read_text())["methods"]
        bounds = lambda m, p: (f"{m['jeffreys'][p]['probability_graduates']:.2f}",  # noqa: E731
                               f"{m['resample'][p]['probability_graduates']:.2f}")
        risk = {x["scenario"] + ":" + x["limit"]: f"{x['probability_met']:.2f}" for x in p6["resample"][v6_name]["limits_at_risk"]}
        claim("the page's predictions: version 6 0.20 to 0.49, version 5 0.13 to 0.38, version 4 0.01 to 0.03; risks 0.72, 0.86, 0.88",
              bounds(p6, v6_name) == ("0.20", "0.49")
              and bounds(p5, "population_screening_policy/5@contradiction_only@1") == ("0.13", "0.38")
              and bounds(p5, "population_screening_policy/4@contradiction_only") == ("0.01", "0.03")
              and risk.get("iv_truth_2cmt:recovery_floor_at_highest_information") == "0.72"
              and risk.get("iiv_v_vs_proportional_sparse:false_certainty_ceiling") == "0.86"
              and risk.get("residual_truth_proportional:paired_information_indeterminacy_does_not_rise") == "0.88")
    if failures:
        print("\n".join(f"FAIL: {f}" for f in failures))
        raise SystemExit(1)
    print(f"population screening ({args.mode}): {len(study['scenarios'])} scenarios verified")


if __name__ == "__main__":
    main()
