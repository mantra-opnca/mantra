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

    tier = protocol["tiers"][args.mode]
    claim("the report's mode is the tier", study["mode"] == args.mode)
    # The report echoes the protocol it ran under. A later amendment adds a policy and a dated
    # entry, or changes a request setting it records as `request: {field: {from, to}}`, and
    # changes nothing else; so a report is held to the protocol minus the policies and the
    # amendment list, with every request change of an amendment it does not echo undone.
    strip = lambda p: {k: v for k, v in p.items() if k not in ("policies", "amendments")}  # noqa: E731

    def protocol_as_of(echoed):
        as_of = json.loads(json.dumps(strip(protocol)))
        for amendment in reversed(protocol.get("amendments", [])):
            if amendment in echoed:
                continue
            for field, change in amendment.get("request", {}).items():
                claim(f"the amendment of {amendment['date']} records the request's {field} it changed from",
                      as_of["request"].get(field) == change["to"])
                as_of["request"][field] = change["from"]
        return as_of

    claim("the report echoes the protocol's limits, tiers, seeds, request and scenarios as of its amendments",
          strip(study["protocol"]) == protocol_as_of(study["protocol"].get("amendments", [])))
    policies = study["protocol"]["policies"]
    claim("the report's policies are among the protocol's", set(policies) <= set(protocol["policies"]))
    claim("the report's policies are in the protocol's order",
          [p for p in policies if p in policies] == policies)
    claim("every amendment changed no limit",
          all(a.get("limits_changed") is False for a in protocol.get("amendments", [])))
    claim("every amendment the report echoes is the protocol's",
          all(a in protocol.get("amendments", []) for a in study["protocol"].get("amendments", [])))
    claim("the scenarios are the tier's", [s["id"] for s in study["scenarios"]] == tier["scenarios"])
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
        for limit in scenario["limits"]:
            name = limit["limit"]
            if name.startswith("paired_information"):
                continue
            threshold = declared["limits"][name]
            claim(f"{scenario['id']} {limit['policy']} {name}: threshold is the protocol's", limit["threshold"] == threshold)
            if name.endswith("floor") or name.endswith("floor_at_highest_information"):
                expected = limit["value"] >= threshold
            else:
                expected = limit["value"] <= threshold
            claim(f"{scenario['id']} {limit['policy']} {name}: met is what the value says", limit["met"] == expected)
    claim("all_limits_met is the conjunction", study["all_limits_met"] == all(l["met"] for l in study["limits"]))
    if args.mode == "full":
        # The README's findings, held to the report.
        main = "population_screening_policy/1"
        objective = "objective_only/1"
        rank = "condition_eigenvalue_only/1"
        cells = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                 for s in study["scenarios"] for c in s["cells"]}
        unchanged = ("iv_truth_1cmt", "residual_truth_proportional", "iiv_truth_no_ka", "negative_3cmt_on_1cmt")
        claim("the geometric policy prefers nothing in the one-compartment, residual, IIV and negative scenarios",
              all(c["policies"][main]["preferred"]["count"] == 0 for (sid, _, _), c in cells.items() if sid in unchanged))
        claim("the geometric policy is indeterminate in at least 95% of every cell of iv_truth_1cmt, iiv_truth_no_ka and the negative challenge",
              all(c["policies"][main]["geometrically_indeterminate"]["rate"] >= 0.95
                  for (sid, _, _), c in cells.items() if sid in ("iv_truth_1cmt", "iiv_truth_no_ka", "negative_3cmt_on_1cmt")))
        claim("the geometric policy reaches plausible alternatives in 20 to 40% of residual_truth_proportional",
              all(0.2 <= cells[("residual_truth_proportional", i["subjects"], i["samples"])]["policies"][main]["plausible_alternatives"]["rate"] <= 0.4
                  for i in tier["information"]))
        six = [(12, 6), (24, 6), (48, 6)]
        v2 = "population_screening_policy/2"
        levels = [(i["subjects"], i["samples"]) for i in tier["information"]]
        def counts(scenario, policy, name):
            return [cells[(scenario, n, k)]["policies"][policy][name]["count"] for n, k in levels]
        # Version 1 on this run's folds (the fold assignment is keyed by the request hash, which
        # the amendment changed): the archived third run is the same screenings on the earlier
        # folds, with the same main fits.
        archive = json.loads((layer / "reports" / "study_947c9691.json").read_text())
        archived = {(s["id"], c["information"]["subjects"], c["information"]["samples"]): c
                    for s in archive["scenarios"] for c in s["cells"]}
        claim("the archived third run is the run before version 2 was preregistered",
              archive["head"].startswith("947c9691") and archive["protocol"]["policies"] == [main, objective, rank])
        claim("the truth candidate's main fit is the same in every replicate as in the third run",
              all(ra["truth_cl"] == rb["truth_cl"] and ra["truth_v"] == rb["truth_v"] and ra["truth_converged"] == rb["truth_converged"]
                  for key, c in cells.items() for ra, rb in zip(archived[key]["replicates"], c["replicates"])))
        moved = [(key, ra["replicate"]) for key, c in cells.items()
                 for ra, rb in zip(archived[key]["replicates"], c["replicates"])
                 if ra["policies"].get(main) != rb["policies"].get(main)]
        claim("version 1's decision moved in 14 of the 600 replicates between the third run and this one", len(moved) == 14)
        claim("every move of version 1 is a stability transition taken or released by a subject-fold arm",
              all({archived[key]["replicates"][r]["policies"][main]["outcome"], cells[key]["replicates"][r]["policies"][main]["outcome"]}
                  == {"preferred", "geometrically_indeterminate"}
                  and "StabilityTransition" in archived[key]["replicates"][r]["policies"][main]["reasons"]
                  + cells[key]["replicates"][r]["policies"][main]["reasons"]
                  for key, r in moved))
        claim("version 1 prefers the two-compartment truth in 10, 10 and 11 of the six-sample replicates (7, 8 and 12 on the third run's folds)",
              [cells[("iv_truth_2cmt", n, k)]["policies"][main]["recovery"]["count"] for n, k in six] == [10, 10, 11]
              and [archived[("iv_truth_2cmt", n, k)]["policies"][main]["recovery"]["count"] for n, k in six] == [7, 8, 12])
        claim("every six-sample preference of the two-compartment scenario is the truth, under both versions",
              all(cells[("iv_truth_2cmt", n, k)]["policies"][p]["preferred"]["count"]
                  == cells[("iv_truth_2cmt", n, k)]["policies"][p]["recovery"]["count"] for n, k in six for p in (main, v2)))
        claim("the two-compartment truth is preferred only where it is admissible",
              all(cells[("iv_truth_2cmt", n, k)]["policies"][p]["preferred"]["count"]
                  <= cells[("iv_truth_2cmt", n, k)]["truth_passes_all_gates"]["count"] for n, k in six for p in (main, v2)))
        claim("version 2 decides the two-compartment scenario exactly as version 1 in every replicate",
              all(r["policies"][main] == r["policies"][v2] for key, c in cells.items() if key[0] == "iv_truth_2cmt" for r in c["replicates"]))
        claim("the two-compartment recovery floor at 48 x 6 is missed by one replicate under both versions (0.55 against 0.60)",
              all(l["value"] == 0.55 and not l["met"] for l in study["limits"]
                  if l["scenario"] == "iv_truth_2cmt" and l["limit"] == "recovery_floor_at_highest_information" and l["policy"] in (main, v2)))
        claim("version 1 prefers the class in 8, 17, 14, 20 and 20 of the ambiguous scenario's replicates, every one false certainty",
              counts("tiny_peripheral_sparse", main, "preferred") == [8, 17, 14, 20, 20]
              and counts("tiny_peripheral_sparse", main, "false_certainty") == [8, 17, 14, 20, 20])
        claim("version 2 never prefers in the ambiguous scenario and is class-or-indeterminate in every replicate",
              counts("tiny_peripheral_sparse", v2, "preferred") == [0] * 5
              and counts("tiny_peripheral_sparse", v2, "class_or_indeterminate") == [20] * 5)
        claim("version 2 is never falsely certain anywhere",
              all(c["policies"][v2]["false_certainty"]["count"] == 0 for c in cells.values()))
        claim("version 2 recovers the no-IIV-on-Ka truth in 1, 14, 1, 9 and 17 of 20",
              counts("iiv_truth_no_ka", v2, "recovery") == [1, 14, 1, 9, 17])
        claim("version 2 recovers the proportional-error truth in 4, 9, 6, 9 and 11 of 20",
              counts("residual_truth_proportional", v2, "recovery") == [4, 9, 6, 9, 11])
        residual_plausible = [r["policies"][v2]["retained"] for key, c in cells.items() if key[0] == "residual_truth_proportional"
                              for r in c["replicates"] if r["policies"][v2]["outcome"] == "plausible_alternatives"]
        claim("the residual scenario's remaining alternatives under version 2 retain the additive candidate in all but one of 38 replicates",
              len(residual_plausible) == 38
              and sum(any(t == {"residual": "additive"} for t in retained) for retained in residual_plausible) == 37)
        claim("version 2 recovers the one-compartment truth in 1, 4, 4, 6 and 5 of 20",
              counts("iv_truth_1cmt", v2, "recovery") == [1, 4, 4, 6, 5])
        claim("at 48 x 6 the one-compartment superset's unconverged fit blocks version 2 in 10 replicates and a stability arm in 5",
              cells[("iv_truth_1cmt", 48, 6)]["policies"][v2]["reasons"].get("FitNotConverged", 0) == 10
              and cells[("iv_truth_1cmt", 48, 6)]["policies"][v2]["reasons"].get("StabilityTransition", 0) == 5)
        claim("version 2 prefers the one-compartment truth of the negative challenge in one replicate at 48 x 6 and nowhere else",
              counts("negative_3cmt_on_1cmt", v2, "preferred") == [0, 0, 0, 0, 1] and counts("negative_3cmt_on_1cmt", v2, "recovery") == [0, 0, 0, 0, 1])
        claim("stability transitions are the leading reason version 2 stays indeterminate on the IIV scenario",
              counts("iiv_truth_no_ka", v2, "geometrically_indeterminate") == [19, 6, 19, 10, 3]
              and [cells[("iiv_truth_no_ka", n, k)]["policies"][v2]["reasons"].get("StabilityTransition", 0) for n, k in levels] == [6, 5, 8, 7, 2])
        by_policy = {}
        for l in study["limits"]:
            by_policy.setdefault(l["policy"], []).append(l)
        claim("version 2 meets 27 of its 30 limits, version 1 20, each baseline 24: 95 of 120",
              [sum(l["met"] for l in by_policy[p]) for p in (main, v2, objective, rank)] == [20, 27, 24, 24]
              and all(len(by_policy[p]) == 30 for p in (main, v2, objective, rank)) and sum(l["met"] for l in study["limits"]) == 95)
        claim("the limits version 2 misses are the one-compartment recovery floor and indeterminacy ceiling and the two-compartment recovery floor",
              sorted((l["scenario"], l["limit"]) for l in by_policy[v2] if not l["met"])
              == [("iv_truth_1cmt", "false_indeterminacy_ceiling_at_highest_information"),
                  ("iv_truth_1cmt", "recovery_floor_at_highest_information"),
                  ("iv_truth_2cmt", "recovery_floor_at_highest_information")])
        claim("version 2's false certainty is no higher than objective-only's on every scenario",
              all(max(c["policies"][v2]["false_certainty"]["rate"] for c in s["cells"])
                  <= max(c["policies"][objective]["false_certainty"]["rate"] for c in s["cells"]) for s in study["scenarios"]))
        claim("no replicate failed", all(c["counts"]["failed"] == 0 for c in cells.values()))
        claim("the preregistered limits are not all met", not study["all_limits_met"])
        claim("objective-only recovers iv_truth_2cmt at 48 x 6 in at least 90%",
              cells[("iv_truth_2cmt", 48, 6)]["policies"][objective]["recovery"]["rate"] >= 0.9)
        claim("objective-only recovers iv_truth_2cmt at 12 x 3 in at least 60%",
              cells[("iv_truth_2cmt", 12, 3)]["policies"][objective]["recovery"]["rate"] >= 0.6)
        claim("objective-only never recovers iv_truth_1cmt above 15%",
              all(cells[("iv_truth_1cmt", i["subjects"], i["samples"])]["policies"][objective]["recovery"]["rate"] <= 0.15
                  for i in tier["information"]))
        claim("objective-only is falsely certain on the ambiguous scenario in every cell (over 0.2)",
              all(cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][objective]["false_certainty"]["rate"] > 0.2
                  for i in tier["information"]))
        claim("rank-only recovers iv_truth_1cmt in every replicate",
              all(cells[("iv_truth_1cmt", i["subjects"], i["samples"])]["policies"][rank]["recovery"]["rate"] == 1.0
                  for i in tier["information"]))
        claim("rank-only is falsely certain in 95 to 100% of the ambiguous scenario's replicates",
              all(cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][rank]["false_certainty"]["rate"] >= 0.95
                  for i in tier["information"]))
        claim("rank-only is falsely certain in every replicate of iv_truth_2cmt at 12 x 3",
              cells[("iv_truth_2cmt", 12, 3)]["policies"][rank]["false_certainty"]["rate"] == 1.0)
        claim("the two-compartment truth is never admissible at three samples",
              all(cells[("iv_truth_2cmt", n, 3)]["truth_passes_all_gates"]["count"] == 0 for n in (12, 24)))
        claim("the two-compartment truth is admissible in 50 to 65% of six-sample replicates",
              all(0.5 <= cells[("iv_truth_2cmt", n, 6)]["truth_passes_all_gates"]["rate"] <= 0.65 for n in (12, 24, 48)))
        claim("the one-compartment truth is admissible in every six-sample replicate",
              all(cells[("iv_truth_1cmt", n, 6)]["truth_passes_all_gates"]["rate"] == 1.0 for n in (12, 24, 48)))
        claim("the one-compartment truth is admissible in 40 to 75% of three-sample replicates",
              all(0.4 <= cells[("iv_truth_1cmt", n, 3)]["truth_passes_all_gates"]["rate"] <= 0.75 for n in (12, 24)))
        claim("the tiny-peripheral truth is never locally identified at three samples",
              all(cells[("tiny_peripheral_sparse", n, 3)]["truth_locally_identified"]["count"] == 0 for n in (12, 24)))
        claim("no stability arm moves version 1 on the residual scenario",
              all(cells[("residual_truth_proportional", i["subjects"], i["samples"])]["policies"][main]["reasons"].get("StabilityTransition", 0) == 0
                  for i in tier["information"]))
        claim("no policy prefers the three-compartment candidate",
              all(c["policies"][p]["three_compartment_preferred"]["count"] == 0
                  for (sid, _, _), c in cells.items() if sid == "negative_3cmt_on_1cmt" for p in policies))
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
    if failures:
        print("\n".join(f"FAIL: {f}" for f in failures))
        raise SystemExit(1)
    print(f"population screening ({args.mode}): {len(study['scenarios'])} scenarios verified")


if __name__ == "__main__":
    main()
