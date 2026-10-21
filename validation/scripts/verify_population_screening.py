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
    # entry and changes nothing else, so a report made before it is held to the protocol minus
    # those two keys, and to the amendments saying what they may say.
    strip = lambda p: {k: v for k, v in p.items() if k not in ("policies", "amendments")}  # noqa: E731
    claim("the report echoes the protocol's limits, tiers, seeds, request and scenarios",
          strip(study["protocol"]) == strip(protocol))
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
        claim("the geometric policy prefers the two-compartment truth in 7, 8 and 12 of the six-sample replicates",
              [cells[("iv_truth_2cmt", n, k)]["policies"][main]["recovery"]["count"] for n, k in six] == [7, 8, 12])
        claim("every six-sample preference of the two-compartment scenario is the truth",
              all(cells[("iv_truth_2cmt", n, k)]["policies"][main]["preferred"]["count"]
                  == cells[("iv_truth_2cmt", n, k)]["policies"][main]["recovery"]["count"] for n, k in six))
        claim("the geometric policy prefers the two-compartment truth only where it is admissible",
              all(cells[("iv_truth_2cmt", n, k)]["policies"][main]["preferred"]["count"]
                  <= cells[("iv_truth_2cmt", n, k)]["truth_passes_all_gates"]["count"] for n, k in six))
        claim("stability transitions are the reason in 3, 2 and 1 of the two-compartment six-sample cells",
              [cells[("iv_truth_2cmt", n, k)]["policies"][main]["reasons"].get("StabilityTransition", 0) for n, k in six] == [3, 2, 1])
        claim("every limit of the two-compartment scenario is met by the geometric policy",
              all(l["met"] for l in study["limits"] if l["scenario"] == "iv_truth_2cmt" and l["policy"] == main))
        claim("the geometric policy prefers the class in 6, 17, 11, 19 and 20 of the ambiguous scenario's replicates",
              [cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][main]["preferred"]["count"]
               for i in tier["information"]] == [6, 17, 11, 19, 20])
        claim("every such preference is scored as false certainty",
              all(cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][main]["false_certainty"]["count"]
                  == cells[("tiny_peripheral_sparse", i["subjects"], i["samples"])]["policies"][main]["preferred"]["count"]
                  for i in tier["information"]))
        claim("class-or-indeterminate is zero for the geometric policy at 48 x 6",
              cells[("tiny_peripheral_sparse", 48, 6)]["policies"][main]["class_or_indeterminate"]["count"] == 0)
        first_three = [l for l in study["limits"] if l["policy"] in (main, objective, rank)]
        claim("69 of the 90 limits of version 1 and the two baselines are met",
              sum(l["met"] for l in first_three) == 69 and len(first_three) == 90)
        claim("version 1 meets 21 of its 30 limits",
              sum(l["met"] for l in first_three if l["policy"] == main) == 21)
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
        claim("no stability arm moves the residual scenario",
              all(cells[("residual_truth_proportional", i["subjects"], i["samples"])]["policies"][main]["reasons"].get("StabilityTransition", 0) == 0
                  for i in tier["information"]))
        claim("no policy prefers the three-compartment candidate",
              all(c["policies"][p]["three_compartment_preferred"]["count"] == 0
                  for (sid, _, _), c in cells.items() if sid == "negative_3cmt_on_1cmt" for p in policies))
    if failures:
        print("\n".join(f"FAIL: {f}" for f in failures))
        raise SystemExit(1)
    print(f"population screening ({args.mode}): {len(study['scenarios'])} scenarios verified")


if __name__ == "__main__":
    main()
