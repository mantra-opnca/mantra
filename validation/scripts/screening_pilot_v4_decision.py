#!/usr/bin/env python3
"""The version 4 pilot's decision (issue #50, the population screening protocol's twelfth amendment).

Reads `validation/population_screening/reports/pilot_v4.json` (the pilot_v4 tier: seeds of its own,
version 4 decided under every candidate stability arm rule on the same screenings) and applies the
rule the amendment declared before the pilot ran: the arm rule under which version 4 meets the most
of the full tier's limits on the pilot's cells under the graduation criterion (the limits some policy
evaluated on the pilot meets, the false-certainty ceilings among them); a tie goes to the lowest false
certainty summed over the pilot's cells, then to scaled_margin, contradiction_only and
scaled_margin_and_contradiction_only in that order. Writes `reports/pilot_v4_decision.json` with every
count it compared, stamped with the revision.

    python3 validation/scripts/screening_pilot_v4_decision.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

PREFIX = "population_screening_policy/4@"
ORDER = ["scaled_margin", "contradiction_only", "scaled_margin_and_contradiction_only"]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    reports = root / "validation" / "population_screening" / "reports"
    pilot = json.loads((reports / "pilot_v4.json").read_text())
    assert pilot["mode"] == "pilot_v4", pilot["mode"]
    attained = {(l["scenario"], l["limit"]) for l in pilot["limits"] if l["met"]}
    counts = {}
    for limit in pilot["limits"]:
        if not limit["policy"].startswith(PREFIX):
            continue
        rule = limit["policy"][len(PREFIX):]
        entry = counts.setdefault(rule, {"met": 0, "of": 0, "not_met": [], "not_counted": [], "false_certainty_summed": 0})
        if (limit["scenario"], limit["limit"]) not in attained:
            entry["not_counted"].append([limit["scenario"], limit["limit"]])
            continue
        entry["of"] += 1
        if limit["met"]:
            entry["met"] += 1
        else:
            entry["not_met"].append([limit["scenario"], limit["limit"], limit["value"], limit["threshold"]])
    for scenario in pilot["scenarios"]:
        for cell in scenario["cells"]:
            for name, outcome in cell["policies"].items():
                if name.startswith(PREFIX):
                    counts[name[len(PREFIX):]]["false_certainty_summed"] += outcome["false_certainty"]["count"]
    assert sorted(counts) == sorted(ORDER), counts
    ranked = sorted(ORDER, key=lambda r: (-counts[r]["met"], counts[r]["false_certainty_summed"], ORDER.index(r)))
    chosen = ranked[0]
    best = counts[chosen]
    decision = {
        "schema_version": "mantra.population-screening-pilot-decision/v1",
        "rule": ("the stability arm rule under which population_screening_policy/4 meets the most of the full tier's "
                 "limits on the pilot's cells under the graduation criterion (limits some policy evaluated on the pilot "
                 "meets); a tie to the lowest false certainty summed over the cells, then scaled_margin, "
                 "contradiction_only, scaled_margin_and_contradiction_only"),
        "pilot_head": pilot.get("head"),
        "counts": {rule: counts[rule] for rule in ORDER},
        "chosen_stability_arm_rule": chosen,
        "tie_on_limits": sum(1 for r in ORDER if counts[r]["met"] == best["met"]) > 1,
        "tie_on_false_certainty": sum(1 for r in ORDER if (counts[r]["met"], counts[r]["false_certainty_summed"])
                                      == (best["met"], best["false_certainty_summed"])) > 1,
    }
    evidence_provenance.stamp(decision, root)
    (reports / "pilot_v4_decision.json").write_bytes((json.dumps(decision, indent=2) + "\n").encode())
    for rule in ORDER:
        print(f"{rule}: {counts[rule]['met']} of {counts[rule]['of']} counted limits met, "
              f"false certainty summed {counts[rule]['false_certainty_summed']}")
    print(f"chosen: {chosen}")


if __name__ == "__main__":
    main()
