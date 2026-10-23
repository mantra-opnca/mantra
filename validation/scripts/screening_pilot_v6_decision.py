#!/usr/bin/env python3
"""The version 6 pilot's decision (issue #50, the population screening protocol's seventeenth amendment).

Reads `validation/population_screening/reports/pilot_v6.json` (the pilot_v6 tier: seeds of its own,
version 6 decided at every candidate pair of extension equivalence margins on the same screenings)
and applies the rule the amendment declared before the pilot ran: the margins under which version 6
meets the most of the full tier's limits on the pilot's cells under the graduation criterion (the
limits some policy evaluated on the pilot meets); a tie goes to the lowest false certainty summed over
the pilot's cells, then to the highest recovery summed over them, then to the larger coefficient
margin and then the larger standard-deviation margin (the ones that change version 5 least). Writes
`reports/pilot_v6_decision.json` with every count it compared, stamped with the revision.

    python3 validation/scripts/screening_pilot_v6_decision.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

PREFIX = "population_screening_policy/6@contradiction_only@1@"
PAIRS = ["0.2@0.2", "0.2@0.3", "0.3@0.2", "0.3@0.3"]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    reports = root / "validation" / "population_screening" / "reports"
    pilot = json.loads((reports / "pilot_v6.json").read_text())
    assert pilot["mode"] == "pilot_v6", pilot["mode"]
    attained = {(l["scenario"], l["limit"]) for l in pilot["limits"] if l["met"]}
    counts = {}
    for limit in pilot["limits"]:
        if not limit["policy"].startswith(PREFIX):
            continue
        pair = limit["policy"][len(PREFIX):]
        entry = counts.setdefault(pair, {"met": 0, "of": 0, "not_met": [], "not_counted": [],
                                         "false_certainty_summed": 0, "recovery_summed": 0,
                                         "false_indeterminacy_summed": 0})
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
                    entry = counts[name[len(PREFIX):]]
                    entry["false_certainty_summed"] += outcome["false_certainty"]["count"]
                    entry["recovery_summed"] += outcome["recovery"]["count"]
                    entry["false_indeterminacy_summed"] += outcome["false_indeterminacy"]["count"]
    assert sorted(counts) == sorted(PAIRS), counts
    ranked = sorted(PAIRS, key=lambda b: (-counts[b]["met"], counts[b]["false_certainty_summed"],
                                          -counts[b]["recovery_summed"], -float(b.split("@")[0]),
                                          -float(b.split("@")[1])))
    chosen = ranked[0]
    best = counts[chosen]
    decision = {
        "schema_version": "mantra.population-screening-pilot-decision/v1",
        "rule": ("the extension equivalence margins under which population_screening_policy/6 meets the most of the "
                 "full tier's limits on the pilot's cells under the graduation criterion (limits some policy evaluated on "
                 "the pilot meets); a tie to the lowest false certainty summed over the cells, then the highest recovery "
                 "summed over them, then the larger coefficient margin, then the larger standard-deviation margin"),
        "pilot_head": pilot.get("head"),
        "counts": {pair: counts[pair] for pair in PAIRS},
        "chosen_extension_equivalence": {"coefficient_margin": float(chosen.split("@")[0]),
                                         "standard_deviation_margin": float(chosen.split("@")[1])},
        "tie_on_limits": sum(1 for b in PAIRS if counts[b]["met"] == best["met"]) > 1,
        "tie_on_false_certainty": sum(1 for b in PAIRS if (counts[b]["met"], counts[b]["false_certainty_summed"])
                                      == (best["met"], best["false_certainty_summed"])) > 1,
    }
    evidence_provenance.stamp(decision, root)
    (reports / "pilot_v6_decision.json").write_bytes((json.dumps(decision, indent=2) + "\n").encode())
    for pair in PAIRS:
        c = counts[pair]
        print(f"margins {pair}: {c['met']} of {c['of']} counted limits met, false certainty summed "
              f"{c['false_certainty_summed']}, recovery summed {c['recovery_summed']}")
    print(f"chosen: {chosen}")


if __name__ == "__main__":
    main()
