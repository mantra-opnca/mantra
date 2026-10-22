#!/usr/bin/env python3
"""The version 3 pilot's decision (issue #50, the population screening protocol's seventh amendment).

Reads `validation/population_screening/reports/pilot_v3.json` (the pilot tier: seeds of its own,
version 3 decided at every candidate population-separation threshold on the same screenings) and
applies the rule the amendment declared before the pilot ran: the threshold under which version 3
meets more of the full tier's limits on the pilot's cells, a tie going to 7.68. Writes
`reports/pilot_v3_decision.json` with every count it compared, stamped with the revision.

    python3 validation/scripts/screening_pilot_decision.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

PREFIX = "population_screening_policy/3@"
TIE = 7.68


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    reports = root / "validation" / "population_screening" / "reports"
    pilot = json.loads((reports / "pilot_v3.json").read_text())
    assert pilot["mode"] == "pilot", pilot["mode"]
    counts = {}
    for limit in pilot["limits"]:
        if limit["policy"].startswith(PREFIX):
            threshold = float(limit["policy"][len(PREFIX):])
            entry = counts.setdefault(threshold, {"met": 0, "of": 0, "not_met": []})
            entry["of"] += 1
            if limit["met"]:
                entry["met"] += 1
            else:
                entry["not_met"].append([limit["scenario"], limit["limit"], limit["value"], limit["threshold"]])
    assert len(counts) == 2, counts
    best = max(entry["met"] for entry in counts.values())
    leading = sorted(t for t, entry in counts.items() if entry["met"] == best)
    chosen = TIE if TIE in leading else leading[0]
    decision = {
        "schema_version": "mantra.population-screening-pilot-decision/v1",
        "rule": "the threshold under which population_screening_policy/3 meets more of the full tier's limits on the pilot's cells, a tie going to 7.68",
        "pilot_head": pilot.get("head"),
        "counts": {str(t): entry for t, entry in sorted(counts.items())},
        "chosen_population_separation_threshold": chosen,
        "tie": len(leading) > 1,
    }
    evidence_provenance.stamp(decision, root)
    (reports / "pilot_v3_decision.json").write_bytes((json.dumps(decision, indent=2) + "\n").encode())
    for t, entry in sorted(counts.items()):
        print(f"threshold {t}: {entry['met']} of {entry['of']} limits met")
    print(f"chosen: {chosen}")


if __name__ == "__main__":
    main()
