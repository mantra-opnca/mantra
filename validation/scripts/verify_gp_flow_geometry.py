#!/usr/bin/env python3
"""Hold `validation/gp_flow_geometry/`'s full report to its protocol (issue #337) and its page to the report.

    python3 validation/scripts/verify_gp_flow_geometry.py [ROOT]
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gp_flow_geometry_evidence as study

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
layer = root / "validation/gp_flow_geometry"
protocol = json.loads((layer / "protocol.json").read_text())
report = json.loads((layer / "reports/study.json").read_text())


def check(condition, message):
    if not condition:
        raise SystemExit(f"gp_flow_geometry: {message}")


check(protocol["status"] == "frozen" and report["tier"] == "full", "the full report needs a frozen protocol")
check(report["protocol_sha256"] == hashlib.sha256((layer / "protocol.json").read_bytes()).hexdigest(),
      "the report was made under another protocol")
check(report["working_tree_dirty"] is False, "the report was made on a changed tree")
for name, s in protocol["scenarios"].items():
    wanted = protocol["full"]["core_replicates" if s["core"] else "replicates"]
    found = report["summary"]["scenarios"][name]["arms"]
    check(set(found) == set(s["arms"]), f"{name}: an arm is missing")
    check(all(a["attempted"] == s.get("first", {}).get(arm, wanted) for arm, a in found.items()),
          f"{name}: not every data set was attempted")
    kept = [r for r in report["replicates"] if r["scenario"] == name]
    check(len({r["replicate"] for r in kept}) == wanted, f"{name}: data sets are missing from the rows")
    for arm, a in found.items():
        failed = sum(r["arms"][arm]["status"] != "ok" for r in kept if arm in r["arms"])
        check(a["failed"] == failed, f"{name} {arm}: failures are not counted")
        for cover in a.get("coverage", {}).values():
            check(cover["of_all"] <= cover["of_successes"] + 1e-12, f"{name} {arm}: a failure is not a miss")
check(json.loads(json.dumps(study.decide(report["summary"]))) == report["decision"], "the decision is not the rule's")
page = (layer / "README.md").read_text()
word = "go" if report["decision"]["decision"] == "go" else "no-go"
check(f"**Decision by the protocol's rule: {word}.**" in page, "the page states another decision")
print(f"gp_flow_geometry: verified, {word}")
