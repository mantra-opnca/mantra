#!/usr/bin/env python3
"""Render the tables of `docs/code-harmonization-g3.md` (issue #339) from the hand-written
`validation/code_harmonization/classification.json` and the census's inventories: the survey's,
kept under its revision as `inventory_9f979c4d.json` (issue #279: a superseded run the page still
reads keeps its own name), and the latest `inventory.json`, whose routing matrix shows the state the
children left. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_code_harmonization.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from readme_blocks import render, table  # noqa: E402

PAGE = "docs/code-harmonization-g3.md"
REPORTS = "validation/code_harmonization/reports"
SURVEY = f"{REPORTS}/inventory_9f979c4d.json"
LATEST = f"{REPORTS}/inventory.json"


def issue(number):
    return "none" if number is None else f"#{number}"


def ownership(classification, inventory):
    rows = []
    consumers = inventory["type_consumers"]
    for family in classification["contract_families"]:
        crates = sorted({c for t in family["defining_types"] for c in consumers.get(t, [])})
        rows.append([
            family["family"], family["defining"], family["serialization_owner"],
            family["validation_owner"], ", ".join(c.removeprefix("mantra-") for c in crates) or "n/a",
            family["mirrors"], family["drift_gate"], family["duplication"],
        ])
    return table(
        ["Contract family", "Defining owner", "Serialization", "Validation", "Consumer crates (census)",
         "Known mirrors", "Drift gate", "Intentional duplication"],
        ["---"] * 8, rows,
    )


def findings(classification):
    rows = [
        [f["id"], f["title"], f["classification"], f["evidence"], f["risk"], f["boundary"], issue(f["child"])]
        for f in classification["findings"]
    ]
    return table(["ID", "Finding", "Classification", "Evidence", "Risk if it drifts", "Boundary", "Child"], ["---"] * 7, rows)


def routing(inventory):
    rows = [
        [f"`{r['enum']}`", str(r["match_sites"]), str(r["exhaustive"]), str(r["accessors"]),
         str(r["allowlisted_wildcards"]), str(r["unlisted_wildcards"]), str(r["predicates"]),
         ", ".join(c.removeprefix("mantra-") for c in r["crates"]) or "none"]
        for r in inventory["routing"]
    ]
    return "\n".join([
        f"Read at {evidence_provenance.describe(inventory)} from {inventory['source_files']} production files "
        f"({inventory['source_lines']:,} lines).",
        "",
        table(["Catalog enum", "Matches", "Exhaustive", "Accessors", "Allowlisted wildcards", "Unlisted wildcards",
               "`matches!` predicates", "Crates"],
              ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---"], rows),
    ])


def lineage(classification):
    rows = [[r["source"], r["representations"], r["at_risk"], r["guard"]] for r in classification["lineage"]]
    return table(["Source artifact", "Representations", "Fields at risk", "Guard"], ["---"] * 4, rows)


def intentional(classification):
    rows = [[r["path"], r["rule"], r["test"]] for r in classification["intentional_duplication"]]
    return table(["Path", "Independence or necessity rule", "How it is held"], ["---"] * 3, rows)


def plan(classification):
    rows = [
        [str(p["order"]), p["item"], issue(p["issue"]), p["tier"], p["byte_identical"], p["validation"],
         ", ".join(f"#{d}" for d in p["depends_on"]) or "none", p["status"]]
        for p in classification["plan"]
    ]
    return table(["Order", "Item", "Issue", "Tier", "Byte-identical", "Validation", "Depends on", "Status"],
                 ["---:", "---", "---", "---", "---", "---", "---", "---"], rows)


def fan_out(inventory):
    rows = [
        [f"#{r['issue']}", str(r["commits"]), str(r["src_files"]), str(len(r["crates"])),
         ", ".join(c.removeprefix("mantra-") for c in r["crates"])]
        for r in inventory["fan_out"]
    ]
    return table(["Issue", "Commits naming it", "Source files", "Crates", "Crates touched"],
                 ["---", "---:", "---:", "---:", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    classification = json.loads((root / "validation/code_harmonization/classification.json").read_text())
    inventory = json.loads((root / SURVEY).read_text())
    latest = json.loads((root / LATEST).read_text())
    render(
        root / PAGE,
        {
            "ownership": ownership(classification, inventory),
            "findings": findings(classification),
            "routing": routing(inventory),
            "routing-resolved": routing(latest),
            "lineage": lineage(classification),
            "intentional": intentional(classification),
            "plan": plan(classification),
            "fan-out": fan_out(inventory),
        },
        arguments.check,
        "python3 validation/scripts/render_code_harmonization.py",
    )


if __name__ == "__main__":
    main()
