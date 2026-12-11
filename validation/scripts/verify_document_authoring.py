#!/usr/bin/env python3
"""Assert what `validation/document_authoring/README.md` states of its report (issue #384).

    python3 validation/scripts/verify_document_authoring.py [ROOT]
"""

import argparse
import json
import sys
from pathlib import Path

REPORT = "validation/document_authoring/reports/document_authoring.json"
# The contracts the issue names, each built here, described in full and read by its consumer.
NAMED = {
    "binding": "data-binding", "vpc": "vpc-request", "vpc-binless": "vpc-request",
    "vpc-categorical": "categorical-vpc-request", "vpc-survival": "survival-vpc-request",
    "vpc-derived": "derived-metric-vpc-request", "figure": "plot-spec", "theme": "plot-theme",
    "plotset": "plotset", "generality": "mie-bioequivalence-request",
}
REFUSALS = {
    "a number given as a string", "a fraction where the field is an integer", "an integer beyond 64 bits",
    "a number JSON does not write", "a field the contract does not have", "a value outside the listed ones",
    "an alternative switched with values that would be lost", "an edit against a stale digest",
    "an export of an incomplete draft", "an export over an existing file", "a guided build with no terminal",
    "a model package built here", "a report built here", "a version two contracts share, with no key",
    "binding context: ambiguous simultaneous events", "binding context: contradictory observation state",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    root = Path(parser.parse_args().root).resolve()
    report = json.loads((root / REPORT).read_text())
    failures = []

    def expect(holds, text):
        if not holds:
            failures.append(text)

    expect(report["claims_failed"] == 0, "a claim failed")
    expect(report["usability_study"].startswith("not run"), "the usability study is not stated as not run")
    built = {w["name"]: w for w in report["workflows"]}
    expect({k: w["key"] for k, w in built.items()} == NAMED, f"the workflows are not {sorted(NAMED)}")
    for name, w in built.items():
        expect(all(c["holds"] for c in w["claims"]) and len(w["claims"]) >= 2, f"{name}: a claim does not hold")
        expect(w.get("consumer", "").startswith("mantra "), f"{name}: no consumer ran")
        expect(not any(c.split()[2] == "import" for c in w["commands"]), f"{name}: built with an import")
    r = report["r"]
    expect(r is not None and all(row["identical"] for row in r["workflows"])
           and {row["name"] for row in r["workflows"]} == set(NAMED), "an R export differs from the CLI's")
    expect(all(c["holds"] for c in report["guided"]["claims"]), "the guided session's claims")
    names = {x["refusal"] for x in report["refusals"]}
    expect(names == REFUSALS, f"the refusals are not the named ones: {sorted(names ^ REFUSALS)}")
    expect(all(x["holds"] and x["wrote_nothing"] for x in report["refusals"]), "a refusal wrote or misnamed")
    coverage = report["coverage"]
    entries = {e["key"]: e for e in coverage["entries"]}
    schemas = {p.name.removesuffix(".schema.json") for p in (root / "schemas").glob("*.schema.json")}
    expect(set(entries) == schemas, "the matrix is not every registered schema")
    expect(all(k["supported"] for k in coverage["vocabulary"]), "a keyword is unsupported")
    expect(not any(e["authoring"] == "refused" for e in entries.values()), "a contract is refused")
    for key in set(NAMED.values()):
        e = entries[key]
        expect(e["authoring"] == "generic" and e["described_fields"] == e["fields"],
               f"{key}: not built here with every field described")
    expect(entries["model-package"]["authoring"] == "specialized", "the model package is not by mantra model")
    if failures:
        for failure in failures:
            print(f"verify_document_authoring: {failure}", file=sys.stderr)
        return 1
    print(f"verify_document_authoring: {len(NAMED)} workflows, {len(REFUSALS)} refusals, "
          f"{len(entries)} contracts hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
