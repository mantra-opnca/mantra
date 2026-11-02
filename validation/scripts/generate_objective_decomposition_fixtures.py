#!/usr/bin/env python3
"""Fixtures for the objective decomposition study (issue #225).

Built from #46's parent/metabolite fixtures (`validation/multi_endpoint/fixtures`), with no
MANTRA code:

- `three_endpoint.model.json`: the generating model with the metabolite scored under a
  proportional error (`SIGMA_MET` as its proportional SD) and a third endpoint, `DV_Parent_B`, a
  second parent assay under an additive error of its own (`SIGMA_B`) with no records at all.
  Additive, proportional and censored terms, and an endpoint that must be reported with zero
  records rather than omitted.
- `with_failing_subject.events.json`: #46's cohort and a thirteenth subject whose metabolite is
  sampled at the dose instant, after the dose (`order`), where its amount is exactly zero: the
  proportional error has no density there and the subject fails by name (issue #312).
- `parent_only.model.json` and `parent_only.events.json`: the parent endpoint alone on the parent's
  records, whose own mode differs from the joint one.

`--check` fails when a committed fixture differs from what this script writes.
"""

import copy
import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".").resolve()
CHECK = "--check" in sys.argv
SOURCE = ROOT / "validation" / "multi_endpoint" / "fixtures"
OUT = ROOT / "validation" / "multi_endpoint_likelihood_contributions" / "fixtures"

SIGMA_B = 1.0


def three_endpoint_model():
    document = json.loads((SOURCE / "parent_metabolite_two_endpoint.model.json").read_text())
    model = document["scientific_model"]
    model["id"] = "parent-metabolite-three-endpoint"
    model["parameters"].append(
        {"id": "SIGMA_B", "value": SIGMA_B, "unit": {"symbol": "mg"}, "domain": "nonnegative",
         "role": "residual"}
    )
    for parameter in model["parameters"]:
        if parameter["id"] == "SIGMA_MET":
            parameter["unit"] = {"symbol": "1"}
    endpoints = model["endpoints"]
    metabolite = next(e for e in endpoints if e["id"] == "DV_Metabolite")
    metabolite["likelihood"] = {"kind": "proportional_normal", "sigma_prop": "SIGMA_MET"}
    parent = next(e for e in endpoints if e["id"] == "DV_Parent")
    second = copy.deepcopy(parent)
    second["id"] = "DV_Parent_B"
    second["likelihood"] = {"kind": "additive_normal", "sigma_add": "SIGMA_B"}
    endpoints.append(second)
    return document


def parent_only_model():
    document = json.loads((SOURCE / "parent_metabolite_two_endpoint.model.json").read_text())
    model = document["scientific_model"]
    model["id"] = "parent-only"
    model["endpoints"] = [e for e in model["endpoints"] if e["id"] == "DV_Parent"]
    model["parameters"] = [p for p in model["parameters"] if p["id"] != "SIGMA_MET"]
    return document


def events():
    return json.loads((SOURCE / "parent_metabolite_two_endpoint.population.events.json").read_text())


def with_failing_subject():
    document = events()
    row = max(r["source_row"] for r in document["records"]) + 1
    subject = "subject-13"
    document["records"] += [
        {"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
         "administration": "iv", "amount": 100.0},
        {"subject": subject, "time": 0.0, "order": 1, "source_row": row + 1, "kind": "observation",
         "endpoint": "DV_Metabolite", "value": 0.1},
        {"subject": subject, "time": 2.0, "order": None, "source_row": row + 2,
         "kind": "observation", "endpoint": "DV_Parent", "value": 30.0},
    ]
    return document


def parent_only_events():
    document = events()
    document["records"] = [
        r for r in document["records"] if r.get("endpoint") in (None, "DV_Parent")
    ]
    return document


def main():
    outputs = {
        "three_endpoint.model.json": three_endpoint_model(),
        "with_failing_subject.events.json": with_failing_subject(),
        "parent_only.model.json": parent_only_model(),
        "parent_only.events.json": parent_only_events(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, document in outputs.items():
        text = json.dumps(document, indent=2) + "\n"
        path = OUT / name
        if CHECK:
            if not path.exists() or path.read_text() != text:
                stale.append(name)
            continue
        path.write_bytes((text).encode())
        print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        sys.exit(f"stale fixtures (rerun without --check): {', '.join(stale)}")


if __name__ == "__main__":
    main()
