#!/usr/bin/env python3
"""Every failure denominator in the evidence conserves its population (issue #345).

The failure-denominator types keep their own wire names (the decision recorded in
`docs/code-harmonization-g3.md`), so one rule per type is checked here, over every JSON document
under `validation/`, where `just validation` has just rewritten them:

- a draw count (`DrawCounts`): `evaluated = successful + failed`, `evaluated <= requested`;
- a SIR candidate count (`SirCandidateCounts`): `evaluated = successful + outside_declared_domain
  + evaluation_failed`, and the unconverged are among the successful;
- a causal exposure-response stage (`StageCount`): `requested = succeeded + failed`;
- a design criterion's denominators (`Denominators`): `requested = evaluated + failed`, the
  not-ok among the evaluated, the summarised among the requested.

A failed unit leaving its denominator is the defect each rule catches.
"""

import json
import sys
from pathlib import Path

DRAW = {"requested", "evaluated", "successful", "failed"}
STAGE = {"requested", "succeeded", "failed"}
DESIGN = {"requested", "evaluated", "failed", "not_ok", "summarised"}


def violation(value):
    """The rule `value` breaks, or None; None too for an object of none of the four shapes."""
    keys = set(value)
    if keys == DRAW:
        if value["evaluated"] != value["successful"] + value["failed"]:
            return "draw count: evaluated != successful + failed"
        if value["evaluated"] > value["requested"]:
            return "draw count: evaluated > requested"
    elif keys == STAGE:
        if value["requested"] != value["succeeded"] + value["failed"]:
            return "stage count: requested != succeeded + failed"
    elif keys == DESIGN:
        if value["requested"] != value["evaluated"] + value["failed"]:
            return "design denominators: requested != evaluated + failed"
        if value["not_ok"] > value["evaluated"]:
            return "design denominators: not_ok > evaluated"
        if value["summarised"] > value["requested"]:
            return "design denominators: summarised > requested"
    elif {"outside_declared_domain", "evaluation_failed", "successful", "evaluated"} <= keys:
        parts = value["successful"] + value["outside_declared_domain"] + value["evaluation_failed"]
        if value["evaluated"] != parts:
            return "SIR candidates: evaluated != successful + outside_declared_domain + evaluation_failed"
        if value.get("unconverged", 0) > value["successful"]:
            return "SIR candidates: unconverged > successful"
    return None


def violations(document):
    """Every (JSON pointer, rule) in `document`, and how many denominators were read."""
    found, read = [], 0
    stack = [("", document)]
    while stack:
        pointer, value = stack.pop()
        if isinstance(value, dict):
            if set(value) in (DRAW, STAGE, DESIGN) or "outside_declared_domain" in value:
                read += 1
                rule = violation(value)
                if rule:
                    found.append((pointer or "/", rule))
            stack.extend((f"{pointer}/{key}", item) for key, item in value.items())
        elif isinstance(value, list):
            stack.extend((f"{pointer}/{index}", item) for index, item in enumerate(value))
    return found, read


def main(root):
    failures, read = [], 0
    for path in sorted(Path(root, "validation").rglob("*.json")):
        try:
            document = json.loads(path.read_bytes())
        except (ValueError, UnicodeDecodeError):
            continue
        found, count = violations(document)
        read += count
        failures.extend(f"{path.relative_to(root)}{pointer}: {rule}" for pointer, rule in found)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(f"{len(failures)} of {read} denominators do not conserve their population", file=sys.stderr)
        return 1
    print(f"denominator conservation: {read} denominators conserve their population")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
