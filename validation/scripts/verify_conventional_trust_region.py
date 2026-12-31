#!/usr/bin/env python3
"""Hold the conventional trust region's evidence (issue #413) to what its README states.

- The independent NumPy replay passed on every analytic trace: each step, ratio, decision, next
  radius and stop measure agreed within the oracle's declared tolerances, and each fit ended at the
  problem's known constrained optimum.
- On the single-level fixture and on each structure's cohort, the conventional step under a box ten
  chart units wide converged, reached `rtr`'s own optimum within `1e-4` nats, is named
  `[trust_region=conventional]` while `rtr`'s own fit is not, and named no coordinate at a side.
- A side halfway from the start to the logged parameter the fit moves furthest held that coordinate
  strictly inside the side and within `at_declared_bound_within` of it, converged, at an objective
  above `rtr`'s, and the fit named that coordinate alone `estimate_at_declared_bound`.
- The wide box's fit is the same bytes at 1, 2 and 8 threads.

    python3 validation/scripts/verify_conventional_trust_region.py [ROOT] --mode full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument  # noqa: E402

OBJECTIVE_AGREEMENT = 1e-4
LABEL = "[trust_region=conventional]"
BINDING_SIDE = "SIGMA_ADD (log scale)"
STRUCTURES = {"single_level", "occasion", "group", "group_occasion", "group_chain"}


def check(root):
    failures = []
    layer = Path(root) / "validation" / "conventional_trust_region" / "reports"
    oracle = json.loads((layer / "oracle.json").read_text())
    population = json.loads((layer / "population.json").read_text())

    if not oracle["passed"] or len(oracle["checks"]) < 2:
        failures.append("the oracle replay did not pass on every trace")
    for c in oracle["checks"]:
        if not c["passed"]:
            failures.append(f"oracle {c['problem']}: {c['failures']}")
        if c["kinds"].get("truncated", 0) + c["kinds"].get("gradient", 0) == 0:
            failures.append(f"oracle {c['problem']}: no alternative proposal was ever taken")

    cases = {case["case"]: case for case in population["cases"]}
    if set(cases) != STRUCTURES:
        failures.append(f"cases {sorted(cases)} are not {sorted(STRUCTURES)}")
    for name, case in cases.items():
        riemannian, conventional = case["riemannian"], case["conventional"]
        if not (riemannian["converged"] and conventional["converged"]):
            failures.append(f"{name}: a fit did not converge")
        if abs(case["objective_gap"]) >= OBJECTIVE_AGREEMENT:
            failures.append(f"{name}: objective gap {case['objective_gap']}")
        if not conventional["optimizer"].endswith(LABEL) or LABEL in riemannian["optimizer"]:
            failures.append(f"{name}: optimizers {riemannian['optimizer']!r}, {conventional['optimizer']!r}")
        if conventional["at_declared_bound"]:
            failures.append(f"{name}: a coordinate named at a side of the wide box")

    b = population["binding_side"]
    within = population["at_declared_bound_within"]
    if not (b["converged"] and b["inside"] and b["distance_inside"] < within):
        failures.append(f"binding side: {b}")
    if b["objective_above_unconstrained"] <= 0:
        failures.append("binding side: the held fit is not above rtr's optimum")
    lines = b["at_declared_bound"]
    # The report's `coordinate` is a label, which nothing reads back; the line names the parameter (#507).
    if len(lines) != 1 or not lines[0].startswith(f"estimate_at_declared_bound: {BINDING_SIDE} = "):
        failures.append(f"binding side: named {lines}")

    digests = {entry["sha256"] for entry in population["thread_invariance"]}
    threads = [entry["threads"] for entry in population["thread_invariance"]]
    if threads != [1, 2, 8] or len(digests) != 1:
        failures.append(f"thread invariance: {population['thread_invariance']}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    if args.mode != "full":
        print("the conventional trust region's study has one tier, full", file=sys.stderr)
        return 1
    failures = check(args.root)
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        return 1
    print("conventional trust region: every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
