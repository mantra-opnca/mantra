#!/usr/bin/env python3
"""Checks `mantra diagnostics`'s occasion-level kappa shrinkage surfacing (issue #52 Stage 4).

Usage: verify_iov_kappa_shrinkage_cli.py ROOT

Reads validation/iov/reports/kappa_shrinkage_diagnostics_smoke.json, the `mantra diagnostics`
output for fixtures/one_compartment_oral_iov_formulation.model.json, and fails on any of:

- `kappa_shrinkage` missing (the CLI/schema wiring silently not reaching an occasion-block model);
- the default candidate set not being exactly `KappaShrinkageCandidate::default_candidates()`
  (`posterior_variance`, `pooled`, `per_index`, `stratified` — `geometry_first` excluded by
  Decision Gate 2, since a default-request smoke run must never eagerly pay its cost);
- `eta_level_diagnostics_computed` not being `true`: the subjects' own effects are read beside their
  occasions' (issue #512);
- per-subject detail (`kappa_shrinkage.subjects`) being non-empty, since the smoke run makes no
  request document and `include_subject_detail` defaults to `false`.

This is the CLI/schema-layer counterpart to `verify_iov_shrinkage.py`'s algorithm-layer check —
it exercises the wiring (request defaulting, report assembly, bundle-independent JSON shape), not
the shrinkage formulas themselves.

Exits nonzero with every hard failure listed.
"""

import argparse
import json
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
report = json.loads(
    (ROOT / "validation" / "iov" / "reports" / "kappa_shrinkage_diagnostics_smoke.json").read_text()
)
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


check("kappa_shrinkage" in report, "kappa_shrinkage is missing from the diagnostics report")
kappa_shrinkage = report.get("kappa_shrinkage")
if kappa_shrinkage is not None:
    check(
        kappa_shrinkage["candidates"]
        == ["posterior_variance", "pooled", "per_index", "stratified"],
        "default candidate set must be exactly KappaShrinkageCandidate::default_candidates() "
        f"(geometry_first excluded), got {kappa_shrinkage['candidates']}",
    )
    check(
        kappa_shrinkage["subjects"] == [],
        "per-subject detail must be empty when the smoke run made no request document "
        "(include_subject_detail defaults to false)",
    )
    check(
        len(kappa_shrinkage["kappa_shrinkage"]) > 0,
        "the default candidate set must produce at least one kappa_shrinkage rollup entry",
    )

check(
    report.get("eta_level_diagnostics_computed") is True and report.get("eta_shrinkage"),
    "the subjects' own effects must be reported beside the kappas",
)

if failures:
    print(f"verify_iov_kappa_shrinkage_cli: {len(failures)} failure(s)")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("verify_iov_kappa_shrinkage_cli: OK")
