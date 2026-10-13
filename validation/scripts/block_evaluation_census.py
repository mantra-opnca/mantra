#!/usr/bin/env python3
"""Issue #276: how often a committed structured fit passes through a damped or unconverged block.

A structured fit (occasion, group, group-occasion, group-chain) records the blocks whose latent
Hessian was damped, or whose mode search stopped short, in an evaluation it used
(`block_evaluations` on its result). This is the count of that record over every committed
structured fit, so the report is known to be quiet where nothing happened and its rate is known
where something did.

The corpus is the invariance gates' own case list, run once at the working tree, so the two
cannot drift apart: the `fit_characterization` example (every fitter and its uncertainty reports),
the CLI cases of `consolidation_invariance.py`, every `mantra` line of the `validation` recipe and
the `EXTRA` commands of `execution_invariance.py`. Every structured fit result found in any case's
output is one row, whether or not it carries a record; a case that failed to produce a result is
not a fit and is counted apart.

Usage: block_evaluation_census.py ROOT
Writes ROOT/validation/laplace_curvature/reports/block_evaluations.json, stamped with the revision
it ran at (`evidence_provenance.py`); rendered by `laplace_curvature_evidence.py`. On demand
(`just block-evaluation-census`, a few minutes): commit the code, run it on the clean tree, commit
the report.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402
import evidence_provenance  # noqa: E402
import execution_invariance as execution  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation/laplace_curvature/reports/block_evaluations.json"

# Which key of a result holds its blocks, by fitter.
BLOCKS = {
    "occasion": "occasion_population_evaluation",
    "group": "group_closures",
    "group_occasion": "group_closures",
    "group_chain": "unit_closures",
}


def fitter_of(result):
    """The structured fitter that wrote `result`, or `None` for anything else."""
    if not isinstance(result.get("boundary_diagnostics"), list):
        return None
    optimizer = result.get("optimizer", "")
    if "occasion_population_evaluation" in result:
        return "occasion"
    if "unit_closures" in result:
        return "group_chain"
    if "group_closures" in result:
        return "group_occasion" if "group_occasion" in optimizer else "group"
    return None


def structured_fits(document, found):
    """Every structured fit result inside a case's output, however deeply it is quoted."""
    if isinstance(document, dict):
        if fitter_of(document):
            found.append(document)
            return
        for value in document.values():
            structured_fits(value, found)
    elif isinstance(document, list):
        for value in document:
            structured_fits(value, found)
    elif isinstance(document, str) and document[:1] in "{[":
        try:
            structured_fits(json.loads(document), found)
        except ValueError:
            pass


def row(case, result):
    fitter = fitter_of(result)
    if fitter == "occasion":
        blocks = result["total_subjects"]
        counters = result["counters"]
        evaluations = counters["objective_evaluations"] + counters["closure_evaluations"]
        block_evaluations = blocks * evaluations
    else:
        blocks = len(result[BLOCKS[fitter]])
        # A group fitter's result states its count of evaluations only in the record.
        block_evaluations = None
    record = result.get("block_evaluations")
    entry = {
        "case": case,
        "fitter": fitter,
        "blocks": blocks,
        "iterations": len(result["iterations"]),
        "converged": result["converged"],
        "block_evaluations": block_evaluations,
        "reported": record is not None,
    }
    if record:
        if block_evaluations not in (None, record["block_evaluations"]):
            raise SystemExit(f"{case}: the record counts {record['block_evaluations']} block "
                             f"evaluations and the fit's counters {block_evaluations}")
        named = record["blocks"]
        entry.update({
            "block_evaluations": record["block_evaluations"],
            "damped_blocks": sum(1 for b in named if b.get("damped_evaluations")),
            "damped_block_evaluations": record["damped_block_evaluations"],
            "largest_damping": record.get("largest_damping", 0.0),
            "damped_at_the_reported_point":
                sum(1 for b in named if b.get("damped_at_the_reported_point")),
            "unconverged_blocks": sum(1 for b in named if b.get("unconverged_evaluations")),
            "unconverged_block_evaluations": record["unconverged_block_evaluations"],
            "unconverged_at_the_reported_point":
                sum(1 for b in named if b.get("unconverged_at_the_reported_point")),
        })
    return entry


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("building working tree ...", flush=True)
        example, mantra = base.build(ROOT, ROOT / "target")
        cases = {**base.CLI_CASES, **execution.cli_cases(ROOT, mantra)}
        print(f"running {len(cases)} CLI cases and the characterization example ...", flush=True)
        outputs = base.run_tree(ROOT, example, mantra, tmp / "census", None, cases, True, True)
    rows, without_a_fit = [], 0
    for case in sorted(outputs):
        found = []
        structured_fits(json.loads(outputs[case]), found)
        if not found:
            without_a_fit += 1
        if len(found) > 1:
            raise SystemExit(f"{case}: {len(found)} structured fit results in one case")
        rows.extend(row(case, result) for result in found)
    summary = {}
    for entry in rows:
        tally = summary.setdefault(entry["fitter"], {
            "fits": 0, "converged": 0, "reported": 0, "damped": 0, "unconverged": 0,
            "blocks": 0})
        tally["fits"] += 1
        tally["converged"] += entry["converged"]
        tally["blocks"] += entry["blocks"]
        tally["reported"] += entry["reported"]
        tally["damped"] += bool(entry.get("damped_block_evaluations"))
        tally["unconverged"] += bool(entry.get("unconverged_block_evaluations"))
    report = evidence_provenance.stamp({
        "issue": 276,
        "cases": len(outputs),
        "cases_without_a_structured_fit": without_a_fit,
        "summary": summary,
        "fits": rows,
    }, ROOT)
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    reported = [entry for entry in rows if entry["reported"]]
    print(f"{len(rows)} structured fits in {len(outputs)} cases; {len(reported)} carry a record")
    for entry in reported:
        print(f"  {entry['case']}: {entry['damped_block_evaluations']} damped and "
              f"{entry['unconverged_block_evaluations']} unconverged of "
              f"{entry['block_evaluations']} block evaluations")


if __name__ == "__main__":
    main()
