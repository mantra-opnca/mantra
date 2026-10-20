#!/usr/bin/env python3
"""Issue #276: what the committed structured fits do with a block they cannot evaluate exactly.

No structured evaluation reads a Laplace term from a shifted factor: a block whose Hessian has no
Cholesky factor where its mode search ended fails by name, so a trial that lands on one is refused
(`candidate-evaluation-error`, the block in `rejection_detail`). A fit also records the blocks
whose mode search stopped short, or whose latent vector a closure eliminated through a shifted
factor, in an evaluation it used (`block_evaluations` on its result). This counts both over every
committed structured fit, and holds each fit's estimates against the same fit at the revision
before the rule (`BEFORE`), from the invariance gates' own cached outputs of that revision.

The corpus is the invariance gates' own case list, run once at the working tree, so the two
cannot drift apart: the `fit_characterization` example (every fitter and its uncertainty reports),
the CLI cases of `consolidation_invariance.py`, every `mantra` line of the `validation` recipe and
the `EXTRA` commands of `execution_invariance.py`. Every structured fit result found in any case's
output is one row; a case that failed to produce a result is not a fit and is counted apart.

Usage: block_evaluation_census.py ROOT
Writes ROOT/validation/laplace_curvature/reports/block_evaluations.json, stamped with the revision
it ran at (`evidence_provenance.py`); rendered by `laplace_curvature_evidence.py`. On demand
(`just block-evaluation-census`, a few minutes): commit the code, run it on the clean tree, commit
the report. It needs both gates to have run against `BEFORE` on this machine once.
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
# The revision before issue #276: its fits read a Laplace term from a shifted factor.
BEFORE = "c9e10c4d477af04acd89b3667cfc101b39e49a88"
REFUSED = "so the block has no Laplace term"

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


def estimates(result):
    """What a fit estimated and the objective it had at every iteration: the part of a result
    that a refused trial, as opposed to one rejected on its value, must leave alone."""
    return [result["model"], result["objective"], result["converged"],
            [entry["objective"] for entry in result["iterations"]]]


def before():
    """The gates' cases at `BEFORE`: every structured fit, and every case document, by case."""
    fits, documents = {}, {}
    for suite in (base.SUITE, execution.SUITE):
        files = sorted((ROOT / suite["cache"]).glob(f"{BEFORE}-all*.json"))
        if len(files) != 1:
            raise SystemExit(f"no cached outputs of {BEFORE[:8]} under {suite['cache']}: run "
                             f"its gate against that revision once")
        for case, text in json.loads(files[0].read_text()).items():
            documents[case] = json.loads(text)
            found = []
            structured_fits(documents[case], found)
            if found:
                fits[case] = found[0]
    return fits, documents


def draw_counts(document):
    """`(successful, failed)` of an uncertainty report's objective evaluations at its draws."""
    if isinstance(document, dict):
        counts = document.get("counts")
        if isinstance(counts, dict) and {"successful", "failed"} <= set(counts):
            return counts["successful"], counts["failed"]
        for value in document.values():
            found = draw_counts(value)
            if found:
                return found
    elif isinstance(document, list):
        for value in document:
            found = draw_counts(value)
            if found:
                return found
    elif isinstance(document, str) and document[:1] in "{[":
        try:
            return draw_counts(json.loads(document))
        except ValueError:
            pass
    return None


def row(case, result, earlier):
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
    refused = [entry for entry in result["iterations"]
               if entry.get("rejection_reason") == "candidate-evaluation-error"
               and REFUSED in (entry.get("rejection_detail") or "")]
    entry = {
        "case": case,
        "fitter": fitter,
        "blocks": blocks,
        "iterations": len(result["iterations"]),
        "converged": result["converged"],
        "block_evaluations": block_evaluations,
        # Trials refused because a block had no Laplace term where its search ended.
        "refused_trials": len(refused),
        # Whether the fit estimated what it did before the rule: `None` where the gates did
        # not run this case at that revision.
        "estimates_as_before": (estimates(result) == estimates(earlier)
                                if earlier is not None else None),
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
    earlier, earlier_documents = before()
    # The uncertainty reports of the structured fitters evaluate the objective at drawn
    # parameter vectors: a draw at which a block has no Laplace term is a failed draw.
    uncertainty = []
    for case in sorted(outputs):
        counts = draw_counts(json.loads(outputs[case])) if case.startswith("uncertainty/") \
            and not case.startswith("uncertainty/eta-only") else None
        if counts is None:
            continue
        was = draw_counts(earlier_documents[case]) if case in earlier_documents else None
        uncertainty.append({
            "case": case, "draws": sum(counts), "failed": counts[1],
            "failed_before": was[1] if was else None,
        })
    rows, without_a_fit = [], 0
    for case in sorted(outputs):
        found = []
        structured_fits(json.loads(outputs[case]), found)
        if not found:
            without_a_fit += 1
        if len(found) > 1:
            raise SystemExit(f"{case}: {len(found)} structured fit results in one case")
        rows.extend(row(case, result, earlier.get(case)) for result in found)
    summary = {}
    for entry in rows:
        tally = summary.setdefault(entry["fitter"], {
            "fits": 0, "converged": 0, "reported": 0, "damped": 0, "unconverged": 0,
            "refused": 0, "blocks": 0})
        tally["fits"] += 1
        tally["converged"] += entry["converged"]
        tally["blocks"] += entry["blocks"]
        tally["reported"] += entry["reported"]
        tally["refused"] += bool(entry["refused_trials"])
        tally["damped"] += bool(entry.get("damped_block_evaluations"))
        tally["unconverged"] += bool(entry.get("unconverged_block_evaluations"))
    report = evidence_provenance.stamp({
        "issue": 276,
        "before": BEFORE,
        "cases": len(outputs),
        "cases_without_a_structured_fit": without_a_fit,
        "summary": summary,
        "fits": rows,
        "uncertainty_reports": uncertainty,
    }, ROOT)
    REPORT.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    reported = [entry for entry in rows if entry["reported"]]
    refusing = [entry for entry in rows if entry["refused_trials"]]
    print(f"{len(rows)} structured fits in {len(outputs)} cases; {len(refusing)} refused a trial "
          f"for a block with no Laplace term; {len(reported)} carry a record")
    for entry in refusing:
        print(f"  {entry['case']}: {entry['refused_trials']} refused trials of "
              f"{entry['iterations']} iterations; estimates as before: "
              f"{entry['estimates_as_before']}")
    for entry in uncertainty:
        if entry["failed"] != entry["failed_before"]:
            print(f"  {entry['case']}: {entry['failed']} of {entry['draws']} draws failed, "
                  f"{entry['failed_before']} before")


if __name__ == "__main__":
    main()
