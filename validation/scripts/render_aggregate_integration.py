#!/usr/bin/env python3
"""Render the aggregate-integration study's pages (issue #207) from its report, failing when a
statement of the page no longer holds.

    python3 validation/scripts/render_aggregate_integration.py [ROOT] --mode smoke|full [--check]

Every tier states, and this script fails otherwise: the objective is named
`AggregateMomentGaussianNestedQuadrature` and never `LaplaceContinuous`; every planned fit is a
row, completed or failed with a reason; the threads part compared 1, 2 and 8 threads. The full
tier's outcome is the protocol's rule applied to `reports/study.json`, written only where the
protocol is frozen, its digest is the report's, and the report was computed at a clean tree.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import aggregate_integration_common as common  # noqa: E402
from evidence_tier import (  # noqa: E402
    MODES, asset_name, check_readme_blocks, report_path, splice_readme_blocks)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Aggregate contributions derived from an individual model (issue #207)"
FULL_RECIPE = "aggregate-integration-study"


def fail(message):
    raise SystemExit(f"aggregate_integration: {message}")


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def g(value, spec=".2e"):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    return format(value, spec)


def checks(report, protocol):
    if report["objective"] != "AggregateMomentGaussianNestedQuadrature":
        fail("the objective is not the one the decision record names")
    if "LaplaceContinuous" in json.dumps(report.get("estimation_summary", [])):
        fail("a summary calls the objective LaplaceContinuous")
    if report["threads"]["threads"] != [1, 2, 8]:
        fail("the threads part did not compare 1, 2 and 8 threads")
    spec = protocol["tiers"][report["tier"]]["estimation"]
    for row in report["estimation"]:
        if row.get("failure") is None and "parameters" not in row:
            fail(f"{row['scenario']} {row['replicate']} {row['data']}: neither estimates nor a reason")
    for cell in report["estimation_summary"]:
        if cell["runs"] != spec["replicates"]:
            fail(f"{cell['scenario']}, {cell['data']}, {cell['method']}: {cell['runs']} runs for "
                 f"{spec['replicates']} planned replicates")


def accuracy_block(rows):
    body = [[r["cell"], f"`{r['method']}`", g(r.get("particles"), "d"), g(r.get("mean_error")),
             g(r.get("variance_error")), g(r.get("audited_mean_error")),
             g(r.get("variance_ratio"), ".3g"), g(r["seconds"], ".2f"), r.get("failure") or ""]
            for r in rows]
    return ("Relative error of each arm's integrated mean and individual variance against the "
            "numpy reference (the largest over the cell's arms), with the audit's own estimate of "
            "the mean's error beside it.\n\n"
            + table(["cell", "method", "individuals evaluated", "mean error", "variance error",
                     "audited mean error", "variance ratio", "seconds", "failure"], body, left=2))


def hierarchy_block(rows):
    body = [[r["rule"], str(r["order"]), g(r["value"], ".8f"), g(r["reference"], ".8f"),
             g(r["error"]), r.get("failure") or ""] for r in rows]
    return ("One study of two arms: the nested objective against trapezoid rules over the study's "
            "and each arm's effect.\n\n"
            + table(["shared rule", "nodes", "objective", "reference", "error (nats)", "failure"],
                    body, left=1))


def window_block(w):
    if w.get("failure"):
        return f"The window part failed: {w['failure']}"
    rows = [
        ["window, against the reference", g(w["mean_error"]), g(w["variance_error"])],
        ["fixed nominal visit, taken for the window", g(w["fixed_visit_as_window_mean_error"]),
         g(w["fixed_visit_as_window_variance_error"])],
    ]
    return (f"An arm observed over times {w['times']} with weights {w['weights']}, reported at "
            f"the nominal visit {w['nominal']}.\n\n"
            + table(["moments", "relative mean error", "relative variance error"], rows)
            + "\n\nTwo records of one arm with no `repeated` declared: "
            + (f"refused (`{w['unspecified_overlap_refusal']}`)."
               if w.get("unspecified_overlap_refusal") else "**not refused**."))


def estimation_block(summary):
    body = []
    for s in summary:
        for name, p in s["parameters"].items():
            body.append([s["scenario"], s["data"], f"`{s['method']}`", name, str(s["runs"]),
                         str(s["failed"]), str(s["not_converged"]), g(p["bias"], "+.3f"),
                         g(p["rmse"], ".3f"), g(p["coverage"], ".2f"),
                         g(s["median_seconds"], ".1f")])
    return ("Errors are on each parameter's chart (the logarithm for `E0`, `EMAX` and `ED50`, the "
            "value for `THETA_WT`); a failed or unconverged fit stays in its count. `individual` "
            "is `mantra fit` on every individual's record, the benchmark.\n\n"
            + table(["scenario", "data", "method", "parameter", "runs", "failed", "not converged",
                     "bias", "RMSE", "coverage", "median seconds"], body, left=4))


def gates_block(rows):
    body = [[r["group"], r["name"], g(r["value"], ".3g"), g(r["limit"], ".3g"),
             "not run" if r["passed"] is None else "pass" if r["passed"] else "**fail**"]
            for r in rows]
    return table(["part", "gate", "value", "limit", "result"], body, left=2)


def multinma_block(layer):
    path = layer / "reports" / "multinma.json"
    if not path.exists():
        return "Not run (`just on-demand aggregate-integration-multinma`)."
    report = json.loads(path.read_text())
    rows = []
    for r in report["rows"]:
        ours, theirs = r.get("mantra_rqmc") or {}, r["multinma"]
        rows.append([r["cell"], r["budget"], g(theirs["mean_error"]), g(ours.get("mean_error")),
                     g(ours.get("audited_mean_error")), g(theirs["variance_error"]),
                     g(ours.get("variance_error")), r["failure"] or ""])
    return (f"multinma {report['multinma_version']}, computed at "
            f"{evidence_provenance.describe(report)}. Relative error against the numpy reference "
            "(the largest over the cell's arms) of an arm's mean and individual variance from "
            "multinma's integration points and from `mantra aggregate moments` by `rqmc` at the "
            "same number of points; the audited error is MANTRA's own estimate for one scramble.\n\n"
            + table(["cell", "points", "multinma mean error", "`rqmc` mean error",
                     "`rqmc` audited mean error", "multinma variance error",
                     "`rqmc` variance error", "failure"], rows, left=1))


def figures_block(mode):
    return "\n\n".join(f"![{alt}](assets/{asset_name(stem, 'png', mode)})" for stem, alt in (
        ("accuracy", "Integration error of each method by the individuals it evaluates"),
        ("estimation", "Estimation error by data and method")))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/aggregate_integration"
    protocol, digest = common.load_protocol()
    report = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    checks(report, protocol)
    rows = common.gates(report, protocol)
    blocks = {}
    if args.mode == "full":
        if protocol["status"] != "frozen" or report.get("protocol_digest") != digest:
            fail("the full report was not computed under the frozen protocol")
        if report.get("working_tree_dirty"):
            fail("the full report was computed at a tree with uncommitted changes")
        outcome, why = common.decide(rows)
        blocks["stamp"] = f"Computed at {evidence_provenance.describe(report)}."
        blocks["outcome"] = (f"Outcome under the frozen protocol: **`{outcome}`**."
                             + ("" if not why else " Gates not met:\n\n"
                                + "\n".join(f"- {r['name']}: {g(r['value'], '.3g')} against "
                                            f"{g(r['limit'], '.3g')}" for r in why)))
        blocks["multinma"] = multinma_block(layer)
    blocks["gates"] = gates_block(rows)
    blocks["accuracy"] = accuracy_block(report["accuracy"])
    blocks["hierarchy"] = hierarchy_block(report["hierarchy"])
    blocks["window"] = window_block(report["window"])
    blocks["threads"] = ("One evaluation of a mixed data set under 1, 2 and 8 threads: "
                         + ("the same bytes." if report["threads"]["identical"]
                            else "**different bytes**."))
    blocks["estimation"] = estimation_block(report["estimation_summary"])
    blocks["figures"] = figures_block(args.mode)
    renderer = f"render_aggregate_integration.py --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
