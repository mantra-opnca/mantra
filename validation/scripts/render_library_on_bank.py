#!/usr/bin/env python3
"""Render the library-on-bank study's pages (issue #377) from its report, failing when a statement
of the page no longer holds.

    python3 validation/scripts/render_library_on_bank.py [ROOT] --mode smoke|full [--check]

Every tier states, and this script fails otherwise:

- every planned replicate is in its cell's rows, completed or failed with a reason;
- every searched replicate's path holds the constant-only support and its counts add up
  (failed penalized and unpenalized fits never exceed those attempted, failed resamples never
  exceed those planned);
- the objective searched is never called `LaplaceContinuous`, and the refits' always is.

The full tier's outcome is the protocol's rule applied to `reports/study.json`
(`library_on_bank_common.decide`); it is written only where the protocol is frozen, its digest is
the one the report recorded, and the report was computed at a clean tree.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import library_on_bank_common as common  # noqa: E402
from evidence_tier import (  # noqa: E402
    MODES, asset_name, check_readme_blocks, report_path, splice_readme_blocks)
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "Sparse-library effect search on the PostRe draw bank (issue #377)"
FULL_RECIPE = "library-on-bank-study"


def fail(message):
    raise SystemExit(f"library_on_bank: {message}")


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def g(value, spec=".3g"):
    if value is None:
        return ""
    return format(value, spec)


def checks(report):
    for name, cell in report["population"]["cells"].items():
        if len(cell["rows"]) != cell["planned"]:
            fail(f"{name}: {len(cell['rows'])} rows for {cell['planned']} planned replicates")
        for row in cell["rows"]:
            if row["status"] != "completed" and not row.get("failure"):
                fail(f"{name} replicate {row['replicate']}: failed with no reason")
            for rule, item in row.get("rules", {}).items():
                fits = item["fits"]
                if (fits["penalized_failed"] > fits["penalized"]
                        or fits["unpenalized_failed"] > fits["unpenalized"]
                        or item["resamples_failed"] > item["resamples_planned"]
                        or item["path_entries"] < 2):
                    fail(f"{name} replicate {row['replicate']} ({rule}): the counts do not add up")
    for row in report["many"]["rows"]:
        if row["status"] != "completed" and not row.get("failure"):
            fail(f"many {row['scenario']} replicate {row['replicate']}: failed with no reason")


def population_block(cells, raw):
    rows = []
    for name, c in cells.items():
        b, t = c["bank"], c["teacher"]
        rows.append([
            name, raw[name]["teacher_route"].replace("_", " "), f"{c['searched']}/{c['planned']}",
            f"{b['nonconstant']}/{c['planned']}", f"{t['nonconstant']}/{c['planned']}",
            g(b["class_support_recovered"], ".2f"), g(t["class_support_recovered"], ".2f"),
            g(b["refit_error_vs_truth"]), g(t["refit_error_vs_truth"]),
            f"{b['refit_converged']}/{c['planned']}", g(b["held_out_vs_teacher_route"], "+.4f"),
            g(b["held_out_vs_true_form"], "+.4f"), g(b["stability"], ".2f")])
    return table(
        ["cell", "teacher route", "searched", "nonconstant, bank", "nonconstant, teacher",
         "class support, bank", "class support, teacher", "error after refit, bank",
         "error after refit, teacher", "refits converged", "held-out less teacher route's",
         "held-out less true form's", "selection frequency"], rows, left=2)


def rules_block(cells):
    rows = [[name, f"{c['bank']['nonconstant']}/{c['planned']}",
             f"{c['bank']['bic_nonconstant']}/{c['planned']}",
             f"{c['teacher']['nonconstant']}/{c['planned']}",
             f"{c['teacher']['one_se_nonconstant']}/{c['planned']}",
             g(c["bank"]["class_support_recovered"], ".2f"),
             g(c["bank"]["bic_class_support_recovered"], ".2f")]
            for name, c in cells.items()]
    return table(["cell", "nonconstant: bank one_se", "bank bic", "teacher, teacher_discrepancy",
                  "teacher, one_se", "class support: bank one_se", "bank bic"], rows)


def support_block(cells):
    rows = [[name, f"{c['searched']}/{c['planned']}",
             f"{c['bank']['path_failures']}/{c['bank']['path_entries']}",
             f"{c['bank']['resamples_failed']}/{c['bank']['resamples_planned']}",
             f"{c['bank']['redrawn_replicates']}/{c['planned']}", c["bank"]["redrawn_subjects"],
             f"{c['bank']['left_over_tails']}/{c['planned']}"]
            for name, c in cells.items()]
    return table(["cell", "searched", "path entries with no fit", "failed resamples",
                  "replicates with a redraw round", "subjects redrawn",
                  "replicates with tails after the last round"], rows)


def failures_block(report):
    lines = []
    for name, cell in report["population"]["cells"].items():
        for row in cell["rows"]:
            if row["status"] != "completed":
                lines.append(f"- `{name}` replicate {row['replicate']}: {row['failure']}")
            for rule, why in (row.get("search_failures") or {}).items():
                if row["status"] == "completed":
                    lines.append(f"- `{name}` replicate {row['replicate']}, `{rule}` search: {why}")
            if row.get("refit_failure"):
                lines.append(f"- `{name}` replicate {row['replicate']}, refit: {row['refit_failure']}")
    for row in report["many"]["rows"]:
        if row["status"] != "completed":
            lines.append(f"- many `{row['scenario']}` replicate {row['replicate']}: {row['failure']}")
    return "\n".join(lines) if lines else "No replicate, search or refit failed."


def many_block(many):
    rows = []
    for scenario, s in many.items():
        for method, m in s["methods"].items():
            rows.append([scenario, method.replace("_", " "), f"{s['completed']}/{s['planned']}",
                         g(m["tpr"], ".2f"), g(m["fpr"], ".2f"), f"{m['exact']}/{s['planned']}"])
    text = table(["scenario", "method", "replicates", "true positive rate", "false positive rate",
                  "exact set"], rows, left=2)
    notes = [f"`{scenario}`: {s['nonlinear_selected']} of the {s['covariates_selected']} covariates the "
             f"primary rule selected were selected by an exponential term alone, on a linear truth."
             for scenario, s in many.items()]
    return text + "\n\n" + "\n".join(notes)


def cost_block(cells, many):
    rows = [[name, g(c["bank"]["seconds"], ".1f"), g(c["bank"]["search_seconds"], ".1f"),
             g(c["teacher"]["seconds"], ".1f")] for name, c in cells.items()]
    text = table(["cell", "bank arm, seconds", "of which the one_se search", "teacher route, seconds"], rows)
    rows = [[scenario, g(s["search_seconds"], ".1f")] + [g(s["recorded_seconds"][m], ".1f")
                                                        for m in ("draw_lasso", "draw_stepwise", "exact_stepwise")]
            for scenario, s in many.items()]
    return text + "\n\n" + table(["scenario", "bank library search, seconds", "draw LASSO (recorded)",
                                  "draw stepwise (recorded)", "exact stepwise (recorded)"], rows)


def stand_in_block(s):
    n = s["replicates"]
    return table(["quantity", "value"], [
        ["`one_se` selects exactly the teacher route's terms", f"{s['same_one_se']}/{n}"],
        ["`bic` selects exactly the teacher route's terms", f"{s['same_bic']}/{n}"],
        ["function error, bank's fit of the selected support less its exact refit's: median",
         g(s["refit_gap_median"], ".2g")],
        ["the same, 90th percentile", g(s["refit_gap_p90"], ".2g")],
        ["the same, largest", g(s["refit_gap_max"], ".2g")],
        ["seconds, search under `one_se` (median)", g(s["seconds"]["search_one_se"], ".1f")],
        ["seconds, search under `bic` (median)", g(s["seconds"]["search_bic"], ".1f")],
        ["seconds, the exact refits (median)", g(s["seconds"]["refit"], ".1f")]])


def gates_block(gate_rows):
    word = {True: "met", False: "not met", None: "no value"}
    return table(["limit", "value", "limit's number", "outcome", "teacher route's value"],
                 [[row["gate"], g(row["value"]), g(row["limit"]), word[row["met"]], g(row["teacher"])]
                  for row in gate_rows])


def figures_block(mode):
    stems = ["selection", "error", "held_out"] + (["cost"] if mode == "full" else [])
    return "\n\n".join(f"![{stem}](assets/{asset_name(stem, 'png', mode)})" for stem in stems)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation/library_on_bank"
    protocol, digest = common.load_protocol()
    report = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    checks(report)
    gate_rows, cells = common.gates(report, protocol)
    many = common.many_summary(report["many"])
    blocks = {}
    if args.mode == "full":
        if protocol["status"] != "frozen" or report.get("protocol_digest") != digest:
            fail("the full report was not computed under the frozen protocol")
        if report.get("working_tree_dirty"):
            fail("the full report was computed at a tree with uncommitted changes")
        outcome, why = common.decide(gate_rows, protocol)
        blocks["stamp"] = (
            f"Computed at {evidence_provenance.describe(report)}, {report['wall_seconds'] / 60:.0f} "
            f"minutes; the teacher route read from "
            f"`{report['population']['recorded_teacher_route']['report']}` "
            f"(computed at `{report['population']['recorded_teacher_route']['head'][:10]}`).")
        blocks["outcome"] = (f"Outcome under the frozen protocol: **`{outcome}`**."
                             + ("" if not why else " Limits not met:\n\n" + "\n".join(f"- {w}" for w in why)))
        blocks["gates"] = gates_block(gate_rows)
    blocks["population"] = population_block(cells, report["population"]["cells"])
    blocks["rules"] = rules_block(cells)
    blocks["support"] = support_block(cells)
    blocks["many"] = many_block(many)
    if args.mode == "full":
        blocks["cost"] = cost_block(cells, many)
        blocks["stand_in"] = stand_in_block(common.stand_in_summary(report))
    blocks["failures"] = failures_block(report)
    blocks["figures"] = figures_block(args.mode)
    renderer = f"render_library_on_bank.py --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
