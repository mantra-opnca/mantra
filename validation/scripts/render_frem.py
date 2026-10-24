#!/usr/bin/env python3
"""Render the FREM evidence pages (issue #212) from their reports, failing when a statement of
the page no longer holds.

    python3 validation/scripts/render_frem.py [ROOT] --page exactness [--check]
    python3 validation/scripts/render_frem.py [ROOT] --page recovery --mode smoke|full [--check]

The exactness page (`validation/frem/exactness/README.md`, every commit) states: every subject's
term within `1e-9` of the oracle; every wrong objective at least `1e6` times as far from the exact
one as the production objective; the gram document's objective `ln 1000` per observed weight above
the kilogram one with no mode moved; the translation identity within `1e-8`; `B_S`, `V_S` within
`1e-12` of the sweep; the closure's derivatives within `1e-6`; the duplicated covariate refused.

The recovery page (`validation/frem/README.md`, full; `README.smoke.md`, smoke) states: every
command of the support matrix runs or is refused by name; on complete data the fixed-effect
control's coefficients and IIV are FREM's within `1e-4` and the objective identity holds within
`1e-3`; and, in the full tier, every verdict a non-stress scenario declares holds.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    MODES,
    asset_name,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from readme_blocks import render as render_blocks  # noqa: E402
from readme_blocks import table as aligned_table  # noqa: E402

TITLE = "FREM recovery and the fixed-effect identity (issue #212)"
FULL_RECIPE = "frem-recovery"


def table(headers, rows, left=1):
    return aligned_table(headers, ["---"] * left + ["---:"] * (len(headers) - left), rows)


def fail(message):
    raise SystemExit(f"frem: {message}")


def g(value, spec=".3g"):
    return "" if value is None else format(value, spec)


def exactness_blocks(report):
    oracle = report["oracle"]
    largest = max(row["absolute_error"] for row in oracle)
    if largest > 1e-9:
        fail(f"a subject's term is {largest:g} from the oracle")
    rows = [[f"{r['subject']} ({r['pattern']}, weight in {r['weight_unit']})", g(r["mantra"], ".10g"),
             g(r["oracle"], ".10g"), g(r["absolute_error"], ".2g")] for r in oracle]
    oracle_table = table(["subject", "MANTRA", "oracle", "absolute error"], rows)
    mutants = report["mutants"]
    for m in mutants:
        if m["margin"] < 1e6:
            fail(f"mutant {m['mutant']} is only {m['margin']:g} times as far as production")
    mutant_table = table(
        ["wrong objective", "what it computes", "distance from exact (nats)", "times production's distance"],
        [[m["mutant"], m["description"], g(m["distance_from_exact"]), g(m["margin"], ".2e")] for m in mutants],
        left=2,
    )
    units = report["units"]
    if units["shift_error"] > 1e-9 or units["largest_mode_change"] > 1e-9:
        fail("the unit change moved the objective by other than ln 1000 per weight, or moved a mode")
    identity = max(p["largest_difference"] for p in report["identity"])
    if identity > 1e-8:
        fail(f"the translation identity is off by {identity:g}")
    conditioning = report["conditioning"]
    if conditioning["largest_absolute_error"] > 1e-12:
        fail("B_S or V_S is off the sweep")
    derivatives = report["derivatives"]
    if max(derivatives["largest_gradient_relative_error"], derivatives["largest_hessian_error_over_scale"]) > 1e-6:
        fail("the closure's derivatives are off the differences")
    if not report["refusals"]["duplicated_covariate"]:
        fail("the duplicated covariate was not refused")
    checks = table(["check", "result"], [
        ["weight in g against kg: objective shift", f"{units['objective_shift']:.12g} (ln 1000 × {units['observed_weights']:g} = {units['expected_shift']:.12g})"],
        ["weight in g against kg: largest mode change", g(units["largest_mode_change"], ".2g")],
        [f"translation identity, {len(report['identity'])} points, 3 complete subjects", f"largest difference {identity:.2g}"],
        [f"B_S and V_S against the sweep, {conditioning['random_blocks']} random blocks", f"largest error {conditioning['largest_absolute_error']:.2g}"],
        [f"closure gradient against differences ({derivatives['coordinates']} coordinates, {derivatives['frem_coordinates']} FREM)", f"largest relative error {derivatives['largest_gradient_relative_error']:.2g}"],
        ["closure Hessian against differences of the gradient", f"largest error over its scale {derivatives['largest_hessian_error_over_scale']:.2g}"],
        ["a duplicated covariate (singular joint block)", "refused: " + report["refusals"]["duplicated_covariate"].split(":")[0]],
    ])
    return {"oracle": oracle_table, "mutants": mutant_table, "checks": checks}


def recovery_blocks(report, mode):
    support = report["support"]
    for row in support:
        if row["outcome"] == "failed":
            fail(f"`mantra {row['command']}` failed without naming FREM: {row['message']}")
    support_table = table(["command", "outcome"], [[f"`{r['command']}`", r["outcome"]] for r in support], left=2)
    blocks = {"support": support_table}
    rows = []
    for scenario in report["scenarios"]:
        for name, entry in scenario["estimands"].items():
            verdict = scenario.get("verdicts", {}).get(name, {})
            mark = "" if not verdict else ("ok" if all(verdict.values()) else "MISSED")
            rows.append([scenario["scenario"], name, g(entry["truth"], ".4g"), g(entry["mean"], ".4g"),
                         g(entry["relative_bias"], ".3f"), g(entry["rmse"], ".3g"),
                         g(entry.get("coverage"), ".2f"), mark])
    blocks["recovery"] = table(
        ["scenario", "estimand", "truth", "mean", "relative bias", "RMSE", "95% coverage", "verdict"],
        rows, left=2)
    counts = table(["scenario", "replicates", "failed", "unconverged", "base model unconverged", "stress"], [
        [s["scenario"], s["replicates"], s["failed"], s["unconverged"], s.get("base_unconverged", ""),
         "yes" if s["stress"] else ""]
        for s in report["scenarios"]])
    blocks["counts"] = counts
    ffem_rows = []
    for scenario in report["scenarios"]:
        f = scenario.get("ffem")
        if not f:
            continue
        if f["converged"] and (f["largest_coefficient_difference"] > 1e-4 or f["largest_variance_difference"] > 1e-4
                               or f["largest_objective_identity_difference"] > 1e-3):
            fail(f"{scenario['scenario']}: the fixed-effect control differs from FREM beyond its tolerance")
        ffem_rows.append([scenario["scenario"], f"{f['converged']} of {f['replicates']}",
                          g(f["largest_coefficient_difference"], ".2g"), g(f["largest_variance_difference"], ".2g"),
                          g(f["largest_objective_identity_difference"], ".2g")])
    blocks["ffem"] = table(["scenario", "control fits converged", "largest |b - B_all|",
                            "largest |omega - V_all|", "largest |FREM - (FFEM + covariate density)|"], ffem_rows)
    blocks["runtime"] = table(["scenario", "FREM fit (s, median)", "base fit (s, median)",
                               "FREM peak RSS (MB)", "base peak RSS (MB)"], [
        [s["scenario"], g(s["runtime"]["frem_fit_seconds_median"], ".3g"), g(s["runtime"]["base_fit_seconds_median"], ".3g"),
         g((s["runtime"]["frem_peak_rss_bytes_median"] or 0) / 1e6, ".0f"),
         g((s["runtime"]["base_peak_rss_bytes_median"] or 0) / 1e6, ".0f")] for s in report["scenarios"]])
    forest = report.get("forest", [])
    blocks["figures"] = "\n\n".join([
        f"![Relative bias per estimand]({'assets/' + asset_name('recovery_bias', 'png', mode)})",
        f"![Coverage of the 95% intervals]({'assets/' + asset_name('recovery_coverage', 'png', mode)})",
        f"![One replicate's CL contrasts]({'assets/' + asset_name('forest', 'png', mode)})",
        table(["contrast", "CL ratio", "95% interval"],
              [[r["label"], g(r["ratio"], ".3f"), f"{r['low']:.3f} to {r['high']:.3f}"] for r in forest]),
    ])
    if mode == "full":
        follow = Path(report["_root"]) / "validation/frem/reports/follow_up_rich_complete.json"
        if follow.exists():
            f = json.loads(follow.read_text())
            scenario = f["scenarios"][0]
            rows = [[name, g(e["truth"], ".4g"), g(e["relative_bias"], ".3f"), g(e.get("coverage"), ".3f"),
                     e.get("coverage_replicates", "")]
                    for name, e in scenario["estimands"].items() if e.get("coverage") is not None]
            blocks["follow_up"] = (f"Post hoc: `{f['follow_up_of']}` at {f['replicates']} replicates "
                                   f"(the first 100 are the main run's), revision `{f.get('head', '')[:12]}`, "
                                   f"{scenario['failed']} failed, {scenario['unconverged']} unconverged.\n\n"
                                   + table(["estimand", "truth", "relative bias", "95% coverage", "replicates"], rows))
        else:
            blocks["follow_up"] = "Not run."
        missed = [(s["scenario"], name) for s in report["scenarios"] for name, v in s.get("verdicts", {}).items()
                  if not all(v.values())]
        blocks["verdicts"] = ("Every declared tolerance holds." if not missed else
                              "Tolerances missed: " + ", ".join(f"{s} {n}" for s, n in missed) + ".")
    return blocks


def pharmpy_blocks(report):
    if report["largest_point_difference"] > 1e-9 or report["largest_effect_difference"] > 1e-9:
        fail("MANTRA and Pharmpy disagree beyond rounding")
    point = table(["quantity", "MANTRA", "Pharmpy", "difference"],
                  [[r["quantity"], g(r["mantra"], ".6g"), g(r["pharmpy"], ".6g"), g(r["difference"], ".2g")]
                   for r in report["point"]])
    effects = table(["parameter ratio at", "Pharmpy draw mean", "same draws, formula", "at the estimate"],
                    [[e["quantity"], g(e["pharmpy_draw_mean"], ".6g"), g(e["formula_draw_mean"], ".6g"),
                      g(e["at_estimate"], ".6g")] for e in report["effects"]])
    stamp = "" if not report.get("head") else f"Revision `{report['head'][:12]}`"             + (" (working tree dirty)" if report.get("working_tree_dirty") else "") + ". "
    return {"pharmpy": f"{stamp}pharmpy-core {report['pharmpy_core']}, {report['subjects']} subjects, "
                       f"{report['draws']} draws, fit converged: {report['fit_converged']}.\n\n"
                       f"Coefficients (`each`: the covariate alone; `all`: mutually adjusted) and unexplained "
                       f"variability (SD):\n\n{point}\n\nCovariate effects (ratio to the data mean's parameter):\n\n{effects}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--page", required=True, choices=["exactness", "recovery", "pharmpy"])
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.page == "pharmpy":
        report = json.loads((root / "validation/frem/pharmpy/reports/comparison.json").read_text())
        render_blocks(root / "validation/frem/pharmpy/README.md", pharmpy_blocks(report), args.check,
                      "python3 validation/scripts/render_frem.py . --page pharmpy")
        return
    if args.page == "exactness":
        report = json.loads((root / "validation/frem/exactness/reports/exactness.json").read_text())
        render_blocks(root / "validation/frem/exactness/README.md", exactness_blocks(report), args.check,
                      "python3 validation/scripts/render_frem.py . --page exactness")
        return
    if args.mode is None:
        fail("--page recovery needs --mode")
    layer = root / "validation/frem"
    report = json.loads(report_path(layer / "reports", "recovery", args.mode).read_text())
    report["_root"] = str(root)
    blocks = recovery_blocks(report, args.mode)
    renderer = f"render_frem.py . --page recovery --mode {args.mode}"
    if args.check:
        check_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE, renderer)
    else:
        splice_readme_blocks(layer, args.mode, blocks, TITLE, FULL_RECIPE)


main()
