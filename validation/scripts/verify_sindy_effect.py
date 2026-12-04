#!/usr/bin/env python3
"""Recount the sparse-library effect study's reports and hold them to what its pages state
(issue #227). The protocol's accounting rule: every planned replicate, cross-fitting fold,
resample, refit and comparator fit appears in its report as completed or failed with a reason.
This script recounts them from the reports and fails on a difference; it also asserts the facts
the README's prose states of both tiers.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from sindy_effect_common import RULES  # noqa: E402
from sindy_effect_evidence import ENGINE_FIXTURES, SETTINGS  # noqa: E402

PROBLEMS = []


def check(condition, message):
    if not condition:
        PROBLEMS.append(message)


def engine(report, settings):
    sensitivity = min(settings["sensitivity_replicates"], settings["replicates"])
    planned = sum(settings["replicates"] + (sensitivity if noise > 0 else 0)
                  for noise in settings["noise"]) * len(settings.get("fixtures") or ENGINE_FIXTURES)
    check(len(report["rows"]) == planned, f"engine: {len(report['rows'])} rows for {planned} planned")
    for row in report["rows"]:
        where = f"engine {row['fixture']} noise {row['noise']} replicate {row['replicate']} {row['rule']}"
        if row["status"] != "completed":
            check(bool(row["failure"]), f"{where}: failed with no reason")
            continue
        rows = row["rows"]
        check(rows["total"] == rows["fitted"] + rows["evaluated"] + sum(rows["excluded"].values()),
              f"{where}: the rows do not add up")
        check(len(row["solvers"]) == 2, f"{where}: not both solvers")
        for solver in row["solvers"]:
            check(solver["resamples_planned"] == settings["resamples"],
                  f"{where}: {solver['resamples_planned']} resamples planned")
            check(0 <= solver["resamples_failed"] <= solver["resamples_planned"],
                  f"{where}: failed resamples outside their denominator")
    states = [r for r in report["rows"] if r["fixture"] == "states" and r["status"] == "completed"]
    for row in states:
        excluded = row["rows"]["excluded"]
        check(excluded.get("missing_input", 0) == settings["units"] // 10
              and excluded.get("unavailable_context", 0) == settings["units"] // 20,
              "engine states fixture: rows in a state are not counted by their reason")
    check(report["thread_invariance"]["bitwise_identical"],
          "engine: the document depends on the thread count")
    check(len(report["units_change"]) == settings["replicates"], "engine: units replicates missing")
    for row in report["units_change"]:
        lasso = next(s for s in row["solvers"] if s["solver"] == "lasso")
        check(lasso["identical_support"], "engine: the LASSO support moved under a change of units")


def population(report, settings):
    check(list(report["cells"]) == settings["cells"], "population: the cells are not the planned ones")
    for name, cell in report["cells"].items():
        planned = settings["population_replicates"].get(name, settings["population_replicates"]["default"])
        check(cell["planned"] == planned and len(cell["rows"]) == planned,
              f"population {name}: {len(cell['rows'])} replicates for {planned} planned")
        for row in cell["rows"]:
            where = f"population {name} replicate {row['replicate']}"
            if row["status"] != "completed":
                check(bool(row["failure"]), f"{where}: failed with no reason")
                continue
            fits = row["fits"]
            check(fits["failed"] + fits["unconverged"] <= fits["planned"],
                  f"{where}: failed fits outside their denominator")
            # The teacher on every subject and each fold, then each refitted entry and its folds.
            refitted = [e for e in row["entries"] if e["kind"] != "teacher"]
            expected = 1 + settings["folds"] + len(refitted) * (1 + settings["folds"])
            check(fits["planned"] == expected, f"{where}: {fits['planned']} fits for {expected} planned")
            check(any(e["kind"] == "teacher" for e in row["entries"])
                  and any(e["kind"] == "null" for e in row["entries"]),
                  f"{where}: a comparator is missing")
            for entry in row["entries"]:
                check(entry["status"] in ("converged", "unconverged", "failed"),
                      f"{where} {entry['name']}: no status")
                check(entry["status"] != "failed" or bool(entry["failure"]),
                      f"{where} {entry['name']}: failed with no reason")
                check(entry["held_out_score"] is not None or bool(entry["held_out_unavailable"]),
                      f"{where} {entry['name']}: no held-out score and no reason")
            for key in ("proposal", "sensitivity_one_se"):
                for solver in row[key]["solvers"]:
                    check(solver["resamples_planned"] == settings["resamples"],
                          f"{where}: resamples planned")
            split = cell["cell"].get("split")
            check(row["refit_label"] == ("confirmation_split" if split else "exploratory"),
                  f"{where}: the refit's label does not match the proposal's split")
    for name, rows in report["ebe_regression_control"].items():
        check(len(rows) == settings["population_replicates"]["default"],
              f"population: the EBE control of {name} is short")
        for row in rows:
            check(row["status"] == "completed" or bool(row["failure"]),
                  f"population EBE control {name}: failed with no reason")
    enumeration = report["enumeration"]
    check(enumeration is not None and (enumeration["status"] == "completed" or enumeration["failure"]),
          "population: the enumeration cost has no status")


def dosing(report, settings):
    check(len(report["rows"]) == 2 * settings["dosing_replicates"], "dosing: replicates missing")
    for row in report["rows"]:
        where = f"dosing {row['truth']} replicate {row['replicate']}"
        check(row["oracle"]["status"] == "completed" and row["oracle"]["largest_relative"] < 1e-9,
              f"{where}: the engine does not reproduce the recursion")
        if row["status"] != "completed":
            check(bool(row["failure"]), f"{where}: failed with no reason")
            continue
        check(row["circular_proposal_refused"], f"{where}: the circular request was not refused")
        for entry in row["entries"]:
            check(entry["status"] != "failed" or bool(entry["failure"]),
                  f"{where} {entry['name']}: failed with no reason")
            if entry["kind"] == "proposal" and entry["terms"]:
                check(entry["held"] == ["XI_REF_CPRE", "XI_SCALE_CPRE"],
                      f"{where} {entry['name']}: the typed reference and scale are not held")


def series(report, settings):
    check(len(report["rows"]) == settings["series_replicates"], "series: replicates missing")
    for row in report["rows"]:
        where = f"series replicate {row['replicate']}"
        if row["status"] != "completed":
            check(bool(row["failure"]), f"{where}: failed with no reason")
            continue
        check(row["oracle_largest_relative"] < 1e-9,
              f"{where}: the engine does not reproduce the piecewise closed form")
        check(row["rows"]["inputs_are_the_declared_series_values"],
              f"{where}: the sampled inputs are not the declared series values")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "sindy_effect_functions"
    settings = SETTINGS[args.mode]
    for name, verify in (("engine", engine), ("population", population), ("dosing", dosing),
                         ("series", series)):
        path = report_path(layer / "reports", name, args.mode)
        if not path.exists():
            PROBLEMS.append(f"no {args.mode} report for {name}")
            continue
        report = json.loads(path.read_text())
        check(report.get("mode") == args.mode, f"{name}: the report is not of the {args.mode} tier")
        verify(report, settings)
    if PROBLEMS:
        sys.exit("verify_sindy_effect.py:\n  " + "\n  ".join(PROBLEMS))
    print(f"verified the {args.mode} tier of validation/sindy_effect_functions")


if __name__ == "__main__":
    main()
