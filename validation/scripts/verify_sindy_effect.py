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


def stated(layer, reports):
    """What the full tier's README says in prose."""
    from sindy_effect_gates import evaluate, entry_of
    result = evaluate(reports, json.loads((layer / "protocol.json").read_text()))
    check(result["decision"] == "research_only", "stated: the decision is not research_only")
    check(set(result["not_met"]) == {
        "relative_function_error_vs_teacher_met_fraction", "refit_converged_fraction",
        "relative_function_error_vs_truth_after_refit_met_fraction"},
        f"stated: the limits not met are {result['not_met']}")
    stage = result["stage_c"]
    check(not stage["triggered"] and stage["cells_exceeding"] == ["network_teacher"],
          "stated: Stage C's cells are not the ones named")
    cells = reports["population"]["cells"]
    lost = {name: sum(r["status"] != "completed" for r in cell["rows"]) for name, cell in cells.items()}
    check({k: v for k, v in lost.items() if v} == {"sparse_sampling": 2, "realistic_network": 1},
          f"stated: the lost replicates are {lost}")
    for name in ("network_teacher", "realistic_network"):
        for row in cells[name]["rows"]:
            if row["status"] == "completed":
                check(all(not e["terms"] for e in row["entries"] if e["kind"] == "proposal"),
                      f"stated: {name} has a nonconstant proposal")
    base = [r for r in cells["base"]["rows"] if r["status"] == "completed"]
    check(all(entry_of(r, "true_form")["status"] == "converged" for r in base),
          "stated: a true-form refit of the base cell did not converge")
    path = layer / "reports" / "pysindy.json"
    if path.exists():
        report = json.loads(path.read_text())
        check(report["same_support"] == report["compared"], "stated: PySINDy's supports differ")
    path = layer / "reports" / "srnet.json"
    if path.exists():
        refits = [r.get("refit", {}).get("status") for r in json.loads(path.read_text())["rows"]]
        check(sorted(refits) == ["converged", "failed", "failed", "failed", "unconverged"],
              f"stated: the network refits are {refits}")
    path = layer / "reports" / "propofol.json"
    if path.exists():
        report = json.loads(path.read_text())
        fits = report["fits"]
        check(report["status"] == "completed", "stated: the propofol study did not complete")
        score = {e["name"]: e["held_out_score"] for e in report["entries"]}
        close = [v for k, v in score.items() if k not in ("null", "allometric")]
        check(max(close) - min(close) < 0.09, "stated: the propofol entries are not within 0.09")
        lasso = {name: next(s["selected"] for s in arm["proposals"]["teacher_discrepancy"]
                            if s["solver"] == "lasso") for name, arm in report["arms"].items()}
        check("AGE:log_saturating(0.09)" in lasso["maturation"]
              and not any("log_saturating" in t for t in lasso["standard"]),
              "stated: the maturation term is not what the LASSO path selected")
        infants = {e["name"]: e["held_out_by_age_band"]["under 2 y"] for e in report["entries"]}
        check(infants["allometric_maturation"] < infants["standard.proposal_1"]
              < infants["maturation.proposal_0"] < infants["teacher"] < infants["paper_eq10_form"],
              "stated: the order of the entries under two years moved")
        check(next(b["subjects"] for b in report["age_bands"] if b["band"] == "under 2 y") == 66,
              "stated: the subjects under two years are not 66")
        from render_sindy_effect import propofol_teacher_distance
        distance = propofol_teacher_distance(report)
        primary, third, near = (distance[n] for n in (
            "standard.proposal_0", "standard.proposal_2", "maturation.proposal_0"))
        check(near["slices"] < 0.11 and primary["slices"] > 0.7 and near["bands"] < 0.085
              and primary["bands"] < 0.035, "stated: the primaries' distances from the teacher moved")
        check(all(third["slices"] <= d["slices"] and third["bands"] <= d["bands"] for d in distance.values())
              and third["slices"] < 0.07 and third["bands"] < 0.025,
              "stated: the standard library's third proposal is not the closest to the teacher")
        check(distance["standard.proposal_1"]["slices"] > 0.6, "stated: the five-term proposal is near the teacher")
        before = {(a, p["index"]): p["error_vs_teacher"] for a, body in report["arms"].items()
                  for p in body["proposal_expressions"]}
        check(abs(before[("maturation", 0)] - 0.084) < 0.001 and abs(before[("standard", 0)] - 0.088) < 0.001,
              "stated: the primaries' errors on the subjects' rows moved")
        terms = {e["name"]: e["terms"] for e in report["entries"]}
        check(terms["standard.proposal_2"] == ["WT:log", "WT:saturating(0.1)", "AGE:log", "AGE:linear"]
              and terms["standard.proposal_0"] == ["WT:log", "WT:saturating(0.1)", "AGE:linear"],
              "stated: the standard library's proposals moved")
        estimated = next(e for e in report["entries"] if e["name"] == "maturation_estimated.proposal_0")
        check(35.0 * 365.25 * estimated["parameters"]["XI_K2"] < 10.0
              and estimated["held_out_score"] > score["maturation.proposal_0"],
              "stated: the estimated half-value or its score moved")
        form = next(e for e in report["entries"] if e["name"] == "allometric_maturation")
        check(35.0 * 12.0 * form["parameters"]["K_MAT"] < 1.0,
              "stated: the conventional form's half-way age is not under a month")
        check(all(e["status"] == "converged" for e in report["entries"]) and fits["failed"] == 0
              and fits["unconverged"] == 3, "stated: the propofol fits' statuses moved")
        qualified = {e["name"]: e["uncertainty_qualified"] for e in report["entries"]}
        check([k for k, v in qualified.items() if not v] == ["paper_eq10_form"],
              "stated: the propofol uncertainty qualifications moved")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "sindy_effect_functions"
    settings = SETTINGS[args.mode]
    loaded = {}
    for name, verify in (("engine", engine), ("population", population), ("dosing", dosing),
                         ("series", series)):
        path = report_path(layer / "reports", name, args.mode)
        if not path.exists():
            PROBLEMS.append(f"no {args.mode} report for {name}")
            continue
        report = json.loads(path.read_text())
        check(report.get("mode") == args.mode, f"{name}: the report is not of the {args.mode} tier")
        verify(report, settings)
        loaded[name] = report
    if args.mode == "full" and len(loaded) == 4:
        stated(layer, loaded)
    if PROBLEMS:
        sys.exit("verify_sindy_effect.py:\n  " + "\n  ".join(PROBLEMS))
    print(f"verified the {args.mode} tier of validation/sindy_effect_functions")


if __name__ == "__main__":
    main()
