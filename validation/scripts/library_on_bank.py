#!/usr/bin/env python3
"""Issue #377 (research): the sparse-library effect search on a PostRe draw bank, beside the
teacher route of issue #227 and exact refits.

Two parts, both on populations simulated by numpy alone:

- **population**: the covariate cells of issue #227's population study. Each recorded replicate's
  population is regenerated from its seed and checked against the recorded null comparator's
  objective; the null-slot model is fitted, one draw bank built, `mantra postre library` run under
  its two complexity rules, and the primary rule's proposals lowered and refitted exactly by
  `propose-effect refit` over the recorded run's folds. The teacher route's numbers are read from
  the recorded report (`validation/sindy_effect_functions/reports/population.json`), never rerun.
  One added cell, `strong_saturating`, runs the teacher route fresh beside the bank.
- **many**: the complete-data scenarios of PostRe's many-covariate study, clearance's axis alone,
  with a library that holds a linear and two exponential terms per covariate on linear truths.
  Each replicate's events are checked by the recorded digest; the recorded draw LASSO, draw
  stepwise and exact stepwise selections are read from `validation/postre/many/reports/many.json`.

Every failure stays in its row. The smoke tier runs the base and null cells and the smoke scenario
once, with a fresh teacher route (the smoke tier has no recorded full run to reuse).
"""
import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
import library_on_bank_common as common  # noqa: E402
import sindy_effect_population as population  # noqa: E402
from score_study_common import null_model  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    LASSO, REFIT_REQUEST_SCHEMA, ROOT, class_support, function_error, numeric_input,
    proposal_values, read_json, run, write_json)

LAYER = ROOT / "validation" / "library_on_bank"
RECORDED_POPULATION = ROOT / "validation/sindy_effect_functions/reports/population.json"
RECORDED_MANY = ROOT / "validation/postre/many/reports/many.json"
POPULATION_SEED = 227  # `sindy_effect_evidence.SEED`
RULES = ("one_se", "bic")  # the first is primary: its proposals are refitted

# Question 2 of the issue: a saturating renal term three times the base cell's over a wide range,
# which moves the extreme subjects' clearance by about two log units.
population.TRUTHS["strong_saturating"] = dict(
    f=lambda v: 0.75 * population.ln_wt(v) + 3.0 * population.sat(v),
    terms=["WT:log", "CRCL:saturating(0.5)"],
    form=(f"exp(T1 * log({population.WT}) + T2 * ({population.CRCL} / (0.5 + {population.CRCL}) - 0.6666666666666666))",
          {"T1": 0.5, "T2": 0.5},
          lambda p, v: p["T1"] * population.ln_wt(v) + p["T2"] * population.sat(v)))
FRESH_CELLS = {"strong_saturating": {**population.BASE_CELL, "truth": "strong_saturating",
                                     "crcl_range": (8.0, 290.0)}}

REUSED_CELLS = ["base", "null", "few_subjects", "many_subjects", "sparse_sampling", "high_iiv",
                "high_residual", "correlated_inputs", "narrow_coverage", "linear_and_exponential",
                "teacher_misspecified", "library_misspecified", "confirmation_split", "realistic"]
SETTINGS = {
    "smoke": {"draws": 500, "resamples": 5, "threads": 4, "folds": 2, "lambdas": 12,
              "reused": [], "fresh": ["base", "null"], "replicates": {"default": 1},
              "many": ["smoke"], "many_replicates": 1, "network_iterations": 200},
    # The first replicates of each recorded cell (all twenty of the base and null cells), and the
    # first ten of each many-covariate scenario: one replicate's search under the fold rule costs
    # about a minute, against the teacher route's seconds.
    "full": {"draws": 1000, "resamples": 30, "threads": 8, "folds": 5, "lambdas": LASSO["lambdas"],
             "reused": REUSED_CELLS, "fresh": ["strong_saturating"],
             "replicates": {"default": 10, "base": 20, "null": 20},
             "many": ["rich", "sparse"], "many_replicates": 10, "network_iterations": 3000},
}
TARGET = {"individual_parameter": "EFF_i", "scope": "continuous", "chart": {"kind": "log"},
          "unit": "1", "constant": "absorbed"}


def step(argv, out, name):
    """Runs one command; its seconds under `name`, and its failure's last words or None."""
    result, seconds = run(argv)
    out["seconds"][name] = round(seconds, 3)
    return None if result.returncode == 0 else result.stderr.strip()[-300:]


def slotted_null(path):
    """The null model with clearance reading a slot at its log chart's null value."""
    write_json(path, null_model())
    write_json(str(path) + ".ops", population.slot({"op": "constant", "value": 1.0}))
    result, _ = run(["model", "apply", path, "--op", f"@{path}.ops"])
    if result.returncode != 0:
        raise RuntimeError(f"null model: {result.stderr.strip()[-300:]}")


def bank_request(settings, library, seed):
    return {"schema_version": "mantra.postre-request/v1alpha1",
            "bank": {"axes": ["CL", "V"], "seed": seed,
                     "design": {"kind": "importance_draws", "draws": settings["draws"]}},
            "library": library}


def library_section(settings, inputs, library, rule, seed, split=None):
    section = {
        "target": TARGET, "axis": "CL", "inputs": inputs,
        "library": {"inputs": library, "interactions": [], "collinearity": 0.98},
        "column_scale": "per_column_sd", "lambdas": settings["lambdas"],
        "min_ratio": LASSO["min_ratio"], "max_iterations": 200,
        "complexity": ({"kind": "one_se", "folds": settings["folds"], "seed": seed}
                       if rule == "one_se" else {"kind": "bic"}),
        "resampling": {"resamples": settings["resamples"], "seed": seed + 1,
                       "retain_min_frequency": 0.2, "max_proposals": 3, "scope": "chosen_penalty"},
        "coefficient_prefix": "XI"}
    if split is not None:
        section["split"] = split
    return section


def search(work, settings, inputs, library, seed, out, split=None):
    """The null-slot fit, the bank and the search under each rule. Returns the reports by rule
    (None where the search failed); `out` gets the seconds and failures."""
    model, events, fit, bank = (work / "null.model.json", work / "events.json",
                                work / "null.fit.json", work / "bank.json")
    slotted_null(model)
    failure = step(["fit", model, events, "--output", fit, "--max-iterations", 300, "--threads",
                    settings["threads"]], out, "null_fit")
    if failure:
        out.update(status="failed", failure=f"null fit: {failure}")
        return None
    fitted = read_json(fit)
    out["null_fit"] = {"objective": fitted["objective"], "converged": fitted["converged"]}
    reports = {}
    for rule in RULES:
        request = bank_request(settings, library_section(settings, inputs, library, rule, seed, split), seed)
        write_json(work / f"bank.{rule}.request.json", request)
        if rule == RULES[0]:
            failure = step(["postre", "bank", model, events, "--fit-result", fit, "--request",
                            work / f"bank.{rule}.request.json", "--threads", settings["threads"],
                            "--output", bank], out, "bank")
            if failure:
                out.update(status="failed", failure=f"bank: {failure}")
                return None
        failure = step(["postre", "library", model, events, "--fit-result", fit, "--bank", bank,
                        "--request", work / f"bank.{rule}.request.json", "--threads",
                        settings["threads"], "--output", work / f"search.{rule}.json"],
                       out, f"search_{rule}")
        reports[rule] = None if failure else read_json(work / f"search.{rule}.json")
        if failure:
            out["search_failures"][rule] = failure
    return reports


def rule_row(report, library, truth_terms, truth_at, at):
    """What one rule's search selected, beside the truth."""
    chosen = next(p for p in report["proposals"] if p["selected"]) if report["proposals"] else None
    selected = report["selected"]
    truth_classes = None if truth_terms is None else class_support(report, truth_terms)
    row = {
        "selected": selected, "nonconstant": bool(selected),
        "class_support_recovered": (None if truth_classes is None
                                    else class_support(report, selected) == truth_classes),
        "error_vs_truth": None, "value_change": None,
        "path_entries": len(report["path"]),
        "path_failures": sum(e["failure"] is not None for e in report["path"]),
        "resamples_planned": report["stability"]["planned"],
        "resamples_failed": len(report["stability"]["failed"]),
        "selected_class_support_frequency": report["stability"]["selected_class_support_frequency"],
        "class_support_jaccard_median": report["stability"]["class_support_jaccard_median"],
        "fits": report["fits"], "tails": len(report.get("tails", [])),
        "redraw_rounds": len(report.get("redraws", [])),
        "redrawn_subjects": sorted({s for r in report.get("redraws", []) for s in r["subjects"]}),
        "proposals": len(report["proposals"]), "unfitted_supports": len(report["unfitted_supports"]),
    }
    if chosen is not None:
        item = {"constant": 0.0, "coefficients": chosen["coefficients"]}
        row["error_vs_truth"] = function_error(
            proposal_values(None, {"library": {"inputs": library}}, item, at), truth_at)
        row["value_change"] = chosen["value_change"]
    return row


def refit(work, settings, report, library, truth, at, truth_at, fold_seed, forms, out):
    """The primary rule's proposals refitted exactly beside the null and the declared forms."""
    comparators = [{"kind": "null"}] + [
        {"kind": "form", "name": name, "expression": expression,
         "parameters": [{"id": k, "value": v, "domain": "positive" if k == "T2" else "real"}
                        for k, v in starts.items()]}
        for name, (expression, starts, _) in forms.items()]
    write_json(work / "bank.refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA,
        "proposals": [p["index"] for p in report["proposals"]], "shape": "held",
        "max_iterations": 300, "comparators": comparators,
        "held_out": {"folds": settings["folds"], "seed": fold_seed}, "uncertainty": False})
    failure = step(["propose-effect", "refit", work / "null.model.json", work / "events.json",
                    work / f"search.{RULES[0]}.json", work / "bank.refit.request.json", "--fit",
                    work / "null.fit.json", "--threads", settings["threads"], "--output",
                    work / "bank.refits.json"], out, "refit")
    if failure:
        out["refit_failure"] = failure
        return
    refits = read_json(work / "bank.refits.json")
    out["refit_label"] = refits["label"]
    out["entries"] = []
    for entry in refits["entries"]:
        parameters = {p["id"]: p["value"] for p in entry["parameters"]}
        held = entry["held_out"]
        row = {"name": entry["name"], "kind": entry["kind"], "terms": entry["terms"],
               "status": entry["status"], "failure": entry["failure"],
               "objective": entry["objective"], "held_out_score": held["score"],
               "held_out_unavailable": held["unavailable"], "error_vs_truth": None,
               "fits": 1 + len(held["folds"]),
               "failed_fits": (entry["status"] == "failed") + sum(
                   f["failure"] is not None for f in held["folds"]),
               "unconverged_fits": (entry["status"] == "unconverged") + sum(
                   f["training_converged"] is False for f in held["folds"])}
        if entry["status"] != "failed":
            if entry["kind"] == "proposal":
                item = {"constant": 0.0, "coefficients": [
                    {"term": p["term"], "value": parameters[p["id"]]}
                    for p in entry["lowered"] if p["role"] == "coefficient"]}
                values = proposal_values(None, {"library": {"inputs": library}}, item, at)
            elif entry["kind"] == "form":
                values = forms[entry["name"]][2](parameters, at)
            else:
                values = np.zeros(len(truth_at))
            row["error_vs_truth"] = function_error(values, truth_at)
        out["entries"].append(row)


def teacher_summary(recorded):
    """The recorded teacher route of one replicate, as the bank arm is compared with it."""
    if recorded.get("status") != "completed":
        return {"status": recorded.get("status"), "failure": recorded.get("failure")}
    lasso = next(s for s in recorded["proposal"]["solvers"] if s["solver"] == "lasso")
    entries = {e["name"]: e for e in recorded["entries"]}
    primary = entries.get(f"proposal_{lasso['proposal']}")
    conventional = [entries[n]["held_out_score"] for n in population.FORMS
                    if n in entries and entries[n]["held_out_score"] is not None]
    score = lambda name: entries[name]["held_out_score"] if name in entries else None  # noqa: E731
    return {
        "status": "completed", "selected": lasso["selected"], "nonconstant": lasso["nonconstant"],
        "class_support_recovered": lasso["class_support_recovered"],
        "error_vs_truth": lasso["error_vs_truth"],
        "one_se_nonconstant": next(s for s in recorded["sensitivity_one_se"]["solvers"]
                                   if s["solver"] == "lasso")["nonconstant"],
        "refit_status": primary and primary["status"],
        "refit_held_out_score": primary and primary["held_out_score"],
        "refit_error_vs_truth": primary and primary["error_vs_truth"],
        "teacher_held_out_score": score("teacher"), "true_form_held_out_score": score("true_form"),
        "null_held_out_score": score("null"), "null_objective": entries["null"]["objective"],
        "best_conventional_held_out_score": min(conventional) if conventional else None,
        "seconds": recorded["seconds"], "fits": recorded["fits"]}


def population_replicate(name, cell, index, settings, work, recorded):
    """One replicate of a population cell: the bank arm, beside the teacher route (recorded, or
    run here for a cell with no recorded run)."""
    seed = POPULATION_SEED + 17 * len(name)
    out = {"replicate": index, "status": "completed", "failure": None, "seconds": {},
           "search_failures": {}, "rules": {}, "entries": None, "refit_failure": None}
    truth = population.TRUTHS[cell["truth"]]
    if recorded is None:
        # No recorded run: the teacher route here, on the same population.
        fresh = population.replicate(cell, index, {**settings, "resamples": settings["resamples"]},
                                     work, seed)
        fresh.pop("curves", None)
        out["teacher"] = teacher_summary(fresh)
        out["teacher"]["source"] = "run_here"
    else:
        out["teacher"] = teacher_summary(recorded)
        out["teacher"]["source"] = "recorded"
    events, covariates = population.simulate(cell, np.random.default_rng([seed, index]))
    write_json(work / "events.json", events)
    library = population.LIBRARIES[cell["library"]]
    inputs = [numeric_input("WT", "kg"), numeric_input("CRCL", "mL/min")]
    started = time.perf_counter()
    reports = search(work, settings, inputs, library, seed + index, out, cell.get("split"))
    if reports is None:
        return out
    # The regenerated population is the recorded one: the null model's objective is the recorded
    # null comparator's, each found from its own start.
    recorded_null = out["teacher"].get("null_objective")
    out["anchor"] = {"recorded_null_objective": recorded_null,
                     "null_objective": out["null_fit"]["objective"],
                     "difference": (None if recorded_null is None or cell.get("split")
                                    else abs(recorded_null - out["null_fit"]["objective"]))}
    at = {key: np.asarray(value) for key, value in covariates.items()}
    truth_at = truth["f"](at)
    for rule, report in reports.items():
        if report is not None:
            out["rules"][rule] = rule_row(report, library, truth["terms"], truth_at, at)
    primary = reports[RULES[0]]
    if primary is None:
        out.update(status="failed", failure=f"search: {out['search_failures'][RULES[0]]}")
        return out
    out["bank_checks"] = {key: read_json(work / "bank.json")["checks"][key]
                          for key in ("passed", "smallest_effective_sample_size", "largest_pareto_k")}
    forms = dict(population.FORMS)
    if truth["form"] is not None:
        forms["true_form"] = truth["form"]
    refit(work, settings, primary, library, truth, at, truth_at, seed + index, forms, out)
    out["seconds"]["bank_arm"] = round(time.perf_counter() - started, 3)
    return out


def population_part(settings, scratch):
    recorded = read_json(RECORDED_POPULATION) if settings["reused"] else None
    table = {name: population.cells({"cells": [name]})[name] for name in settings["reused"]}
    for name in settings["fresh"]:
        table[name] = FRESH_CELLS.get(name) or population.cells({"cells": [name]})[name]
    cells = {}
    for name, cell in table.items():
        reused = name in settings["reused"]
        planned = settings["replicates"].get(name, settings["replicates"]["default"])
        if reused and recorded["cells"][name]["planned"] < planned:
            sys.exit(f"cell {name}: the recorded run planned {recorded['cells'][name]['planned']} "
                     f"replicates, fewer than {planned}")
        rows = []
        for index in range(planned):
            work = scratch / f"{name}_{index}"
            work.mkdir()
            carried = recorded["cells"][name]["rows"][index] if reused else None
            try:
                rows.append(population_replicate(name, cell, index, settings, work, carried))
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                rows.append({"replicate": index, "status": "failed", "seconds": {}, "rules": {},
                             "failure": f"{type(error).__name__}: {error}"[-400:]})
            print(f"population {name} replicate {index}: {rows[-1]['status']} "
                  f"({rows[-1]['seconds'].get('bank_arm')} s)", flush=True)
        cells[name] = {"cell": {k: v for k, v in cell.items()}, "planned": planned,
                       "teacher_route": "recorded" if reused else "run_here",
                       "well_specified": population.well_specified(cell), "rows": rows}
    source = None if recorded is None else {
        "report": str(RECORDED_POPULATION.relative_to(ROOT)), "head": recorded.get("head"),
        "working_tree_dirty": recorded.get("working_tree_dirty")}
    return {"cells": cells, "recorded_teacher_route": source}


# ----------------------------------------------------------------------------------------------
# The many-covariate scenarios


def load_many(mode):
    """The many-covariate study's own simulator (it parses its arguments where it is imported)."""
    argv, sys.argv = sys.argv, [sys.argv[0], str(ROOT), "--mode", mode]
    try:
        import postre_many_covariates as many
    finally:
        sys.argv = argv
    return many


def many_replicate(many, scenario, k, settings, work, recorded):
    spec = many.SCENARIOS[scenario]
    effects = many.truth(scenario)
    names = many.covariates(spec)
    out = {"scenario": scenario, "replicate": k, "status": "completed", "failure": None,
           "seconds": {}, "search_failures": {}, "rules": {}}
    write_json(work / "events.json", many.simulate(scenario, k, effects))
    digest = hashlib.sha256((work / "events.json").read_bytes()).hexdigest()
    if recorded is not None and recorded["events_sha256"] != digest:
        out.update(status="failed", failure="the regenerated events are not the recorded run's")
        return out
    inputs = [{"id": name, "unit": "1", "domain": {"kind": "numeric"},
               "provenance": {"kind": "baseline_covariate", "covariate": name}} for name in names]
    library = [{"input": name, "reference": 0.0, "scale": 1.0,
                "terms": [{"kind": "linear", "chart": "identity"}, {"kind": "exp", "rate": 0.5},
                          {"kind": "exp", "rate": -0.5}]} for name in names]
    reports = search(work, settings, inputs, library, many.SEED[scenario] + k, out)
    if reports is None:
        return out
    if recorded is not None:
        out["anchor"] = {"recorded_base_objective": recorded["base_fit"]["objective"],
                         "null_objective": out["null_fit"]["objective"],
                         "difference": abs(recorded["base_fit"]["objective"]
                                           - out["null_fit"]["objective"])}
    truth = {name: effects[f"CL_i~{name}"] for name in names}
    for rule, report in reports.items():
        if report is None:
            continue
        covariates = sorted({term.split(":")[0] for term in report["selected"]})
        out["rules"][rule] = {
            "selected": report["selected"], "covariates": covariates,
            "nonlinear_for_linear_truth": sorted(
                {term.split(":")[0] for term in report["selected"] if ":linear" not in term}),
            "path_failures": sum(e["failure"] is not None for e in report["path"]),
            "resamples_failed": len(report["stability"]["failed"]),
            "redraw_rounds": len(report.get("redraws", [])), "fits": report["fits"]}
    out["truth"] = {name: truth[name]["class"] for name in names}
    if recorded is not None:
        out["recorded"] = {
            method: {"covariates": sorted(pair.split("~")[1] for pair in recorded["selected"][method]
                                          if pair.startswith("CL_i~")),
                     "seconds": recorded["seconds"].get(method)}
            for method in ("draw_lasso", "draw_stepwise", "exact_stepwise")
            if method in recorded["selected"]}
    if reports[RULES[0]] is None:
        out.update(status="failed", failure=f"search: {out['search_failures'][RULES[0]]}")
    return out


def many_part(settings, scratch, mode):
    many = load_many(mode)
    recorded = None
    if mode == "full":
        source = read_json(RECORDED_MANY)
        recorded = {(r["scenario"], r["replicate"]): r for r in source["rows"]}
    rows = []
    for scenario in settings["many"]:
        for k in range(settings["many_replicates"]):
            work = scratch / f"many_{scenario}_{k}"
            work.mkdir()
            carried = None if recorded is None else recorded[(scenario, k)]
            try:
                rows.append(many_replicate(many, scenario, k, settings, work, carried))
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                rows.append({"scenario": scenario, "replicate": k, "status": "failed",
                             "seconds": {}, "rules": {},
                             "failure": f"{type(error).__name__}: {error}"[-400:]})
            print(f"many {scenario} replicate {k}: {rows[-1]['status']}", flush=True)
    source = None if recorded is None else {
        "report": str(RECORDED_MANY.relative_to(ROOT)),
        "head": read_json(RECORDED_MANY).get("head")}
    return {"scenarios": {name: {k: v for k, v in many.SCENARIOS[name].items() if k != "times"}
                          for name in settings["many"]},
            "library": "linear, exp(0.5) and exp(-0.5) of each covariate on clearance",
            "rows": rows, "recorded_selections": source}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--only", choices=["population", "many"], action="append")
    args = parser.parse_args()
    settings = SETTINGS[args.mode]
    np.seterr(all="ignore")
    protocol, digest = common.load_protocol()
    if args.mode == "full" and protocol["status"] != "frozen":
        sys.exit("the full tier runs under a frozen protocol.json")
    started = time.perf_counter()
    parts = args.only or ["population", "many"]
    path = report_path(LAYER / "reports", "study", args.mode)
    report = read_json(path) if args.only and path.exists() else {}
    report.update({"schema_version": "mantra.library-on-bank-study/v1", "issue": 377,
                   "mode": args.mode, "rules": list(RULES), "protocol_digest": digest,
                   "settings": {k: settings[k] for k in ("draws", "resamples", "threads", "folds",
                                                         "lambdas")}})
    with tempfile.TemporaryDirectory(prefix="library_on_bank_") as scratch:
        scratch = Path(scratch)
        if "population" in parts:
            report["population"] = population_part(settings, scratch)
        if "many" in parts:
            report["many"] = many_part(settings, scratch, args.mode)
    if args.mode == "full":
        # The smoke report is compared by every validation run and states no run time.
        report["wall_seconds"] = round(time.perf_counter() - started, 1)
    evidence_provenance.stamp(report, ROOT)
    write_json(path, report)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
