#!/usr/bin/env python3
"""Issue #227: the sparse-library effect study, run as `validation/sindy_effect_functions/
protocol.json` preregisters it (`docs/effect-discovery.md` section 11).

Every data set is generated here by NumPy alone; the engine sees typed samples, models and
events, never a truth. Each experiment writes one report under `reports/`:

- `engine`: the proposal engine on analytic functions (experiment 1), each replicate checked
  against this study's own oracle (`sindy_effect_common.py`).
- `population`: propose, then refit, on simulated populations (experiment 2,
  `sindy_effect_population.py`), with the empirical-Bayes regression control and the cost of
  enumerating the library by direct refits.
- `dosing`: a bioavailability read from the pre-dose concentration (experiment 4,
  `sindy_effect_dosing.py`), with the constant-F control and the refused circular proposal.
- `series`: a time-varying driver sampled at its series events (experiment 5,
  `sindy_effect_series.py`).

A replicate, resample or fit that fails is kept in its report with its reason.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
import sindy_effect_dosing as dosing  # noqa: E402
import sindy_effect_population as population  # noqa: E402
import sindy_effect_series as series  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    LAYER, ROOT, LASSO, RULES, STLSQ, analytic_samples, check_against_oracle, class_support,
    function_error, library_input, must, numeric_input, proposal_request, proposal_values,
    read_json, run, standard_terms, term, write_json)

SEED = 227
WT_REF, WT_SCALE, CRCL_REF, CRCL_SCALE = 70.0, 20.0, 80.0, 30.0


# ----------------------------------------------------------------------------------------------
# Experiment 1: the engine on analytic functions


def draw_inputs(rng, n, correlation=0.0, crcl_low=20.0):
    """Body weight (kg), renal function (mL/min), age (a) and a body-size companion of weight."""
    z = rng.normal(size=(n, 2))
    z[:, 1] = correlation * z[:, 0] + np.sqrt(1.0 - correlation ** 2) * z[:, 1]
    wt = np.clip(70.0 * np.exp(0.25 * z[:, 0]), 35.0, 160.0)
    crcl = np.clip(75.0 * np.exp(0.45 * z[:, 1]), crcl_low, 180.0)
    age = rng.uniform(20.0, 80.0, n)
    bsa = np.clip(1.85 * (wt / 70.0) ** 0.5 * np.exp(rng.normal(0.0, 0.03, n)), 1.0, 3.0)
    return {"WT": wt, "CRCL": crcl, "AGE": age, "BSA": bsa}


def ln_wt(v):
    return np.log(v["WT"] / WT_REF)


def sat_crcl(v, kappa=0.5):
    x = v["CRCL"] / CRCL_REF
    return x / (kappa + x) - 1.0 / (kappa + 1.0)


WT_INPUT = library_input("WT", WT_REF, WT_SCALE, standard_terms([1.0]))
CRCL_INPUT = library_input("CRCL", CRCL_REF, CRCL_SCALE, standard_terms([0.5, 2.0]))
STANDARD = dict(inputs=[WT_INPUT, CRCL_INPUT])

# name -> truth on the chart, the truth's library terms (none where it is not in the library),
# the request's library, and what the fixture is for.
ENGINE_FIXTURES = {
    "linear": dict(truth=lambda v: 0.3 * (v["CRCL"] - CRCL_REF) / CRCL_SCALE,
                   terms=["CRCL:linear"], library=STANDARD, kind="well_specified"),
    "power": dict(truth=lambda v: 0.75 * ln_wt(v), terms=["WT:log"], library=STANDARD,
                  kind="well_specified"),
    "exponential": dict(truth=lambda v: 0.4 * (np.exp(0.5 * (v["WT"] - WT_REF) / WT_SCALE) - 1.0),
                        terms=["WT:exp(0.5)"], library=STANDARD, kind="well_specified"),
    "saturating": dict(truth=lambda v: 1.2 * sat_crcl(v), terms=["CRCL:saturating(0.5)"],
                       library=STANDARD, kind="well_specified"),
    "power_and_saturating": dict(truth=lambda v: 0.75 * ln_wt(v) + 1.2 * sat_crcl(v),
                                 terms=["WT:log", "CRCL:saturating(0.5)"], library=STANDARD,
                                 kind="well_specified"),
    "interaction": dict(
        truth=lambda v: 0.5 * ln_wt(v) + 0.4 * np.log(v["CRCL"] / CRCL_REF)
        + 0.6 * ln_wt(v) * np.log(v["CRCL"] / CRCL_REF),
        terms=["WT:log", "CRCL:log", "WT:log*CRCL:log"],
        library=dict(inputs=[library_input("WT", WT_REF, WT_SCALE, [term("log")]),
                             library_input("CRCL", CRCL_REF, CRCL_SCALE, [term("log")]),
                             library_input("AGE", 50.0, 15.0, [term("log")])],
                     interactions=[("WT:log", "CRCL:log"), ("WT:log", "AGE:log"),
                                   ("CRCL:log", "AGE:log")], heredity="strong"),
        kind="well_specified"),
    "correlated_inputs": dict(
        truth=lambda v: 0.75 * ln_wt(v), terms=["WT:log"],
        library=dict(inputs=[library_input("WT", WT_REF, WT_SCALE, [term("log")]),
                             library_input("BSA", 1.85, 0.3, [term("log")]),
                             library_input("CRCL", CRCL_REF, CRCL_SCALE, [term("log")])]),
        kind="well_specified"),
    "boundary": dict(truth=lambda v: 0.8 * (np.sqrt(v["CRCL"] / CRCL_REF) - 1.0),
                     terms=["CRCL:sqrt"], library=STANDARD, kind="well_specified",
                     draw=dict(crcl_low=2.0)),
    "weak": dict(truth=lambda v: 0.1 * ln_wt(v), terms=["WT:log"], library=STANDARD,
                 kind="well_specified"),
    "null": dict(truth=lambda v: np.zeros(len(v["WT"])), terms=[], library=STANDARD, kind="null"),
    "states": dict(truth=lambda v: 0.75 * ln_wt(v), terms=["WT:log"], library=STANDARD,
                   kind="well_specified", states=True),
    # The adversarial set: reported against the same limits, gating nothing but a confident
    # wrong equation.
    "collinear_terms": dict(
        truth=lambda v: 0.75 * ln_wt(v), terms=["WT:log"],
        library=dict(inputs=[library_input("WT", WT_REF, WT_SCALE, [
            term("log"), term("linear", chart="log"), term("power", p=0.05), term("power", p=-0.05),
            term("sqrt")]), CRCL_INPUT]),
        kind="adversarial"),
    "truth_absent": dict(
        truth=lambda v: 0.5 * ((v["CRCL"] - CRCL_REF) / CRCL_SCALE) ** 2 - 0.5, terms=None,
        library=dict(inputs=[WT_INPUT, library_input("CRCL", CRCL_REF, CRCL_SCALE, [
            term("log"), term("sqrt"), term("saturating", kappa=0.5)])]),
        kind="adversarial"),
    "overcomplete": dict(
        truth=lambda v: 0.75 * ln_wt(v) + 1.2 * sat_crcl(v),
        terms=["WT:log", "CRCL:saturating(0.5)"],
        library=dict(
            inputs=[WT_INPUT, CRCL_INPUT,
                    library_input("AGE", 50.0, 15.0, standard_terms([1.0])),
                    library_input("BSA", 1.85, 0.3, standard_terms([1.0]))],
            interactions=[(a, b) for a, b in [
                ("WT:log", "CRCL:log"), ("WT:log", "AGE:log"), ("WT:log", "BSA:log"),
                ("CRCL:log", "AGE:log"), ("CRCL:log", "BSA:log"), ("AGE:log", "BSA:log")]],
            heredity="strong"),
        kind="adversarial"),
    "nonsmooth": dict(truth=lambda v: 0.5 * (v["WT"] > 85.0), terms=None, library=STANDARD,
                      kind="adversarial"),
    "input_error": dict(truth=lambda v: 0.75 * ln_wt(v) + 1.2 * sat_crcl(v),
                        terms=["WT:log", "CRCL:saturating(0.5)"], library=STANDARD,
                        kind="adversarial", input_error=0.15),
}

DESIGN_INSIDE = {"WT": [50.0, 70.0, 90.0], "CRCL": [40.0, 80.0, 120.0]}
DESIGN_OUTSIDE = {"WT": [20.0, 250.0], "CRCL": [1.0, 300.0]}


def engine_replicate(name, fixture, noise, replicate, settings, work):
    """One fixture at one teacher noise: samples, the engine's proposal and what it recovered."""
    rng = np.random.default_rng([SEED, sorted(ENGINE_FIXTURES).index(name), int(noise * 1000),
                                 replicate])
    library = fixture["library"]
    names = [entry["input"] for entry in library["inputs"]]
    values = draw_inputs(rng, settings["units"], **fixture.get("draw", {}))
    truth = fixture["truth"](values)
    teacher = truth + rng.normal(0.0, noise, len(truth)) if noise > 0 else truth
    observed = dict(values)
    if fixture.get("input_error"):
        for key in ("WT", "CRCL"):
            observed[key] = values[key] * np.exp(rng.normal(0.0, fixture["input_error"], len(truth)))
    states = {}
    if fixture.get("states"):
        picks = rng.permutation(settings["units"])
        for i in picks[:settings["units"] // 10]:
            states[int(i)] = (0, "missing_input", "the covariate was not measured")
        for i in picks[settings["units"] // 10:settings["units"] // 10 + settings["units"] // 20]:
            states[int(i)] = ("output", "unavailable_context", "the fold's teacher fit did not converge")
    # Design points: a grid inside the inputs' central range and points far outside it.
    points = {"WT": [], "CRCL": [], "AGE": [], "BSA": []}
    for wt in DESIGN_INSIDE["WT"] + DESIGN_OUTSIDE["WT"]:
        for crcl in DESIGN_INSIDE["CRCL"] + DESIGN_OUTSIDE["CRCL"]:
            for key, value in (("WT", wt), ("CRCL", crcl), ("AGE", 50.0), ("BSA", 1.85)):
                points[key].append(value)
    points = {key: np.array(value) for key, value in points.items()}
    grid = {n: points[n] for n in names}
    design_truth = fixture["truth"](points)
    outside = np.isin(points["WT"], DESIGN_OUTSIDE["WT"]) | np.isin(points["CRCL"], DESIGN_OUTSIDE["CRCL"])
    samples = analytic_samples(
        [numeric_input(n, {"WT": "kg", "CRCL": "mL/min", "AGE": "a", "BSA": "m2"}[n]) for n in names],
        [observed[n] for n in names], teacher,
        design=([grid[n] for n in names], design_truth), states=states,
        teacher_sd=noise if noise > 0 else None)
    fitted_rows = [r for r in samples["rows"] if r["context"]["kind"] != "design_point"]
    usable = [k for k, r in enumerate(fitted_rows) if r["output"]["kind"] == "value"
              and all(v["kind"] == "value" for v in r["inputs"])]
    at = {n: observed[n][usable] for n in names}
    rows = []
    # An exact teacher has no uncertainty for the discrepancy rule to read; the one-SE
    # sensitivity arm on an uncertain teacher runs on the first replicates only.
    rules = ("one_se",) if noise == 0 else (
        RULES if replicate < settings["sensitivity_replicates"] else RULES[:1])
    for rule in rules:
        request = proposal_request(
            library["inputs"], interactions=library.get("interactions", ()),
            heredity=library.get("heredity"), resamples=settings["resamples"],
            seed=SEED + 1000 * replicate, rule=rule)
        stem = f"{name}_{int(noise * 1000):03d}_{replicate}_{rule}"
        write_json(work / f"{stem}.samples.json", samples)
        write_json(work / f"{stem}.request.json", request)
        out = {"fixture": name, "kind": fixture["kind"], "noise": noise, "replicate": replicate,
               "rule": rule, "status": "completed", "failure": None, "solvers": []}
        rows.append(out)
        result, seconds = run(["propose-effect", "propose", work / f"{stem}.samples.json",
                               work / f"{stem}.request.json", "--threads", settings["threads"],
                               "--output", work / f"{stem}.proposal.json"])
        out["seconds"] = round(seconds, 3)
        if result.returncode != 0:
            out.update(status="failed", failure=result.stderr.strip()[-400:])
            continue
        proposal = read_json(work / f"{stem}.proposal.json")
        out["rows"] = proposal["rows"]
        out["oracle"] = check_against_oracle(samples, request, proposal)
        truth_classes = None if fixture["terms"] is None else class_support(proposal, fixture["terms"])
        for solver in proposal["solvers"]:
            item = next(p for p in proposal["proposals"]
                        if any(s["solver"] == solver["solver"] and s["selected"] for s in p["sources"]))
            values_at = proposal_values(samples, request, item, at)
            beyond = function_error(
                proposal_values(samples, request, item, {n: grid[n][outside] for n in names}),
                design_truth[outside])
            stability = solver["stability"]
            selected_classes = class_support(proposal, solver["selected"])
            out["solvers"].append({
                "solver": solver["solver"],
                "selected": solver["selected"],
                "rule_met": solver["rule_met"],
                "selected_classes": selected_classes,
                "truth_classes": truth_classes,
                "class_support_recovered": None if truth_classes is None
                else selected_classes == truth_classes,
                "nonconstant": bool(solver["selected"]),
                "terms": len(solver["selected"]),
                "error_vs_teacher": function_error(values_at, teacher[usable]),
                "error_vs_truth": function_error(values_at, truth[usable]),
                "error_vs_truth_outside": beyond if np.isfinite(beyond) else None,
                "resamples_planned": stability["planned"],
                "resamples_failed": len(stability["failed"]),
                "selected_class_support_frequency": stability["selected_class_support_frequency"],
                "class_support_jaccard_median": stability["class_support_jaccard_median"],
            })
    return rows


def units_replicate(replicate, settings, work):
    """A change of units: weight in grams and renal function in L/h, references and scales with
    them. The search must not move."""
    rng = np.random.default_rng([SEED, 9001, replicate])
    values = draw_inputs(rng, settings["units"])
    teacher = 0.75 * ln_wt(values) + 1.2 * sat_crcl(values) + rng.normal(0.0, 0.1, settings["units"])
    documents = {}
    for label, (fw, fc) in {"base": (1.0, 1.0), "moved": (1000.0, 0.06)}.items():
        samples = analytic_samples(
            [numeric_input("WT", "kg" if fw == 1.0 else "g"),
             numeric_input("CRCL", "mL/min" if fc == 1.0 else "L/h")],
            [values["WT"] * fw, values["CRCL"] * fc], teacher)
        request = proposal_request(
            [library_input("WT", WT_REF * fw, WT_SCALE * fw, standard_terms([1.0])),
             library_input("CRCL", CRCL_REF * fc, CRCL_SCALE * fc, standard_terms([0.5, 2.0]))],
            resamples=settings["resamples"], seed=SEED + 1000 * replicate)
        stem = work / f"units_{label}_{replicate}"
        write_json(f"{stem}.samples.json", samples)
        write_json(f"{stem}.request.json", request)
        must(["propose-effect", "propose", f"{stem}.samples.json", f"{stem}.request.json",
              "--threads", settings["threads"], "--output", f"{stem}.proposal.json"])
        documents[label] = read_json(f"{stem}.proposal.json")
    base, moved = documents["base"], documents["moved"]
    solvers = []
    for a, b in zip(base["solvers"], moved["solvers"]):
        same = (a["selected"] == b["selected"]
                and [(s["terms"], s["frequency"]) for s in a["stability"]["supports"]]
                == [(s["terms"], s["frequency"]) for s in b["stability"]["supports"]])
        first, second = [next(p for p in doc["proposals"] if any(
            s["solver"] == a["solver"] and s["selected"] for s in p["sources"])) for doc in (base, moved)]
        worst = max([0.0] + [abs(x["value"] - y["value"]) / (1.0 + abs(x["value"]))
                             for x, y in zip(first["coefficients"], second["coefficients"])])
        solvers.append({"solver": a["solver"], "identical_support": same,
                        "selected": a["selected"], "coefficient_rel": worst,
                        "approximation_rel": abs(first["approximation"]["fitted"]["rmse"]
                                                 - second["approximation"]["fitted"]["rmse"])
                        / (1.0 + first["approximation"]["fitted"]["rmse"])})
    return {"replicate": replicate, "solvers": solvers}


def chart_replicate(replicate, settings, work):
    """A change of an input's chart is another library: reported as a different search."""
    rng = np.random.default_rng([SEED, 9002, replicate])
    values = draw_inputs(rng, settings["units"])
    teacher = 0.3 * (values["CRCL"] - CRCL_REF) / CRCL_SCALE + rng.normal(0.0, 0.1, settings["units"])
    selected = {}
    for label, terms in {"identity": [term("linear", chart="identity")],
                         "log": [term("linear", chart="log")]}.items():
        samples = analytic_samples([numeric_input("CRCL", "mL/min")], [values["CRCL"]], teacher)
        request = proposal_request([library_input("CRCL", CRCL_REF, CRCL_SCALE, terms)],
                                   resamples=settings["resamples"], seed=SEED + 1000 * replicate)
        stem = work / f"chart_{label}_{replicate}"
        write_json(f"{stem}.samples.json", samples)
        write_json(f"{stem}.request.json", request)
        must(["propose-effect", "propose", f"{stem}.samples.json", f"{stem}.request.json",
              "--threads", settings["threads"], "--output", f"{stem}.proposal.json"])
        proposal = read_json(f"{stem}.proposal.json")
        selected[label] = {"terms": proposal["proposals"][0]["terms"],
                           "error_vs_teacher": proposal["proposals"][0]["approximation"]["fitted"]["relative"]}
    return {"replicate": replicate, **selected}


def thread_invariance(settings, work):
    """One noisy fixture at 1, 2 and 8 threads: the documents must be the same bytes."""
    rng = np.random.default_rng([SEED, 9003])
    values = draw_inputs(rng, settings["units"])
    teacher = 0.75 * ln_wt(values) + 1.2 * sat_crcl(values) + rng.normal(0.0, 0.15, settings["units"])
    samples = analytic_samples([numeric_input("WT", "kg"), numeric_input("CRCL", "mL/min")],
                               [values["WT"], values["CRCL"]], teacher)
    request = proposal_request(STANDARD["inputs"], resamples=settings["resamples"], seed=SEED)
    write_json(work / "threads.samples.json", samples)
    write_json(work / "threads.request.json", request)
    documents = []
    for threads in (1, 2, 8):
        must(["propose-effect", "propose", work / "threads.samples.json",
              work / "threads.request.json", "--threads", threads,
              "--output", work / f"threads_{threads}.json"])
        documents.append((work / f"threads_{threads}.json").read_bytes())
    return {"threads": [1, 2, 8], "bitwise_identical": documents[0] == documents[1] == documents[2]}


def engine_experiment(settings, work):
    rows = []
    for name in settings.get("fixtures") or ENGINE_FIXTURES:
        fixture = ENGINE_FIXTURES[name]
        for noise in settings["noise"]:
            for replicate in range(settings["replicates"]):
                try:
                    rows.extend(engine_replicate(name, fixture, noise, replicate, settings, work))
                except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                    rows.append({"fixture": name, "kind": fixture["kind"], "noise": noise,
                                 "replicate": replicate, "rule": "teacher_discrepancy" if noise > 0
                                 else "one_se", "status": "failed",
                                 "failure": f"{type(error).__name__}: {error}", "solvers": []})
                print(f"engine {name} noise {noise} replicate {replicate}: {rows[-1]['status']}",
                      flush=True)
    return {
        "schema_version": "mantra.effect-discovery-engine-study/v1",
        "units": settings["units"], "noise": settings["noise"],
        "replicates": settings["replicates"], "resamples": settings["resamples"],
        "solvers": [STLSQ, LASSO],
        "fixtures": {name: {"kind": ENGINE_FIXTURES[name]["kind"],
                            "terms": ENGINE_FIXTURES[name]["terms"]}
                     for name in settings.get("fixtures") or ENGINE_FIXTURES},
        "rows": rows,
        "units_change": [units_replicate(r, settings, work) for r in range(settings["replicates"])],
        "chart_change": [chart_replicate(r, settings, work) for r in range(min(3, settings["replicates"]))],
        "thread_invariance": thread_invariance(settings, work),
    }


# ----------------------------------------------------------------------------------------------
# Experiment 2: propose, then refit, on simulated populations


def population_experiment(settings, work):
    table = population.cells(settings)
    report = {"schema_version": "mantra.effect-discovery-population-study/v1",
              "folds": settings["folds"], "resamples": settings["resamples"],
              "threads": settings["threads"], "cells": {}, "ebe_regression_control": {},
              "enumeration": None}
    for name, cell in table.items():
        planned = settings["population_replicates"].get(name, settings["population_replicates"]["default"])
        rows = []
        for index in range(planned):
            scratch = work / f"{name}_{index}"
            scratch.mkdir()
            started = time.perf_counter()
            try:
                rows.append(population.replicate(cell, index, settings, scratch, SEED + 17 * len(name)))
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                rows.append({"replicate": index, "status": "failed", "seconds": {},
                             "failure": f"{type(error).__name__}: {error}",
                             "fits": {"planned": 0, "failed": 0, "unconverged": 0}})
            rows[-1]["seconds"]["total"] = round(time.perf_counter() - started, 3)
            print(f"population {name} replicate {index}: {rows[-1]['status']} "
                  f"({rows[-1]['seconds']['total']} s)", flush=True)
        report["cells"][name] = {"cell": cell, "well_specified": population.well_specified(cell),
                                 "planned": planned, "rows": rows}
    for name in settings["ebe_cells"]:
        rows = []
        for index in range(settings["population_replicates"]["default"]):
            scratch = work / f"ebe_{name}_{index}"
            scratch.mkdir()
            rows.append(population.ebe_control(table[name], index, settings, scratch,
                                               SEED + 17 * len(name)))
        report["ebe_regression_control"][name] = rows
    if "base" in table:
        sizes = [len(e["terms"]) for row in report["cells"]["base"]["rows"]
                 for e in row.get("entries", []) if e["kind"] == "proposal" and e["terms"] is not None]
        scratch = work / "enumeration"
        scratch.mkdir()
        report["enumeration"] = population.enumeration_cost(
            table["base"], settings, scratch, SEED, max(sizes, default=1))
    return report


# ----------------------------------------------------------------------------------------------
# Experiment 4: a bioavailability read from the pre-dose concentration


def dosing_experiment(settings, work):
    rows = []
    for truth in ("falling", "constant"):
        for index in range(settings["dosing_replicates"]):
            scratch = work / f"{truth}_{index}"
            scratch.mkdir()
            try:
                rows.append(dosing.replicate(truth, index, settings, scratch, SEED + 400))
            except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
                rows.append({"truth": truth, "replicate": index, "status": "failed",
                             "failure": f"{type(error).__name__}: {error}",
                             "oracle": {"status": "failed", "failure": "the replicate died"}})
            print(f"dosing {truth} replicate {index}: {rows[-1]['status']}", flush=True)
    return {"schema_version": "mantra.effect-discovery-dosing-study/v1",
            "subjects": settings["dosing_subjects"], "folds": settings["folds"],
            "resamples": settings["resamples"], "replicates": settings["dosing_replicates"],
            "rows": rows}


# ----------------------------------------------------------------------------------------------
# Experiment 5: a time-varying driver


def series_experiment(settings, work):
    rows = []
    for index in range(settings["series_replicates"]):
        scratch = work / f"series_{index}"
        scratch.mkdir()
        try:
            rows.append(series.replicate(index, settings, scratch, SEED + 500))
        except Exception as error:  # noqa: BLE001: a replicate that dies is kept, named
            rows.append({"replicate": index, "status": "failed",
                         "failure": f"{type(error).__name__}: {error}"})
        print(f"series replicate {index}: {rows[-1]['status']}", flush=True)
    return {"schema_version": "mantra.effect-discovery-series-study/v1",
            "subjects": settings["series_subjects"], "folds": settings["folds"],
            "resamples": settings["resamples"], "rows": rows}


# ----------------------------------------------------------------------------------------------
# The committed example documents


FIXTURE_SETTINGS = {"threads": 2, "folds": 2, "resamples": 20, "network_iterations": 0,
                    "dosing_subjects": 16}


def fixtures_experiment(settings, work):
    """One small covariate workflow and one bioavailability workflow, whose requests, samples,
    proposals and refit report are the committed examples the schemas are checked against
    (`fixtures/`). The same in both tiers: the size is fixed here, not by the mode."""
    target = LAYER / "fixtures"
    target.mkdir(exist_ok=True)
    covariate = work / "covariate"
    covariate.mkdir()
    cell = {**population.BASE_CELL, "n": 24}
    row = population.replicate(cell, 0, FIXTURE_SETTINGS, covariate, SEED + 900)
    if row["status"] != "completed":
        raise SystemExit(f"the covariate example failed: {row['failure']}")
    for source, name in (("teacher.model.json", "covariate.teacher.model.json"),
                         ("events.json", "covariate.events.json"),
                         ("sample.request.json", "covariate.sample-request.json"),
                         ("samples.json", "covariate.samples.json"),
                         ("proposal.teacher_discrepancy.request.json", "covariate.proposal-request.json"),
                         ("proposal.json", "covariate.proposal.json"),
                         ("refit.request.json", "covariate.refit-request.json"),
                         ("refits.json", "covariate.refit-report.json")):
        write_json(target / name, read_json(covariate / source))
    # What the R/CLI parity cases of `sample` and `refit` read: the teacher's fit, and requests
    # with no cross-fitting and no held-out folds, so each is one command on committed files.
    write_json(target / "covariate.teacher.fit.json", read_json(covariate / "teacher.fit.json"))
    request = read_json(covariate / "sample.request.json")
    request.pop("cross_fitting", None)
    write_json(target / "covariate.parity.sample-request.json", request)
    request = read_json(covariate / "refit.request.json")
    request.pop("held_out", None)
    request["comparators"] = [{"kind": "null"}]
    write_json(target / "covariate.parity.refit-request.json", request)
    scratch = work / "dosing"
    scratch.mkdir()
    row = dosing.replicate("falling", 0, FIXTURE_SETTINGS, scratch, SEED + 901)
    if row["status"] != "completed":
        raise SystemExit(f"the bioavailability example failed: {row['failure']}")
    for source, name in (("teacher.model.json", "dosing.teacher.model.json"),
                         ("events.json", "dosing.events.json"),
                         ("held.json", "dosing.held-request.json"),
                         ("sample.request.json", "dosing.sample-request.json"),
                         ("samples.json", "dosing.samples.json"),
                         ("proposal.request.json", "dosing.proposal-request.json"),
                         ("proposal.json", "dosing.proposal.json")):
        write_json(target / name, read_json(scratch / source))
    return None


# ----------------------------------------------------------------------------------------------

SETTINGS = {
    "smoke": {"units": 80, "noise": [0.0, 0.1], "replicates": 1, "resamples": 10, "threads": 4,
              "sensitivity_replicates": 1,
              "fixtures": ["power", "power_and_saturating", "interaction", "null", "states",
                           "collinear_terms", "truth_absent"],
              "cells": ["base", "null"], "population_replicates": {"default": 1}, "folds": 2,
              "network_iterations": 200, "ebe_cells": ["base"], "enumeration_sample": 6,
              "dosing_subjects": 30, "dosing_replicates": 1, "series_subjects": 30,
              "series_replicates": 1},
    "full": {"units": 100, "noise": [0.0, 0.05, 0.15], "replicates": 30, "resamples": 30,
             "threads": 8, "sensitivity_replicates": 10,
             "cells": ["base", "null", "few_subjects", "many_subjects", "sparse_sampling",
                       "high_iiv", "high_residual", "correlated_inputs", "narrow_coverage",
                       "linear_and_exponential", "teacher_misspecified", "library_misspecified",
                       "network_teacher", "confirmation_split", "realistic",
                       "realistic_network"],
             "population_replicates": {"default": 10, "base": 20, "null": 20,
                                       "confirmation_split": 40, "network_teacher": 3,
                                       "realistic_network": 3},
             "folds": 5, "network_iterations": 3000, "ebe_cells": ["base", "sparse_sampling"],
             "enumeration_sample": 200, "dosing_subjects": 80, "dosing_replicates": 20,
             "series_subjects": 80, "series_replicates": 10},
}
EXPERIMENTS = {"engine": engine_experiment, "population": population_experiment,
               "dosing": dosing_experiment, "series": series_experiment,
               "fixtures": fixtures_experiment}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--only", choices=sorted(EXPERIMENTS), action="append",
                        help="run these experiments alone (default: all)")
    args = parser.parse_args()
    settings = SETTINGS[args.mode]
    np.seterr(all="ignore")
    with tempfile.TemporaryDirectory(prefix="sindy_effect_") as scratch:
        for name in args.only or sorted(set(EXPERIMENTS) - {"fixtures"}):
            work = Path(scratch) / name
            work.mkdir()
            report = EXPERIMENTS[name](settings, work)
            if report is None:
                continue
            report["mode"] = args.mode
            evidence_provenance.stamp(report, ROOT)
            write_json(report_path(LAYER / "reports", name, args.mode), report)


if __name__ == "__main__":
    main()
