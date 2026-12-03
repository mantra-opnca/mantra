#!/usr/bin/env python3
"""Simulation and estimation of segmented IOV (issue #293, `docs/segmented-iov.md` RQ3).

Each replicate's data are simulated here, with this script's own generative model and numpy's
RNG. Per subject:

- a count `K` from the truth's law;
- a cut set uniform among the admissible ones with `K` cuts;
- `eta ~ N(0, omega^2)`, one `kappa ~ N(0, pi^2)` per segment, and additive normal noise;
- concentrations from the one-compartment IV closed form, the state carried across a cut.

Three main scenarios (`SCENARIOS`): `base`, `no_change` and `strong`, and RQ3's further designs
(beyond `Kmax`, censored records, irregular sampling, a small cohort, high residual error), each fitted
by the reduced arms (no profile/MAP, no smooth trend, no sensitivity arms; beyond `Kmax` adds
`kmax_3_fitted_law`). Each replicate is fitted with the `mantra` binary by every arm:

- `segmented_fitted_law`: the `SegmentedIovMixtureLaplace` fit, the count law fitted from uniform;
- `segmented_fixed_law`: the same objective, the count law fixed at the truth's (at the base
  design's where the truth has no change, so that a change is possible);
- `profile_map`: the separately named `SegmentedIovProfileMap` comparator, the law fixed likewise;
- `true_cuts`: the occasion model told the true cuts (a series-change rule on a series written at
  each cut), the comparator that knows what the segmented fit infers;
- `no_iov`: the model without the occasion block;
- `smooth_trend`: no occasion block, but a log clearance that moves linearly in time, `ETA_CL +
  (TREND + ETA_TREND) t / 72 h` (a `generic_ode` reading the time clock, `TAU = 72 h` held), the
  smooth time-varying comparator: a different scientific question, fitted to the same data;
- full tier only, sensitivity: `kmax_3_fitted_law` (a third breakpoint the data never had) and
  `wide_support_fixed_law` (every record a candidate, not only the doses).

The report holds every replicate's estimates, Wald intervals where the uncertainty report is
qualified, and the segmented fits' per-subject posteriors over `K` and over each candidate cut,
against the truth; and per scenario, bias, coverage, detection rates and inclusion calibration.

    python3 validation/scripts/segmented_iov_calibration.py [ROOT] --mode smoke|full
"""

import argparse
import copy
import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

LAYER = "validation/segmented_iov"
BASE_LAW = [0.5, 0.3, 0.2]
SCENARIOS = {
    # The base design: a change in half the subjects, of the size of the between-subject variation.
    "base": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.09, "count": BASE_LAW},
    # No subject changes: every segmented fit's posterior mass on a change is a false positive.
    "no_change": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.09,
                  "count": [1.0, 0.0, 0.0]},
    # Changes four times the variance of the base design's.
    "strong": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.36, "count": BASE_LAW},
    # RQ3's further designs, each fitted by the reduced arms (`REDUCED_ARMS`):
    # up to three changes, beyond the fit's Kmax of 2 (the strong design's change size);
    "beyond_kmax": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.36,
                    "count": [0.25, 0.25, 0.25, 0.25], "reduced": True},
    # records below 0.5 mg/L reported as left-censored at that limit;
    "censored": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.09,
                 "count": BASE_LAW, "lloq": 0.5, "reduced": True},
    # each sample's time after its dose scaled by a factor uniform on (0.5, 1.15);
    "irregular": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.09,
                  "count": BASE_LAW, "irregular": True, "reduced": True},
    # half the cohort;
    "small_cohort": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.2, "omega2": 0.09, "pi2": 0.09,
                     "count": BASE_LAW, "subjects": 20, "reduced": True},
    # residual error two and a half times the base design's.
    "high_error": {"CL": 4.0, "V": 20.0, "SIGMA_ADD": 0.5, "omega2": 0.09, "pi2": 0.09,
                   "count": BASE_LAW, "reduced": True},
}
START = {"CL": 3.0, "V": 25.0, "SIGMA_ADD": 0.3, "omega2": 0.05, "pi2": 0.05}
UNIFORM_LAW = [1 / 3, 1 / 3, 1 / 3]
DOSES = [0.0, 24.0, 48.0, 72.0]
SAMPLES = [1.0, 6.0, 20.0]
TIERS = {"smoke": {"replicates": 2, "subjects": 24, "sensitivity": False},
         "full": {"replicates": 100, "subjects": 40, "sensitivity": True}}


def model(values, level):
    random_effects = [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[values["omega2"]]]}]
    cl = {"op": "random_effect", "id": "ETA_CL"}
    if level is not None:
        random_effects.append({"id": "IOV", "effects": ["KAPPA_CL"],
                               "covariance": [[values["pi2"]]], "level": level})
        cl = {"op": "add", "args": [cl, {"op": "random_effect", "id": "KAPPA_CL"}]}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-calibration",
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": cl}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                            "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def segmented_level(count, fitted):
    law = ({"kind": "truncated_categorical", "initial": count} if fitted
           else {"kind": "fixed", "probabilities": count})
    return {"inferred_occasion": {
        "max_breakpoints": len(count) - 1, "count_law": law,
        "location_law": {"kind": "uniform_over_admissible_cut_sets"},
        "inadmissible_count": "error"}}


def smooth_model(values):
    """The smooth comparator: `CL_i(t) = CL exp(ETA_CL + (TREND + ETA_TREND) t / TAU)`, the
    one-compartment IV kinetics as a `generic_ode` (closed forms do not read a clock)."""
    time = {"op": "time", "unit": {"symbol": "h"}}
    exponent = {"op": "add", "args": [
        {"op": "random_effect", "id": "ETA_CL"},
        {"op": "multiply", "args": [
            {"op": "add", "args": [{"op": "fixed", "id": "TREND"},
                                   {"op": "random_effect", "id": "ETA_TREND"}]},
            {"op": "divide", "numerator": time, "denominator": {"op": "fixed", "id": "TAU"}}]}]}
    concentration = {"op": "divide", "numerator": {"op": "state", "id": "A"},
                     "denominator": {"op": "individual", "id": "V_i"}}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-calibration-smooth-trend",
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "TREND", "value": 0.0, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "TAU", "value": 72.0, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_TREND"],
                                "covariance": [[values["omega2"], 0.0], [0.0, values["pi2"]]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": exponent}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                            "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                                {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                                 "denominator": {"op": "individual", "id": "V_i"}},
                                {"op": "state", "id": "A"}]}}],
                            "dosing": {"mode": "routes", "iv": {"compartment": "A"}}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
            "interface": {"inputs": [], "outputs": [
                {"id": "CONC", "unit": {"symbol": "mg/L"}, "expression": concentration}]},
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


# The trend's time scale is held: it only scales `TREND` and `ETA_TREND`.
HOLD_TAU = {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": "TAU"}]}


TRUE_CUTS_LEVEL = {"occasion": {"trigger": {"kind": "series_change", "series": "segment"},
                                "sharing": {"mode": "independent"},
                                "before_first_boundary": "join_first"}}

REQUEST = {
    "schema_version": "mantra.segmentation-request/v1alpha1",
    "support": {"candidates": {"kind": "before_records", "kinds": ["dose"]},
                "min_records_per_segment": 2, "min_included_observations_per_segment": 1,
                "max_configurations": 100},
    "analysis": {"kind": "mixture"},
}


def simulate(truth_values, seed, subjects):
    """Events for the segmented fit, events with the true cuts written as a series, and the truth."""
    rng = np.random.default_rng(seed)
    # A cut is the index of the first record of the new segment: here a dose after the first.
    candidates = [d * (1 + len(SAMPLES)) for d in range(1, len(DOSES))]
    records, with_series, truth, row = [], [], [], 0
    for subject in range(subjects):
        k = int(rng.choice(len(truth_values["count"]), p=truth_values["count"]))
        cut_sets = list(itertools.combinations(candidates, k))
        cuts = list(cut_sets[rng.integers(len(cut_sets))])
        eta = rng.normal(0.0, math.sqrt(truth_values["omega2"]))
        kappa = rng.normal(0.0, math.sqrt(truth_values["pi2"]), size=k + 1)
        name = f"s{subject:03d}"
        index, state, last, segment = 0, 0.0, 0.0, 0
        rows = []
        with_series.append({"subject": name, "time": 0.0, "order": -1,
                            "source_row": 10_000_000 + row, "kind": "series_event",
                            "series": "segment", "value": "0"})
        for dose in DOSES:
            samples = ([round(dt * rng.uniform(0.5, 1.15), 3) for dt in SAMPLES]
                       if truth_values.get("irregular") else SAMPLES)
            for kind, time in [("dose", dose)] + [("observation", dose + dt) for dt in samples]:
                rate = truth_values["CL"] * math.exp(eta + kappa[segment]) / truth_values["V"]
                state *= math.exp(-rate * (time - last))
                last = time
                if index in cuts:
                    segment += 1
                    with_series.append({"subject": name, "time": time, "order": -1,
                                        "source_row": 10_000_000 + row, "kind": "series_event",
                                        "series": "segment", "value": str(segment)})
                if kind == "dose":
                    state += 100.0
                    record = {"kind": "dose", "administration": "iv", "amount": 100.0, "order": 0}
                else:
                    value = state / truth_values["V"] + truth_values["SIGMA_ADD"] * rng.normal()
                    lloq = truth_values.get("lloq")
                    if lloq is not None and value < lloq:
                        record = {"kind": "censored_observation", "lloq": lloq, "order": 1}
                    else:
                        record = {"kind": "observation", "value": round(float(value), 8),
                                  "order": 1}
                rows.append({"subject": name, "time": time, "source_row": row, **record})
                row += 1
                index += 1
        records.extend(rows)
        with_series.extend(rows)
        truth.append({"subject": name, "count": k, "cuts": cuts})
    units = {"time": "h", "amount": "mg", "concentration": "mg/L"}
    plain = {"schema_version": "mantra.events/v1alpha5", "units": units, "records": records}
    series = {"schema_version": "mantra.events/v1alpha5", "units": units,
              "series": [{"id": "segment", "value": {"type": "categorical",
                                                      "levels": ["0", "1", "2", "3"]},
                          "missingness": {"policy": "forbidden"}}],
              "records": with_series}
    return plain, series, truth


def fit(root, directory, name, package, events, request=None, held=None):
    paths = {key: directory / f"{name}.{key}.json"
             for key in ("model", "events", "request", "held", "fit")}
    paths["model"].write_bytes(json.dumps(package).encode())
    paths["events"].write_bytes(json.dumps(events).encode())
    command = [str(root / "target/release/mantra"), "fit", str(paths["model"]), str(paths["events"]),
               "--max-iterations", "200", "--output", str(paths["fit"])]
    if request is not None:
        paths["request"].write_bytes(json.dumps(request).encode())
        command += ["--segmentation-request", str(paths["request"])]
    if held is not None:
        paths["held"].write_bytes(json.dumps(held).encode())
        command += ["--held-request", str(paths["held"])]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=root)
    paths["stderr"] = completed.stderr
    if completed.returncode != 0:
        return {"failed": completed.stderr.strip().splitlines()[-1] if completed.stderr else "failed"}
    return json.loads(paths["fit"].read_text())


def estimates(result):
    if "failed" in result:
        return {"failed": result["failed"]}
    model = result["model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    blocks = {b["id"]: b for b in model["random_effects"]}
    out = {"objective": result["objective"], "converged": result["converged"],
           "CL": values["CL"], "V": values["V"], "SIGMA_ADD": values["SIGMA_ADD"],
           "omega2": blocks["IIV"]["covariance"][0][0]}
    if "ETA_TREND" in blocks["IIV"]["effects"]:
        out["TREND"] = values["TREND"]
        out["trend_variance"] = blocks["IIV"]["covariance"][1][1]
    if "IOV" in blocks:
        out["pi2"] = blocks["IOV"]["covariance"][0][0]
        level = blocks["IOV"]["level"]
        if "inferred_occasion" in level:
            out["count"] = level["inferred_occasion"]["count_law"].get("initial")
    uncertainty = result.get("uncertainty")
    if uncertainty and uncertainty.get("standard_errors"):
        # The segmented report: chart coordinates by name.
        out["wald"] = {name: [value, se] for name, value, se in zip(
            uncertainty["coordinates"], uncertainty["estimates"], uncertainty["standard_errors"])}
        out["wald_qualified"] = uncertainty["qualification"]["qualified"]
    elif uncertainty and uncertainty.get("parameter_summaries"):
        # The occasion and single-level reports: a summary per parameter, its chart coordinate the
        # same one (`log` of a positive parameter, the log-Cholesky diagonal of a 1x1 block).
        names = {"CL": "log_CL", "V": "log_V", "SIGMA_ADD": "log_SIGMA_ADD",
                 "omega_variance[ETA_CL]": "omega_log_cholesky_0_0",
                 "pi_variance[KAPPA_CL]": "pi_log_cholesky_0_0"}
        out["wald"] = {names[p["descriptor"]["parameter"]]: [p["coordinate"]["estimate"],
                                                           p["coordinate"]["standard_deviation"]]
                       for p in uncertainty["parameter_summaries"]
                       if p["descriptor"]["parameter"] in names}
        out["wald_qualified"] = uncertainty["qualification"]["qualified"]
    return out


def run_arms(root, directory, name, truth_values, sensitivity, plain, series):
    """Every arm's fit of one replicate's data; the segmented fit with the fitted law is returned
    whole, for its per-subject report."""
    arms = {}
    law = (truth_values["count"]
           if truth_values["count"][0] < 1.0 and len(truth_values["count"]) == 3 else BASE_LAW)
    reduced = truth_values.get("reduced", False)
    fitted = fit(root, directory, f"{name}-fitted", model(START, segmented_level(UNIFORM_LAW, True)),
                 plain, REQUEST)
    arms["segmented_fitted_law"] = estimates(fitted)
    fixed = fit(root, directory, f"{name}-fixed", model(START, segmented_level(law, False)), plain,
                REQUEST)
    arms["segmented_fixed_law"] = estimates(fixed)
    if not reduced:
        profile_request = copy.deepcopy(REQUEST)
        profile_request["analysis"] = {"kind": "profile_map", "max_rounds": 10}
        arms["profile_map"] = estimates(fit(root, directory, f"{name}-profile",
                                            model(START, segmented_level(law, False)), plain,
                                            profile_request))
    arms["true_cuts"] = estimates(fit(root, directory, f"{name}-true", model(START, TRUE_CUTS_LEVEL),
                                      series))
    arms["no_iov"] = estimates(fit(root, directory, f"{name}-none", model(START, None), plain))
    if not reduced:
        arms["smooth_trend"] = estimates(fit(root, directory, f"{name}-smooth", smooth_model(START),
                                             plain, held=HOLD_TAU))
    if len(truth_values["count"]) > 3:
        # The truth beyond Kmax: the same data under Kmax = 3, for the lack of fit at Kmax = 2.
        arms["kmax_3_fitted_law"] = estimates(fit(
            root, directory, f"{name}-kmax3", model(START, segmented_level([0.25] * 4, True)), plain,
            REQUEST))
    if sensitivity and not reduced:
        # Kmax above the truth's: a third breakpoint the data never had, its weight fitted.
        arms["kmax_3_fitted_law"] = estimates(fit(
            root, directory, f"{name}-kmax3", model(START, segmented_level([0.25] * 4, True)), plain,
            REQUEST))
        # Every record a candidate, not only the doses: a support three times wider.
        wide = copy.deepcopy(REQUEST)
        wide["support"]["candidates"]["kinds"] = ["dose", "observation"]
        wide["support"]["max_configurations"] = 1000
        arms["wide_support_fixed_law"] = estimates(fit(
            root, directory, f"{name}-wide", model(START, segmented_level(law, False)), plain, wide))
    return arms, fitted, fixed


def subject_rows(result, truth):
    if "report" not in result:
        return []
    by_subject = {s["subject"]: s for s in result["report"]["subjects"]}
    rows = []
    for t in truth:
        s = by_subject[t["subject"]]
        rows.append({"subject": t["subject"], "true_count": t["count"], "true_cuts": t["cuts"],
                     "prior_by_count": s["prior_by_count"],
                     "posterior_by_count": s["posterior_by_count"], "map_count": s["map"]["count"],
                     "inclusion": [[c["index"], p["posterior"]]
                                   for c, p in zip(s["candidates"], s["inclusion"])]})
    return rows


def run(root, mode):
    tier = TIERS[mode]
    scenarios = {}
    with tempfile.TemporaryDirectory(prefix="segmented-iov-") as scratch:
        directory = Path(scratch)
        for index, (scenario, truth_values) in enumerate(SCENARIOS.items()):
            replicates = []
            for replicate in range(tier["replicates"]):
                seed = 20261203 + 1000 * index + replicate
                plain, series, truth = simulate(truth_values, seed,
                                                truth_values.get("subjects", tier["subjects"]))
                arms, fitted, fixed = run_arms(root, directory, f"{scenario}-{replicate}", truth_values,
                                               tier["sensitivity"], plain, series)
                replicates.append({"replicate": replicate, "seed": seed, "arms": arms,
                                   "subjects_fitted_law": subject_rows(fitted, truth),
                                   "subjects_fixed_law": subject_rows(fixed, truth)})
                print(f"{scenario} {replicate}: " + ", ".join(
                    f"{arm}={'failed' if 'failed' in e else round(e['CL'], 3)}"
                    for arm, e in arms.items()), flush=True)
            scenarios[scenario] = {"truth": truth_values, "replicates": replicates,
                                   "summary": summarize(truth_values, replicates)}
    return {"schema": "mantra.validation.segmented-iov-calibration/v1", "issue": 293, "mode": mode,
            "start": START, "design": {"doses": DOSES, "samples_after_dose": SAMPLES,
                                       "request": REQUEST, **tier},
            "scenarios": scenarios}


# The chart coordinates the uncertainty report names, and each one's true value.
WALD = {"log_CL": lambda t: math.log(t["CL"]), "log_V": lambda t: math.log(t["V"]),
        "log_SIGMA_ADD": lambda t: math.log(t["SIGMA_ADD"]),
        "omega_log_cholesky_0_0": lambda t: 0.5 * math.log(t["omega2"]),
        "pi_log_cholesky_0_0": lambda t: 0.5 * math.log(t["pi2"])}


# A change is detected where the data multiply its prior odds by at least this (a Bayes factor for
# K > 0 against K = 0): a rule that reads the data's evidence, not the prior, so it means the same
# under a fixed and a fitted count law and where `pi^2` is estimated at zero (every count then
# predicts the same records and the posterior is the prior).
BAYES_FACTOR_THRESHOLD = 3.0


def change_bayes_factor(subject):
    prior, posterior = subject["prior_by_count"][0], subject["posterior_by_count"][0]
    if prior <= 0.0 or prior >= 1.0:
        return None
    if posterior <= 0.0:
        return math.inf
    return ((1.0 - posterior) / posterior) / ((1.0 - prior) / prior)


def detection(subjects):
    if not subjects:
        return None
    factors = [change_bayes_factor(s) for s in subjects]
    truth = [s["true_count"] > 0 for s in subjects]
    decided = [(f, t) for f, t in zip(factors, truth) if f is not None]
    positives = [f >= BAYES_FACTOR_THRESHOLD for f, t in decided if t]
    negatives = [f >= BAYES_FACTOR_THRESHOLD for f, t in decided if not t]
    change = [1.0 - s["posterior_by_count"][0] for s in subjects]
    prior_change = [1.0 - s["prior_by_count"][0] for s in subjects]
    inclusion = [(p, index in s["true_cuts"]) for s in subjects for index, p in s["inclusion"]]
    cap = len(subjects[0]["prior_by_count"]) - 1
    beyond = [s for s in subjects if s["true_count"] > cap]
    return {
        "subjects": len(subjects),
        "subjects_without_a_prior_choice": len(subjects) - len(decided),
        # Subjects whose truth has more changes than the fit's Kmax: their posterior mass at the cap.
        "beyond_cap": {
            "subjects": len(beyond),
            "mean_posterior_at_cap": float(np.mean([s["posterior_by_count"][cap] for s in beyond])),
            "map_at_cap": float(np.mean([s["map_count"] == cap for s in beyond])),
        } if beyond else None,
        "mean_prior_change": float(np.mean(prior_change)),
        "mean_posterior_change_when_changed": float(np.mean(
            [c for c, t in zip(change, truth) if t])) if any(truth) else None,
        "mean_posterior_change_when_unchanged": float(np.mean(
            [c for c, t in zip(change, truth) if not t])) if not all(truth) else None,
        "bayes_factor_threshold": BAYES_FACTOR_THRESHOLD,
        "false_positive_rate": float(np.mean(negatives)) if negatives else None,
        "false_negative_rate": float(1.0 - np.mean(positives)) if positives else None,
        "map_count_accuracy": float(np.mean([s["map_count"] == s["true_count"] for s in subjects])),
        # Inclusion calibration: candidates binned by their posterior inclusion probability, each
        # bin's mean probability beside the share of its candidates that were true cuts.
        "inclusion_calibration": [
            {"bin": [lo, hi], "candidates": len(members),
             "mean_probability": float(np.mean([p for p, _ in members])),
             "true_cut_share": float(np.mean([hit for _, hit in members]))}
            for lo, hi in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:])
            for members in [[(p, hit) for p, hit in inclusion
                             if lo <= p < hi or (hi == 1.0 and p == 1.0)]]
            if members],
    }


def summarize(truth_values, replicates):
    arms = sorted({arm for r in replicates for arm in r["arms"]})
    summary = {"arms": {}}
    for arm in arms:
        fits = [r["arms"][arm] for r in replicates if "failed" not in r["arms"][arm]]
        row = {"fits": len(fits), "failed": len(replicates) - len(fits),
               "converged": sum(1 for f in fits if f["converged"])}
        for key in ("CL", "V", "SIGMA_ADD", "omega2", "pi2"):
            values = [f[key] for f in fits if key in f]
            if values:
                row[f"{key}_relative_bias"] = float(np.mean(
                    [(v - truth_values[key]) / truth_values[key] for v in values]))
        row["mean_objective"] = float(np.mean([f["objective"] for f in fits])) if fits else None
        trends = [f["trend_variance"] for f in fits if "trend_variance" in f]
        if trends:
            row["trend_variance_mean"] = float(np.mean(trends))
        counts = [f["count"] for f in fits if f.get("count")]
        if counts:
            row["count_mean"] = [float(np.mean([c[k] for c in counts])) for k in range(len(counts[0]))]
            row["count_at_vertex"] = sum(1 for c in counts if max(c) > 1 - 1e-4)
            row["count_all_on_no_change"] = sum(1 for c in counts if c[0] > 1 - 1e-4)
        wald = [f for f in fits if f.get("wald_qualified")]
        row["wald_qualified"] = len(wald)
        if wald:
            row["wald_coverage_95"] = {
                name: float(np.mean([abs(f["wald"][name][0] - true(truth_values))
                                     <= 1.959963984540054 * f["wald"][name][1] for f in wald]))
                for name, true in WALD.items() if name in wald[0]["wald"]}
        summary["arms"][arm] = row
    # The lack of fit at Kmax = 2 where the truth goes beyond it: the objective's drop when the
    # same replicate is fitted with Kmax = 3, paired by replicate.
    pairs = [(r["arms"]["segmented_fitted_law"]["objective"], r["arms"]["kmax_3_fitted_law"]["objective"])
             for r in replicates
             if "kmax_3_fitted_law" in r["arms"]
             and "failed" not in r["arms"]["segmented_fitted_law"]
             and "failed" not in r["arms"]["kmax_3_fitted_law"]]
    if pairs:
        summary["kmax_3_objective_drop"] = {"replicates": len(pairs),
                                            "mean": float(np.mean([a - b for a, b in pairs])),
                                            "positive": sum(1 for a, b in pairs if a - b > 0)}
    summary["detection_fitted_law"] = detection([s for r in replicates for s in r["subjects_fitted_law"]])
    summary["detection_fixed_law"] = detection([s for r in replicates for s in r["subjects_fixed_law"]])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = run(root, arguments.mode)
    path = report_path(root / LAYER / "reports", "calibration", arguments.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({name: scenario["summary"] for name, scenario in report["scenarios"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
