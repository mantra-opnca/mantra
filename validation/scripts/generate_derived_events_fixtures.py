#!/usr/bin/env python3
"""Authors the derived-events validation fixtures (issue #255).

`python3 validation/scripts/generate_derived_events_fixtures.py .` writes the models, event
documents and `mantra.derived-metric-request/v1alpha2` requests of every case into
validation/derived_events/fixtures/, with `cases.json` saying how each is run and what the oracle
(`derived_events_oracle.py`) checks it against. The trajectories are chosen to have closed forms:
a two-dose oral Bateman curve, a three-dose IV bolus (jumps), and an undamped oscillator
`x(t) = A sin(w t)` (a two-state linear `generic_ode`), so every expected value is computed
independently of the engine.
"""
import copy
import json
import sys
from pathlib import Path

STUDY = "validation/derived_events"
FIX = f"{STUDY}/fixtures"
REQ = "mantra.derived-metric-request/v1alpha2"

ORAL = "fixtures/one_compartment_oral.model.json"
ORAL_EVENTS = "fixtures/one_compartment_oral.events.json"


def write(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    return path


def oral_model(root):
    return json.loads((root / ORAL).read_text())


def iv_model(root):
    model = oral_model(root)
    science = model["scientific_model"]
    science["id"] = "iv-one-compartment"
    science["parameters"] = [p for p in science["parameters"] if p["id"] != "Ka"]
    science["random_effects"] = [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                  "covariance": [[0.09, 0.01], [0.01, 0.09]]}]
    science["individual_parameters"] = [p for p in science["individual_parameters"]
                                        if p["id"] != "Ka_i"]
    science["components"] = [{"kind": "one_compartment_linear", "id": "PK",
                              "administration": "iv_bolus", "clearance": "CL_i",
                              "volume": "V_i"}]
    model["capability_requirements"] = ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"]
    return model


def oscillator_model():
    fixed = lambda i: {"op": "fixed", "id": i}  # noqa: E731
    individual = lambda i: {"op": "individual", "id": i}  # noqa: E731
    state = lambda i: {"op": "state", "id": i}  # noqa: E731
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "oscillator",
            "parameters": [
                {"id": "OMEGA", "value": 0.5, "unit": {"symbol": "1/h"}, "domain": "positive",
                 "role": "structural"},
                {"id": "AMP", "value": 2.0, "unit": {"symbol": "1"}, "domain": "positive",
                 "role": "structural"},
                {"id": "SIGMA", "value": 0.4, "unit": {"symbol": "1"}, "domain": "nonnegative",
                 "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_A"], "covariance": [[0.04]]}],
            "individual_parameters": [
                {"id": "OMEGA_i", "unit": {"symbol": "1/h"}, "expression": fixed("OMEGA")},
                {"id": "AMP_i", "unit": {"symbol": "1"},
                 "expression": {"op": "multiply", "args": [
                     fixed("AMP"), {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_A"}}]}},
            ],
            "components": [{
                "kind": "generic_ode", "id": "OSC", "compartments": ["X", "Y"],
                "dosing": {"mode": "direct", "dose_compartment": "X"},
                "initial_state": {"Y": {"source": "individual", "id": "AMP_i"}},
                "derivatives": [
                    {"op": "multiply", "args": [individual("OMEGA_i"), state("Y")]},
                    {"op": "negate", "arg": {"op": "multiply",
                                             "args": [individual("OMEGA_i"), state("X")]}},
                ],
            }],
            "endpoints": [{"id": "POSITION", "component": "OSC",
                           "prediction": {"compartment": {"id": "X"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {},
    }


def count_model(root, family):
    model = oral_model(root)
    science = model["scientific_model"]
    science["id"] = f"oral-{family}"
    science["parameters"] = [p for p in science["parameters"] if p["role"] != "residual"]
    if family == "binomial":
        likelihood = {"kind": "distribution", "family": "binomial",
                      "parameters": {"n": {"constant": {"value": 10.0}},
                                     "theta": {"prediction": {"link": "logit"}}}}
    else:
        science["parameters"].append({"id": "SHAPE", "value": 2.0, "unit": {"symbol": "1"},
                                      "domain": "positive", "role": "residual"})
        likelihood = {"kind": "distribution", "family": "beta_binomial",
                      "parameters": {"n": {"constant": {"value": 10.0}},
                                     "alpha": {"prediction": {"link": "log"}},
                                     "beta": {"residual": {"id": "SHAPE"}}}}
    science["endpoints"][0]["likelihood"] = likelihood
    return model


def events(records, **header):
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}}
    document.update(header)
    document["records"] = records
    return document


def dose(subject, time, row, amount=100.0, route="extravascular"):
    return {"subject": subject, "time": time, "order": 0, "source_row": row, "kind": "dose",
            "administration": route, "amount": amount}


def two_dose_oral():
    return events(
        [dose("s1", 0.0, 0), dose("s1", 8.0, 1),
         {"subject": "s1", "time": 0.0, "order": None, "source_row": 2, "kind": "covariate_value",
          "covariate": "BASE", "value": 3.0},
         {"subject": "s1", "time": 0.0, "order": None, "source_row": 5, "kind": "covariate_value",
          "covariate": "UNMEASURED", "missing": "not_done"},
         {"subject": "s1", "time": 0.0, "order": 1, "source_row": 3, "kind": "series_event",
          "series": "REF", "value": 2.0},
         {"subject": "s1", "time": 12.0, "order": None, "source_row": 4, "kind": "series_event",
          "series": "REF", "value": 1.0}],
        covariates=[{"id": "BASE", "value": {"type": "numeric", "unit": "mg/L"},
                     "missingness": {"policy": "forbidden"}},
                    {"id": "UNMEASURED", "value": {"type": "numeric", "unit": "mg/L"},
                     "missingness": {"policy": "explicit_states", "states": ["not_done"]}}],
        series=[{"id": "REF", "value": {"type": "numeric", "unit": "mg/L"},
                 "missingness": {"policy": "forbidden"}}],
    )


def request(trajectory, metrics, series=None, population=None, summary=None, scale=None,
            endpoint="DV"):
    body = {"schema_version": REQ, "target": {"endpoint": endpoint}, "trajectory": trajectory}
    if scale:
        body["target"]["scale"] = scale
    if series:
        body["series"] = series
    body["metrics"] = metrics
    if population:
        body["population"] = population
    if summary:
        body["summary"] = summary
    return body


def continuous(start, end, side="after", end_side=None):
    trajectory = {"kind": "continuous_prediction", "window": {"start": start, "end": end},
                  "event_side": side}
    if end_side:
        trajectory["end_event_side"] = end_side
    return trajectory


def cond(comparison, threshold, series=None, unit=None):
    condition = {"comparison": comparison, "threshold": threshold}
    if series:
        condition["series"] = series
    if unit:
        condition["unit"] = unit
    return condition


SCHEDULE = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0]


def main(root):
    root = Path(root)
    cases = []

    def case(identifier, model, events_path, body, *, group, oracle, command="metrics",
             cli_args=None, expect_error=None, evidence=None):
        request_path = write(root, f"{FIX}/{identifier}.derived-metric-request.json", body)
        cases.append({"id": identifier, "group": group, "model": model, "events": events_path,
                      "request_path": request_path,
                      "report_path": f"{STUDY}/reports/{identifier}.json",
                      "command": command, "cli_args": cli_args or [],
                      "expect_error": expect_error, "oracle": oracle,
                      "evidence": evidence})

    iv = write(root, f"{FIX}/iv_bolus.model.json", iv_model(root))
    osc = write(root, f"{FIX}/oscillator.model.json", oscillator_model())
    binomial = write(root, f"{FIX}/oral_binomial.model.json", count_model(root, "binomial"))
    beta_binomial = write(root, f"{FIX}/oral_beta_binomial.model.json",
                          count_model(root, "beta_binomial"))
    oral2 = write(root, f"{FIX}/oral_two_doses.events.json", two_dose_oral())
    iv3 = write(root, f"{FIX}/iv_three_doses.events.json",
                events([dose("s1", t, i, route="iv") for i, t in enumerate([0.0, 8.0, 16.0])]))
    osc_events = write(root, f"{FIX}/oscillator.events.json", events(
        [{"subject": "s1", "time": 0.0, "order": None, "source_row": 0, "kind": "observation",
          "value": 0.0}]))

    # 1. Interval and running averages -------------------------------------------------------
    averages = [
        {"id": "avg4", "transform": {"kind": "moving_time_average", "width": 4.0,
                                     "alignment": "trailing", "incomplete_window": "non_evaluable"}},
        {"id": "avg4_short", "transform": {"kind": "moving_time_average", "width": 4.0,
                                           "alignment": "trailing",
                                           "incomplete_window": "shorten_and_report"}},
        {"id": "cum", "transform": {"kind": "cumulative_time_average", "origin": 0.0}},
    ]
    case("averages_continuous", ORAL, oral2, request(continuous(0.0, 24.0), [
        {"id": "twa", "kind": "time_weighted_average"},
        {"id": "cum_values", "kind": "series_values", "series": "cum",
         "times": [1.0, 4.0, 12.0, 24.0], "event_side": "after"},
        {"id": "avg4_values", "kind": "series_values", "series": "avg4",
         "times": [2.0, 4.0, 6.0, 10.0, 12.0, 24.0], "event_side": "after"},
        {"id": "avg4_short_values", "kind": "series_values", "series": "avg4_short",
         "times": [0.5, 2.0, 4.0, 10.0], "event_side": "after"},
        {"id": "avg4_max", "kind": "maximum", "series": "avg4"},
        {"id": "cum_at_24", "kind": "value_at_time", "series": "cum", "time": 24.0},
    ], series=averages), group="averages", oracle="averages")
    case("averages_sampled", ORAL, oral2, request(
        {"kind": "sampled_prediction", "times": SCHEDULE, "interpolation": "linear_trapezoid",
         "event_side": "after"},
        [{"id": "twa", "kind": "time_weighted_average"},
         {"id": "avg4_values", "kind": "series_values", "series": "avg4",
          "times": [4.0, 10.0, 24.0]},
         {"id": "cum_values", "kind": "series_values", "series": "cum", "times": [4.0, 12.0, 24.0]}],
        series=[averages[0], averages[2]]), group="averages", oracle="averages_sampled")

    # 2. Baseline-relative response ------------------------------------------------------------
    decrease = {"id": "decrease", "transform": {
        "kind": "percent_change_from_reference", "direction": "decrease",
        "reference": {"kind": "trajectory_value", "time": 4.0}}}
    case("baseline_response", ORAL, oral2, request(continuous(0.0, 24.0), [
        {"id": "responder_7", "kind": "condition_at_time", "time": 7.0,
         "condition": cond("greater_than_or_equal", 50.0, "decrease", "%")},
        {"id": "responder_24", "kind": "condition_at_time", "time": 24.0,
         "condition": cond("greater_than_or_equal", 50.0, "decrease", "%")},
        {"id": "raw_above_50", "kind": "condition_at_time", "time": 24.0,
         "condition": cond("greater_than_or_equal", 50.0)},
        {"id": "time_to_response", "kind": "time_to_condition", "origin": 4.0, "horizon": 24.0,
         "condition": cond("greater_than_or_equal", 50.0, "decrease")},
        {"id": "pct_change_7", "kind": "percent_change_from_reference_at_time", "time": 7.0,
         "direction": "decrease", "reference": {"kind": "trajectory_value", "time": 4.0}},
        {"id": "from_covariate_6", "kind": "percent_change_from_reference_at_time", "time": 6.0,
         "direction": "increase", "reference": {"kind": "declared_covariate", "id": "BASE"}},
        {"id": "missing_covariate", "kind": "change_from_reference_at_time", "time": 6.0,
         "direction": "increase", "reference": {"kind": "declared_covariate", "id": "UNMEASURED"}},
        {"id": "from_series", "kind": "series_values", "series": "vs_ref",
         "times": [6.0, 14.0]},
        {"id": "from_zero", "kind": "condition_at_time", "time": 6.0,
         "condition": cond("greater_than", 10.0, "from_zero")},
    ], series=[decrease,
               {"id": "vs_ref", "transform": {"kind": "absolute_change_from_reference",
                                              "direction": "increase",
                                              "reference": {"kind": "declared_series", "id": "REF"}}},
               {"id": "from_zero", "transform": {"kind": "relative_change_from_reference",
                                                 "direction": "increase",
                                                 "reference": {"kind": "trajectory_value",
                                                               "time": 0.0, "event_side": "before"}}}],
        scale={"factor": 1.0, "output_unit": "mg/L"}), group="baseline", oracle="baseline")
    case("responder_population", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), [
        {"id": "above_0_8", "kind": "condition_at_time", "time": 10.0,
         "condition": cond("greater_than", 0.8)},
        {"id": "ttc", "kind": "time_to_condition", "origin": 2.0, "horizon": 24.0,
         "condition": cond("less_than", 0.8)},
    ], population={"kind": "population", "draws": 1000, "seed": 2550},
        summary={"indicator_interval": {"method": "clopper_pearson", "level": 0.95},
                 "event_time_points": [4.0, 8.0]}),
        group="baseline", oracle="population", cli_args=["--threads", "4"])
    case("responder_typical", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), [
        {"id": "above_0_8", "kind": "condition_at_time", "time": 10.0,
         "condition": cond("greater_than", 0.8)},
    ]), group="baseline", oracle="typical_indicator")

    # 3. Event time and censoring --------------------------------------------------------------
    case("event_times_continuous", ORAL, oral2, request(continuous(0.0, 24.0), [
        {"id": "first", "kind": "first_attainment", "condition": cond("greater_than", 2.0)},
        {"id": "after_6", "kind": "time_to_condition", "origin": 6.0, "horizon": 24.0,
         "condition": cond("greater_than", 2.0)},
        {"id": "never", "kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
         "horizon": 24.0, "condition": cond("greater_than", 10.0)},
        {"id": "restricted_never", "kind": "restricted_event_free_time", "origin": 0.0,
         "origin_event_side": "after", "horizon": 24.0, "condition": cond("greater_than", 10.0)},
        {"id": "prevalent", "kind": "time_to_condition", "origin": 2.0, "horizon": 24.0,
         "condition": cond("greater_than", 2.0)},
        {"id": "prevalent_incident", "kind": "time_to_condition", "origin": 2.0, "horizon": 24.0,
         "prevalent": "count_as_incident", "condition": cond("greater_than", 2.0)},
        {"id": "sustained_3", "kind": "first_sustained_attainment", "sustained_for": 3.0,
         "condition": cond("greater_than", 2.0)},
        {"id": "sustained_8", "kind": "first_sustained_attainment", "sustained_for": 8.0,
         "condition": cond("greater_than", 2.0)},
    ]), group="event_time", oracle="event_continuous")
    for detection in ["visit_time", "interval", "linear_interpolation"]:
        case(f"event_times_sampled_{detection}", ORAL, oral2, request(
            {"kind": "sampled_prediction", "times": SCHEDULE, "interpolation": "linear_trapezoid",
             "event_side": "after"},
            [{"id": "below_1", "kind": "time_to_condition", "origin": 10.0, "horizon": 24.0,
              "detection": detection, "condition": cond("less_than", 1.0)},
             {"id": "above_2", "kind": "time_to_condition", "origin": 0.0, "horizon": 24.0,
              "detection": detection, "condition": cond("greater_than", 2.0)}]),
            group="event_time", oracle="event_sampled")
    for name, threshold in [("settled", 0.5), ("unsettled", 0.2)]:
        case(f"blq_events_{name}", ORAL, oral2, request(
            {"kind": "observed_outcome", "times": SCHEDULE, "interpolation": "linear_trapezoid",
             "event_side": "after", "noise_draws": 400, "seed": 2551,
             "censoring": {"lloq": 0.3, "policy": "drop_flagged"}},
            [{"id": "below", "kind": "time_to_condition", "origin": 10.0, "horizon": 24.0,
              "detection": "interval", "condition": cond("less_than", threshold)}]),
            group="event_time", oracle=f"blq_{name}")

    # 4. Recurrent crossings and episodes --------------------------------------------------------
    case("recurrent_oscillator", osc, osc_events, request(continuous(0.0, 40.0), [
        {"id": "count_1", "kind": "crossing_count", "threshold": 1.0, "direction": "either"},
        {"id": "rising_1", "kind": "crossing_count", "threshold": 1.0, "direction": "rising"},
        {"id": "third_1", "kind": "time_of_nth_crossing", "threshold": 1.0, "direction": "either",
         "n": 3},
        {"id": "last_1", "kind": "last_crossing", "threshold": 1.0, "direction": "either"},
        {"id": "touch_2", "kind": "crossing_count", "threshold": 2.0, "direction": "either"},
        {"id": "episodes_touch", "kind": "episode_count",
         "condition": cond("greater_than_or_equal", 2.0)},
        {"id": "episodes_1", "kind": "episodes", "condition": cond("greater_than", 1.0)},
        {"id": "episodes_refractory", "kind": "episode_count",
         "condition": cond("greater_than", 1.0),
         "events": {"refractory": {"duration": 13.0, "from": "entry"}}},
        {"id": "excess_1", "kind": "excess_integral", "threshold": 1.0},
        {"id": "deficit_1", "kind": "deficit_integral", "threshold": 1.0},
        {"id": "fraction_1", "kind": "condition_duration_fraction",
         "condition": cond("greater_than", 1.0)},
        {"id": "slope_0", "kind": "slope_at_time", "time": 0.0, "side": "after"},
        {"id": "max_rate", "kind": "maximum_rate_of_change"},
    ], endpoint="POSITION"), group="recurrent", oracle="oscillator")
    case("recurrent_iv_jumps", iv, iv3, request(continuous(0.0, 24.0), [
        {"id": "count_3", "kind": "crossing_count", "threshold": 3.0, "direction": "either"},
        {"id": "rising_3", "kind": "crossing_count", "threshold": 3.0, "direction": "rising"},
        {"id": "episodes_3", "kind": "episodes", "condition": cond("greater_than", 3.0)},
        {"id": "excess_3", "kind": "excess_integral", "threshold": 3.0},
    ]), group="recurrent", oracle="iv")
    case("recurrent_noisy_visits", osc, osc_events, request(
        {"kind": "observed_outcome", "times": [float(t) for t in range(0, 41)],
         "interpolation": "linear_trapezoid", "noise_draws": 300, "seed": 2552},
        [{"id": "raw", "kind": "episode_count", "detection": "visit_time",
          "condition": cond("greater_than", 1.0)},
         {"id": "hysteresis", "kind": "episode_count", "detection": "visit_time",
          "condition": cond("greater_than", 1.0), "events": {"exit_threshold": 0.0}},
         {"id": "hysteresis_dwell", "kind": "episode_count", "detection": "visit_time",
          "condition": cond("greater_than", 1.0),
          "events": {"exit_threshold": 0.0, "minimum_dwell": 2.0}}],
        endpoint="POSITION"), group="recurrent", oracle="noisy_visits")

    # 5. Observation-distribution estimands --------------------------------------------------------
    for name, model in [("binomial", binomial), ("beta_binomial", beta_binomial)]:
        tails = []
        for t in [1.0, 6.0, 12.0]:
            for comparison, k in [("greater_than_or_equal", 7), ("greater_than", 7),
                                  ("less_than", 3), ("less_than_or_equal", 3)]:
                tails.append({"id": f"p_{comparison}_{k}_at_{int(t)}",
                              "kind": "probability_of_condition", "time": t,
                              "condition": cond(comparison, float(k))})
        case(f"exact_tail_{name}", model, oral2, request(
            {"kind": "sampled_prediction", "times": [1.0, 6.0, 12.0],
             "interpolation": "linear_trapezoid"}, tails), group="distribution",
            oracle=f"tail_{name}")
        case(f"monte_carlo_{name}", model, oral2, request(
            {"kind": "observed_outcome", "times": [1.0, 6.0, 12.0],
             "interpolation": "linear_trapezoid", "noise_draws": 4000, "seed": 2553},
            [{"id": "ge7_at_6", "kind": "condition_at_time", "time": 6.0,
              "condition": cond("greater_than_or_equal", 7.0)},
             {"id": "le3_at_12", "kind": "condition_at_time", "time": 12.0,
              "condition": cond("less_than_or_equal", 3.0)}]),
            group="distribution", oracle=f"monte_carlo_{name}")
    observed = {"kind": "observed_outcome", "times": [1.0, 2.0, 3.0],
                "interpolation": "linear_trapezoid", "noise_draws": 2, "seed": 1}
    case("refused_hidden_markov", "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
         "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json",
         request(observed, [{"id": "m", "kind": "condition_at_time", "time": 2.0,
                             "condition": cond("greater_than", 1.0)}], endpoint="SEIZURES"),
         group="distribution", oracle="refusal", expect_error="hidden-Markov")
    case("refused_observed_lag", "validation/observed_lag_likelihoods/fixtures/binary_markov.model.json",
         "validation/observed_lag_likelihoods/fixtures/binary_markov.events.json",
         request(observed, [{"id": "m", "kind": "condition_at_time", "time": 2.0,
                             "condition": cond("greater_than", 0.5)}], endpoint="Y"),
         group="distribution", oracle="refusal", expect_error="observed-lag")

    # 6. Variability and EBE sources ----------------------------------------------------------------
    ebe_metrics = [
        {"id": "auc", "kind": "integral"},
        {"id": "ttc", "kind": "time_to_condition", "origin": 0.0, "origin_event_side": "after",
         "horizon": 24.0, "condition": cond("greater_than", 2.0)},
        {"id": "episodes", "kind": "episodes", "condition": cond("greater_than", 1.0)},
    ]
    case("ebe_from_evaluation", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), ebe_metrics,
         population={"kind": "individual", "source": {
             "kind": "ebe", "artifact": "../reports/ebe_evaluation.json", "subject": "subject-2"}}),
         group="variability", oracle="ebe")
    case("ebe_from_diagnostics", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), ebe_metrics,
         population={"kind": "individual", "source": {
             "kind": "ebe", "artifact": "../reports/ebe_diagnostics.json", "subject": "subject-2"}}),
         group="variability", oracle="ebe")
    case("ebe_wrong_model", iv, ORAL_EVENTS, request(continuous(0.0, 24.0),
         [{"id": "auc", "kind": "integral"}],
         population={"kind": "individual", "source": {
             "kind": "ebe", "artifact": "../reports/ebe_evaluation.json", "subject": "subject-2"}}),
         group="variability", oracle="refusal", expect_error="model hash")
    case("ebe_unknown_subject", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0),
         [{"id": "auc", "kind": "integral"}],
         population={"kind": "individual", "source": {
             "kind": "ebe", "artifact": "../reports/ebe_evaluation.json", "subject": "nobody"}}),
         group="variability", oracle="refusal", expect_error="no subject")
    # The explicit vector is written by the runner from the evaluation (its own case).
    case("ebe_explicit", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), ebe_metrics,
         population={"kind": "individual", "source": {"kind": "explicit", "eta": [0.0, 0.0, 0.0]}}),
         group="variability", oracle="ebe_explicit")
    case("thread_invariance", ORAL, ORAL_EVENTS, request(continuous(0.0, 24.0), [
        {"id": "episodes", "kind": "episodes", "condition": cond("greater_than", 1.0),
         "events": {"exit_threshold": 0.8, "minimum_dwell": 0.5}},
        {"id": "ttc", "kind": "time_to_condition", "origin": 2.0, "horizon": 24.0,
         "condition": cond("less_than", 0.8)},
        {"id": "avg", "kind": "series_values", "series": "avg", "times": [6.0, 12.0]},
    ], series=[{"id": "avg", "transform": {"kind": "moving_time_average", "width": 4.0,
                                           "alignment": "trailing",
                                           "incomplete_window": "non_evaluable"}}],
        population={"kind": "population", "draws": 100, "seed": 2554}),
        group="variability", oracle="threads", cli_args=["--threads", "1"])

    # 7. Decision integration (issue #66) ------------------------------------------------------
    decision_model = "validation/decision/fixtures/decision_oral.model.json"
    decision_events = "validation/decision/fixtures/decision_oral.events.json"
    window = {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 12.0},
              "event_side": "after", "end_event_side": "before"}

    def on_window(kind):
        return {"target": {"endpoint": "DV"}, "trajectory": window, "metric": kind}

    restricted_metric = {"kind": "restricted_event_free_time", "origin": 2.0, "horizon": 12.0,
                         "horizon_event_side": "before", "condition": cond("less_than", 2.0)}
    criteria = [
        {"id": "excess", "role": "objective", "direction": "minimize",
         "statistic": {"kind": "metric_summary", "summary": "mean",
                       "metric": on_window({"kind": "excess_integral", "threshold": 3.0})}},
        {"id": "probability", "role": "report",
         "statistic": {"kind": "metric_summary", "summary": "mean",
                       "metric": on_window({"kind": "probability_of_condition", "time": 6.0,
                                            "condition": cond("greater_than_or_equal", 2.0)})}},
        {"id": "restricted", "role": "report",
         "statistic": {"kind": "metric_summary", "summary": "mean",
                       "metric": on_window(restricted_metric)}},
        {"id": "responders", "role": "report",
         "statistic": {"kind": "indicator_rate",
                       "metric": on_window({"kind": "condition_at_time", "time": 6.0,
                                            "condition": cond("greater_than_or_equal", 2.0)})}},
        {"id": "crossings", "role": "report",
         "statistic": {"kind": "expected_count",
                       "metric": on_window({"kind": "crossing_count", "threshold": 3.0,
                                            "direction": "either"})}},
        {"id": "event_by_6", "role": "report",
         "statistic": {"kind": "event_probability", "time": 4.0,
                       "metric": on_window({"kind": "time_to_condition", "origin": 2.0,
                                            "horizon": 12.0, "horizon_event_side": "before",
                                            "condition": cond("less_than", 2.0)})}},
        {"id": "restricted_mean", "role": "report",
         "statistic": {"kind": "restricted_mean_event_time",
                       "metric": on_window({"kind": "time_to_condition", "origin": 2.0,
                                            "horizon": 12.0, "horizon_event_side": "before",
                                            "condition": cond("less_than", 2.0)})}},
    ]
    continuous_request = {
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "d", "kind": "event_amount", "selector": {"kind": "all_doses"},
                       "domain": {"kind": "continuous", "lower": 10.0, "upper": 500.0},
                       "unit": "mg"}],
        "criteria": criteria, "strategy": {"kind": "optimize"}}
    gradient_request = write(root, f"{FIX}/decision_gradient.decision-request.json",
                             continuous_request)
    step = 0.05
    for label, dose_value in [("at", 120.0), ("up", 120.0 + step), ("down", 120.0 - step)]:
        point = write(root, f"{FIX}/decision_gradient_{label}.point.json", {"d": [dose_value]})
        cases.append({"id": f"decision_gradient_{label}", "group": "decision",
                      "model": decision_model, "events": decision_events,
                      "request_path": gradient_request,
                      "report_path": f"{STUDY}/reports/decision_gradient_{label}.json",
                      "command": "design", "cli_args": ["--sensitivities", "--point", point],
                      "expect_error": None, "oracle": "decision_gradient",
                      "evidence": {"dose": dose_value, "step": step}})
    enumerate_request = dict(continuous_request)
    enumerate_request["decisions"] = [{"id": "d", "kind": "event_amount",
                                       "selector": {"kind": "all_doses"},
                                       "domain": {"kind": "discrete",
                                                  "values": [40.0, 80.0, 120.0, 160.0, 240.0]},
                                       "unit": "mg"}]
    enumerate_request["criteria"] = [
        {"id": "responders", "role": "objective", "direction": "maximize",
         "statistic": criteria[3]["statistic"]},
        {"id": "excess_cap", "role": "hard_constraint", "relation": "<=", "bound": 30.0,
         "statistic": criteria[0]["statistic"]},
        *[{**c, "role": "report"} for c in criteria[4:]],
    ]
    enumerate_request["strategy"] = {"kind": "enumerate"}
    cases.append({"id": "decision_enumerate", "group": "decision", "model": decision_model,
                  "events": decision_events,
                  "request_path": write(root, f"{FIX}/decision_enumerate.decision-request.json",
                                        enumerate_request),
                  "report_path": f"{STUDY}/reports/decision_enumerate.json",
                  "command": "design", "cli_args": [], "expect_error": None,
                  "oracle": "decision_enumerate", "evidence": None})

    write(root, f"{FIX}/cases.json", {"schema": "mantra.derived-events-validation-cases/v1",
                                      "cases": cases})
    print(f"wrote {len(cases)} derived-event cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
