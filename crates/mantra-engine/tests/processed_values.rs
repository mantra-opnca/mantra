//! Issue #317: processed values evaluated inside a subject's solve.
//!
//! The model is one-compartment intravenous elimination written as a `generic_ode`
//! (`C = 10 exp(-0.2 t)` per 100 mg dose), dosed every 12 h. Every expected value is a closed form
//! derived here, never through a MANTRA kernel, and each test fails under a plausible wrong
//! evaluator: the cumulative integral from zero, a window anchored on the wrong dose, the value
//! read on the wrong side of a dose, a duration that ignores the boundary, or a value read before
//! its window closes.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::simulate_subject;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const K: f64 = 0.2;
const C0: f64 = 10.0;

fn compile(value: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(value).unwrap())?
        .package
        .compile()
}

fn subject_of(records: Vec<Value>) -> SubjectEvents {
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut record)| {
            record["subject"] = json!("1");
            record["source_row"] = json!(row);
            record
        })
        .collect();
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn dose(time: f64) -> Value {
    json!({"time": time, "kind": "dose", "administration": "iv", "amount": 100.0})
}

fn observation(time: f64, endpoint: &str) -> Value {
    json!({"time": time, "kind": "observation", "value": 1.0, "endpoint": endpoint})
}

fn first_dose_interval(select: Value) -> Value {
    json!({"kind": "anchor_interval", "anchor": {"kind": "dose", "basis": "record"},
           "select": select, "start_side": "after", "end_side": "before"})
}

/// A processed value of the concentration, and an endpoint reading it once available.
fn processed(id: &str, metric: Value, window: Value, unit: &str) -> Value {
    json!({
        "id": id,
        "source": {"expression": {"op": "divide", "numerator": {"op": "state", "id": "central"},
                                  "denominator": {"op": "fixed", "id": "V"}},
                   "unit": {"symbol": "mg/L"}, "estimand": "continuous_prediction"},
        "metric": metric,
        "window": window,
        "availability": {"kind": "after_window", "before": {"kind": "refused"}},
        "unit": {"symbol": unit}
    })
}

fn model(values: Vec<Value>) -> Value {
    let outputs: Vec<Value> = values
        .iter()
        .map(|v| {
            let id = v["id"].as_str().unwrap();
            json!({"id": format!("OUT_{id}"), "unit": v["unit"],
                   "expression": {"op": "select", "cmp": "gt",
                                  "lhs": {"op": "has_processed", "id": id},
                                  "rhs": {"op": "constant", "value": 0.5},
                                  "then": {"op": "processed", "id": id},
                                  "otherwise": {"op": "constant", "value": -1.0}}})
        })
        .collect();
    let endpoints: Vec<Value> = values
        .iter()
        .map(|v| {
            let id = v["id"].as_str().unwrap();
            json!({"id": id, "component": "pk", "prediction": {"output": {"id": format!("OUT_{id}")}},
                   "likelihood": {"kind": "additive_normal", "sigma_add": format!("SIGMA_{id}")}})
        })
        .collect();
    let mut parameters = vec![
        json!({"id": "CL", "value": 2.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
    ];
    for v in &values {
        parameters.push(
            json!({"id": format!("SIGMA_{}", v["id"].as_str().unwrap()), "value": 0.1,
            "unit": v["unit"], "domain": "positive", "role": "residual"}),
        );
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "processed-iv",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [{"id": "CL_i", "unit": {"symbol": "L/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}],
            "components": [{"kind": "generic_ode", "id": "pk", "compartments": ["central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "fixed", "id": "V"}},
                    {"op": "state", "id": "central"}]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "central"}},
                "state_units": {"central": {"symbol": "mg"}}}],
            "endpoints": endpoints,
            "interface": {"outputs": outputs},
            "processed_values": values
        }
    })
}

fn predictions(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<f64> {
    simulate_subject(plan, subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
}

fn single(t: f64) -> f64 {
    C0 * math::exp(-K * t)
}

/// `integral_a^b` of one dose's concentration given at 0.
fn single_integral(a: f64, b: f64) -> f64 {
    C0 / K * (math::exp(-K * a) - math::exp(-K * b))
}

#[track_caller]
fn assert_rel(value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value - expected).abs() <= tolerance * expected.abs().max(1e-12),
        "{value} against {expected}"
    );
}

#[test]
fn every_window_class_matches_its_closed_form() {
    let values = vec![
        processed(
            "AUC24",
            json!({"kind": "integral"}),
            json!({"kind": "anchored", "anchor": {"kind": "dose", "basis": "record"},
                   "select": "first", "start_offset": 0.0, "end_offset": 24.0,
                   "start_side": "after", "end_side": "before"}),
            "mg.h/L",
        ),
        processed(
            "CMAX1",
            json!({"kind": "maximum"}),
            first_dose_interval(json!("first")),
            "mg/L",
        ),
        processed(
            "TROUGH2",
            json!({"kind": "value_at_time", "time": 12.0, "event_side": "before"}),
            first_dose_interval(json!({"index": 2})),
            "mg/L",
        ),
        processed(
            "TBELOW",
            json!({"kind": "duration_below", "threshold": 5.0, "boundary": "strict"}),
            first_dose_interval(json!("first")),
            "h",
        ),
        processed(
            "CAVG2",
            json!({"kind": "time_weighted_average"}),
            first_dose_interval(json!({"index": 2})),
            "mg/L",
        ),
        processed(
            "TCROSS",
            json!({"kind": "first_crossing", "threshold": 5.0, "direction": "falling"}),
            first_dose_interval(json!("first")),
            "h",
        ),
    ];
    let plan = compile(&model(values)).unwrap();
    let ids = ["AUC24", "CMAX1", "TROUGH2", "TBELOW", "CAVG2", "TCROSS"];
    let mut records = vec![dose(0.0), dose(12.0), dose(24.0)];
    records.extend(ids.iter().map(|id| observation(30.0, id)));
    let got = predictions(&plan, &subject_of(records));
    let crossing = math::ln(2.0) / K;
    let expected = [
        // The first 24 h after the first dose, both doses in it, the third (at 24) outside.
        single_integral(0.0, 24.0) + single_integral(0.0, 12.0),
        // Just after the first dose.
        C0,
        // Just before the third dose: the first two doses' remainders.
        single(24.0) + single(12.0),
        12.0 - crossing,
        (single_integral(12.0, 24.0) + single_integral(0.0, 12.0)) / 12.0,
        crossing,
    ];
    for ((id, value), want) in ids.iter().zip(&got).zip(expected) {
        let tolerance = 1e-5;
        assert!(
            (value - want).abs() <= tolerance * want.abs(),
            "{id}: {value} against {want}"
        );
    }
    // A bounded window value, never the cumulative integral (all three doses by 30 h).
    let cumulative =
        single_integral(0.0, 30.0) + single_integral(0.0, 18.0) + single_integral(0.0, 6.0);
    assert!(got[0] < cumulative - 1.0);
}

#[test]
fn a_value_read_before_its_window_closes_is_refused_per_subject() {
    let values = vec![processed(
        "AUC24",
        json!({"kind": "integral"}),
        json!({"kind": "literal", "start": 0.0, "end": 24.0,
               "start_side": "after", "end_side": "before"}),
        "mg.h/L",
    )];
    let mut document = model(values);
    // The endpoint reads it unguarded.
    document["scientific_model"]["interface"]["outputs"][0]["expression"] =
        json!({"op": "processed", "id": "AUC24"});
    let plan = compile(&document).unwrap();
    let early = subject_of(vec![dose(0.0), observation(10.0, "AUC24")]);
    let error = simulate_subject(&plan, &early, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("available only once its window closes (at 24)"),
        "{error}"
    );
    let late = subject_of(vec![dose(0.0), observation(30.0, "AUC24")]);
    assert_rel(
        predictions(&plan, &late)[0],
        single_integral(0.0, 24.0),
        1e-5,
    );
}

#[test]
fn an_unguarded_read_in_the_dynamics_is_refused_at_compilation() {
    let values = vec![processed(
        "AUC24",
        json!({"kind": "integral"}),
        json!({"kind": "literal", "start": 0.0, "end": 24.0,
               "start_side": "after", "end_side": "before"}),
        "mg.h/L",
    )];
    let mut document = model(values);
    document["scientific_model"]["components"][0]["derivatives"][0] = json!(
        {"op": "multiply", "args": [{"op": "processed", "id": "AUC24"}, {"op": "state", "id": "central"}]});
    let error = compile(&document).unwrap_err().to_string();
    assert!(
        error.contains("read inside generic_ode dynamics without a guard"),
        "{error}"
    );
}

#[test]
fn a_metric_without_a_value_is_refused_by_name() {
    let values = vec![processed(
        "TCROSS",
        json!({"kind": "first_crossing", "threshold": 50.0, "direction": "falling"}),
        first_dose_interval(json!("first")),
        "h",
    )];
    let plan = compile(&model(values)).unwrap();
    let subject = subject_of(vec![dose(0.0), dose(12.0), observation(30.0, "TCROSS")]);
    let error = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("has no value (NoCrossing)"), "{error}");
}

#[test]
fn an_interval_with_no_following_anchor_is_refused_by_name() {
    let values = vec![processed(
        "CMAX1",
        json!({"kind": "maximum"}),
        first_dose_interval(json!({"index": 2})),
        "mg/L",
    )];
    let plan = compile(&model(values)).unwrap();
    let subject = subject_of(vec![dose(0.0), dose(12.0), observation(30.0, "CMAX1")]);
    let error = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("has no following one to close the interval"),
        "{error}"
    );
}

#[test]
fn a_processed_value_agrees_with_the_metrics_report_over_the_same_window() {
    use mantra_engine::derived_metrics::{
        compute_derived_metrics, DerivedMetricRequest, EndpointTarget, EventSide, MetricKind,
        MetricSpec, NumericsPolicy, PopulationSpec, TrajectorySpec, Window,
        DERIVED_METRIC_REQUEST_SCHEMA,
    };
    let window = json!({"kind": "literal", "start": 0.0, "end": 12.0,
                        "start_side": "after", "end_side": "before"});
    let metrics: Vec<(&str, Value, &str)> = vec![
        ("AUC", json!({"kind": "integral"}), "mg.h/L"),
        ("CAVG", json!({"kind": "time_weighted_average"}), "mg/L"),
        ("CMAX", json!({"kind": "maximum"}), "mg/L"),
        ("CMIN", json!({"kind": "minimum"}), "mg/L"),
        (
            "TROUGH",
            json!({"kind": "value_at_time", "time": 12.0, "event_side": "before"}),
            "mg/L",
        ),
        (
            "TBELOW",
            json!({"kind": "duration_below", "threshold": 5.0, "boundary": "strict"}),
            "h",
        ),
        (
            "TABOVE",
            json!({"kind": "duration_above", "threshold": 5.0, "boundary": "non_strict"}),
            "h",
        ),
        (
            "TCROSS",
            json!({"kind": "first_crossing", "threshold": 5.0, "direction": "falling"}),
            "h",
        ),
        (
            "EXCESS",
            json!({"kind": "excess_integral", "threshold": 5.0}),
            "mg.h/L",
        ),
    ];
    let values: Vec<Value> = metrics
        .iter()
        .map(|(id, metric, unit)| processed(id, metric.clone(), window.clone(), unit))
        .collect();
    let mut document = model(values);
    let model_json = &mut document["scientific_model"];
    model_json["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "SIGMA_CONC", "value": 0.1, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"}));
    model_json["interface"]["outputs"].as_array_mut().unwrap().push(json!(
        {"id": "CP", "unit": {"symbol": "mg/L"}, "expression": {"op": "divide",
            "numerator": {"op": "state", "id": "central"}, "denominator": {"op": "fixed", "id": "V"}}}));
    model_json["endpoints"].as_array_mut().unwrap().push(json!(
        {"id": "CONC", "component": "pk", "prediction": {"output": {"id": "CP"}},
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_CONC"}}));
    let plan = compile(&document).unwrap();
    let mut records = vec![dose(0.0), dose(12.0), dose(24.0)];
    records.extend(metrics.iter().map(|(id, _, _)| observation(30.0, id)));
    let subject = subject_of(records.clone());
    let processed_values = predictions(&plan, &subject);

    let kinds: Vec<MetricKind> = metrics
        .iter()
        .map(|(_, metric, _)| serde_json::from_value(metric.clone()).unwrap())
        .collect();
    let request = DerivedMetricRequest {
        frem_experiment: None,
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: mantra_types::SemanticId("CONC".into()),
            scale: None,
        }
        .into(),
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window {
                start: 0.0,
                end: 12.0,
            },
            event_side: Some(EventSide::After),
            end_event_side: Some(EventSide::Before),
        },
        series: Vec::new(),
        metrics: metrics
            .iter()
            .zip(kinds)
            .map(|((id, _, _), kind)| MetricSpec::new(*id, kind))
            .collect(),
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        summary: None,
        regimen: None,
    };
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records.into_iter().enumerate().map(|(row, mut r)| {
            r["subject"] = json!("1"); r["source_row"] = json!(row); r }).collect::<Vec<_>>()
    }))
    .unwrap();
    let population = compile_event_document(&document).unwrap();
    let report = compute_derived_metrics(
        &plan,
        &population,
        &request,
        &mantra_model::RuntimePolicy::default(),
        "hash",
    )
    .unwrap();
    let results = &report.results[0].metrics;
    for ((id, _, _), value) in metrics.iter().zip(&processed_values) {
        let reported = results.iter().find(|m| m.id == *id).unwrap();
        let reported = reported.value.or(reported.time).unwrap();
        assert!(
            (value - reported).abs() <= 1e-6 * reported.abs().max(1.0),
            "{id}: processed {value} against reported {reported}"
        );
    }
}

fn reference(id: &str, metric: Value, end: f64, regimen: Value, unit: &str) -> Value {
    let mut value = processed(
        id,
        metric,
        json!({"kind": "literal", "start": 0.0, "end": end,
               "start_side": "after", "end_side": "before"}),
        unit,
    );
    value["availability"] = json!({"kind": "reference", "regimen": regimen});
    value
}

fn steady_state(maximum_cycles: usize) -> Value {
    json!({"cycle": [{"kind": "declared", "offset": 0.0, "administration": "iv", "amount": 100.0}],
           "period": 12.0,
           "burn_in": {"kind": "periodic_convergence", "absolute_tolerance": 1e-9,
                       "relative_tolerance": 1e-9, "consecutive_cycles": 2,
                       "maximum_cycles": maximum_cycles}})
}

#[test]
fn a_reference_regimen_is_its_steady_state_from_the_state_start() {
    let values = vec![
        reference(
            "CAVGSS",
            json!({"kind": "time_weighted_average"}),
            12.0,
            steady_state(80),
            "mg/L",
        ),
        reference(
            "CMAXSS",
            json!({"kind": "maximum"}),
            12.0,
            steady_state(80),
            "mg/L",
        ),
        reference(
            "TROUGHSS",
            json!({"kind": "value_at_time", "time": 12.0, "event_side": "before"}),
            12.0,
            steady_state(80),
            "mg/L",
        ),
        // The subject's own first dose, given once: its AUC over the first 12 h.
        reference(
            "AUCFIRST",
            json!({"kind": "integral"}),
            12.0,
            json!({"cycle": [{"kind": "from_dose", "offset": 0.0,
                              "anchor": {"kind": "dose", "basis": "record"}, "select": "first"}],
                   "period": 12.0, "burn_in": {"kind": "fixed_cycles", "count": 1}}),
            "mg.h/L",
        ),
    ];
    let mut document = model(values);
    // Read unguarded: a reference value is available from the state start.
    for (k, id) in ["CAVGSS", "CMAXSS", "TROUGHSS", "AUCFIRST"]
        .iter()
        .enumerate()
    {
        document["scientific_model"]["interface"]["outputs"][k]["expression"] =
            json!({"op": "processed", "id": id});
    }
    let plan = compile(&document).unwrap();
    let ids = ["CAVGSS", "CMAXSS", "TROUGHSS", "AUCFIRST"];
    let mut records =
        vec![json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": 200.0})];
    records.extend(ids.iter().map(|id| observation(1.0, id)));
    let got = predictions(&plan, &subject_of(records.clone()));
    let accumulation = 1.0 / (1.0 - math::exp(-K * 12.0));
    let expected = [
        100.0 / (2.0 * 12.0),
        C0 * accumulation,
        C0 * math::exp(-K * 12.0) * accumulation,
        2.0 * single_integral(0.0, 12.0),
    ];
    for ((id, value), want) in ids.iter().zip(&got).zip(expected) {
        assert_rel(*value, want, 1e-6);
        let _ = id;
    }
    // d Cavg_ss / d eta_CL = -Cavg_ss: the steady state's derivative, not one cycle's.
    let rows = mantra_engine::simulate_subject_with_sensitivities(
        &plan,
        &subject_of(records),
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_rel(rows[0].eta_derivatives[0], -expected[0], 1e-5);
    assert_rel(
        rows[3].eta_derivatives[0],
        {
            // d/deta of 2 C0/k (1 - exp(-12k)), k = 0.2 exp(eta).
            let k = K;
            2.0 * C0 * (-(1.0 - math::exp(-12.0 * k)) / k + 12.0 * math::exp(-12.0 * k))
        },
        1e-5,
    );
}

#[test]
fn a_steady_state_that_is_not_reached_is_refused_by_name() {
    let values = vec![reference(
        "CAVGSS",
        json!({"kind": "time_weighted_average"}),
        12.0,
        steady_state(3),
        "mg/L",
    )];
    let plan = compile(&model(values)).unwrap();
    let subject = subject_of(vec![dose(0.0), observation(30.0, "CAVGSS")]);
    let error = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("steady_state_not_reached"), "{error}");
    assert!(error.contains("model-based reference predictor"), "{error}");
}

/// The model with a second route: an extravascular dose straight into the central compartment
/// whose lag the model supplies, `LAG exp(ETA_LAG)` (`LAG = 0.5`); the intravenous route has none.
fn lagged(values: Vec<Value>) -> ExecutableModelPlan {
    let mut document = model(values);
    let scientific = &mut document["scientific_model"];
    scientific["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "LAG", "value": LAG, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"}));
    scientific["random_effects"] = json!([{"id": "IIV", "effects": ["ETA_CL", "ETA_LAG"],
                                          "covariance": [[0.09, 0.0], [0.0, 0.04]]}]);
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LAG_i", "unit": {"symbol": "h"},
            "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "LAG"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_LAG"}}]}}));
    scientific["components"][0]["dosing"]["extravascular"] = json!({"kind": "direct",
        "compartment": "central", "dose_values": {"lag": {"source": "individual", "id": "LAG_i"}}});
    compile(&document).unwrap()
}

const LAG: f64 = 0.5;

fn oral(time: f64) -> Value {
    json!({"time": time, "kind": "dose", "administration": "extravascular", "amount": 100.0})
}

fn after_lagged_dose(start: f64, end: f64) -> Value {
    json!({"kind": "anchored",
           "anchor": {"kind": "dose", "basis": "administration", "administration": "extravascular"},
           "select": "first", "start_offset": start, "end_offset": end,
           "start_side": "after", "end_side": "before"})
}

#[test]
fn a_window_cut_at_a_lagged_administration_moves_with_the_lag() {
    // An intravenous dose at 0 and an oral one at 12, given at tau = 12 + LAG: the window
    // [tau, tau + 6] after it, and the interval from the first dose to it.
    let interval = json!({"kind": "anchor_interval",
                          "anchor": {"kind": "dose", "basis": "administration"},
                          "select": "first", "start_side": "after", "end_side": "before"});
    let values = vec![
        processed(
            "AUC",
            json!({"kind": "integral"}),
            after_lagged_dose(0.0, 6.0),
            "mg.h/L",
        ),
        processed(
            "CAVG",
            json!({"kind": "time_weighted_average"}),
            after_lagged_dose(0.0, 6.0),
            "mg/L",
        ),
        processed(
            "CMAX",
            json!({"kind": "maximum"}),
            after_lagged_dose(0.0, 6.0),
            "mg/L",
        ),
        processed(
            "CEND",
            json!({"kind": "value_at_time", "time": 6.0, "event_side": "before"}),
            after_lagged_dose(0.0, 6.0),
            "mg/L",
        ),
        processed(
            "TABOVE",
            json!({"kind": "duration_above", "threshold": 5.0, "boundary": "strict"}),
            after_lagged_dose(0.0, 6.0),
            "h",
        ),
        processed(
            "CLATE",
            json!({"kind": "value_at_time", "time": 2.0, "event_side": "after"}),
            after_lagged_dose(1.0, 5.0),
            "mg/L",
        ),
        processed("AUCI", json!({"kind": "integral"}), interval, "mg.h/L"),
    ];
    let plan = lagged(values);
    let mut records = vec![dose(0.0), oral(12.0)];
    for id in ["AUC", "CAVG", "CMAX", "CEND", "TABOVE", "CLATE", "AUCI"] {
        records.push(observation(30.0, id));
    }
    let subject = subject_of(records);
    let at = |eta_lag: f64| -> Vec<f64> {
        simulate_subject(
            &plan,
            &subject,
            &[0.0, eta_lag],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .iter()
        .map(|p| p.prediction)
        .collect()
    };
    // Each value and its derivative in the lag, by closed form: the concentration is
    // `C0 exp(-K t)` from the first dose plus `C0 exp(-K (t - tau))` from tau on.
    let tau = 12.0 + LAG;
    let first = |t: f64| single(t);
    let both = |t: f64| single(t) + single(t - tau);
    let auc = single_integral(tau, tau + 6.0) + single_integral(0.0, 6.0);
    let d_auc = first(tau + 6.0) - first(tau);
    // Above 5 from tau until `t_c`, where `C0 exp(-K t_c) (1 + exp(K tau)) = 5`.
    let t_c = math::ln(C0 * (1.0 + math::exp(K * tau)) / 5.0) / K;
    let d_t_c = math::exp(K * tau) / (1.0 + math::exp(K * tau));
    let expected = [
        (auc, d_auc),
        (auc / 6.0, d_auc / 6.0),
        (both(tau), -K * first(tau)),
        (both(tau + 6.0), -K * first(tau + 6.0)),
        (t_c - tau, d_t_c - 1.0),
        (both(tau + 3.0), -K * first(tau + 3.0)),
        // The interval [0, tau): its end reads the trajectory before the oral dose.
        (single_integral(0.0, tau), first(tau)),
    ];
    let values = at(0.0);
    let rows = mantra_engine::simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let h = 1e-4;
    let (up, down) = (at(h), at(-h));
    for (k, (value, derivative)) in expected.into_iter().enumerate() {
        assert_rel(values[k], value, 1e-6);
        assert_rel(rows[k].prediction.prediction, value, 1e-6);
        // d/dETA_LAG = LAG d/dLAG at ETA_LAG = 0.
        assert_rel(rows[k].eta_derivatives[1], LAG * derivative, 1e-5);
        assert_rel((up[k] - down[k]) / (2.0 * h), LAG * derivative, 1e-5);
    }
}

#[test]
fn a_moving_edge_on_a_dose_that_moves_with_it_reads_the_window_side() {
    // Oral doses at 0 and 12, each given LAG later, and an intravenous one at 0: the 12 h window
    // after the first oral dose ends exactly where the second arrives, both moving with the lag.
    // Its integral reads the concentration just before that dose: a read after it would add the
    // dose's own jump, `C0`, to the derivative.
    let plan = lagged(vec![processed(
        "AUC",
        json!({"kind": "integral"}),
        after_lagged_dose(0.0, 12.0),
        "mg.h/L",
    )]);
    let subject = subject_of(vec![
        dose(0.0),
        oral(0.0),
        oral(12.0),
        observation(30.0, "AUC"),
    ]);
    let rows = mantra_engine::simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let auc = single_integral(LAG, 12.0 + LAG) + single_integral(0.0, 12.0);
    assert_rel(rows[0].prediction.prediction, auc, 1e-6);
    let d_auc = single(12.0 + LAG) - single(LAG);
    assert_rel(rows[0].eta_derivatives[1], LAG * d_auc, 1e-5);
}

#[test]
fn a_moving_window_edge_on_a_record_is_refused_by_name() {
    // The oral dose given at 12.5 cuts the window there, where an intravenous dose also falls.
    let plan = lagged(vec![processed(
        "AUC",
        json!({"kind": "integral"}),
        after_lagged_dose(0.0, 6.0),
        "mg.h/L",
    )]);
    let subject = subject_of(vec![
        dose(0.0),
        oral(12.0),
        dose(12.0 + LAG),
        observation(30.0, "AUC"),
    ]);
    let error = simulate_subject(
        &plan,
        &subject,
        &[0.0, 0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("source row 2"), "{error}");
    assert!(error.contains("one-sided"), "{error}");
}

#[test]
fn overlapping_rolling_windows_are_refused_by_name() {
    // A 24 h window after every dose, dosed every 12 h: which window is the most recent is
    // ambiguous.
    let plan = compile(&model(vec![processed(
        "AUC",
        json!({"kind": "integral"}),
        json!({"kind": "anchored", "anchor": {"kind": "dose", "basis": "record"},
               "select": "last", "start_offset": 0.0, "end_offset": 24.0,
               "start_side": "after", "end_side": "before"}),
        "mg.h/L",
    )]))
    .unwrap();
    let subject = subject_of(vec![dose(0.0), dose(12.0), observation(40.0, "AUC")]);
    let error = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("overlap"), "{error}");
    assert!(error.contains("[0, 24]"), "{error}");
}

#[test]
fn a_processed_value_states_its_time_in_the_events_unit() {
    use mantra_engine::unit_boundary::validate_clock_units;
    let units = |time: &str| -> mantra_data::CanonicalEventUnits {
        serde_json::from_value(json!({"time": time, "amount": "mg", "concentration": "mg/L"}))
            .unwrap()
    };
    let window = json!({"kind": "literal", "start": 0.0, "end": 24.0,
                        "start_side": "after", "end_side": "before"});
    let hours = compile(&model(vec![processed(
        "AUC",
        json!({"kind": "integral"}),
        window.clone(),
        "mg.h/L",
    )]))
    .unwrap();
    assert!(validate_clock_units(&hours, Some(&units("h"))).is_ok());
    let error = validate_clock_units(&hours, Some(&units("min")))
        .unwrap_err()
        .to_string();
    assert!(error.contains("never converted at run time"), "{error}");
    let minutes = compile(&model(vec![processed(
        "T",
        json!({"kind": "duration_below",
        "threshold": 5.0, "boundary": "strict"}),
        window,
        "min",
    )]))
    .unwrap();
    assert!(validate_clock_units(&minutes, Some(&units("h"))).is_err());
    assert!(validate_clock_units(&minutes, None)
        .unwrap_err()
        .to_string()
        .contains("declares no units"));
}

/// A subject on a declared every-12-h regimen (`regimen_cycle_time`'s series), dosed for `cycles`.
fn regimen_subject(cycles: usize, endpoint: &str) -> SubjectEvents {
    let mut records = vec![json!({"time": 0.0, "order": 0, "kind": "series_event",
                                  "series": "QD", "value": 12.0})];
    for k in 0..cycles {
        let mut dose = dose(12.0 * k as f64);
        dose["order"] = json!(1);
        records.push(dose);
    }
    records.push(observation(12.0 * cycles as f64 + 1.0, endpoint));
    let records: Vec<Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut record)| {
            record["subject"] = json!("1");
            record["source_row"] = json!(row);
            record
        })
        .collect();
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "QD", "value": {"type": "numeric", "unit": "h", "lower": 0.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

#[test]
fn a_realized_steady_state_cycle_is_certified_or_refused_by_name() {
    let window = |cycle: u32| {
        json!({"kind": "regimen_cycle", "series": "QD", "cycle": cycle,
               "steady_state": {"absolute_tolerance": 1e-9, "relative_tolerance": 1e-9,
                                "consecutive_cycles": 2},
               "start_side": "after", "end_side": "before"})
    };
    // Cycle 70 of the subject's own doses: the complete state has converged.
    let plan = compile(&model(vec![processed(
        "CAVG",
        json!({"kind": "time_weighted_average"}),
        window(70),
        "mg/L",
    )]))
    .unwrap();
    let value = predictions(&plan, &regimen_subject(75, "CAVG"))[0];
    assert_rel(value, 100.0 / (2.0 * 12.0), 1e-7);
    // Cycle 4: it has not, and the subject is refused by name.
    let early = compile(&model(vec![processed(
        "CAVG",
        json!({"kind": "time_weighted_average"}),
        window(4),
        "mg/L",
    )]))
    .unwrap();
    let error = simulate_subject(
        &early,
        &regimen_subject(6, "CAVG"),
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("steady_state_not_reached"), "{error}");
}

#[test]
fn a_count_drives_a_simulation_but_refuses_a_derivative_by_name() {
    let values = vec![processed(
        "CROSSINGS",
        json!({"kind": "crossing_count", "threshold": 5.0, "direction": "falling"}),
        json!({"kind": "literal", "start": 0.0, "end": 36.0,
               "start_side": "after", "end_side": "before"}),
        "1",
    )];
    let plan = compile(&model(values)).unwrap();
    let subject = subject_of(vec![
        dose(0.0),
        dose(12.0),
        dose(24.0),
        observation(40.0, "CROSSINGS"),
    ]);
    // Each dose interval falls through 5 once.
    assert_eq!(predictions(&plan, &subject)[0], 3.0);
    let error = mantra_engine::simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no derivative a fit could use"), "{error}");
    assert!(error.contains("piecewise constant"), "{error}");
}

#[test]
fn a_window_edge_without_its_side_is_refused() {
    let mut value = processed(
        "AUC",
        json!({"kind": "integral"}),
        json!({"kind": "literal", "start": 0.0, "end": 24.0, "start_side": "after"}),
        "mg.h/L",
    );
    value["window"].as_object_mut().unwrap().remove("end_side");
    let error = compile(&model(vec![value])).unwrap_err().to_string();
    assert!(error.contains("end_side"), "{error}");
}

#[test]
fn the_most_recent_interval_is_re_cut_at_every_dose_and_held_until_the_next() {
    let interval = json!({"kind": "anchor_interval", "anchor": {"kind": "dose", "basis": "record"},
                          "select": "last", "start_side": "after", "end_side": "before"});
    let values = vec![
        processed(
            "AUCLAST",
            json!({"kind": "integral"}),
            interval.clone(),
            "mg.h/L",
        ),
        processed(
            "TROUGHLAST",
            json!({"kind": "value_at_time", "time": 12.0, "event_side": "before"}),
            interval,
            "mg/L",
        ),
    ];
    let plan = compile(&model(values)).unwrap();
    let mut records = vec![dose(0.0), dose(12.0), dose(24.0), dose(36.0)];
    for t in [6.0, 18.0, 30.0] {
        records.push(observation(t, "AUCLAST"));
        records.push(observation(t, "TROUGHLAST"));
    }
    let subject = subject_of(records);
    let got = predictions(&plan, &subject);
    let first = single_integral(0.0, 12.0);
    let expected = [
        // Before the first interval closes: the output's declared value.
        -1.0,
        -1.0,
        // The first interval [0, 12).
        first,
        single(12.0),
        // The second [12, 24): its own change of the quadrature, never the running total.
        single_integral(12.0, 24.0) + first,
        single(24.0) + single(12.0),
    ];
    for (value, want) in got.iter().zip(expected) {
        assert_rel(*value, want, 1e-6);
    }
    // The second interval's AUC carries its own derivative.
    let rows = mantra_engine::simulate_subject_with_sensitivities(
        &plan,
        &subject,
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let h = 1e-4;
    let at = |eta: f64| {
        simulate_subject(&plan, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap()[4]
            .prediction
    };
    assert_rel(
        rows[4].eta_derivatives[0],
        (at(h) - at(-h)) / (2.0 * h),
        1e-5,
    );
}
