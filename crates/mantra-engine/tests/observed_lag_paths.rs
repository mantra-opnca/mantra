//! Issue #82, stage 6a: every execution path that produces predictions attaches the observed lag.
//!
//! The lag is attached at the end of each kernel and derivative pass, not once at a single entry,
//! so a path that forgets it would score every record on the initial branch without any error.
//! These tests drive every kernel and every derivative order through a likelihood that reads the
//! lag and fail a path that returns predictions without it. The occasion-aware paths are checked
//! by value and against finite differences of their own joint objective.

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SubjectEvents,
};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_joint_gradient_hessian, simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::{
    simulate_subject, simulate_subject_with_directional_sensitivities,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
    Prediction,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn c(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn leaf(op: &str) -> Value {
    json!({"op": op})
}
fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn mul(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

/// A Gaussian around `prediction + PHI * lag`, `PHI * lag` only when the record has a lag, with the
/// matching left-censored tail; `PHI` is a real and `SIG` a positive residual parameter.
fn lag_likelihood() -> Value {
    let mean = json!({"op": "select", "cmp": "eq", "lhs": leaf("has_lag"), "rhs": c(1.0),
        "then": {"op": "add", "args": [leaf("prediction"), mul(vec![fixed("PHI"), leaf("lag")])]},
        "otherwise": leaf("prediction")});
    let z = |x: Value| {
        json!({"op": "divide",
        "numerator": {"op": "subtract", "left": x, "right": mean.clone()},
        "denominator": fixed("SIG")})
    };
    json!({"kind": "custom", "parameters": ["PHI", "SIG"],
        "observed_nll": {"op": "add", "args": [
            c(0.918_938_533_204_672_7), {"op": "log", "arg": fixed("SIG")},
            mul(vec![c(0.5), z(leaf("observation")), z(leaf("observation"))])]},
        "censored_nll": {"op": "negate", "arg": {"op": "log_ndtr", "arg": z(leaf("lloq"))}}})
}

fn with_lag_likelihood(mut document: Value) -> Value {
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.push(json!({"id": "PHI", "value": 0.5, "unit": {"symbol": "1"},
                           "domain": "real", "role": "residual"}));
    parameters.push(json!({"id": "SIG", "value": 0.7, "unit": {"symbol": "1"},
                           "domain": "positive", "role": "residual"}));
    science["endpoints"][0]["likelihood"] = lag_likelihood();
    document
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn is_unsupported(error: &mantra_types::MantraError) -> bool {
    error.to_string().to_lowercase().contains("unsupported")
        || error.to_string().to_lowercase().contains("not supported")
        || error.to_string().to_lowercase().contains("not available")
}

/// Observation, observation, missing, observation, censored, observation, excluded, observation.
const PATTERN: [&str; 8] = [
    "observation",
    "observation",
    "missing_observation",
    "observation",
    "censored_observation",
    "observation",
    "excluded_observation",
    "observation",
];

/// The first subject of an events fixture with its observation-class records rewritten to cycle
/// through every record state (times and doses untouched).
fn mixed_state_subject(events: &[u8]) -> SubjectEvents {
    let mut document: Value = serde_json::from_slice(events).unwrap();
    let records = document["records"].as_array().unwrap().clone();
    let subject = records[0]["subject"].clone();
    let is_observation = |r: &Value| {
        matches!(
            r["kind"].as_str().unwrap(),
            "observation" | "censored_observation" | "missing_observation" | "excluded_observation"
        )
    };
    let mut kept: Vec<Value> = Vec::new();
    let mut observations = Vec::new();
    for record in records.into_iter().filter(|r| r["subject"] == subject) {
        if is_observation(&record) {
            observations.push(record);
        } else {
            kept.push(record);
        }
    }
    observations.sort_by(|a, b| {
        a["time"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["time"].as_f64().unwrap())
    });
    for (i, base) in observations.into_iter().enumerate() {
        let mut record = json!({"subject": base["subject"], "time": base["time"],
                                "order": base["order"], "source_row": base["source_row"]});
        let kind = PATTERN[i % PATTERN.len()];
        record["kind"] = json!(kind);
        match kind {
            "observation" => record["value"] = json!(base["value"].as_f64().unwrap_or(1.0)),
            "censored_observation" => record["lloq"] = json!(1e-3),
            "excluded_observation" => {
                record["value"] = json!(1.0);
                record["reason"] = json!("outlier");
            }
            _ => {}
        }
        kept.push(record);
    }
    document["records"] = json!(kept);
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

/// The lag each observation-class row must carry: the previous record must be an observation.
fn expected_lags(subject: &SubjectEvents) -> Vec<(usize, Option<(f64, f64)>)> {
    let mut records: Vec<&EventRecord> = subject
        .events
        .iter()
        .filter(|r| {
            matches!(
                r.event,
                EventKind::Observation { .. }
                    | EventKind::CensoredObservation { .. }
                    | EventKind::AggregateObservation { .. }
                    | EventKind::MissingObservation
                    | EventKind::ExcludedObservation { .. }
            )
        })
        .collect();
    records.sort_by(|a, b| mantra_data::execution_order(a, b));
    let mut previous: Option<(f64, f64)> = None;
    let mut out = Vec::new();
    for record in records {
        out.push((
            record.source_row,
            previous.map(|(v, t)| (v, record.time - t)),
        ));
        previous = match record.event {
            EventKind::Observation { value } => Some((value, record.time)),
            _ => None,
        };
    }
    out
}

fn assert_lags(path: &str, predictions: &[&Prediction], subject: &SubjectEvents) {
    let expected = expected_lags(subject);
    assert_eq!(predictions.len(), expected.len(), "{path}: record count");
    assert!(
        expected.iter().filter(|(_, lag)| lag.is_some()).count() >= 2,
        "the fixture must exercise lagged records"
    );
    for (prediction, (row, want)) in predictions.iter().zip(&expected) {
        assert_eq!(prediction.source_row, *row, "{path}: record order");
        let got = prediction.lag.map(|lag| (lag.value, lag.dt));
        assert_eq!(got, *want, "{path}: lag of source row {row}");
    }
}

struct Fixture {
    name: &'static str,
    model: &'static [u8],
    events: &'static [u8],
}

macro_rules! fixture {
    ($name:literal, $model:literal, $events:literal) => {
        Fixture {
            name: $name,
            model: include_bytes!(concat!("../../../fixtures/", $model)),
            events: include_bytes!(concat!("../../../fixtures/", $events)),
        }
    };
}

fn fixtures() -> Vec<Fixture> {
    vec![
        fixture!(
            "one_compartment",
            "one_compartment_oral.model.json",
            "one_compartment_oral.events.json"
        ),
        fixture!(
            "mammillary",
            "mammillary_two_compartment.model.json",
            "mammillary_two_compartment.events.json"
        ),
        fixture!(
            "michaelis_menten",
            "one_compartment_michaelis_menten_multi_dose.model.json",
            "one_compartment_michaelis_menten_multi_dose.events.json"
        ),
        fixture!(
            "zero_order",
            "one_compartment_zero_order_elimination_multi_dose.model.json",
            "one_compartment_zero_order_elimination_multi_dose.events.json"
        ),
        fixture!(
            "matrix_exponential",
            "two_compartment_matrix_exponential.model.json",
            "two_compartment_matrix_exponential.events.json"
        ),
        fixture!(
            "generic_ode",
            "two_compartment_iv_bolus.model.json",
            "two_compartment_iv_bolus.events.json"
        ),
        fixture!(
            "iov_lumped",
            "one_compartment_oral_iov_lumped.model.json",
            "one_compartment_oral_iov_lumped.events.json"
        ),
    ]
}

#[test]
fn every_kernel_and_derivative_order_attaches_the_lag() {
    for fixture in fixtures() {
        let document: Value = serde_json::from_slice(fixture.model).unwrap();
        let plan = compile(&with_lag_likelihood(document));
        let subject = mixed_state_subject(fixture.events);
        let eta = vec![0.05; plan.eta_dimension()];
        let mut checked = 0;

        let value = simulate_subject(&plan, &subject, &eta, solver()).unwrap();
        assert_lags(
            &format!("{} value", fixture.name),
            &value.iter().collect::<Vec<_>>(),
            &subject,
        );
        checked += 1;

        let directions = vec![vec![1.0; plan.fixed_parameter_ids.len() + eta.len()]];
        let paths: Vec<(&str, Result<Vec<Prediction>, mantra_types::MantraError>)> = vec![
            (
                "first order",
                simulate_subject_with_sensitivities(&plan, &subject, &eta, solver())
                    .map(|v| v.into_iter().map(|s| s.prediction).collect()),
            ),
            (
                "second order",
                simulate_subject_with_second_order_sensitivities(&plan, &subject, &eta, solver())
                    .map(|v| v.into_iter().map(|s| s.prediction).collect()),
            ),
            (
                "joint second order",
                simulate_subject_with_joint_second_order_sensitivities(
                    &plan,
                    &subject,
                    &eta,
                    solver(),
                )
                .map(|v| v.into_iter().map(|s| s.prediction).collect()),
            ),
            (
                "joint higher order",
                simulate_subject_with_joint_higher_order_sensitivities(
                    &plan,
                    &subject,
                    &eta,
                    GradingPolicy::Dense,
                    solver(),
                )
                .map(|v| v.into_iter().map(|s| s.prediction).collect()),
            ),
            (
                "directional",
                simulate_subject_with_directional_sensitivities(
                    &plan,
                    &subject,
                    &eta,
                    &directions,
                    solver(),
                )
                .map(|v| v.into_iter().map(|s| s.prediction).collect()),
            ),
        ];
        for (path, result) in paths {
            match result {
                Ok(predictions) => {
                    assert_lags(
                        &format!("{} {path}", fixture.name),
                        &predictions.iter().collect::<Vec<_>>(),
                        &subject,
                    );
                    checked += 1;
                }
                Err(error) => assert!(
                    is_unsupported(&error),
                    "{} {path} failed for a reason other than being unsupported: {error}",
                    fixture.name
                ),
            }
        }
        assert!(checked >= 3, "{}: only {checked} paths ran", fixture.name);
    }
}

// ---------------------------------------------------------------------------------------------
// Occasion-aware paths
// ---------------------------------------------------------------------------------------------

/// The unit a fixture parameter must carry for its individual parameter's declared unit to check
/// dimensionally (issue #71); everything else in these fixtures is a plain number.
fn param_unit(id: &str) -> &'static str {
    match id {
        "CL" => "L/h",
        "V" => "L",
        "K12" => "1/h",
        _ => "1",
    }
}

fn param(id: &str, value: f64, role: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": param_unit(id)}, "domain": domain, "role": role})
}

fn random_effects() -> Value {
    json!([
        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
        {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
         "level": {"occasion": {
             "trigger": {"kind": "dose"},
             "sharing": {"mode": "independent"},
             "before_first_boundary": "own_occasion"}}}
    ])
}

fn occasion_document(generic_ode: bool) -> Value {
    let clearance = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_CL"},
            {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
    let (component, endpoint_prediction) = if generic_ode {
        (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
        )
    } else {
        (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
        )
    };
    with_lag_likelihood(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "lag-occasion",
            "parameters": [
                param("CL", 4.0, "structural", "positive"),
                param("V", 20.0, "structural", "positive"),
                param("PHI", 0.5, "residual", "real"),
                param("SIG", 0.7, "residual", "positive")
            ],
            "random_effects": random_effects(),
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": endpoint_prediction,
                           "likelihood": lag_likelihood()}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

/// Two dosing occasions; the chain runs straight through the switch, so the first record of the
/// second occasion is lagged to the last record of the first.
fn occasion_subject(scale: f64) -> SubjectEvents {
    let observed = |row, time, value: f64| {
        record(
            row,
            time,
            EventKind::Observation {
                value: value * scale,
            },
        )
    };
    compile_events(&[
        dose(0, 0.0),
        observed(1, 1.0, 4.4),
        observed(2, 2.0, 3.6),
        record(3, 3.0, EventKind::MissingObservation),
        observed(4, 4.0, 2.7),
        dose(5, 6.0),
        observed(6, 7.0, 3.4),
        observed(7, 8.0, 2.6),
        record(8, 9.0, EventKind::left_censored(1.5 * scale)),
        observed(9, 10.0, 2.0),
        observed(10, 11.0, 1.8),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

fn schedule(model: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(
        model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap()
}

const LATENT: [f64; 3] = [0.15, -0.2, 0.3];

#[test]
fn occasion_aware_paths_attach_the_lag_across_an_occasion_switch() {
    for generic_ode in [false, true] {
        let plan = compile(&occasion_document(generic_ode));
        let scale = if generic_ode { 20.0 } else { 1.0 };
        let subject = occasion_subject(scale);
        let schedule = schedule(&plan, &subject);
        let name = if generic_ode {
            "generic_ode"
        } else {
            "analytical"
        };
        let value =
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &LATENT, solver()).unwrap();
        assert_lags(
            &format!("{name} occasion value"),
            &value.iter().collect::<Vec<_>>(),
            &subject,
        );
        // The first record after the second dose is lagged across the occasion switch.
        let across = value.iter().find(|p| p.source_row == 6).unwrap();
        assert_eq!(
            across.lag.map(|lag| lag.value),
            Some(2.7 * scale),
            "{name}: the chain crosses the switch"
        );
        let second = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &subject,
            &schedule,
            &LATENT,
            solver(),
        )
        .unwrap();
        assert_lags(
            &format!("{name} occasion second order"),
            &second.iter().map(|s| &s.prediction).collect::<Vec<_>>(),
            &subject,
        );
        let joint = simulate_subject_occasion_aware_with_joint_sensitivities(
            &plan,
            &subject,
            &schedule,
            &LATENT,
            solver(),
        )
        .unwrap();
        assert_lags(
            &format!("{name} occasion joint"),
            &joint.iter().map(|s| &s.prediction).collect::<Vec<_>>(),
            &subject,
        );
    }
}

#[test]
fn the_occasion_joint_hessian_and_third_order_contraction_match_finite_differences() {
    // The joint objective's second-order pass and the analytical directional third-order pass each
    // build their own predictions; a pass that lost the lag would disagree with finite differences
    // of the value objective it is supposed to differentiate.
    let plan = compile(&occasion_document(false));
    let subject = occasion_subject(1.0);
    let schedule = schedule(&plan, &subject);
    let joint = |plan: &ExecutableModelPlan, latent: &[f64]| {
        conditional_nll_occasion_aware_joint_gradient_hessian(
            plan,
            &subject,
            &schedule,
            latent,
            solver(),
        )
        .unwrap()
    };
    let p = plan.fixed_parameter_ids.len();
    let (_, gradient, hessian) = joint(&plan, &LATENT);
    let h = 1e-5;
    for k in 0..LATENT.len() {
        let value_at = |t: f64| {
            let mut latent = LATENT;
            latent[k] += t;
            joint(&plan, &latent).0
        };
        let fd = (value_at(h) - value_at(-h)) / (2.0 * h);
        let index = p + 2 + k;
        assert!(
            (gradient[index] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
            "latent {k}: {} vs {fd}",
            gradient[index]
        );
    }
    let fixed_residual_direction = [0.4, -0.3, 0.7, -0.5];
    let latent_direction = [0.2, -0.1, 0.35];
    let contraction = conditional_nll_occasion_aware_directional_third_order_contraction(
        &plan,
        &subject,
        &schedule,
        &LATENT,
        &fixed_residual_direction,
        &latent_direction,
    )
    .unwrap();
    let fixed0 = plan.fixed_log_coordinates();
    let residual0 = plan.residual_log_coordinates();
    let hessian_at = |t: f64| {
        let mut fixed = fixed0.clone();
        for k in 0..p {
            fixed[k] += t * fixed_residual_direction[k];
        }
        let mut residual = residual0.clone();
        for a in 0..2 {
            residual[a] += t * fixed_residual_direction[p + a];
        }
        let moved = plan
            .with_fixed_log_coordinates(&fixed)
            .unwrap()
            .with_residual_log_coordinates(&residual)
            .unwrap();
        let mut latent = LATENT;
        for k in 0..3 {
            latent[k] += t * latent_direction[k];
        }
        joint(&moved, &latent).2
    };
    let step = 1e-4;
    let (plus, minus) = (hessian_at(step), hessian_at(-step));
    for k in 0..3 {
        for l in 0..3 {
            let fd = (plus[p + 2 + k][p + 2 + l] - minus[p + 2 + k][p + 2 + l]) / (2.0 * step);
            assert!(
                (contraction[k][l] - fd).abs() <= 1e-5 * (1.0 + fd.abs()),
                "contraction[{k}][{l}] = {} vs finite difference {fd}",
                contraction[k][l]
            );
        }
    }
    assert!(hessian.iter().flatten().all(|v| v.is_finite()));
    let _ = SemanticId("unused".into());
}
