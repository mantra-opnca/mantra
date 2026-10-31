//! Issue #303, Stage 6: a likelihood's expectation over `Y` may read the record's time and clocks.
//!
//! A `custom` likelihood whose declared `fisher_weight` reads the event time or an anchored clock
//! has a weight only at a record. The expected information must weight each record at its own
//! time and clock; the plausible wrong implementation (the one this test was written against)
//! dropped the record's clocks and replaced the weight it then could not evaluate by one. Expected
//! values are closed forms derived here, never through a MANTRA kernel.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::expected_fim_eta_zero;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const K: f64 = 0.2;
const SIG: f64 = 0.5;
const TS: f64 = 0.1;
const DOSES: [f64; 2] = [0.0, 6.0];
const SAMPLES: [f64; 4] = [1.0, 3.0, 7.0, 9.0];

fn h() -> Value {
    json!({"symbol": "h"})
}

fn since_last_dose() -> Value {
    json!({"op": "time_since", "anchor": {"kind": "dose", "basis": "record"},
           "select": "last", "side": "after", "unit": h()})
}

/// `SIG * exp(TS * clock)`, the record's residual SD.
fn sd(clock: &Value) -> Value {
    json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "SIG"},
        {"op": "exp", "arg": {"op": "multiply", "args": [{"op": "fixed", "id": "TS"}, clock]}}
    ]})
}

/// One-compartment `dA/dt = -K A`, the amount observed, a normal likelihood with SD `sd(clock)`
/// and the declared Fisher weight `1 / sd(clock)^2` (`None`: no weight declared).
fn plan(weight_clock: Option<&Value>) -> ExecutableModelPlan {
    let clock = weight_clock
        .cloned()
        .unwrap_or(json!({"op": "time", "unit": h()}));
    let z = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
        "denominator": sd(&clock)});
    let mut likelihood = json!({
        "kind": "custom",
        "parameters": ["SIG", "TS"],
        "observed_nll": {"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z, z]},
            {"op": "log", "arg": sd(&clock)}
        ]}
    });
    if let Some(clock) = weight_clock {
        let s = sd(clock);
        likelihood["fisher_weight"] = json!({"op": "divide",
            "numerator": {"op": "constant", "value": 1.0},
            "denominator": {"op": "multiply", "args": [s, s]}});
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "clock-weights",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": SIG, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"},
                {"id": "TS", "value": TS, "unit": {"symbol": "1/h"}, "domain": "real", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"}, "expression":
                {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "A"}},
                "state_units": {"A": {"symbol": "mg"}}}],
            "endpoints": [{"id": "DV", "component": "PK",
                "prediction": {"compartment": {"id": "A"}}, "likelihood": likelihood}]
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal", "clock.event_time"],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for &time in &DOSES {
        records.push(
            json!({"time": time, "order": 0, "kind": "dose", "administration": "iv",
                            "amount": 100.0, "subject": "1"}),
        );
    }
    for &time in &SAMPLES {
        records.push(
            json!({"time": time, "order": 1, "kind": "observation", "endpoint": "DV",
                            "value": 10.0, "subject": "1"}),
        );
    }
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

/// `d A(t) / d ln K` for the superposed boluses, by hand.
fn amount_log_k_derivative(t: f64) -> f64 {
    DOSES
        .iter()
        .filter(|&&dose| dose <= t)
        .map(|&dose| -K * (t - dose) * 100.0 * math::exp(-K * (t - dose)))
        .sum()
}

fn information(plan: &ExecutableModelPlan) -> f64 {
    let matrix =
        expected_fim_eta_zero(plan, &population(), 1e-6, GenericOdeSolverPolicy::default())
            .unwrap();
    let index = matrix.parameters.iter().position(|p| p == "log_K").unwrap();
    matrix.values[index][index]
}

fn expected(clock_at: impl Fn(f64) -> f64) -> f64 {
    SAMPLES
        .iter()
        .map(|&t| {
            let sd = SIG * math::exp(TS * clock_at(t));
            amount_log_k_derivative(t).powi(2) / (sd * sd)
        })
        .sum()
}

fn assert_relative(actual: f64, expected: f64) {
    assert!(
        ((actual - expected) / expected).abs() < 1e-6,
        "{actual} against {expected}"
    );
}

#[test]
fn a_fisher_weight_reading_time_weights_each_record_at_its_own_time() {
    let plan = plan(Some(&json!({"op": "time", "unit": h()})));
    assert_relative(information(&plan), expected(|t| t));
}

#[test]
fn a_fisher_weight_reading_a_clock_weights_each_record_at_its_own_clock() {
    let plan = plan(Some(&since_last_dose()));
    let since = |t: f64| {
        t - DOSES
            .iter()
            .copied()
            .filter(|&d| d <= t)
            .fold(0.0, f64::max)
    };
    let actual = information(&plan);
    assert_relative(actual, expected(since));
    // The literal-time weight differs at every record after the second dose, and the unit weight
    // everywhere, so a clock read as the event time, or a weight replaced by one, fails above.
    assert!((actual - expected(|t| t)).abs() > 1e-3 * actual);
    let unit: f64 = SAMPLES
        .iter()
        .map(|&t| amount_log_k_derivative(t).powi(2))
        .sum();
    assert!((actual - unit).abs() > 1e-3 * actual);
}

#[test]
fn a_clock_reading_weight_has_no_value_at_a_bare_prediction() {
    let plan = plan(Some(&since_last_dose()));
    let residual = plan.endpoint_residual(0);
    assert!(residual.expectation_reads_clocks());
    // Never the unit stand-in it used to be.
    assert!(residual.fisher_weight(5.0, None).is_nan());
    assert!(residual.variance(5.0, None).is_nan());
    let refusal = residual
        .require_expectation_without_clocks("a test consumer")
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("a test consumer") && refusal.contains("issue #303"),
        "{refusal}"
    );
    assert!(!plan_without_weight_reads_clocks());
}

fn plan_without_weight_reads_clocks() -> bool {
    plan(None).endpoint_residual(0).expectation_reads_clocks()
}
