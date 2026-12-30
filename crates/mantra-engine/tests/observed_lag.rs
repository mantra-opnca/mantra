//! Issue #82, stage 6a: the previous observed value of a record's subject and endpoint (`lag`,
//! `has_lag`, `dt` likelihood leaves).
//!
//! Each test targets a plausible wrong implementation: taking the lag from the adjacent row instead
//! of the same endpoint, skipping over a missing/excluded/censored record, splitting the chain of a
//! single-endpoint model on `endpoint: null` versus its own id, deriving the lag per adjoint chunk
//! (so it is lost across a reset), reading an absent lag as zero, or letting a lag leaf change a
//! model that does not read one.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::observed_lag::observed_lags;
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_directional_derivative,
    conditional_nll_gradient, conditional_nll_gradient_hessian, observation_nll, simulate_subject,
    Prediction, PredictionRecordState,
};
use mantra_model::{
    evaluate_likelihood_expression_with_lag, load_model_package, CensoringLimits,
    ExecutableModelPlan, Expression, GenericOdeSolverPolicy,
};
use mantra_reference::likelihood::{reference_normal_cdf, reference_record_nll_with_lag};
use mantra_types::math;
use mantra_types::{ObservedLag, SemanticId, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The integrator, also for a `generic_ode` compilation proves affine in its state: the tests that
/// call it exercise the integrator's own primitives (the checkpointed adjoint, the directional
/// solves, its batching and tolerances), which the matrix-exponential backend refuses by name
/// (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

const PHI: f64 = 0.6;
const SIG: f64 = 0.8;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

// ---------------------------------------------------------------------------------------------
// Expression JSON helpers and the AR(1)-style Gaussian likelihood under test
// ---------------------------------------------------------------------------------------------

fn c(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn leaf(op: &str) -> Value {
    json!({"op": op})
}
fn add(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}
fn mul(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}
fn sub(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}
fn div(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}
fn pow2(base: Value) -> Value {
    mul(vec![base.clone(), base])
}
fn select_eq(lhs: Value, rhs: Value, then: Value, otherwise: Value) -> Value {
    json!({"op": "select", "cmp": "eq", "lhs": lhs, "rhs": rhs, "then": then, "otherwise": otherwise})
}

/// `mean = prediction + PHI * lag` when the record has a lag, else `prediction`.
fn mean(guarded: bool) -> Value {
    let with_lag = add(vec![
        leaf("prediction"),
        mul(vec![fixed("PHI"), leaf("lag")]),
    ]);
    if guarded {
        select_eq(leaf("has_lag"), c(1.0), with_lag, leaf("prediction"))
    } else {
        with_lag
    }
}

fn observed_nll(guarded: bool) -> Value {
    add(vec![
        c(HALF_LN_2PI),
        json!({"op": "log", "arg": fixed("SIG")}),
        div(
            pow2(sub(leaf("observation"), mean(guarded))),
            mul(vec![c(2.0), pow2(fixed("SIG"))]),
        ),
    ])
}

fn censored_nll(guarded: bool) -> Value {
    json!({"op": "negate", "arg": {"op": "log_ndtr", "arg": div(
        sub(leaf("lloq"), mean(guarded)), fixed("SIG"))}})
}

fn lag_likelihood(guarded: bool) -> Value {
    json!({"kind": "custom", "parameters": ["PHI", "SIG"],
           "observed_nll": observed_nll(guarded), "censored_nll": censored_nll(guarded)})
}

#[derive(Clone, Copy)]
enum Kernel {
    Analytic,
    GenericOde,
}

fn residual_parameters() -> Vec<Value> {
    vec![
        json!({"id": "PHI", "value": PHI, "unit": {"symbol": "1"}, "domain": "real",
               "role": "residual"}),
        json!({"id": "SIG", "value": SIG, "unit": {"symbol": "1"}, "domain": "positive",
               "role": "residual"}),
    ]
}

fn document(kernel: Kernel, likelihood: Value, residuals: Vec<Value>) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend(residuals);
    science["endpoints"][0]["likelihood"] = likelihood;
    if let Kernel::GenericOde = kernel {
        science["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "Ka");
        let individual = science["individual_parameters"].as_array_mut().unwrap();
        individual.retain(|p| p["id"] != "Ka_i");
        individual.push(json!({
            "id": "K_i", "unit": {"symbol": "1/h"},
            "expression": {"op": "divide",
                           "numerator": {"op": "individual", "id": "CL_i"},
                           "denominator": {"op": "individual", "id": "V_i"}}
        }));
        let group = &mut science["random_effects"][0];
        group["effects"].as_array_mut().unwrap().pop();
        group["covariance"].as_array_mut().unwrap().pop();
        for row in group["covariance"].as_array_mut().unwrap() {
            row.as_array_mut().unwrap().pop();
        }
        science["components"] = json!([{
            "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
            "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
            "dosing": {"mode": "direct", "dose_compartment": "Central"}
        }]);
        science["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    }
    document
}

fn try_compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn compile(document: &Value) -> ExecutableModelPlan {
    try_compile(document).unwrap()
}

fn lag_plan(kernel: Kernel, phi: f64) -> ExecutableModelPlan {
    let mut residuals = residual_parameters();
    residuals[0]["value"] = json!(phi);
    compile(&document(kernel, lag_likelihood(true), residuals))
}

// ---------------------------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------------------------

fn record(
    row: usize,
    time: f64,
    order: Option<i32>,
    endpoint: Option<&str>,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order,
        source_row: row,
        event,
    }
}

fn dose(kernel: Kernel) -> EventRecord {
    let administration = match kernel {
        Kernel::Analytic => DoseAdministration::Extravascular,
        Kernel::GenericOde => DoseAdministration::Iv,
    };
    record(
        0,
        0.0,
        Some(0),
        None,
        EventKind::Dose {
            administration,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn obs(row: usize, time: f64, value: f64) -> EventRecord {
    record(row, time, None, None, EventKind::Observation { value })
}
fn missing(row: usize, time: f64) -> EventRecord {
    record(row, time, None, None, EventKind::MissingObservation)
}
fn censored(row: usize, time: f64, lloq: f64) -> EventRecord {
    record(
        row,
        time,
        None,
        None,
        EventKind::CensoredObservation {
            direction: mantra_types::CensoringDirection::Left,
            lloq: Some(lloq),
            uloq: None,
        },
    )
}
fn excluded(row: usize, time: f64, value: f64) -> EventRecord {
    record(
        row,
        time,
        None,
        None,
        EventKind::ExcludedObservation {
            value: Some(value),
            reason: "outlier".into(),
        },
    )
}

/// Observation, missing, observation, censored, observation, excluded, observation, observation.
/// The `generic_ode` kernel predicts an amount, so its values are scaled to the prediction.
fn mixed_state_records(kernel: Kernel, lloq: f64) -> Vec<EventRecord> {
    let scale = match kernel {
        Kernel::Analytic => 1.0,
        Kernel::GenericOde => 20.0,
    };
    vec![
        dose(kernel),
        obs(1, 1.0, 1.5 * scale),
        obs(2, 2.0, 2.4 * scale),
        missing(3, 3.0),
        obs(4, 4.0, 2.0 * scale),
        censored(5, 5.0, lloq),
        obs(6, 6.0, 1.4 * scale),
        excluded(7, 7.0, 9.0),
        obs(8, 8.0, 0.9 * scale),
        obs(9, 9.5, 0.7 * scale),
    ]
}

/// The records with the censoring limit set just above the prediction at the censored row, so the
/// lower-tail probability is neither 0 nor 1 and the censored contribution is informative.
fn mixed_state_records_for(
    plan: &ExecutableModelPlan,
    kernel: Kernel,
    eta: &[f64],
) -> Vec<EventRecord> {
    let probe = subject_of(&mixed_state_records(kernel, 1.0));
    let prediction = simulate_subject(plan, &probe, eta, solver())
        .unwrap()
        .into_iter()
        .find(|p| p.source_row == 5)
        .unwrap()
        .prediction;
    mixed_state_records(kernel, prediction + 0.3)
}

fn subject_of(records: &[EventRecord]) -> SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

/// The expected lag of each observation-class row, derived here by a plain walk over the records
/// in source order: the previous record must be an observation, else there is no lag.
fn expected_lags(records: &[EventRecord]) -> BTreeMap<usize, Option<(f64, f64)>> {
    let mut previous: Option<(f64, f64)> = None;
    let mut lags = BTreeMap::new();
    for record in records {
        match record.event {
            EventKind::Observation { value } => {
                lags.insert(
                    record.source_row,
                    previous.map(|(v, t)| (v, record.time - t)),
                );
                previous = Some((value, record.time));
            }
            EventKind::CensoredObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                lags.insert(
                    record.source_row,
                    previous.map(|(v, t)| (v, record.time - t)),
                );
                previous = None;
            }
            _ => {}
        }
    }
    lags
}

fn assert_lags_match(predictions: &[Prediction], records: &[EventRecord]) {
    let expected = expected_lags(records);
    for prediction in predictions {
        let want = expected[&prediction.source_row];
        let got = prediction.lag.map(|lag| (lag.value, lag.dt));
        assert_eq!(got, want, "lag of source row {}", prediction.source_row);
    }
}

// ---------------------------------------------------------------------------------------------
// Derivation
// ---------------------------------------------------------------------------------------------

#[test]
fn only_an_immediately_preceding_observation_gives_a_lag() {
    // Fails an implementation that skips a missing / censored / excluded record and lags the
    // record after it to the last real value, and one that lags a non-observation record wrongly.
    let plan = lag_plan(Kernel::Analytic, PHI);
    let records = mixed_state_records(Kernel::Analytic, 0.5);
    let subject = subject_of(&records);
    let lags = observed_lags(&plan, &subject).unwrap();
    let key = |row: usize| (row, 0usize);
    assert!(!lags.contains_key(&key(1)), "the first record has no lag");
    assert_eq!(
        lags[&key(2)],
        ObservedLag {
            value: 1.5,
            dt: 1.0
        }
    );
    assert!(
        !lags.contains_key(&key(4)),
        "the record after a missing one restarts the chain"
    );
    assert_eq!(
        lags[&key(5)],
        ObservedLag {
            value: 2.0,
            dt: 1.0
        },
        "a censored record is lagged"
    );
    assert!(
        !lags.contains_key(&key(6)),
        "the record after a censored one restarts the chain"
    );
    assert_eq!(
        lags[&key(7)],
        ObservedLag {
            value: 1.4,
            dt: 1.0
        }
    );
    assert!(
        !lags.contains_key(&key(8)),
        "the record after an excluded one restarts the chain"
    );
    assert_eq!(
        lags[&key(9)],
        ObservedLag {
            value: 0.9,
            dt: 1.5
        },
        "dt is the time gap"
    );
}

fn two_endpoint_plan() -> ExecutableModelPlan {
    let mut document = document(
        Kernel::Analytic,
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_A"}),
        vec![
            json!({"id": "SIGMA_A", "value": 0.5, "unit": {"symbol": "1"},
                    "domain": "nonnegative", "role": "residual"}),
            json!({"id": "SIGMA_B", "value": 0.5, "unit": {"symbol": "1"},
                    "domain": "nonnegative", "role": "residual"}),
        ],
    );
    let science = &mut document["scientific_model"];
    science["endpoints"] = json!([
        {"id": "A", "component": "PK", "prediction": "central_concentration",
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_A"}},
        {"id": "B", "component": "PK", "prediction": "central_concentration",
         "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_B"}}
    ]);
    compile(&document)
}

#[test]
fn each_endpoint_keeps_its_own_chain() {
    // Fails a lag taken from the adjacent row: A's second record must be lagged to A's first, not
    // to the B record between them.
    let plan = two_endpoint_plan();
    let records = vec![
        dose(Kernel::Analytic),
        record(
            1,
            1.0,
            None,
            Some("A"),
            EventKind::Observation { value: 1.0 },
        ),
        record(
            2,
            1.5,
            None,
            Some("B"),
            EventKind::Observation { value: 7.0 },
        ),
        record(
            3,
            2.0,
            None,
            Some("A"),
            EventKind::Observation { value: 2.0 },
        ),
        record(
            4,
            3.0,
            None,
            Some("B"),
            EventKind::Observation { value: 8.0 },
        ),
        record(5, 4.0, None, Some("A"), EventKind::MissingObservation),
        record(
            6,
            5.0,
            None,
            Some("B"),
            EventKind::Observation { value: 9.0 },
        ),
    ];
    let lags = observed_lags(&plan, &subject_of(&records)).unwrap();
    assert!(!lags.contains_key(&(1, 0)) && !lags.contains_key(&(2, 1)));
    assert_eq!(
        lags[&(3, 0)],
        ObservedLag {
            value: 1.0,
            dt: 1.0
        }
    );
    assert_eq!(
        lags[&(4, 1)],
        ObservedLag {
            value: 7.0,
            dt: 1.5
        }
    );
    assert_eq!(
        lags[&(5, 0)],
        ObservedLag {
            value: 2.0,
            dt: 2.0
        }
    );
    // B's chain is not broken by A's missing record.
    assert_eq!(
        lags[&(6, 1)],
        ObservedLag {
            value: 8.0,
            dt: 2.0
        }
    );
}

#[test]
fn an_unnamed_endpoint_and_its_own_id_are_one_chain() {
    // Fails an implementation that keys the chain on the raw `endpoint` field: `null` is the sole
    // endpoint of a single-endpoint model and must chain with a record that names it.
    let plan = lag_plan(Kernel::Analytic, PHI);
    let records = vec![
        dose(Kernel::Analytic),
        record(1, 1.0, None, None, EventKind::Observation { value: 1.0 }),
        record(
            2,
            2.0,
            None,
            Some("DV"),
            EventKind::Observation { value: 2.0 },
        ),
        record(3, 3.0, None, None, EventKind::Observation { value: 3.0 }),
    ];
    let lags = observed_lags(&plan, &subject_of(&records)).unwrap();
    assert_eq!(
        lags[&(2, 0)],
        ObservedLag {
            value: 1.0,
            dt: 1.0
        }
    );
    assert_eq!(
        lags[&(3, 0)],
        ObservedLag {
            value: 2.0,
            dt: 1.0
        }
    );
}

#[test]
fn simultaneous_observations_are_ordered_by_their_explicit_order() {
    // Fails an implementation that lags by source row instead of the execution order: the record
    // with the smaller `order` is the earlier one even though its source row is larger.
    let plan = lag_plan(Kernel::Analytic, PHI);
    let records = vec![
        dose(Kernel::Analytic),
        record(1, 2.0, Some(1), None, EventKind::Observation { value: 5.0 }),
        record(2, 2.0, Some(0), None, EventKind::Observation { value: 4.0 }),
    ];
    let lags = observed_lags(&plan, &subject_of(&records)).unwrap();
    assert!(!lags.contains_key(&(2, 0)), "order 0 comes first");
    assert_eq!(
        lags[&(1, 0)],
        ObservedLag {
            value: 4.0,
            dt: 0.0
        }
    );
}

// ---------------------------------------------------------------------------------------------
// The leaves
// ---------------------------------------------------------------------------------------------

fn eval(expression: &Value, lag: Option<ObservedLag>) -> mantra_types::Result<f64> {
    let expression: Expression = serde_json::from_value(expression.clone()).unwrap();
    evaluate_likelihood_expression_with_lag(
        &expression,
        &BTreeMap::new(),
        &BTreeMap::new(),
        1.0,
        Some(2.0),
        CensoringLimits::NONE,
        lag,
    )
}

#[test]
fn lag_leaves_are_data_and_an_absent_lag_is_an_error_never_zero() {
    let lag = Some(ObservedLag {
        value: 3.5,
        dt: 0.25,
    });
    assert_eq!(eval(&leaf("lag"), lag).unwrap(), 3.5);
    assert_eq!(eval(&leaf("dt"), lag).unwrap(), 0.25);
    assert_eq!(eval(&leaf("has_lag"), lag).unwrap(), 1.0);
    assert_eq!(eval(&leaf("has_lag"), None).unwrap(), 0.0);
    for name in ["lag", "dt"] {
        let error = eval(&leaf(name), None).unwrap_err().to_string();
        assert!(
            error.contains("no lag") && error.contains("has_lag"),
            "{name}: {error}"
        );
    }
    // `select` evaluates only the taken branch, so a guarded read of `lag` is safe on a first record.
    let guarded = select_eq(leaf("has_lag"), c(1.0), leaf("lag"), c(-1.0));
    assert_eq!(eval(&guarded, None).unwrap(), -1.0);
    assert_eq!(eval(&guarded, lag).unwrap(), 3.5);
}

#[test]
fn a_lag_leaf_is_rejected_outside_a_likelihood_and_only_data_may_gate_a_select() {
    // A structural expression cannot read the lag.
    let mut bad = document(
        Kernel::Analytic,
        lag_likelihood(true),
        residual_parameters(),
    );
    bad["scientific_model"]["individual_parameters"][0]["expression"] = leaf("lag");
    let error = try_compile(&bad).unwrap_err();
    assert!(
        error.contains("only valid inside likelihood expressions"),
        "{error}"
    );
    // A select over `has_lag` compiles (data-only); over the prediction it does not.
    lag_plan(Kernel::Analytic, PHI);
    let mut on_prediction = document(
        Kernel::Analytic,
        lag_likelihood(true),
        residual_parameters(),
    );
    on_prediction["scientific_model"]["endpoints"][0]["likelihood"]["observed_nll"] =
        select_eq(leaf("prediction"), c(1.0), c(0.0), c(1.0));
    let error = try_compile(&on_prediction).unwrap_err();
    assert!(error.contains("select compares only data"), "{error}");
}

#[test]
fn only_a_likelihood_that_reads_a_lag_derives_one() {
    // Fails an implementation that attaches a lag to every model: reports of every existing model
    // would then change.
    let lagged = lag_plan(Kernel::Analytic, PHI);
    assert!(lagged.uses_observed_lag());
    let plain = compile(&document(
        Kernel::Analytic,
        json!({"kind": "additive_normal", "sigma_add": "SIG"}),
        vec![residual_parameters().remove(1)],
    ));
    assert!(!plain.uses_observed_lag());
    let records = mixed_state_records(Kernel::Analytic, 0.5);
    let subject = subject_of(&records);
    let eta = vec![0.0; plain.eta_dimension()];
    let predictions = simulate_subject(&plain, &subject, &eta, solver()).unwrap();
    assert!(predictions.iter().all(|p| p.lag.is_none()));
    let text = serde_json::to_string(&predictions).unwrap();
    assert!(
        !text.contains("\"lag\""),
        "an unlagged report must not mention lag"
    );
}

// ---------------------------------------------------------------------------------------------
// Evaluation against a hand-written oracle, on both kernels
// ---------------------------------------------------------------------------------------------

/// The exact contribution of one record: Gaussian around `prediction + PHI * lag`, or its lower
/// tail for a censored record, written out directly rather than through the expression grammar.
fn oracle_nll(prediction: &Prediction, phi: f64) -> f64 {
    let mean = prediction.prediction + prediction.lag.map_or(0.0, |lag| phi * lag.value);
    match prediction.record_state {
        PredictionRecordState::Observed => {
            let residual = prediction.observation.unwrap() - mean;
            HALF_LN_2PI + math::ln(SIG) + residual * residual / (2.0 * SIG * SIG)
        }
        PredictionRecordState::Censored => -math::ln(reference_normal_cdf(
            (prediction.lloq.unwrap() - mean) / SIG,
        )),
        _ => 0.0,
    }
}

#[test]
fn every_kernel_scores_each_record_conditional_on_its_lag() {
    for kernel in [Kernel::Analytic, Kernel::GenericOde] {
        let plan = lag_plan(kernel, PHI);
        let eta = vec![0.05; plan.eta_dimension()];
        let records = mixed_state_records_for(&plan, kernel, &eta);
        let subject = subject_of(&records);
        let predictions = simulate_subject(&plan, &subject, &eta, solver()).unwrap();
        assert_lags_match(&predictions, &records);
        let expected: f64 = predictions.iter().map(|p| oracle_nll(p, PHI)).sum();
        let got = observation_nll(&predictions, plan.endpoint_residual(0)).unwrap();
        assert!(
            (got - expected).abs() < 1e-10 * expected.abs().max(1.0),
            "{got} vs {expected}"
        );
        // The independent reference evaluator agrees record by record.
        for prediction in &predictions {
            if matches!(
                prediction.record_state,
                PredictionRecordState::Observed | PredictionRecordState::Censored
            ) {
                let reference = reference_record_nll_with_lag(
                    plan.endpoint_residual(0),
                    prediction.prediction,
                    prediction.observation,
                    prediction.censoring(),
                    prediction.lag,
                )
                .unwrap();
                assert!(
                    (reference - oracle_nll(prediction, PHI)).abs() < 1e-10,
                    "row {}: {reference}",
                    prediction.source_row
                );
            }
        }
        // The lag is not decorative: with PHI = 0 the same data scores differently.
        let flat = lag_plan(kernel, 0.0);
        let flat_predictions = simulate_subject(&flat, &subject, &eta, solver()).unwrap();
        let flat_nll = observation_nll(&flat_predictions, flat.endpoint_residual(0)).unwrap();
        assert!((flat_nll - got).abs() > 1e-3);
    }
}

#[test]
fn an_unguarded_read_of_the_lag_on_a_first_record_is_a_record_error() {
    // Fails an implementation that reads an absent lag as zero: the first record has no lag and
    // the likelihood did not say what to do about that.
    let plan = compile(&document(
        Kernel::Analytic,
        lag_likelihood(false),
        residual_parameters(),
    ));
    let records = vec![dose(Kernel::Analytic), obs(1, 1.0, 1.5), obs(2, 2.0, 2.0)];
    let subject = subject_of(&records);
    let eta = vec![0.0; plan.eta_dimension()];
    let error = conditional_nll(&plan, &subject, &eta, solver())
        .unwrap_err()
        .to_string();
    assert!(error.contains("lag"), "{error}");
}

// ---------------------------------------------------------------------------------------------
// Derivatives: the lag is data, so eta derivatives stay per-record
// ---------------------------------------------------------------------------------------------

#[test]
fn eta_derivatives_of_a_lagged_objective_match_finite_differences() {
    for kernel in [Kernel::Analytic, Kernel::GenericOde] {
        let plan = lag_plan(kernel, PHI);
        let eta = vec![0.1, -0.15, 0.05][..plan.eta_dimension()].to_vec();
        let subject = subject_of(&mixed_state_records_for(&plan, kernel, &eta));
        let (_, gradient) = conditional_nll_gradient(&plan, &subject, &eta, solver()).unwrap();
        let (_, _, hessian) =
            conditional_nll_gradient_hessian(&plan, &subject, &eta, solver()).unwrap();
        let h = 1e-5;
        for i in 0..eta.len() {
            let shifted = |sign: f64| {
                let mut e = eta.clone();
                e[i] += sign * h;
                e
            };
            let fd = (conditional_nll(&plan, &subject, &shifted(1.0), solver()).unwrap()
                - conditional_nll(&plan, &subject, &shifted(-1.0), solver()).unwrap())
                / (2.0 * h);
            assert!(
                (gradient[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "gradient {i}: {} vs {fd}",
                gradient[i]
            );
            let (_, plus) =
                conditional_nll_gradient(&plan, &subject, &shifted(1.0), solver()).unwrap();
            let (_, minus) =
                conditional_nll_gradient(&plan, &subject, &shifted(-1.0), solver()).unwrap();
            for j in 0..eta.len() {
                let fd = (plus[j] - minus[j]) / (2.0 * h);
                assert!(
                    (hessian[j][i] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
                    "hessian {j},{i}: {} vs {fd}",
                    hessian[j][i]
                );
            }
        }
    }
}

fn reset(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        None,
        None,
        EventKind::Reset {
            compartments: vec![],
            assignment: None,
            steady_state: None,
        },
    )
}

#[test]
fn the_checkpointed_adjoint_keeps_a_lag_that_crosses_a_reset() {
    // Fails an implementation that derives the lag per adjoint chunk: the record just after the
    // reset is lagged to the last record before it, which lives in the previous chunk.
    let plan = lag_plan(Kernel::GenericOde, 0.9);
    let records = vec![
        dose(Kernel::GenericOde),
        obs(1, 0.5, 2.5),
        obs(2, 1.5, 3.0),
        reset(3, 3.0),
        obs(4, 4.0, 2.0),
        obs(5, 6.0, 1.1),
    ];
    let subject = subject_of(&records);
    let eta = vec![0.15, -0.2];
    let predictions = simulate_subject(&plan, &subject, &eta, integrator()).unwrap();
    let after_reset = predictions.iter().find(|p| p.source_row == 4).unwrap();
    assert_eq!(
        after_reset.lag,
        Some(ObservedLag {
            value: 3.0,
            dt: 2.5
        })
    );

    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &eta, integrator()).unwrap();
    let dimension = adjoint.len();
    let directions: Vec<Vec<f64>> = (0..dimension)
        .map(|i| (0..dimension).map(|j| f64::from(i == j)).collect())
        .collect();
    let forward =
        conditional_nll_directional_derivative(&plan, &subject, &eta, &directions, integrator())
            .unwrap();
    for (i, (a, f)) in adjoint.iter().zip(&forward).enumerate() {
        assert!(
            (a - f).abs() <= 1e-4 * (1.0 + f.abs()),
            "coordinate {i}: adjoint {a} vs forward {f}"
        );
    }
    // The comparison is sensitive to the lag: a model with PHI = 0 has a different gradient.
    let flat = lag_plan(Kernel::GenericOde, 0.0);
    let flat_adjoint =
        conditional_nll_adjoint_gradient(&flat, &subject, &eta, integrator()).unwrap();
    assert!(adjoint
        .iter()
        .zip(&flat_adjoint)
        .any(|(a, b)| (a - b).abs() > 1e-3));
}
