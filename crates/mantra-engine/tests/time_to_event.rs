//! Issue #387: a `time_to_event` endpoint whose hazard is driven by the trajectory.
//!
//! The model is a bolus into one compartment that eliminates at `k_i = K exp(ETA_K)`, with the
//! hazard affine in the amount, `h(t) = H0 + B A(t)`, so the cumulative hazard has the closed form
//! `H(t) = H0 t + B A0 (1 - exp(-k_i t)) / k_i`. That closed form is the oracle: it is written
//! here by hand and shares nothing with the compiled cumulative-hazard state or the solve that
//! locates a simulated event time.
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::simulate::{SimulatedRecord, SimulationConfig};
use mantra_engine::{
    observation_nll_for_plan, simulate_population_stochastic, simulate_subject, KeyedRng,
    PredictionRecordState,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const K: f64 = 0.3;
const H0: f64 = 0.02;
const B: f64 = 0.004;
const A0: f64 = 100.0;
const FOLLOW_UP: f64 = 24.0;

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn hazard() -> Value {
    json!({"op": "add", "args": [fixed("H0"),
        {"op": "multiply", "args": [fixed("B"), {"op": "state", "id": "A"}]}]})
}

/// The package: `likelihood` on endpoint `EVENT`, observed through the output `HAZ`;
/// `cumulative` adds the hand-written cumulative-hazard compartment `CH`.
fn package(likelihood: Value, cumulative: bool) -> Value {
    let mut compartments = vec![json!("A")];
    let mut derivatives = vec![json!({"op": "multiply", "args": [
        {"op": "negate", "arg": {"op": "individual", "id": "K_i"}}, {"op": "state", "id": "A"}]})];
    if cumulative {
        compartments.push(json!("CH"));
        derivatives.push(hazard());
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "trajectory-hazard",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "H0", "value": H0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "B", "value": B, "unit": {"symbol": "1/(mg.h)"}, "domain": "positive", "role": "structural"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.1]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [fixed("K"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": compartments,
                "derivatives": derivatives,
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [{"id": "HAZ", "expression": hazard()}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}]
        }
    })
}

fn plan(likelihood: Value, cumulative: bool) -> ExecutableModelPlan {
    compile(&package(likelihood, cumulative)).unwrap()
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn typed() -> ExecutableModelPlan {
    plan(
        json!({"kind": "time_to_event", "end_of_follow_up": "FU"}),
        false,
    )
}

/// Subjects `s1..`, each a bolus at 0, its end of follow-up, and `record` (a JSON object without
/// subject or row).
fn population(records: &[Value]) -> SegmentedPopulation {
    population_following_up(records, FOLLOW_UP)
}

/// [`population`] with every subject's end of follow-up at `follow_up`.
fn population_following_up(records: &[Value], follow_up: f64) -> SegmentedPopulation {
    let mut all = Vec::new();
    for (index, record) in records.iter().enumerate() {
        let subject = format!("s{}", index + 1);
        let mut tte = record.clone();
        tte["subject"] = json!(subject);
        tte["source_row"] = json!(3 * index + 2);
        tte["endpoint"] = json!("EVENT");
        all.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "source_row": 3 * index,
            "kind": "dose", "administration": "iv", "amount": A0}),
        );
        all.push(json!({"subject": subject, "time": 0.0, "order": null,
            "source_row": 3 * index + 1, "kind": "covariate_value", "covariate": "FU",
            "value": follow_up}));
        all.push(tte);
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "records": all
    }))
    .unwrap();
    compile_event_document(&document).unwrap()
}

fn event_at(time: f64) -> Value {
    json!({"time": time, "order": null, "kind": "observation", "value": time})
}

fn censored_at(time: f64) -> Value {
    json!({"time": time, "order": null, "kind": "censored_observation", "direction": "right",
        "uloq": time})
}

/// The closed-form cumulative hazard and hazard at `t` under `eta`.
fn closed_form(t: f64, eta: f64) -> (f64, f64) {
    let k = K * math::exp(eta);
    let cumulative = H0 * t + B * A0 * (1.0 - math::exp(-k * t)) / k;
    let hazard = H0 + B * A0 * math::exp(-k * t);
    (cumulative, hazard)
}

fn solver() -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy::default();
    policy.tolerances.rtol = 1e-10;
    policy.tolerances.atol = 1e-12;
    policy
}

#[test]
fn an_event_and_a_censoring_score_the_closed_form_cumulative_hazard() {
    let plan = typed();
    let population = population(&[event_at(7.5), censored_at(FOLLOW_UP)]);
    let eta = 0.25;
    for (subject, censored) in population.subjects.iter().zip([false, true]) {
        let predictions = simulate_subject(&plan, subject, &[eta], solver()).unwrap();
        let record = predictions
            .iter()
            .find(|p| p.record_state != PredictionRecordState::Missing)
            .unwrap();
        let (cumulative, hazard) = closed_form(record.time, eta);
        assert!(
            (record.prediction - hazard).abs() < 1e-9 * hazard,
            "{} vs {hazard}",
            record.prediction
        );
        let nll = observation_nll_for_plan(&predictions, &plan).unwrap();
        let expected = if censored {
            cumulative
        } else {
            cumulative - math::ln(hazard)
        };
        assert!((nll - expected).abs() < 1e-8, "{nll} vs {expected}");
    }
}

#[test]
fn the_typed_endpoint_scores_as_the_hand_written_state_likelihood() {
    let hand = plan(
        json!({"kind": "custom", "parameters": [],
            "observed_nll": {"op": "subtract", "left": {"op": "state", "id": "CH"},
                "right": {"op": "log", "arg": {"op": "prediction"}}},
            "right_censored_nll": {"op": "state", "id": "CH"}}),
        true,
    );
    let typed = typed();
    let population = population(&[event_at(3.0), censored_at(FOLLOW_UP), event_at(17.0)]);
    for (subject, eta) in population.subjects.iter().zip([-0.4, 0.1, 0.7]) {
        let a = simulate_subject(&typed, subject, &[eta], solver()).unwrap();
        let b = simulate_subject(&hand, subject, &[eta], solver()).unwrap();
        let (a, b) = (
            observation_nll_for_plan(&a, &typed).unwrap(),
            observation_nll_for_plan(&b, &hand).unwrap(),
        );
        assert_eq!(a.to_bits(), b.to_bits(), "{a} vs {b}");
    }
}

fn simulate(plan: &ExecutableModelPlan, subjects: usize, threads: usize) -> Vec<SimulatedRecord> {
    let population = population(&vec![event_at(10.0); subjects]);
    simulate_population_stochastic(
        plan,
        &population,
        &SimulationConfig {
            seed: 387,
            generic_ode_solver: solver(),
            ..SimulationConfig::default()
        },
        &RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        },
        "trajectory-hazard",
    )
    .unwrap()
    .records
}

#[test]
fn a_simulated_event_time_is_where_the_closed_form_cumulative_hazard_reaches_its_draw() {
    let plan = typed();
    let records = simulate(&plan, 200, 1);
    let (mut events, mut censored) = (0, 0);
    for record in records.iter().filter(|r| r.endpoint.is_none() && !r.grid) {
        let eta = record.eta[0];
        let u = KeyedRng::new(387, None, 0, &record.subject.0, "time_to_event/EVENT")
            .sample_uniform()
            .clamp(1e-300, 1.0 - 1e-16);
        let target = -math::ln(u);
        match record.record_state {
            PredictionRecordState::Observed => {
                events += 1;
                let (cumulative, hazard) = closed_form(record.time, eta);
                assert_eq!(record.simulated_observation, Some(record.time));
                assert!(
                    (cumulative - target).abs() < 1e-6 * target.max(1.0),
                    "subject {}: H({}) = {cumulative}, drawn {target}",
                    record.subject.0,
                    record.time
                );
                assert!((record.prediction - hazard).abs() < 1e-8 * hazard);
            }
            PredictionRecordState::Censored => {
                censored += 1;
                assert_eq!(record.time, FOLLOW_UP);
                assert_eq!(record.uloq, Some(FOLLOW_UP));
                let (cumulative, _) = closed_form(FOLLOW_UP, eta);
                assert!(cumulative < target, "{cumulative} >= {target}");
            }
            other => panic!("unexpected state {other:?}"),
        }
    }
    // `H(24)` is about 1.8 at eta = 0, so both outcomes occur.
    assert!(
        events > 100 && censored > 10,
        "{events} events, {censored} censored"
    );
}

#[test]
fn simulated_event_times_are_bitwise_thread_invariant() {
    let plan = typed();
    let one = simulate(&plan, 40, 1);
    for threads in [2, 8] {
        let many = simulate(&plan, 40, threads);
        assert_eq!(one.len(), many.len());
        for (a, b) in one.iter().zip(&many) {
            assert_eq!(a.time.to_bits(), b.time.to_bits());
            assert_eq!(
                a.simulated_observation.map(f64::to_bits),
                b.simulated_observation.map(f64::to_bits)
            );
        }
    }
}

fn refusal(plan: &ExecutableModelPlan, record: Value) -> String {
    let population = population(&[record]);
    let predictions = simulate_subject(plan, &population.subjects[0], &[0.0], solver());
    match predictions.and_then(|p| observation_nll_for_plan(&p, plan)) {
        Ok(value) => panic!("scored {value}"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn records_a_time_to_event_endpoint_cannot_score_are_refused_by_name() {
    let plan = typed();
    let error = refusal(
        &plan,
        json!({"time": 5.0, "order": null, "kind": "observation", "value": 4.0}),
    );
    assert!(error.contains("is not its time"), "{error}");
    let error = refusal(
        &plan,
        json!({"time": 5.0, "order": null, "kind": "censored_observation", "direction": "right",
            "uloq": 6.0}),
    );
    assert!(error.contains("limit is not its time"), "{error}");
    let error = refusal(
        &plan,
        json!({"time": 5.0, "order": null, "kind": "censored_observation", "lloq": 5.0}),
    );
    assert!(
        error.contains("left-censored record has no time-to-event"),
        "{error}"
    );
}

#[test]
fn repeated_events_and_resets_are_refused_by_name() {
    let plan = typed();
    let mut population = population(&[event_at(5.0)]);
    let mut second = population.subjects[0].events.last().unwrap().clone();
    second.time = 9.0;
    second.source_row = 99;
    second.event = mantra_data::EventKind::Observation { value: 9.0 };
    population.subjects[0].events.push(second);
    let error = simulate_subject(&plan, &population.subjects[0], &[0.0], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("repeated events are not expressed"),
        "{error}"
    );

    let mut population = self::population(&[event_at(5.0)]);
    let mut reset = population.subjects[0].events[0].clone();
    reset.time = 2.0;
    reset.source_row = 98;
    reset.event = mantra_data::EventKind::Reset {
        compartments: Vec::new(),
        assignment: None,
        steady_state: None,
    };
    population.subjects[0].events.insert(1, reset);
    let error = simulate_subject(&plan, &population.subjects[0], &[0.0], solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("a reset clears the cumulative hazard"),
        "{error}"
    );
}

#[test]
fn an_event_record_with_no_end_of_follow_up_is_not_simulated() {
    let plan = plan(json!({"kind": "time_to_event"}), false);
    let population = population(&[event_at(5.0)]);
    let error = simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 1,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "h",
    )
    .map(|report| report.simulation_failure.unwrap_or_default())
    .unwrap_or_else(|error| error.to_string());
    assert!(
        error.contains("declare the likelihood's `end_of_follow_up`"),
        "{error}"
    );
}

#[test]
fn a_time_to_event_likelihood_compiles_only_with_its_hazard_as_the_prediction() {
    let mut document = package(json!({"kind": "time_to_event"}), false);
    document["scientific_model"]["endpoints"][0]["prediction"] = json!("central_concentration");
    let error = compile(&document).unwrap_err();
    assert!(error.contains("its prediction is its hazard"), "{error}");
}

/// The simulation failure a stochastic simulation of `plan` over `population` reports.
fn simulation_failure(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> String {
    simulate_population_stochastic(
        plan,
        population,
        &SimulationConfig {
            seed: 1,
            generic_ode_solver: solver(),
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "h",
    )
    .map(|report| report.simulation_failure.unwrap_or_default())
    .unwrap_or_else(|error| error.to_string())
}

/// Fails under a simulator that root-finds a cumulative hazard that falls: `H0 - B A` is negative
/// from the dose on (`0.02 - 0.004 * 100`), which is no hazard, so no event time is drawn from it.
#[test]
fn a_hazard_that_goes_negative_is_refused_where_the_cumulative_hazard_falls() {
    let mut document = package(
        json!({"kind": "time_to_event", "end_of_follow_up": "FU"}),
        false,
    );
    document["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({"op": "add",
        "args": [fixed("H0"), {"op": "negate", "arg": {"op": "multiply",
            "args": [fixed("B"), {"op": "state", "id": "A"}]}}]});
    let plan = compile(&document).unwrap();
    let error = simulation_failure(&plan, &population(&[event_at(10.0)]));
    assert!(
        error.contains("the hazard of time_to_event endpoint EVENT is negative after time 0"),
        "{error}"
    );
}

#[test]
fn an_end_of_follow_up_at_the_state_start_is_refused_by_name() {
    let error = simulation_failure(&typed(), &population_following_up(&[event_at(10.0)], 0.0));
    assert!(
        error.contains("end of follow-up 0 (covariate FU) is not after the state start 0"),
        "{error}"
    );
}
