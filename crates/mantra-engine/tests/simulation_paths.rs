//! Stochastic simulation's less travelled paths: per-family observation draws checked against
//! their laws, a population mixture's per-subject class draw against its weights, and the
//! refusals and failure reports of the population driver, each naming what it refuses.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::{
    sample_observation_noise, sample_observation_noise_pathwise, simulate_population_stochastic,
    simulate_population_stochastic_replicates, SimulationConfig, SimulationErrorKind,
};
use mantra_engine::KeyedRng;
use mantra_model::{load_model_package, ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const NEGATIVE_BINOMIAL: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
);
const ORAL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const ORAL_EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
const MIXTURE: &[u8] =
    include_bytes!("../../../validation/population_mixture/fixtures/two_class_recovery.model.json");

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The endpoint's compiled residual of the negative-binomial fixture with `likelihood` in place.
fn residual_of(likelihood: Value) -> ResidualError {
    let mut document: Value = serde_json::from_slice(NEGATIVE_BINOMIAL).unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = likelihood;
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    compile(&document).endpoint_residual(0).clone()
}

fn rng(purpose: &str) -> KeyedRng {
    KeyedRng::new(20261025, None, 0, "s1", purpose)
}

#[test]
fn a_bernoulli_logit_draw_is_one_with_the_logistic_probability() {
    let residual = residual_of(json!({"kind": "bernoulli_logit"}));
    let prediction: f64 = 0.7;
    let p = 1.0 / (1.0 + math::exp(-prediction));
    let mut draws = rng("bernoulli");
    let n = 20_000;
    let mut ones = 0;
    for _ in 0..n {
        let y = sample_observation_noise(&residual, prediction, &mut draws).unwrap();
        assert!(y == 0.0 || y == 1.0, "{y}");
        ones += usize::from(y == 1.0);
    }
    let frequency = ones as f64 / n as f64;
    let se = (p * (1.0 - p) / n as f64).sqrt();
    assert!((frequency - p).abs() < 4.0 * se, "{frequency} vs {p}");
    // The pathwise draw of a discrete family is the same draw with no derivative claimed.
    let mut left = rng("pathwise");
    let mut right = rng("pathwise");
    for _ in 0..50 {
        let (value, slope) =
            sample_observation_noise_pathwise(&residual, prediction, &mut left).unwrap();
        assert_eq!(slope, None);
        assert_eq!(
            value,
            sample_observation_noise(&residual, prediction, &mut right).unwrap()
        );
    }
}

#[test]
fn an_exponential_time_to_event_draw_has_mean_one_over_its_hazard() {
    let residual = residual_of(json!({"kind": "exponential_tte"}));
    let error = sample_observation_noise(&residual, 0.0, &mut rng("tte"))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("TTE hazard must be strictly positive"),
        "{error}"
    );
    let hazard = 0.4;
    let mut draws = rng("tte");
    let n = 20_000;
    let times: Vec<f64> = (0..n)
        .map(|_| sample_observation_noise(&residual, hazard, &mut draws).unwrap())
        .collect();
    assert!(times.iter().all(|t| *t > 0.0));
    let mean = times.iter().sum::<f64>() / n as f64;
    // An exponential's standard deviation is its mean.
    let se = (1.0 / hazard) / (n as f64).sqrt();
    assert!((mean - 1.0 / hazard).abs() < 4.0 * se, "{mean}");
}

#[test]
fn a_lognormal_draw_needs_a_positive_prediction_and_its_slope_is_value_over_prediction() {
    let residual = ResidualError::LogNormal { sigma_log: 0.3 };
    for prediction in [0.0, -1.0] {
        let error = sample_observation_noise_pathwise(&residual, prediction, &mut rng("ln"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("strictly positive prediction"), "{error}");
        let error = sample_observation_noise(&residual, prediction, &mut rng("ln"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("strictly positive prediction"), "{error}");
    }
    let (value, slope) = sample_observation_noise_pathwise(&residual, 2.5, &mut rng("ln")).unwrap();
    assert_eq!(
        value,
        sample_observation_noise(&residual, 2.5, &mut rng("ln")).unwrap()
    );
    let z = rng("ln").sample_standard_normal();
    assert!((value - 2.5 * math::exp(0.3 * z)).abs() < 1e-12);
    assert!((slope.unwrap() - value / 2.5).abs() < 1e-15);
}

#[test]
fn a_simulation_config_s_omitted_fields_take_their_documented_defaults() {
    let config: SimulationConfig = serde_json::from_value(json!({"seed": 7})).unwrap();
    assert_eq!(config.seed, 7);
    assert_eq!(config.replicates, 1);
    assert!(config.with_random_effects);
    assert!(config.with_residual_noise);
    assert!(!config.capture_failures);
    assert_eq!(config.run_id, None);
    let config: SimulationConfig =
        serde_json::from_value(json!({"seed": 7, "replicates": 3, "with_random_effects": false}))
            .unwrap();
    assert_eq!(config.replicates, 3);
    assert!(!config.with_random_effects);
    assert!(config.with_residual_noise);
}

fn oral_population() -> SegmentedPopulation {
    let loaded = load_event_document(ORAL_EVENTS).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// Each subject's class is drawn once per replicate with the declared weights: every record of a
/// subject-replicate carries the one class, the classes' frequencies are the weights, and two
/// subjects drawn into the same class have that class's predictions.
#[test]
fn a_population_mixture_draws_one_class_per_subject_replicate_with_its_weights() {
    let mut document: Value = serde_json::from_slice(MIXTURE).unwrap();
    document["scientific_model"]["population_mixture"]["weights"]["values"] = json!([0.3, 0.7]);
    let plan = compile(&document);
    let population = oral_population();
    let replicates = 1_500;
    let config = SimulationConfig {
        replicates,
        with_random_effects: false,
        with_residual_noise: false,
        ..Default::default()
    };
    let report =
        simulate_population_stochastic(&plan, &population, &config, &RuntimePolicy::default(), "h")
            .unwrap();
    let mut classes: std::collections::BTreeMap<(usize, String), String> =
        std::collections::BTreeMap::new();
    let mut predictions: std::collections::BTreeMap<(String, String, usize), f64> =
        std::collections::BTreeMap::new();
    for record in &report.records {
        let class = record
            .mixture_class
            .as_ref()
            .expect("a mixture class")
            .0
            .clone();
        let previous = classes
            .entry((record.replicate, record.subject.0.clone()))
            .or_insert_with(|| class.clone());
        assert_eq!(*previous, class, "one class per subject-replicate");
        let prediction = predictions
            .entry((class, record.subject.0.clone(), record.source_row))
            .or_insert(record.prediction);
        assert_eq!(*prediction, record.prediction);
    }
    let subjects = population.subjects.len();
    assert_eq!(classes.len(), replicates * subjects);
    let n = classes.len() as f64;
    let slow = classes.values().filter(|c| *c == "SLOW").count() as f64 / n;
    let se = (0.3_f64 * 0.7 / n).sqrt();
    assert!((slow - 0.3).abs() < 4.0 * se, "{slow}");
    // The classes differ in clearance, so in their predictions.
    let (subject, row) = predictions
        .keys()
        .find(|(class, ..)| class == "SLOW")
        .map(|(_, subject, row)| (subject.clone(), *row))
        .unwrap();
    let slow_prediction = predictions[&("SLOW".to_string(), subject.clone(), row)];
    let fast_prediction = predictions[&("FAST".to_string(), subject, row)];
    assert_ne!(slow_prediction, fast_prediction);
}

#[test]
fn a_replicate_range_outside_the_configuration_is_refused_by_name() {
    let plan = compile(&serde_json::from_slice(ORAL).unwrap());
    let population = oral_population();
    let config = SimulationConfig {
        replicates: 2,
        ..Default::default()
    };
    // Past the configured count, and backwards.
    #[allow(clippy::reversed_empty_ranges)]
    let ranges = [0..5, 2..1];
    for range in ranges {
        let error = simulate_population_stochastic_replicates(
            std::slice::from_ref(&plan),
            &population,
            &config,
            &RuntimePolicy::default(),
            "h",
            range.clone(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(&format!(
                "replicate range {}..{} is not within the 2 replicates configured",
                range.start, range.end
            )),
            "{error}"
        );
    }
}

/// A lognormal endpoint observed before its dose has a zero prediction there, which no lognormal
/// draw can scale: the failure is counted where failures are captured and names its replicate
/// and subject where they are not.
#[test]
fn a_failed_draw_is_counted_or_named_with_its_replicate_and_subject() {
    let mut document: Value = serde_json::from_slice(ORAL).unwrap();
    document["scientific_model"]["endpoints"][0]["likelihood"] =
        json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"});
    document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "SIGMA_ADD");
    let plan = compile(&document);
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            {"subject": "early", "time": 0.0, "order": null, "source_row": 0,
             "kind": "observation", "value": 0.1},
            {"subject": "early", "time": 1.0, "order": null, "source_row": 1,
             "kind": "dose", "administration": "extravascular", "amount": 100.0}
        ]
    });
    let loaded = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let config = SimulationConfig {
        replicates: 2,
        with_random_effects: false,
        capture_failures: true,
        ..Default::default()
    };
    let report =
        simulate_population_stochastic(&plan, &population, &config, &RuntimePolicy::default(), "h")
            .unwrap();
    assert!(report.records.is_empty());
    assert_eq!(report.failures.len(), 2);
    for failure in &report.failures {
        assert_eq!(failure.subject.0, "early");
        assert_eq!(
            failure.error_kind,
            SimulationErrorKind::ObservationNoiseFailed
        );
    }
    assert_eq!(
        report.simulation_failure.as_deref(),
        Some("all 2 simulation tasks failed")
    );
    let config = SimulationConfig {
        capture_failures: false,
        ..config
    };
    let error =
        simulate_population_stochastic(&plan, &population, &config, &RuntimePolicy::default(), "h")
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("replicate 0 subject early failed simulation")
            && error.contains("strictly positive prediction")
            && error.contains("--capture-failures"),
        "{error}"
    );
}

/// A draw refused at one record names that record (issue #390): a Box-Cox transform-both-sides
/// density with `lambda > 0` loses mass below zero at a prediction near zero, and the refusal says
/// which subject, row, time and prediction it met, not only the mass.
#[test]
fn a_refused_draw_names_its_subject_row_time_and_prediction() {
    let mut document: Value = serde_json::from_slice(ORAL).unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "transform_both_sides",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_TBS"},
        "transform": {"kind": "box_cox", "lambda": "LAMBDA"}
    });
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.push(
        json!({"id": "LAMBDA", "value": 0.3, "unit": {"symbol": "1"},
        "domain": "real", "role": "residual"}),
    );
    parameters.push(
        json!({"id": "SIGMA_TBS", "value": 0.2, "unit": {"symbol": "1"},
        "domain": "nonnegative", "role": "residual"}),
    );
    let plan = compile(&document);
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            {"subject": "late", "time": 0.0, "order": 0, "source_row": 0,
             "kind": "dose", "administration": "extravascular", "amount": 100.0},
            {"subject": "late", "time": 2.0, "order": null, "source_row": 1,
             "kind": "observation", "value": 3.0},
            {"subject": "late", "time": 72.0, "order": null, "source_row": 2,
             "kind": "observation", "value": 0.01}
        ]
    });
    let loaded = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let config = SimulationConfig {
        replicates: 1,
        with_random_effects: false,
        ..Default::default()
    };
    let error =
        simulate_population_stochastic(&plan, &population, &config, &RuntimePolicy::default(), "h")
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("subject late row 2 (time 72, prediction ")
            && error.contains("does not integrate to one"),
        "{error}"
    );
}
