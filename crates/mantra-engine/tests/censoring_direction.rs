//! Issue #82, stage 4: censored records carry an explicit direction (left / right / interval).
//!
//! Each test targets a plausible wrong implementation: scoring a right-censored record with the
//! lower tail, dropping a right/interval record from a Gaussian endpoint, reading the old
//! `lloq`-as-right-censor hack, or simulating censoring in only one direction.

use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::{
    observation_nll, simulate_subject, simulate_subject_stochastic, SimulationConfig,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_reference::likelihood::reference_normal_cdf;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
);

fn plan_with(likelihood: Value, residual: Option<(&str, f64)>) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut document["scientific_model"];
    science["endpoints"][0]["likelihood"] = likelihood;
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    if let Some((id, value)) = residual {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
                               "domain": "positive", "role": "residual"}));
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject_with(observation: Value) -> SubjectEvents {
    let mut record = json!({"subject": "s1", "time": 2.0, "order": null, "source_row": 1});
    record
        .as_object_mut()
        .unwrap()
        .extend(observation.as_object().unwrap().clone());
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "1"},
        "records": [
            {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
             "kind": "dose", "administration": "extravascular", "amount": 100.0},
            record
        ]
    });
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn nll_of(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> mantra_types::Result<f64> {
    let eta = vec![0.0; plan.eta_dimension()];
    let predictions = simulate_subject(plan, subject, &eta, solver())?;
    observation_nll(&predictions, plan.endpoint_residual(0))
}

fn prediction_of(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> f64 {
    let eta = vec![0.0; plan.eta_dimension()];
    simulate_subject(plan, subject, &eta, solver()).unwrap()[0].prediction
}

fn normal_plan(sigma: f64) -> ExecutableModelPlan {
    plan_with(
        json!({"kind": "distribution", "family": "normal",
               "parameters": {"mu": {"prediction": {}}, "sigma": {"residual": {"id": "SIG"}}}}),
        Some(("SIG", sigma)),
    )
}

#[test]
fn a_right_censored_record_scores_the_upper_tail_not_the_lower() {
    let plan = normal_plan(0.7);
    let uloq = 1.5;
    let subject = subject_with(json!({"kind": "censored_observation",
                                      "direction": "right", "uloq": uloq}));
    let mu = prediction_of(&plan, &subject);
    let z = (uloq - mu) / 0.7;
    // Independent oracle: quadrature normal CDF from `mantra-reference`.
    let upper_tail = -(1.0 - reference_normal_cdf(z)).ln();
    let lower_tail = -reference_normal_cdf(z).ln();
    let nll = nll_of(&plan, &subject).unwrap();
    assert!((nll - upper_tail).abs() < 1e-9, "{nll} vs {upper_tail}");
    assert!(
        (nll - lower_tail).abs() > 1e-3,
        "a right-censored record must not be scored with the lower tail"
    );
}

#[test]
fn an_interval_censored_record_scores_the_mass_between_its_limits() {
    let plan = normal_plan(0.7);
    let (lloq, uloq) = (0.4, 1.9);
    let subject = subject_with(json!({"kind": "censored_observation",
                                      "direction": "interval", "lloq": lloq, "uloq": uloq}));
    let mu = prediction_of(&plan, &subject);
    let mass = reference_normal_cdf((uloq - mu) / 0.7) - reference_normal_cdf((lloq - mu) / 0.7);
    let nll = nll_of(&plan, &subject).unwrap();
    assert!((nll + mass.ln()).abs() < 1e-9, "{nll} vs {}", -mass.ln());
}

#[test]
fn a_left_record_without_a_direction_still_scores_the_lower_tail() {
    let plan = normal_plan(0.7);
    let subject = subject_with(json!({"kind": "censored_observation", "lloq": 0.8}));
    let mu = prediction_of(&plan, &subject);
    let expected = -reference_normal_cdf((0.8 - mu) / 0.7).ln();
    assert!((nll_of(&plan, &subject).unwrap() - expected).abs() < 1e-9);
}

#[test]
fn exponential_tte_right_censors_at_uloq_and_has_no_left_branch() {
    let plan = plan_with(json!({"kind": "exponential_tte"}), None);
    let right = subject_with(json!({"kind": "censored_observation",
                                    "direction": "right", "uloq": 3.0}));
    let hazard = prediction_of(&plan, &right);
    let nll = nll_of(&plan, &right).unwrap();
    assert!((nll - hazard * 3.0).abs() < 1e-12, "-ln S(t) = h t");

    // The former `lloq`-as-right-censor spelling is no longer valid: a left record has no branch.
    let left = subject_with(json!({"kind": "censored_observation", "lloq": 3.0}));
    let error = nll_of(&plan, &left).unwrap_err().to_string();
    assert!(error.contains("left-censored"), "{error}");
}

#[test]
fn the_builtin_gaussian_errors_reject_right_and_interval_records() {
    let plan = plan_with(
        json!({"kind": "additive_normal", "sigma_add": "SIG"}),
        Some(("SIG", 0.5)),
    );
    for observation in [
        json!({"kind": "censored_observation", "direction": "right", "uloq": 1.0}),
        json!({"kind": "censored_observation", "direction": "interval",
               "lloq": 0.5, "uloq": 1.0}),
    ] {
        let subject = subject_with(observation);
        // Silently skipping the record would leave a finite objective; it must be an error.
        let error = nll_of(&plan, &subject).unwrap_err().to_string();
        assert!(error.contains("normal"), "{error}");
    }
    let left = subject_with(json!({"kind": "censored_observation", "lloq": 1.0}));
    assert!(nll_of(&plan, &left).unwrap().is_finite());
}

#[test]
fn a_family_without_a_cdf_rejects_every_direction_by_name() {
    // `skew_normal` is a permanent, documented gap (its CDF needs Owen's T, a different special
    // function from the regularized incomplete gamma/beta that closed this gap for `gamma` and
    // most other families in issue #82 stage 8) -- not `gamma` itself, which now has one.
    let plan = plan_with(
        json!({"kind": "distribution", "family": "skew_normal",
               "parameters": {"xi": {"prediction": {"link": "identity"}},
                              "omega": {"residual": {"id": "SHAPE"}},
                              "alpha": {"constant": {"value": 0.0}}}}),
        Some(("SHAPE", 2.0)),
    );
    for (observation, direction) in [
        (json!({"kind": "censored_observation", "lloq": 1.0}), "left"),
        (
            json!({"kind": "censored_observation", "direction": "right", "uloq": 1.0}),
            "right",
        ),
        (
            json!({"kind": "censored_observation", "direction": "interval",
                   "lloq": 0.5, "uloq": 1.0}),
            "interval",
        ),
    ] {
        let error = nll_of(&plan, &subject_with(observation))
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("{direction}-censored")), "{error}");
    }
}

fn censored_fraction(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicates: usize,
) -> (f64, Vec<mantra_engine::SimulatedRecord>) {
    let config = SimulationConfig {
        seed: 4242,
        replicates,
        with_random_effects: false,
        ..SimulationConfig::default()
    };
    let mut censored = 0usize;
    let mut sample = Vec::new();
    for replicate in 0..replicates {
        let records = simulate_subject_stochastic(plan, subject, replicate, &config).unwrap();
        let record = records.last().unwrap().clone();
        if record.record_state == mantra_engine::PredictionRecordState::Censored {
            censored += 1;
        }
        if replicate < 3 {
            sample.push(record);
        }
    }
    (censored as f64 / replicates as f64, sample)
}

#[test]
fn simulated_right_censoring_follows_the_survival_function() {
    // Event times are Exponential(hazard = prediction); the record is right-censored at `c`, so a
    // draw beyond `c` is censored with probability S(c) = exp(-h c). Choosing `c = 1 / h` makes
    // that e^-1 = 0.368. A left-only rule (`draw < lloq`) would never censor a right record.
    let plan = plan_with(json!({"kind": "exponential_tte"}), None);
    let probe = subject_with(json!({"kind": "censored_observation",
                                    "direction": "right", "uloq": 1.0}));
    let hazard = prediction_of(&plan, &probe);
    let c = 1.0 / hazard;
    let subject = subject_with(json!({"kind": "censored_observation",
                                      "direction": "right", "uloq": c}));
    let n = 4000;
    let (fraction, sample) = censored_fraction(&plan, &subject, n);
    let expected = (-1.0f64).exp();
    let sd = (expected * (1.0 - expected) / n as f64).sqrt();
    assert!(
        (fraction - expected).abs() < 4.0 * sd,
        "censored fraction {fraction} vs S(c) = {expected}"
    );
    for record in &sample {
        assert_eq!(record.uloq, Some(c), "the limit travels with the record");
        assert_eq!(record.lloq, None);
    }
}

#[test]
fn simulated_left_and_interval_censoring_follow_their_regions() {
    let plan = normal_plan(1.0);
    let probe = subject_with(json!({"kind": "censored_observation", "lloq": 1.0}));
    let mu = prediction_of(&plan, &probe);
    let n = 4000;

    let left = subject_with(json!({"kind": "censored_observation", "lloq": mu}));
    let (fraction, _) = censored_fraction(&plan, &left, n);
    let sd = (0.25f64 / n as f64).sqrt();
    assert!(
        (fraction - 0.5).abs() < 4.0 * sd,
        "left fraction {fraction}"
    );

    let interval = subject_with(
        json!({"kind": "censored_observation", "direction": "interval",
                                       "lloq": mu - 1.0, "uloq": mu + 1.0}),
    );
    let expected = reference_normal_cdf(1.0) - reference_normal_cdf(-1.0);
    let (fraction, _) = censored_fraction(&plan, &interval, n);
    let sd = (expected * (1.0 - expected) / n as f64).sqrt();
    assert!(
        (fraction - expected).abs() < 4.0 * sd,
        "interval fraction {fraction} vs {expected}"
    );
}

#[test]
fn the_censoring_constructors_agree_with_the_wire_form() {
    let wire: EventKind =
        serde_json::from_value(json!({"kind": "censored_observation", "lloq": 0.1})).unwrap();
    assert_eq!(wire, EventKind::left_censored(0.1));
    let wire: EventKind = serde_json::from_value(
        json!({"kind": "censored_observation", "direction": "right", "uloq": 2.0}),
    )
    .unwrap();
    assert_eq!(wire, EventKind::right_censored(2.0));
}
