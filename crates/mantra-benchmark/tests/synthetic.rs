//! Synthetic benchmark data (issue #86): one frozen cohort, a recorded truth separate from the
//! fitted model, an explicit start, and a local identifiability check before any timing.

use mantra_benchmark::preflight::PreflightVerdict;
use mantra_benchmark::synthetic::{generate, GenerateInputs, SyntheticError};
use mantra_benchmark::*;
use mantra_engine::LatentStructure;
use serde_json::json;

mod support;
use support::*;

fn spec(extra: serde_json::Value) -> SyntheticSpec {
    let mut document = json!({
        "subjects": 14,
        "random_effects": true,
        "residual_noise": true
    });
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    serde_json::from_value(document).unwrap()
}

fn inputs<'a>(fixture: &'a Fixture, spec: &'a SyntheticSpec, seed: u64) -> GenerateInputs<'a> {
    GenerateInputs {
        spec,
        seed,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::SingleLevel,
    }
}

#[test]
fn the_cohort_is_a_function_of_the_seed_alone() {
    let fixture = fixture();
    let spec = spec(json!({}));
    let first = generate(inputs(&fixture, &spec, 11)).unwrap();
    let again = generate(inputs(&fixture, &spec, 11)).unwrap();
    let other = generate(inputs(&fixture, &spec, 12)).unwrap();
    assert_eq!(
        first.record.cohort_fingerprint,
        again.record.cohort_fingerprint
    );
    assert_ne!(
        first.record.cohort_fingerprint,
        other.record.cohort_fingerprint
    );
    assert_eq!(first.population, again.population);
    // Replicated to the requested count under unique ids, every template subject represented.
    assert_eq!(first.population.subjects.len(), 14);
    let ids: std::collections::BTreeSet<_> = first
        .population
        .subjects
        .iter()
        .map(|s| &s.subject)
        .collect();
    assert_eq!(ids.len(), 14);
    assert_eq!(
        first.record.template_subjects,
        fixture.population.subjects.len()
    );
    assert_eq!(first.record.replication.len(), 14);
    // The template's observation values were not copied.
    let template_values: Vec<f64> = fixture
        .population
        .subjects
        .iter()
        .flat_map(|s| s.events.iter())
        .filter_map(|e| match &e.event {
            mantra_data::EventKind::Observation { value } => Some(*value),
            _ => None,
        })
        .collect();
    let generated_values: Vec<f64> = first
        .population
        .subjects
        .iter()
        .flat_map(|s| s.events.iter())
        .filter_map(|e| match &e.event {
            mantra_data::EventKind::Observation { value } => Some(*value),
            _ => None,
        })
        .collect();
    assert!(generated_values
        .iter()
        .all(|v| !template_values.contains(v)));
}

#[test]
fn the_cohort_does_not_depend_on_threads_or_arm_order() {
    let fixture = fixture();
    let spec = spec(json!({"allow_unverified_identifiability": true}));
    let report_of = |threads: serde_json::Value, order: &str| {
        let request = request(json!({
            "threads": threads, "arm_order": order, "budget": {"attempted_iterations": 1},
            "data": {"mode": "synthetic", "subjects": 14, "random_effects": true, "residual_noise": true,
                     "allow_unverified_identifiability": true}
        }));
        let mut policy = fixture.policy.clone();
        policy.num_threads = None;
        let synthetic = generate(GenerateInputs {
            policy: &policy,
            ..inputs(&fixture, &spec, request.seed)
        })
        .unwrap();
        synthetic.record.cohort_fingerprint
    };
    assert_eq!(
        report_of(json!([1]), "as_listed"),
        report_of(json!([2, 1]), "rotated_by_repeat")
    );
}

#[test]
fn a_residual_noise_multiplier_changes_the_generating_copy_and_never_the_fitted_model() {
    let fixture = fixture();
    let plain = generate(inputs(&fixture, &spec(json!({})), 5)).unwrap();
    let noisy = generate(inputs(
        &fixture,
        &spec(json!({"residual_noise_multiplier": 2.0})),
        5,
    ))
    .unwrap();
    let fitted = fixture.plan.residual_parameter_values();
    // The fits start from the supplied model's own residual parameters...
    assert_eq!(noisy.record.fitted_residual_parameters, fitted);
    assert_eq!(noisy.start_plan.residual_parameter_values(), fitted);
    assert_eq!(noisy.record.start_model_hash, plain.record.start_model_hash);
    // ...while the generating copy carries the multiplier, recorded there.
    for ((_, generative), (_, truth)) in noisy
        .record
        .generative_residual_parameters
        .iter()
        .zip(&fitted)
    {
        assert!((generative / truth - 2.0).abs() < 1e-12);
    }
    assert_eq!(noisy.record.residual_noise_multiplier, 2.0);
    assert_ne!(
        noisy.record.generative_model_hash,
        plain.record.generative_model_hash
    );
    assert_eq!(noisy.record.truth_model_hash, plain.record.truth_model_hash);
    assert_ne!(
        noisy.record.cohort_fingerprint,
        plain.record.cohort_fingerprint
    );
    // The supplied plan itself is untouched.
    assert_eq!(fixture.plan.residual_parameter_values(), fitted);
    // A multiplier with no noise to scale is refused by name.
    let error = generate(inputs(
        &fixture,
        &spec(json!({"residual_noise": false, "residual_noise_multiplier": 2.0})),
        5,
    ))
    .err()
    .unwrap();
    assert!(
        matches!(error, SyntheticError::Refused(r) if r.code == "residual_noise_multiplier_without_noise")
    );
}

#[test]
fn a_start_perturbation_is_declared_in_chart_coordinates_and_recorded_apart_from_the_truth() {
    let fixture = fixture();
    let perturbed = spec(json!({"start": {"source": "perturbation", "seed": 3,
        "magnitudes": {"fixed": 0.2, "residual": 0.1, "omega": 0.05}}}));
    let first = generate(inputs(&fixture, &perturbed, 5)).unwrap();
    let again = generate(inputs(&fixture, &perturbed, 5)).unwrap();
    assert_eq!(first.record.start, again.record.start);
    assert_eq!(first.record.start.source, "perturbation");
    assert_eq!(first.record.start.seed, Some(3));
    assert!(first
        .record
        .start
        .coordinates
        .iter()
        .any(|c| c.displacement != 0.0));
    assert!(first
        .record
        .start
        .coordinates
        .iter()
        .all(|c| (c.start - c.truth - c.displacement).abs() < 1e-15));
    // The cohort is generated at the truth: the same as under the model start.
    let model_start = generate(inputs(&fixture, &spec(json!({})), 5)).unwrap();
    assert_eq!(
        first.record.cohort_fingerprint,
        model_start.record.cohort_fingerprint
    );
    assert_ne!(
        first.record.start_model_hash,
        model_start.record.start_model_hash
    );
    // A coordinate without a declared scale is refused by name, never perturbed silently.
    let missing =
        spec(json!({"start": {"source": "perturbation", "seed": 3, "magnitudes": {"fixed": 0.2}}}));
    let error = generate(inputs(&fixture, &missing, 5)).err().unwrap();
    assert!(
        matches!(error, SyntheticError::Refused(r) if r.code == "start_perturbation_missing_scale")
    );
    let unknown = spec(json!({"start": {"source": "perturbation", "seed": 3,
        "magnitudes": {"fixed": 0.2, "residual": 0.1, "omega": 0.1, "CLL": 1.0}}}));
    let error = generate(inputs(&fixture, &unknown, 5)).err().unwrap();
    assert!(
        matches!(error, SyntheticError::Refused(r) if r.code == "start_perturbation_unknown_key")
    );
}

#[test]
fn a_full_rank_design_reports_its_operator_chart_rank_rule_and_every_free_coordinate() {
    let fixture = fixture();
    let spec = spec(json!({"subjects": 24}));
    let request = request(json!({}));
    let prepared = prepare_synthetic(SyntheticSource {
        request: &request,
        spec: &spec,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::SingleLevel,
        objective: "LaplaceContinuous",
        objective_supported: true,
    })
    .unwrap_or_else(|refused| panic!("{:?}", refused.refusals));
    let record = prepared.preflight.unwrap();
    assert!(record.labelled_identifiable, "{record:#?}");
    assert_eq!(record.operator, "laplace_expected_score_information");
    assert_eq!(record.objective, "LaplaceContinuous");
    assert_eq!(record.rank_cutoff_relative, 1e-10);
    let declaration = record.declaration.unwrap();
    assert_eq!(declaration.regularization, 0.0, "unridged");
    assert!(!declaration.chart.is_empty() && !declaration.expectation.is_empty());
    assert!(!declaration.random_effect_treatment.is_empty());
    assert_eq!(declaration.stochastic.unwrap().seed, record.seed);
    // CL, V, Ka; SIGMA_ADD, SIGMA_PROP; a dense 3x3 Omega's six log-Cholesky coordinates.
    assert_eq!(
        record.free_coordinates.len(),
        11,
        "{:?}",
        record.free_coordinates
    );
    assert_eq!(record.spectrum.unwrap().null_dimension, 0);
    assert!(record
        .statement
        .contains("not a guarantee of global or practical identifiability"));
}

#[test]
fn a_rank_deficient_design_fails_the_unridged_preflight_by_name_before_any_timing() {
    let fixture = fixture_with_unused_parameter();
    let spec = spec(json!({"subjects": 24}));
    let request = request(json!({}));
    let refused = prepare_synthetic(SyntheticSource {
        request: &request,
        spec: &spec,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::SingleLevel,
        objective: "LaplaceContinuous",
        objective_supported: true,
    });
    let refused = match refused {
        Err(refused) => refused,
        Ok(prepared) => panic!("{:#?}", prepared.preflight),
    };
    assert_eq!(refused.refusals[0].code, "synthetic_design_rank_deficient");
    let record = refused.preflight.unwrap();
    assert_eq!(record.verdict, PreflightVerdict::RankDeficient);
    assert!(!record.labelled_identifiable);
    assert!(record.spectrum.unwrap().null_dimension >= 1);
    assert!(record.free_coordinates.iter().any(|c| c.contains("UNUSED")));
    assert!(refused.data.unwrap().synthetic.is_some());
}

#[test]
fn a_held_coordinate_is_listed_and_left_out_of_the_rank_test() {
    let fixture = fixture_with_unused_parameter();
    // Holding the unused parameter removes the null the check would otherwise find.
    let held = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::Parameter {
            id: mantra_types::SemanticId("UNUSED".into()),
        },
    ]);
    let resolved = mantra_model::held::resolve_held_parameters(&fixture.plan.model, &held).unwrap();
    let plan = fixture.plan.with_held_parameters(&resolved).unwrap();
    let spec = spec(json!({"subjects": 24}));
    let request = request(json!({}));
    let prepared = prepare_synthetic(SyntheticSource {
        request: &request,
        spec: &spec,
        template: &fixture.document,
        truth_plan: &plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::SingleLevel,
        objective: "LaplaceContinuous",
        objective_supported: true,
    })
    .unwrap_or_else(|refused| panic!("{:?}", refused.refusals));
    let record = prepared.preflight.unwrap();
    assert!(record.labelled_identifiable);
    assert!(record.held.is_some());
    assert!(record
        .free_coordinates
        .iter()
        .all(|c| !c.contains("UNUSED")));
    assert_eq!(record.free_coordinates.len(), 11);
}

#[test]
fn an_unsupported_objective_is_unverified_unless_the_request_allows_it() {
    let fixture = fixture();
    let request = request(json!({}));
    for (allow, expect_refusal) in [(false, true), (true, false)] {
        let spec = spec(json!({"allow_unverified_identifiability": allow}));
        let outcome = prepare_synthetic(SyntheticSource {
            request: &request,
            spec: &spec,
            template: &fixture.document,
            truth_plan: &fixture.plan,
            start_package_plan: None,
            policy: &fixture.policy,
            structure: LatentStructure::SingleLevel,
            objective: "AdaptiveGaussHermiteContinuous",
            objective_supported: false,
        });
        match (outcome, expect_refusal) {
            (Err(refused), true) => {
                assert_eq!(
                    refused.refusals[0].code,
                    "synthetic_identifiability_unverified"
                );
                assert_eq!(
                    refused.preflight.unwrap().verdict,
                    PreflightVerdict::Unsupported
                );
            }
            (Ok(prepared), false) => {
                let record = prepared.preflight.unwrap();
                assert_eq!(record.verdict, PreflightVerdict::Unsupported);
                assert!(!record.labelled_identifiable);
            }
            _ => panic!("allow = {allow}"),
        }
    }
}

#[test]
fn a_group_level_plan_cannot_be_replicated_for_a_synthetic_cohort() {
    let fixture = fixture();
    let spec = spec(json!({}));
    let error = generate(GenerateInputs {
        structure: LatentStructure::Group,
        ..inputs(&fixture, &spec, 1)
    })
    .err()
    .unwrap();
    assert!(
        matches!(error, SyntheticError::Refused(r) if r.code == "synthetic_group_level_not_supported")
    );
}

#[test]
fn an_unusable_cohort_fills_every_slot_with_its_reason_and_gives_no_speedup() {
    let fixture = fixture();
    let request = request(json!({"threads": [1, 2], "repeats": 2}));
    let mut prepared = prepared(&fixture, 4);
    prepared.unusable_reason =
        Some("synthetic_simulation_failed: 3 of 14 simulation tasks failed".into());
    let report = run(&request, &prepared);
    assert_eq!(report.arms.len(), 4);
    for arm in &report.arms {
        assert_eq!(arm.status, ArmStatus::Failed);
        assert!(arm
            .reason
            .as_deref()
            .unwrap()
            .starts_with("synthetic_simulation_failed"));
        assert!(arm.attempts.is_none() && arm.setup_seconds.is_none());
    }
    assert_eq!(report.status, ReportStatus::NoUsableComparison);
    assert!(!report.usable());
    let summary = report.summary.unwrap();
    assert!(summary
        .per_threads
        .iter()
        .all(|row| row.speedup_vs_one_thread.is_none()));
}

#[test]
fn failed_simulation_tasks_stay_in_the_report_and_make_every_arm_unusable() {
    // An Omega this large drives every subject's individual parameter non-finite.
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    document["scientific_model"]["random_effects"][0]["covariance"] =
        json!([[1e8, 0.0, 0.0], [0.0, 1e8, 0.0], [0.0, 0.0, 1e8]]);
    let fixture = fixture_from(&serde_json::to_vec(&document).unwrap());
    let spec = spec(json!({"subjects": 10}));
    let request = request(json!({
        "threads": [1, 2],
        "data": {"mode": "synthetic", "subjects": 10, "random_effects": true, "residual_noise": true}
    }));
    let synthetic = prepare_synthetic(SyntheticSource {
        request: &request,
        spec: &spec,
        template: &fixture.document,
        truth_plan: &fixture.plan,
        start_package_plan: None,
        policy: &fixture.policy,
        structure: LatentStructure::SingleLevel,
        objective: "LaplaceContinuous",
        objective_supported: true,
    })
    .unwrap_or_else(|refused| panic!("{:?}", refused.refusals));
    let reason = synthetic.unusable_reason.clone().unwrap();
    assert!(
        reason.starts_with("synthetic_simulation_failed: 10 of 10"),
        "{reason}"
    );
    // The cohort was not shrunk to the subjects that survived, and no check was run on it.
    let record = synthetic.data.synthetic.as_ref().unwrap();
    assert_eq!(record.simulation.tasks, 10);
    assert_eq!(record.simulation.failed, 10);
    assert_eq!(record.simulation.failures.len(), 10);
    assert!(synthetic.preflight.is_none());
    // Every slot is a failed one with that reason; no speedup follows from it.
    let borrowed = Prepared {
        plan: &synthetic.start_plan,
        population: &synthetic.population,
        policy: &fixture.policy,
        digests: fixture.digests.clone(),
        data: synthetic.data.clone(),
        preflight: None,
        preparation_seconds: synthetic.preparation_seconds,
        available_parallelism: 4,
        unusable_reason: synthetic.unusable_reason.clone(),
    };
    let report = run(&request, &borrowed);
    assert_eq!(report.arms.len(), 2);
    assert!(report.arms.iter().all(
        |arm| arm.status == ArmStatus::Failed && arm.reason.as_deref() == Some(reason.as_str())
    ));
    assert_eq!(report.status, ReportStatus::NoUsableComparison);
    assert_eq!(
        report.data.unwrap().synthetic.unwrap().simulation.failed,
        10
    );
}

fn plan_with_cl(value: f64) -> mantra_model::ExecutableModelPlan {
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "CL" {
            parameter["value"] = json!(value);
        }
    }
    fixture_from(&serde_json::to_vec(&document).unwrap()).plan
}

#[test]
fn a_start_package_supplies_the_start_and_the_truth_stays_the_models() {
    let fixture = fixture();
    let package_plan = plan_with_cl(6.3);
    let spec = spec(json!({"start": {"source": "package"}}));
    let synthetic = generate(GenerateInputs {
        start_package_plan: Some(&package_plan),
        ..inputs(&fixture, &spec, 5)
    })
    .unwrap();
    assert_eq!(synthetic.record.start.source, "package");
    let cl = synthetic
        .record
        .start
        .coordinates
        .iter()
        .find(|c| c.coordinate.contains("CL"))
        .expect("CL is a fitted coordinate");
    assert!(
        (cl.truth - mantra_types::math::ln(4.2)).abs() < 1e-12 || (cl.truth - 4.2).abs() < 1e-12
    );
    assert!(cl.displacement.abs() > 0.1, "{cl:?}");
    assert!((cl.start - cl.truth - cl.displacement).abs() < 1e-15);
    // The cohort is the one generated at the model's truth.
    let model_start = generate(inputs(&fixture, &self::spec(json!({})), 5)).unwrap();
    assert_eq!(
        synthetic.record.cohort_fingerprint,
        model_start.record.cohort_fingerprint
    );
}

#[test]
fn a_start_package_is_required_and_must_share_the_models_coordinates() {
    let fixture = fixture();
    let spec = spec(json!({"start": {"source": "package"}}));
    let missing = generate(inputs(&fixture, &spec, 5)).err().unwrap();
    assert!(matches!(missing, SyntheticError::Refused(r) if r.code == "start_package_missing"));
    let other = fixture_with_unused_parameter().plan;
    let incompatible = generate(GenerateInputs {
        start_package_plan: Some(&other),
        ..inputs(&fixture, &spec, 5)
    })
    .err()
    .unwrap();
    assert!(
        matches!(incompatible, SyntheticError::Refused(r) if r.code == "start_package_incompatible")
    );
}
