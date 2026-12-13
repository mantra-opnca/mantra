//! Issue #293, milestone M5: the segmented occasion fit. Under the mixture it reaches a stationary
//! point of `SegmentedIovMixtureLaplace` whose exact Hessian is positive definite there, and the
//! uncertainty is that Hessian's inverse. Under the profile it alternates selection and fit and
//! stops when a selection repeats. What it does not read is refused by name.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::segmentation::{
    CandidateRecordKind, CandidateRule, SegmentationAnalysis, SegmentationRequest,
    SegmentationSupport, SEGMENTATION_REQUEST_SCHEMA,
};
use mantra_fit::segmented_fit::{fit_segmented, SegmentationTreatment, SegmentedFitConfig};
use mantra_fit::{AnyFitConfig, FitConfig, LatentStructureSettings, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::json;

fn plan(law: serde_json::Value) -> ExecutableModelPlan {
    plan_with(1, law)
}

fn plan_with(max_breakpoints: u32, law: serde_json::Value) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-fit-test",
            "parameters": [
                {"id": "CL", "value": 3.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 15.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.5, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.05]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.1]], "level": {"inferred_occasion": {
                    "max_breakpoints": max_breakpoints,
                    "count_law": law,
                    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                    "inadmissible_count": "error"
                }}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Ten subjects, IV doses at 0 and 24 h, four samples after each. Clearance differs between
/// subjects and, for every other subject, changes at the second dose.
fn population() -> SegmentedPopulation {
    population_with_shift(0.6)
}

/// [`population`] with every other subject's log clearance shifted by `shift` at the second dose.
fn population_with_shift(change: f64) -> SegmentedPopulation {
    let mut records = Vec::new();
    let eta = [-0.2, 0.1, 0.25, -0.1, 0.0, 0.15, -0.25, 0.05, 0.2, -0.05];
    let noise = [0.06, -0.04, 0.02, -0.07, 0.05, -0.01, 0.03, -0.05];
    let mut n = 0;
    for (subject, &e) in eta.iter().enumerate() {
        let id = mantra_types::SubjectId(format!("s{subject:02}"));
        let mut push = |time: f64, event: EventKind| {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: id.clone(),
                time,
                order: None,
                source_row: records.len(),
                event,
            });
        };
        let mut amount = 0.0;
        let mut last = 0.0;
        for dose in [0.0, 24.0] {
            let shift = if subject % 2 == 0 && dose > 0.0 {
                change
            } else {
                0.0
            };
            let k = 4.0 * mantra_types::math::exp(e + shift) / 20.0;
            push(
                dose,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            );
            amount = amount
                * mantra_types::math::exp(-(dose - last) * 4.0 * mantra_types::math::exp(e) / 20.0)
                + 100.0;
            last = dose;
            for dt in [1.0, 3.0, 8.0, 16.0] {
                let value =
                    amount / 20.0 * mantra_types::math::exp(-k * dt) + noise[n % noise.len()];
                n += 1;
                push(dose + dt, EventKind::Observation { value });
            }
        }
    }
    compile_events(&records).unwrap()
}

fn request(analysis: SegmentationAnalysis) -> SegmentationRequest {
    SegmentationRequest {
        schema_version: SEGMENTATION_REQUEST_SCHEMA.into(),
        support: SegmentationSupport {
            candidates: CandidateRule::BeforeRecords {
                kinds: vec![CandidateRecordKind::Dose],
            },
            min_records_per_segment: 2,
            min_included_observations_per_segment: 1,
            min_cut_separation: None,
            window: None,
            max_configurations: 10,
        },
        analysis,
    }
}

fn config(analysis: SegmentationAnalysis) -> SegmentedFitConfig {
    SegmentedFitConfig {
        fit: FitConfig {
            max_iterations: 80,
            gradient_tolerance: 1e-6,
            ..FitConfig::default()
        },
        request: request(analysis),
    }
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    }
}

#[test]
fn the_mixture_fit_reaches_a_minimum_with_a_qualified_uncertainty() {
    let initial = plan(json!({"kind": "truncated_categorical", "initial": [0.5, 0.5]}));
    let population = population();
    let config = config(SegmentationAnalysis::Mixture);
    let fit = fit_segmented(&initial, &population, &policy(), &config).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    assert_eq!(fit.objective_name, "SegmentedIovMixtureLaplace");
    assert_eq!(
        fit.segmentation_treatment,
        SegmentationTreatment::MarginalizedByExactEnumeration
    );
    // Every accepted step decreased the objective.
    let accepted: Vec<f64> = fit
        .iterations
        .iter()
        .filter(|i| i.rejection_reason.is_none())
        .map(|i| i.objective)
        .collect();
    assert!(accepted.windows(2).all(|w| w[1] <= w[0] + 1e-12));
    // The subjects whose clearance changed carry more posterior mass on a change.
    let posterior_k1: Vec<f64> = fit
        .report
        .subjects
        .iter()
        .map(|s| s.posterior_by_count[1])
        .collect();
    let changed: f64 = posterior_k1.iter().step_by(2).sum::<f64>() / 5.0;
    let unchanged: f64 = posterior_k1.iter().skip(1).step_by(2).sum::<f64>() / 5.0;
    assert!(changed > unchanged, "{posterior_k1:?}");
    // Pi is informed here: no block is named as collapsed.
    assert!(
        !fit.boundary_diagnostics
            .iter()
            .any(|d| d.contains("negligible information")),
        "{:?}",
        fit.boundary_diagnostics
    );
    // The uncertainty: the inverse of the objective's observed Hessian, qualified at a minimum.
    let package = mantra_model::ModelPackage {
        scientific_model: fit.model.clone(),
        ..load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": initial.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
    };
    let report = mantra_fit::segmented_fit::estimate_segmented_uncertainty(
        &package,
        &fit,
        &population,
        &policy(),
    )
    .unwrap();
    assert!(report.qualification.qualified, "{:?}", report.qualification);
    assert_eq!(report.coordinates.len(), report.standard_errors.len());
    assert!(report
        .coordinates
        .last()
        .unwrap()
        .starts_with("segment_count_log_ratio_0_vs_1"));
    assert!(report
        .standard_errors
        .iter()
        .all(|se| se.is_finite() && *se > 0.0));
}

#[test]
fn the_profile_fit_alternates_until_a_selection_repeats() {
    let initial = plan(json!({"kind": "fixed", "probabilities": [0.5, 0.5]}));
    let population = population();
    let fit = fit_segmented(
        &initial,
        &population,
        &policy(),
        &config(SegmentationAnalysis::ProfileMap { max_rounds: 5 }),
    )
    .unwrap();
    assert_eq!(fit.objective_name, "SegmentedIovProfileMap");
    assert_eq!(
        fit.segmentation_treatment,
        SegmentationTreatment::SelectedAtEstimate
    );
    let profile = fit.profile.as_ref().unwrap();
    assert_eq!(profile.stop, "selection_repeated", "{profile:?}");
    assert!(profile.rounds.last().unwrap().changed_subjects.is_empty());
    // Its objective is the report's profile objective at the estimate.
    assert!(
        (fit.objective - fit.report.profile_objective).abs() < 1e-6 * fit.objective.abs().max(1.0)
    );
    // No uncertainty is taken from a selection.
    let package = load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": fit.model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package;
    let error = mantra_fit::segmented_fit::estimate_segmented_uncertainty(
        &package,
        &fit,
        &population,
        &policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("not a marginal uncertainty"), "{error}");
}

#[test]
fn what_the_segmented_fit_does_not_read_is_refused() {
    let segmented = plan(json!({"kind": "fixed", "probabilities": [0.5, 0.5]}));
    let with_request = FitConfig {
        segmentation: Some(Box::new(request(SegmentationAnalysis::Mixture))),
        ..FitConfig::default()
    };
    let resolve = |optimizer, plan: &ExecutableModelPlan, config: &FitConfig| {
        AnyFitConfig::resolve(
            optimizer,
            plan,
            &RuntimePolicy::default(),
            config,
            &LatentStructureSettings::default(),
        )
    };
    assert!(matches!(
        resolve(OptimizerKind::Rtr, &segmented, &with_request).unwrap(),
        AnyFitConfig::SegmentedOccasion { .. }
    ));
    let error = resolve(OptimizerKind::Bfgs, &segmented, &with_request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not fit a segmented"), "{error}");
    let error = resolve(OptimizerKind::Rtr, &segmented, &FitConfig::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("--segmentation-request"), "{error}");
    let single = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = resolve(OptimizerKind::Rtr, &single, &with_request)
        .unwrap_err()
        .to_string();
    assert!(error.contains("inferred_occasion block"), "{error}");
}

/// Twelve subjects, IV doses at 0, 24, 48 and 72 h, three samples after each. Half change
/// clearance once, at the dose at 48 h; none changes twice or three times. The subjects differ by
/// more than a change moves one (a between-subject variance near 0.2 against a change of 0.4), so
/// `Omega` is not on its own boundary.
fn population_with_at_most_one_change() -> SegmentedPopulation {
    let mut records = Vec::new();
    let eta = [
        -0.6, 0.3, 0.75, -0.3, 0.0, 0.45, -0.75, 0.15, 0.6, -0.15, 0.36, -0.45,
    ];
    let noise = [0.04, -0.03, 0.02, -0.05, 0.03, -0.01, 0.02, -0.04, 0.01];
    let mut n = 0;
    for (subject, &e) in eta.iter().enumerate() {
        let id = mantra_types::SubjectId(format!("s{subject:02}"));
        let mut push = |time: f64, event: EventKind| {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: id.clone(),
                time,
                order: None,
                source_row: records.len(),
                event,
            });
        };
        let mut amount = 0.0_f64;
        let mut last = 0.0;
        let mut rate = 0.0;
        for dose in [0.0, 24.0, 48.0, 72.0] {
            amount *= mantra_types::math::exp(-(dose - last) * rate);
            let shift = if subject % 2 == 0 && dose >= 48.0 {
                0.4
            } else {
                0.0
            };
            rate = 4.0 * mantra_types::math::exp(e + shift) / 20.0;
            push(
                dose,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            );
            amount += 100.0;
            last = dose;
            for dt in [1.0, 6.0, 20.0] {
                let value =
                    amount / 20.0 * mantra_types::math::exp(-rate * dt) + noise[n % noise.len()];
                n += 1;
                push(dose + dt, EventKind::Observation { value });
            }
        }
    }
    compile_events(&records).unwrap()
}

/// A count the data do not support takes no mass: the fitted law converges on the face of its
/// simplex that holds it at zero, with a non-negative KKT derivative, where the additive-log-ratio
/// chart alone moved the probability towards zero for the whole budget.
#[test]
fn a_fitted_count_law_converges_on_a_face_with_its_kkt_condition() {
    let initial = plan_with(
        3,
        json!({"kind": "truncated_categorical", "initial": [0.25, 0.25, 0.25, 0.25]}),
    );
    let population = population_with_at_most_one_change();
    let config = SegmentedFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-6,
            ..FitConfig::default()
        },
        request: request(SegmentationAnalysis::Mixture),
    };
    let fit = fit_segmented(&initial, &population, &policy(), &config).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let face = fit.count_law_face.as_ref().expect("the law reached a face");
    assert_eq!(face.kkt, "satisfied");
    assert!(!face.held_at_zero.is_empty());
    for held in &face.held_at_zero {
        // Non-negative to the rounding of the per-count terms (`1e-8` per subject).
        assert!(
            held.kkt_derivative.unwrap() >= -1e-8 * 12.0,
            "K = {} would lower the objective: {face:?}",
            held.count
        );
    }
    assert!(face.episodes.len() >= 2, "{face:?}");
    assert_eq!(face.episodes[0].stop, "support_changed");
    // The fitted model holds the zero, and the diagnostic names the face.
    let law = &fit.model.random_effects[1].level;
    let text = serde_json::to_string(law).unwrap();
    assert!(text.contains("0.0"), "{text}");
    assert!(fit
        .boundary_diagnostics
        .iter()
        .any(|d| d.contains("on a face of its simplex")));
    // The posterior over a held count is zero for every subject.
    for subject in &fit.report.subjects {
        for held in &face.held_at_zero {
            assert_eq!(subject.posterior_by_count[held.count], 0.0);
        }
    }
}

/// Issue #293 (#278's rule): with no change in any subject, Pi goes to zero, and the fit names its
/// coordinate as uninformed by the objective's empirical information in chart units, whatever the
/// number it stopped at.
#[test]
fn a_collapsing_pi_is_named_by_the_objectives_empirical_information() {
    let initial = plan(json!({"kind": "fixed", "probabilities": [0.5, 0.5]}));
    let population = population_with_shift(0.0);
    let config = config(SegmentationAnalysis::Mixture);
    let fit = fit_segmented(&initial, &population, &policy(), &config).unwrap();
    let pi = fit
        .model
        .random_effects
        .iter()
        .find(|b| b.id.0 == "IOV")
        .unwrap()
        .covariance[0][0];
    assert!(pi < 1e-3, "Pi {pi}");
    let named: Vec<&String> = fit
        .boundary_diagnostics
        .iter()
        .filter(|d| d.contains("negligible information"))
        .collect();
    assert_eq!(named.len(), 1, "{:?}", fit.boundary_diagnostics);
    assert!(
        named[0].contains("the Pi block (pi_log_cholesky_0_0)"),
        "{}",
        named[0]
    );
    assert!(named[0].contains("SegmentedIovMixtureLaplace"));
}
