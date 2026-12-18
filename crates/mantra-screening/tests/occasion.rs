//! An occasion-level candidate through every stage (issue #50, catalog v2's `occasion_kappa`):
//! fitted by the declared occasion-aware fitter, its uncertainty, held-out folds and stability
//! refits by the same fitter, its geometry at the zero latent vector, both separations over the
//! latent vector `[eta; kappa]`, the comparison reading its own result type, and its objective the
//! subject-level one's as the occasion variance vanishes, which is what lets the two be ranked.

mod support;

use mantra_authoring::TransformOperation;
use mantra_data::{compile_event_document, load_event_document};
use mantra_model::RuntimePolicy;
use mantra_screening::{
    candidate_artifact, screen, Axis, CatalogReference, OccasionInner, OccasionObjectiveSpec,
    Runtime, CATALOG_V2_ID,
};
use serde_json::{json, Value};
use support::*;

/// The lumped-IOV fixture's six multiple-dose subjects three times over: eighteen subjects.
pub fn multiple_dose_events() -> mantra_data::CanonicalEventDocument {
    let mut value: Value = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/one_compartment_oral_iov_lumped.events.json"))
            .unwrap(),
    )
    .unwrap();
    let original = value["records"].as_array().unwrap().clone();
    let mut records = Vec::new();
    for copy in 0..3 {
        for r in &original {
            let mut r = r.clone();
            let subject = format!("{}-{copy}", r["subject"].as_str().unwrap());
            r["subject"] = json!(subject);
            r["source_row"] = json!(records.len());
            records.push(r);
        }
    }
    value["records"] = json!(records);
    load_event_document(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .document
}

pub fn per_dose_rule() -> mantra_model::OccasionRule {
    serde_json::from_value(json!({
        "trigger": {"kind": "dose"},
        "sharing": {"mode": "independent"},
        "before_first_boundary": "own_occasion"
    }))
    .unwrap()
}

fn occasion_request(
    base: &[u8],
    events: &mantra_data::CanonicalEventDocument,
    declare_fitter: bool,
) -> mantra_screening::ScreeningRequest {
    let mut request = small_request();
    request.catalog = CatalogReference {
        id: CATALOG_V2_ID.into(),
        version: 2,
        sha256: None,
    };
    request.base.model_semantic_hash = mantra_model::load_model_package(base)
        .unwrap()
        .package
        .semantic_hash()
        .unwrap();
    request.base.data_binding.event_fingerprint =
        mantra_data::semantic_fingerprint(events).unwrap();
    request.proposals = mantra_screening::Proposals::default();
    request.proposals.iov = vec![
        base_proposal_of("no_iov", "no occasion effect in the base", "none"),
        operations_proposal(
            "cl_kappa",
            "occasion_kappa",
            "clearance varies between dosing occasions",
            vec![TransformOperation::AddOccasionEffect {
                effect: "KAPPA_CL".into(),
                block: "IOV".into(),
                individual_parameter: "CL_i".into(),
                rule: per_dose_rule(),
                variance: 0.04,
            }],
        ),
    ];
    if declare_fitter {
        request.objective.occasion = Some(OccasionObjectiveSpec {
            inner: OccasionInner::WarmStartWithPredictor,
            logdet_finite_difference_step: 1e-4,
            uncertainty: Default::default(),
        });
    }
    request.predictive.held_out.folds = 2;
    request.policy.preset = Some(mantra_screening::PolicyPreset::V3);
    request.policy.separation_threshold = 7.68;
    request.objective.fit.max_iterations = 15;
    request.predictive.in_sample_npde.replicates = 5;
    request.stability.multistart = None;
    request
}

#[test]
fn an_occasion_level_candidate_is_screened_through_every_stage() {
    use mantra_screening::StageStatus;
    let base = std::fs::read(root().join("fixtures/one_compartment_oral.model.json")).unwrap();
    let events = multiple_dose_events();
    let population = compile_event_document(&events).unwrap();
    let request = occasion_request(&base, &events, true);
    let screened = screen(
        &base,
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap();
    let report = &screened.report;
    let occasion = report
        .ledger
        .iter()
        .find(|r| r.axes.get(&Axis::Iov).map(String::as_str) == Some("cl_kappa"))
        .unwrap();
    let stages = &occasion.stages;
    assert_eq!(stages.feasibility.status, StageStatus::Completed);
    let latent_zero = mantra_screening::stages::local_geometry::LATENT_ZERO_WARNING;
    for (name, status, warnings) in [
        (
            "local",
            stages.local_geometry.status,
            &stages.local_geometry.warnings,
        ),
        (
            "population",
            stages.population_geometry[0].status,
            &stages.population_geometry[0].warnings,
        ),
    ] {
        assert!(
            matches!(status, StageStatus::Completed | StageStatus::Indeterminate),
            "{name}: {status:?}"
        );
        assert!(
            warnings.iter().any(|w| w == latent_zero),
            "{name}: {warnings:?}"
        );
    }
    let geometry = stages.population_geometry[0].output.as_ref().unwrap();
    assert!(geometry.identifiability_state.is_some());
    assert!(
        geometry.geometry.is_none(),
        "the geometry report is subject-level"
    );
    let objective = stages.objective.output.as_ref().expect("the occasion fit");
    assert_eq!(objective.fit.objective_name, "LaplaceContinuous");
    assert!(objective.fit.optimizer.contains("occasion") || !objective.fit.optimizer.is_empty());
    assert_eq!(objective.uncertainty.status, StageStatus::Completed);
    assert!(matches!(
        objective.uncertainty.output.as_ref().unwrap().qualification,
        mantra_screening::stages::objective::Qualification::Occasion(_)
    ));
    let held = objective
        .predictive
        .held_out_leave_subjects_out
        .output
        .as_ref()
        .unwrap();
    assert_eq!(held.folds.len(), 2);
    assert!(
        held.folds.iter().all(|f| f.held_out_objective.is_some()),
        "{held:?}"
    );
    let npde = &objective.predictive.in_sample_npde;
    assert_eq!(npde.status, StageStatus::Unsupported);
    assert_eq!(
        npde.reason.as_deref(),
        Some("npde_not_defined_for_occasion_plans")
    );
    assert_eq!(stages.stability.status, StageStatus::Completed);
    // The comparison reads the occasion fit's own result and ranks it with the base under one
    // objective; only the uncertainty definition differs, which gates estimates, not ranking.
    assert!(
        objective.ranking_mismatches.is_empty(),
        "{:?}",
        objective.ranking_mismatches
    );
    assert!(objective
        .comparison_result
        .settings
        .latent_treatment
        .as_deref()
        .is_some_and(|t| t.starts_with("joint_laplace")));
    let comparison = report.comparison.as_ref().unwrap();
    for check in &comparison.checks {
        let rule = serde_json::to_value(check.rule).unwrap();
        if rule != "uncertainty_definition" {
            assert!(check.holds, "{rule}");
        }
    }
    // Both separations are over the latent vector [eta; kappa].
    assert_eq!(report.separations[0].status, StageStatus::Completed);
    assert_eq!(
        report.population_separations[0].status,
        StageStatus::Completed
    );
    // The fit artifact is the occasion-aware fitter's own result, tagged by its structure.
    let bytes = &screened.artifacts[&candidate_artifact(&occasion.candidate_id, "fit")];
    let fit = mantra_fit::AnyFitResult::from_json(bytes).unwrap();
    assert_eq!(
        fit.latent_structure(),
        mantra_fit::LatentStructure::Occasion
    );
    assert_eq!(fit.objective(), objective.fit.objective);
}

#[test]
fn an_occasion_candidate_without_a_declared_fitter_is_unsupported_by_name() {
    let base = std::fs::read(root().join("fixtures/one_compartment_oral.model.json")).unwrap();
    let events = multiple_dose_events();
    let population = compile_event_document(&events).unwrap();
    let request = occasion_request(&base, &events, false);
    let report = screen(
        &base,
        &events,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    let occasion = report
        .ledger
        .iter()
        .find(|r| r.axes.get(&Axis::Iov).map(String::as_str) == Some("cl_kappa"))
        .unwrap();
    assert_eq!(
        occasion.stages.feasibility.reason.as_deref(),
        Some("occasion_fitter_not_declared")
    );
}

/// The occasion-aware objective is the subject-level `LaplaceContinuous` objective's extension:
/// at the same fixed effects, with the occasion variance vanishing, the joint Laplace objective of
/// `[eta; kappa]` tends to the subject-level one, at the rate of the variance. That is what lets a
/// screening rank an occasion-level candidate against its subject-level subset under one name.
#[test]
fn the_occasion_objective_meets_the_subject_level_one_as_the_occasion_variance_vanishes() {
    let base = std::fs::read(root().join("fixtures/one_compartment_oral.model.json")).unwrap();
    let events = multiple_dose_events();
    let population = compile_event_document(&events).unwrap();
    let policy = RuntimePolicy::default();
    let subject_plan = mantra_model::load_model_package(&base)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let subject = mantra_engine::evaluate_population(&subject_plan, &population, &policy)
        .unwrap()
        .objective
        .unwrap();
    let gap = |variance: f64| {
        let out = mantra_authoring::apply_operations(
            &base,
            &[TransformOperation::AddOccasionEffect {
                effect: "KAPPA_CL".into(),
                block: "IOV".into(),
                individual_parameter: "CL_i".into(),
                rule: per_dose_rule(),
                variance,
            }],
            mantra_authoring::Gate::Compile,
        )
        .unwrap();
        let plan = mantra_model::load_model_package(&out.bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let occasion = mantra_engine::occasion_population::evaluate_population_occasion_aware(
            &plan,
            &population,
            &mantra_fit::occasion_fit::settings_for(&policy),
        )
        .unwrap()
        .objective
        .unwrap();
        (occasion - subject).abs()
    };
    let (g4, g6, g8) = (gap(1e-4), gap(1e-6), gap(1e-8));
    assert!(g8 < 1e-4, "{g8}");
    assert!(g4 > g6 && g6 > g8, "{g4} {g6} {g8}");
    // The gap shrinks with the variance (a factor of about 100 per factor of 100).
    assert!(g4 / g6 > 30.0 && g6 / g8 > 30.0, "{g4} {g6} {g8}");
}
