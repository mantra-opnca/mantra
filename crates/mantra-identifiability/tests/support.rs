//! Shared helpers for the identifiability integration tests.
#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_identifiability::*;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};

pub fn lineage() -> Lineage {
    Lineage {
        model_hash: "model".into(),
        event_fingerprint: "events".into(),
        request_hash: "request".into(),
        fitted_model_hash: None,
        engine_version: "test".into(),
    }
}

pub fn load(model: &str, events: &str) -> (ModelPackage, SegmentedPopulation) {
    let package: ModelPackage = serde_json::from_str(model).unwrap();
    let loaded = load_event_document(events.as_bytes()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    (package, population)
}

pub fn plan_of(package: &ModelPackage) -> ExecutableModelPlan {
    package.compile().unwrap()
}

pub fn request(operator: OperatorSpec) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PreFitDesign,
        operator,
        thresholds: ThresholdSpec::default(),
        evaluation_points: Vec::new(),
        censoring: CensoringTreatment::Reject,
        loading_display_threshold: 0.05,
        time_windows: Vec::new(),
        robustness: RobustnessSpec::default(),
        deficient_membership_threshold: 0.5,
        post_fit: PostFitSpec::default(),
        ambiguity_probe: None,
    }
}

pub fn run(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
) -> IdentifiabilityReport {
    assess(
        &plan_of(package),
        population,
        request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap()
}

/// `run`, with the named structural parameters held at their declared values (issue #61).
pub fn run_holding(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    request: &IdentifiabilityRequest,
    held_ids: &[&str],
) -> IdentifiabilityReport {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    use mantra_model::SemanticId;

    let plan = plan_of(package);
    let targets = held_ids
        .iter()
        .map(|id| HeldTarget::Parameter {
            id: SemanticId((*id).into()),
        })
        .collect();
    let held = resolve_held_parameters(&plan.model, &HeldParameterRequest::new(targets)).unwrap();
    let plan = plan.with_held_parameters(&held).unwrap();
    assess(
        &plan,
        population,
        request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap()
}
