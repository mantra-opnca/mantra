//! Issue #312: an information operator reads no weight from a record whose residual variance is
//! zero. Under the old `1e-24` floor the expected information at `eta = 0` weighted a sample
//! inside the absorption lag by `1e24` times its (zero) sensitivity and returned a finite matrix;
//! the first-order law's and the expected-curvature term's own checks could not fire at the floor.
//! Every one of them now refuses such a record by name, and each accepts the population once the
//! declared exclusion has removed it.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::expected_curvature::expected_curvature_information;
use mantra_engine::zero_variance::exclude_zero_variance_records;
use mantra_information::first_order_gaussian::{
    first_order_gaussian_evaluation, FirstOrderSubjectFailureCode, FirstOrderWant,
};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{expected_fim_eta_zero, FirstOrderInformationVariant};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_lag_proportional.model.json"
);
const EVENTS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/one_compartment_lag_proportional.events.json"
);

fn plan() -> ExecutableModelPlan {
    load_model_package(&std::fs::read(MODEL).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(EVENTS).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn excluded(plan: &ExecutableModelPlan) -> SegmentedPopulation {
    exclude_zero_variance_records(
        plan,
        &population(),
        RuntimePolicy::default().generic_ode_solver,
    )
    .unwrap()
    .0
}

#[test]
fn the_expected_information_at_eta_zero_refuses_a_zero_variance_record() {
    let plan = plan();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let error = expected_fim_eta_zero(&plan, &population(), 1e-6, solver).unwrap_err();
    assert!(
        error.to_string().contains("zero_residual_variance"),
        "{error}"
    );
    let information = expected_fim_eta_zero(&plan, &excluded(&plan), 1e-6, solver).unwrap();
    assert!(information
        .values
        .iter()
        .flatten()
        .all(|value| value.is_finite()));
}

#[test]
fn the_first_order_law_fails_the_subject_by_its_code() {
    let plan = plan();
    let policy = RuntimePolicy::default();
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population(),
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &policy,
    )
    .unwrap();
    assert!(evaluation.value.is_none());
    assert_eq!(evaluation.failures.len(), 3);
    assert!(evaluation
        .failures
        .iter()
        .all(|f| f.code == FirstOrderSubjectFailureCode::ZeroOrNonfiniteVariance));
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &excluded(&plan),
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &policy,
    )
    .unwrap();
    assert!(evaluation.value.is_some_and(f64::is_finite));
}

#[test]
fn the_expected_curvature_names_every_zero_variance_row() {
    let plan = plan();
    let population = population();
    let error = expected_curvature_information(
        &plan,
        &population.subjects[0],
        &[0.0, 0.0],
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("zero_residual_variance"), "{error}");
    assert!(
        error.contains("row 1 ") && error.contains("row 2 "),
        "{error}"
    );
}
