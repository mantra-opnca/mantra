//! Issue #222: the production lower-Laplace subject terms against the independent reference
//! (`mantra_reference::lower_laplace`, which shares no algorithm: its mode, Jacobian and Fisher
//! weight are finite differences of plain predictions and variances). Each plausible wrong
//! implementation the reference carries is far from production on the same subject.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::agq::evaluate_population_with_approximation;
use mantra_engine::PredictionRecordState;
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_evaluation, FirstOrderInformationVariant, FirstOrderWant,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy,
};
use mantra_reference::lower_laplace::{
    conditional_gaussian_nll, expected_curvature_nll, Subject, Variant,
};

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

fn fixture(name: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = match name {
        "combined" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_combined.model.json"
        )
        .as_slice(),
        _ => include_bytes!(
            "../../../validation/design_information/fixtures/oral_proportional.model.json"
        )
        .as_slice(),
    };
    load(
        model,
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    )
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        ..RuntimePolicy::default()
    }
}

#[test]
fn both_terms_match_the_independent_reference_and_every_wrong_variant_misses() {
    for case in ["combined", "proportional"] {
        let (plan, population) = fixture(case);
        let expected = evaluate_population_with_approximation(
            &plan,
            &population,
            &policy(),
            MarginalApproximation::LaplaceExpectedCurvatureContinuous,
            None,
            None,
        )
        .unwrap();
        let conditional = first_order_gaussian_evaluation(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::Value,
            &policy(),
        )
        .unwrap();
        let residual = plan.endpoint_residual(0).clone();
        for subject in &population.subjects {
            let predict = |eta: &[f64]| -> Vec<f64> {
                mantra_engine::simulate_subject(
                    &plan,
                    subject,
                    eta,
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap()
                .into_iter()
                .filter(|p| p.record_state == PredictionRecordState::Observed)
                .map(|p| p.prediction)
                .collect()
            };
            let observations: Vec<f64> = subject
                .events
                .iter()
                .filter_map(|e| match e.event {
                    EventKind::Observation { value } => Some(value),
                    _ => None,
                })
                .collect();
            let variance = |_: usize, f: f64| residual.variance(f, None);
            let reference = Subject {
                observations: &observations,
                predictions: &predict,
                variance: &variance,
                omega: &plan.omega,
            };
            let got_expected = expected
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .unwrap()
                .laplace_nll;
            let got_conditional = conditional
                .subjects
                .iter()
                .find(|s| s.subject == subject.subject)
                .unwrap()
                .value;
            let want_expected = expected_curvature_nll(&reference, Variant::Correct);
            let want_conditional = conditional_gaussian_nll(&reference, Variant::Correct);
            let id = &subject.subject.0;
            assert!(
                (got_expected - want_expected).abs() < 1e-6,
                "{case} {id} expected curvature: {got_expected} vs {want_expected}"
            );
            assert!(
                (got_conditional - want_conditional).abs() < 1e-6,
                "{case} {id} conditional law: {got_conditional} vs {want_conditional}"
            );
            let wrong = [
                (
                    "weight without the variance's information",
                    got_expected,
                    expected_curvature_nll(&reference, Variant::DropVarianceInformation),
                ),
                (
                    "variance at the mode",
                    got_conditional,
                    conditional_gaussian_nll(&reference, Variant::VarianceAtMode),
                ),
                (
                    "unshifted mean",
                    got_conditional,
                    conditional_gaussian_nll(&reference, Variant::UnshiftedMean),
                ),
            ];
            for (what, got, mutant) in wrong {
                assert!(
                    (got - mutant).abs() > 1e-4,
                    "{case} {id}: production is within {} of the {what} variant",
                    (got - mutant).abs()
                );
            }
        }
    }
}
