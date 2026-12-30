//! The information dispatcher's refusals and the operators' input checks, each named:
//!
//! - every record state is classified, and only the observation-class states carry information;
//! - a finite-difference step that is not positive is refused before anything is evaluated;
//! - the conditional Gauss-Newton at caller-supplied modes refuses a missing mode and a mode of
//!   the wrong length rather than substituting `eta = 0`;
//! - the dispatcher refuses the three kinds it does not form (their own evaluations report them)
//!   and routes the expected-curvature Hessian to its closure;
//! - the score outer product is the same under either Laplace gradient backend;
//! - a score test at an expected-curvature null is refused by name.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use mantra_data::{
    compile_event_document, load_event_document, AnalysisProbeSide, EventKind, SegmentedPopulation,
};
use mantra_information::first_order_marginal::FirstOrderInformationVariant;
use mantra_information::linearization::LinearizationPoint;
use mantra_information::score_test::ScoreInformationForm;
use mantra_information::{
    classify_record_state, conditional_gauss_newton_at_modes, expected_fim_eta_zero,
    expected_information_omega_log_cholesky, expected_information_residual_log_positive,
    information_decomposition, subject_score_outer_product, InformationKind,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation,
    RuntimePolicy,
};
use mantra_types::{DoseAdministration, MantraError, SubjectId};

const MODEL: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/basic/fixtures/simple_population.events.json");

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_of(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn simple() -> (ExecutableModelPlan, SegmentedPopulation) {
    (plan_of(MODEL), population_of(EVENTS))
}

#[test]
fn every_record_state_is_classified_and_only_observation_classes_carry_information() {
    let cases: Vec<(EventKind, &str, bool)> = vec![
        (
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(1.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
            "dose",
            false,
        ),
        (EventKind::Observation { value: 1.0 }, "observed", true),
        (EventKind::left_censored(0.1), "censored", true),
        (
            EventKind::AggregateObservation {
                value: Some(1.0),
                direction: Default::default(),
                lloq: None,
                uloq: None,
                statistics: BTreeMap::new(),
            },
            "aggregate",
            true,
        ),
        (EventKind::MissingObservation, "missing", false),
        (
            EventKind::ExcludedObservation {
                value: Some(1.0),
                reason: "protocol".into(),
            },
            "excluded",
            false,
        ),
        (EventKind::BolusDose { amount: 1.0 }, "bolus_dose", false),
        (
            EventKind::ExtravascularDose { amount: 1.0 },
            "extravascular_dose",
            false,
        ),
        (
            EventKind::InfusionStart {
                rate: 1.0,
                administration: DoseAdministration::Iv,
            },
            "infusion_start",
            false,
        ),
        (
            EventKind::InfusionStop {
                rate: 1.0,
                administration: DoseAdministration::Iv,
            },
            "infusion_stop",
            false,
        ),
        (
            EventKind::SeriesEvent {
                series: "S".into(),
                value: None,
                missing: Some("not taken".into()),
            },
            "series_event",
            false,
        ),
        (
            EventKind::CovariateValue {
                covariate: "WT".into(),
                value: None,
                missing: Some("not taken".into()),
            },
            "covariate_value",
            false,
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: Some(70.0),
                missing: None,
            },
            "covariate_measurement",
            true,
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: None,
                missing: Some("not taken".into()),
            },
            "covariate_measurement",
            false,
        ),
        (
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
            "reset",
            false,
        ),
        (
            EventKind::StateStart { equilibrate: None },
            "state_start",
            false,
        ),
        (
            EventKind::CalendarOrigin {
                instant: "2024-01-01T00:00:00".into(),
                time_zone: "UTC".into(),
            },
            "calendar_origin",
            false,
        ),
        (
            EventKind::OccasionSwitch { group: 1 },
            "occasion_switch",
            false,
        ),
        (
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::After,
            },
            "analysis_probe",
            false,
        ),
    ];
    let mut labels = BTreeSet::new();
    for (event, label, included) in &cases {
        assert_eq!(
            classify_record_state(event),
            (*label, *included),
            "{event:?}"
        );
        labels.insert(*label);
    }
    // Every label but the covariate measurement's (one per value state) is distinct.
    assert_eq!(labels.len(), cases.len() - 1);
}

#[test]
fn a_step_that_is_not_positive_is_refused_by_every_finite_difference_operator() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    for step in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        let messages = [
            expected_fim_eta_zero(&plan, &population, step, policy.generic_ode_solver)
                .unwrap_err()
                .to_string(),
            expected_information_omega_log_cholesky(&plan, &population, &policy, step)
                .unwrap_err()
                .to_string(),
            expected_information_residual_log_positive(&plan, &population, &policy, step)
                .unwrap_err()
                .to_string(),
        ];
        for message in messages {
            assert!(
                message.contains("finite-difference step must be positive"),
                "step {step}: {message}"
            );
        }
    }
    // The same operators accept a positive step.
    assert!(expected_fim_eta_zero(&plan, &population, 1e-6, policy.generic_ode_solver).is_ok());
}

#[test]
fn caller_supplied_modes_are_never_replaced_by_eta_zero() {
    let (plan, population) = simple();
    let q = plan.eta_dimension();
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut modes: BTreeMap<SubjectId, Vec<f64>> = population
        .subjects
        .iter()
        .map(|s| (s.subject.clone(), vec![0.0; q]))
        .collect();
    // At eta = 0 for every subject the operator is the eta = 0 expected information.
    let at_zero = conditional_gauss_newton_at_modes(&plan, &population, &modes, 1e-6, solver)
        .unwrap()
        .values;
    let reference = expected_fim_eta_zero(&plan, &population, 1e-6, solver)
        .unwrap()
        .values;
    for (row, expected) in at_zero.iter().zip(&reference) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "{a} vs {b}");
        }
    }

    let first = population.subjects[0].subject.clone();
    modes.insert(first.clone(), vec![0.0; q + 1]);
    let error = conditional_gauss_newton_at_modes(&plan, &population, &modes, 1e-6, solver)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "conditional mode for subject {} has length {}, expected eta dimension {q}",
            first.0,
            q + 1
        )),
        "{error}"
    );

    modes.remove(&first);
    let error = conditional_gauss_newton_at_modes(&plan, &population, &modes, 1e-6, solver)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "no conditional mode supplied for subject {}",
            first.0
        )) && error.contains("never substitutes eta=0"),
        "{error}"
    );
}

#[test]
fn the_dispatcher_refuses_the_kinds_their_own_evaluations_report() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    let cases = [
        (
            InformationKind::FirstOrderFisherRao {
                variant: FirstOrderInformationVariant::Full,
                linearization: LinearizationPoint::ConditionalMode,
            },
            "first_order_gaussian_evaluation",
        ),
        (
            InformationKind::LaplaceExpectedScoreInformation,
            "laplace_expected_score_information",
        ),
        (
            InformationKind::PriorMomentGaussianFisherRao {
                variant: FirstOrderInformationVariant::Full,
                points_per_dimension: 3,
            },
            "gaussian_law_evaluation",
        ),
    ];
    for (kind, needle) in cases {
        match information_decomposition(kind, &plan, &population, &policy, 1e-6) {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains(needle), "{kind:?}: {message}");
                assert!(message.contains("this dispatcher"), "{message}");
            }
            other => panic!("{kind:?}: expected an Unsupported refusal, got {other:?}"),
        }
    }
    // The first-order law at eta = 0 is formed by the same dispatcher.
    let zero = information_decomposition(
        InformationKind::FirstOrderFisherRao {
            variant: FirstOrderInformationVariant::Full,
            linearization: LinearizationPoint::Zero,
        },
        &plan,
        &population,
        &policy,
        1e-6,
    )
    .unwrap();
    assert!(!zero.information.values.is_empty());
}

#[test]
fn the_dispatcher_forms_the_expected_curvature_hessian_from_its_closure() {
    let plan = plan_of(include_bytes!(
        "../../../validation/design_information/fixtures/oral_proportional.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../validation/design_information/fixtures/oral.events.json"
    ));
    let policy = RuntimePolicy::default();
    let dispatched = information_decomposition(
        InformationKind::PopulationExpectedCurvatureNllObservedHessian,
        &plan,
        &population,
        &policy,
        1e-6,
    )
    .unwrap();
    let closure =
        mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached(
            &plan, &population, &policy, None, true,
        )
        .unwrap();
    let hessian = closure.hessian.unwrap();
    assert_eq!(dispatched.information.values, hessian.information.values);
    assert_eq!(
        dispatched.information.parameters,
        hessian.information.parameters
    );
    // Record entries are attached for every source record.
    assert_eq!(dispatched.records.len(), population.total_records);

    // The adaptive closure's Hessian is dispatched too, its node count part of the kind.
    let agq = information_decomposition(
        InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension: NonZeroUsize::new(2).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
        &plan,
        &population,
        &policy,
        1e-6,
    )
    .unwrap();
    assert_eq!(
        agq.information.values.len(),
        hessian.information.values.len()
    );
}

#[test]
fn the_score_outer_product_is_the_same_under_either_laplace_gradient_backend() {
    let (plan, population) = simple();
    let full = subject_score_outer_product(&plan, &population, &RuntimePolicy::default(), 1e-6)
        .unwrap()
        .values;
    let adjoint = subject_score_outer_product(
        &plan,
        &population,
        &RuntimePolicy {
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        },
        1e-6,
    )
    .unwrap()
    .values;
    let scale = full
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(1.0);
    for (row, other) in full.iter().zip(&adjoint) {
        for (a, b) in row.iter().zip(other) {
            assert!((a - b).abs() <= 1e-6 * scale, "{a} vs {b}");
        }
    }
}

#[test]
fn a_score_test_at_an_expected_curvature_null_is_refused_by_name() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    let error = mantra_information::score_shapes::score_inputs(
        &plan,
        &population,
        &policy,
        &ScoreInformationForm::ObservedHessian,
        &MarginalApproximation::LaplaceExpectedCurvatureContinuous,
        None,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(
        error.contains("a score test at a LaplaceExpectedCurvatureContinuous null is not built"),
        "{error}"
    );
    assert!(mantra_information::score_shapes::score_inputs(
        &plan,
        &population,
        &policy,
        &ScoreInformationForm::ObservedHessian,
        &MarginalApproximation::LaplaceContinuous,
        None,
    )
    .is_ok());
}

#[test]
fn stable_codes_and_names_are_the_documented_ones() {
    use mantra_information::{FirstOrderLawError, LaplaceInformationForm};
    let cases = [
        (
            FirstOrderLawError::CovariateBinding("no WT".into()),
            "covariate_binding_failed: no WT",
        ),
        (
            FirstOrderLawError::OccasionSchedule("no boundary".into()),
            "occasion_schedule_failed: no boundary",
        ),
        (
            FirstOrderLawError::SubjectSimulation("solver".into()),
            "subject_simulation_failed: solver",
        ),
        (
            FirstOrderLawError::ZeroOrNonfiniteVariance {
                row: 4,
                subject: SubjectId("S1".into()),
            },
            "zero_or_nonfinite_variance: row 4 of S1",
        ),
    ];
    for (error, text) in cases {
        assert_eq!(error.to_string(), text);
    }
    assert_eq!(
        LaplaceInformationForm::ScoreOuterProduct.name(),
        "score_outer_product"
    );
    assert_eq!(
        LaplaceInformationForm::ExpectedObservedHessian.name(),
        "expected_observed_hessian"
    );
    assert_eq!(FirstOrderInformationVariant::Full.name(), "full");
    assert_eq!(
        FirstOrderInformationVariant::BlockDiagonal.name(),
        "block_diagonal"
    );
}

#[test]
fn the_time_derivative_of_the_eta_zero_information_refuses_a_custom_likelihood() {
    let custom = plan_of(include_bytes!(
        "../../../validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.model.json"
    ));
    let population = population_of(include_bytes!(
        "../../../validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.events.json"
    ));
    let error = mantra_information::first_order_marginal::expected_fim_eta_zero_time_derivatives(
        &custom,
        &custom,
        &population,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("eta-zero expected FIM time derivative: endpoint")
            && error.contains("has a custom likelihood, whose Fisher weight has no closed-form"),
        "{error}"
    );
}
