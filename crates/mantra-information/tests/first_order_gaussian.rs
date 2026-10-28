//! Issue #305: the `FirstOrderGaussianContinuous` objective's value, score and Fisher.
//!
//! - The value is the Gaussian negative log density of the data under each subject's FO law,
//!   checked against a dense density computed here from the law builder's mean and covariance
//!   (a different assembly from the evaluator's differentiated law), with the `ln y` Jacobian of
//!   a log-normal record.
//! - The score is the gradient of that value, checked against central differences of the value
//!   over the plan's own coordinate setters.
//! - The Fisher is the operator's (`first_order_fisher_rao_information`) bit for bit: one law.
//! - The law's residual variance is the observation variance, which is not the `1 /
//!   fisher_weight` working variance on a proportional error.
//! - Censored and aggregate records fail their subject with its rows, and the evaluation is then
//!   incomplete with every subject still in its denominator.
//!
//! `validation/first_order_gaussian` holds the independent oracle.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    first_order_fisher_rao_information, first_order_gaussian_evaluation, first_order_marginal_law,
    FirstOrderBlock, FirstOrderInformationVariant, FirstOrderSubjectFailureCode,
    FirstOrderUnsupportedRecordState, FirstOrderWant, FIRST_ORDER_GAUSSIAN_OBJECTIVE,
};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::math::ln;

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
        "proportional" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_proportional.model.json"
        )
        .as_slice(),
        "lognormal" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_lognormal.model.json"
        )
        .as_slice(),
        _ => {
            return load(
                include_bytes!("../../../validation/design_information/fixtures/lmm.model.json"),
                include_bytes!("../../../validation/design_information/fixtures/lmm.events.json"),
            )
        }
    };
    load(
        model,
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    )
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

fn value(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    first_order_gaussian_evaluation(
        plan,
        population,
        mantra_information::linearization::LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &RuntimePolicy::default(),
    )
    .unwrap()
    .value
    .unwrap()
}

/// The reference value: a dense Gaussian density of each subject's observations under the law
/// builder's mean and covariance, on the log scale for a log-normal endpoint, plus `ln y`.
fn reference_value(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    log_scale: bool,
) -> f64 {
    let mut total = 0.0;
    for subject in &population.subjects {
        let law =
            first_order_marginal_law(plan, subject, GenericOdeSolverPolicy::default()).unwrap();
        let n = law.mean.len();
        let y: Vec<f64> = law
            .keys
            .iter()
            .map(|(row, _)| {
                subject
                    .events
                    .iter()
                    .find_map(|e| match e.event {
                        EventKind::Observation { value } if e.source_row == *row => Some(value),
                        _ => None,
                    })
                    .unwrap()
            })
            .collect();
        let r: Vec<f64> = (0..n)
            .map(|i| if log_scale { ln(y[i]) } else { y[i] } - law.mean[i])
            .collect();
        let l = cholesky(&law.covariance).unwrap();
        let mut z = vec![0.0; n];
        for i in 0..n {
            z[i] = (r[i] - (0..i).map(|k| l[i][k] * z[k]).sum::<f64>()) / l[i][i];
        }
        let log_det: f64 = 2.0 * (0..n).map(|i| ln(l[i][i])).sum::<f64>();
        let quadratic: f64 = z.iter().map(|v| v * v).sum();
        total += 0.5 * (n as f64 * ln(2.0 * std::f64::consts::PI) + log_det + quadratic);
        if log_scale {
            total += y.iter().map(|v| ln(*v)).sum::<f64>();
        }
    }
    total
}

fn assert_close(case: &str, what: &str, got: f64, want: f64, tolerance: f64) {
    assert!(
        (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{case} {what}: {got} vs {want}"
    );
}

#[test]
fn the_value_is_the_gaussian_density_of_the_data_under_the_first_order_law() {
    for (case, log_scale) in [
        ("combined", false),
        ("proportional", false),
        ("lognormal", true),
        ("lmm", false),
    ] {
        let (plan, population) = fixture(case);
        let evaluation = first_order_gaussian_evaluation(
            &plan,
            &population,
            mantra_information::linearization::LinearizationPoint::Zero,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy::default(),
        )
        .unwrap();
        assert!(evaluation.is_complete());
        assert_eq!(
            evaluation.declaration.objective_name,
            FIRST_ORDER_GAUSSIAN_OBJECTIVE
        );
        let want = reference_value(&plan, &population, log_scale);
        assert_close(case, "value", evaluation.value.unwrap(), want, 1e-12);
        if log_scale {
            let jacobian = evaluation.value.unwrap() - evaluation.log_scale_value.unwrap();
            assert!(
                jacobian.abs() > 1e-6,
                "{case}: the ln y Jacobian is reported"
            );
        } else {
            assert_eq!(evaluation.value, evaluation.log_scale_value);
        }
        // The subjects' contributions sum to the value.
        let sum: f64 = evaluation.subjects.iter().map(|s| s.value).sum();
        assert_close(case, "subject sum", sum, evaluation.value.unwrap(), 1e-14);
    }
}

#[test]
fn the_score_is_the_gradient_of_the_value_on_every_block() {
    for case in ["combined", "proportional", "lognormal", "lmm"] {
        let (plan, population) = fixture(case);
        let evaluation = first_order_gaussian_evaluation(
            &plan,
            &population,
            mantra_information::linearization::LinearizationPoint::Zero,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let score = evaluation.score.clone().unwrap();
        let x = coordinates(&plan);
        assert_eq!(score.len(), x.len());
        let h = 1e-5;
        for a in 0..x.len() {
            let mut up = x.clone();
            up[a] += h;
            let mut down = x.clone();
            down[a] -= h;
            let fd = (value(&at(&plan, &up), &population) - value(&at(&plan, &down), &population))
                / (2.0 * h);
            assert!(
                (score[a] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "{case} d/d{}: {} vs {fd}",
                evaluation.layout.parameters[a],
                score[a]
            );
        }
        for block in [
            FirstOrderBlock::Fixed,
            FirstOrderBlock::Residual,
            FirstOrderBlock::Omega,
        ] {
            assert!(
                !evaluation.layout.span(block).is_empty(),
                "{case}: {block:?}"
            );
        }
    }
}

#[test]
fn the_fisher_is_the_first_order_operator_itself() {
    for variant in [
        FirstOrderInformationVariant::Full,
        FirstOrderInformationVariant::BlockDiagonal,
    ] {
        let (plan, population) = fixture("combined");
        let evaluation = first_order_gaussian_evaluation(
            &plan,
            &population,
            mantra_information::linearization::LinearizationPoint::Zero,
            variant,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let operator = first_order_fisher_rao_information(
            &plan,
            &population,
            variant,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let fisher = evaluation.fisher.unwrap();
        assert_eq!(fisher.parameters, operator.information.parameters);
        assert_eq!(fisher.values, operator.information.values, "{variant:?}");
    }
}

/// On a proportional error the observation variance `Var(y | mu)` and the Laplace metric's
/// working variance `1 / fisher_weight` differ, and the law is the former: holding the value to
/// the density under `Var(y | mu)` already shows it; here the two are checked to differ, so that
/// check could tell them apart.
#[test]
fn the_residual_variance_is_the_observation_variance_not_the_working_variance() {
    let (plan, _) = fixture("proportional");
    let residual = plan.endpoint_residual(0);
    let f = 3.7;
    let variance = residual.variance(f, None);
    let working = 1.0 / residual.fisher_weight(f, None);
    assert!(
        (variance - working).abs() > 1e-3 * variance,
        "{variance} vs {working}"
    );
}

#[test]
fn a_censored_record_fails_its_subject_with_its_rows_and_keeps_the_denominator() {
    let (plan, population) = load(
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population,
        mantra_information::linearization::LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert!(!evaluation.is_complete());
    assert!(
        evaluation.value.is_none() && evaluation.score.is_none() && evaluation.fisher.is_none()
    );
    assert_eq!(evaluation.total_subjects, population.subjects.len());
    assert_eq!(
        evaluation.subjects.len() + evaluation.failures.len(),
        population.subjects.len()
    );
    let failed = &evaluation.failures[0];
    assert_eq!(failed.code, FirstOrderSubjectFailureCode::UnsupportedRecord);
    assert_eq!(
        failed.record_state,
        Some(FirstOrderUnsupportedRecordState::Censored)
    );
    let subject = population
        .subjects
        .iter()
        .find(|s| s.subject == failed.subject)
        .unwrap();
    let rows: Vec<usize> = subject
        .events
        .iter()
        .filter(|e| matches!(e.event, EventKind::CensoredObservation { .. }))
        .map(|e| e.source_row)
        .collect();
    assert_eq!(failed.source_rows, rows);
    assert_eq!(evaluation.counts.censored as usize, rows.len());
}

#[test]
fn every_record_state_is_counted() {
    let (plan, population) = fixture("combined");
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population,
        mantra_information::linearization::LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::Value,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let observed = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .filter(|e| matches!(e.event, EventKind::Observation { .. }))
        .count() as u64;
    let doses = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .filter(|e| matches!(e.event, EventKind::Dose { .. }))
        .count() as u64;
    assert_eq!(evaluation.counts.observed, observed);
    assert_eq!(evaluation.counts.dose, doses);
    assert!(doses > 0);
}

/// Strict results do not depend on the thread count.
#[test]
fn the_evaluation_is_bitwise_invariant_in_threads() {
    let (plan, population) = fixture("combined");
    let run = |threads| {
        first_order_gaussian_evaluation(
            &plan,
            &population,
            mantra_information::linearization::LinearizationPoint::Zero,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
        )
        .unwrap()
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one, four);
}
