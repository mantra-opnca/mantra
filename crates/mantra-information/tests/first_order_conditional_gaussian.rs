//! Issue #222: the `FirstOrderConditionalGaussianContinuous` objective's value, score and Fisher.
//!
//! - The value is the Gaussian density of the data under each subject's law linearized at its
//!   conditional mode, checked against a dense density built here from predictions alone: the mean
//!   `f(eta_hat) - J eta_hat` and `J` by central differences of `simulate_subject` around the mode
//!   (no jet), the residual variance at the population prediction `f(theta, 0)`, the `ln y`
//!   Jacobian of a log-normal record.
//! - The score is the total derivative of that value, the mode moving with every coordinate:
//!   central differences of the value, each re-solving every mode, over the plan's own coordinate
//!   setters. A score that held the mode fixed (the plausible wrong one) fails this test.
//! - On a linear Gaussian model every linearization is exact, so the conditional law is the FO
//!   law, value and score.
//! - A subject whose mode search did not converge fails by name and stays in the denominator.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_evaluation, FirstOrderEvaluation, FirstOrderInformationVariant,
    FirstOrderSubjectFailureCode, FirstOrderWant, FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE,
};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError,
    RuntimePolicy,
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

/// Modes solved far below the finite-difference step's own error.
fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        ..RuntimePolicy::default()
    }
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

fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
    want: FirstOrderWant,
) -> FirstOrderEvaluation {
    first_order_gaussian_evaluation(
        plan,
        population,
        point,
        FirstOrderInformationVariant::Full,
        want,
        &policy(),
    )
    .unwrap()
}

fn value(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    evaluate(
        plan,
        population,
        LinearizationPoint::ConditionalMode,
        FirstOrderWant::Value,
    )
    .value
    .unwrap()
}

fn observed(predictions: &[mantra_engine::Prediction]) -> Vec<&mantra_engine::Prediction> {
    predictions
        .iter()
        .filter(|p| p.record_state == mantra_engine::PredictionRecordState::Observed)
        .collect()
}

/// The reference value: each subject's dense Gaussian density under the law built from plain
/// predictions around the engine's conditional mode.
fn reference_value(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    let solver = GenericOdeSolverPolicy::default();
    let q = plan.eta_dimension();
    let mut total = 0.0;
    for subject in &population.subjects {
        let mode = mantra_engine::evaluate_subject(plan, subject, &policy())
            .unwrap()
            .eta;
        let predict = |eta: &[f64]| -> Vec<f64> {
            observed(&mantra_engine::simulate_subject(plan, subject, eta, solver).unwrap())
                .iter()
                .map(|p| p.prediction)
                .collect()
        };
        let base = mantra_engine::simulate_subject(plan, subject, &mode, solver).unwrap();
        let records = observed(&base);
        let population_prediction = predict(&vec![0.0; q]);
        let n = records.len();
        let log_scale = |endpoint: usize| {
            matches!(
                plan.endpoint_residual(endpoint),
                ResidualError::LogNormal { .. }
            )
        };
        let scale = |endpoint: usize, f: f64| if log_scale(endpoint) { ln(f) } else { f };
        let h = 1e-5;
        let mut jacobian = vec![vec![0.0; q]; n];
        for k in 0..q {
            let mut up = mode.clone();
            up[k] += h;
            let mut down = mode.clone();
            down[k] -= h;
            let (fu, fd) = (predict(&up), predict(&down));
            for i in 0..n {
                let e = records[i].endpoint;
                jacobian[i][k] = (scale(e, fu[i]) - scale(e, fd[i])) / (2.0 * h);
            }
        }
        let mut covariance = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                for a in 0..q {
                    for b in 0..q {
                        covariance[i][j] += jacobian[i][a] * plan.omega[a][b] * jacobian[j][b];
                    }
                }
            }
            let residual = plan.endpoint_residual(records[i].endpoint);
            covariance[i][i] += if log_scale(records[i].endpoint) {
                residual.variance(1.0, None)
            } else {
                residual.variance(population_prediction[i], None)
            };
        }
        let mut r = vec![0.0; n];
        let mut jacobian_term = 0.0;
        for i in 0..n {
            let e = records[i].endpoint;
            let y = subject
                .events
                .iter()
                .find_map(|event| match event.event {
                    EventKind::Observation { value }
                        if event.source_row == records[i].source_row =>
                    {
                        Some(value)
                    }
                    _ => None,
                })
                .unwrap();
            let shift: f64 = (0..q).map(|k| jacobian[i][k] * mode[k]).sum();
            r[i] = scale(e, y) - (scale(e, records[i].prediction) - shift);
            if log_scale(e) {
                jacobian_term += ln(y);
            }
        }
        let l = cholesky(&covariance).unwrap();
        let mut z = vec![0.0; n];
        for i in 0..n {
            z[i] = (r[i] - (0..i).map(|k| l[i][k] * z[k]).sum::<f64>()) / l[i][i];
        }
        let log_det: f64 = 2.0 * (0..n).map(|i| ln(l[i][i])).sum::<f64>();
        let quadratic: f64 = z.iter().map(|v| v * v).sum();
        total +=
            0.5 * (n as f64 * ln(2.0 * std::f64::consts::PI) + log_det + quadratic) + jacobian_term;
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
fn the_value_is_the_gaussian_density_under_the_law_linearized_at_the_mode() {
    for case in ["combined", "proportional", "lognormal", "lmm"] {
        let (plan, population) = fixture(case);
        let evaluation = evaluate(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderWant::ValueScoreFisher,
        );
        assert_eq!(
            evaluation.declaration.objective_name,
            FIRST_ORDER_CONDITIONAL_GAUSSIAN_OBJECTIVE
        );
        assert!(
            evaluation.failures.is_empty(),
            "{case}: {:?}",
            evaluation.failures
        );
        assert_close(
            case,
            "value",
            evaluation.value.unwrap(),
            reference_value(&plan, &population),
            1e-8,
        );
    }
}

#[test]
fn the_score_is_the_total_derivative_through_the_conditional_mode() {
    for case in ["combined", "proportional", "lognormal"] {
        let (plan, population) = fixture(case);
        let evaluation = evaluate(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderWant::ValueScoreFisher,
        );
        let score = evaluation.score.unwrap();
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
                "{case} coordinate {} ({}): score {} vs central difference {fd}",
                a,
                evaluation.layout.parameters[a],
                score[a]
            );
        }
        let fisher = evaluation.fisher.unwrap().values;
        for (a, row) in fisher.iter().enumerate() {
            assert!(row[a] >= 0.0, "{case}: Fisher diagonal {a}");
            for (b, value) in row.iter().enumerate() {
                assert!((value - fisher[b][a]).abs() <= 1e-12 * row[a].abs().max(1.0));
            }
        }
    }
}

#[test]
fn on_a_linear_gaussian_model_the_conditional_law_is_the_first_order_law() {
    let (plan, population) = fixture("lmm");
    let conditional = evaluate(
        &plan,
        &population,
        LinearizationPoint::ConditionalMode,
        FirstOrderWant::ValueScoreFisher,
    );
    let zero = evaluate(
        &plan,
        &population,
        LinearizationPoint::Zero,
        FirstOrderWant::ValueScoreFisher,
    );
    assert_close(
        "lmm",
        "value",
        conditional.value.unwrap(),
        zero.value.unwrap(),
        1e-10,
    );
    for (a, (c, z)) in conditional
        .score
        .unwrap()
        .iter()
        .zip(zero.score.unwrap())
        .enumerate()
    {
        assert!(
            (c - z).abs() <= 1e-8 * z.abs().max(1.0),
            "score {a}: {c} vs {z}"
        );
    }
}

#[test]
fn a_subject_whose_mode_search_did_not_converge_fails_by_name() {
    let (plan, population) = fixture("combined");
    let starved = RuntimePolicy {
        eta_max_iterations: 1,
        ..policy()
    };
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population,
        LinearizationPoint::ConditionalMode,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &starved,
    )
    .unwrap();
    assert!(evaluation.value.is_none());
    assert_eq!(evaluation.total_subjects, population.subjects.len());
    assert!(!evaluation.failures.is_empty());
    assert!(evaluation
        .failures
        .iter()
        .all(|f| f.code == FirstOrderSubjectFailureCode::ConditionalModeNotConverged));
}

#[test]
fn the_evaluation_is_bitwise_identical_across_thread_counts() {
    let (plan, population) = fixture("combined");
    let run = |threads: usize| {
        first_order_gaussian_evaluation(
            &plan,
            &population,
            LinearizationPoint::ConditionalMode,
            FirstOrderInformationVariant::Full,
            FirstOrderWant::ValueScoreFisher,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..policy()
            },
        )
        .unwrap()
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one.value.unwrap().to_bits(), four.value.unwrap().to_bits());
    assert_eq!(
        serde_json::to_string(&one.score).unwrap(),
        serde_json::to_string(&four.score).unwrap()
    );
    assert_eq!(
        serde_json::to_string(&one.fisher).unwrap(),
        serde_json::to_string(&four.fisher).unwrap()
    );
}
