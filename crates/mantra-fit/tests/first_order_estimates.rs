//! Issue #222: a first-order law fit is a final estimate of its named objective.
//!
//! - Its covariance is the inverse of the same law's Fisher information at the fitted point: the
//!   evaluation's own matrix, inverted here by Gauss-Jordan, unridged where it has full rank, and
//!   the report is qualified only then.
//! - The law linearized at the conditional mode is fitted by the same trust-region fitter; on a
//!   linear Gaussian model it is the FO law, so the two fits agree; its result reports every
//!   subject's conditional mode and the objective's own name.
//! - Issue #319: on an occasion-level plan, and on one with a period level under it, the
//!   covariance covers every coordinate of the law, Pi's and Rho's included, and each scalar
//!   variance's natural standard error is the delta method through `v = exp(2 c)`.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_first_order_gaussian, FitConfig, PopulationObjective};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use std::path::PathBuf;

#[path = "support/nested_period_recovery.rs"]
mod nested_period;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plan(path: &str) -> ExecutableModelPlan {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(path: &str) -> SegmentedPopulation {
    let events = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

const FIX: &str = "validation/first_order_gaussian/fixtures";

fn lmm() -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan(&format!("{FIX}/lmm.model.json")),
        population(&format!("{FIX}/lmm.events.json")),
    )
}

fn config(objective: PopulationObjective) -> FitConfig {
    FitConfig {
        max_iterations: 200,
        population_objective: objective,
        ..FitConfig::default()
    }
}

const FO: PopulationObjective = PopulationObjective::FirstOrderGaussianContinuous {
    information: FirstOrderInformationVariant::Full,
};
const CONDITIONAL: PopulationObjective =
    PopulationObjective::FirstOrderConditionalGaussianContinuous {
        information: FirstOrderInformationVariant::Full,
    };

fn inverse(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .unwrap();
        a.swap(c, pivot);
        let p = a[c][c];
        for value in a[c].iter_mut() {
            *value /= p;
        }
        for r in 0..n {
            if r != c {
                let factor = a[r][c];
                let pivot_row = a[c].clone();
                for (value, pv) in a[r].iter_mut().zip(&pivot_row) {
                    *value -= factor * pv;
                }
            }
        }
    }
    a.into_iter().map(|row| row[n..].to_vec()).collect()
}

#[test]
fn the_covariance_is_the_inverse_of_the_laws_own_fisher_information() {
    let (start, population) = lmm();
    let result =
        fit_first_order_gaussian(&start, &population, &RuntimePolicy::default(), &config(FO))
            .unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let uncertainty = result
        .uncertainty
        .as_ref()
        .expect("a complete fitted point");
    assert_eq!(uncertainty.objective_name, "FirstOrderGaussianContinuous");
    assert!(uncertainty.qualified);
    assert_eq!(uncertainty.effective_relative_ridge, 0.0);
    let want = inverse(&result.evaluation.fisher.as_ref().unwrap().values);
    let got = uncertainty
        .coordinate_matrix_summary
        .covariance
        .as_ref()
        .unwrap();
    for (i, row) in want.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let scale = (want[i][i] * want[j][j]).sqrt();
            assert!(
                (got[i][j] - value).abs() <= 1e-9 * scale,
                "[{i}][{j}]: {} vs {value}",
                got[i][j]
            );
        }
    }
    for summary in &uncertainty.parameter_summaries {
        assert!(summary
            .natural
            .standard_deviation
            .is_some_and(|se| se > 0.0));
    }
    assert!(result.conditional_modes.is_empty());
}

#[test]
fn the_conditional_law_fit_reports_its_modes_and_on_a_linear_model_is_the_fo_fit() {
    let (start, population) = lmm();
    let policy = RuntimePolicy::default();
    let fo = fit_first_order_gaussian(&start, &population, &policy, &config(FO)).unwrap();
    let conditional =
        fit_first_order_gaussian(&start, &population, &policy, &config(CONDITIONAL)).unwrap();
    assert!(conditional.converged, "{:?}", conditional.stop);
    assert_eq!(
        conditional.evaluation.declaration.objective_name,
        "FirstOrderConditionalGaussianContinuous"
    );
    assert!((conditional.objective - fo.objective).abs() <= 1e-8 * fo.objective.abs());
    for (a, b) in conditional
        .model
        .parameters
        .iter()
        .zip(&fo.model.parameters)
    {
        assert!(
            (a.value - b.value).abs() <= 1e-5 * b.value.abs().max(1.0),
            "{}: {} vs {}",
            a.id.0,
            a.value,
            b.value
        );
    }
    assert_eq!(
        conditional.conditional_modes.len(),
        population.subjects.len()
    );
    assert!(conditional.conditional_modes.iter().all(|m| m.converged));
    let uncertainty = conditional.uncertainty.as_ref().unwrap();
    assert_eq!(
        uncertainty.objective_name,
        "FirstOrderConditionalGaussianContinuous"
    );
}

/// Issue #222 (research pilot): the prior-moment law is fitted by the same trust-region fitter, as
/// itself. On a linear Gaussian model its moments are exact, so it is the FO law and the two fits
/// agree; its result, uncertainty and stage header name it, and its covariance is the inverse of
/// its own Fisher information.
#[test]
fn the_prior_moment_law_fit_is_its_own_estimate_and_on_a_linear_model_is_the_fo_fit() {
    use mantra_information::prior_moment_gaussian::PriorMomentRule;
    let (start, population) = lmm();
    let policy = RuntimePolicy::default();
    let fo = fit_first_order_gaussian(&start, &population, &policy, &config(FO)).unwrap();
    let objective = PopulationObjective::PriorMomentGaussianContinuous {
        rule: PriorMomentRule::new(3).unwrap(),
        information: FirstOrderInformationVariant::Full,
    };
    let prior = fit_first_order_gaussian(&start, &population, &policy, &config(objective)).unwrap();
    assert!(prior.converged, "{:?}", prior.stop);
    assert_eq!(
        prior.evaluation.declaration.objective_name,
        "PriorMomentGaussianContinuous"
    );
    assert!((prior.objective - fo.objective).abs() <= 1e-8 * fo.objective.abs());
    for (a, b) in prior.model.parameters.iter().zip(&fo.model.parameters) {
        assert!(
            (a.value - b.value).abs() <= 1e-5 * b.value.abs().max(1.0),
            "{}: {} vs {}",
            a.id.0,
            a.value,
            b.value
        );
    }
    let uncertainty = prior.uncertainty.as_ref().unwrap();
    assert_eq!(uncertainty.objective_name, "PriorMomentGaussianContinuous");
    let want = inverse(&prior.evaluation.fisher.as_ref().unwrap().values);
    let got = uncertainty
        .coordinate_matrix_summary
        .covariance
        .as_ref()
        .unwrap();
    for (i, row) in want.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let scale = (want[i][i] * want[j][j]).sqrt();
            assert!((got[i][j] - value).abs() <= 1e-9 * scale, "[{i}][{j}]");
        }
    }
    let stage = mantra_fit::stage::StageResult::new(
        "prior",
        mantra_fit::stage::StagePayload::FirstOrderGaussian(Box::new(prior)),
        0.0,
    );
    assert_eq!(stage.header.population_objective, objective);
    stage.verified().unwrap();
}

/// Issue #319: the law's covariance over every coordinate, checked against the law's own Fisher
/// information, and the scalar variance `label` (coordinate `coordinate`, `v = exp(2 c)`) read at
/// its fitted value with natural standard error `2 v sd(c)`. A tier left out of the chart, or put
/// at another offset, fails one of the three.
fn assert_tier_uncertainty(
    result: &mantra_fit::FirstOrderFitResult,
    coordinate: &str,
    label: &str,
    fitted: f64,
) {
    assert!(
        !result
            .boundary_diagnostics
            .iter()
            .any(|line| line.contains("uncertainty could not")),
        "{:?}",
        result.boundary_diagnostics
    );
    let uncertainty = result
        .uncertainty
        .as_ref()
        .expect("a complete fitted point");
    let fisher = &result.evaluation.fisher.as_ref().unwrap().values;
    let covariance = uncertainty
        .coordinate_matrix_summary
        .covariance
        .as_ref()
        .unwrap();
    assert_eq!(covariance.len(), fisher.len());
    assert!(uncertainty.qualified);
    assert_eq!(uncertainty.effective_relative_ridge, 0.0);
    let want = inverse(fisher);
    for (i, row) in want.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let scale = (want[i][i] * want[j][j]).sqrt();
            assert!(
                (covariance[i][j] - value).abs() <= 1e-9 * scale,
                "[{i}][{j}]: {} vs {value}",
                covariance[i][j]
            );
        }
    }
    let c = uncertainty
        .coordinate_matrix_summary
        .parameters
        .iter()
        .position(|name| name == coordinate)
        .unwrap_or_else(|| panic!("no coordinate {coordinate}"));
    let summary = uncertainty
        .parameter_summaries
        .iter()
        .find(|summary| summary.descriptor.parameter == label)
        .unwrap_or_else(|| panic!("no natural parameter {label}"));
    assert_eq!(summary.descriptor.coordinate_parameter, coordinate);
    assert!((summary.natural.estimate - fitted).abs() <= 1e-12 * fitted);
    let sd = summary.natural.standard_deviation.unwrap();
    let want = 2.0 * fitted * covariance[c][c].sqrt();
    assert!((sd - want).abs() <= 1e-9 * want, "{sd} vs {want}");
}

#[test]
fn an_occasion_level_fit_reports_pis_uncertainty() {
    use nested_period::{cohort, naive_plan, truth_plan, START, TRUTH};
    let truth = truth_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4, TRUTH.5);
    let population = cohort(&truth, 319, 40, 2);
    let start = naive_plan(START.0, START.1, START.2, START.3, START.5);
    let result =
        fit_first_order_gaussian(&start, &population, &RuntimePolicy::default(), &config(FO))
            .unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let pi = result.model.random_effects[1].covariance[0][0];
    assert_tier_uncertainty(&result, "pi_log_cholesky_0_0", "pi_variance[KAPPA_CL]", pi);
}

#[test]
fn a_period_level_fit_reports_pis_and_rhos_uncertainty() {
    use nested_period::{cohort, truth_plan, START, TRUTH};
    let truth = truth_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4, TRUTH.5);
    let population = cohort(&truth, 319, 40, 2);
    let start = truth_plan(START.0, START.1, START.2, START.3, START.4, START.5);
    let result =
        fit_first_order_gaussian(&start, &population, &RuntimePolicy::default(), &config(FO))
            .unwrap();
    assert!(result.converged, "{:?}", result.stop);
    let pi = result.model.random_effects[1].covariance[0][0];
    let rho = result.model.random_effects[2].covariance[0][0];
    assert_tier_uncertainty(&result, "pi_log_cholesky_0_0", "pi_variance[KAPPA_CL]", pi);
    assert_tier_uncertainty(
        &result,
        "rho_log_cholesky_0_0",
        "rho_variance[KAPPA_PERIOD]",
        rho,
    );
}
