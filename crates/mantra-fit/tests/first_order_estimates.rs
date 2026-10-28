//! Issue #222: a first-order law fit is a final estimate of its named objective.
//!
//! - Its covariance is the inverse of the same law's Fisher information at the fitted point: the
//!   evaluation's own matrix, inverted here by Gauss-Jordan, unridged where it has full rank, and
//!   the report is qualified only then.
//! - The law linearized at the conditional mode is fitted by the same trust-region fitter; on a
//!   linear Gaussian model it is the FO law, so the two fits agree; its result reports every
//!   subject's conditional mode and the objective's own name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_first_order_gaussian, FitConfig, PopulationObjective};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use std::path::PathBuf;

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
