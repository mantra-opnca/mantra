//! Issue #305: the first-order Fisher-Rao recovery fitter of the `FirstOrderGaussianContinuous`
//! objective.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::first_order::FisherRaoRefusal;
use mantra_fit::{
    fit_first_order_gaussian, fit_with_optimizer, FirstOrderStop, FisherRaoStepControl,
    FisherRaoTrustRegionPolicy, FitConfig, OptimizerKind, PopulationObjective,
};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn plan(path: &str) -> ExecutableModelPlan {
    plan_of(&std::fs::read(root().join(path)).unwrap())
}

fn population_of(bytes: &[u8]) -> SegmentedPopulation {
    let events = load_event_document(bytes).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn population(path: &str) -> SegmentedPopulation {
    population_of(&std::fs::read(root().join(path)).unwrap())
}

fn json(path: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

const FIX: &str = "validation/first_order_gaussian/fixtures";

fn lmm() -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan(&format!("{FIX}/lmm.model.json")),
        population(&format!("{FIX}/lmm.events.json")),
    )
}

fn oral() -> (ExecutableModelPlan, SegmentedPopulation) {
    (
        plan(&format!("{FIX}/oral_combined.model.json")),
        population(&format!("{FIX}/oral.events.json")),
    )
}

fn first_order() -> FitConfig {
    FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-8,
        population_objective: PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
        ..FitConfig::default()
    }
}

fn fit(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> mantra_fit::FirstOrderFitResult {
    fit_first_order_gaussian(plan, population, &RuntimePolicy::default(), config).unwrap()
}

fn parameter(model: &mantra_model::ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

/// From the fixture's start the recovery step reaches the maximum-likelihood point of the linear
/// mixed model (where the first-order law is the exact marginal law) that the independent oracle
/// found (`validation/first_order_gaussian/fixtures/lmm_optimum.model.json`).
#[test]
fn the_linear_mixed_model_fit_reaches_the_oracle_optimum() {
    let (start, population) = lmm();
    let result = fit(&start, &population, &first_order());
    assert!(result.finite_accepted_point);
    let optimum = plan(&format!("{FIX}/lmm_optimum.model.json"));
    for id in ["A", "B", "SIGMA_ADD"] {
        let (got, want) = (parameter(&result.model, id), parameter(&optimum.model, id));
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{id}: {got} vs {want}"
        );
    }
    let want = mantra_information::first_order_gaussian_evaluation(
        &optimum,
        &population,
        mantra_information::linearization::LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        mantra_information::FirstOrderWant::Value,
        &RuntimePolicy::default(),
    )
    .unwrap()
    .value
    .unwrap();
    assert!(
        (result.objective - want).abs() <= 1e-8 * want.abs(),
        "{} vs {want}",
        result.objective
    );
    // Converged under the default tolerance.
    let default = fit(
        &start,
        &population,
        &FitConfig {
            gradient_tolerance: FitConfig::default().gradient_tolerance,
            ..first_order()
        },
    );
    assert!(default.converged, "{:?}", default.stop);
    assert_eq!(default.stop, FirstOrderStop::GeometricGradient);
}

/// Every iteration states its metric, its step and its outcome: an accepted trust-region step
/// has a ratio over the acceptance ratio, a refused one names its refusal, and the objective at
/// each proposed step never increases along accepted steps.
#[test]
fn the_trace_states_every_step_and_its_outcome() {
    let (start, population) = oral();
    let result = fit(&start, &population, &first_order());
    let rules = FisherRaoTrustRegionPolicy::default();
    assert_eq!(result.rules, rules);
    assert!(!result.rules.calibrated);
    assert!(!result.iterations.is_empty());
    let mut last = f64::INFINITY;
    for it in &result.iterations {
        assert!(
            it.objective <= last + 1e-12,
            "the objective rose at {}",
            it.iteration
        );
        last = it.objective;
        assert!(it.radius.is_some() && it.predicted_reduction.is_some());
        assert_eq!(it.metric.dimension, 11);
        if it.accepted {
            assert!(it.ratio.unwrap() > rules.acceptance_ratio);
            assert!(it.refusal.is_none());
        } else {
            assert!(it.refusal.is_some(), "{it:?}");
        }
        assert!(it.evaluations <= 1);
    }
    assert_eq!(
        result.evaluations,
        1 + result
            .iterations
            .iter()
            .map(|it| it.evaluations)
            .sum::<usize>()
    );
    assert!(result.metric_spectrum.is_some());
    assert_eq!(
        result.evaluation.declaration.objective_name,
        "FirstOrderGaussianContinuous"
    );
    // The oral data were simulated without additive error: its scale collapses, by name.
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|d| d.contains("does not inform `log_SIGMA_ADD`")));
}

#[test]
fn an_exhausted_budget_is_not_convergence_and_keeps_its_seed() {
    let (start, population) = oral();
    let result = fit(
        &start,
        &population,
        &FitConfig {
            max_iterations: 3,
            ..first_order()
        },
    );
    assert!(!result.converged);
    assert_eq!(
        result.stop,
        FirstOrderStop::BudgetExhausted {
            budget: mantra_fit::first_order::FirstOrderBudget::Iterations
        }
    );
    assert!(result.finite_accepted_point);
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|d| d.contains("stopped without converging")));
    let result = fit(
        &start,
        &population,
        &FitConfig {
            fisher_rao: Some(FisherRaoTrustRegionPolicy {
                max_evaluations: 2,
                ..FisherRaoTrustRegionPolicy::default()
            }),
            ..first_order()
        },
    );
    assert_eq!(
        result.stop,
        FirstOrderStop::BudgetExhausted {
            budget: mantra_fit::first_order::FirstOrderBudget::Evaluations
        }
    );
    assert_eq!(result.evaluations, 2);
}

/// A trial whose Omega is at the declared pivot floor is refused, counted and named, never
/// clamped into the domain.
#[test]
fn a_trial_at_the_covariance_pivot_floor_is_refused_and_counted() {
    let start = plan(&format!("{FIX}/oral_ill.model.json"));
    let population = population(&format!("{FIX}/oral.events.json"));
    let result = fit(
        &start,
        &population,
        &FitConfig {
            covariance_pivot_floor: Some(0.01),
            max_iterations: 30,
            ..first_order()
        },
    );
    assert!(result.covariance_pivot_refusals > 0);
    assert!(result
        .iterations
        .iter()
        .any(|it| it.refusal == Some(FisherRaoRefusal::CovariancePivotFloor)));
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|d| d.contains("covariance pivot floor")));
}

#[test]
fn every_mismatched_request_is_refused_by_name() {
    let (start, population) = oral();
    let policy = RuntimePolicy::default();
    let error = fit_with_optimizer(
        OptimizerKind::FullFisherRaoTrustRegion,
        &start,
        &population,
        &policy,
        &first_order(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("stage result"), "{error}");
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &first_order(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("optimized only by full-fisher-rao-trust-region"),
        "{error}"
    );
    let error = fit_first_order_gaussian(&start, &population, &policy, &FitConfig::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("declare one"), "{error}");
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &FitConfig {
            fisher_rao: Some(FisherRaoTrustRegionPolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fisher_rao rules are read only"), "{error}");
    let error = fit_first_order_gaussian(
        &start,
        &population,
        &policy,
        &FitConfig {
            marginal_approximation: mantra_model::MarginalApproximation::from_nodes(3).unwrap(),
            ..first_order()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("marginal_approximation"), "{error}");
    let error = fit_first_order_gaussian(
        &start,
        &population,
        &policy,
        &FitConfig {
            fisher_rao: Some(FisherRaoTrustRegionPolicy {
                shrink_factor: 2.0,
                ..FisherRaoTrustRegionPolicy::default()
            }),
            ..first_order()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("shrink_factor"), "{error}");
}

/// A start the objective cannot evaluate (a censored record) is a result that says so, with no
/// seed, not an error and not a silently smaller population.
#[test]
fn an_unevaluable_start_is_a_failed_episode_without_a_seed() {
    let start = plan("fixtures/one_compartment_oral.model.json");
    let population = population("fixtures/one_compartment_oral.events.json");
    let result = fit(&start, &population, &first_order());
    assert_eq!(result.stop, FirstOrderStop::EvaluationFailure);
    assert!(!result.converged && !result.finite_accepted_point);
    assert!(!result.evaluation.failures.is_empty());
    assert_eq!(result.evaluation.total_subjects, population.subjects.len());
}

#[test]
fn a_strict_fit_is_bitwise_invariant_in_threads() {
    let (start, population) = oral();
    let run = |threads| {
        fit_first_order_gaussian(
            &start,
            &population,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            &first_order(),
        )
        .unwrap()
    };
    assert_eq!(run(1), run(4));
}

/// The two experimental comparators of issue #305's ablation optimize the same objective: from
/// the same start each reaches the linear mixed model's optimum.
#[test]
fn the_line_search_and_chart_quasi_newton_comparators_reach_the_same_optimum() {
    let (start, population) = lmm();
    let reference = fit(&start, &population, &first_order()).objective;
    for control in [
        FisherRaoStepControl::LineSearch,
        FisherRaoStepControl::ChartQuasiNewton,
    ] {
        let result = fit(
            &start,
            &population,
            &FitConfig {
                max_iterations: 500,
                fisher_rao: Some(FisherRaoTrustRegionPolicy {
                    step_control: control,
                    ..FisherRaoTrustRegionPolicy::default()
                }),
                ..first_order()
            },
        );
        assert_eq!(result.step_control, control);
        assert!(result.iterations.iter().all(|it| it.radius.is_none()));
        assert!(
            (result.objective - reference).abs() <= 1e-6 * reference.abs(),
            "{control:?}: {} vs {reference} ({:?})",
            result.objective,
            result.stop
        );
    }
}

/// The natural-gradient step and its trust region are in the Fisher metric's own norm, which an
/// affine change of the data's units leaves alone: the linear mixed model with every observation
/// (and so A, B, the residual scale and the random effects' scale) in units `2^20` or `2^-20`
/// times the fixture's takes the same steps and reaches the same point in those units.
#[test]
fn a_change_of_units_changes_no_step() {
    let (start, population) = lmm();
    // A budget both runs exhaust before either stops on the objective's resolution, which is
    // relative to the value the units shift: every iteration is then compared.
    let config = FitConfig {
        max_iterations: 40,
        ..first_order()
    };
    let reference = fit(&start, &population, &config);
    assert_eq!(reference.iterations.len(), 40);
    for exponent in [20, -20] {
        let c = 2f64.powi(exponent);
        let mut model = json(&format!("{FIX}/lmm.model.json"));
        for p in model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
        {
            p["value"] = (p["value"].as_f64().unwrap() * c).into();
        }
        let omega = &mut model["scientific_model"]["random_effects"][0]["covariance"];
        for row in omega.as_array_mut().unwrap() {
            for cell in row.as_array_mut().unwrap() {
                *cell = (cell.as_f64().unwrap() * c * c).into();
            }
        }
        let mut events = json(&format!("{FIX}/lmm.events.json"));
        for r in events["records"].as_array_mut().unwrap() {
            r["value"] = (r["value"].as_f64().unwrap() * c).into();
        }
        let scaled = fit(
            &plan_of(&serde_json::to_vec(&model).unwrap()),
            &population_of(&serde_json::to_vec(&events).unwrap()),
            &config,
        );
        // The same steps: the natural-gradient norm, the step's metric length and the ratio
        // agree iteration by iteration.
        let common = reference.iterations.len();
        assert_eq!(scaled.iterations.len(), common, "2^{exponent}");
        for (a, b) in scaled.iterations[..common]
            .iter()
            .zip(&reference.iterations[..common])
        {
            for (what, x, y) in [
                (
                    "natural gradient",
                    a.natural_gradient_norm,
                    b.natural_gradient_norm,
                ),
                ("step", a.step_norm, b.step_norm),
            ] {
                assert!(
                    (x - y).abs() <= 1e-6 * y.abs().max(1e-3),
                    "2^{exponent} iteration {} {what}: {x} vs {y}",
                    a.iteration
                );
            }
            // The ratio of reductions is a difference of two values of order `|L|`: compared
            // only while the reduction is resolvable beside them.
            if b.predicted_reduction.unwrap() > 1e-6 {
                let (x, y) = (a.ratio.unwrap(), b.ratio.unwrap());
                assert!(
                    (x - y).abs() <= 1e-6,
                    "2^{exponent} iteration {} ratio: {x} vs {y}",
                    a.iteration
                );
            }
        }
        for id in ["A", "B", "SIGMA_ADD"] {
            let (got, want) = (
                parameter(&scaled.model, id),
                parameter(&reference.model, id) * c,
            );
            assert!(
                (got - want).abs() <= 1e-9 * want.abs(),
                "2^{exponent} {id}: {got} vs {want}"
            );
        }
        // The value moves by n ln c: the density of data in other units.
        let n = population
            .subjects
            .iter()
            .map(|s| s.events.len())
            .sum::<usize>() as f64;
        let shift = scaled.objective - reference.objective;
        assert!(
            (shift - n * (exponent as f64) * std::f64::consts::LN_2).abs() <= 1e-6,
            "2^{exponent}: {shift}"
        );
    }
}
