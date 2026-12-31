//! Issue #494: the Gaussian variational bound where a subject's data are more than its records' term
//! (`docs/variational.md`): FREM covariates of each kind, population mixtures, and records that read
//! a cell of Omega. `frem_fit.rs` holds the case with an exact answer.
//!
//! The two schedules descend one function, so where the profiled one ends the alternation finds
//! nothing lower.

#[path = "support/layered_plans.rs"]
mod layered;

use layered::{cases, Case};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::variational::{PopulationOptimizer, VariationalFitResult};
use mantra_fit::{
    fit_variational, FitConfig, PopulationObjective, VariationalPolicy, VariationalSchedule,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};

const PROFILED: VariationalSchedule = VariationalSchedule::Profiled { posterior_steps: 3 };
const ALTERNATING: VariationalSchedule = VariationalSchedule::Alternating {
    posterior_steps: 25,
    population_steps: 1,
    population_optimizer: PopulationOptimizer::Lbfgs,
    closed_form: true,
};

fn fit(
    case: &Case,
    plan: &ExecutableModelPlan,
    schedule: VariationalSchedule,
    iterations: usize,
    threads: usize,
) -> VariationalFitResult {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    // Under the prior: eight to ten subjects do not hold every covariance off its boundary.
    let config = FitConfig {
        population_objective: PopulationObjective::GaussianVariationalBound,
        population_prior: Some(Box::new(case.prior.clone())),
        variational: Some(VariationalPolicy {
            schedule,
            iterations,
            draws: 16,
            gradient_tolerance: 1e-3,
            ..VariationalPolicy::default()
        }),
        ..FitConfig::default()
    };
    fit_variational(plan, &case.population, &policy, &config)
        .unwrap_or_else(|error| panic!("{}: {error}", case.name))
}

/// Fails under: a gradient of the shared parameters that leaves a layer out (the profiled run would
/// stop above the point the alternation then finds), or a schedule that scores another function.
#[test]
fn the_schedules_agree_where_the_profiled_one_ends() {
    for case in cases() {
        let profiled = fit(&case, &case.plan, PROFILED, 400, 8);
        let there = profiled.model.compile().unwrap();
        let there = bind_series_backed_covariates(there, &case.population.declarations).unwrap();
        let alternating = fit(&case, &there, ALTERNATING, 40, 8);
        let (a, b) = (
            profiled.training_objective.unwrap(),
            alternating.training_objective.unwrap(),
        );
        eprintln!(
            "{}: {a} ({:?}), {b} ({:?})",
            case.name, profiled.stop, alternating.stop
        );
        assert!((a - b).abs() < 1e-2, "{}: {a} against {b}", case.name);
    }
}

#[test]
fn a_run_is_the_same_bits_at_every_thread_count() {
    for case in cases() {
        let of =
            |threads| serde_json::to_string(&fit(&case, &case.plan, PROFILED, 3, threads)).unwrap();
        assert_eq!(of(1), of(4), "{}", case.name);
    }
}
