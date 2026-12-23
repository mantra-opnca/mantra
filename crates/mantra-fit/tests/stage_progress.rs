//! A stage whose iterates have no objective of the fit's to report (SAEM, importance-sampling EM,
//! the variational stage) counts its iterations to a progress observer, so that a long run is
//! not silent; and what an observer sees moves no result.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, LMM_MODEL};

use mantra_exec::progress::{observe, IterationSnapshot, Loop, Observer, Unit};
use mantra_fit::{
    fit_importance_em, fit_saem, fit_variational, FitConfig, ImportanceEmPolicy,
    PopulationObjective, SaemPolicy, VariationalPolicy,
};
use mantra_model::RuntimePolicy;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Seen(Mutex<Vec<(usize, Option<usize>)>>);

impl Observer for Seen {
    fn iteration(&self, _: Loop, _: &IterationSnapshot<'_>) {}
    fn advance(&self, unit: Unit, completed: usize, total: Option<usize>) {
        if unit == Unit::StageIteration {
            self.0.lock().unwrap().push((completed, total));
        }
    }
}

/// Runs `stage` unobserved and observed: the same result, and a count from zero up by one.
fn counted<T: PartialEq + std::fmt::Debug>(stage: impl Fn() -> T, total: usize) {
    let seen = Arc::new(Seen::default());
    let alone = stage();
    let observed = observe(seen.clone(), &stage);
    assert_eq!(alone, observed, "an observer moved the result");
    let counts = seen.0.lock().unwrap();
    assert!(counts.len() > 1, "no iteration was counted: {counts:?}");
    for (k, count) in counts.iter().enumerate() {
        assert_eq!(*count, (k, Some(total)));
    }
    assert!(counts.len() <= total + 1);
}

#[test]
fn a_stage_without_an_objective_per_iterate_counts_its_iterations() {
    let model = plan(LMM_MODEL);
    let (_, population) = lmm_data(8);
    let policy = RuntimePolicy::default();

    let saem = SaemPolicy {
        adaptation_iterations: 3,
        burn_in_iterations: 4,
        accumulation_iterations: 3,
        ..SaemPolicy::default()
    };
    // The adaptation is part of the burn-in.
    let total = 7;
    let config = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(saem),
        ..FitConfig::default()
    };
    counted(
        || {
            fit_saem(&model, &population, &policy, &config)
                .unwrap()
                .model
        },
        total,
    );

    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy {
            iterations: 3,
            ..ImportanceEmPolicy::default()
        }),
        ..FitConfig::default()
    };
    counted(
        || {
            fit_importance_em(&model, &population, &policy, &config)
                .unwrap()
                .model
        },
        3,
    );

    let config = FitConfig {
        population_objective: PopulationObjective::GaussianVariationalBound,
        variational: Some(VariationalPolicy {
            iterations: 4,
            ..VariationalPolicy::default()
        }),
        ..FitConfig::default()
    };
    counted(
        || {
            fit_variational(&model, &population, &policy, &config)
                .unwrap()
                .model
        },
        4,
    );
}
