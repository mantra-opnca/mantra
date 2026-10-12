//! The default sufficient-decrease constant of the line-search optimizers on the fit it was
//! changed for (issue #278).
//!
//! `validation/random_effect_transforms`' `heavy_tail_t_dist` fixture at its perturbed start: the
//! data have heavy tails, the start has an Omega of `0.06` on `ETA_CL` and `df = 30`, and the
//! natural-gradient direction asks for `+22` in that effect's logged standard deviation. The
//! objective at the resulting variance of `7.6e17` is `39` lower than at the start, against a
//! decrease of `1.3e5` the gradient predicts. The Armijo test at `c1 = 1e-4` asks for `13` and
//! takes the step, and the fit is stranded where its information matrix is numerically singular
//! (`Rbfgs` stopped after 10 iterations at `2758`, `Fisher` after 3 at `3494`; the default `Rtr`
//! converges at `-218.55`). At the default `1e-2` the step is refused and the search backtracks.

use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind, StoppingPolicy};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

/// The constant every line-search optimizer ran before issue #278.
const TEXTBOOK_C1: f64 = 1e-4;

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/random_effect_transforms/reports/shash_kurtosis_only.declared_heavy_tail_t_dist.perturbed_start.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(include_bytes!(
            "../../../validation/random_effect_transforms/fixtures/shash_kurtosis_only.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    (plan, population)
}

fn fit(optimizer: OptimizerKind, max_iterations: usize, armijo_c1: Option<f64>) -> FitResult {
    let (plan, population) = fixture();
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        retry_captured_subjects: true,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations,
        stopping: StoppingPolicy {
            armijo_c1,
            ..StoppingPolicy::default()
        },
        ..FitConfig::default()
    };
    fit_with_optimizer(optimizer, &plan, &population, &policy, &config).unwrap()
}

fn omega_cl(result: &FitResult) -> f64 {
    result.model.random_effects[0].covariance[0][0]
}

/// One iteration is enough to see it: at `1e-4` the first accepted step multiplies the variance
/// of `ETA_CL` by `e^44`; at the default that step is refused and the one taken leaves the
/// variance within a few orders of its start.
#[test]
fn a_step_that_delivers_a_sliver_of_the_predicted_decrease_is_refused() {
    let textbook = fit(OptimizerKind::Rbfgs, 1, Some(TEXTBOOK_C1));
    assert!(omega_cl(&textbook) > 1e15, "{}", omega_cl(&textbook));
    let default = fit(OptimizerKind::Rbfgs, 1, None);
    assert!(omega_cl(&default) < 1e6, "{}", omega_cl(&default));
    assert!(default.objective < textbook.objective);
}

/// Run on: at the default `Rbfgs` reaches the optimum the default optimizer does and `Fisher`
/// gets within a few nats of it in its budget; at `1e-4` each is stranded thousands of nats away.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn rbfgs_and_fisher_fit_a_badly_started_transform_model() {
    let optimum = -218.554;
    let rbfgs = fit(OptimizerKind::Rbfgs, 150, None);
    assert!(rbfgs.converged, "{:?}", rbfgs.iterations.last());
    assert!(
        (rbfgs.objective - optimum).abs() < 1e-2,
        "{}",
        rbfgs.objective
    );
    let fisher = fit(OptimizerKind::Fisher, 150, None);
    assert!(fisher.objective < optimum + 10.0, "{}", fisher.objective);
    for optimizer in [OptimizerKind::Rbfgs, OptimizerKind::Fisher] {
        let textbook = fit(optimizer, 150, Some(TEXTBOOK_C1));
        assert!(
            !textbook.converged && textbook.objective > 1000.0,
            "{optimizer:?}: {}",
            textbook.objective
        );
    }
}
