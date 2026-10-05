//! The eta predictor-corrector reaches the fit the plain warm start reaches.

use super::support::*;
use crate::*;
use mantra_model::RuntimePolicy;
use mantra_types::MantraError;

/// Issue #138's decision-gate evidence: the predictor only *proposes* a conditional-mode
/// starting point, so `fit_natural_gradient` (via `run_descent`) with the predictor on must
/// converge to the same stationary point as with it off — same fixed/Omega/residual
/// estimates, same objective — not merely "close," since both runs use the identical exact
/// stationarity/curvature convergence test and share no randomness. A predictor bug that
/// corrupts the accepted-point sensitivity, the `[fixed;omega;residual]` vs.
/// `[fixed;residual;omega]` reordering, or the non-finite-rejection fallback would plausibly
/// still "converge" to a nearby but measurably different point, so this compares tightly, not
/// just qualitatively.
#[test]
fn predictor_corrector_line_search_continuation_matches_baseline_fit() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let baseline_policy = RuntimePolicy::default();
    let baseline = fit_natural_gradient(&initial, &population, &baseline_policy, &config).unwrap();

    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
        ..RuntimePolicy::default()
    };
    let predicted =
        fit_natural_gradient(&initial, &population, &predictor_policy, &config).unwrap();

    assert!(
        (baseline.objective - predicted.objective).abs() < 1e-6,
        "baseline objective {} vs predictor-corrector objective {} disagree",
        baseline.objective,
        predicted.objective
    );
    for parameter in ["CL", "V", "SIGMA_ADD"] {
        let baseline_value = baseline
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        let predicted_value = predicted
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        assert!(
            (baseline_value - predicted_value).abs() < 1e-6,
            "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
        );
    }
    for (baseline_row, predicted_row) in baseline.model.random_effects[0]
        .covariance
        .iter()
        .zip(&predicted.model.random_effects[0].covariance)
    {
        for (b, p) in baseline_row.iter().zip(predicted_row) {
            assert!((b - p).abs() < 1e-6, "Omega entry {b} vs {p} disagree");
        }
    }
}

/// Same comparison as above but for `AcceptedStep` (predicts only the first/undamped trial
/// each outer iteration) — the cheaper of the two predictor modes must be just as exact.
#[test]
fn predictor_corrector_accepted_step_only_matches_baseline_fit() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let baseline =
        fit_natural_gradient(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let predicted =
        fit_natural_gradient(&initial, &population, &predictor_policy, &config).unwrap();

    assert!(
        (baseline.objective - predicted.objective).abs() < 1e-6,
        "baseline objective {} vs predictor-corrector objective {} disagree",
        baseline.objective,
        predicted.objective
    );
}

/// Issue #138's "no silent shortcuts" safeguard: `ImplicitAdjoint` never forms
/// `d(eta_hat)/d(theta)`, so combining it with a non-`Off` predictor must be an explicit
/// error, not a quiet no-op.
#[test]
fn eta_predictor_with_implicit_adjoint_backend_is_an_explicit_error() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
        laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
        ..RuntimePolicy::default()
    };
    let config = FitConfig::default();
    let error = fit_natural_gradient(&initial, &population, &policy, &config).unwrap_err();
    assert!(error.to_string().contains("implicit_adjoint"));
}

/// Issue #256: the IFT predictor (issue #138) now composes with `rtr_curvature = adaptive`: the sensitivity closure assembles
/// the same cheap Hessian, the fit reaches the optimum the adaptive fit without the predictor reaches, and it still
/// reports its curvature phase. (The predictor only moves where a trial's mode search starts, so the objectives agree to
/// the search tolerance, not bit for bit.)
#[test]
fn rtr_adaptive_curvature_composes_with_the_eta_predictor() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let adaptive_policy = RuntimePolicy {
        rtr_curvature: mantra_model::RtrCurvature::Adaptive,
        ..RuntimePolicy::default()
    };
    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
        ..adaptive_policy.clone()
    };
    let plain = fit_rtr(&initial, &population, &adaptive_policy, &config).unwrap();
    let predicted = fit_rtr(&initial, &population, &predictor_policy, &config).unwrap();
    assert!(plain.converged && predicted.converged);
    assert!(
        (plain.objective - predicted.objective).abs() < 1e-5,
        "adaptive {} vs adaptive with predictor {}",
        plain.objective,
        predicted.objective
    );
    assert!(
        predicted
            .boundary_diagnostics
            .iter()
            .any(|d| d.starts_with("rtr_curvature = adaptive")),
        "{:?}",
        predicted.boundary_diagnostics
    );
}

#[test]
fn rtr_predictor_corrector_matches_baseline_fit() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let baseline = fit_rtr(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
        ..RuntimePolicy::default()
    };
    let predicted = fit_rtr(&initial, &population, &predictor_policy, &config).unwrap();

    assert!(
        (baseline.objective - predicted.objective).abs() < 1e-6,
        "baseline objective {} vs predictor-corrector objective {} disagree",
        baseline.objective,
        predicted.objective
    );
    for parameter in ["CL", "V", "SIGMA_ADD"] {
        let baseline_value = baseline
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        let predicted_value = predicted
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        assert!(
            (baseline_value - predicted_value).abs() < 1e-6,
            "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
        );
    }
    for (baseline_row, predicted_row) in baseline.model.random_effects[0]
        .covariance
        .iter()
        .zip(&predicted.model.random_effects[0].covariance)
    {
        for (b, p) in baseline_row.iter().zip(predicted_row) {
            assert!((b - p).abs() < 1e-6, "Omega entry {b} vs {p} disagree");
        }
    }
}

/// Issue #142's decision-gate evidence for R-BFGS, mirroring
/// `predictor_corrector_line_search_continuation_matches_baseline_fit`/
/// `predictor_corrector_accepted_step_only_matches_baseline_fit` above. Unlike RTR, R-BFGS has
/// a genuine backtracking line search, so both predictor modes are exercised distinctly.
#[test]
fn rbfgs_predictor_corrector_line_search_continuation_matches_baseline_fit() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let baseline = fit_rbfgs(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStepAndLineSearch,
        ..RuntimePolicy::default()
    };
    let predicted = fit_rbfgs(&initial, &population, &predictor_policy, &config).unwrap();

    assert!(
        (baseline.objective - predicted.objective).abs() < 1e-6,
        "baseline objective {} vs predictor-corrector objective {} disagree",
        baseline.objective,
        predicted.objective
    );
    for parameter in ["CL", "V", "SIGMA_ADD"] {
        let baseline_value = baseline
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        let predicted_value = predicted
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == parameter)
            .unwrap()
            .value;
        assert!(
            (baseline_value - predicted_value).abs() < 1e-6,
            "{parameter}: baseline {baseline_value} vs predictor-corrector {predicted_value} disagree"
        );
    }
}

/// Same comparison as above but for `AcceptedStep` (predicts only the first/undamped trial
/// each outer iteration) on R-BFGS — the cheaper of the two predictor modes must be just as
/// exact.
#[test]
fn rbfgs_predictor_corrector_accepted_step_only_matches_baseline_fit() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };

    let baseline = fit_rbfgs(&initial, &population, &RuntimePolicy::default(), &config).unwrap();

    let predictor_policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let predicted = fit_rbfgs(&initial, &population, &predictor_policy, &config).unwrap();

    assert!(
        (baseline.objective - predicted.objective).abs() < 1e-6,
        "baseline objective {} vs predictor-corrector objective {} disagree",
        baseline.objective,
        predicted.objective
    );
}

/// Issue #21 round 6: `JointSimultaneous` carries `eta` as shared joint state rather than
/// re-profiling it per outer iteration, so a non-default `eta_predictor` has nothing to
/// accelerate and must be rejected rather than silently ignored.
#[test]
fn joint_simultaneous_rejects_non_default_eta_predictor() {
    let population = truth_population();
    let initial = perturbed_initial_model();
    let policy = RuntimePolicy {
        eta_predictor: mantra_model::EtaPredictorMode::AcceptedStep,
        ..RuntimePolicy::default()
    };
    let config = FitConfig::default();

    let error = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &initial,
        &population,
        &policy,
        &config,
    )
    .unwrap_err();
    assert!(
        matches!(&error, MantraError::Validation(m) if m.contains("JointSimultaneous")),
        "{error}"
    );
}
