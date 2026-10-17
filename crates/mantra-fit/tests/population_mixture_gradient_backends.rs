//! A `population_mixture` plan's gradient under the two gradient backends. The dense implicit
//! closure and the implicit adjoint are different computations of the same gradient, so the first
//! iteration of a fit, which reads the gradient at the start, must report the same gradient norm
//! under either; the adjoint backend is refused by name where it has no Hessian to supply.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{LaplaceGradientBackend, RuntimePolicy};
use mantra_types::MantraError;
use serde_json::json;
use support::{two_class_mixture_model, CL_FAST, CL_SLOW};

fn policy(backend: LaplaceGradientBackend) -> RuntimePolicy {
    RuntimePolicy {
        laplace_gradient_backend: backend,
        ..RuntimePolicy::default()
    }
}

fn first_gradient_norm(
    optimizer: OptimizerKind,
    weights: serde_json::Value,
    backend: LaplaceGradientBackend,
) -> f64 {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let initial = two_class_mixture_model(midpoint - 0.4, midpoint + 0.4, weights);
    let result = fit_with_optimizer(
        optimizer,
        &initial,
        &support::balanced_truth_population(),
        &policy(backend),
        &FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        },
    )
    .expect("the fit runs");
    assert!(!result.iterations.is_empty());
    result.iterations[0].gradient_norm
}

#[test]
fn the_adjoint_and_the_closure_report_the_same_starting_gradient_for_a_mixture() {
    for optimizer in [OptimizerKind::Lbfgs, OptimizerKind::Bfgs] {
        for weights in [
            json!({"kind": "fixed", "values": [0.5, 0.5]}),
            json!({"kind": "fit", "initial": [0.4, 0.6]}),
        ] {
            let closure = first_gradient_norm(
                optimizer,
                weights.clone(),
                LaplaceGradientBackend::FullImplicitClosure,
            );
            let adjoint = first_gradient_norm(
                optimizer,
                weights.clone(),
                LaplaceGradientBackend::ImplicitAdjoint,
            );
            assert!(closure > 1e-3, "a start away from the optimum: {closure}");
            assert!(
                (adjoint - closure).abs() <= 1e-6 * closure,
                "{optimizer:?} {weights}: adjoint {adjoint} vs closure {closure}"
            );
        }
    }
}

#[test]
fn riemannian_bfgs_refuses_a_mixture_under_the_adjoint_backend_by_name() {
    let initial = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let result = fit_with_optimizer(
        OptimizerKind::Rbfgs,
        &initial,
        &support::balanced_truth_population(),
        &policy(LaplaceGradientBackend::ImplicitAdjoint),
        &FitConfig {
            max_iterations: 1,
            ..FitConfig::default()
        },
    );
    match result {
        Err(MantraError::Unsupported(message)) => assert!(
            message
                .starts_with("fit_rbfgs does not yet support fitting a population_mixture model"),
            "{message}"
        ),
        other => panic!("expected the refusal, got {:?}", other.err()),
    }
}
