//! The declared marginal approximation of a fit (issue #252): checks that an optimizer, plan and
//! policy can honor the requested `FitConfig::marginal_approximation`.
//!
//! `LaplaceContinuous` (the default, and `AdaptiveGaussHermiteContinuous { 1 }`, which resolves to
//! it) is every fit's historical objective and needs no check. A multi-node request is honored
//! only where the objective, its exact gradient and its curvature are all routed through the same
//! finite-`n` grid; anywhere else it is an explicit error, never a silent one-node fallback and
//! never a Laplace gradient driving an AGQ line search.
//!
//! Where a new optimizer goes: its row in `catalog.rs` carries `marginal_approximation`, which this
//! module reads; flip it only with a test that the optimizer's fit minimizes the AGQ objective
//! (`tests/marginal_approximation.rs`).

use mantra_model::{
    ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation, QuadratureGrid,
    RtrCurvature, RuntimePolicy,
};
use mantra_types::{MantraError, Result};

use crate::catalog::OptimizerKind;
use crate::FitConfig;

/// Rejects every combination the requested approximation cannot be honored under.
pub(crate) fn validate_marginal_approximation(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<()> {
    let nodes = match config.marginal_approximation.kind() {
        mantra_model::ApproximationKind::Laplace => return Ok(()),
        mantra_model::ApproximationKind::AdaptiveGaussHermite(spec) => spec,
        mantra_model::ApproximationKind::ExpectedCurvature => {
            return validate_expected_curvature(optimizer, initial, policy);
        }
    };
    let spec = optimizer.spec();
    if !spec.marginal_approximation {
        return Err(MantraError::Unsupported(format!(
            "{} does not support AdaptiveGaussHermiteContinuous ({nodes} nodes per dimension): its \
             objective, gradient and curvature are not routed through the adaptive grid, and \
             running it would optimize LaplaceContinuous under the AGQ name (issue #252)",
            spec.entry_point
        )));
    }
    mantra_engine::reject_adaptive_quadrature_scope(initial, policy, spec.entry_point)?;
    if policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint {
        return Err(MantraError::Unsupported(format!(
            "{}: laplace_gradient_backend = implicit_adjoint is the Laplace adjoint; the adaptive \
             Gauss-Hermite gradient is the full implicit closure through the node map (issue #252)",
            spec.entry_point
        )));
    }
    if policy.rtr_curvature != RtrCurvature::Exact {
        return Err(MantraError::Unsupported(format!(
            "{}: rtr_curvature = adaptive drops the log-determinant's second derivative, which \
             has no adaptive Gauss-Hermite analogue; the AGQ curvature is exact (issue #252)",
            spec.entry_point
        )));
    }
    QuadratureGrid::plan(
        nodes.nodes_per_dimension,
        initial.eta_dimension(),
        policy.max_quadrature_points_per_subject,
    )?;
    Ok(())
}

/// `LaplaceExpectedCurvatureContinuous` (issue #222) is honored where the optimizer routes every
/// non-Laplace approximation through the shared closure dispatcher (`adaptive_closure.rs`), the
/// plan is in the objective's declared scope, and the gradient and curvature are its exact ones.
fn validate_expected_curvature(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    let spec = optimizer.spec();
    if !spec.marginal_approximation {
        return Err(MantraError::Unsupported(format!(
            "{} does not support LaplaceExpectedCurvatureContinuous: its objective, gradient and \
             curvature are not routed through the expected-curvature closure, and running it \
             would optimize LaplaceContinuous under another name (issue #222)",
            spec.entry_point
        )));
    }
    mantra_engine::expected_curvature::reject_expected_curvature_scope(
        initial,
        policy,
        spec.entry_point,
    )?;
    if policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint {
        return Err(MantraError::Unsupported(format!(
            "{}: laplace_gradient_backend = implicit_adjoint is the Laplace adjoint; the \
             expected-curvature gradient is its own full closure (issue #222)",
            spec.entry_point
        )));
    }
    if policy.rtr_curvature != RtrCurvature::Exact {
        return Err(MantraError::Unsupported(format!(
            "{}: rtr_curvature = adaptive drops the exact log-determinant's second derivative; the \
             expected-curvature Hessian is exact (issue #222)",
            spec.entry_point
        )));
    }
    Ok(())
}

/// A fit path that integrates a hierarchical latent space (occasion, group, group+occasion, a
/// group chain) or has no marginal-approximation choice at all rejects a multi-node request by
/// name: AGQ over a stacked `[eta; kappa]` vector is a separate derivation whose tensor cost is
/// `n^(q_eta + K q_kappa)` (issue #252, non-goals).
pub(crate) fn reject_for_entry_point(
    approximation: MarginalApproximation,
    entry_point: &str,
) -> Result<()> {
    match approximation.kind() {
        mantra_model::ApproximationKind::Laplace => Ok(()),
        mantra_model::ApproximationKind::AdaptiveGaussHermite(nodes) => {
            Err(MantraError::Unsupported(format!(
                "{entry_point} does not support AdaptiveGaussHermiteContinuous ({nodes} nodes per \
                 dimension): it integrates a hierarchical latent space whose adaptive tensor grid \
                 is not derived (issue #252 covers the plain single-level subject random-effect \
                 path)"
            )))
        }
        mantra_model::ApproximationKind::ExpectedCurvature => {
            Err(MantraError::Unsupported(format!(
                "{entry_point} does not support LaplaceExpectedCurvatureContinuous: its \
                 expected-information curvature is derived for the plain single-level subject \
                 random-effect path only (issue #222)"
            )))
        }
    }
}
