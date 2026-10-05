//! Policy checks that depend on which optimizer runs: the eta predictor and the RTR curvature
//! choice are errors, not silently ignored, where an optimizer cannot honor them.

use crate::*;
use mantra_model::{EtaPredictorMode, ExecutableModelPlan, LaplaceGradientBackend, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// Rejects `RuntimePolicy` combinations issue #138's predictor-corrector can't honor rather than
/// silently no-op'ing them (CLAUDE.md's "no silent shortcuts" convention): `ImplicitAdjoint`
/// deliberately never forms `d(eta_hat)/d(theta)` (that's the entire point of the adjoint trick —
/// see `subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`). Issue #142 extended
/// the two scopes (originally only `run_descent`'s optimizer family and `bfgs.rs`) into `rtr.rs`/
/// `rbfgs.rs` as well, so every `OptimizerKind` now supports `eta_predictor`; this backend check
/// is the only remaining restriction.
pub(crate) fn validate_eta_predictor_backend(policy: &RuntimePolicy) -> Result<()> {
    if policy.eta_predictor != EtaPredictorMode::Off
        && policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint
    {
        return Err(MantraError::Validation(
            "eta_predictor requires laplace_gradient_backend = full_implicit_closure; \
             implicit_adjoint deliberately never forms d(eta_hat)/d(theta) (issue #138)"
                .into(),
        ));
    }
    Ok(())
}

/// Issue #142: every `OptimizerKind` now wires `eta_predictor` (see `rtr.rs`/`rbfgs.rs`), so this
/// reduces to the shared backend check. Kept as its own named function — rather than inlining
/// `validate_eta_predictor_backend` at each call site — so a future optimizer addition has an
/// obvious, single place to add a deliberate restriction rather than falling through silently.
///
/// `JointSimultaneous` (issue #21) is exactly that future case: it carries `eta` as shared joint
/// iteration state rather than re-profiling each subject's conditional mode independently every
/// outer iteration, so there is no per-subject warm-start for a predictor to accelerate — a
/// non-default `eta_predictor` would be silently ignored rather than doing anything, which
/// CLAUDE.md's "no silent shortcuts" convention rules out.
pub(crate) fn validate_eta_predictor_policy(
    optimizer: OptimizerKind,
    policy: &RuntimePolicy,
) -> Result<()> {
    if !optimizer.spec().eta_predictor && policy.eta_predictor != EtaPredictorMode::Off {
        return Err(MantraError::Validation(
            "eta_predictor has no effect under OptimizerKind::JointSimultaneous: it carries eta \
             as shared joint iteration state instead of re-profiling per-subject conditional \
             modes each outer iteration, so there is no predictor warm-start to accelerate \
             (issue #21)"
                .into(),
        ));
    }
    validate_eta_predictor_backend(policy)
}

/// Issue #256 gate A: `RtrCurvature::Adaptive` is read only by the dense `FullImplicitClosure` Hessian of
/// `OptimizerKind::Rtr`, so any other combination is rejected rather than silently running the exact Hessian.
pub(crate) fn validate_rtr_curvature_policy(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> Result<()> {
    if policy.rtr_curvature == mantra_model::RtrCurvature::Exact {
        return Ok(());
    }
    let reason = if !optimizer.spec().adaptive_curvature {
        "only OptimizerKind::Rtr builds a trust-region Hessian from the closure"
    } else if policy.laplace_gradient_backend == LaplaceGradientBackend::ImplicitAdjoint {
        "the implicit-adjoint backend applies the Hessian matrix-free and has no dense closure Hessian to approximate"
    } else if initial.population_mixture.is_some() {
        "the population_mixture closure assembles its own Hessian"
    } else {
        return Ok(());
    };
    Err(MantraError::Validation(format!(
        "rtr_curvature = adaptive is not supported here: {reason} (issue #256)"
    )))
}
