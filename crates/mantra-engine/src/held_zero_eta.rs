//! Deterministic held-zero eta execution (issue #199): a random effect whose population variance
//! is held at exactly `0.0` contributes deterministically — its value is always exactly `0.0`, at
//! every derivative order, never a genuine per-subject latent to search over. Unlike the
//! *nonzero* held case (which needs no engine changes at all: it only excludes a coordinate from
//! the *fitting chart*, leaving the eta a real, still-searched-over per-subject latent, per
//! `mantra_model::held`), a zero-variance row/column makes `cholesky(&model.omega)` fail outright
//! — `same`'s "invert the full, still-PD matrix" trick doesn't apply.
//!
//! Reuses `iov_lumped`'s (issue #183) exact masking contract — `ExecutableModelPlan`'s generic
//! `*_masked` evaluators, which seed a masked eta index as a `SecondOrderDual`/`HigherOrderDual`
//! *constant* rather than a genuine coordinate, so it contributes exactly zero value *and* zero
//! derivative at every composition — with masked indices driven by `held_zero_omega_indices()`
//! (unconditional, every record) instead of `iov_lumped`'s per-occasion-segment active group.
//! Because held-zero masking has no segment structure at all, it needs none of
//! `iov_lumped_forward`'s per-segment machinery: this module calls the *plain* forward-simulation
//! primitives directly, just with the masked evaluators in place of the unmasked ones — mirroring
//! `iov_lumped`'s own round-3 precedent (`simulate_subject_with_iov_lumped_sensitivities`) of
//! building on the *joint* `[fixed_log; eta]` masked evaluator and splitting at `p`, so
//! `fixed_log_derivatives` comes out correct rather than fabricated.
//!
//! **Scope (issue #199), matching `iov_lumped`'s own current tier exactly**: the one-compartment
//! analytical kernel only, and only the entry points that already dispatch through a masked path
//! for `iov_lumped` (`conditional_nll_gradient`/`conditional_nll_gradient_hessian`/
//! `subject_data_fisher_information`, and therefore `EtaOptimizerMode::DampedNewton`/
//! `FisherScoring`). Every other kernel, and a model declaring `iov_lumped` *and* a held-zero
//! group simultaneously (composing the two masking sources is legitimate future work, not
//! attempted here), get an explicit, named rejection rather than a silent skip or a `cholesky`
//! crash. The population-level exact Laplace closure (`mantra-information`, `mantra fit`'s
//! default `rtr` optimizer among others) is rejected even earlier, at
//! `ExecutableModelPlan::reject_held_zero_omega` — it differentiates Omega's *natural* entries
//! through machinery that still inverts the literal full matrix.

use mantra_data::SubjectEvents;
use mantra_model::{CompiledComponent, ExecutableModelPlan, SecondOrderDual};
use mantra_types::{MantraError, Result};

use crate::dose_events;
use crate::{
    initial_series_covariate_state, simulate_subject_forward, ActiveCovariates,
    PredictionJointSecondOrderSensitivity, PredictionSensitivity,
};

/// Rejects, by name, a plan/context combination this module does not support: any kernel other
/// than the one-compartment analytical kernel, or a model declaring both `iov_lumped` and a
/// held-zero Omega group. Callers check `!model.held_zero_omega_indices().is_empty()` first, so
/// this only ever runs when there is something to reject or support.
pub(crate) fn reject_unsupported(model: &ExecutableModelPlan, context: &str) -> Result<()> {
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{context}: a model declaring both `iov_lumped` and a held-zero Omega group is not \
             yet supported (issue #199) — composing the two masking sources is legitimate future \
             work, not implemented here"
        )));
    }
    if !matches!(model.kernel, CompiledComponent::OneCompartmentLinear(_)) {
        return Err(MantraError::Unsupported(format!(
            "{context}: held-zero Omega groups are only supported for the one-compartment \
             analytical kernel (issue #199), matching `iov_lumped`'s own current scope"
        )));
    }
    Ok(())
}

/// The masked-eta analogue of `crate::simulate_subject_with_joint_second_order_sensitivities`'s
/// one-compartment branch: every held-zero eta index is seeded as a `SecondOrderDual` constant
/// (via `ExecutableModelPlan::joint_second_order_individual_values_masked`) rather than a genuine
/// coordinate, so it contributes exactly zero to this subject's `[fixed_log; eta]` gradient/
/// Hessian at every order — fixed-effect seeding is unaffected by masking, only the eta block of
/// each dual, exactly as `iov_lumped`'s own masked joint sensitivities work.
fn simulate_subject_with_held_zero_joint_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    reject_unsupported(
        model,
        "simulate_subject_with_held_zero_joint_second_order_sensitivities",
    )?;
    let masked: Vec<usize> = model.held_zero_omega_indices().into_iter().collect();
    // Issue #60, Stage 2: a held-zero-omega subject still binds a series-backed covariate the same
    // way an unmasked one does — masking only zeroes the held eta coordinates, not the covariate
    // resolution this module otherwise leaves entirely to `initial_series_covariate_state`/
    // `simulate_subject_forward`, exactly like `OneCompartmentLinearDispatch` itself.
    let (breakpoints, categorical_breakpoints, active_covariates) =
        initial_series_covariate_state(model, subject)?;
    let bound;
    let covariate_model = if model.series_backed_covariates.is_empty()
        && model.series_backed_categorical_covariates.is_empty()
        && model.has_covariate_occurred_series.is_empty()
    {
        model
    } else {
        bound = model
            .with_covariates(&active_covariates.numeric)?
            .with_categorical_covariates(&active_covariates.categorical)?;
        &bound
    };
    let individual = covariate_model.joint_second_order_individual_values_masked(eta, &masked)?;
    let cl = individual.clearance;
    let v = individual.volume;
    let ka = individual.absorption_rate;
    let initial = model.joint_initial_state_masked_second_order(eta, &masked)?;
    let dose_context = dose_events::styles::masked_second_order(model, eta, &masked, true)?;
    let recompute = |covariate_values: &ActiveCovariates| -> Result<(SecondOrderDual, SecondOrderDual, Option<SecondOrderDual>)> {
        let individual = model
            .with_covariates(&covariate_values.numeric)?
            .with_categorical_covariates(&covariate_values.categorical)?
            .joint_second_order_individual_values_masked(eta, &masked)?;
        Ok((individual.clearance, individual.volume, individual.absorption_rate))
    };
    Ok(simulate_subject_forward(
        model,
        subject,
        cl,
        v,
        ka,
        &initial,
        dose_context.as_ref(),
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        &recompute,
        None,
    )?
    .into_iter()
    .map(
        |(prediction, value)| PredictionJointSecondOrderSensitivity {
            prediction,
            gradient: value.gradient,
            hessian: value.hessian.to_rows(),
        },
    )
    .collect())
}

/// Eta-only second-order sensitivities for a model with a held-zero Omega group (issue #199): a
/// repack of [`simulate_subject_with_held_zero_joint_second_order_sensitivities`]'s already-masked
/// gradient/Hessian, splitting off the eta block at `p` and discarding the fixed-fixed/fixed-eta
/// Hessian blocks — the mechanism `conditional_nll_gradient_hessian`'s per-subject conditional-
/// mode search needs to leave a held-zero coordinate provably unmoved (zero gradient, zero
/// Hessian row/column, so a damped-Newton step there is exactly zero for every ridge value).
pub(crate) fn simulate_subject_with_held_zero_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::PredictionSecondOrderSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    Ok(
        simulate_subject_with_held_zero_joint_second_order_sensitivities(model, subject, eta)?
            .into_iter()
            .map(|sensitivity| crate::PredictionSecondOrderSensitivity {
                prediction: sensitivity.prediction,
                eta_gradient: sensitivity.gradient[p..].to_vec(),
                eta_hessian: sensitivity.hessian[p..]
                    .iter()
                    .map(|row| row[p..].to_vec())
                    .collect(),
            })
            .collect(),
    )
}

/// First-order-only `[fixed_log; eta]` sensitivities for a model with a held-zero Omega group
/// (issue #199): a repack of
/// [`simulate_subject_with_held_zero_joint_second_order_sensitivities`]'s already-masked
/// gradient, discarding the Hessian — mirrors `iov_lumped`'s own round-3 precedent
/// (`simulate_subject_with_iov_lumped_sensitivities`) exactly, needed so
/// `EtaOptimizerMode::FisherScoring`'s gradient-only step (`conditional_nll_gradient`) and
/// `subject_data_fisher_information` reach a held-zero model.
pub(crate) fn simulate_subject_with_held_zero_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    Ok(
        simulate_subject_with_held_zero_joint_second_order_sensitivities(model, subject, eta)?
            .into_iter()
            .map(|sensitivity| PredictionSensitivity {
                prediction: sensitivity.prediction,
                fixed_log_derivatives: sensitivity.gradient[..p].to_vec(),
                eta_derivatives: sensitivity.gradient[p..].to_vec(),
            })
            .collect(),
    )
}
