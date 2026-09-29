//! Initial compartment amounts and reset handling shared by every kernel (issue #105).
//!
//! A model's `initial_state` is compiled into `ExecutableModelPlan::initial_state` and evaluated by
//! `ExecutableModelPlan::initial_state_forward` at whatever coordinate seeding the calling
//! derivative style already uses for its individual parameters, so a parameter-valued baseline
//! carries exact sensitivities through the same chain rule as every other individual quantity. The
//! helpers here only pick the seeding for each style; kernels consume the resulting
//! `Vec<Option<T>>` (empty = the model declares no baseline; `None` = zero).

use crate::ode;
use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, GradingPolicy, HigherOrderDual, SecondOrderDual,
};
use mantra_types::{MantraError, Result};

/// One slot per `CompiledComponent::compartment_names()` entry, or empty when no baseline is
/// declared. `None` means the compartment starts (and resets) at exactly zero.
pub(crate) type InitialAmounts<T> = Vec<Option<T>>;

/// The declared amount of compartment `index`, or an exact zero carrying no sensitivity.
pub(crate) fn amount_or_zero<T: DualNumber>(
    initial: &[Option<T>],
    index: usize,
    dimension: usize,
) -> T {
    initial
        .get(index)
        .and_then(Option::as_ref)
        .cloned()
        .unwrap_or_else(|| T::constant(0.0, dimension))
}

/// The compartment indices a reset event addresses: every compartment when `named` is empty,
/// otherwise the named ones. An unknown name is an explicit error, never a silent no-op.
pub(crate) fn reset_indices(model: &ExecutableModelPlan, named: &[String]) -> Result<Vec<usize>> {
    let names = model.kernel.compartment_names();
    if named.is_empty() {
        return Ok((0..names.len()).collect());
    }
    named
        .iter()
        .map(|name| {
            names
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "reset names compartment {name:?}, which the model's component does not \
declare (addressable: {})",
                        names.join(", ")
                    ))
                })
        })
        .collect()
}

/// Value-only style: constants carrying no derivative (dimension 0), matching `simulate_subject`.
pub(crate) fn value_style(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<InitialAmounts<ForwardValue>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let dimension = model
        .decision_seeds
        .as_ref()
        .map_or(0, |layout| layout.dimension);
    let fixed = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                ForwardValue::constant(parameter.value, dimension),
            )
        })
        .collect();
    let random = model
        .eta_ids
        .iter()
        .cloned()
        .zip(
            eta.iter()
                .map(|value| ForwardValue::constant(*value, dimension)),
        )
        .collect();
    model.initial_state_forward(&fixed, &random, dimension)
}

/// First-order style over the joint `[fixed_log; eta]` coordinate.
pub(crate) fn first_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<InitialAmounts<ForwardValue>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let (fixed, random) = ode::seed_fixed_and_random(model, eta);
    model.initial_state_forward(
        &fixed,
        &random,
        model.fixed_parameter_ids.len() + model.eta_ids.len(),
    )
}

/// Second-order style over the eta-only coordinate.
pub(crate) fn second_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<InitialAmounts<SecondOrderDual>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let (fixed, random) = ode::seed_eta_second_order(model, eta);
    model.initial_state_forward(&fixed, &random, model.eta_ids.len())
}

/// Second-order style over the joint `[fixed_log; eta]` coordinate.
pub(crate) fn joint_second_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> Result<InitialAmounts<SecondOrderDual>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let (fixed, random) = ode::seed_joint_second_order(model, eta);
    model.initial_state_forward(
        &fixed,
        &random,
        model.fixed_parameter_ids.len() + model.eta_ids.len(),
    )
}

/// Group-aware sibling of [`joint_second_order`] (issue #81 axis 1 phase 4b-ii-A): second-order
/// style over the joint `[fixed_log; eta; group]` coordinate.
pub(crate) fn joint_second_order_with_group(
    model: &ExecutableModelPlan,
    eta: &[f64],
    group: &[f64],
) -> Result<InitialAmounts<SecondOrderDual>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let (fixed, random) = ode::seed_joint_second_order_with_group(model, eta, group);
    model.initial_state_forward(
        &fixed,
        &random,
        model.fixed_parameter_ids.len() + model.eta_ids.len() + group.len(),
    )
}

/// Higher-order style over the joint coordinate (plus the optional direction column).
pub(crate) fn joint_higher_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
) -> Result<InitialAmounts<HigherOrderDual>> {
    if model.initial_state.is_empty() {
        return Ok(Vec::new());
    }
    let (fixed, random) = ode::seed_joint_higher_order_through_directed(
        model,
        eta,
        max_order,
        policy,
        fixed_direction,
    );
    let dimension = model.fixed_parameter_ids.len()
        + model.eta_ids.len()
        + usize::from(fixed_direction.is_some());
    model.initial_state_forward(&fixed, &random, dimension)
}
