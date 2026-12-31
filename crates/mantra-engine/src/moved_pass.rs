//! The observation term over a few of the joint coordinates (issue #480): what the EM M-step
//! reads of a draw, whose latent vector is held and most of whose fixed effects the closed form
//! has already moved.
//!
//! [`observation_nll_over`] gives the entries of
//! [`observation_nll_joint_gradient_hessian`] at the coordinates asked for, bit for bit. Where
//! [`moved_fixed`] admits the plan, its kernel pass carries derivatives in the moved fixed
//! effects alone: an entry of a truncated jet reads no direction but its own, and every step a
//! solve takes is decided by the state's value. The steppers whose error test reads the
//! derivative slots (`bdf`, `auto`, `tsit45`, `esdirk34`, `rodas4`) take other steps at another
//! width, so a plan they integrate keeps the joint pass, as does every law that is composed
//! outside the per-record chain rule. The choice is made from the plan and the solver policy, never
//! from a numerical failure.

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};
use mantra_types::Result;

use crate::carrier::CarrierChoice;
use crate::second_order_pass::SecondOrderSeeding;
use crate::{
    generic_ode_exponential, hidden_markov, kernel_dispatch,
    observation_nll_joint_gradient_hessian, sde_kalman, SecondOrderJoint,
};

/// The value of an observation term, its gradient and its Hessian.
pub type ObservationTerm = (f64, Vec<f64>, Vec<Vec<f64>>);

/// The fixed effects among `coordinates` (indices into `[fixed; residual]`), in the joint pass's
/// own order, where the kernel pass may carry those alone; `None` where [`observation_nll_over`] takes the joint pass.
pub fn moved_fixed(
    model: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    coordinates: &[usize],
) -> Option<Vec<usize>> {
    let p = model.fixed_parameter_ids.len();
    let mut moved: Vec<usize> = coordinates.iter().copied().filter(|&c| c < p).collect();
    // `rodas4_jet` computes a mixed derivative for the earlier of its two directions first and
    // copies it to the other cell, so its last bits are those of the order the directions have.
    moved.sort_unstable();
    moved.dedup();
    if moved.is_empty()
        || sde_kalman::applies(model)
        || crate::subject_unit::of(model).is_some()
        || !model.iov_lumped.is_empty()
        || hidden_markov::has_units(model)
    {
        return None;
    }
    if matches!(model.kernel, CompiledComponent::GenericOde(_))
        && !generic_ode_exponential::selected(model, solver)
        && !matches!(
            solver.second_order,
            GenericOdeSolverMethod::Tsit45Jet
                | GenericOdeSolverMethod::Vern7Jet
                | GenericOdeSolverMethod::Rodas4Jet
        )
    {
        return None;
    }
    // A residual parameter read structurally is a coordinate of the kernel pass.
    model
        .with_structural_sigma_coordinates()
        .is_none()
        .then_some(moved)
}

/// The value of [`observation_nll_joint_gradient_hessian`] and its gradient and Hessian at
/// `coordinates` (indices into the joint `[fixed; residual]`), in that order.
pub fn observation_nll_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
    coordinates: &[usize],
) -> Result<ObservationTerm> {
    if let Some(moved) = moved_fixed(model, solver, coordinates) {
        let joint = SecondOrderJoint::new(model)?;
        let rows = kernel_dispatch(&model.kernel).second_order_pass(
            model,
            subject,
            eta,
            SecondOrderSeeding::Moved(&moved),
            solver,
            None,
            CarrierChoice::ByWidth,
        )?;
        let scored = (|| {
            let mut score = joint.begin_over(eta, moved);
            for row in &rows {
                score.add(
                    &row.prediction,
                    &row.gradient,
                    &row.hessian,
                    row.binary_units,
                )?;
            }
            score.finish(&[])
        })();
        // A record this pass cannot score is the joint pass's to score in log space, or to name.
        if let Ok(found) = scored {
            return Ok(at(found, coordinates));
        }
    }
    observation_nll_joint_gradient_hessian(model, subject, eta, solver)
        .map(|found| at(found, coordinates))
}

fn at((value, gradient, hessian): ObservationTerm, coordinates: &[usize]) -> ObservationTerm {
    (
        value,
        coordinates.iter().map(|&a| gradient[a]).collect(),
        coordinates
            .iter()
            .map(|&a| coordinates.iter().map(|&b| hessian[a][b]).collect())
            .collect(),
    )
}
