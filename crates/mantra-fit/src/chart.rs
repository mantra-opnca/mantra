//! The fit's coordinate chart: reading a model's free coordinates into the joint layout and
//! building the model at a point of it.

use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population;
use mantra_manifolds::SpdPoint;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

#[allow(dead_code)]
pub(crate) fn objective(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<f64> {
    evaluate_population(model, population, policy)?.objective_value()
}

/// The two blocks `block_diagonal_curvature` is still called with directly (`Fixed` now goes
/// through `population_observed_hessian_decomposition` instead, since `fixed_effect_uncertainty`
/// never needed the diagonal-only restriction the other two blocks use).
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) enum Block {
    Omega,
    Residual,
}

impl Block {
    pub(crate) fn kind(self) -> ParameterBlockKind {
        match self {
            Block::Omega => ParameterBlockKind::Omega,
            Block::Residual => ParameterBlockKind::Residual,
        }
    }
}

/// Builds the log-Cholesky chart `SpdPoint` for `model`'s subject-level Omega block, restricted to
/// its free (non-replica) sub-matrix (issues #98/#186). Every consumer that reads/writes Omega
/// through the log-Cholesky chart must go through this (or [`omega_from_free_coordinates`]) rather
/// than calling `SpdPoint::new(model.omega...)`/`SpdPoint::from_coordinates(model.eta_dimension()...)`
/// directly, or a "same"-tied coordinate silently stays free. A no-op on every model without
/// `same` declarations: `model.free_omega_matrix()` equals `model.omega` exactly when
/// `omega_replicas` is empty.
pub(crate) fn omega_chart_point(model: &ExecutableModelPlan) -> Result<SpdPoint> {
    SpdPoint::new(model.free_omega_matrix())
}

/// Inverse of [`omega_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.omega_coordinate_dimension()`) back to the full `eta_dimension()`-square natural Omega
/// matrix, expanding replica sub-blocks via `expand_omega_like` (issues #98/#186).
pub(crate) fn omega_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.omega_free_dimension(), coordinates)?;
    Ok(model.expand_omega_like(&free.matrix))
}

/// The occasion-level (Pi) analogue of [`omega_chart_point`] (issue #199): the log-Cholesky chart
/// built on `pi_free_dimension()` rather than the full `kappa_dimension()`, so a held Pi group is
/// excluded from the fitting chart exactly like a held Omega group. A no-op on every model without
/// a held Pi group: `model.free_pi_matrix()` equals the occasion block's `pi` exactly when
/// `pi_held` is empty. Returns `None` for a model with no occasion block, matching
/// `read_coordinates`'s existing `coordinates.pi.is_empty()` convention.
pub(crate) fn pi_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.occasion_block.is_none() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(model.free_pi_matrix())?))
}

/// Inverse of [`pi_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.pi_coordinate_dimension()`) back to the full `kappa_dimension()`-square natural Pi
/// matrix, expanding a held Pi group's cell verbatim from the model's own declared value via
/// `expand_pi_like` (issue #199) — the occasion-level analogue of `omega_from_free_coordinates`.
pub(crate) fn pi_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.pi_free_dimension(), coordinates)?;
    Ok(model.expand_pi_like(&free.matrix))
}

/// The period-level (Rho) analogue of [`pi_chart_point`] (issue #81 Stage 2a phase 5f): held/free
/// Rho bookkeeping (`rho_held`/`rho_free_dimension`, the analogue of issue #199's `pi_held`/
/// `pi_free_dimension`) is now real, mirroring `pi_chart_point` exactly. Returns `None` for a
/// model with no period block, matching `pi_chart_point`'s convention.
pub(crate) fn rho_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.period_block.is_none() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(model.free_rho_matrix())?))
}

/// Inverse of [`rho_chart_point`]'s coordinates: retracts `coordinates` (length
/// `model.rho_coordinate_dimension()`) back to the full `period_dimension()`-square natural Rho
/// matrix, expanding a held Rho group's cell verbatim from the model's own declared value via
/// `expand_rho_like` (issue #81 Stage 2a phase 5f) — the period-level analogue of
/// `pi_from_free_coordinates`.
pub(crate) fn rho_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let free = SpdPoint::from_coordinates(model.rho_free_dimension(), coordinates)?;
    Ok(model.expand_rho_like(&free.matrix))
}

/// The group-level (Sigma_group) analogue of [`pi_chart_point`] (issue #81 axis 1 phase 4b-ii-E):
/// the log-Cholesky chart on a single, unparented group tier's own `Sigma_group` covariance. No
/// held-parameter reduction (unlike `pi_chart_point`'s `free_pi_matrix`) — held-parameter requests
/// already reject a group-bearing plan explicitly (`mantra_model::held::resolve_held_parameters`),
/// so there is no held-group case for this chart to reduce. Returns `None` for a model with no
/// group-level block, matching `pi_chart_point`'s own convention.
pub(crate) fn sigma_group_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.group_chain.is_empty() {
        return Ok(None);
    }
    Ok(Some(SpdPoint::new(
        model.group_chain[0].sigma_group.clone(),
    )?))
}

/// Inverse of [`sigma_group_chart_point`]'s coordinates: retracts `coordinates` (length
/// `t * (t + 1) / 2`, `t = model.group_dimension()`) back to the full `t`-square natural
/// `Sigma_group` matrix.
pub(crate) fn sigma_group_from_free_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let point = SpdPoint::from_coordinates(model.group_dimension(), coordinates)?;
    Ok(point.matrix)
}

/// The `population_mixture` analogue of [`omega_chart_point`]/[`pi_chart_point`] (issue #175):
/// the additive-log-ratio chart point on `mixture.weights.values()`, when weights are `Fit`.
/// `Fixed` weights (including `gauss_hermite_cohort`'s own quadrature weights) return `None`, same
/// convention as `pi_chart_point`'s "no occasion block" case — a fitter never touches them (see
/// `MixtureWeights::values`'s own doc).
pub(crate) fn mixture_weight_chart_point(
    model: &ExecutableModelPlan,
) -> Result<Option<mantra_manifolds::ProbabilitySimplexPoint>> {
    match &model.population_mixture {
        Some(mixture) if matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. }) => {
            Ok(Some(mantra_manifolds::ProbabilitySimplexPoint::new(
                mixture.weights.values().to_vec(),
            )?))
        }
        _ => Ok(None),
    }
}

pub(crate) fn read_coordinates(model: &ExecutableModelPlan) -> Result<JointCoordinates> {
    let pi = match pi_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let rho = match rho_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let sigma_group = match sigma_group_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    let weights = match mixture_weight_chart_point(model)? {
        Some(point) => point.coordinates()?,
        None => Vec::new(),
    };
    JointCoordinates::from_blocks(vec![
        (ParameterBlockKind::Fixed, model.free_fixed_coordinates()),
        (
            ParameterBlockKind::Omega,
            omega_chart_point(model)?.coordinates()?,
        ),
        (ParameterBlockKind::Pi, pi),
        (ParameterBlockKind::Rho, rho),
        (ParameterBlockKind::GroupSigma { tier: 0 }, sigma_group),
        (
            ParameterBlockKind::Residual,
            model.free_residual_log_coordinates(),
        ),
        (ParameterBlockKind::MixtureWeights, weights),
    ])
}

/// Replaces every fixed-effect coordinate in `fixed` (a `[fixed; ...]`-ordered vector — both
/// `JointCoordinates::to_vec` and the theta order put the fixed block first) with its canonical
/// representative (`ParameterDomain::canonical_fixed_coordinate`). Only `nonnegative`'s
/// two-to-one square chart has a non-trivial one: an optimizer step can cross `theta = 0`, but
/// the chain rule everywhere downstream sees only the natural value and so differentiates at
/// `|theta|`. Reflecting the candidate keeps the optimizer's own coordinates and the gradients it
/// is given consistent; the reflected point is the same natural point, so its objective is
/// unchanged (issue #190).
pub(crate) fn canonicalize_fixed_coordinates(model: &ExecutableModelPlan, fixed: &mut [f64]) {
    for (coordinate, id) in fixed.iter_mut().zip(&model.free_fixed_parameter_ids()) {
        if let Some(parameter) = model.model.parameters.iter().find(|p| p.id == *id) {
            *coordinate = parameter.domain.canonical_fixed_coordinate(*coordinate);
        }
    }
}

pub(crate) fn apply_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &JointCoordinates,
) -> Result<ExecutableModelPlan> {
    let with_fixed = model.with_free_fixed_coordinates(coordinates.fixed())?;
    let omega_matrix =
        omega_from_free_coordinates(model, coordinates.omega()).map_err(|error| {
            MantraError::Numerical(format!(
                "Omega log-Cholesky retraction failed at coordinates {:?}: {error}",
                coordinates.omega()
            ))
        })?;
    let with_omega = with_fixed.with_omega(&omega_matrix)?;
    let with_pi = if coordinates.pi().is_empty() {
        with_omega
    } else {
        let pi_matrix = pi_from_free_coordinates(model, coordinates.pi()).map_err(|error| {
            MantraError::Numerical(format!(
                "Pi log-Cholesky retraction failed at coordinates {:?}: {error}",
                coordinates.pi()
            ))
        })?;
        with_omega.with_pi(&pi_matrix)?
    };
    let with_rho = if coordinates.rho().is_empty() {
        with_pi
    } else {
        let rho_matrix = rho_from_free_coordinates(model, coordinates.rho()).map_err(|error| {
            MantraError::Numerical(format!(
                "Rho log-Cholesky retraction failed at coordinates {:?}: {error}",
                coordinates.rho()
            ))
        })?;
        with_pi.with_rho(&rho_matrix)?
    };
    let with_sigma_group = if coordinates.sigma_group().is_empty() {
        with_rho
    } else {
        let sigma_group_matrix =
            sigma_group_from_free_coordinates(model, coordinates.sigma_group()).map_err(
                |error| {
                    MantraError::Numerical(format!(
                        "Sigma_group log-Cholesky retraction failed at coordinates {:?}: {error}",
                        coordinates.sigma_group()
                    ))
                },
            )?;
        with_rho.with_sigma_group(&sigma_group_matrix)?
    };
    let with_residual =
        with_sigma_group.with_free_residual_log_coordinates(coordinates.residual())?;
    if coordinates.weights().is_empty() {
        Ok(with_residual)
    } else {
        let num_classes = coordinates.weights().len() + 1;
        let point = mantra_manifolds::ProbabilitySimplexPoint::from_coordinates(
            num_classes,
            coordinates.weights(),
        )
        .map_err(|error| {
            MantraError::Numerical(format!(
                "mixture weight simplex retraction failed at coordinates {:?}: {error}",
                coordinates.weights()
            ))
        })?;
        with_residual.with_mixture_weights(point.probabilities)
    }
}

pub(crate) fn step_joint(
    base: &JointCoordinates,
    direction: &JointCoordinates,
    alpha: f64,
) -> JointCoordinates {
    base.stepped_against(direction, alpha)
}

pub(crate) fn joint_norm(coordinates: &JointCoordinates) -> f64 {
    coordinates.norm()
}

/// Euclidean inner product of two `JointCoordinates` in the same chart — used by `run_descent`'s
/// Armijo check to evaluate the raw-gradient directional derivative `g^T p` along a (possibly
/// metric-preconditioned) direction `p`, the same role `bfgs.rs`/`rbfgs.rs` compute inline for
/// their own (flat-vector) coordinate representation.
pub(crate) fn joint_dot(a: &JointCoordinates, b: &JointCoordinates) -> f64 {
    a.dot(b)
}
