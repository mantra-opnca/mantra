//! The fit's coordinate chart: reading a model's free coordinates into the joint layout and
//! building the model at a point of it.

use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::evaluate_population;
use mantra_manifolds::CovarianceChart;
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
/// through the log-Cholesky chart must go through this (or
/// `CovarianceChart::with_free_omega_coordinates`, which hands the plan the factor) rather
/// than calling `SpdPoint::new(model.omega...)`/`SpdPoint::from_coordinates(model.eta_dimension()...)`
/// directly, or a "same"-tied coordinate silently stays free. A no-op on every model without
/// `same` declarations: `model.free_omega_matrix()` equals `model.omega` exactly when
/// `omega_replicas` is empty.
pub(crate) fn omega_chart_point(model: &ExecutableModelPlan) -> Result<SpdPoint> {
    model.free_omega_chart_point()
}

/// Omega's free coordinates: none where every effect is held (issue #325), a block with no chart.
fn omega_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    if model.omega_free_dimension() == 0 {
        return Ok(Vec::new());
    }
    omega_chart_point(model)?.coordinates()
}

/// The occasion-level (Pi) analogue of [`omega_chart_point`] (issue #199): the log-Cholesky chart
/// built on `pi_free_dimension()` rather than the full `kappa_dimension()`, so a held Pi group is
/// excluded from the fitting chart exactly like a held Omega group. A no-op on every model without
/// a held Pi group: `model.free_pi_matrix()` equals the occasion block's `pi` exactly when
/// `pi_held` is empty. Returns `None` for a model with no occasion block, matching
/// `read_coordinates`'s existing `coordinates.pi.is_empty()` convention.
pub(crate) fn pi_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    // A block with every effect held has no chart (issue #325): it reads as no coordinates.
    if model.occasion_block.is_none() || model.pi_free_dimension() == 0 {
        return Ok(None);
    }
    Ok(Some(model.free_pi_chart_point()?))
}

/// The period-level (Rho) analogue of [`pi_chart_point`] (issue #81 Stage 2a phase 5f): held/free
/// Rho bookkeeping (`rho_held`/`rho_free_dimension`, the analogue of issue #199's `pi_held`/
/// `pi_free_dimension`) is now real, mirroring `pi_chart_point` exactly. Returns `None` for a
/// model with no period block, matching `pi_chart_point`'s convention.
pub(crate) fn rho_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.period_block.is_none() || model.rho_free_dimension() == 0 {
        return Ok(None);
    }
    Ok(Some(model.free_rho_chart_point()?))
}

/// The group-level (Sigma_group) analogue of [`pi_chart_point`] (issue #81 axis 1 phase 4b-ii-E):
/// the log-Cholesky chart on a single, unparented group tier's own `Sigma_group` covariance, on
/// the tier's free sub-block (issue #325): a held group or cell is no coordinate. Returns `None`
/// for a model with no group-level block, or one whose every effect is held, matching
/// `pi_chart_point`'s own convention.
pub(crate) fn sigma_group_chart_point(model: &ExecutableModelPlan) -> Result<Option<SpdPoint>> {
    if model.group_chain.is_empty() || model.group_free_dimension(0) == 0 {
        return Ok(None);
    }
    Ok(Some(model.free_group_chart_point(0)?))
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
        (ParameterBlockKind::Omega, omega_coordinates(model)?),
        (ParameterBlockKind::Frem, model.frem_coordinates()),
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

/// [`canonicalize_fixed_coordinates`] for the residual block (`residual`, its free coordinates in
/// order): a residual relation's `nonnegative` auxiliary (issue #98) is on the same two-to-one
/// square chart a `nonnegative` fixed effect is, and the same reflection keeps an optimizer's
/// coordinates and the gradients it is given consistent. Every other residual coordinate is on a
/// one-to-one chart and is unchanged.
pub(crate) fn canonicalize_residual_coordinates(model: &ExecutableModelPlan, residual: &mut [f64]) {
    if model.residual_relation_auxiliaries().is_empty() {
        return;
    }
    for (coordinate, id) in residual
        .iter_mut()
        .zip(&model.free_residual_parameter_ids())
    {
        if model.is_residual_relation_auxiliary(id) {
            if let Some(parameter) = model.model.parameters.iter().find(|p| p.id == *id) {
                *coordinate = parameter.domain.canonical_fixed_coordinate(*coordinate);
            }
        }
    }
}

/// The chart-order positions of `coordinates` on a two-to-one square chart: a free `nonnegative`
/// fixed effect, and a residual relation's `nonnegative` gap (issue #98).
pub(crate) fn square_chart_positions(
    model: &ExecutableModelPlan,
    coordinates: &JointCoordinates,
) -> Vec<usize> {
    let domain_of = |id: &mantra_types::SemanticId| {
        model
            .model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.domain)
    };
    let layout = coordinates.layout();
    let fixed = layout.range(crate::ParameterBlockKind::Fixed);
    let residual = layout.range(crate::ParameterBlockKind::Residual);
    let mut positions: Vec<usize> = model
        .free_fixed_parameter_ids()
        .iter()
        .enumerate()
        .filter(|(_, id)| domain_of(id) == Some(mantra_model::ParameterDomain::Nonnegative))
        .map(|(k, _)| fixed.start + k)
        .collect();
    positions.extend(
        model
            .free_residual_parameter_ids()
            .iter()
            .enumerate()
            .filter(|(_, id)| {
                model.is_residual_relation_auxiliary(id)
                    && domain_of(id) == Some(mantra_model::ParameterDomain::Nonnegative)
            })
            .map(|(k, _)| residual.start + k),
    );
    positions
}

/// Adds the chart's own curvature to the metric at each square-chart coordinate whose boundary is
/// active (issues #98, #190), and returns the new factor; `None`, and the metric untouched, where
/// none is. On `p = u^2` the expected information pulls back to `(dp/du)^2 I_p = 4 u^2 I_p`,
/// which vanishes at `u = 0` with the gradient `g_u = 2 u g_p`: the metric norm of the gradient
/// tends to the nonzero `g_p / sqrt(I_p)` however close the fit gets to the boundary, so a fit
/// whose optimum is the boundary is never certified, and the trust region's inner solver, which
/// weighs the coordinate by its metric entry, stops before resolving it. The term the pullback of
/// the observed Hessian keeps and the metric drops is the chart's curvature, `(d^2p/du^2) g_p =
/// 2 g_p = g_u / u`; where it is positive (the objective falls toward the boundary) it is added to
/// the coordinate's metric entry. Where the objective rises toward the boundary, or at an interior
/// optimum (`g_p = 0`), nothing is added.
pub(crate) fn add_boundary_curvature(
    model: &ExecutableModelPlan,
    coordinates: &JointCoordinates,
    point: &[f64],
    gradient: &[f64],
    metric: &mut [Vec<f64>],
) -> Result<Option<Vec<Vec<f64>>>> {
    let terms: Vec<(usize, f64)> = square_chart_positions(model, coordinates)
        .into_iter()
        .filter(|&i| point[i] != 0.0)
        .map(|i| (i, gradient[i] / point[i]))
        .filter(|&(_, term)| term > 0.0 && term.is_finite())
        .collect();
    if terms.is_empty() {
        return Ok(None);
    }
    for (i, term) in terms {
        metric[i][i] += term;
    }
    Ok(Some(mantra_model::cholesky(metric)?))
}

/// The phrase a trial refused at the fit's covariance pivot floor carries in its trace detail.
pub(crate) const PIVOT_FLOOR_REFUSAL: &str = "is at the fit's covariance pivot floor";

/// Refuses a fitter's trial plan whose prior covariance has gone as far toward singular as the
/// fit follows one ([`FitConfig::covariance_pivot_floor`], issue #278): a Cholesky pivot of the
/// free block of Omega, Pi or Rho, or of a group tier's covariance, at or below `floor` of the
/// variance it is the pivot of. Read from the factor the plan carries.
pub(crate) fn require_covariance_pivots_above_floor(
    plan: &ExecutableModelPlan,
    floor: f64,
) -> Result<()> {
    match covariance_pivot_refusal(plan, floor)? {
        None => Ok(()),
        Some(refusal) => {
            PIVOT_FLOOR_REFUSALS.with(|count| count.set(count.get() + 1));
            Err(MantraError::Numerical(refusal))
        }
    }
}

/// The rule behind [`require_covariance_pivots_above_floor`], with nothing counted: why a plan's
/// prior covariance is at or below the floor, or `None` when every pivot is above it. A
/// population search (issue #306) reads it on worker threads, where a per-thread count would
/// make the fit's diagnostics depend on the thread count.
pub(crate) fn covariance_pivot_refusal(
    plan: &ExecutableModelPlan,
    floor: f64,
) -> Result<Option<String>> {
    // No floor: a pivot is followed until the chart itself refuses it (a pivot, or a variance,
    // that is no longer a positive number).
    if floor == 0.0 {
        return Ok(None);
    }
    let refuse = |block: &str, lower: &[Vec<f64>]| {
        let fraction = mantra_model::min_pivot_fraction_of_factor(lower);
        // A fraction that is not a number is refused too.
        if fraction.partial_cmp(&floor) == Some(std::cmp::Ordering::Greater) {
            None
        } else {
            Some(format!(
                "{block} {PIVOT_FLOOR_REFUSAL}: its smallest Cholesky pivot is {fraction:e} of its \
                 variance, not above covariance_pivot_floor = {floor:e}"
            ))
        }
    };
    if plan.omega_free_dimension() > 0 {
        if let Some(refusal) = refuse("Omega", plan.free_omega_lower()?) {
            return Ok(Some(refusal));
        }
    }
    if plan.occasion_block.is_some() && plan.pi_free_dimension() > 0 {
        if let Some(refusal) = refuse("Pi", plan.free_pi_lower()?) {
            return Ok(Some(refusal));
        }
    }
    if plan.period_block.is_some() && plan.rho_free_dimension() > 0 {
        if let Some(refusal) = refuse("Rho", plan.free_rho_lower()?) {
            return Ok(Some(refusal));
        }
    }
    for tier in 0..plan.group_chain.len() {
        if plan.group_free_dimension(tier) > 0 {
            if let Some(refusal) = refuse("Sigma_group", &plan.free_group_lower(tier)?) {
                return Ok(Some(refusal));
            }
        }
    }
    // The covariate rows of a FREM plan's joint factor (issue #212): a covariate coordinate
    // whose pivot collapses is one the response effects and the other covariates determine.
    if let Some(block) = plan.frem() {
        let q = block.response_dimension;
        for (k, row) in block.rows.iter().enumerate() {
            let pivot = row[q + k];
            let variance: f64 = row.iter().map(|value| value * value).sum();
            let fraction = pivot * pivot / variance;
            if fraction.partial_cmp(&floor) != Some(std::cmp::Ordering::Greater) {
                return Ok(Some(format!(
                    "FREM covariate {} {PIVOT_FLOOR_REFUSAL}: its Cholesky pivot is {fraction:e} \
                     of its variance, not above covariance_pivot_floor = {floor:e}",
                    block.covariates[k].covariate.0
                )));
            }
        }
    }
    Ok(None)
}

thread_local! {
    /// Trial points the current fit refused at its covariance pivot floor. A line search
    /// backtracks past a refused trial without a trace entry of its own, so the trace cannot
    /// count them.
    static PIVOT_FLOOR_REFUSALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Starts the count of trial points refused at the covariance pivot floor: at the start of a fit.
pub(crate) fn reset_pivot_floor_refusals() {
    PIVOT_FLOOR_REFUSALS.with(|count| count.set(0));
}

/// What a fit says in its boundary diagnostics when trial points met its covariance pivot
/// floor.
pub(crate) fn covariance_pivot_floor_diagnostic(floor: f64) -> Option<String> {
    let refused = PIVOT_FLOOR_REFUSALS.with(std::cell::Cell::get);
    (refused > 0).then(|| {
        format!(
            "{refused} trial points proposed a prior covariance at the fit's covariance pivot \
             floor and were refused (covariance_pivot_floor = {floor:e}: a Cholesky pivot at or \
             below that fraction of its variance): a variance, or a combination of random effects, \
             is going to zero and the search does not follow it further; unless the fit converged, \
             its estimate is at that bound and not at a stationary point of the objective (issue \
             #278)"
        )
    })
}

pub(crate) fn apply_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &JointCoordinates,
) -> Result<ExecutableModelPlan> {
    // Fixed effects, residual parameters and Omega alone: one write, and no recompilation where
    // values reach nothing else (`ExecutableModelPlan::with_free_population_values`, issue #304;
    // held equal to the chained setters on every fixture by `tests/population_values.rs`). Each
    // chained setter compiled the package again: on `warfarin_laplace` under `lbfgs`, three
    // compilations a point were a fifth of the fit (issue #434). A point the one write refuses
    // goes through the chained setters, so a refusal keeps their order and their words.
    if coordinates.frem().is_empty()
        && coordinates.pi().is_empty()
        && coordinates.rho().is_empty()
        && coordinates.sigma_group().is_empty()
        && coordinates.weights().is_empty()
    {
        if let Ok(lower) = model.free_omega_lower_at(coordinates.omega()) {
            if let Ok(plan) = model.with_free_population_values(
                coordinates.fixed(),
                coordinates.residual(),
                lower.as_deref(),
            ) {
                return Ok(plan);
            }
        }
    }
    let with_fixed = model.with_free_fixed_coordinates(coordinates.fixed())?;
    // Each covariance is set by the factor its coordinates name (issue #278): a point of a
    // log-Cholesky chart is a covariance whatever its pivots, and is refused only where a pivot
    // or its square is no longer a positive number.
    let retraction_failed = |block: &str, coordinates: &[f64], error: MantraError| {
        MantraError::Numerical(format!(
            "{block} log-Cholesky retraction failed at coordinates {coordinates:?}: {error}"
        ))
    };
    let with_omega = with_fixed
        .with_free_omega_coordinates(coordinates.omega())
        .map_err(|error| retraction_failed("Omega", coordinates.omega(), error))?;
    // A FREM plan's covariate block (issue #212) after Omega's: it keeps the response block.
    let with_omega = if coordinates.frem().is_empty() {
        with_omega
    } else {
        with_omega
            .with_frem_coordinates(coordinates.frem())
            .map_err(|error| retraction_failed("FREM", coordinates.frem(), error))?
    };
    let with_pi = if coordinates.pi().is_empty() {
        with_omega
    } else {
        with_omega
            .with_free_pi_coordinates(coordinates.pi())
            .map_err(|error| retraction_failed("Pi", coordinates.pi(), error))?
    };
    let with_rho = if coordinates.rho().is_empty() {
        with_pi
    } else {
        with_pi
            .with_free_rho_coordinates(coordinates.rho())
            .map_err(|error| retraction_failed("Rho", coordinates.rho(), error))?
    };
    let with_sigma_group = if coordinates.sigma_group().is_empty() {
        with_rho
    } else {
        with_rho
            .with_free_group_coordinates(0, coordinates.sigma_group())
            .map_err(|error| retraction_failed("Sigma_group", coordinates.sigma_group(), error))?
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

/// The largest change from `from` to `to`, coordinate by coordinate in chart units; a coordinate
/// with no unit of its own (a `real` fixed effect) relative to its own size.
pub(crate) fn chart_change(from: &ExecutableModelPlan, to: &ExecutableModelPlan) -> Result<f64> {
    let a = crate::read_coordinates(from)?.to_theta_order_vec();
    let b = crate::read_coordinates(to)?.to_theta_order_vec();
    let units = crate::chart_units::laplace_closure_chart_units(from)?;
    let mut largest = 0.0f64;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let delta = (y - x).abs();
        let change = match units
            .get(i)
            .copied()
            .unwrap_or(crate::chart_units::ChartUnit::ONE)
        {
            crate::chart_units::ChartUnit::Scale { squared } => delta / squared.sqrt(),
            crate::chart_units::ChartUnit::OwnEntry => {
                let size = x.abs().max(y.abs());
                if size > 0.0 {
                    delta / size
                } else {
                    0.0
                }
            }
        };
        largest = largest.max(change);
    }
    Ok(largest)
}
