//! Composition of the Stage 2 occasion-level latent treatments for issue #52 (inter-occasion
//! variability): `structural_marginalization`, then `shrink_to_prior_mean` screening, then either
//! `block_elimination` (with a tolerance-gated fallback) or full-width `joint_laplace`.
//!
//! The five strategies (`validation/iov/STRATEGIES.md`) each run alone. The scenario IOV is meant
//! to serve — every-dose IOV added to a large regimen with no hand tuning — needs them stacked:
//!
//! 1. **Structural trimming (exact).** The subject's trailing `StructurallyNonInformative` groups
//!    are cut away (`crate::occasions::truncate_for_marginalization`). Their net contribution to
//!    the Laplace value is exactly zero, so this changes cost only.
//! 2. **Screening.** A kappa coordinate is pinned to its conditional prior mean when its data
//!    information *relative to its prior precision* `(Π⁻¹)_ll` falls below a threshold. With the
//!    block carrier, the information comes from the washout-truncated pass itself, so it counts only
//!    the coordinate's own occasion — which is exactly what that carrier can use: a `CarryOverOnly`
//!    group already has zero truncated gradient beyond the prior, so `block_elimination` keeps it at
//!    the prior mean whether or not it is screened.
//! 3. **Carrier.** `block_elimination` runs at dual width `q + r`. Its washout truncation is
//!    judged by a [`CarryOverCheck`]: either the largest *normalized* dropped carry-over
//!    sensitivity (`crate::ode::CarryOverTracker`), or an estimate of the truncation's error in
//!    nats from a less-truncated carrier evaluated at the block mode ([`CarryOverErrorEstimate`]).
//!    Above the caller's tolerance, or when the block search or the check does not converge or
//!    fails, the same trimmed subject is re-run at full width (screened with full-width
//!    information, then `joint_laplace`). The block attempt is kept in the result either way.
//!
//! No threshold or tolerance has a default: those are Decision Gate 1's to choose.

use mantra_data::SubjectEvents;
use mantra_model::{cholesky, cholesky_with_damping_floor, ExecutableModelPlan};
use mantra_types::{MantraError, Result};

use crate::block_elimination::{
    direction_sensitivity_width, evaluate_subject_occasion_aware_block_elimination,
    segment_groups_increase, truncated_carrier, truncated_gradient_jacobian_carrier,
    washout_truncated_carrier, BlockSearchDirection,
};
use crate::occasion_execution::{
    conditional_nll_occasion_aware_gradient_hessian, evaluate_subject_occasion_aware_laplace,
    laplace_nll_from, subject_occasion_aware_data_fisher_information, LineSearchMerit,
    SearchTermination, TrustRegion,
};
use crate::occasions::{
    find_marginalizable_boundary, truncate_for_marginalization, SubjectOccasionSchedule,
};
use crate::shrink_to_prior_mean::{
    fully_shrunk_groups, shrunk_coordinate_labels, shrunk_mode_search, KappaShrinkProjection,
    SearchCarrier, ShrinkCurvature,
};
use crate::{logdet_from_cholesky, solve_cholesky};

/// How the composed treatment handles a subject (issue #52 Stage 2). Every field is explicit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComposedLatentTreatmentPolicy {
    /// Trim the trailing structurally non-informative groups before searching.
    pub structural_marginalization: bool,
    /// Pin a kappa coordinate to its conditional prior mean when
    /// `data_information / (Π⁻¹)_ll < threshold`. `None` screens nothing.
    pub shrink_relative_information_threshold: Option<f64>,
    pub carry_over: CarryOverTreatment,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarryOverTreatment {
    /// Full-width `joint_laplace` (exact carry-over, cost growing with `K`).
    Joint,
    /// `block_elimination` searching along `direction`, falling back to `Joint` when `check`
    /// rejects the block result or the block search does not converge.
    BlockElimination {
        check: CarryOverCheck,
        direction: BlockSearchDirection,
    },
}

/// How a converged `block_elimination` result is judged before it is kept (issue #52 Stage 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarryOverCheck {
    /// The largest normalized dropped carry-over sensitivity must not exceed `tolerance`. A state
    /// sensitivity, not calibrated to nats (`validation/iov/README.md` §5).
    NormalizedSensitivity { tolerance: f64 },
    /// `|estimated nats error| <= nats_tolerance`, estimated from the full-width carrier at the
    /// block mode: exact derivatives, at about one `joint_laplace` iteration's cost.
    FullWidthOneStep { nats_tolerance: f64 },
    /// The same estimate from a lookahead-1 truncated carrier (dual width `q + 2r`, cost still
    /// independent of `K`): it sees carry-over into the next occasion segment only.
    LookaheadOneStep { nats_tolerance: f64 },
}

impl CarryOverCheck {
    fn tolerance(self) -> f64 {
        match self {
            CarryOverCheck::NormalizedSensitivity { tolerance } => tolerance,
            CarryOverCheck::FullWidthOneStep { nats_tolerance }
            | CarryOverCheck::LookaheadOneStep { nats_tolerance } => nats_tolerance,
        }
    }
}

/// A likelihood-scale estimate of `block_elimination`'s error at its mode `x_b` (issue #52
/// Stage 2): with `(g, H)` from a less-truncated carrier at `x_b` and `H₀` the block's own truncated
/// Hessian,
///
/// `L_block − L_joint ≈ ½ gᵀH⁻¹g + ½ (logdet H₀ − logdet H)`.
///
/// The first term is the objective still to gain by a Newton step from `x_b` (the block search
/// zeroes the *truncated* gradient, not this one); the second is the `logdet` error of the dropped
/// curvature. Both are second-order local estimates, not bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct CarryOverErrorEstimate {
    /// Lookahead depth of the check carrier; covering every occasion segment for the full-width
    /// check, 1 for the lookahead check.
    pub lookahead: usize,
    /// `½ gᵀH⁻¹g` over the free coordinates.
    pub newton_decrement_nats: f64,
    /// `½ (logdet H₀ − logdet H)`, both full-width.
    pub logdet_nats: f64,
    /// Their sum.
    pub estimated_nats_error: f64,
    /// Coordinates the decrement moves: those searched by the block carrier or left unscreened
    /// under the check carrier's own relative information at `x_b`.
    pub free_dimension: usize,
    /// Diagonal damping the check's factorizations needed; nonzero means `H` was not positive
    /// definite, and the estimate is not trusted.
    pub damping: f64,
    /// The check pass's own largest normalized dropped sensitivity (what even it discards); zero
    /// for the full-width check.
    pub tail_normalized_dropped_carry_over_sensitivity: f64,
}

/// Which search produced the reported value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComposedCarrier {
    Joint,
    BlockElimination,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FallbackReason {
    DroppedSensitivityAboveTolerance { max_normalized: f64 },
    EstimatedErrorAboveTolerance { estimated_nats_error: f64 },
    CheckCurvatureIndefinite { damping: f64 },
    CheckFailed { error: String },
    BlockNotConverged { termination: SearchTermination },
    BlockFailed { error: String },
}

/// The `block_elimination` stage of a composed evaluation, reported whether or not it was used.
#[derive(Debug, Clone)]
pub struct BlockAttempt {
    /// `None` when the attempt failed with an error.
    pub laplace_nll: Option<f64>,
    pub converged: bool,
    /// `None` when the attempt failed with an error.
    pub termination: Option<SearchTermination>,
    pub iterations: usize,
    pub dropped_carry_over_sensitivity: Vec<f64>,
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
    /// The nats-scale check's estimate, when the policy asked for one and the block converged.
    pub carry_over_estimate: Option<CarryOverErrorEstimate>,
    pub error: Option<String>,
}

impl BlockAttempt {
    /// The largest normalized dropped sensitivity; NaN if any switch reported NaN (never hidden).
    pub fn max_normalized_dropped_carry_over_sensitivity(&self) -> f64 {
        self.normalized_dropped_carry_over_sensitivity
            .iter()
            .copied()
            .fold(0.0, |max, value| {
                if max.is_nan() || value.is_nan() {
                    f64::NAN
                } else {
                    max.max(value)
                }
            })
    }
}

#[derive(Debug, Clone)]
pub struct ComposedLatentTreatmentResult {
    /// Full width `[eta; kappa_group_0; ...; kappa_group_{K-1}]` of the untrimmed subject:
    /// marginalized groups at 0, shrunk coordinates at their conditional prior mean.
    pub mode: Vec<f64>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub carrier: ComposedCarrier,
    pub fallback: Option<FallbackReason>,
    pub block_attempt: Option<BlockAttempt>,
    pub marginalized_groups: Vec<usize>,
    pub marginalized_group_labels: Vec<String>,
    /// Set when structural trimming was requested but the subject's design does not allow it
    /// (a pooled group interleaved across the cutoff); the evaluation then runs untrimmed, which is
    /// exact, only more expensive.
    pub structural_marginalization_skipped: Option<String>,
    /// Global latent indices pinned rather than searched, ascending.
    pub shrunk_coordinates: Vec<usize>,
    pub shrunk_coordinate_labels: Vec<String>,
    pub fully_shrunk_groups: Vec<usize>,
    /// `data_information / (Π⁻¹)_ll` for every kappa coordinate of the trimmed problem, from the
    /// reported carrier's own pass (truncated for the block carrier). Empty when nothing was
    /// screened.
    pub relative_information: Vec<f64>,
    /// `q + r·K`.
    pub full_latent_dimension: usize,
    /// `q + r·K'` after structural trimming.
    pub reduced_latent_dimension: usize,
    /// Width of the Newton search after screening.
    pub searched_latent_dimension: usize,
    /// Dual width of the reported carrier's sensitivity pass.
    pub sensitivity_width: usize,
    pub iterations: usize,
    pub converged: bool,
    /// Gradient norm in the searched coordinates (the convergence criterion).
    pub reduced_gradient_norm: f64,
    /// Full-width gradient norm at `mode` for the reported carrier (the truncated gradient for the
    /// block carrier): nonzero when screening moved the point off that carrier's own stationary point.
    pub full_gradient_norm: f64,
}

/// One carrier's outcome on the trimmed subject.
struct PathOutcome {
    mode: Vec<f64>,
    conditional_nll: f64,
    laplace_nll: f64,
    shrunk: Vec<usize>,
    relative_information: Vec<f64>,
    searched_dimension: usize,
    iterations: usize,
    converged: bool,
    termination: SearchTermination,
    reduced_gradient_norm: f64,
    full_gradient_norm: f64,
    dropped: Vec<f64>,
    normalized_dropped: Vec<f64>,
}

/// Runs the composed treatment for one subject (issue #52 Stage 2). `schedule` must come from the
/// model's own occasion rule.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_composed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    policy: &ComposedLatentTreatmentPolicy,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<ComposedLatentTreatmentResult> {
    if let Some(threshold) = policy.shrink_relative_information_threshold {
        if threshold.is_nan() || threshold < 0.0 {
            return Err(MantraError::Validation(format!(
                "shrink relative information threshold must be a non-negative number, got {threshold}"
            )));
        }
    }
    if let CarryOverTreatment::BlockElimination { check, .. } = policy.carry_over {
        let tolerance = check.tolerance();
        if tolerance.is_nan() || tolerance < 0.0 {
            return Err(MantraError::Validation(format!(
                "carry-over check tolerance must be a non-negative number, got {tolerance}"
            )));
        }
    }
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let full_latent_dimension = q + r * schedule.group_count();

    let mut marginalized_groups = Vec::new();
    let mut structural_marginalization_skipped = None;
    let mut trimmed = None;
    if policy.structural_marginalization {
        match (
            find_marginalizable_boundary(schedule),
            &model.occasion_block,
        ) {
            (Ok(Some(boundary)), Some(block)) => {
                let (truncated_subject, truncated_schedule) =
                    truncate_for_marginalization(subject, &block.rule, &boundary)?;
                marginalized_groups = boundary.marginalized_groups;
                trimmed = Some((truncated_subject, truncated_schedule));
            }
            (Ok(_), _) => {}
            (Err(error), _) => structural_marginalization_skipped = Some(error.to_string()),
        }
    }
    let marginalized_group_labels = marginalized_groups
        .iter()
        .map(|&group| schedule.groups[group].label.clone())
        .collect();
    let (subject, schedule) = match &trimmed {
        Some((subject, schedule)) => (subject, schedule),
        None => (subject, schedule),
    };
    let reduced_latent_dimension = q + r * schedule.group_count();
    let prior_precision = kappa_prior_precision_diagonal(model)?;

    let mut fallback = None;
    let mut block_attempt = None;
    let mut chosen = None;
    if let CarryOverTreatment::BlockElimination { check, direction } = policy.carry_over {
        match block_path(
            model,
            subject,
            schedule,
            direction,
            policy.shrink_relative_information_threshold,
            &prior_precision,
            tolerance,
            max_iterations,
            generic_ode_solver,
        ) {
            Ok(outcome) => {
                let mut attempt = BlockAttempt {
                    laplace_nll: Some(outcome.laplace_nll),
                    converged: outcome.converged,
                    termination: Some(outcome.termination),
                    iterations: outcome.iterations,
                    dropped_carry_over_sensitivity: outcome.dropped.clone(),
                    normalized_dropped_carry_over_sensitivity: outcome.normalized_dropped.clone(),
                    carry_over_estimate: None,
                    error: None,
                };
                let max_normalized = attempt.max_normalized_dropped_carry_over_sensitivity();
                let estimate_depth = match check {
                    CarryOverCheck::NormalizedSensitivity { .. } => None,
                    CarryOverCheck::FullWidthOneStep { .. } => Some(covering_lookahead(schedule)),
                    CarryOverCheck::LookaheadOneStep { .. } => Some(1),
                };
                let tolerance = check.tolerance();
                if !outcome.converged {
                    fallback = Some(FallbackReason::BlockNotConverged {
                        termination: outcome.termination,
                    });
                } else if let Some(lookahead) = estimate_depth {
                    match estimate_carry_over_error(
                        model,
                        subject,
                        schedule,
                        &outcome,
                        policy.shrink_relative_information_threshold,
                        &prior_precision,
                        lookahead,
                        generic_ode_solver,
                    ) {
                        Ok(estimate) => {
                            fallback = estimate_rejection(&estimate, tolerance);
                            attempt.carry_over_estimate = Some(estimate);
                        }
                        Err(error) => {
                            fallback = Some(FallbackReason::CheckFailed {
                                error: error.to_string(),
                            });
                        }
                    }
                } else if max_normalized.is_nan() || max_normalized > tolerance {
                    fallback =
                        Some(FallbackReason::DroppedSensitivityAboveTolerance { max_normalized });
                }
                if outcome.converged && fallback.is_none() {
                    chosen = Some((ComposedCarrier::BlockElimination, outcome));
                }
                block_attempt = Some(attempt);
            }
            Err(error) => {
                fallback = Some(FallbackReason::BlockFailed {
                    error: error.to_string(),
                });
                block_attempt = Some(BlockAttempt {
                    laplace_nll: None,
                    converged: false,
                    termination: None,
                    iterations: 0,
                    dropped_carry_over_sensitivity: Vec::new(),
                    normalized_dropped_carry_over_sensitivity: Vec::new(),
                    carry_over_estimate: None,
                    error: Some(error.to_string()),
                });
            }
        }
    }
    let (carrier, outcome) = match chosen {
        Some(chosen) => chosen,
        None => (
            ComposedCarrier::Joint,
            joint_path(
                model,
                subject,
                schedule,
                policy.shrink_relative_information_threshold,
                &prior_precision,
                tolerance,
                max_iterations,
                generic_ode_solver,
            )?,
        ),
    };

    let mut mode = outcome.mode;
    mode.resize(full_latent_dimension, 0.0);
    Ok(ComposedLatentTreatmentResult {
        mode,
        conditional_nll: outcome.conditional_nll,
        laplace_nll: outcome.laplace_nll,
        carrier,
        fallback,
        block_attempt,
        marginalized_groups,
        marginalized_group_labels,
        structural_marginalization_skipped,
        shrunk_coordinate_labels: shrunk_coordinate_labels(model, schedule, &outcome.shrunk),
        fully_shrunk_groups: fully_shrunk_groups(model, schedule.group_count(), &outcome.shrunk),
        shrunk_coordinates: outcome.shrunk,
        relative_information: outcome.relative_information,
        full_latent_dimension,
        reduced_latent_dimension,
        searched_latent_dimension: outcome.searched_dimension,
        sensitivity_width: match carrier {
            ComposedCarrier::Joint => reduced_latent_dimension,
            ComposedCarrier::BlockElimination => match policy.carry_over {
                CarryOverTreatment::BlockElimination { direction, .. } => {
                    direction_sensitivity_width(direction, q, r)
                }
                CarryOverTreatment::Joint => q + r,
            },
        },
        iterations: outcome.iterations,
        converged: outcome.converged,
        reduced_gradient_norm: outcome.reduced_gradient_norm,
        full_gradient_norm: outcome.full_gradient_norm,
    })
}

/// A lookahead depth that keeps every occasion segment of `schedule` live, so the truncated pass is
/// the full one (a subject has at most one segment per occasion).
fn covering_lookahead(schedule: &SubjectOccasionSchedule) -> usize {
    schedule.occasions.len().saturating_sub(1)
}

/// Why a nats-scale estimate rejects the block result, if it does. An estimate whose curvature
/// needed damping is never trusted, whatever the tolerance.
fn estimate_rejection(estimate: &CarryOverErrorEstimate, tolerance: f64) -> Option<FallbackReason> {
    let error = estimate.estimated_nats_error;
    if estimate.damping > 0.0 {
        Some(FallbackReason::CheckCurvatureIndefinite {
            damping: estimate.damping,
        })
    } else if error.is_nan() || error.abs() > tolerance {
        Some(FallbackReason::EstimatedErrorAboveTolerance {
            estimated_nats_error: error,
        })
    } else {
        None
    }
}

/// [`CarryOverErrorEstimate`] for a converged block outcome on the (trimmed) subject.
#[allow(clippy::too_many_arguments)]
fn estimate_carry_over_error(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    block: &PathOutcome,
    threshold: Option<f64>,
    prior_precision: &[f64],
    lookahead: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<CarryOverErrorEstimate> {
    let q = model.eta_dimension();
    let n = block.mode.len();
    let (carrier, diagnostics) = truncated_carrier(
        model,
        subject,
        schedule,
        &block.mode,
        generic_ode_solver,
        lookahead,
    )?;
    // The block's own logdet, recovered from its Laplace value: `L = f + ½logdet − ½n·ln 2π`.
    let block_logdet = 2.0 * (block.laplace_nll - block.conditional_nll)
        + n as f64 * (2.0 * std::f64::consts::PI).ln();
    // A coordinate stays pinned only if both the block carrier and the check carrier screen it;
    // the check sees information the truncation hid (a carry-over-only group's), so it can free
    // coordinates, and then the decrement measures what pinning them costs.
    let pinned: Vec<usize> = match threshold {
        Some(threshold) => {
            let (_, check_screened) = screen(
                q,
                prior_precision,
                &diagnostics.data_information_diagonal,
                threshold,
            );
            block
                .shrunk
                .iter()
                .copied()
                .filter(|index| check_screened.contains(index))
                .collect()
        }
        None => Vec::new(),
    };
    let projection = KappaShrinkProjection::new(model, schedule.group_count(), &pinned)?;
    let free_gradient = projection.project_gradient(&carrier.gradient);
    let free_hessian = projection.project_curvature(&carrier.hessian);
    let mut damping = 0.0;
    let free_lower = cholesky_with_damping_floor(&free_hessian, &mut damping)?;
    let step = solve_cholesky(&free_lower, &free_gradient)?;
    let newton_decrement_nats = 0.5
        * free_gradient
            .iter()
            .zip(&step)
            .map(|(g, s)| g * s)
            .sum::<f64>();
    let mut full_damping = 0.0;
    let full_lower = cholesky_with_damping_floor(&carrier.hessian, &mut full_damping)?;
    let logdet_nats = 0.5 * (block_logdet - logdet_from_cholesky(&full_lower));
    Ok(CarryOverErrorEstimate {
        lookahead,
        newton_decrement_nats,
        logdet_nats,
        estimated_nats_error: newton_decrement_nats + logdet_nats,
        free_dimension: projection.searched_dimension(),
        damping: damping.max(full_damping),
        tail_normalized_dropped_carry_over_sensitivity: diagnostics
            .normalized_dropped_carry_over_sensitivity
            .iter()
            .copied()
            .fold(0.0, |max, value| {
                if max.is_nan() || value.is_nan() {
                    f64::NAN
                } else {
                    max.max(value)
                }
            }),
    })
}

/// `(Π⁻¹)_ll` for each kappa coordinate `l`; empty without an occasion block.
fn kappa_prior_precision_diagonal(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    let Some(block) = &model.occasion_block else {
        return Ok(Vec::new());
    };
    let r = block.pi.len();
    let lower = cholesky(&block.pi)?;
    (0..r)
        .map(|l| {
            let mut unit = vec![0.0; r];
            unit[l] = 1.0;
            Ok(solve_cholesky(&lower, &unit)?[l])
        })
        .collect()
}

/// Relative information for every kappa coordinate, and the global indices it screens out.
fn screen(
    q: usize,
    prior_precision: &[f64],
    information_diagonal: &[f64],
    threshold: f64,
) -> (Vec<f64>, Vec<usize>) {
    let r = prior_precision.len();
    let relative: Vec<f64> = information_diagonal[q..]
        .iter()
        .enumerate()
        .map(|(offset, information)| information / prior_precision[offset % r])
        .collect();
    let shrunk = relative
        .iter()
        .enumerate()
        .filter(|(_, &value)| value < threshold)
        .map(|(offset, _)| q + offset)
        .collect();
    (relative, shrunk)
}

#[allow(clippy::too_many_arguments)]
fn block_path(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    direction: BlockSearchDirection,
    threshold: Option<f64>,
    prior_precision: &[f64],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<PathOutcome> {
    let q = model.eta_dimension();
    let n = q + model.kappa_dimension() * schedule.group_count();
    let mut relative_information = Vec::new();
    let mut shrunk = Vec::new();
    if let Some(threshold) = threshold {
        let (_, diagnostics) =
            washout_truncated_carrier(model, subject, schedule, &vec![0.0; n], generic_ode_solver)?;
        (relative_information, shrunk) = screen(
            q,
            prior_precision,
            &diagnostics.data_information_diagonal,
            threshold,
        );
    }
    if shrunk.is_empty() {
        let block = evaluate_subject_occasion_aware_block_elimination(
            model,
            subject,
            schedule,
            direction,
            tolerance,
            max_iterations,
            generic_ode_solver,
        )?;
        return Ok(PathOutcome {
            mode: block.mode,
            conditional_nll: block.conditional_nll,
            laplace_nll: block.laplace_nll,
            shrunk,
            relative_information,
            searched_dimension: n,
            iterations: block.iterations,
            converged: block.converged,
            termination: block.termination,
            reduced_gradient_norm: block.gradient_norm,
            full_gradient_norm: block.gradient_norm,
            dropped: block.dropped_carry_over_sensitivity,
            normalized_dropped: block.normalized_dropped_carry_over_sensitivity,
        });
    }
    let jacobian_search = |latent: &[f64]| {
        truncated_gradient_jacobian_carrier(model, subject, schedule, latent, generic_ode_solver)
    };
    // Each direction keeps the merit its unscreened search uses (`block_elimination`): the Jacobian
    // direction needs a step lowering ‖F‖ or the NLL.
    let (evaluate_search, curvature, merit): (Option<SearchCarrier>, _, _) = match direction {
        BlockSearchDirection::TruncatedHessian => {
            (None, ShrinkCurvature::Arrow, LineSearchMerit::GradientNorm)
        }
        BlockSearchDirection::LookaheadJacobian => (
            Some(&jacobian_search),
            ShrinkCurvature::ArrowWithJacobianSearch {
                structured: segment_groups_increase(schedule),
            },
            LineSearchMerit::GradientNormOrObjectiveValue,
        ),
    };
    let search = shrunk_mode_search(
        model,
        schedule.group_count(),
        &shrunk,
        |latent| washout_truncated_carrier(model, subject, schedule, latent, generic_ode_solver),
        evaluate_search,
        curvature,
        merit,
        tolerance,
        max_iterations,
        Some(TrustRegion::from_prior(model, schedule.group_count()).caps),
    )?;
    Ok(PathOutcome {
        conditional_nll: search.carrier.conditional_nll,
        laplace_nll: laplace_nll_from(search.carrier.conditional_nll, search.logdet, n),
        mode: search.mode,
        shrunk,
        relative_information,
        searched_dimension: search.reduced_latent_dimension,
        iterations: search.iterations,
        converged: search.converged,
        termination: search.termination,
        reduced_gradient_norm: search.reduced_gradient_norm,
        full_gradient_norm: search.full_gradient_norm,
        dropped: search.extra.dropped_carry_over_sensitivity,
        normalized_dropped: search.extra.normalized_dropped_carry_over_sensitivity,
    })
}

#[allow(clippy::too_many_arguments)]
fn joint_path(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    threshold: Option<f64>,
    prior_precision: &[f64],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<PathOutcome> {
    let q = model.eta_dimension();
    let n = q + model.kappa_dimension() * schedule.group_count();
    let mut relative_information = Vec::new();
    let mut shrunk = Vec::new();
    if let Some(threshold) = threshold {
        let information = subject_occasion_aware_data_fisher_information(
            model,
            subject,
            schedule,
            &vec![0.0; n],
            generic_ode_solver,
        )?;
        let diagonal: Vec<f64> = (0..n).map(|i| information[i][i]).collect();
        (relative_information, shrunk) = screen(q, prior_precision, &diagonal, threshold);
    }
    if shrunk.is_empty() {
        let joint = evaluate_subject_occasion_aware_laplace(
            model,
            subject,
            schedule,
            tolerance,
            max_iterations,
            generic_ode_solver,
        )?;
        return Ok(PathOutcome {
            mode: joint.mode,
            conditional_nll: joint.conditional_nll,
            laplace_nll: joint.laplace_nll,
            shrunk,
            relative_information,
            searched_dimension: n,
            iterations: joint.iterations,
            converged: joint.converged,
            termination: if joint.converged {
                SearchTermination::Converged
            } else {
                SearchTermination::IterationLimit
            },
            reduced_gradient_norm: joint.gradient_norm,
            full_gradient_norm: joint.gradient_norm,
            dropped: Vec::new(),
            normalized_dropped: Vec::new(),
        });
    }
    let search = shrunk_mode_search(
        model,
        schedule.group_count(),
        &shrunk,
        |latent| {
            conditional_nll_occasion_aware_gradient_hessian(
                model,
                subject,
                schedule,
                latent,
                generic_ode_solver,
            )
            .map(|carrier| (carrier, ()))
        },
        None,
        ShrinkCurvature::Dense,
        LineSearchMerit::ObjectiveValueWithRoundoffSlack,
        tolerance,
        max_iterations,
        None,
    )?;
    Ok(PathOutcome {
        conditional_nll: search.carrier.conditional_nll,
        laplace_nll: laplace_nll_from(search.carrier.conditional_nll, search.logdet, n),
        mode: search.mode,
        shrunk,
        relative_information,
        searched_dimension: search.reduced_latent_dimension,
        iterations: search.iterations,
        converged: search.converged,
        termination: search.termination,
        reduced_gradient_norm: search.reduced_gradient_norm,
        full_gradient_norm: search.full_gradient_norm,
        dropped: Vec::new(),
        normalized_dropped: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_elimination::{ArrowSchur, BlockEliminationResult};
    use crate::iov_test_support::*;
    use crate::occasion_execution::{
        DenseDampedCholesky, ModeLinearAlgebra, OccasionAwareLaplaceResult,
    };
    use crate::occasions::{build_subject_schedule, OccasionInformativeness};
    use crate::shrink_to_prior_mean::{
        evaluate_subject_occasion_aware_shrink_to_prior_mean, KappaShrinkProjection,
    };
    use crate::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization;

    const PI: f64 = 0.3;

    fn clearance_plan(kernel: Kernel) -> ExecutableModelPlan {
        iv_iov_plan(kernel, 0.2, &[vec![PI * PI]], Residual::Proportional(0.1))
    }

    fn policy(
        structural: bool,
        threshold: Option<f64>,
        carry_over: CarryOverTreatment,
    ) -> ComposedLatentTreatmentPolicy {
        ComposedLatentTreatmentPolicy {
            structural_marginalization: structural,
            shrink_relative_information_threshold: threshold,
            carry_over,
        }
    }

    fn nats_check(check: CarryOverCheck) -> CarryOverTreatment {
        CarryOverTreatment::BlockElimination {
            check,
            direction: BlockSearchDirection::TruncatedHessian,
        }
    }

    fn full_width(nats_tolerance: f64) -> CarryOverTreatment {
        nats_check(CarryOverCheck::FullWidthOneStep { nats_tolerance })
    }

    fn lookahead_one(nats_tolerance: f64) -> CarryOverTreatment {
        nats_check(CarryOverCheck::LookaheadOneStep { nats_tolerance })
    }

    fn estimate_of(result: &ComposedLatentTreatmentResult) -> CarryOverErrorEstimate {
        result
            .block_attempt
            .as_ref()
            .and_then(|attempt| attempt.carry_over_estimate.clone())
            .expect("a converged block attempt with a nats check carries an estimate")
    }

    fn block_error(result: &ComposedLatentTreatmentResult, reference: f64) -> f64 {
        result.block_attempt.as_ref().unwrap().laplace_nll.unwrap() - reference
    }

    /// An unsampled dose, then six samples 20% above the typical profile 36h later.
    fn off_profile_carry_over_subject() -> SubjectEvents {
        let mut records = vec![(0.0, Some(100.0)), (36.0, Some(100.0))];
        records.extend((1..=6).map(|i| (36.0 + 1.5 * i as f64, None)));
        subject_from(&records, 1.2)
    }

    fn every_dose_ka_subject() -> SubjectEvents {
        // Ten daily doses: dense sampling after dose 0, troughs before doses 3 and 6, then three
        // trailing unsampled doses.
        let mut samples: Vec<(usize, f64)> = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
            .iter()
            .map(|&h| (0, h))
            .collect();
        samples.extend([(2, 23.5), (5, 23.5), (6, 3.0)]);
        oral_qd_subject(10, &samples, 1.1)
    }

    fn block_with(tolerance: f64) -> CarryOverTreatment {
        CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::NormalizedSensitivity { tolerance },
            direction: BlockSearchDirection::TruncatedHessian,
        }
    }

    fn composed(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        policy: &ComposedLatentTreatmentPolicy,
    ) -> ComposedLatentTreatmentResult {
        evaluate_subject_occasion_aware_composed(
            plan,
            subject,
            schedule,
            policy,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap()
    }

    fn joint(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> OccasionAwareLaplaceResult {
        let result = evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    fn block(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> BlockEliminationResult {
        let result = evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            BlockSearchDirection::TruncatedHessian,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    /// Unsampled dose at 0 (`CarryOverOnly`), two sampled daily occasions, then two trailing
    /// unsampled doses (`StructurallyNonInformative`): K = 5.
    fn mixed_subject() -> SubjectEvents {
        let mut records = vec![(0.0, Some(100.0)), (24.0, Some(100.0))];
        records.extend((1..=4).map(|i| (24.0 + 2.0 * i as f64, None)));
        records.push((48.0, Some(100.0)));
        records.extend((1..=4).map(|i| (48.0 + 2.0 * i as f64, None)));
        records.extend([(72.0, Some(100.0)), (96.0, Some(100.0))]);
        subject_from(&records, 1.0)
    }

    #[test]
    fn degenerate_policies_reproduce_each_strategy_bit_for_bit() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = mixed_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        assert_eq!(
            schedule
                .groups
                .iter()
                .map(|group| group.informativeness)
                .collect::<Vec<_>>(),
            vec![
                OccasionInformativeness::CarryOverOnly,
                OccasionInformativeness::DirectlyObserved,
                OccasionInformativeness::DirectlyObserved,
                OccasionInformativeness::StructurallyNonInformative,
                OccasionInformativeness::StructurallyNonInformative,
            ]
        );

        let plain = composed(
            &plan,
            &subject,
            &schedule,
            &policy(false, None, CarryOverTreatment::Joint),
        );
        let reference = joint(&plan, &subject, &schedule);
        assert_eq!(plain.laplace_nll, reference.laplace_nll);
        assert_eq!(plain.mode, reference.mode);
        assert_eq!(plain.carrier, ComposedCarrier::Joint);
        assert!(plain.block_attempt.is_none() && plain.fallback.is_none());

        let structural = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, None, CarryOverTreatment::Joint),
        );
        let reference = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &every_dose_rule(),
            &schedule,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert_eq!(structural.laplace_nll, reference.laplace_nll);
        assert_eq!(structural.mode, reference.mode);
        assert_eq!(structural.marginalized_groups, vec![3, 4]);
        assert_eq!(structural.reduced_latent_dimension, 4);

        let unscreened_block = composed(
            &plan,
            &subject,
            &schedule,
            &policy(false, None, block_with(f64::INFINITY)),
        );
        let reference = block(&plan, &subject, &schedule);
        assert_eq!(unscreened_block.carrier, ComposedCarrier::BlockElimination);
        assert_eq!(unscreened_block.laplace_nll, reference.laplace_nll);
        assert_eq!(unscreened_block.mode, reference.mode);
        assert_eq!(unscreened_block.sensitivity_width, 2);

        // Absolute threshold 1 on information is relative threshold π² on information / (1/π²).
        let screened = composed(
            &plan,
            &subject,
            &schedule,
            &policy(false, Some(PI * PI), CarryOverTreatment::Joint),
        );
        let reference = evaluate_subject_occasion_aware_shrink_to_prior_mean(
            &plan,
            &subject,
            &schedule,
            1.0,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(!reference.shrunk_coordinates.is_empty());
        assert_eq!(screened.shrunk_coordinates, reference.shrunk_coordinates);
        assert_eq!(screened.laplace_nll, reference.laplace_nll);
        assert_eq!(screened.mode, reference.mode);
    }

    #[test]
    fn block_carrier_keeps_a_carry_over_only_group_at_the_prior_mean() {
        let plan = clearance_plan(Kernel::Analytical);
        // Group 0 leaves ~55% of its dose behind at the second dose: real carry-over information.
        let subject = carry_over_subject(12.0, 6);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        assert_eq!(
            schedule.groups[0].informativeness,
            OccasionInformativeness::CarryOverOnly
        );
        let (_, diagnostics) =
            washout_truncated_carrier(&plan, &subject, &schedule, &[0.0; 3], Default::default())
                .unwrap();
        assert_eq!(diagnostics.data_information_diagonal[1], 0.0);
        assert!(diagnostics.data_information_diagonal[2] > 1.0);
        // The full-width information does see it.
        let full = subject_occasion_aware_data_fisher_information(
            &plan,
            &subject,
            &schedule,
            &[0.0; 3],
            Default::default(),
        )
        .unwrap();
        assert!(full[1][1] > 1.0, "{}", full[1][1]);

        let unscreened = block(&plan, &subject, &schedule);
        assert_eq!(unscreened.mode[1], 0.0);
        let screened = composed(
            &plan,
            &subject,
            &schedule,
            &policy(false, Some(1e-3), block_with(f64::INFINITY)),
        );
        assert_eq!(
            screened.carrier,
            ComposedCarrier::BlockElimination,
            "{screened:?}"
        );
        assert_eq!(screened.shrunk_coordinates, vec![1]);
        assert_eq!(screened.fully_shrunk_groups, vec![0]);
        assert_eq!(screened.searched_latent_dimension, 2);
        assert!(
            (screened.laplace_nll - unscreened.laplace_nll).abs() < 1e-10,
            "screened={} unscreened={}",
            screened.laplace_nll,
            unscreened.laplace_nll
        );
    }

    #[test]
    fn structural_then_block_matches_joint_laplace_under_washout() {
        let plan = clearance_plan(Kernel::Analytical);
        // Three weekly sampled occasions, then two trailing unsampled weekly doses.
        let mut records = Vec::new();
        for occasion in 0..5 {
            let start = 168.0 * occasion as f64;
            records.push((start, Some(100.0)));
            if occasion < 3 {
                records.extend((1..=5).map(|i| (start + 1.8 * i as f64, None)));
            }
        }
        let subject = subject_from(&records, 1.0);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let result = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), block_with(1e-6)),
        );
        let reference = joint(&plan, &subject, &schedule);
        assert_eq!(result.carrier, ComposedCarrier::BlockElimination);
        assert!(result.fallback.is_none());
        assert_eq!(result.marginalized_groups, vec![3, 4]);
        assert_eq!(result.full_latent_dimension, 6);
        assert_eq!(result.reduced_latent_dimension, 4);
        assert_eq!(result.sensitivity_width, 2);
        assert!(result.shrunk_coordinates.is_empty());
        assert!(
            relative_error(result.laplace_nll, reference.laplace_nll) < 1e-10,
            "composed={} joint={}",
            result.laplace_nll,
            reference.laplace_nll
        );
        for (c, j) in result.mode.iter().zip(&reference.mode) {
            assert!(
                (c - j).abs() < 1e-6,
                "{:?} vs {:?}",
                result.mode,
                reference.mode
            );
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn a_partial_group_shrink_keeps_the_arrow_algebra_exact() {
        let pi = vec![vec![0.09, 0.03], vec![0.03, 0.04]];
        let plan = iv_iov_plan(Kernel::Analytical, 0.2, &pi, Residual::Proportional(0.1));
        let subject = repeated_occasions_subject(3, 24.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.05, 0.1, -0.05, -0.2, 0.1, 0.15, -0.1];
        let (carrier, _) =
            washout_truncated_carrier(&plan, &subject, &schedule, &latent, Default::default())
                .unwrap();
        // KAPPA_V of group 0 (partial), all of group 1, nothing of group 2.
        let projection = KappaShrinkProjection::new(&plan, 3, &[2, 3, 4]).unwrap();
        assert_eq!(projection.searched_block_sizes(), vec![1, 0, 2]);
        let hessian = projection.project_curvature(&carrier.hessian);
        let gradient = projection.project_gradient(&carrier.gradient);
        // The group-0 and group-2 blocks stay decoupled.
        for a in 1..2 {
            for b in 2..4 {
                assert_eq!(hessian[a][b], 0.0);
                assert_eq!(hessian[b][a], 0.0);
            }
        }
        let arrow = ArrowSchur {
            q: 1,
            block_sizes: projection.searched_block_sizes(),
        };
        let arrow_step = arrow.newton_step(&hessian, &gradient).unwrap();
        let dense_step = DenseDampedCholesky
            .newton_step(&hessian, &gradient)
            .unwrap();
        for (a, d) in arrow_step.iter().zip(&dense_step) {
            assert!(
                (a - d).abs() < 1e-12,
                "arrow={arrow_step:?} dense={dense_step:?}"
            );
        }
        let arrow_logdet = arrow.log_determinant(&hessian).unwrap();
        let dense_logdet = DenseDampedCholesky.log_determinant(&hessian).unwrap();
        assert!((arrow_logdet - dense_logdet).abs() < 1e-12);
        // The shrunk KAPPA_V follows its conditional prior mean given KAPPA_CL.
        let lifted = projection.lift(&[0.05, 0.1, 0.15, -0.1]);
        assert_eq!(lifted[3..5], [0.0, 0.0]);
        assert!((lifted[2] - 0.03 / 0.09 * 0.1).abs() < 1e-15);
    }

    fn two_sampled_occasions(gap: f64, amount: f64) -> SubjectEvents {
        let mut records = vec![(0.0, Some(amount))];
        records.extend((1..=4).map(|i| (2.0 * i as f64, None)));
        records.push((gap, Some(amount)));
        records.extend((1..=4).map(|i| (gap + 2.0 * i as f64, None)));
        subject_from(&records, amount / 100.0)
    }

    fn switch_diagnostics(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (f64, f64) {
        let schedule = build_subject_schedule(&every_dose_rule(), subject).unwrap();
        let (_, diagnostics) =
            washout_truncated_carrier(plan, subject, &schedule, &[0.0; 3], Default::default())
                .unwrap();
        assert_eq!(diagnostics.dropped_carry_over_sensitivity.len(), 1);
        (
            diagnostics.dropped_carry_over_sensitivity[0],
            diagnostics.normalized_dropped_carry_over_sensitivity[0],
        )
    }

    #[test]
    fn normalized_dropped_sensitivity_is_unitless_and_falls_with_washout() {
        let plan = clearance_plan(Kernel::Analytical);
        let (raw, normalized) = switch_diagnostics(&plan, &two_sampled_occasions(24.0, 100.0));
        let (raw_scaled, normalized_scaled) =
            switch_diagnostics(&plan, &two_sampled_occasions(24.0, 100_000.0));
        assert!(relative_error(raw_scaled, 1000.0 * raw) < 1e-12);
        assert!(relative_error(normalized_scaled, normalized) < 1e-12);

        let k = 4.0 / 20.0;
        let mut previous_normalized = f64::INFINITY;
        let mut previous_at_switch = 0.0;
        for gap in [12.0, 24.0, 48.0, 96.0] {
            let (raw, normalized) = switch_diagnostics(&plan, &two_sampled_occasions(gap, 100.0));
            assert!(
                normalized < previous_normalized,
                "gap={gap}: {normalized} !< {previous_normalized}"
            );
            // The peak is right after the second dose, 100·(1 + e), e = exp(−k·gap). At κ = 0 the
            // dropped gradient is k·gap·100e and the dropped Hessian (κκ plus both η–κ entries, all
            // equal for CL = CL·exp(η + κ)) has Frobenius norm √3·|k·gap·(k·gap − 1)|·100e.
            let (kt, e) = (k * gap, (-k * gap).exp());
            let expected = kt.max(3.0_f64.sqrt() * (kt * (kt - 1.0)).abs()) * e / (1.0 + e);
            assert!(
                relative_error(normalized, expected) < 1e-9,
                "gap={gap}: {normalized} vs {expected}"
            );
            // The rejected alternative — dividing by the state at the switch — is k·gap and grows
            // with washout: it would flag exactly the switches the truncation handles best.
            let at_switch = raw / (100.0 * (-k * gap).exp());
            assert!(relative_error(at_switch, k * gap) < 1e-9);
            assert!(at_switch > previous_at_switch);
            previous_normalized = normalized;
            previous_at_switch = at_switch;
        }
    }

    #[test]
    fn falls_back_to_joint_above_the_tolerance_and_not_below_it() {
        let plan = clearance_plan(Kernel::Analytical);
        let close = repeated_occasions_subject(3, 12.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &close).unwrap();
        let fell_back = composed(
            &plan,
            &close,
            &schedule,
            &policy(true, Some(0.01), block_with(1e-2)),
        );
        let joint_path = composed(
            &plan,
            &close,
            &schedule,
            &policy(true, Some(0.01), CarryOverTreatment::Joint),
        );
        assert_eq!(fell_back.carrier, ComposedCarrier::Joint);
        let attempt = fell_back.block_attempt.as_ref().unwrap();
        let max_normalized = attempt.max_normalized_dropped_carry_over_sensitivity();
        assert!(max_normalized > 0.1, "{max_normalized}");
        assert_eq!(
            fell_back.fallback,
            Some(FallbackReason::DroppedSensitivityAboveTolerance { max_normalized })
        );
        assert_eq!(fell_back.laplace_nll, joint_path.laplace_nll);
        assert_eq!(fell_back.mode, joint_path.mode);
        // The block value it rejected really was worse.
        assert!(
            (attempt.laplace_nll.unwrap() - joint_path.laplace_nll).abs() > 1e-3,
            "{attempt:?}"
        );

        let far = repeated_occasions_subject(3, 72.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &far).unwrap();
        let kept = composed(
            &plan,
            &far,
            &schedule,
            &policy(true, Some(0.01), block_with(1e-2)),
        );
        assert_eq!(kept.carrier, ComposedCarrier::BlockElimination);
        assert!(kept.fallback.is_none());
        assert!(
            kept.block_attempt
                .as_ref()
                .unwrap()
                .max_normalized_dropped_carry_over_sensitivity()
                < 1e-3
        );
    }

    #[test]
    fn dropped_curvature_alone_can_trigger_the_fallback() {
        let plan = clearance_plan(Kernel::Analytical);
        // An unsampled dose, then six samples 20% above the typical profile 36h later. The carried
        // gradient is small (k·T·e^{−kT} ≈ 0.005 of the peak), but the dropped curvature is k·T
        // times larger and, weighted by those residuals, moves the Laplace logdet.
        let mut records = vec![(0.0, Some(100.0)), (36.0, Some(100.0))];
        records.extend((1..=6).map(|i| (36.0 + 1.5 * i as f64, None)));
        let subject = subject_from(&records, 1.2);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let reference = joint(&plan, &subject, &schedule);
        let unscreened = block(&plan, &subject, &schedule);
        assert!(
            (unscreened.laplace_nll - reference.laplace_nll).abs() > 0.03,
            "block={} joint={}",
            unscreened.laplace_nll,
            reference.laplace_nll
        );
        let first_order_only = unscreened.dropped_carry_over_sensitivity[0] / 100.0;
        assert!(first_order_only < 0.01, "{first_order_only}");
        let result = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), block_with(0.01)),
        );
        assert!(matches!(
            result.fallback,
            Some(FallbackReason::DroppedSensitivityAboveTolerance { max_normalized }) if max_normalized > 0.01
        ));
        assert_eq!(result.carrier, ComposedCarrier::Joint);
    }

    #[test]
    fn a_non_converged_block_search_falls_back_and_is_recorded() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(3, 72.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let result = evaluate_subject_occasion_aware_composed(
            &plan,
            &subject,
            &schedule,
            &policy(false, None, block_with(f64::INFINITY)),
            1e-6,
            1,
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            result.fallback,
            Some(FallbackReason::BlockNotConverged {
                termination: SearchTermination::IterationLimit
            })
        );
        assert!(!result.block_attempt.unwrap().converged);
        assert_eq!(result.carrier, ComposedCarrier::Joint);
        // The fallback shares the iteration cap, and its own non-convergence is reported too.
        assert!(!result.converged);
    }

    #[test]
    fn a_stalled_block_search_stops_on_its_exhausted_line_search_and_falls_back_quickly() {
        let plan = clearance_plan(Kernel::Analytical);
        for scale in [0.2, 2.0, 5.0] {
            let subject = off_profile_iv_subject(&plan, scale);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let result = evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                &policy(false, None, lookahead_one(0.01)),
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            let attempt = result.block_attempt.as_ref().unwrap();
            // Before the fix each of these spent the whole 100-iteration budget.
            assert_eq!(
                result.fallback,
                Some(FallbackReason::BlockNotConverged {
                    termination: SearchTermination::LineSearchExhausted
                }),
                "scale {scale}"
            );
            assert!(attempt.iterations <= 5, "scale {scale}: {attempt:?}");
            assert_eq!(result.carrier, ComposedCarrier::Joint);
            assert!(result.converged);
            let joint = evaluate_subject_occasion_aware_laplace(
                &plan,
                &subject,
                &schedule,
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            assert_eq!(result.laplace_nll, joint.laplace_nll, "scale {scale}");
        }
    }

    #[test]
    fn the_jacobian_direction_lets_the_nats_check_reject_off_profile_block_results() {
        let plan = clearance_plan(Kernel::Analytical);
        let jacobian_lookahead = CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::LookaheadOneStep {
                nats_tolerance: 0.01,
            },
            direction: BlockSearchDirection::LookaheadJacobian,
        };
        for scale in [0.2, 2.0, 5.0] {
            let subject = off_profile_iv_subject(&plan, scale);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let result = evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                &policy(false, None, jacobian_lookahead),
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            let attempt = result.block_attempt.as_ref().unwrap();
            assert_eq!(attempt.termination, Some(SearchTermination::Converged));
            // The block search now reaches its root, and the calibrated check (not
            // non-convergence) is what rejects it.
            assert!(
                matches!(
                    result.fallback,
                    Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error })
                        if estimated_nats_error > 0.1
                ),
                "scale {scale}: {:?}",
                result.fallback
            );
            assert_eq!(result.carrier, ComposedCarrier::Joint);
            let reference = evaluate_subject_occasion_aware_laplace(
                &plan,
                &subject,
                &schedule,
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            assert_eq!(result.laplace_nll, reference.laplace_nll, "scale {scale}");
        }
    }

    /// The same off-profile subjects behind a leading unsampled dose two days earlier: its group has
    /// zero truncated information, so screening pins it and the block search runs through the
    /// screened path rather than the unscreened `block_elimination` entry point. That path must use
    /// the Jacobian direction's own globalization (a step lowering ‖F‖ or the NLL). Under
    /// the plain gradient-norm merit it stopped at iteration 0 on these data, and on 22–29 of the
    /// 300 subjects of the every-dose Ka large-scale cohort (`validation/iov/README.md` §5).
    #[test]
    fn a_screened_jacobian_block_search_keeps_its_globalization_off_profile() {
        let plan = clearance_plan(Kernel::Analytical);
        let jacobian_lookahead = CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::LookaheadOneStep {
                nats_tolerance: 0.01,
            },
            direction: BlockSearchDirection::LookaheadJacobian,
        };
        for scale in [0.2, 2.0, 5.0] {
            let shifted = off_profile_iv_subject(&plan, scale);
            let mut events = vec![dose(0.0, 0, 100.0)];
            events.extend(shifted.events.into_iter().map(|mut event| {
                event.time += 48.0;
                event.source_row += 1;
                event
            }));
            let subject = SubjectEvents {
                subject: shifted.subject,
                events,
            };
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let result = evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                &policy(false, Some(0.01), jacobian_lookahead),
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            assert_eq!(result.shrunk_coordinates, vec![1], "scale {scale}");
            let attempt = result.block_attempt.as_ref().unwrap();
            assert_eq!(
                attempt.termination,
                Some(SearchTermination::Converged),
                "scale {scale}: {:?}",
                result.fallback
            );
            // Converged off-profile roots still sit far from joint: the check rejects them (or
            // refuses to trust its own indefinite curvature), never non-convergence.
            assert!(
                matches!(
                    result.fallback,
                    Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error })
                        if estimated_nats_error > 0.1
                ) || matches!(
                    result.fallback,
                    Some(FallbackReason::CheckCurvatureIndefinite { .. })
                ),
                "scale {scale}: {:?}",
                result.fallback
            );
            assert_eq!(result.carrier, ComposedCarrier::Joint);
        }
    }

    #[test]
    fn a_screened_block_search_finds_the_same_mode_along_either_direction() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let run = |direction| {
            evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                &policy(
                    true,
                    Some(0.01),
                    CarryOverTreatment::BlockElimination {
                        check: CarryOverCheck::LookaheadOneStep {
                            nats_tolerance: 0.01,
                        },
                        direction,
                    },
                ),
                1e-10,
                50,
                Default::default(),
            )
            .unwrap()
        };
        let arrow = run(BlockSearchDirection::TruncatedHessian);
        let jacobian = run(BlockSearchDirection::LookaheadJacobian);
        for result in [&arrow, &jacobian] {
            assert_eq!(
                result.carrier,
                ComposedCarrier::BlockElimination,
                "{result:?}"
            );
            assert_eq!(result.shrunk_coordinates.len(), 3);
        }
        assert_eq!(arrow.sensitivity_width, 4);
        assert_eq!(jacobian.sensitivity_width, 5);
        for (a, b) in arrow.mode.iter().zip(&jacobian.mode) {
            assert!((a - b).abs() < 1e-8, "{a} vs {b}");
        }
        assert!((arrow.laplace_nll - jacobian.laplace_nll).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_policy_numbers() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(1, 24.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        for bad in [
            policy(false, Some(f64::NAN), CarryOverTreatment::Joint),
            policy(false, Some(-1.0), CarryOverTreatment::Joint),
            policy(false, None, block_with(f64::NAN)),
            policy(
                false,
                None,
                nats_check(CarryOverCheck::FullWidthOneStep {
                    nats_tolerance: -1e-3,
                }),
            ),
            policy(
                false,
                None,
                nats_check(CarryOverCheck::LookaheadOneStep {
                    nats_tolerance: f64::NAN,
                }),
            ),
        ] {
            assert!(evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                &bad,
                1e-6,
                50,
                Default::default()
            )
            .is_err());
        }
    }

    #[test]
    fn generic_ode_agrees_with_the_analytical_kernel() {
        let _guard = crate::telemetry::test_guard();
        let analytical = clearance_plan(Kernel::Analytical);
        let ode = clearance_plan(Kernel::GenericOde);
        let mut records = Vec::new();
        for occasion in 0..4 {
            let start = 24.0 * occasion as f64;
            records.push((start, Some(100.0)));
            if occasion < 3 {
                records.extend((1..=4).map(|i| (start + 2.0 * i as f64, None)));
            }
        }
        let subject = subject_from(&records, 1.0);
        let mut ode_subject = subject.clone();
        for event in &mut ode_subject.events {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value *= 20.0;
            }
        }
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let choice = policy(true, Some(0.01), block_with(1.0));
        let a = composed(&analytical, &subject, &schedule, &choice);
        let o = composed(&ode, &ode_subject, &schedule, &choice);
        assert_eq!(a.carrier, ComposedCarrier::BlockElimination);
        assert_eq!(o.carrier, ComposedCarrier::BlockElimination);
        assert_eq!(a.marginalized_groups, o.marginalized_groups);
        assert_eq!(a.shrunk_coordinates, o.shrunk_coordinates);
        for (x, y) in a.mode.iter().zip(&o.mode) {
            assert!(
                (x - y).abs() < 1e-4,
                "analytical={:?} ode={:?}",
                a.mode,
                o.mode
            );
        }
        let shifted = o.laplace_nll - 12.0 * 20.0_f64.ln();
        assert!((a.laplace_nll - shifted).abs() < 1e-3);
        let normalized = |result: &ComposedLatentTreatmentResult| {
            result
                .block_attempt
                .as_ref()
                .unwrap()
                .normalized_dropped_carry_over_sensitivity
                .clone()
        };
        for (x, y) in normalized(&a).iter().zip(&normalized(&o)) {
            assert!((x - y).abs() < 1e-3 * x.abs().max(1e-3), "{x} vs {y}");
        }
        for check in [full_width(f64::INFINITY), lookahead_one(f64::INFINITY)] {
            let choice = policy(true, Some(0.01), check);
            let a = estimate_of(&composed(&analytical, &subject, &schedule, &choice));
            let o = estimate_of(&composed(&ode, &ode_subject, &schedule, &choice));
            assert!(a.estimated_nats_error.abs() > 1e-3, "{a:?}");
            assert!(
                (a.estimated_nats_error - o.estimated_nats_error).abs() < 1e-4,
                "{check:?}: analytical={a:?} ode={o:?}"
            );
        }
    }

    #[test]
    fn every_dose_oral_ka_iov_composes_close_to_joint_laplace() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let reference = joint(&plan, &subject, &schedule);
        let result = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), block_with(f64::INFINITY)),
        );
        assert_eq!(
            result.carrier,
            ComposedCarrier::BlockElimination,
            "{result:?}"
        );
        assert!(result.converged);
        assert_eq!(result.marginalized_groups, vec![7, 8, 9]);
        assert_eq!(result.sensitivity_width, 4);
        let max_normalized = result
            .block_attempt
            .as_ref()
            .unwrap()
            .max_normalized_dropped_carry_over_sensitivity();
        // Ka's effect does not wash out with the gut: the central amount left at the next dose still
        // depends on how fast the previous dose was absorbed (the carried gradient is ~1.8% of the
        // peak, the carried curvature ~5.6%). The diagnostic reports it — above a 1% tolerance —
        // yet the Laplace value moves by under a millinat here: the normalized diagnostic is a
        // conservative, design-dependent proxy, not a nats bound.
        assert!(
            (0.02..0.1).contains(&max_normalized),
            "max_normalized={max_normalized}"
        );
        let error = (result.laplace_nll - reference.laplace_nll).abs();
        assert!(error < 5e-3, "error={error}");
        // Troughs carry about a sixth of the prior precision; the rich day about ten times it.
        assert_eq!(result.shrunk_coordinates.len(), 3);
        assert!(result.relative_information[0] > 5.0);
    }

    #[test]
    fn nats_estimates_vanish_under_washout_and_track_the_actual_error_as_occasions_close() {
        let plan = clearance_plan(Kernel::Analytical);
        for spacing in [168.0, 36.0, 24.0, 12.0] {
            let subject = repeated_occasions_subject(3, spacing, 4);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let reference = joint(&plan, &subject, &schedule).laplace_nll;
            for check in [full_width(f64::INFINITY), lookahead_one(f64::INFINITY)] {
                let result = composed(&plan, &subject, &schedule, &policy(false, None, check));
                assert_eq!(result.carrier, ComposedCarrier::BlockElimination);
                let actual = block_error(&result, reference);
                let estimate = estimate_of(&result);
                assert_eq!(estimate.damping, 0.0);
                if spacing == 168.0 {
                    assert!(actual.abs() < 1e-9, "actual={actual}");
                    assert!(estimate.estimated_nats_error.abs() < 1e-9, "{estimate:?}");
                    continue;
                }
                // Within 10% of the actual error, from 0.002 nats (36h) to 0.16 (12h).
                assert!(
                    (estimate.estimated_nats_error - actual).abs() < 0.1 * actual.abs(),
                    "spacing={spacing} {check:?}: actual={actual} {estimate:?}"
                );
                // Neither term alone would do: at 24h the decrement is ~0.5% of the error, and at
                // 12h the logdet term alone misses ~30% of it.
                assert!(
                    (estimate.newton_decrement_nats - actual).abs() > 0.5 * actual.abs()
                        || spacing != 24.0,
                    "{estimate:?}"
                );
                assert!(
                    (estimate.logdet_nats - actual).abs() > 0.25 * actual.abs() || spacing != 12.0,
                    "{estimate:?}"
                );
            }
        }
    }

    #[test]
    fn with_two_segments_the_lookahead_estimate_is_the_full_width_estimate() {
        let plan = clearance_plan(Kernel::Analytical);
        for subject in [
            off_profile_carry_over_subject(),
            carry_over_subject(24.0, 4),
        ] {
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let full = estimate_of(&composed(
                &plan,
                &subject,
                &schedule,
                &policy(false, None, full_width(f64::INFINITY)),
            ));
            let lookahead = estimate_of(&composed(
                &plan,
                &subject,
                &schedule,
                &policy(false, None, lookahead_one(f64::INFINITY)),
            ));
            assert_eq!(full.lookahead, 1);
            assert!(
                relative_error(lookahead.estimated_nats_error, full.estimated_nats_error) < 1e-10,
                "full={full:?} lookahead={lookahead:?}"
            );
            assert!(full.estimated_nats_error.abs() > 1e-3, "{full:?}");
        }
    }

    #[test]
    fn a_nats_check_keeps_the_every_dose_ka_block_result_that_the_normalized_check_rejects() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let reference = joint(&plan, &subject, &schedule).laplace_nll;
        let normalized = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), block_with(0.01)),
        );
        assert!(matches!(
            normalized.fallback,
            Some(FallbackReason::DroppedSensitivityAboveTolerance { .. })
        ));
        for check in [full_width(0.01), lookahead_one(0.01)] {
            let result = composed(&plan, &subject, &schedule, &policy(true, Some(0.01), check));
            assert_eq!(
                result.carrier,
                ComposedCarrier::BlockElimination,
                "{check:?}"
            );
            assert!(result.fallback.is_none());
            let actual = result.laplace_nll - reference;
            let estimate = estimate_of(&result);
            // The block value sits slightly *below* joint here; the estimate has the same sign
            // and size.
            assert!(
                actual < 0.0 && estimate.estimated_nats_error < 0.0,
                "{actual} {estimate:?}"
            );
            assert!(
                (estimate.estimated_nats_error - actual).abs() < 3e-4,
                "{check:?}: actual={actual} {estimate:?}"
            );
        }
        // The lookahead check discards carry-over two doses back, and reports how much.
        let lookahead = estimate_of(&composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), lookahead_one(0.01)),
        ));
        assert!(lookahead.tail_normalized_dropped_carry_over_sensitivity > 0.0);
        assert_eq!(
            estimate_of(&composed(
                &plan,
                &subject,
                &schedule,
                &policy(true, Some(0.01), full_width(0.01))
            ))
            .tail_normalized_dropped_carry_over_sensitivity,
            0.0
        );
    }

    #[test]
    fn a_nats_check_rejects_the_off_profile_carry_over_design_and_targets_the_screened_joint() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = off_profile_carry_over_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let screened_joint = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), CarryOverTreatment::Joint),
        );
        let unscreened_joint = joint(&plan, &subject, &schedule);
        for check in [full_width(0.01), lookahead_one(0.01)] {
            let result = composed(&plan, &subject, &schedule, &policy(true, Some(0.01), check));
            let estimate = estimate_of(&result);
            assert!(matches!(
                result.fallback,
                Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error })
                    if estimated_nats_error > 0.01
            ));
            assert_eq!(result.carrier, ComposedCarrier::Joint);
            assert_eq!(result.laplace_nll, screened_joint.laplace_nll);
            // The estimate is of the gap to what the fallback would return (screened joint, which
            // pins the carry-over-only group too), not to unscreened joint.
            let to_screened = block_error(&result, screened_joint.laplace_nll);
            let to_unscreened = block_error(&result, unscreened_joint.laplace_nll);
            assert!((to_unscreened - to_screened).abs() > 5e-3);
            assert!(
                (estimate.estimated_nats_error - to_screened).abs() < 1e-3,
                "estimate={estimate:?} to_screened={to_screened} to_unscreened={to_unscreened}"
            );
        }
    }

    #[test]
    fn an_estimate_needing_damping_is_never_trusted() {
        let estimate = |damping: f64, error: f64| CarryOverErrorEstimate {
            lookahead: 1,
            newton_decrement_nats: error,
            logdet_nats: 0.0,
            estimated_nats_error: error,
            free_dimension: 3,
            damping,
            tail_normalized_dropped_carry_over_sensitivity: 0.0,
        };
        assert_eq!(estimate_rejection(&estimate(0.0, 1e-4), 1e-3), None);
        assert_eq!(
            estimate_rejection(&estimate(1e-6, 1e-12), f64::INFINITY),
            Some(FallbackReason::CheckCurvatureIndefinite { damping: 1e-6 })
        );
        assert_eq!(
            estimate_rejection(&estimate(0.0, -2e-3), 1e-3),
            Some(FallbackReason::EstimatedErrorAboveTolerance {
                estimated_nats_error: -2e-3
            })
        );
        assert!(matches!(
            estimate_rejection(&estimate(0.0, f64::NAN), f64::INFINITY),
            Some(FallbackReason::EstimatedErrorAboveTolerance { .. })
        ));
    }
}
