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
//! 2. **Screening.** A kappa coordinate is pinned to its conditional prior mean when the
//!    [`ScreeningRule`] says the data cannot pay for searching it — on relative information, or on
//!    the estimated nats that pinning costs. With the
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
//! **Decision Gate 1 chose the production defaults** ([`ComposedLatentTreatmentPolicy::production`]).
//! Every field is still explicit at every call site; the constructor names one policy, it does not
//! impose it. The evidence for each choice is in `validation/iov/README.md` §7 and the derivations
//! in `validation/iov/STRATEGIES.md`.
//!
//! **Period-level random effects (issue #81 Stage 2a phase 5d).** A period group nested inside an
//! occasion group can be screened exactly like a kappa coordinate can (`screen`'s combined,
//! `subject_budget`-shared candidate pool covers both tiers at once — screening them
//! independently would double a subject's budget), and structural marginalization trims a
//! trailing occasion group's own nested periods along with it (the period schedule is rebuilt
//! from the trimmed subject, since global period-group numbering shifts when trailing groups are
//! cut away).
//!
//! **Period carry-over (issue #81 Stage 2a phase 7).** Every occasion switch still resets the
//! period window to a single fresh block (a period never spans two occasions), but a period-only
//! switch now genuinely windows and reports its own drop, the period-tier analogue of an
//! occasion's own `dropped_carry_over_sensitivity`/`CarryOverTracker::drop_at_switch` mechanism
//! (see `crate::ode::DerivativeScope::Truncated`'s doc and
//! `CarryOverTracker::drop_period_at_switch`/`merge_period_reset`). `CarryOverCheck`'s two
//! variants widen the period window to the same depth as their own kappa `lookahead` (`period_
//! lookahead = 1` for `LookaheadOneStep`, covering every period group of the subject's largest
//! single occasion for `FullWidthOneStep` — see `covering_period_lookahead`), so a subject with
//! real, uncaptured period-to-period carry-over is no longer invisible to either check: before
//! this phase, a period-only switch contributed *no* entry at all to `dropped_carry_over_
//! sensitivity`, the exact failure mode occasion washout's own diagnostic exists to catch, with no
//! period-tier analogue. Production `block_elimination` itself stays at `period_lookahead = 0`
//! (bit-for-bit unchanged cost) — only the recheck passes above widen it.
use mantra_types::math;

use crate::objective_decomposition::SubjectObjectiveDecomposition;
use mantra_data::SubjectEvents;
use mantra_model::{cholesky_with_damping_floor, ExecutableModelPlan};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::block_elimination::{
    direction_sensitivity_width, periods_nested_in_group,
    search_subject_occasion_aware_block_elimination, segment_groups_increase, truncated_carrier,
    truncated_gradient_jacobian_observation_carrier, truncated_observation_carrier,
    washout_truncated_carrier, washout_truncated_observation_carrier, BlockSearchDirection,
    BlockSearchWithoutLaplaceTerm,
};
use crate::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_detailed_and_period, laplace_nll_from,
    occasion_aware_observation_gradient_hessian_and_period, occasion_prior_whitening,
    subject_occasion_aware_screening_inputs_with_period, KappaCoordinateProvenance,
    LineSearchMerit, SearchTermination, TrustRegion,
};
use crate::occasions::{
    build_subject_period_schedule, find_marginalizable_boundary, truncate_for_marginalization,
    SubjectOccasionSchedule, SubjectPeriodSchedule,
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
    /// Which kappa coordinates are pinned to their conditional prior mean instead of searched.
    pub screening: ScreeningRule,
    pub carry_over: CarryOverTreatment,
}

/// Decision Gate 1's per-coordinate screening allowance, in nats (issue #52).
pub const PRODUCTION_SCREENING_NATS: f64 = 1e-3;
/// Decision Gate 1's carry-over allowance per occasion switch, in nats.
pub const PRODUCTION_PER_SWITCH_NATS: f64 = 1e-4;
/// Decision Gate 1's floor under that allowance, for subjects with few switches.
pub const PRODUCTION_TOLERANCE_FLOOR_NATS: f64 = 1e-2;
/// Decision Gate 1's limit on a kept block mode's distance from the prior mean, in prior standard
/// deviations.
pub const PRODUCTION_MODE_GUARD: f64 = 3.0;

impl ComposedLatentTreatmentPolicy {
    /// The policy Decision Gate 1 chose (issue #52 Stage 2), with the evidence for each part in
    /// `validation/iov/README.md` §7:
    ///
    /// - **Structural trimming on.** Exact, and never worse than not trimming.
    /// - **Screening on estimated nats.** The relative rule pins every coordinate as `π → 0`
    ///   whatever the data say; on a 16-dose design at `π = 0.01` that put the composed objective
    ///   3.58 nats above `joint_laplace`, and *above* the eta-only objective the exact value sits
    ///   2.84 below. The nats rule holds the same design to 0.003, and matches the relative rule
    ///   exactly at `π ≥ 0.03`, so it costs nothing where the old rule was already right.
    /// - **A per-switch carry-over tolerance.** An absolute one does not scale with `K`: on the
    ///   #16 cohort's richest subject at K = 181 it rejected the block result and cost 2.4 s
    ///   against `joint_laplace`'s 1.8 s. The per-switch allowance keeps it, in 32 ms, 0.014 nats
    ///   from joint — 8e-5 nats per switch.
    /// - **The lookahead-1 Jacobian direction.** It converges on 298 of 300 cohort subjects where
    ///   the arrow direction stalls on 35–50 from the zero start, at ~1.2× its time.
    /// - **A mode guard of 3 prior standard deviations.** At `π = 0.8` on 60 subjects a far root
    ///   4.17 standard deviations out survived every nats tolerance, because both checks estimate
    ///   the error local to whichever root was reached: +27.6 nats on the population objective. A
    ///   limit of 6 misses it and 4 leaves +7.8; 3 leaves +0.20, for two more fallbacks out of 60.
    ///   The guard never drops a subject — it sends it to the exact carrier — so a tight limit
    ///   costs time, not correctness.
    ///
    /// A population-level budget is the remaining guard and lives on the population evaluator, not
    /// here: see `crate::occasion_population::PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS`.
    pub fn production() -> Self {
        Self {
            structural_marginalization: true,
            screening: ScreeningRule::EstimatedNats {
                nats_threshold: PRODUCTION_SCREENING_NATS,
                subject_budget: None,
            },
            carry_over: CarryOverTreatment::BlockElimination {
                check: CarryOverCheck::LookaheadOneStep {
                    tolerance: CarryOverTolerance::PerSwitch {
                        per_switch_nats: PRODUCTION_PER_SWITCH_NATS,
                        floor_nats: PRODUCTION_TOLERANCE_FLOOR_NATS,
                    },
                },
                direction: BlockSearchDirection::LookaheadJacobian,
                mode_guard: Some(PRODUCTION_MODE_GUARD),
            },
        }
    }
}

/// Which kappa coordinates the composed treatment pins to their conditional prior mean (issue #52
/// Stage 2). Eta is never screened.
///
/// Both rules read the same per-coordinate estimate of what pinning costs. At the screening point,
/// with `I_ll` the data-only Fisher information, `(Π⁻¹)_ll` the prior precision, `H_ll = I_ll +
/// (Π⁻¹)_ll` and `g_l` the gradient, the second-order gain from *freeing* coordinate `l` rather
/// than pinning it is
///
/// `gain_l ≈ ½ g_l² / H_ll + ½ log(H_ll / (Π⁻¹)_ll) = ½ g_l² / H_ll + ½ log(1 + relative_l)`.
///
/// The second term is a function of the relative information alone, so
/// [`ScreeningRule::RelativeInformation`] is exactly the `logdet` half of this estimate, and
/// [`ScreeningRule::EstimatedNats`] is the whole of it. See `validation/iov/STRATEGIES.md`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScreeningRule {
    /// Search every kappa coordinate.
    None,
    /// Pin when `I_ll / (Π⁻¹)_ll < threshold`.
    ///
    /// Scale-free in the data but **not in π**: `(Π⁻¹)_ll` is `1/π²` for a scalar block, so as
    /// `π → 0` every coordinate is pinned whatever the data say, and the composed objective stops
    /// approaching the eta-only objective from below (`validation/iov/README.md` §6, π → 0). Kept
    /// because every §2–§6 number was measured under it.
    RelativeInformation { threshold: f64 },
    /// Pin when `gain_l < nats_threshold`, so the decision is on the likelihood scale the
    /// [`CarryOverCheck`] already uses. `subject_budget` additionally caps the subject's *total*
    /// estimated pinning cost: the cheapest coordinates are pinned while the running sum stays
    /// within it, so the cost a subject can accumulate is bounded however many occasions it has.
    EstimatedNats {
        nats_threshold: f64,
        subject_budget: Option<f64>,
    },
}

impl ScreeningRule {
    /// The rule's own non-negative parameters, for validation.
    fn parameters(self) -> Vec<(&'static str, f64)> {
        match self {
            ScreeningRule::None => Vec::new(),
            ScreeningRule::RelativeInformation { threshold } => {
                vec![("screening relative information threshold", threshold)]
            }
            ScreeningRule::EstimatedNats {
                nats_threshold,
                subject_budget,
            } => {
                let mut parameters = vec![("screening nats threshold", nats_threshold)];
                if let Some(budget) = subject_budget {
                    parameters.push(("screening subject nats budget", budget));
                }
                parameters
            }
        }
    }

    fn screens_nothing(self) -> bool {
        matches!(self, ScreeningRule::None)
    }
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
        /// Reject a converged block result whose mode sits further than this many prior standard
        /// deviations from the prior mean, in any occasion group. `None` never rejects on distance.
        ///
        /// The estimating equation has more than one root on sparse data at large `π`, and both
        /// nats checks estimate the error *local to whichever root was reached* — at a far root
        /// they can report 0.60 nats against an actual 64 (`validation/iov/README.md` §6). The
        /// prior trust region bounds each block *step*; this bounds the mode the search settles on,
        /// which is what the checks cannot judge for themselves.
        mode_guard: Option<f64>,
    },
}

/// How a converged `block_elimination` result is judged before it is kept (issue #52 Stage 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarryOverCheck {
    /// The largest normalized dropped carry-over sensitivity must not exceed `tolerance`. A state
    /// sensitivity, not calibrated to nats (`validation/iov/README.md` §5).
    NormalizedSensitivity { tolerance: f64 },
    /// `|estimated nats error| <= tolerance`, estimated from the full-width carrier at the
    /// block mode: exact derivatives, at about one `joint_laplace` iteration's cost.
    FullWidthOneStep { tolerance: CarryOverTolerance },
    /// The same estimate from a lookahead-1 truncated carrier (dual width `q + 2r`, cost still
    /// independent of `K`): it sees carry-over into the next occasion segment only.
    LookaheadOneStep { tolerance: CarryOverTolerance },
}

/// How much estimated carry-over error one subject's block result may carry (issue #52 Stage 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarryOverTolerance {
    /// The same number of nats for every subject.
    ///
    /// It does not scale with `K`: the block truncation's error accumulates over a subject's
    /// informative switches, so on the K = 181 cohort an absolute 0.01 nats sends about half of
    /// the richly sampled subjects — the ones the full-width path costs most on — to the fallback
    /// (`validation/iov/README.md` §5).
    Absolute { nats: f64 },
    /// `max(floor_nats, per_switch_nats · switches)`: an error budget per occasion switch.
    ///
    /// The truncation drops carry-over at every switch and the resulting error accumulates over
    /// them, so a subject's block error grows with how many switches it has. This allowance grows
    /// the same way, instead of rejecting exactly the richly sampled subjects the full-width
    /// fallback costs most on.
    ///
    /// **Negative result:** scaling instead by the subject's own `laplace_nll` — what it
    /// contributes to the population objective — does not work. That value is near zero and
    /// unrelated to how much the subject's data say: on the #16 cohort at K = 181 the richest
    /// subject contributes −0.58 nats and the sparsest 2.85, so the floor would decide every case.
    PerSwitch {
        per_switch_nats: f64,
        floor_nats: f64,
    },
}

impl CarryOverTolerance {
    /// The tolerance in nats for a block result that truncated `switches` occasion switches.
    fn resolve(self, switches: usize) -> f64 {
        match self {
            CarryOverTolerance::Absolute { nats } => nats,
            CarryOverTolerance::PerSwitch {
                per_switch_nats,
                floor_nats,
            } => floor_nats.max(per_switch_nats * switches as f64),
        }
    }

    fn parameters(self) -> Vec<(&'static str, f64)> {
        match self {
            CarryOverTolerance::Absolute { nats } => vec![("carry-over check tolerance", nats)],
            CarryOverTolerance::PerSwitch {
                per_switch_nats,
                floor_nats,
            } => vec![
                ("carry-over check per-switch tolerance", per_switch_nats),
                ("carry-over check tolerance floor", floor_nats),
            ],
        }
    }
}

impl CarryOverCheck {
    /// The check's tolerance in its own units, for a block result over `switches` occasion switches.
    fn resolve_tolerance(self, switches: usize) -> f64 {
        match self {
            CarryOverCheck::NormalizedSensitivity { tolerance } => tolerance,
            CarryOverCheck::FullWidthOneStep { tolerance }
            | CarryOverCheck::LookaheadOneStep { tolerance } => tolerance.resolve(switches),
        }
    }

    fn parameters(self) -> Vec<(&'static str, f64)> {
        match self {
            CarryOverCheck::NormalizedSensitivity { tolerance } => {
                vec![("dropped sensitivity tolerance", tolerance)]
            }
            CarryOverCheck::FullWidthOneStep { tolerance }
            | CarryOverCheck::LookaheadOneStep { tolerance } => tolerance.parameters(),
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CarryOverErrorEstimate {
    /// Lookahead depth of the check carrier; covering every occasion segment for the full-width
    /// check, 1 for the lookahead check.
    pub lookahead: usize,
    /// Period-lookahead depth of the check carrier (issue #81 Stage 2a phase 7), the period-tier
    /// analogue of `lookahead` one tier deeper: covering every period group of the subject's
    /// largest single occasion for the full-width check, 1 for the lookahead check. `0` for a
    /// model with no period block.
    pub period_lookahead: usize,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComposedCarrier {
    Joint,
    BlockElimination,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum FallbackReason {
    DroppedSensitivityAboveTolerance {
        max_normalized: f64,
    },
    EstimatedErrorAboveTolerance {
        estimated_nats_error: f64,
        /// The tolerance actually applied, after [`CarryOverTolerance`] resolved it.
        tolerance: f64,
    },
    CheckCurvatureIndefinite {
        damping: f64,
    },
    /// The block mode settled too far from the prior mean for either nats check to be believed.
    BlockModeOutsidePriorRange {
        group: usize,
        prior_standard_deviations: f64,
    },
    CheckFailed {
        error: String,
    },
    BlockNotConverged {
        termination: SearchTermination,
    },
    BlockFailed {
        error: String,
    },
}

/// The `block_elimination` stage of a composed evaluation, reported whether or not it was used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockAttempt {
    /// `None` when the attempt failed with an error, or ended where its truncated Hessian has
    /// no Cholesky factor and so has no Laplace value (issue #276; `error` then says so, and
    /// the search's own outcome is still below).
    pub laplace_nll: Option<f64>,
    pub converged: bool,
    /// `None` when the attempt failed with an error.
    pub termination: Option<SearchTermination>,
    pub iterations: usize,
    pub dropped_carry_over_sensitivity: Vec<f64>,
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
    /// The largest `sqrt(κ_gᵀ Π⁻¹ κ_g)` over the block mode's occasion groups: how far the search
    /// settled from the prior mean, in prior standard deviations. Reported whether or not the
    /// policy gates on it; `NaN` when the attempt failed before reaching a mode.
    pub max_group_prior_distance: f64,
    /// The group attaining `max_group_prior_distance`.
    pub max_group_prior_distance_group: usize,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComposedLatentTreatmentResult {
    /// `laplace_nll` decomposed (issue #225). Reported on the occasion subject evaluation that
    /// carries this result, not here.
    #[serde(skip)]
    #[schemars(skip)]
    pub objective_decomposition: Option<Box<SubjectObjectiveDecomposition>>,
    /// Full width `[eta; kappa_group_0; ...; kappa_group_{K-1}]` of the untrimmed subject:
    /// marginalized groups at 0, shrunk coordinates at their conditional prior mean.
    pub mode: Vec<f64>,
    /// Diagonal of the posterior covariance at `mode`, full width, same order as `mode` (issue
    /// #52 Stage 3). `NaN` for a marginalized group's coordinates — it was never part of any
    /// evaluated problem, so no posterior variance is fabricated for it (see
    /// `kappa_coordinate_provenance` for why); a pinned coordinate instead reports its conditional
    /// prior variance, not a value read off a Hessian that was never evaluated at a stationary
    /// point in that direction.
    pub posterior_variance: Vec<f64>,
    /// Every coordinate's provenance, full width (issue #52 Stage 3): every Stage 3
    /// shrinkage/EBE candidate must consult this before touching `mode` or `posterior_variance`
    /// for a coordinate, since a pinned or marginalized one is not an independent draw about `π`.
    pub kappa_coordinate_provenance: Vec<KappaCoordinateProvenance>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    /// The `logdet(H)` inside `laplace_nll` (`laplace_nll = conditional_nll + 0.5*logdet -
    /// 0.5*n*ln 2π`, with `n` the full latent dimension): the carrier's own — the arrow form of the
    /// truncated Hessian for block elimination, full-width under shrinkage, and of the reduced
    /// problem under structural marginalization. `None` only in results written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_log_determinant: Option<f64>,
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
    /// The estimated nats each kappa coordinate of the trimmed problem costs if pinned
    /// ([`ScreeningRule`]), from the same pass and in the same order as `relative_information`.
    /// Reported under every rule, so one run scores both; empty when nothing was screened.
    pub estimated_screening_cost_nats: Vec<f64>,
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
    /// Full width (of the trimmed problem), same order as `mode` (issue #52 Stage 3).
    posterior_variance: Vec<f64>,
    kappa_coordinate_provenance: Vec<KappaCoordinateProvenance>,
    conditional_nll: f64,
    laplace_nll: f64,
    hessian_log_determinant: f64,
    shrunk: Vec<usize>,
    relative_information: Vec<f64>,
    estimated_screening_cost_nats: Vec<f64>,
    searched_dimension: usize,
    iterations: usize,
    converged: bool,
    termination: SearchTermination,
    reduced_gradient_norm: f64,
    full_gradient_norm: f64,
    dropped: Vec<f64>,
    normalized_dropped: Vec<f64>,
    objective_decomposition: Option<Box<SubjectObjectiveDecomposition>>,
}

/// Runs the composed treatment for one subject (issue #52 Stage 2). `schedule` must come from the
/// model's own occasion rule.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_composed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    policy: &ComposedLatentTreatmentPolicy,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<ComposedLatentTreatmentResult> {
    for (name, value) in policy.screening.parameters() {
        if value.is_nan() || value < 0.0 {
            return Err(MantraError::Validation(format!(
                "{name} must be a non-negative number, got {value}"
            )));
        }
    }
    if let CarryOverTreatment::BlockElimination { check, .. } = policy.carry_over {
        for (name, value) in check.parameters() {
            if value.is_nan() || value < 0.0 {
                return Err(MantraError::Validation(format!(
                    "{name} must be a non-negative number, got {value}"
                )));
            }
        }
    }
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let full_kappa_groups = schedule.group_count();
    let full_period_groups = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let full_latent_dimension = q + r * full_kappa_groups + s * full_period_groups;

    let mut marginalized_groups = Vec::new();
    let mut structural_marginalization_skipped = None;
    let mut trimmed = None;
    if policy.structural_marginalization {
        match (
            find_marginalizable_boundary(schedule),
            &model.occasion_block,
        ) {
            (Ok(Some(boundary)), Some(block)) => {
                let (truncated_subject, truncated_schedule) = truncate_for_marginalization(
                    subject,
                    block.observed_rule("the composed occasion treatment")?,
                    &boundary,
                )?;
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
    let full_subject = subject;
    let (subject, schedule) = match &trimmed {
        Some((subject, schedule)) => (subject, schedule),
        None => (subject, schedule),
    };
    // A marginalized trailing occasion group's own nested periods are marginalized along with it
    // (issue #81 Stage 2a phase 5d): trimming a group with zero informative records leaves zero
    // informative records in every period nested inside it too, so this stays exactly zero-cost.
    // The period schedule is rebuilt from the trimmed subject/schedule rather than reused, since
    // its global group numbering shifts when trailing groups are cut away.
    let rebuilt_period_schedule = match &model.period_block {
        Some(period_block) if trimmed.is_some() => Some(build_subject_period_schedule(
            schedule,
            &period_block.rule,
            subject,
        )?),
        _ => None,
    };
    let period_schedule = match &rebuilt_period_schedule {
        Some(rebuilt) => Some(rebuilt),
        None => period_schedule,
    };
    let reduced_period_groups = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let reduced_latent_dimension = q + r * schedule.group_count() + s * reduced_period_groups;
    let prior_precision = kappa_prior_precision_diagonal(model)?;
    let period_prior_precision = period_prior_precision_diagonal(model)?;

    let mut fallback = None;
    let mut block_attempt = None;
    let mut chosen = None;
    if let CarryOverTreatment::BlockElimination {
        check,
        direction,
        mode_guard,
    } = policy.carry_over
    {
        match block_path(
            model,
            subject,
            schedule,
            period_schedule,
            direction,
            policy.screening,
            &prior_precision,
            &period_prior_precision,
            tolerance,
            max_iterations,
            generic_ode_solver,
        ) {
            // A search with no Laplace term is not a block result. It falls back for the
            // reason the search gives: that it did not converge, or, where it did, that the
            // truncated Hessian at its root has no factor.
            Ok(Err(stopped)) => {
                let (distance, distance_group) = max_group_prior_distance(
                    model,
                    schedule.group_count(),
                    reduced_period_groups,
                    &stopped.mode,
                )?;
                let error = stopped.error().to_string();
                fallback = Some(if stopped.converged {
                    FallbackReason::BlockFailed {
                        error: error.clone(),
                    }
                } else {
                    FallbackReason::BlockNotConverged {
                        termination: stopped.termination,
                    }
                });
                block_attempt = Some(BlockAttempt {
                    laplace_nll: None,
                    converged: stopped.converged,
                    termination: Some(stopped.termination),
                    iterations: stopped.iterations,
                    dropped_carry_over_sensitivity: stopped.dropped_carry_over_sensitivity,
                    normalized_dropped_carry_over_sensitivity: stopped
                        .normalized_dropped_carry_over_sensitivity,
                    max_group_prior_distance: distance,
                    max_group_prior_distance_group: distance_group,
                    carry_over_estimate: None,
                    error: Some(error),
                });
            }
            Ok(Ok(outcome)) => {
                let (distance, distance_group) = max_group_prior_distance(
                    model,
                    schedule.group_count(),
                    reduced_period_groups,
                    &outcome.mode,
                )?;
                let mut attempt = BlockAttempt {
                    laplace_nll: Some(outcome.laplace_nll),
                    converged: outcome.converged,
                    termination: Some(outcome.termination),
                    iterations: outcome.iterations,
                    dropped_carry_over_sensitivity: outcome.dropped.clone(),
                    normalized_dropped_carry_over_sensitivity: outcome.normalized_dropped.clone(),
                    max_group_prior_distance: distance,
                    max_group_prior_distance_group: distance_group,
                    carry_over_estimate: None,
                    error: None,
                };
                let max_normalized = attempt.max_normalized_dropped_carry_over_sensitivity();
                // Issue #81 Stage 2a phase 7: the recheck's period-window depth pairs with its own
                // kappa depth — full-width covers every period group of a subject's largest single
                // occasion, exactly as it covers every occasion segment; lookahead-1 sees one
                // period group of carry-over, symmetric with occasion.
                let estimate_depth = match check {
                    CarryOverCheck::NormalizedSensitivity { .. } => None,
                    CarryOverCheck::FullWidthOneStep { .. } => Some((
                        covering_lookahead(schedule),
                        covering_period_lookahead(schedule, period_schedule),
                    )),
                    CarryOverCheck::LookaheadOneStep { .. } => Some((1, 1)),
                };
                // One entry per occasion switch the truncation dropped carry-over at.
                let tolerance = check.resolve_tolerance(outcome.dropped.len());
                let outside = mode_guard.is_some_and(|limit| distance.is_nan() || distance > limit);
                if !outcome.converged {
                    fallback = Some(FallbackReason::BlockNotConverged {
                        termination: outcome.termination,
                    });
                } else if outside {
                    // Before the estimate, not after: at a far root the estimate is local to that
                    // root, so it is the thing the guard exists to distrust — and it costs a pass.
                    fallback = Some(FallbackReason::BlockModeOutsidePriorRange {
                        group: distance_group,
                        prior_standard_deviations: distance,
                    });
                } else if let Some((lookahead, period_lookahead)) = estimate_depth {
                    match estimate_carry_over_error(
                        model,
                        subject,
                        schedule,
                        period_schedule,
                        &outcome,
                        policy.screening,
                        &prior_precision,
                        &period_prior_precision,
                        lookahead,
                        period_lookahead,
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
                    max_group_prior_distance: f64::NAN,
                    max_group_prior_distance_group: 0,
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
                period_schedule,
                policy.screening,
                &prior_precision,
                &period_prior_precision,
                tolerance,
                max_iterations,
                generic_ode_solver,
            )?,
        ),
    };

    // A marginalized group's coordinates were never part of any evaluated problem (issue #52
    // Stage 3): pad them in with `fill`, but never fabricate a real value for them (`mode`'s own
    // `0.0` is the forced value under the reduction, not a fit; posterior variance gets `NaN`,
    // matching this module's own `max_group_prior_distance: f64::NAN` convention for "not
    // applicable" — never `0.0`, which would misread as "measured and certain", and never the
    // marginal prior variance, which would misread as "estimated").
    //
    // A flat trailing-zero resize is *not* enough once a period tier exists (issue #81 Stage 2a
    // phase 5d): a marginalized *occasion* group is trailing only within the kappa tier, not
    // within the subject's whole latent vector — the period tier still follows it. Each tier's
    // own trailing gap is padded separately (`pad_by_tier`, below), then the tiers are
    // concatenated in the model's own storage order `[eta; kappa; period]`.
    let mode = pad_by_tier(
        outcome.mode,
        q,
        r,
        schedule.group_count(),
        full_kappa_groups,
        s,
        full_period_groups,
        0.0,
    );
    let posterior_variance = pad_by_tier(
        outcome.posterior_variance,
        q,
        r,
        schedule.group_count(),
        full_kappa_groups,
        s,
        full_period_groups,
        f64::NAN,
    );
    let kappa_coordinate_provenance = pad_by_tier(
        outcome.kappa_coordinate_provenance,
        q,
        r,
        schedule.group_count(),
        full_kappa_groups,
        s,
        full_period_groups,
        KappaCoordinateProvenance::Marginalized,
    );
    // The records are the full subject's: a trimmed group carries none that are scored.
    let objective_decomposition = match outcome.objective_decomposition {
        Some(d) if trimmed.is_some() => Some(Box::new((*d).recounted(model, full_subject)?)),
        other => other,
    };
    Ok(ComposedLatentTreatmentResult {
        objective_decomposition,
        mode,
        posterior_variance,
        kappa_coordinate_provenance,
        conditional_nll: outcome.conditional_nll,
        laplace_nll: outcome.laplace_nll,
        hessian_log_determinant: Some(outcome.hessian_log_determinant),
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
        estimated_screening_cost_nats: outcome.estimated_screening_cost_nats,
        full_latent_dimension,
        reduced_latent_dimension,
        searched_latent_dimension: outcome.searched_dimension,
        sensitivity_width: match carrier {
            ComposedCarrier::Joint => reduced_latent_dimension,
            ComposedCarrier::BlockElimination => match policy.carry_over {
                CarryOverTreatment::BlockElimination { direction, .. } => {
                    direction_sensitivity_width(direction, q, r, s)
                }
                CarryOverTreatment::Joint => q + r + s,
            },
        },
        iterations: outcome.iterations,
        converged: outcome.converged,
        reduced_gradient_norm: outcome.reduced_gradient_norm,
        full_gradient_norm: outcome.full_gradient_norm,
    })
}

/// Pads a reduced-space (post-marginalization) per-coordinate vector back to full width, tier by
/// tier (issue #81 Stage 2a phase 5d): `reduced` is `[eta (width q); kappa (width r ·
/// reduced_kappa_groups); period (width period_dim · reduced_period_groups)]`, and each tier's
/// own trailing gap — `full_kappa_groups - reduced_kappa_groups` kappa groups, likewise for
/// period — is filled with `fill` before the tiers are concatenated. A flat trailing resize of
/// the whole vector is wrong once a period tier exists: a marginalized occasion group is
/// trailing only within the kappa tier, not within the subject's whole latent vector, since the
/// period tier still follows kappa in true global storage.
#[allow(clippy::too_many_arguments)]
fn pad_by_tier<T: Clone>(
    reduced: Vec<T>,
    q: usize,
    r: usize,
    reduced_kappa_groups: usize,
    full_kappa_groups: usize,
    period_dim: usize,
    full_period_groups: usize,
    fill: T,
) -> Vec<T> {
    let mut reduced = reduced;
    let period_part = reduced.split_off(q + r * reduced_kappa_groups);
    let mut kappa_part = reduced.split_off(q);
    kappa_part.resize(r * full_kappa_groups, fill.clone());
    let mut period_part = period_part;
    period_part.resize(period_dim * full_period_groups, fill);
    let mut full = reduced;
    full.extend(kappa_part);
    full.extend(period_part);
    full
}

/// A lookahead depth that keeps every occasion segment of `schedule` live, so the truncated pass is
/// the full one (a subject has at most one segment per occasion).
fn covering_lookahead(schedule: &SubjectOccasionSchedule) -> usize {
    schedule.occasions.len().saturating_sub(1)
}

/// A period-lookahead depth that keeps every period group of any single occasion group live at
/// once (issue #81 Stage 2a phase 7) — the period-tier analogue of [`covering_lookahead`], one
/// tier deeper. A period window never straddles an occasion boundary (`DerivativeScope::
/// Truncated`'s own doc), so covering the *largest* single occasion's own period-group count is
/// enough to make the period tail exact for every occasion, not just the largest one: a smaller
/// occasion's period window still only ever holds real (non-`None`) entries up to its own count.
fn covering_period_lookahead(
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
) -> usize {
    periods_nested_in_group(schedule, period_schedule, schedule.group_count())
        .iter()
        .map(|periods| periods.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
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
            tolerance,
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
    period_schedule: Option<&SubjectPeriodSchedule>,
    block: &PathOutcome,
    rule: ScreeningRule,
    prior_precision: &[f64],
    period_prior_precision: &[f64],
    lookahead: usize,
    period_lookahead: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<CarryOverErrorEstimate> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let n = block.mode.len();
    let (carrier, diagnostics) = truncated_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        &block.mode,
        generic_ode_solver,
        lookahead,
        period_lookahead,
    )?;
    // The block's own logdet, recovered from its Laplace value: `L = f + ½logdet − ½n·ln 2π`.
    let block_logdet = 2.0 * (block.laplace_nll - block.conditional_nll)
        + n as f64 * math::ln(2.0 * std::f64::consts::PI);
    // A coordinate stays pinned only if both the block carrier and the check carrier screen it;
    // the check sees information the truncation hid (a carry-over-only group's), so it can free
    // coordinates, and then the decrement measures what pinning them costs.
    let pinned: Vec<usize> = if rule.screens_nothing() {
        Vec::new()
    } else {
        let check_screened = screen(
            q,
            r * schedule.group_count(),
            prior_precision,
            period_prior_precision,
            &diagnostics.data_information_diagonal,
            &carrier.gradient,
            rule,
        )
        .shrunk;
        block
            .shrunk
            .iter()
            .copied()
            .filter(|index| check_screened.contains(index))
            .collect()
    };
    let projection = KappaShrinkProjection::new(model, schedule, period_schedule, &pinned)?;
    // The decrement and the log-determinant are read in the basis where the prior is the identity
    // (issue #280): neither changes with the basis, and there neither goes through the prior's
    // inverse. `whitened` is the check carrier in the full prior's basis at the block mode, and
    // the free subspace is spanned there by the columns of `L⁻¹ T L_A`, which are orthonormal.
    let whitening = occasion_prior_whitening(model, schedule, period_schedule)?;
    let (observation, _) = truncated_observation_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        &block.mode,
        generic_ode_solver,
        lookahead,
        period_lookahead,
    )?;
    let whitened = whitening.conditional_carrier(&whitening.coordinates(&block.mode)?, observation);
    let free_whitening = projection.searched_whitening()?;
    let free_dimension = projection.searched_dimension();
    let free_basis: Vec<Vec<f64>> = (0..free_dimension)
        .map(|column| {
            let mut unit = vec![0.0; free_dimension];
            unit[column] = 1.0;
            whitening.coordinates(&projection.lift(&free_whitening.latent(&unit)))
        })
        .collect::<Result<_>>()?;
    let free_gradient: Vec<f64> = free_basis
        .iter()
        .map(|column| {
            column
                .iter()
                .zip(&whitened.gradient)
                .map(|(m, g)| m * g)
                .sum()
        })
        .collect();
    let hessian_columns: Vec<Vec<f64>> = free_basis
        .iter()
        .map(|column| {
            whitened
                .hessian
                .iter()
                .map(|row| row.iter().zip(column).map(|(h, m)| h * m).sum())
                .collect()
        })
        .collect();
    let free_hessian: Vec<Vec<f64>> = free_basis
        .iter()
        .map(|left| {
            hessian_columns
                .iter()
                .map(|right| left.iter().zip(right).map(|(m, hm)| m * hm).sum())
                .collect()
        })
        .collect();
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
    let full_lower = cholesky_with_damping_floor(&whitened.hessian, &mut full_damping)?;
    let logdet_nats = 0.5
        * (block_logdet - (logdet_from_cholesky(&full_lower) - whitening.prior_log_determinant()));
    Ok(CarryOverErrorEstimate {
        lookahead,
        period_lookahead,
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

/// Per occasion group of `mode`, `sqrt(κ_gᵀ Π⁻¹ κ_g)` — the group's distance from the prior mean in
/// prior standard deviations — returned as the largest such distance and the group attaining it.
/// `(0.0, 0)` without an occasion block or without groups.
/// The largest per-group prior distance over one tier's own groups, folded into `worst` — shared
/// by the occasion (kappa/Π) and, since issue #81 Stage 2a phase 5d, period (rho/Ρ) tiers. Period
/// groups are numbered `kappa_groups + period_group` in the combined `(distance, group)` result,
/// a convention documented on [`max_group_prior_distance`] itself.
fn fold_group_prior_distance(
    lower: &[Vec<f64>],
    group_count: usize,
    group_size: usize,
    group_base: usize,
    tail_offset: usize,
    mode: &[f64],
    worst: &mut (f64, usize),
) -> Result<()> {
    if group_count == 0 {
        return Ok(());
    }
    for group in 0..group_count {
        let start = tail_offset + group * group_size;
        let values = &mode[start..start + group_size];
        // `κᵀ Π⁻¹ κ = ‖L⁻¹κ‖²` with `Π = L Lᵀ`: forward substitution, no explicit inverse.
        let mut solved = vec![0.0; group_size];
        for i in 0..group_size {
            let sum: f64 = (0..i).map(|j| lower[i][j] * solved[j]).sum();
            solved[i] = (values[i] - sum) / lower[i][i];
        }
        let distance = solved.iter().map(|v| v * v).sum::<f64>().sqrt();
        // NaN never displaces a real distance, and is never hidden by one.
        if distance > worst.0 || distance.is_nan() {
            *worst = (distance, group_base + group);
        }
    }
    Ok(())
}

/// Per occasion group of `mode`, `sqrt(κ_gᵀ Π⁻¹ κ_g)` — the group's distance from the prior mean in
/// prior standard deviations — and, since issue #81 Stage 2a phase 5d, the same for every period
/// group nested in any occasion, `sqrt(ρ_hᵀ Ρ⁻¹ ρ_h)` — returned as the largest such distance over
/// *either* tier and the group attaining it. A period group's own reported index is
/// `kappa_groups + period_group` (never ambiguous with an occasion group's own `0..kappa_groups`
/// index) — a caller that needs to know which tier attained the worst distance recovers it by
/// comparing the returned group index against `kappa_groups`. `(0.0, 0)` without an occasion
/// block, without groups, or (issue #81 Stage 2a phase 5d) without a period block/period groups
/// once the occasion tier's own distance is folded in.
fn max_group_prior_distance(
    model: &ExecutableModelPlan,
    kappa_groups: usize,
    period_groups: usize,
    mode: &[f64],
) -> Result<(f64, usize)> {
    let Some(occasion_block) = &model.occasion_block else {
        return Ok((0.0, 0));
    };
    let q = model.eta_dimension();
    let r = occasion_block.pi.len();
    let mut worst = (0.0_f64, 0_usize);
    if kappa_groups > 0 {
        fold_group_prior_distance(model.pi_lower()?, kappa_groups, r, 0, q, mode, &mut worst)?;
    }
    if let Some(period_block) = &model.period_block {
        let s = period_block.rho.len();
        let period_tail_offset = q + r * kappa_groups;
        let rho_lower = if period_groups > 0 {
            model.rho_lower()?
        } else {
            &[]
        };
        fold_group_prior_distance(
            rho_lower,
            period_groups,
            s,
            kappa_groups,
            period_tail_offset,
            mode,
            &mut worst,
        )?;
    }
    Ok(worst)
}

/// `(Prior⁻¹)_ll` for each coordinate `l` of one group's own prior covariance, from its lower
/// Cholesky factor.
fn prior_precision_diagonal(lower: &[Vec<f64>]) -> Result<Vec<f64>> {
    let size = lower.len();
    (0..size)
        .map(|l| {
            let mut unit = vec![0.0; size];
            unit[l] = 1.0;
            Ok(solve_cholesky(lower, &unit)?[l])
        })
        .collect()
}

/// `(Π⁻¹)_ll` for each kappa coordinate `l`; empty without an occasion block.
fn kappa_prior_precision_diagonal(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    match &model.occasion_block {
        Some(_) => prior_precision_diagonal(model.pi_lower()?),
        None => Ok(Vec::new()),
    }
}

/// `(Ρ⁻¹)_ll` for each period coordinate `l` (issue #81 Stage 2a phase 5d); empty without a
/// period block.
fn period_prior_precision_diagonal(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    match &model.period_block {
        Some(_) => prior_precision_diagonal(model.rho_lower()?),
        None => Ok(Vec::new()),
    }
}

/// What screening decided for one (trimmed) subject: per kappa coordinate, its information
/// relative to the prior precision and the estimated nats that pinning it costs, plus the global
/// indices pinned. All three are empty under [`ScreeningRule::None`].
#[derive(Debug, Clone, Default)]
struct Screening {
    relative_information: Vec<f64>,
    estimated_cost_nats: Vec<f64>,
    shrunk: Vec<usize>,
}

/// Screens the kappa *and* (issue #81 Stage 2a phase 5d) period coordinates of a carrier
/// evaluated at one latent point, as one combined candidate pool — not two independent
/// `screen`-like passes, since `ScreeningRule::EstimatedNats`'s `subject_budget` is a *total*
/// nats budget for the subject: screening the two tiers independently would let each spend the
/// whole budget on its own, doubling it in effect.
///
/// `information_diagonal` is the data-only Fisher diagonal and `gradient` the objective's gradient
/// at that same point, both over the full latent vector; only the tail from `q` on is read, split
/// at `kappa_len = r · K` into the kappa segment (cycling through `kappa_prior_precision`, length
/// `r`) and the period segment (cycling through `period_prior_precision`, length `s`) —
/// `period_prior_precision` empty (no period block, or `kappa_len` reaching the tail's own end)
/// degenerates exactly to the pre-phase-5d kappa-only screening. The two reported diagnostics are
/// computed under every rule, so one run's report can be scored against the other rule without
/// re-running the pass.
fn screen(
    q: usize,
    kappa_len: usize,
    kappa_prior_precision: &[f64],
    period_prior_precision: &[f64],
    information_diagonal: &[f64],
    gradient: &[f64],
    rule: ScreeningRule,
) -> Screening {
    if rule.screens_nothing() {
        return Screening::default();
    }
    let precision_at = |offset: usize| -> f64 {
        if offset < kappa_len {
            kappa_prior_precision[offset % kappa_prior_precision.len()]
        } else {
            let period_offset = offset - kappa_len;
            period_prior_precision[period_offset % period_prior_precision.len()]
        }
    };
    let relative_information: Vec<f64> = information_diagonal[q..]
        .iter()
        .enumerate()
        .map(|(offset, information)| information / precision_at(offset))
        .collect();
    // `gain_l = ½ g² / H + ½ log(1 + relative)`, with `H = I + (Π⁻¹)` (or `Ρ⁻¹` in the period
    // segment) the diagonal posterior precision. `H > 0` always, because the prior covariance is
    // positive definite and `I` is a sum of squares, so the estimate needs no indefiniteness
    // handling of its own.
    let estimated_cost_nats: Vec<f64> = relative_information
        .iter()
        .enumerate()
        .map(|(offset, &relative)| {
            let curvature = information_diagonal[q + offset] + precision_at(offset);
            let g = gradient[q + offset];
            0.5 * g * g / curvature + 0.5 * math::ln_1p(relative)
        })
        .collect();
    let shrunk = match rule {
        ScreeningRule::None => unreachable!("screens_nothing returned early"),
        ScreeningRule::RelativeInformation { threshold } => relative_information
            .iter()
            .enumerate()
            .filter(|(_, &value)| value < threshold)
            .map(|(offset, _)| q + offset)
            .collect(),
        ScreeningRule::EstimatedNats {
            nats_threshold,
            subject_budget,
        } => {
            let mut candidates: Vec<(usize, f64)> = estimated_cost_nats
                .iter()
                .enumerate()
                .filter(|(_, &cost)| cost < nats_threshold)
                .map(|(offset, &cost)| (q + offset, cost))
                .collect();
            if let Some(budget) = subject_budget {
                // Pin the cheapest first, so the coordinates dropped when the budget binds are the
                // expensive ones. Ties break on the coordinate index, so the set is deterministic.
                candidates.sort_by(|left, right| {
                    left.1
                        .partial_cmp(&right.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(left.0.cmp(&right.0))
                });
                let mut spent = 0.0;
                candidates.retain(|&(_, cost)| {
                    if spent + cost <= budget {
                        spent += cost;
                        true
                    } else {
                        false
                    }
                });
            }
            let mut shrunk: Vec<usize> = candidates.into_iter().map(|(index, _)| index).collect();
            shrunk.sort_unstable();
            shrunk
        }
    };
    Screening {
        relative_information,
        estimated_cost_nats,
        shrunk,
    }
}

#[allow(clippy::too_many_arguments)]
fn block_path(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    direction: BlockSearchDirection,
    rule: ScreeningRule,
    prior_precision: &[f64],
    period_prior_precision: &[f64],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<std::result::Result<PathOutcome, BlockSearchWithoutLaplaceTerm>> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let kappa_groups = schedule.group_count();
    let period_groups = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let n = q + r * kappa_groups + model.period_dimension() * period_groups;
    let mut screening = Screening::default();
    if !rule.screens_nothing() {
        // The block carrier's own pass: its information counts each kappa's own occasion (and
        // each period's own period, issue #81 Stage 2a phase 5d) only, which is what this carrier
        // can use. At the zero latent the prior gradient vanishes, so the carrier's gradient is
        // the data gradient the estimate needs.
        let (carrier, diagnostics) = washout_truncated_carrier(
            model,
            subject,
            schedule,
            period_schedule,
            &vec![0.0; n],
            generic_ode_solver,
        )?;
        screening = screen(
            q,
            r * kappa_groups,
            prior_precision,
            period_prior_precision,
            &diagnostics.data_information_diagonal,
            &carrier.gradient,
            rule,
        );
    }
    let Screening {
        relative_information,
        estimated_cost_nats,
        shrunk,
    } = screening;
    if shrunk.is_empty() {
        let block = match search_subject_occasion_aware_block_elimination(
            model,
            subject,
            schedule,
            period_schedule,
            direction,
            tolerance,
            max_iterations,
            generic_ode_solver,
        )? {
            Ok(block) => block,
            Err(stopped) => return Ok(Err(stopped)),
        };
        return Ok(Ok(PathOutcome {
            mode: block.mode,
            kappa_coordinate_provenance: vec![KappaCoordinateProvenance::Estimated; n],
            posterior_variance: block.posterior_variance,
            conditional_nll: block.conditional_nll,
            laplace_nll: block.laplace_nll,
            hessian_log_determinant: block.hessian_log_determinant,
            shrunk,
            relative_information,
            estimated_screening_cost_nats: estimated_cost_nats,
            searched_dimension: n,
            iterations: block.iterations,
            converged: block.converged,
            termination: block.termination,
            reduced_gradient_norm: block.gradient_norm,
            full_gradient_norm: block.gradient_norm,
            dropped: block.dropped_carry_over_sensitivity,
            normalized_dropped: block.normalized_dropped_carry_over_sensitivity,
            objective_decomposition: block.objective_decomposition,
        }));
    }
    let jacobian_search = |latent: &[f64]| {
        truncated_gradient_jacobian_observation_carrier(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            generic_ode_solver,
        )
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
        schedule,
        period_schedule,
        &shrunk,
        |latent| {
            washout_truncated_observation_carrier(
                model,
                subject,
                schedule,
                period_schedule,
                latent,
                generic_ode_solver,
            )
        },
        evaluate_search,
        curvature,
        merit,
        tolerance,
        max_iterations,
        Some(TrustRegion::from_prior(model, kappa_groups, period_groups).caps),
    )?;
    let laplace_nll = laplace_nll_from(search.conditional_nll, search.logdet, n);
    let objective_decomposition = shrunk_decomposition(model, subject, &search, n, laplace_nll)?;
    Ok(Ok(PathOutcome {
        objective_decomposition,
        conditional_nll: search.conditional_nll,
        laplace_nll,
        hessian_log_determinant: search.logdet,
        mode: search.mode,
        posterior_variance: search.posterior_variance,
        kappa_coordinate_provenance: search.kappa_coordinate_provenance,
        shrunk,
        relative_information,
        estimated_screening_cost_nats: estimated_cost_nats,
        searched_dimension: search.reduced_latent_dimension,
        iterations: search.iterations,
        converged: search.converged,
        termination: search.termination,
        reduced_gradient_norm: search.reduced_gradient_norm,
        full_gradient_norm: search.full_gradient_norm,
        dropped: search.extra.dropped_carry_over_sensitivity,
        normalized_dropped: search.extra.normalized_dropped_carry_over_sensitivity,
    }))
}

/// A screened search's decomposition: its endpoint terms and prior at the lifted mode, and the
/// correction from the full-width Hessian there.
fn shrunk_decomposition<X>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    search: &crate::shrink_to_prior_mean::ShrunkModeSearch<X>,
    n: usize,
    laplace_nll: f64,
) -> Result<Option<Box<SubjectObjectiveDecomposition>>> {
    crate::objective_decomposition::latent_decomposition(
        model,
        subject,
        &search.endpoints,
        &search.prior,
        search.logdet,
        n,
        Some(crate::objective_decomposition::CorrectionCarrier::ShrunkLiftedMode),
        search.conditional_nll,
        laplace_nll,
    )
    .map(|d| Some(Box::new(d)))
}

#[allow(clippy::too_many_arguments)]
fn joint_path(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    rule: ScreeningRule,
    prior_precision: &[f64],
    period_prior_precision: &[f64],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<PathOutcome> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let kappa_groups = schedule.group_count();
    let period_groups = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let n = q + r * kappa_groups + model.period_dimension() * period_groups;
    let mut screening = Screening::default();
    if !rule.screens_nothing() {
        // Full-width information: unlike the block carrier's pass this sees what a kappa reaches
        // through carry-over, so it can leave free what the truncated pass would pin.
        let (information_diagonal, gradient) = subject_occasion_aware_screening_inputs_with_period(
            model,
            subject,
            schedule,
            period_schedule,
            &vec![0.0; n],
            generic_ode_solver,
        )?;
        screening = screen(
            q,
            r * kappa_groups,
            prior_precision,
            period_prior_precision,
            &information_diagonal,
            &gradient,
            rule,
        );
    }
    let Screening {
        relative_information,
        estimated_cost_nats,
        shrunk,
    } = screening;
    if shrunk.is_empty() {
        let joint = evaluate_subject_occasion_aware_laplace_detailed_and_period(
            model,
            subject,
            schedule,
            period_schedule,
            tolerance,
            max_iterations,
            generic_ode_solver,
            None,
        )?;
        return Ok(PathOutcome {
            mode: joint.result.mode,
            kappa_coordinate_provenance: vec![KappaCoordinateProvenance::Estimated; n],
            posterior_variance: joint.result.posterior_variance,
            conditional_nll: joint.result.conditional_nll,
            laplace_nll: joint.result.laplace_nll,
            hessian_log_determinant: joint.result.hessian_log_determinant,
            shrunk,
            relative_information,
            estimated_screening_cost_nats: estimated_cost_nats,
            searched_dimension: n,
            iterations: joint.result.iterations,
            converged: joint.result.converged,
            termination: joint.termination,
            reduced_gradient_norm: joint.result.gradient_norm,
            full_gradient_norm: joint.result.gradient_norm,
            dropped: Vec::new(),
            normalized_dropped: Vec::new(),
            objective_decomposition: joint.result.objective_decomposition,
        });
    }
    let search = shrunk_mode_search(
        model,
        schedule,
        period_schedule,
        &shrunk,
        |latent| {
            occasion_aware_observation_gradient_hessian_and_period(
                model,
                subject,
                schedule,
                period_schedule,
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
        // The same prior trust region the block path uses. Screening can pin every kappa — which is
        // what happens as π → 0 — and the residuals those coordinates would have absorbed then fall
        // to eta alone. The undamped Newton step from the prior mean can be large enough that no
        // backtrack of it is even evaluable, and the search stops at iteration 1 having gone
        // nowhere: 850 nats against `joint_laplace`'s 31 on one subject at π = 0.003. Bounding the
        // first steps by one prior standard deviation, doubling as they are accepted, reaches the
        // same mode by walking.
        //
        // Guarded by the π → 0 continuity check in
        // `validation/scripts/verify_iov_variance_components.py`, which is what found it. No
        // unit-scale fixture reproduces it: the geometry needs the simulated cohort's own eta
        // draws, and hand-built subjects at this π converge with or without the trust region.
        Some(TrustRegion::from_prior(model, kappa_groups, period_groups).caps),
    )?;
    let laplace_nll = laplace_nll_from(search.conditional_nll, search.logdet, n);
    let objective_decomposition = shrunk_decomposition(model, subject, &search, n, laplace_nll)?;
    Ok(PathOutcome {
        objective_decomposition,
        conditional_nll: search.conditional_nll,
        laplace_nll,
        hessian_log_determinant: search.logdet,
        mode: search.mode,
        posterior_variance: search.posterior_variance,
        kappa_coordinate_provenance: search.kappa_coordinate_provenance,
        shrunk,
        relative_information,
        estimated_screening_cost_nats: estimated_cost_nats,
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
    use crate::block_elimination::{
        evaluate_subject_occasion_aware_block_elimination, ArrowSchur, BlockEliminationResult,
    };
    use crate::iov_test_support::*;
    use crate::occasion_execution::{
        evaluate_subject_occasion_aware_laplace, subject_occasion_aware_data_fisher_information,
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
            screening: match threshold {
                Some(threshold) => ScreeningRule::RelativeInformation { threshold },
                None => ScreeningRule::None,
            },
            carry_over,
        }
    }

    /// A policy differing from `policy(true, ..)` only in its screening rule.
    fn screened(
        rule: ScreeningRule,
        carry_over: CarryOverTreatment,
    ) -> ComposedLatentTreatmentPolicy {
        ComposedLatentTreatmentPolicy {
            structural_marginalization: true,
            screening: rule,
            carry_over,
        }
    }

    /// The far-root guard's own metric: the largest `sqrt(κ_gᵀ Π⁻¹ κ_g)` over a subject's occasion
    /// groups. A correlated `Π` distinguishes it from the diagonal-only shortcut.
    #[test]
    fn the_mode_distance_is_the_full_prior_mahalanobis_norm() {
        let pi = vec![vec![0.09, 0.054], vec![0.054, 0.09]];
        let plan = iv_iov_plan(Kernel::Analytical, 0.2, &pi, Residual::Proportional(0.1));
        let group_count = 2;
        let q = plan.eta_dimension();
        // Two groups: the second is further out under the correlated metric than under the
        // diagonal one, because its coordinates oppose the prior's positive correlation.
        let mut mode = vec![0.0; q + 2 * group_count];
        mode[q] = 0.3;
        mode[q + 1] = 0.3;
        mode[q + 2] = 0.3;
        mode[q + 3] = -0.3;
        let (distance, group) = max_group_prior_distance(&plan, group_count, 0, &mode).unwrap();

        // `Π⁻¹ = 1/(0.09² − 0.054²) · [[0.09, −0.054], [−0.054, 0.09]]`, computed here from the
        // definition rather than from the production Cholesky path.
        let determinant = 0.09 * 0.09 - 0.054 * 0.054;
        let quadratic =
            |a: f64, b: f64| (0.09 * a * a - 2.0 * 0.054 * a * b + 0.09 * b * b) / determinant;
        let first = quadratic(0.3, 0.3).sqrt();
        let second = quadratic(0.3, -0.3).sqrt();
        assert!(second > first, "first={first} second={second}");
        assert_eq!(group, 1);
        assert!(
            (distance - second).abs() < 1e-12,
            "distance={distance} second={second}"
        );
        // The diagonal-only shortcut would report the same value for both groups, so it could not
        // tell them apart at all.
        let diagonal_only = f64::sqrt((0.3 * 0.3 + 0.3 * 0.3) / 0.09);
        assert!(
            (distance - diagonal_only).abs() > 0.5,
            "distance={distance}"
        );
    }

    /// The guard gates on that distance, names the group, and — because at a far root the nats
    /// estimate is local to whichever root was reached — runs *before* the estimate rather than
    /// after it, so a rejected subject never pays for the check pass.
    ///
    /// Whether a production limit catches the far roots a real cohort contains is a population-scale
    /// question, measured in `validation/iov/README.md` §6, not here.
    #[test]
    fn the_mode_guard_rejects_a_block_mode_outside_its_prior_range() {
        let plan = oral_ka_iov_plan(0.45);
        let subject = oral_qd_subject(8, &[(4, 3.0)], 2.5);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let run = |mode_guard: Option<f64>| {
            composed(
                &plan,
                &subject,
                &schedule,
                &ComposedLatentTreatmentPolicy {
                    structural_marginalization: true,
                    screening: ScreeningRule::RelativeInformation { threshold: 0.01 },
                    carry_over: CarryOverTreatment::BlockElimination {
                        check: CarryOverCheck::LookaheadOneStep {
                            tolerance: CarryOverTolerance::Absolute {
                                nats: f64::INFINITY,
                            },
                        },
                        direction: BlockSearchDirection::LookaheadJacobian,
                        mode_guard,
                    },
                },
            )
        };

        // Ungated, this subject's block mode settles about 0.57 prior standard deviations out and
        // an infinite tolerance keeps it.
        let ungated = run(None);
        assert_eq!(ungated.carrier, ComposedCarrier::BlockElimination);
        let attempt = ungated.block_attempt.as_ref().unwrap();
        let distance = attempt.max_group_prior_distance;
        assert!((0.4..0.8).contains(&distance), "distance={distance}");
        let group = attempt.max_group_prior_distance_group;
        assert!(attempt.carry_over_estimate.is_some());

        // A limit above it changes nothing.
        let kept = run(Some(distance * 1.01));
        assert_eq!(kept.carrier, ComposedCarrier::BlockElimination, "{kept:?}");
        assert_eq!(kept.fallback, None);
        assert_eq!(kept.laplace_nll, ungated.laplace_nll);

        // A limit below it rejects, names the group, and falls back to the full-width value.
        let rejected = run(Some(distance * 0.99));
        assert_eq!(rejected.carrier, ComposedCarrier::Joint, "{rejected:?}");
        assert_eq!(
            rejected.fallback,
            Some(FallbackReason::BlockModeOutsidePriorRange {
                group,
                prior_standard_deviations: distance,
            })
        );
        assert_ne!(rejected.laplace_nll, ungated.laplace_nll);
        // The block attempt is still reported, but its nats estimate was never paid for.
        let attempt = rejected.block_attempt.as_ref().unwrap();
        assert_eq!(attempt.max_group_prior_distance, distance);
        assert_eq!(attempt.carry_over_estimate, None);
    }

    /// Decision Gate 1's policy, pinned to the shape its evidence chose (issue #52). A default
    /// nobody can see changing is a default nobody checked: this fails if one is edited without
    /// the evidence being revisited.
    #[test]
    fn the_production_policy_is_the_one_gate_1_chose() {
        let policy = ComposedLatentTreatmentPolicy::production();
        assert!(policy.structural_marginalization);
        assert_eq!(
            policy.screening,
            ScreeningRule::EstimatedNats {
                nats_threshold: 1e-3,
                subject_budget: None,
            }
        );
        let CarryOverTreatment::BlockElimination {
            check,
            direction,
            mode_guard,
        } = policy.carry_over
        else {
            panic!(
                "Gate 1 chose the block carrier, got {:?}",
                policy.carry_over
            );
        };
        assert_eq!(direction, BlockSearchDirection::LookaheadJacobian);
        assert_eq!(mode_guard, Some(3.0));
        let CarryOverCheck::LookaheadOneStep { tolerance } = check else {
            panic!("Gate 1 chose the lookahead-1 check, got {check:?}");
        };
        assert_eq!(
            tolerance,
            CarryOverTolerance::PerSwitch {
                per_switch_nats: 1e-4,
                floor_nats: 1e-2,
            }
        );

        // It is a valid policy, and it runs: the every-dose Ka subject keeps its block result and
        // lands within the allowance its switch count grants.
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let reference = joint(&plan, &subject, &schedule);
        let result = composed(&plan, &subject, &schedule, &policy);
        assert_eq!(
            result.carrier,
            ComposedCarrier::BlockElimination,
            "{result:?}"
        );
        assert!(result.converged);
        let switches = result
            .block_attempt
            .as_ref()
            .unwrap()
            .dropped_carry_over_sensitivity
            .len();
        let allowed = 1e-2_f64.max(1e-4 * switches as f64);
        let error = (result.laplace_nll - reference.laplace_nll).abs();
        assert!(error <= allowed, "error={error} allowed={allowed}");
    }

    /// A per-subject tolerance in absolute nats does not scale with `K`: the block truncation's
    /// error accumulates over a subject's occasion switches, so the subjects it rejects are the
    /// richly sampled ones the full-width fallback costs most on (`validation/iov/README.md` §5).
    /// The per-switch form grants the allowance the same way the error accrues.
    #[test]
    fn the_per_switch_tolerance_scales_with_a_subjects_occasion_switches() {
        // Resolution is a pure function of the switch count: exercise both sides of the `max`.
        let scaled = CarryOverTolerance::PerSwitch {
            per_switch_nats: 1e-3,
            floor_nats: 0.01,
        };
        // A subject with 180 switches is allowed 0.18, not 0.01.
        assert!((scaled.resolve(180) - 0.18).abs() < 1e-12);
        // One with 3 falls back on the floor, not on 0.003.
        assert!((scaled.resolve(3) - 0.01).abs() < 1e-12);
        let absolute = CarryOverTolerance::Absolute { nats: 0.01 };
        assert_eq!(absolute.resolve(180), 0.01);
        assert_eq!(absolute.resolve(3), 0.01);

        // End to end: the same subject and check, rejected under an absolute tolerance its
        // accumulated block error exceeds and kept under a per-switch allowance that admits it.
        let plan = oral_ka_iov_plan(0.3);
        let samples: Vec<(usize, f64)> = (0..6)
            .flat_map(|d| [1.0, 4.0, 12.0].into_iter().map(move |h| (d, h)))
            .collect();
        let subject = oral_qd_subject(6, &samples, 1.1);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let run = |tolerance: CarryOverTolerance| {
            composed(
                &plan,
                &subject,
                &schedule,
                &policy(
                    true,
                    Some(0.01),
                    nats_check(CarryOverCheck::LookaheadOneStep { tolerance }),
                ),
            )
        };
        let tight = run(CarryOverTolerance::Absolute { nats: 5e-3 });
        assert_eq!(tight.carrier, ComposedCarrier::Joint, "{tight:?}");
        let switches = tight
            .block_attempt
            .as_ref()
            .unwrap()
            .dropped_carry_over_sensitivity
            .len();
        assert_eq!(switches, 5, "six occasions, five switches");

        // The same 5e-3, now granted per switch: 5 × 5e-3 = 0.025 admits this subject's
        // accumulated 0.019 nats, where the flat 5e-3 rejected it.
        let kept = run(CarryOverTolerance::PerSwitch {
            per_switch_nats: 5e-3,
            floor_nats: 0.0,
        });
        assert_eq!(kept.carrier, ComposedCarrier::BlockElimination, "{kept:?}");
        let error = (kept.laplace_nll - tight.laplace_nll).abs();
        assert!(
            (5e-3..=5e-3 * switches as f64).contains(&error),
            "error={error}"
        );
    }

    /// The relative rule is exactly the `logdet` half of the nats estimate, so the estimate is
    /// never below it. Anything else means the two rules are not reading the same curvature.
    /// Every carrier reports the `logdet(H)` inside its own `laplace_nll` (issue #243): the
    /// identity pins the field to the value the objective actually used, so a stale or
    /// wrong-carrier logdet (e.g. the joint one on a block result) fails it.
    #[test]
    fn every_carrier_reports_the_logdet_inside_its_laplace_nll() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let choices = [
            ("joint", policy(false, None, CarryOverTreatment::Joint)),
            ("block", policy(false, None, block_with(f64::INFINITY))),
            (
                "screened block",
                policy(true, Some(0.01), block_with(f64::INFINITY)),
            ),
            (
                "screened joint",
                policy(true, Some(0.01), CarryOverTreatment::Joint),
            ),
        ];
        let mut logdets = Vec::new();
        for (name, choice) in &choices {
            let result = composed(&plan, &subject, &schedule, choice);
            let logdet = result
                .hessian_log_determinant
                .unwrap_or_else(|| panic!("{name}: no logdet reported"));
            assert!(logdet.is_finite(), "{name}");
            let n = result.reduced_latent_dimension;
            let expected = result.conditional_nll + 0.5 * logdet
                - 0.5 * n as f64 * math::ln(2.0 * std::f64::consts::PI);
            assert!(
                (result.laplace_nll - expected).abs() < 1e-9,
                "{name}: laplace={} expected={expected}",
                result.laplace_nll
            );
            logdets.push(logdet);
        }
        // The unscreened carriers are different algebras (full Hessian vs truncated arrow), so the
        // values differ slightly; both must be in the same neighbourhood, not equal.
        assert!((logdets[0] - logdets[1]).abs() < 0.5, "{logdets:?}");
    }

    #[test]
    fn the_nats_estimate_contains_the_relative_rules_logdet_term() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let result = composed(
            &plan,
            &subject,
            &schedule,
            &policy(true, Some(0.01), block_with(f64::INFINITY)),
        );
        assert!(!result.relative_information.is_empty());
        assert_eq!(
            result.estimated_screening_cost_nats.len(),
            result.relative_information.len()
        );
        for (cost, relative) in result
            .estimated_screening_cost_nats
            .iter()
            .zip(&result.relative_information)
        {
            let logdet_half = 0.5 * math::ln_1p(*relative);
            assert!(
                *cost >= logdet_half - 1e-12,
                "cost={cost} logdet_half={logdet_half}"
            );
        }
    }

    /// The π → 0 defect and its fix (issue #52 Gate 1, `validation/iov/README.md` §6).
    ///
    /// The relative rule compares data information with `(Π⁻¹)_ll = 1/π²`, so as π falls its
    /// pinned set grows to *every* coordinate whatever the data say, and the composed objective
    /// stops approaching the eta-only objective from below. The nats rule asks instead what
    /// pinning each coordinate costs on the likelihood scale, which does not run away with π.
    ///
    /// Six once-daily oral doses, every occasion sampled, data well off the typical profile so
    /// that the gradient term — the half the relative rule cannot see — is the one that decides.
    #[test]
    fn the_relative_rule_pins_everything_as_pi_falls_and_the_nats_rule_does_not() {
        let samples: Vec<(usize, f64)> = (0..6)
            .flat_map(|d| [1.0, 4.0, 12.0].into_iter().map(move |h| (d, h)))
            .collect();
        let subject = oral_qd_subject(6, &samples, 1.8);
        let nats_rule = ScreeningRule::EstimatedNats {
            nats_threshold: 0.01,
            subject_budget: None,
        };

        let mut pinned_by_pi = Vec::new();
        for pi in [0.3, 0.01] {
            let plan = oral_ka_iov_plan(pi);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let reference = joint(&plan, &subject, &schedule);
            let relative = composed(
                &plan,
                &subject,
                &schedule,
                &policy(true, Some(0.01), block_with(f64::INFINITY)),
            );
            let nats = composed(
                &plan,
                &subject,
                &schedule,
                &screened(nats_rule, block_with(f64::INFINITY)),
            );
            // Whatever it pins, the nats rule keeps the composed value within its own budget of
            // `joint_laplace`: at most `nats_threshold` per pinned coordinate, over and above the
            // block truncation's own error (0.02 nats on this design).
            let allowed = 0.025 + 0.01 * nats.shrunk_coordinates.len() as f64;
            let error = (nats.laplace_nll - reference.laplace_nll).abs();
            assert!(error <= allowed, "pi={pi} error={error} allowed={allowed}");
            pinned_by_pi.push((
                relative.shrunk_coordinates.len(),
                nats.shrunk_coordinates.len(),
                schedule.group_count() - relative.marginalized_groups.len(),
            ));
        }

        // Where the data can pay for every occasion, the two rules agree: nothing is pinned.
        assert_eq!(pinned_by_pi[0], (0, 0, 6));
        // A thirtieth of that π later, the relative rule has pinned every coordinate — the data
        // have not changed, only `1/π²` — while the nats rule still pins none.
        let (relative_pinned, nats_pinned, searched) = pinned_by_pi[1];
        assert_eq!(relative_pinned, searched);
        assert_eq!(nats_pinned, 0);
    }

    /// The subject budget bounds what screening can cost however many occasions a subject has, and
    /// spends it on the cheapest coordinates first.
    #[test]
    fn the_subject_budget_caps_the_accumulated_screening_cost() {
        let plan = oral_ka_iov_plan(0.3);
        let subject = every_dose_ka_subject();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let unbudgeted = composed(
            &plan,
            &subject,
            &schedule,
            &screened(
                ScreeningRule::EstimatedNats {
                    nats_threshold: 1.0,
                    subject_budget: None,
                },
                block_with(f64::INFINITY),
            ),
        );
        let spent = |result: &ComposedLatentTreatmentResult| -> f64 {
            // `estimated_screening_cost_nats` covers the *trimmed* problem's kappa coordinates.
            let q = result.reduced_latent_dimension - result.estimated_screening_cost_nats.len();
            result
                .shrunk_coordinates
                .iter()
                .map(|&index| result.estimated_screening_cost_nats[index - q])
                .sum()
        };
        let unbudgeted_cost = spent(&unbudgeted);
        assert!(unbudgeted_cost > 0.0, "cost={unbudgeted_cost}");

        let budget = 0.5 * unbudgeted_cost;
        let budgeted = composed(
            &plan,
            &subject,
            &schedule,
            &screened(
                ScreeningRule::EstimatedNats {
                    nats_threshold: 1.0,
                    subject_budget: Some(budget),
                },
                block_with(f64::INFINITY),
            ),
        );
        let budgeted_cost = spent(&budgeted);
        assert!(
            budgeted_cost <= budget,
            "budgeted_cost={budgeted_cost} budget={budget}"
        );
        assert!(
            budgeted.shrunk_coordinates.len() < unbudgeted.shrunk_coordinates.len(),
            "budgeted={:?} unbudgeted={:?}",
            budgeted.shrunk_coordinates,
            unbudgeted.shrunk_coordinates
        );
        // The dropped coordinates are the expensive ones: every kept coordinate costs no more than
        // any dropped one.
        let q = budgeted.reduced_latent_dimension - budgeted.estimated_screening_cost_nats.len();
        let dropped_min = unbudgeted
            .shrunk_coordinates
            .iter()
            .filter(|index| !budgeted.shrunk_coordinates.contains(index))
            .map(|&index| budgeted.estimated_screening_cost_nats[index - q])
            .fold(f64::INFINITY, f64::min);
        let kept_max = budgeted
            .shrunk_coordinates
            .iter()
            .map(|&index| budgeted.estimated_screening_cost_nats[index - q])
            .fold(0.0_f64, f64::max);
        assert!(
            kept_max <= dropped_min,
            "kept_max={kept_max} dropped_min={dropped_min}"
        );
    }

    /// Issue #81 Stage 2a phase 5d: `screen`'s `subject_budget` is a *total* budget across the
    /// kappa and period tiers together, not two independent budgets — screening each tier with
    /// its own separate `screen` call (the naive generalization) would let the subject spend the
    /// budget twice over, doubling it in effect. Two occasion groups and two period groups, each
    /// coordinate's own cost distinct, so a budget landing strictly between "cheapest one" and
    /// "cheapest two" proves the selection draws from one combined, cost-sorted pool.
    #[test]
    fn the_subject_budget_is_shared_across_kappa_and_period_not_doubled() {
        let q = 0;
        let kappa_len = 2;
        // Costs are driven entirely by the gradient term (`0.5 g²/H`) at zero relative
        // information, so `estimated_cost_nats` is monotone in `gradient[i]²`.
        let information_diagonal = vec![0.0; 4];
        let gradient = vec![1.0, 2.0, 3.0, 4.0];
        let kappa_precision = vec![1.0];
        let period_precision = vec![1.0];
        let unbudgeted = screen(
            q,
            kappa_len,
            &kappa_precision,
            &period_precision,
            &information_diagonal,
            &gradient,
            ScreeningRule::EstimatedNats {
                nats_threshold: f64::INFINITY,
                subject_budget: None,
            },
        );
        assert_eq!(unbudgeted.shrunk, vec![0, 1, 2, 3]);
        let cheapest_cost = unbudgeted.estimated_cost_nats[0];
        let cheapest_two_cost =
            unbudgeted.estimated_cost_nats[0] + unbudgeted.estimated_cost_nats[1];
        let budget = 0.5 * (cheapest_cost + cheapest_two_cost);
        let budgeted = screen(
            q,
            kappa_len,
            &kappa_precision,
            &period_precision,
            &information_diagonal,
            &gradient,
            ScreeningRule::EstimatedNats {
                nats_threshold: f64::INFINITY,
                subject_budget: Some(budget),
            },
        );
        // If the two tiers were screened independently, each would keep its own cheapest
        // coordinate under this same budget, pinning both tiers' cheapest — 2 coordinates, one
        // from each tier — rather than the single globally cheapest coordinate a combined pool
        // selects.
        assert_eq!(budgeted.shrunk, vec![0], "{:?}", budgeted.shrunk);
    }

    fn nats_check(check: CarryOverCheck) -> CarryOverTreatment {
        CarryOverTreatment::BlockElimination {
            check,
            direction: BlockSearchDirection::TruncatedHessian,
            mode_guard: None,
        }
    }

    fn full_width(nats_tolerance: f64) -> CarryOverTreatment {
        nats_check(CarryOverCheck::FullWidthOneStep {
            tolerance: CarryOverTolerance::Absolute {
                nats: nats_tolerance,
            },
        })
    }

    fn lookahead_one(nats_tolerance: f64) -> CarryOverTreatment {
        nats_check(CarryOverCheck::LookaheadOneStep {
            tolerance: CarryOverTolerance::Absolute {
                nats: nats_tolerance,
            },
        })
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
            mode_guard: None,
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
            None,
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
            None,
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
        let (_, diagnostics) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &[0.0; 3],
            Default::default(),
        )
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

    /// Issue #81 Stage 2a phase 5d: structural marginalization trims a trailing occasion group
    /// with zero informative records, and its own nested period group(s) go with it — the period
    /// schedule is rebuilt from the *trimmed* subject/schedule rather than reused, so the trimmed
    /// problem's period-group numbering is consistent, not stale. Two doses sampled (occasion 0,
    /// periods 0-1, `every_nth: 2`/`"every dose"`), then two trailing unsampled doses (occasion 1,
    /// periods 2-3) — the direct period-wired analogue of
    /// `structural_then_block_matches_joint_laplace_under_washout`, on the same weekly (168 h)
    /// spacing that test uses so the periods' *own* washout truncation (at the production default
    /// `period_lookahead = 0`, issue #81 Stage 2a phase 7) stays negligible by genuine washout —
    /// carry-over ≈ exp(-0.2·168) ≈ 1e-15 here, same as the occasion case — isolating
    /// marginalization's own zero-cost claim rather than exercising period carry-over itself (see
    /// `a_period_only_switch_reports_its_own_nonzero_dropped_carry_over_sensitivity` in
    /// `block_elimination` for that).
    #[test]
    fn structural_marginalization_trims_a_trailing_periods_own_occasion_group() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let records = [
            (0.0, Some(100.0)),
            (1.0, None),
            (2.0, None),
            (168.0, Some(100.0)),
            (169.0, None),
            (170.0, None),
            (336.0, Some(100.0)),
            (504.0, Some(100.0)),
        ];
        let subject = subject_from(&records, 1.0);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        assert_eq!(period_schedule.group_count(), 4);
        // Screening off: this test isolates structural marginalization's own zero-cost claim,
        // exactly as `structural_then_block_matches_joint_laplace_under_washout` does — with
        // screening on, a period coordinate's own narrower information (one period sees fewer
        // records than its whole parent occasion) could get pinned too, which is a real,
        // deliberate approximation of its own, not this test's concern.
        let result = evaluate_subject_occasion_aware_composed(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &policy(true, None, block_with(1e-6)),
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert_eq!(result.marginalized_groups, vec![1]);
        assert!(result.fallback.is_none(), "{:?}", result.fallback);
        assert!(result.shrunk_coordinates.is_empty());
        // q=1 (eta), r=1 (kappa), s=1 (period): full = 1 + 1*2 + 1*4 = 7; trimmed to one occasion
        // group and its own two nested periods: reduced = 1 + 1*1 + 1*2 = 4.
        assert_eq!(result.full_latent_dimension, 7);
        assert_eq!(result.reduced_latent_dimension, 4);
        let reference = evaluate_subject_occasion_aware_laplace_detailed_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            1e-6,
            50,
            Default::default(),
            None,
        )
        .unwrap()
        .result;
        assert!(
            relative_error(result.laplace_nll, reference.laplace_nll) < 1e-8,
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

    /// Issue #81 Stage 2a phase 7, end to end through `evaluate_subject_occasion_aware_composed`
    /// (the entry point `mantra diagnostics` uses): `LookaheadOneStep`'s recheck carrier now widens
    /// the period window to `period_lookahead = 1` alongside its existing kappa `lookahead = 1`,
    /// and the returned `CarryOverErrorEstimate` reports it. Same fast-redosing (1 h) period-block
    /// subject as `a_period_only_switch_reports_its_own_nonzero_dropped_carry_over_sensitivity`
    /// (`block_elimination`'s own kernel-level proof), so real period-to-period carry-over is
    /// present for the estimate to react to, not just structurally reachable. Uses
    /// `LookaheadJacobian` rather than the default `TruncatedHessian` direction: this fixture's
    /// strong carry-over makes `TruncatedHessian`'s line search exhaust on the first step from a
    /// zero start, a block-search robustness question unrelated to this phase's own fix.
    #[test]
    fn lookahead_recheck_widens_the_period_window_too() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 1.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        let treatment = CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::LookaheadOneStep {
                tolerance: CarryOverTolerance::Absolute { nats: 1e6 },
            },
            direction: BlockSearchDirection::LookaheadJacobian,
            mode_guard: None,
        };
        let result = evaluate_subject_occasion_aware_composed(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &policy(false, None, treatment),
            1e-4,
            300,
            Default::default(),
        )
        .unwrap();
        let estimate = estimate_of(&result);
        assert_eq!(estimate.lookahead, 1);
        assert_eq!(estimate.period_lookahead, 1);
        assert!(estimate.estimated_nats_error.is_finite());
        assert!(estimate
            .tail_normalized_dropped_carry_over_sensitivity
            .is_finite());
        assert_eq!(
            estimate.damping, 0.0,
            "recheck curvature should be positive definite here"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn a_partial_group_shrink_keeps_the_arrow_algebra_exact() {
        let pi = vec![vec![0.09, 0.03], vec![0.03, 0.04]];
        let plan = iv_iov_plan(Kernel::Analytical, 0.2, &pi, Residual::Proportional(0.1));
        let subject = repeated_occasions_subject(3, 24.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.05, 0.1, -0.05, -0.2, 0.1, 0.15, -0.1];
        let (carrier, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap();
        // KAPPA_V of group 0 (partial), all of group 1, nothing of group 2.
        let projection = KappaShrinkProjection::new(&plan, &schedule, None, &[2, 3, 4]).unwrap();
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
        let arrow = ArrowSchur::contiguous(1, projection.searched_block_sizes());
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
        let logdet = |algebra: &dyn ModeLinearAlgebra| {
            algebra
                .curvature_terms(&hessian, &[])
                .unwrap()
                .expect("positive definite")
                .log_determinant
        };
        let (arrow_logdet, dense_logdet) = (logdet(&arrow), logdet(&DenseDampedCholesky));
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
        let (_, diagnostics) = washout_truncated_carrier(
            plan,
            subject,
            &schedule,
            None,
            &[0.0; 3],
            Default::default(),
        )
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
            let (kt, e) = (k * gap, math::exp(-k * gap));
            let expected = kt.max(3.0_f64.sqrt() * (kt * (kt - 1.0)).abs()) * e / (1.0 + e);
            assert!(
                relative_error(normalized, expected) < 1e-9,
                "gap={gap}: {normalized} vs {expected}"
            );
            // The rejected alternative — dividing by the state at the switch — is k·gap and grows
            // with washout: it would flag exactly the switches the truncation handles best.
            let at_switch = raw / (100.0 * math::exp(-k * gap));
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
            None,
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
                None,
                &policy(false, None, lookahead_one(0.01)),
                1e-6,
                100,
                Default::default(),
            )
            .unwrap();
            let attempt = result.block_attempt.as_ref().unwrap();
            // Before the fix each of these spent the whole 100-iteration budget. They stop
            // within 5, 5 and 8 iterations (the last was 5 before the search's Newton steps were
            // solved in the basis where the prior is the identity, issue #280).
            assert_eq!(
                result.fallback,
                Some(FallbackReason::BlockNotConverged {
                    termination: SearchTermination::LineSearchExhausted
                }),
                "scale {scale}"
            );
            assert!(attempt.iterations <= 8, "scale {scale}: {attempt:?}");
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
                tolerance: CarryOverTolerance::Absolute { nats: 0.01 },
            },
            direction: BlockSearchDirection::LookaheadJacobian,
            mode_guard: None,
        };
        for scale in [0.2, 2.0, 5.0] {
            let subject = off_profile_iv_subject(&plan, scale);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let result = evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                None,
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
                    Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error, .. })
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
                tolerance: CarryOverTolerance::Absolute { nats: 0.01 },
            },
            direction: BlockSearchDirection::LookaheadJacobian,
            mode_guard: None,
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
                None,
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
                    Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error, .. })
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
                None,
                &policy(
                    true,
                    Some(0.01),
                    CarryOverTreatment::BlockElimination {
                        check: CarryOverCheck::LookaheadOneStep {
                            tolerance: CarryOverTolerance::Absolute { nats: 0.01 },
                        },
                        direction,
                        mode_guard: None,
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
                    tolerance: CarryOverTolerance::Absolute { nats: -1e-3 },
                }),
            ),
            policy(
                false,
                None,
                nats_check(CarryOverCheck::LookaheadOneStep {
                    tolerance: CarryOverTolerance::Absolute { nats: f64::NAN },
                }),
            ),
        ] {
            assert!(evaluate_subject_occasion_aware_composed(
                &plan,
                &subject,
                &schedule,
                None,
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
        let shifted = o.laplace_nll - 12.0 * math::ln(20.0_f64);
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
                Some(FallbackReason::EstimatedErrorAboveTolerance { estimated_nats_error, .. })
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
            period_lookahead: 0,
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
                estimated_nats_error: -2e-3,
                tolerance: 1e-3
            })
        );
        assert!(matches!(
            estimate_rejection(&estimate(0.0, f64::NAN), f64::INFINITY),
            Some(FallbackReason::EstimatedErrorAboveTolerance { .. })
        ));
    }
}
