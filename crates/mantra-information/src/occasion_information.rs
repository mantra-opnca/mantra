//! Expected-information blocks for occasion-aware (IOV) models (issue #52 Stage 4, Gate B): a
//! `Pi` (occasion-level covariance) block that has no eta-only analogue, plus occasion-aware
//! versions of the fixed/Omega/residual blocks the eta-only path already has under
//! [`crate::expected_fim_eta_zero`]/[`crate::expected_information_omega_log_cholesky_cached`]/
//! [`crate::expected_information_residual_log_positive_cached`]. Those functions call
//! `simulate_subject_with_sensitivities`, which reads each subject's raw event stream directly
//! and cannot see an occasion schedule — occasion-tagged dose/trigger events are only ever
//! lowered inside `mantra_engine::occasion_execution` — so they cannot be reused unchanged for a
//! model with an occasion-level random-effect block; this module is a new, occasion-aware sibling
//! to that whole block, not an extension of it.
//!
//! **Nesting, not independence.** `Pi`'s random effect is nested within `Omega`'s: records inside
//! one occasion share both `eta` and that occasion's own `kappa_g`; records in a different
//! occasion of the same subject share only `eta`. One linearization
//! ([`subject_linearization_at_occasion_conditional_mode`]) at each subject's own joint `(eta,
//! kappa)` conditional mode gives the *full* latent-width Jacobian `J = d(predictions)/d([eta;
//! kappa_0; ...; kappa_{K-1}])`, with carry-over cross-sensitivities (a later occasion's records
//! depending on an earlier occasion's `kappa` through carried-over state) included automatically
//! — the occasion-aware second-order pass embeds every group's local dual into the shared
//! full-width dual from the start (`occasion_execution`'s own module doc), so no group-by-group
//! reassembly is needed here. The marginal covariance is then `V = J * Sigma_latent * J^T + R`,
//! `Sigma_latent = blockdiag(Omega, Pi, Pi, ..., Pi)` (`K` copies of the *same* `Pi`, one per
//! occasion group) — `dV/dpi_e` sums `Pi`'s own sandwich over every group's kappa columns of `J`,
//! and `dV/domega_e` is the ordinary single-block Omega derivative over `J`'s eta columns. This
//! strictly generalizes the eta-only Omega block (recovers it exactly at `K = 0`).
//!
//! **The Omega x Pi cross-information block.** Unlike Omega-vs-residual (`R` only ever enters `V`
//! diagonally, and `variance_component_information_contribution`'s own sandwich construction is
//! agnostic to why any given cross term is small or large — it is not asserted zero by
//! construction here either), Omega and Pi both enter `V` additively through the *same* kind of
//! quadratic-form sandwich, so their cross-information `0.5 tr(V^-1 dV/domega V^-1 dV/dpi)` is not
//! presumed zero. [`occasion_expected_information_blocks_cached`] computes every pairwise cross
//! block in the same pass as the diagonal blocks (one combined `variance_component_information_
//! contribution` call over `[omega; pi; residual]` derivatives), so the cross terms are always
//! available to a caller that wants them; `crate::occasion_fit`'s own metric assembly stays
//! block-diagonal by construction (see its own doc comment for the measured justification).
//!
//! **The fixed block's evaluation point.** Mirrors `expected_fim_eta_zero`: a population-typical,
//! subject-independent point (`latent = 0`, i.e. `eta = 0` and every `kappa_g = 0`) rather than
//! each subject's own conditional mode — the same reasoning `expected_fim_eta_zero`'s own doc
//! comment gives for the eta-only path, extended to include the occasion-level latent block.
//!
//! **The period-level Rho tier (issue #81 Stage 2a phase 4).** A period-level random-effect block
//! generalizes `Sigma_latent` one tier deeper: `blockdiag(Omega, Pi, ..., Pi, Rho, ..., Rho)` (`M`
//! copies of the *same* Rho, one per subject's own global period group, exactly mirroring how `K`
//! copies of `Pi` are one per occasion group). `Rho`'s own cross-information with Omega, Pi, and
//! residual is not presumed zero either, for the same reason Omega x Pi isn't: Rho enters `V`
//! additively through the same kind of quadratic-form sandwich as Omega/Pi, over the period block's
//! own columns of the latent Jacobian.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_detailed_and_period,
    simulate_subject_occasion_aware_with_joint_sensitivities_and_period, JointOccasionSensitivity,
};
use mantra_engine::occasion_population::OccasionSubjectModeCache;
use mantra_engine::occasions::{
    build_subject_schedules_with_period, SubjectOccasionSchedule, SubjectPeriodSchedule,
};
use mantra_engine::PredictionRecordState;
use mantra_manifolds::CovarianceChart;
use mantra_model::{ExecutableModelPlan, RecordData, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, fisher_weight, variance_component_and_mean_information_contribution, zero_matrix,
};

/// One subject's occasion-aware linearization at its joint `(eta, kappa)` conditional mode: the
/// occasion-aware analogue of `crate::SubjectLinearization` (private to `lib.rs`), widened to the
/// full latent vector.
struct OccasionSubjectLinearization {
    included_predictions: Vec<f64>,
    /// Endpoint index of each included record (issue #46).
    included_endpoints: Vec<usize>,
    /// Each included record's observed lag (issue #82, stage 6).
    included_records: Vec<RecordData>,
    /// Each included record's own active occasion group / (if any) global period group (issue #81
    /// axis 3 phase 8d) — needed to resolve an Occasion-/Period-level residual-effect binding at
    /// *that* record's own segment of `mode`, not group 0 regardless of which group is active.
    included_occasion_groups: Vec<usize>,
    included_period_groups: Vec<Option<usize>>,
    /// The latent point (`[eta; kappa_group_0; ...; period_group_0; ...]`) this linearization was
    /// built at — this subject's own joint conditional mode.
    mode: Vec<f64>,
    /// `records x (q + r*K + s*M)`, `[eta; kappa_group_0; ...; period_group_0; ...]` order.
    latent_jacobian: Vec<Vec<f64>>,
    /// `records x p`: each included record's prediction derivative with respect to every fixed
    /// effect's chart coordinate (`fixed_parameter_ids` order) at this mode, the linearized law's
    /// mean Jacobian (issue #330).
    fixed_jacobian: Vec<Vec<f64>>,
    /// `V = J * Sigma_latent * J^T + R`.
    covariance: Vec<Vec<f64>>,
    group_count: usize,
    /// This subject's own global period-group count `M` (issue #81 Stage 2a phase 4); `0` for a
    /// model with no period-level block.
    period_group_count: usize,
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn occasion_linearization_from_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    mode: &[f64],
    sensitivities: &[JointOccasionSensitivity],
    group_count: usize,
    period_group_count: usize,
) -> Result<OccasionSubjectLinearization> {
    model.require_expected_information("the occasion-level linearization")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let included: Vec<&JointOccasionSensitivity> = sensitivities
        .iter()
        .filter(|s| {
            matches!(
                s.prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            )
        })
        .collect();
    let included_predictions: Vec<f64> = included.iter().map(|s| s.prediction.prediction).collect();
    let included_endpoints: Vec<usize> = included.iter().map(|s| s.prediction.endpoint).collect();
    let included_records: Vec<RecordData> = included
        .iter()
        .map(|s| s.prediction.record_data())
        .collect();
    // Issue #81 axis 3 phase 8d: `record_group`/`record_period_group` are indexed by a record's
    // *position* in `subject.events`, not by its own `source_row` field value (an opaque, caller-
    // assigned identifier) — see the identical comment/fix in
    // `mantra_engine::occasion_execution`'s phase 8b joint carrier.
    let position_of_source_row: std::collections::HashMap<usize, usize> = subject
        .events
        .iter()
        .enumerate()
        .map(|(position, event)| (event.source_row, position))
        .collect();
    let included_occasion_groups: Vec<usize> = included
        .iter()
        .map(|s| schedule.record_group[position_of_source_row[&s.prediction.source_row]])
        .collect();
    let included_period_groups: Vec<Option<usize>> = included
        .iter()
        .map(|s| {
            period_schedule
                .map(|ps| ps.record_period_group[position_of_source_row[&s.prediction.source_row]])
        })
        .collect();
    let latent_jacobian: Vec<Vec<f64>> =
        included.iter().map(|s| s.latent_gradient.clone()).collect();
    let fixed_jacobian: Vec<Vec<f64>> = included
        .iter()
        .map(|s| s.fixed_log_gradient.clone())
        .collect();
    let pi = model.occasion_block.as_ref().map(|block| &block.pi);
    let rho = model.period_block.as_ref().map(|block| &block.rho);
    let period_base = q + r * group_count;
    let m = included.len();
    let mut covariance = vec![vec![0.0; m]; m];
    for row in 0..m {
        for col in 0..m {
            let mut value = 0.0;
            for k in 0..q {
                for l in 0..q {
                    value += latent_jacobian[row][k] * model.omega[k][l] * latent_jacobian[col][l];
                }
            }
            if let Some(pi) = pi {
                for g in 0..group_count {
                    let base = q + g * r;
                    for k in 0..r {
                        for l in 0..r {
                            value += latent_jacobian[row][base + k]
                                * pi[k][l]
                                * latent_jacobian[col][base + l];
                        }
                    }
                }
            }
            if let Some(rho) = rho {
                for g in 0..period_group_count {
                    let base = period_base + g * s;
                    for k in 0..s {
                        for l in 0..s {
                            value += latent_jacobian[row][base + k]
                                * rho[k][l]
                                * latent_jacobian[col][base + l];
                        }
                    }
                }
            }
            if row == col {
                // Issue #81 axis 3 phase 8d: resolves an Occasion-/Period-level residual-effect
                // binding at this record's own occasion/period group (a no-op when no binding is
                // declared) — mirrors `subject_linearization`'s phase 6 fix one tier deeper.
                let resolved = model.resolved_endpoint_residual_occasion_aware(
                    included_endpoints[row],
                    &mode[..q],
                    &[],
                    &mode[q..period_base],
                    included_occasion_groups[row],
                    &mode[period_base..],
                    included_period_groups[row],
                )?;
                value += 1.0
                    / fisher_weight(&resolved, included_predictions[row], &included_records[row])?;
            }
            covariance[row][col] = value;
        }
    }
    Ok(OccasionSubjectLinearization {
        included_predictions,
        included_endpoints,
        included_records,
        included_occasion_groups,
        included_period_groups,
        mode: mode.to_vec(),
        latent_jacobian,
        fixed_jacobian,
        covariance,
        group_count,
        period_group_count,
    })
}

/// `subject_linearization`, at the subject's own joint `(eta, kappa)` conditional mode, widened to
/// the occasion-aware latent vector.
fn subject_linearization_at_occasion_conditional_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionSubjectLinearization> {
    let seed = cache.and_then(|c| c.seed_for(&subject.subject));
    let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        &detailed.result.mode,
        policy.generic_ode_solver,
    )?;
    occasion_linearization_from_sensitivities(
        model,
        subject,
        schedule,
        period_schedule,
        &detailed.result.mode,
        &sensitivities,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )
}

fn sub_matrix(
    values: &[Vec<f64>],
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
) -> Vec<Vec<f64>> {
    (row_start..row_end)
        .map(|row| (col_start..col_end).map(|col| values[row][col]).collect())
        .collect()
}

/// The fixed-effect block at `latent = 0` (see the module doc): the standard Gauss-Newton
/// contraction `sum weight * d(prediction)/d(fixed_a) * d(prediction)/d(fixed_b)`, the occasion-
/// aware analogue of `weighted_jacobian_decomposition`'s own accumulation for
/// `expected_fim_eta_zero`. `latent = 0` widens the same way with a period block present (every
/// period kappa is also `0`) — the fixed block's own evaluation point is unaffected by Rho.
fn occasion_fixed_information_at_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    Ok(occasion_fixed_information_at_zero_decomposition(
        model,
        population,
        policy,
        crate::RecordMatrices::Skip,
    )?
    .0)
}

/// [`occasion_fixed_information_at_zero`], additionally capturing per-subject/per-record
/// attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-facing
/// sibling `information_decomposition`'s `FixedEffectExpectedFimAtLatentZero` dispatch needs.
/// Record-level attribution is well-defined here: `accumulate_fixed_information` is a pure
/// per-record Gauss-Newton sum, so capturing each record's own contribution before folding it into
/// the population total is a mechanical extraction, not new math.
pub(crate) fn occasion_fixed_information_at_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "occasion_fixed_information_at_zero needs an occasion-level random-effect block".into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let mut values = vec![vec![0.0; p]; p];
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        // Bind this subject's declared covariates, if the model reads any (a no-clone no-op
        // otherwise): the occasion/group-aware sensitivity pass does not (issue #61).
        let bound_plan = crate::subject_bound_plan(model, subject)?;
        let model = &*bound_plan;
        let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
        let m = period_schedule
            .as_ref()
            .map_or(0, SubjectPeriodSchedule::group_count);
        let latent_zero = vec![0.0; q + r * schedule.group_count() + s * m];
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            &latent_zero,
            policy.generic_ode_solver,
        )?;
        let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
            .iter()
            .map(|s| (s.prediction.clone(), s.fixed_log_gradient.clone()))
            .collect();
        let (subject_values, sub_records) = crate::fixed_effect_subject_record_decomposition(
            model,
            subject,
            p,
            &predictions,
            "fixed-effect Gauss-Newton block at latent = 0; sampling time retained, LLOQ ignored \
             under uncensored continuous-outcome design approximation",
            records,
        )?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(crate::SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
            damping: 0.0,
        });
        record_contributions.extend(sub_records);
    }
    Ok((values, subject_contributions, record_contributions))
}

/// The fixed-effect Gauss-Newton block at each subject's own joint `(eta, kappa)` conditional mode
/// instead of `latent = 0` (issue #191): the occasion-aware analogue of
/// `crate::conditional_gauss_newton_at_modes_decomposition`, and the fallback
/// `FitConfig::fixed_effect_metric = Auto` (issue #190) switches to when
/// [`occasion_expected_information_blocks_cached`]'s `latent = 0` block is numerically
/// rank-deficient. `latent = 0` is structurally blind to a fixed parameter acting only through a
/// random-effect distribution — a `random_effect_transforms` shape parameter on a kappa has an
/// exactly-zero row there for every transform with `T(0) = 0`, and one exactly collinear with the
/// typical value for `shash` — whereas at a conditional mode `d(prediction)/d(shape)` is nonzero
/// because `T(z_hat) != z_hat`.
///
/// Each subject's mode is re-solved (warm-started from `cache`), exactly as the Omega/Pi blocks of
/// [`occasion_expected_information_blocks_cached`] already do; it is a Gauss-Newton curvature that
/// ignores the mode's implicit dependence on the fixed parameters and the Laplace log-determinant.
pub fn occasion_fixed_information_at_conditional_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    Ok(
        occasion_fixed_information_at_conditional_modes_decomposition(
            model,
            population,
            policy,
            cache,
            crate::RecordMatrices::Skip,
        )?
        .0,
    )
}

/// [`occasion_fixed_information_at_conditional_modes`], additionally capturing per-subject/
/// per-record attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-
/// facing sibling `information_decomposition`'s `FixedEffectConditionalGaussNewtonLatentModes`
/// dispatch needs.
pub(crate) fn occasion_fixed_information_at_conditional_modes_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "occasion_fixed_information_at_conditional_modes needs an occasion-level \
             random-effect block"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 8d: `fixed_effect_subject_record_decomposition` (shared with the
    // group/group-occasion modules) reads the declared base residual scale — it has no per-record
    // latent context to resolve a binding against, unlike `weighted_jacobian_decomposition`'s
    // eta-only fix in phase 6. Evaluated at each subject's own nonzero conditional mode (unlike
    // `occasion_fixed_information_at_zero`, where a binding resolves to a no-op at `latent = 0`),
    // so a declared binding here would be silently scored against the wrong Fisher weight. Reject
    // explicitly rather than extend this shared function's signature piecemeal ahead of phase 9's
    // group-level work, which will need the same extension anyway.
    if !model.residual_effect_bindings.is_empty() {
        return Err(MantraError::Unsupported(
            "occasion_fixed_information_at_conditional_modes does not take a \
residual-effect binding (issue #81 axis 3): at a nonzero mode the effect scales the record's \
variance, and this block weights each record at its prediction alone; use the default Auto/EtaZeroExpected \
fixed-effect metric instead"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let mut values = vec![vec![0.0; p]; p];
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        // Bind this subject's declared covariates, if the model reads any (a no-clone no-op
        // otherwise): the occasion/group-aware sensitivity pass does not (issue #61).
        let bound_plan = crate::subject_bound_plan(model, subject)?;
        let model = &*bound_plan;
        let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
        let seed = cache.and_then(|c| c.seed_for(&subject.subject));
        let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            policy.eta_tolerance,
            policy.eta_max_iterations,
            policy.generic_ode_solver,
            seed,
        )?;
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            &detailed.result.mode,
            policy.generic_ode_solver,
        )?;
        let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
            .iter()
            .map(|s| (s.prediction.clone(), s.fixed_log_gradient.clone()))
            .collect();
        let (subject_values, sub_records) = crate::fixed_effect_subject_record_decomposition(
            model,
            subject,
            p,
            &predictions,
            "fixed-effect Gauss-Newton block at this subject's own joint conditional mode; \
             sampling time retained, LLOQ ignored under uncensored continuous-outcome design \
             approximation",
            records,
        )?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(crate::SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
            damping: 0.0,
        });
        record_contributions.extend(sub_records);
    }
    Ok((values, subject_contributions, record_contributions))
}

/// Every expected-information block an occasion-aware fitter's metric needs, plus every pairwise
/// cross block between the sandwich-derived ones (Omega, Pi, Rho, residual) — see the module doc
/// for why cross terms among them are not presumed zero and are always computed rather than
/// approximated away silently. Every `rho*` field is an empty matrix (`m_rho == 0`) for a model
/// with no period-level block — additive and bit-for-bit-safe for a caller that ignores them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccasionExpectedInformationBlocks {
    /// The fixed-effect block at latent = 0, `J^T R^-1 J` conditional on the random effects
    /// (`occasion_fixed_information_at_zero`): the fit's metric reads it.
    pub fixed: Vec<Vec<f64>>,
    /// The fixed-effect information of the linearized marginal law at each subject's joint
    /// conditional mode (issue #330): `dmu^T V^-1 dmu` with the `V` every variance block here reads,
    /// through the same factor; the reduced (block-diagonal) Fisher information
    /// (`crate::variance_component_and_mean_information_contribution`). An effect relation's
    /// auxiliary has a zero row (`crate::effect_relation_auxiliary_positions`). The uncertainty
    /// report reads it.
    #[serde(default)]
    pub fixed_linearized_marginal: Vec<Vec<f64>>,
    pub omega: Vec<Vec<f64>>,
    pub pi: Vec<Vec<f64>>,
    pub rho: Vec<Vec<f64>>,
    pub residual: Vec<Vec<f64>>,
    pub omega_pi_cross: Vec<Vec<f64>>,
    pub omega_residual_cross: Vec<Vec<f64>>,
    pub pi_residual_cross: Vec<Vec<f64>>,
    pub omega_rho_cross: Vec<Vec<f64>>,
    pub pi_rho_cross: Vec<Vec<f64>>,
    pub residual_rho_cross: Vec<Vec<f64>>,
    /// The largest Cholesky damping any subject's linearized covariance needed (`0.0` when every
    /// subject's `V` was exactly positive definite).
    pub regularization: f64,
    /// How many occasion-level effect vectors the population realises (the sum of every subject's
    /// occasion groups), and how many period-level ones: what an uninformed Pi or Rho coordinate's
    /// metric entry counts (issue #278).
    #[serde(default)]
    pub occasion_groups: usize,
    #[serde(default)]
    pub period_groups: usize,
}

/// Computes every block in [`OccasionExpectedInformationBlocks`], warm-starting each subject's
/// joint `(eta, kappa)` mode search from `cache` when given. `step` is the finite-difference step
/// the residual-error block's derivative uses (mirrors
/// `expected_information_residual_log_positive_cached`'s own `step` parameter).
#[allow(clippy::needless_range_loop)]
pub fn occasion_expected_information_blocks_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionExpectedInformationBlocks> {
    model.require_expected_information("occasion expected information")?;
    model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "occasion_expected_information_blocks_cached needs an occasion-level random-effect \
             block"
                .into(),
        )
    })?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    // Issues #98/#186: as in `expected_information_omega_log_cholesky_decomposition_cached`, the
    // Omega chart is built on the free (non-replica) sub-matrix so a "same"-tied coordinate never
    // gets its own free information coordinate; each free-dimension derivative slice is expanded
    // back to the full q×q shape before entering the sandwich formula below.
    model.reject_structured_omega("occasion_information")?;
    let free_q = model.omega_free_dimension();
    let m_omega = model.omega_coordinate_dimension();
    // The free coordinates (issue #325): a held parameter or Pi/Rho group is no coordinate of the
    // information, as a held Omega group is none.
    let m_pi = model.pi_coordinate_dimension();
    let m_rho = model.rho_coordinate_dimension();
    let residual_coordinates = model.free_residual_log_coordinates();
    // Built once for the evaluation, on first use, not once per subject.
    let perturbed = crate::perturbed_plans::PerturbedPlans::new(
        step,
        || Ok(residual_coordinates.clone()),
        |at| model.with_free_residual_log_coordinates(at),
    );
    let residual_dim = residual_coordinates.len();
    let dimension = m_omega + m_pi + m_rho + residual_dim;

    // Every effect held (issue #325): no Omega coordinate, so no derivative slice.
    let mut omega_derivatives_natural = Vec::with_capacity(m_omega);
    if free_q > 0 {
        let omega_point = model.free_omega_chart_point()?;
        let (_, omega_natural_jacobian) =
            omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_omega {
            let mut derivative = vec![vec![0.0; free_q]; free_q];
            let mut row = 0;
            for i in 0..free_q {
                for j in 0..=i {
                    derivative[i][j] = omega_natural_jacobian[row][a];
                    derivative[j][i] = omega_natural_jacobian[row][a];
                    row += 1;
                }
            }
            omega_derivatives_natural.push(model.expand_omega_derivative_like(&derivative));
        }
    }

    let free_r = model.pi_free_dimension();
    let mut pi_derivatives_natural = Vec::with_capacity(m_pi);
    if free_r > 0 {
        let pi_point = model.free_pi_chart_point()?;
        let (_, pi_natural_jacobian) = pi_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_pi {
            let mut derivative = vec![vec![0.0; free_r]; free_r];
            let mut row = 0;
            for i in 0..free_r {
                for j in 0..=i {
                    derivative[i][j] = pi_natural_jacobian[row][a];
                    derivative[j][i] = pi_natural_jacobian[row][a];
                    row += 1;
                }
            }
            pi_derivatives_natural.push(model.expand_pi_derivative_like(&derivative));
        }
    }

    // Issue #81 Stage 2a phase 4: the Rho chart, an exact mirror of the Pi chart above one tier
    // deeper. `m_rho == 0` (no period block) leaves this empty, so every loop over it below is a
    // no-op and the whole function degenerates to its pre-phase-4 behavior.
    let mut rho_derivatives_natural = Vec::with_capacity(m_rho);
    if model.period_block.is_some() && model.rho_free_dimension() > 0 {
        let rho_point = model.free_rho_chart_point()?;
        let free_s = model.rho_free_dimension();
        let (_, rho_natural_jacobian) =
            rho_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_rho {
            let mut derivative = vec![vec![0.0; free_s]; free_s];
            let mut row = 0;
            for i in 0..free_s {
                for j in 0..=i {
                    derivative[i][j] = rho_natural_jacobian[row][a];
                    derivative[j][i] = rho_natural_jacobian[row][a];
                    row += 1;
                }
            }
            rho_derivatives_natural.push(model.expand_rho_derivative_like(&derivative));
        }
    }

    let p = model.fixed_parameter_ids.len();
    let auxiliaries =
        crate::effect_relation_auxiliary_positions(model, &(0..p).collect::<Vec<_>>());
    let mut fixed_linearized_marginal = zero_matrix(p);
    let mut values = zero_matrix(dimension);
    let mut regularization = 0.0_f64;
    let mut occasion_groups = 0;
    let mut period_groups = 0;
    for subject in &population.subjects {
        let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
        let linearization = subject_linearization_at_occasion_conditional_mode(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            policy,
            cache,
        )?;
        let group_count = linearization.group_count;
        let period_group_count = linearization.period_group_count;
        occasion_groups += group_count;
        period_groups += period_group_count;
        let period_base = q + r * group_count;
        let m = linearization.included_predictions.len();
        let mut derivatives = Vec::with_capacity(dimension);
        for domega in &omega_derivatives_natural {
            let mut derivative = vec![vec![0.0; m]; m];
            for row in 0..m {
                for col in 0..m {
                    let mut value = 0.0;
                    for k in 0..q {
                        for l in 0..q {
                            value += linearization.latent_jacobian[row][k]
                                * domega[k][l]
                                * linearization.latent_jacobian[col][l];
                        }
                    }
                    derivative[row][col] = value;
                }
            }
            derivatives.push(derivative);
        }
        for dpi in &pi_derivatives_natural {
            let mut derivative = vec![vec![0.0; m]; m];
            for row in 0..m {
                for col in 0..m {
                    let mut value = 0.0;
                    for g in 0..group_count {
                        let base = q + g * r;
                        for k in 0..r {
                            for l in 0..r {
                                value += linearization.latent_jacobian[row][base + k]
                                    * dpi[k][l]
                                    * linearization.latent_jacobian[col][base + l];
                            }
                        }
                    }
                    derivative[row][col] = value;
                }
            }
            derivatives.push(derivative);
        }
        for drho in &rho_derivatives_natural {
            let mut derivative = vec![vec![0.0; m]; m];
            for row in 0..m {
                for col in 0..m {
                    let mut value = 0.0;
                    for g in 0..period_group_count {
                        let base = period_base + g * s;
                        for k in 0..s {
                            for l in 0..s {
                                value += linearization.latent_jacobian[row][base + k]
                                    * drho[k][l]
                                    * linearization.latent_jacobian[col][base + l];
                            }
                        }
                    }
                    derivative[row][col] = value;
                }
            }
            derivatives.push(derivative);
        }
        let period_base = q + r * linearization.group_count;
        derivatives.extend(crate::perturbed_plans::reciprocal_weight_derivatives(
            &perturbed,
            step,
            residual_dim,
            m,
            |plan, row| {
                // Issue #81 axis 3 phase 8d: resolved at this record's own occasion/period group,
                // mirroring the covariance diagonal's identical fix above.
                fisher_weight(
                    plan.resolved_endpoint_residual_occasion_aware(
                        linearization.included_endpoints[row],
                        &linearization.mode[..q],
                        &[],
                        &linearization.mode[q..period_base],
                        linearization.included_occasion_groups[row],
                        &linearization.mode[period_base..],
                        linearization.included_period_groups[row],
                    )?
                    .as_ref(),
                    linearization.included_predictions[row],
                    &linearization.included_records[row],
                )
            },
        )?);
        let mut mean_jacobian = linearization.fixed_jacobian.clone();
        crate::zero_mean_jacobian_columns(&mut mean_jacobian, &auxiliaries);
        let (subject_values, subject_fixed, damping) =
            variance_component_and_mean_information_contribution(
                &linearization.covariance,
                &derivatives,
                &mean_jacobian,
                p,
            )?;
        add_matrix(&mut values, &subject_values);
        add_matrix(&mut fixed_linearized_marginal, &subject_fixed);
        regularization = regularization.max(damping);
    }

    // `values`/`derivatives` layout is `[omega (m_omega); pi (m_pi); rho (m_rho); residual
    // (residual_dim)]` — the order the derivative loops above push in.
    let pi_start = m_omega;
    let rho_start = m_omega + m_pi;
    let residual_start = m_omega + m_pi + m_rho;
    let fixed = occasion_fixed_information_at_zero(model, population, policy)?;
    let omega = sub_matrix(&values, 0, m_omega, 0, m_omega);
    let pi = sub_matrix(&values, pi_start, rho_start, pi_start, rho_start);
    let rho = sub_matrix(
        &values,
        rho_start,
        residual_start,
        rho_start,
        residual_start,
    );
    let residual = sub_matrix(
        &values,
        residual_start,
        dimension,
        residual_start,
        dimension,
    );
    let omega_pi_cross = sub_matrix(&values, 0, m_omega, pi_start, rho_start);
    let omega_residual_cross = sub_matrix(&values, 0, m_omega, residual_start, dimension);
    let pi_residual_cross = sub_matrix(&values, pi_start, rho_start, residual_start, dimension);
    let omega_rho_cross = sub_matrix(&values, 0, m_omega, rho_start, residual_start);
    let pi_rho_cross = sub_matrix(&values, pi_start, rho_start, rho_start, residual_start);
    let residual_rho_cross = sub_matrix(
        &values,
        residual_start,
        dimension,
        rho_start,
        residual_start,
    );

    Ok(OccasionExpectedInformationBlocks {
        fixed,
        fixed_linearized_marginal,
        omega,
        pi,
        rho,
        residual,
        omega_pi_cross,
        omega_residual_cross,
        pi_residual_cross,
        omega_rho_cross,
        pi_rho_cross,
        residual_rho_cross,
        regularization,
        occasion_groups,
        period_groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        expected_fim_eta_zero, expected_information_fixed_linearized_marginal,
        expected_information_omega_log_cholesky_cached,
        expected_information_residual_log_positive_cached,
    };
    use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
    use mantra_engine::occasions::build_subject_schedule;
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::SubjectId;
    use serde_json::json;

    /// One-compartment IV bolus, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, additive error — the smallest
    /// model with every occasion-aware population block (fixed, Omega, Pi, residual) live.
    /// Mirrors `mantra_fit::occasion_fit::tests::iov_plan`.
    fn iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-information-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// `iov_plan` with `SIGMA_ADD` bound to the occasion-level `KAPPA_CL` (issue #81 axis 3 phase
    /// 8d).
    fn iov_plan_with_residual_binding(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let mut value =
            serde_json::to_value(&iov_plan(cl, v, omega_variance, pi_variance, sigma_add).model)
                .unwrap();
        value["residual_effects"] = json!([{
            "id": "ROG_SIGMA_ADD", "scale": "SIGMA_ADD", "effect": "KAPPA_CL"
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        model.compile().unwrap()
    }

    /// Issue #81 axis 3 phase 8d: `subject_linearization_at_occasion_conditional_mode`'s returned
    /// covariance diagonal must equal `resolved_endpoint_residual_occasion_aware` applied at that
    /// same record's own segment of the returned `mode`/`included_occasion_groups` — not the
    /// unresolved base residual regardless of which occasion group is active. Uses a real,
    /// genuinely-multi-occasion subject (mode search finds a real, nonzero conditional mode), not
    /// a hand-supplied point, so this also exercises the phase 8b carrier this closure is built on.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn occasion_linearization_resolves_a_residual_effect_binding_at_each_records_own_occasion_group(
    ) {
        let plan = iov_plan_with_residual_binding(4.0, 20.0, 0.09, 0.04, 0.2);
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Occasion
        );
        let population = synthetic_cohort(&plan, 1, &[3]);
        let subject = &population.subjects[0];
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            subject,
        )
        .unwrap();
        assert!(
            schedule.group_count() >= 2,
            "need a genuinely multi-occasion subject"
        );
        let policy = RuntimePolicy {
            eta_tolerance: 1e-9,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        };
        let linearization = subject_linearization_at_occasion_conditional_mode(
            &plan, subject, &schedule, None, &policy, None,
        )
        .unwrap();
        assert!(
            linearization
                .included_occasion_groups
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                >= 2,
            "need at least two distinct active occasion groups among the included records"
        );

        let q = plan.eta_dimension();
        let kappa_dim = plan.kappa_dimension();
        let period_base = q + kappa_dim * linearization.group_count;
        for row in 0..linearization.included_predictions.len() {
            let expected = plan
                .resolved_endpoint_residual_occasion_aware(
                    linearization.included_endpoints[row],
                    &linearization.mode[..q],
                    &[],
                    &linearization.mode[q..period_base],
                    linearization.included_occasion_groups[row],
                    &linearization.mode[period_base..],
                    linearization.included_period_groups[row],
                )
                .unwrap();
            let expected_r = 1.0
                / fisher_weight(
                    &expected,
                    linearization.included_predictions[row],
                    &linearization.included_records[row],
                )
                .unwrap();
            // Isolate the residual contribution by re-deriving the Omega/Pi structural sandwich
            // directly from the same jacobian/covariance matrices the linearization used, mirroring
            // `subject_linearization_resolves_a_subject_level_residual_effect_binding_at_its_own_eta`'s
            // identical isolation technique in `lib.rs`.
            let mut structural_only = 0.0;
            for k in 0..q {
                for l in 0..q {
                    structural_only += linearization.latent_jacobian[row][k]
                        * plan.omega[k][l]
                        * linearization.latent_jacobian[row][l];
                }
            }
            let pi = &plan.occasion_block.as_ref().unwrap().pi;
            // Every group's own Pi sandwich, not just this record's own active group: carry-over
            // across an occasion switch can leave a record's sensitivity to an *earlier* group's
            // kappa nonzero too (mirrors `occasion_linearization_from_sensitivities`'s own `for g
            // in 0..group_count` sum). Only *which record reads which group's kappa when resolving
            // the residual-effect binding* is what this test targets, not this sandwich sum.
            for g in 0..linearization.group_count {
                let base = q + g * kappa_dim;
                for k in 0..kappa_dim {
                    for l in 0..kappa_dim {
                        structural_only += linearization.latent_jacobian[row][base + k]
                            * pi[k][l]
                            * linearization.latent_jacobian[row][base + l];
                    }
                }
            }
            let g = linearization.included_occasion_groups[row];
            assert!(
                (linearization.covariance[row][row] - (structural_only + expected_r)).abs() < 1e-9,
                "row {row} (occasion group {g}): covariance diagonal {} should equal the \
structural term {structural_only} plus the *resolved* residual variance {expected_r}",
                linearization.covariance[row][row]
            );
        }
        // The naive (group-0-only) value must differ from at least one other group's resolved
        // value, or this test cannot distinguish the fix from the group-0-regardless-of-which-
        // group-is-active bug it targets.
        let naive = plan
            .resolved_endpoint_residual_occasion_aware(
                linearization.included_endpoints[0],
                &linearization.mode[..q],
                &[],
                &linearization.mode[q..period_base],
                0,
                &linearization.mode[period_base..],
                None,
            )
            .unwrap();
        let other_group = linearization
            .included_occasion_groups
            .iter()
            .find(|&&g| g != 0)
            .copied()
            .expect("at least one included record is active in a non-zero occasion group");
        let other = plan
            .resolved_endpoint_residual_occasion_aware(
                linearization.included_endpoints[0],
                &linearization.mode[..q],
                &[],
                &linearization.mode[q..period_base],
                other_group,
                &linearization.mode[period_base..],
                None,
            )
            .unwrap();
        assert_ne!(
            naive.scale_value(0),
            other.scale_value(0),
            "group 0's and group {other_group}'s own resolved KAPPA_CL values must differ, or this \
test cannot distinguish the fix from the bug it targets"
        );
    }

    /// `eta_only_plan`'s `CL_i` has no `KAPPA_CL` term at all — the direct eta-only sibling of
    /// `iov_plan`, same `CL`/`V`/`omega_variance`/`sigma_add`.
    fn eta_only_plan(cl: f64, v: f64, omega_variance: f64, sigma_add: f64) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-information-eta-only-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-9,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    /// `n` subjects, each with `occasions[i % occasions.len()]` IV occasions (a dose then three
    /// samples per occasion, 24h apart), a deterministic eta/kappa/noise pattern (no RNG) —
    /// mirrors `mantra_fit::occasion_fit::tests::synthetic_cohort`, generalized to a variable
    /// occasion count per subject.
    fn synthetic_cohort(
        truth: &ExecutableModelPlan,
        n: usize,
        occasions: &[usize],
    ) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            0.10, -0.20, 0.05, -0.15, 0.25, -0.05, 0.20, -0.10, 0.15, -0.25,
        ];
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4, -0.2];
        let sigma = truth
            .residual_parameter_values()
            .into_iter()
            .find(|(id, _)| id == "SIGMA_ADD")
            .map(|(_, value)| value)
            .unwrap();
        let rule = &truth
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let k = occasions[i % occasions.len()];
            let mut design: Vec<(f64, Option<f64>)> = Vec::new();
            for occasion in 0..k {
                let base = occasion as f64 * 24.0;
                design.push((base, Some(100.0)));
                design.push((base + 1.0, None));
                design.push((base + 3.0, None));
                design.push((base + 8.0, None));
            }
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
                        Some(amount) => EventKind::Dose {
                            administration: mantra_data::DoseAdministration::Iv,
                            amount: Some(amount),
                            rate: None,
                            duration: None,
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                        None => EventKind::Observation { value: 0.0 },
                    },
                })
                .collect();
            let subject_events = SubjectEvents {
                subject: subject.clone(),
                events: template.clone(),
            };
            let schedule = build_subject_schedule(rule, &subject_events).unwrap();
            assert_eq!(schedule.group_count(), k);
            let mut latent = vec![etas[i % etas.len()]];
            for occasion in 0..k {
                latent.push(kappas[(i + occasion) % kappas.len()]);
            }
            let predictions = mantra_engine::occasion_execution::simulate_subject_occasion_aware(
                truth,
                &subject_events,
                &schedule,
                &latent,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let mut predicted = predictions.iter();
            for record in template {
                let event = match record.event {
                    EventKind::Observation { .. } => {
                        let prediction = predicted.next().unwrap().prediction;
                        let value = prediction + sigma * noise[noise_index % noise.len()];
                        noise_index += 1;
                        EventKind::Observation { value }
                    }
                    other => other,
                };
                records.push(EventRecord {
                    endpoint: None,
                    event,
                    ..record
                });
            }
        }
        compile_events(&records).unwrap()
    }

    /// Independent-oracle check: as Pi's true variance shrinks toward zero, the occasion-aware
    /// fixed/Omega/residual blocks must converge to what the already-validated eta-only path
    /// (`expected_fim_eta_zero`/`expected_information_omega_log_cholesky_cached`/
    /// `expected_information_residual_log_positive_cached`) computes on the same cohort simulated
    /// from an eta-only model with the same CL/V/omega/sigma — catches an implementation that
    /// leaks Pi's own sandwich term into a block that should not depend on it.
    #[test]
    fn fixed_omega_residual_blocks_match_the_eta_only_oracle_when_pi_variance_is_negligible() {
        let occasion_truth = iov_plan(4.0, 20.0, 0.09, 1e-10, 0.2);
        let population = synthetic_cohort(&occasion_truth, 8, &[2]);
        let policy = policy();
        let blocks = occasion_expected_information_blocks_cached(
            &occasion_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();

        let eta_only_truth = eta_only_plan(4.0, 20.0, 0.09, 0.2);
        let oracle_fixed = expected_fim_eta_zero(
            &eta_only_truth,
            &population,
            1e-4,
            policy.generic_ode_solver,
        )
        .unwrap();
        let oracle_omega = expected_information_omega_log_cholesky_cached(
            &eta_only_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        let oracle_residual = expected_information_residual_log_positive_cached(
            &eta_only_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();

        for (row, oracle_row) in blocks.fixed.iter().zip(&oracle_fixed.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-3 * oracle_value.abs().max(1.0),
                    "fixed block: {value} vs oracle {oracle_value}"
                );
            }
        }
        for (row, oracle_row) in blocks.omega.iter().zip(&oracle_omega.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-2 * oracle_value.abs().max(1.0),
                    "omega block: {value} vs oracle {oracle_value}"
                );
            }
        }
        for (row, oracle_row) in blocks.residual.iter().zip(&oracle_residual.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-2 * oracle_value.abs().max(1.0),
                    "residual block: {value} vs oracle {oracle_value}"
                );
            }
        }
        // Issue #330: the linearized marginal fixed block reaches the single-level one.
        let oracle_marginal = expected_information_fixed_linearized_marginal(
            &eta_only_truth,
            &population,
            &policy,
            None,
        )
        .unwrap();
        for (row, oracle_row) in blocks
            .fixed_linearized_marginal
            .iter()
            .zip(&oracle_marginal)
        {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-2 * oracle_value.abs().max(1.0),
                    "linearized marginal fixed block: {value} vs oracle {oracle_value}"
                );
            }
        }
    }

    /// Issue #330: the fixed-effect block the uncertainty reports read carries the random effects'
    /// variance, at the occasion tier and at the single level. `CL_i = CL exp(ETA_CL + KAPPA_CL)`,
    /// so on `CL`'s log chart the mean Jacobian is the effects' own column in every record: per
    /// subject, with `A` the occasions' columns (disjoint rows) and `a = A 1`,
    /// `V >= A (omega 1 1^T + pi I) A^T`, so `a^T V^-1 a <= 1 / (omega + pi / K)`; with no occasion
    /// level, `a^T V^-1 a <= 1 / omega`. Neither bound reads MANTRA code. With a small residual the
    /// information is close to the bound (it is its limit as `R -> 0`), and the `latent = 0` block
    /// `J^T R^-1 J` the reports used to read is far above it.
    #[test]
    fn the_linearized_marginal_fixed_block_is_bounded_by_the_random_effects_variance() {
        let (omega, pi, occasions, subjects) = (0.09, 0.04, 3, 8);
        let truth = iov_plan(4.0, 20.0, omega, pi, 0.05);
        let population = synthetic_cohort(&truth, subjects, &[occasions]);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        let cl = truth
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let bound = subjects as f64 / (omega + pi / occasions as f64);
        let marginal = blocks.fixed_linearized_marginal[cl][cl];
        assert!(
            marginal <= bound * (1.0 + 1e-9) && marginal > 0.5 * bound,
            "occasion: marginal {marginal} vs bound {bound}"
        );
        assert!(
            blocks.fixed[cl][cl] > 10.0 * bound,
            "control: the latent = 0 block {} vs the bound {bound}",
            blocks.fixed[cl][cl]
        );

        let eta_only = eta_only_plan(4.0, 20.0, omega, 0.05);
        let single =
            expected_information_fixed_linearized_marginal(&eta_only, &population, &policy, None)
                .unwrap();
        let single_bound = subjects as f64 / omega;
        assert!(
            single[cl][cl] <= single_bound * (1.0 + 1e-9) && single[cl][cl] > 0.5 * single_bound,
            "single level: marginal {} vs bound {single_bound}",
            single[cl][cl]
        );
        let at_zero =
            expected_fim_eta_zero(&eta_only, &population, 1e-4, policy.generic_ode_solver).unwrap();
        assert!(
            at_zero.values[cl][cl] > 10.0 * single_bound,
            "control: the eta = 0 block {} vs the bound {single_bound}",
            at_zero.values[cl][cl]
        );
    }

    /// Holding subject count fixed, more occasions per subject means more information about Pi —
    /// catches a reduction that pools over subjects but forgets to sum over each subject's own
    /// occasion groups.
    #[test]
    fn pi_information_scales_with_occasion_count() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let policy = policy();
        let few = synthetic_cohort(&truth, 6, &[2]);
        let many = synthetic_cohort(&truth, 6, &[6]);
        let blocks_few =
            occasion_expected_information_blocks_cached(&truth, &few, &policy, 1e-4, None).unwrap();
        let blocks_many =
            occasion_expected_information_blocks_cached(&truth, &many, &policy, 1e-4, None)
                .unwrap();
        assert!(
            blocks_many.pi[0][0] > blocks_few.pi[0][0],
            "K=6 pi info {} should exceed K=2 pi info {}",
            blocks_many.pi[0][0],
            blocks_few.pi[0][0]
        );
    }

    /// Subjects with different occasion counts in the same population do not crash and produce
    /// finite, positive blocks — catches an implementation that assumes a fixed `K`.
    #[test]
    fn varying_occasion_counts_per_subject_does_not_crash() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&truth, 8, &[2, 3, 6]);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        assert!(blocks.pi[0][0].is_finite() && blocks.pi[0][0] > 0.0);
        assert!(blocks.omega[0][0].is_finite() && blocks.omega[0][0] > 0.0);
        assert!(blocks.residual[0][0].is_finite() && blocks.residual[0][0] > 0.0);
        assert!(blocks.fixed[0][0].is_finite() && blocks.fixed[0][0] > 0.0);
    }

    /// The measured Omega x Pi cross-information block, relative to the diagonal blocks it sits
    /// beside — the evidence `mantra_fit::occasion_fit::assemble_occasion_metric`'s own doc
    /// comment cites for staying block-diagonal. Reported, not asserted in a specific direction:
    /// a future change to this cohort's design is free to move the number, but the magnitude
    /// should stay visible here rather than silently assumed negligible.
    #[test]
    fn omega_pi_cross_information_relative_magnitude() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&truth, 12, &[2, 4]);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        let cross = blocks.omega_pi_cross[0][0].abs();
        let scale = (blocks.omega[0][0] * blocks.pi[0][0]).sqrt();
        let relative = cross / scale;
        eprintln!(
            "omega x pi cross information: {cross:.6} (omega {:.6}, pi {:.6}), relative to sqrt(omega*pi): {relative:.4}",
            blocks.omega[0][0], blocks.pi[0][0]
        );
        assert!(relative.is_finite());
    }

    /// `iov_plan`'s model, with a genuinely-wired (not synthetic no-op) period-level block:
    /// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`. Occasion boundaries every 2nd dose,
    /// period boundaries on every dose — each occasion instance covering exactly 2 doses splits
    /// into exactly 2 period groups, exercising a period switch with no occasion switch (issue
    /// #81 Stage 2a phase 4), mirroring `mantra_engine::occasion_execution`'s own `period_iov_plan`
    /// test fixture.
    fn period_iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        rho_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-information-period-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho_variance]],
                     "level": {"period": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// `n` subjects, each with `k` occasions of exactly 2 doses (so `k` occasion groups and `2*k`
    /// period groups per subject) — the period-aware sibling of `synthetic_cohort`.
    fn period_synthetic_cohort(
        truth: &ExecutableModelPlan,
        n: usize,
        k: usize,
    ) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            0.10, -0.20, 0.05, -0.15, 0.25, -0.05, 0.20, -0.10, 0.15, -0.25,
        ];
        let period_kappas = [0.08, -0.06, 0.04, -0.09, 0.11, -0.07, 0.05, -0.03];
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4, -0.2];
        let sigma = truth
            .residual_parameter_values()
            .into_iter()
            .find(|(id, _)| id == "SIGMA_ADD")
            .map(|(_, value)| value)
            .unwrap();
        let occasion_rule = &truth
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let period_rule = &truth.period_block.as_ref().unwrap().rule;
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let mut design: Vec<(f64, Option<f64>)> = Vec::new();
            for occasion in 0..k {
                let base = occasion as f64 * 24.0;
                design.push((base, Some(100.0)));
                design.push((base + 1.0, None));
                design.push((base + 12.0, Some(100.0)));
                design.push((base + 13.0, None));
            }
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
                        Some(amount) => EventKind::Dose {
                            administration: mantra_data::DoseAdministration::Iv,
                            amount: Some(amount),
                            rate: None,
                            duration: None,
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                        None => EventKind::Observation { value: 0.0 },
                    },
                })
                .collect();
            let subject_events = SubjectEvents {
                subject: subject.clone(),
                events: template.clone(),
            };
            let occasion_schedule = build_subject_schedule(occasion_rule, &subject_events).unwrap();
            assert_eq!(occasion_schedule.group_count(), k);
            let period_schedule = mantra_engine::occasions::build_subject_period_schedule(
                &occasion_schedule,
                period_rule,
                &subject_events,
            )
            .unwrap();
            assert_eq!(period_schedule.group_count(), 2 * k);
            let mut latent = vec![etas[i % etas.len()]];
            for occasion in 0..k {
                latent.push(kappas[(i + occasion) % kappas.len()]);
            }
            for period_group in 0..2 * k {
                latent.push(period_kappas[(i + period_group) % period_kappas.len()]);
            }
            let predictions =
                mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_period(
                    truth,
                    &subject_events,
                    &occasion_schedule,
                    Some(&period_schedule),
                    &latent,
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap();
            let mut predicted = predictions.iter();
            for record in template {
                let event = match record.event {
                    EventKind::Observation { .. } => {
                        let prediction = predicted.next().unwrap().prediction;
                        let value = prediction + sigma * noise[noise_index % noise.len()];
                        noise_index += 1;
                        EventKind::Observation { value }
                    }
                    other => other,
                };
                records.push(EventRecord {
                    endpoint: None,
                    event,
                    ..record
                });
            }
        }
        compile_events(&records).unwrap()
    }

    /// Issue #81 Stage 2a phase 4: both expected-information entry points succeed on a
    /// genuinely-wired period-block model and produce a finite, positive Rho diagonal block of the
    /// right shape (`m_rho = 1` here) — the positive-path replacement for the rejection this test
    /// used to lock in before phase 4 landed.
    #[test]
    fn expected_information_entry_points_support_a_period_block_model() {
        let truth = period_iov_plan(4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
        let population = period_synthetic_cohort(&truth, 8, 2);
        let policy = policy();
        let fixed =
            occasion_fixed_information_at_conditional_modes(&truth, &population, &policy, None)
                .unwrap();
        assert!(fixed[0][0].is_finite() && fixed[0][0] > 0.0);
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        assert_eq!(blocks.rho.len(), 1);
        assert_eq!(blocks.rho[0].len(), 1);
        assert!(blocks.rho[0][0].is_finite() && blocks.rho[0][0] > 0.0);
        assert_eq!(blocks.omega_rho_cross.len(), 1);
        assert_eq!(blocks.omega_rho_cross[0].len(), 1);
        assert_eq!(blocks.pi_rho_cross.len(), 1);
        assert_eq!(blocks.residual_rho_cross[0].len(), 1);
        assert!(blocks.omega_rho_cross[0][0].is_finite());
        assert!(blocks.pi_rho_cross[0][0].is_finite());
        assert!(blocks.residual_rho_cross[0][0].is_finite());
    }

    /// Issue #81 axis 1 item C, phase C-xiv: the decomposition-capturing siblings must produce
    /// exactly the same total the pre-existing functions do, and the per-subject contributions
    /// must sum back to that total — the mechanical-extraction guarantee the refactor is supposed
    /// to preserve, not merely "it compiles."
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_decomposition_totals_match_the_existing_functions_bitwise() {
        let truth = period_iov_plan(4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
        let population = period_synthetic_cohort(&truth, 8, 2);
        let policy = policy();

        let at_zero =
            occasion_fixed_information_at_zero(&truth, &population, &RuntimePolicy::default())
                .unwrap();
        let (at_zero_decomposed, subjects, records) =
            occasion_fixed_information_at_zero_decomposition(
                &truth,
                &population,
                &RuntimePolicy::default(),
                crate::RecordMatrices::Report,
            )
            .unwrap();
        assert_eq!(at_zero, at_zero_decomposed);
        assert_eq!(subjects.len(), population.subjects.len());
        assert!(!records.is_empty());
        let p = at_zero.len();
        let mut summed = vec![vec![0.0; p]; p];
        for subject in &subjects {
            for i in 0..p {
                for j in 0..p {
                    summed[i][j] += subject.values[i][j];
                }
            }
        }
        assert_eq!(summed, at_zero);

        let at_modes =
            occasion_fixed_information_at_conditional_modes(&truth, &population, &policy, None)
                .unwrap();
        let (at_modes_decomposed, subjects_modes, records_modes) =
            occasion_fixed_information_at_conditional_modes_decomposition(
                &truth,
                &population,
                &policy,
                None,
                crate::RecordMatrices::Report,
            )
            .unwrap();
        assert_eq!(at_modes, at_modes_decomposed);
        assert_eq!(subjects_modes.len(), population.subjects.len());
        assert!(!records_modes.is_empty());
    }

    /// Holding subject count fixed, more period groups per subject means more information about
    /// Rho — the Rho analogue of `pi_information_scales_with_occasion_count`, catching a reduction
    /// that pools over subjects but forgets to sum over each subject's own period groups.
    #[test]
    fn rho_information_scales_with_period_group_count() {
        let truth = period_iov_plan(4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
        let policy = policy();
        let few = period_synthetic_cohort(&truth, 6, 1);
        let many = period_synthetic_cohort(&truth, 6, 3);
        let blocks_few =
            occasion_expected_information_blocks_cached(&truth, &few, &policy, 1e-4, None).unwrap();
        let blocks_many =
            occasion_expected_information_blocks_cached(&truth, &many, &policy, 1e-4, None)
                .unwrap();
        assert!(
            blocks_many.rho[0][0] > blocks_few.rho[0][0],
            "6 period groups rho info {} should exceed 2 period groups rho info {}",
            blocks_many.rho[0][0],
            blocks_few.rho[0][0]
        );
    }

    /// `period_iov_plan` with a `combined_normal` error (`SIGMA_ADD`, `SIGMA_PROP`), so the
    /// residual block has two coordinates against Rho's one: a cross block whose two dimensions
    /// differ.
    fn period_iov_plan_combined() -> ExecutableModelPlan {
        let mut value =
            serde_json::to_value(&period_iov_plan(4.0, 20.0, 0.09, 0.04, 0.05, 0.2).model).unwrap();
        value["parameters"].as_array_mut().unwrap().push(json!({
            "id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"},
            "domain": "nonnegative", "role": "residual"
        }));
        value["endpoints"][0]["likelihood"] = json!({
            "kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"
        });
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        model.compile().unwrap()
    }

    /// The occasion-only arm of `VarianceComponentExpectedInformationLogCholesky` is pure assembly
    /// of `occasion_expected_information_blocks_cached`'s named blocks in `[omega; pi; rho;
    /// residual]` order: every block and cross block lands at its own offsets, mirrored, with the
    /// labels in that same order. The residual block has two coordinates and Rho one, so a cross
    /// block read with its rows and columns swapped is caught (it would index out of range).
    #[test]
    fn variance_component_kind_assembles_the_occasion_blocks_in_declared_order() {
        let truth = period_iov_plan_combined();
        let population = period_synthetic_cohort(&truth, 4, 1);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        let decomposition = crate::information_decomposition(
            crate::InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &truth,
            &population,
            &policy,
            1e-4,
        )
        .unwrap();
        let info = &decomposition.information;
        assert_eq!(
            info.parameters,
            vec![
                "omega_log_cholesky_0_0",
                "pi_log_cholesky_0_0",
                "rho_log_cholesky_0_0",
                "log_SIGMA_ADD",
                "log_SIGMA_PROP",
            ],
            "labels"
        );
        let v = &info.values;
        assert_eq!(v.len(), 5);
        // [omega=0; pi=1; rho=2; residual=3..5]
        assert_eq!(v[0][0], blocks.omega[0][0]);
        assert_eq!(v[1][1], blocks.pi[0][0]);
        assert_eq!(v[2][2], blocks.rho[0][0]);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(v[3 + i][3 + j], blocks.residual[i][j]);
            }
        }
        assert_eq!(v[0][1], blocks.omega_pi_cross[0][0]);
        assert_eq!(v[1][0], blocks.omega_pi_cross[0][0]);
        assert_eq!(v[0][2], blocks.omega_rho_cross[0][0]);
        assert_eq!(v[1][2], blocks.pi_rho_cross[0][0]);
        for i in 0..2 {
            assert_eq!(v[0][3 + i], blocks.omega_residual_cross[0][i]);
            assert_eq!(v[3 + i][0], blocks.omega_residual_cross[0][i]);
            assert_eq!(v[1][3 + i], blocks.pi_residual_cross[0][i]);
            // `residual_rho_cross` is residual rows by Rho columns.
            assert_eq!(v[3 + i][2], blocks.residual_rho_cross[i][0]);
            assert_eq!(v[2][3 + i], blocks.residual_rho_cross[i][0]);
        }
        assert_eq!(info.regularization, blocks.regularization);
        assert!(
            info.random_effect_treatment
                .contains("occasion/period nesting has no cross-subject coupling"),
            "{}",
            info.random_effect_treatment
        );
        assert!(decomposition.subjects.is_empty() && decomposition.records.is_empty());
    }

    /// A plain eta-only plan has neither an occasion nor a group block: the variance-component
    /// kind refuses it by name and points at the eta-only kind.
    #[test]
    fn variance_component_kind_refuses_an_eta_only_plan() {
        let truth = eta_only_plan(4.0, 20.0, 0.09, 0.2);
        let iov = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&iov, 2, &[1]);
        let error = crate::information_decomposition(
            crate::InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &truth,
            &population,
            &policy(),
            1e-4,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("needs an occasion-level or group-level random-effect block")
                && error.contains("OmegaExpectedInformationLogCholesky"),
            "{error}"
        );
    }

    /// The public single-subject occasion closure is the population closure's own per-subject
    /// term: on a period-block cohort, each subject's value, gradients and mode from
    /// `subject_occasion_laplace_closure` are the ones the population closure summed, bit for bit.
    #[test]
    fn the_subject_occasion_closure_is_the_population_closures_subject_term() {
        let truth = period_iov_plan(4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
        let population = period_synthetic_cohort(&truth, 3, 1);
        let policy = policy();
        let settings = crate::OccasionClosureSettings::default();
        let total = crate::population_occasion_laplace_nll_closure(
            &truth,
            &population,
            &policy,
            &settings,
            None,
        )
        .unwrap();
        let omega = crate::OmegaPrecomputedDerivatives::for_omega(&truth).unwrap();
        let pi =
            crate::OmegaPrecomputedDerivatives::new(&truth.occasion_block.as_ref().unwrap().pi)
                .unwrap();
        let rho =
            crate::OmegaPrecomputedDerivatives::new(&truth.period_block.as_ref().unwrap().rho)
                .unwrap();
        let mut sum = 0.0;
        for (subject, summed) in population.subjects.iter().zip(&total.subjects) {
            let (schedule, period_schedule) =
                mantra_engine::occasions::build_subject_schedules_with_period(&truth, subject)
                    .unwrap();
            let alone = crate::subject_occasion_laplace_closure(
                &truth,
                subject,
                &schedule,
                period_schedule.as_ref(),
                &policy,
                &settings,
                &omega,
                &pi,
                Some(&rho),
                None,
            )
            .unwrap();
            assert_eq!(alone.subject, summed.subject);
            assert_eq!(alone.laplace_nll, summed.laplace_nll);
            assert_eq!(alone.conditional_gradient, summed.conditional_gradient);
            assert_eq!(alone.logdet_gradient, summed.logdet_gradient);
            assert_eq!(alone.mode, summed.mode);
            sum += alone.laplace_nll;
        }
        assert!((sum - total.objective.unwrap()).abs() <= 1e-12 * sum.abs());

        // Without its Rho derivatives a subject with period groups is refused by name.
        let subject = &population.subjects[0];
        let (schedule, period_schedule) =
            mantra_engine::occasions::build_subject_schedules_with_period(&truth, subject).unwrap();
        let error = crate::subject_occasion_laplace_closure(
            &truth,
            subject,
            &schedule,
            period_schedule.as_ref(),
            &policy,
            &settings,
            &omega,
            &pi,
            None,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("has period groups but no rho_precomputed"),
            "{error}"
        );
    }

    /// The occasion closures refuse a plan with no occasion block by name, and the chart move a
    /// fit applies refuses a theta of the wrong length, naming both lengths.
    #[test]
    fn the_occasion_closures_refuse_a_plan_without_an_occasion_block() {
        let iov = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&iov, 2, &[1]);
        let eta_only = eta_only_plan(4.0, 20.0, 0.09, 0.2);
        let settings = crate::OccasionClosureSettings::default();
        let error = crate::population_occasion_laplace_nll_closure(
            &eta_only,
            &population,
            &policy(),
            &settings,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("population_occasion_laplace_nll_closure needs an occasion-level block"),
            "{error}"
        );
        let error = crate::population_occasion_laplace_nll_closure_batched(
            &eta_only,
            std::slice::from_ref(&population),
            &policy(),
            &settings,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "population_occasion_laplace_nll_closure_batched needs an occasion-level block"
            ),
            "{error}"
        );
        let theta = crate::occasion_theta_coordinates(&iov).unwrap();
        // [log CL, log V, log SIGMA_ADD, omega, pi]
        assert_eq!(theta.len(), 5);
        let error = crate::occasion_model_at_theta(&iov, &theta[..4])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("theta has 4 coordinates; the plan needs 5"),
            "{error}"
        );
    }
}
