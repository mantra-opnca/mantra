//! The prior-whitened curvature of a Laplace block (issue #271).
//!
//! A Laplace block is a set of latent coordinates `z` with a block-diagonal Gaussian prior
//! `Sigma = diag(Sigma_1, .., Sigma_B)` and a conditional objective whose Hessian at the block's
//! mode is `H = Sigma^-1 + J`, `J` being the observed information of the data term. The block
//! contributes `0.5 ln|H|` to the population objective. With `Sigma = L L^T` the matrix
//!
//! ```text
//! W = L^T H L = I + L^T J L
//! ```
//!
//! is that Hessian in the chart where the prior is the identity. Its smallest eigenvalue is `1`
//! where the data say nothing, above `1` where they inform, **below `1` where the data term is
//! not concave at the mode**, and goes to `0` as `H` goes singular: there `0.5 ln|H|` falls
//! without bound although the marginal likelihood it stands for is bounded. `1 / eigenvalue` is
//! the variance of the Laplace Gaussian along that direction in units of the prior's.
//!
//! The eigenvalues depend on the latent chart only through `L^T H L`, so they are invariant to
//! any linear change of latent coordinates (the Cholesky factor's orientation included: another
//! square root of `Sigma` is `L Q` with `Q` orthogonal, a similarity of `W`). They are **not**
//! invariant to a nonlinear change of chart, and neither is the Laplace approximation they audit:
//! the chart is the one the approximation is made in.
//!
//! Nothing here decides what is too small. The functions report the spectrum; the threshold and
//! the finding are `mantra-fit`'s (`conditional_hessian_audit`).

use crate::group_membership::GroupChainUnit;
use crate::group_occasion_execution::MemberSchedule;
use crate::latent_prior::LatentPrior;
use crate::occasion_population::{OccasionPopulationEvaluation, OccasionSubjectOutcome};
use crate::occasions::{
    build_subject_schedules_with_period, SubjectOccasionSchedule, SubjectPeriodSchedule,
};
use crate::prior_whitening::PriorWhitening;
use crate::{
    bind_mixture_class, cholesky, covariates, logdet_from_cholesky,
    reject_group_level_random_effects, reject_non_subject_residual_effect_bindings,
    reject_occasion_level_random_effects, PopulationEvaluation, SubjectEvaluation,
};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::math;
use mantra_types::{MantraError, Result, SubjectId};
use nalgebra::DMatrix;
use std::collections::BTreeMap;

/// One diagonal block of a Laplace block's Gaussian prior: the Cholesky lower factor of its
/// covariance, and where its coordinates start in the block's latent vector.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorBlock {
    pub offset: usize,
    pub covariance_lower: Vec<Vec<f64>>,
}

impl PriorBlock {
    pub fn dimension(&self) -> usize {
        self.covariance_lower.len()
    }
}

/// The spectrum of `L^T H L` for one Laplace block.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorWhitenedCurvature {
    /// Eigenvalues of `L^T H L`, ascending. Positive whenever `H` has a Cholesky factor; for a
    /// Hessian without one they are those of `L^T H L` as formed, non-positive ones included.
    /// The small end is the accurate one (see `whitened_spectrum_from_factors`).
    pub eigenvalues: Vec<f64>,
    /// The latent displacement of one prior standard deviation along the smallest eigenvalue's
    /// direction, `L v` with `v` its unit eigenvector, in the block's own coordinates. Its sign
    /// is fixed so that the largest-magnitude component is positive.
    pub widest_direction: Vec<f64>,
}

impl PriorWhitenedCurvature {
    pub fn smallest(&self) -> f64 {
        self.eigenvalues[0]
    }

    /// `ln|L^T H L| = ln|H| + ln|Sigma|` where every eigenvalue is positive.
    pub fn log_determinant(&self) -> Option<f64> {
        self.eigenvalues
            .iter()
            .all(|value| *value > 0.0)
            .then(|| self.eigenvalues.iter().map(|value| math::ln(*value)).sum())
    }
}

/// Eigenvalues of `L^T H L`, where `L` is the block-diagonal Cholesky factor `prior` describes.
/// The blocks must tile `hessian`'s coordinates exactly, in order, with no gap and no overlap: a
/// coordinate with no prior has no whitened curvature, and silently leaving it out would audit a
/// different matrix from the one whose log-determinant the objective carries.
#[allow(clippy::needless_range_loop)]
pub fn prior_whitened_curvature(
    hessian: &[Vec<f64>],
    prior: &[PriorBlock],
) -> Result<PriorWhitenedCurvature> {
    let n = hessian.len();
    if n == 0 || hessian.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(
            "prior-whitened curvature needs a non-empty square Hessian".into(),
        ));
    }
    if hessian.iter().flatten().any(|value| !value.is_finite()) {
        return Err(MantraError::Numerical(
            "prior-whitened curvature: the Hessian is not finite".into(),
        ));
    }
    let mut lower = DMatrix::<f64>::zeros(n, n);
    let mut next = 0usize;
    for block in prior {
        let d = block.dimension();
        if block.offset != next || d == 0 || block.covariance_lower.iter().any(|row| row.len() != d)
        {
            return Err(MantraError::Validation(format!(
                "prior-whitened curvature: prior blocks must tile the Hessian's {n} coordinates \
                 in order; a block of dimension {d} starts at {} where {next} was expected",
                block.offset
            )));
        }
        if next + d > n {
            return Err(MantraError::Validation(format!(
                "prior-whitened curvature: prior blocks cover {} coordinates of a Hessian of {n}",
                next + d
            )));
        }
        for i in 0..d {
            for j in 0..=i {
                lower[(next + i, next + j)] = block.covariance_lower[i][j];
            }
        }
        next += d;
    }
    if next != n {
        return Err(MantraError::Validation(format!(
            "prior-whitened curvature: prior blocks cover {next} coordinates of a Hessian of {n}"
        )));
    }
    let (eigenvalues, vector) = match cholesky(hessian) {
        Ok(factor) => whitened_spectrum_from_factors(&factor, &lower)?,
        Err(_) => whitened_spectrum_direct(hessian, &lower)?,
    };
    curvature_from_spectrum(eigenvalues, &(&lower * vector))
}

/// The spectrum of a Hessian that is already in the basis where its prior is the identity
/// (issue #280): `whitened_hessian` is `W = I + L^T J L`, formed from the observation term and
/// `whitening`'s factor `L` without the prior's inverse, and `whitened_lower` its Cholesky factor
/// where it has one. The same small-end accuracy as [`prior_whitened_curvature`]: with a factor,
/// the eigenvalues are read from a singular value decomposition of its inverse.
pub fn whitened_curvature(
    whitened_hessian: &[Vec<f64>],
    whitened_lower: Option<&[Vec<f64>]>,
    whitening: &PriorWhitening,
) -> Result<PriorWhitenedCurvature> {
    let n = whitened_hessian.len();
    if n == 0 || whitened_hessian.iter().any(|row| row.len() != n) || whitening.dimension() != n {
        return Err(MantraError::Validation(
            "prior-whitened curvature needs a non-empty square Hessian of the prior's dimension"
                .into(),
        ));
    }
    if whitened_hessian
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(MantraError::Numerical(
            "prior-whitened curvature: the Hessian is not finite".into(),
        ));
    }
    let identity = DMatrix::<f64>::identity(n, n);
    let (eigenvalues, vector) = match whitened_lower {
        Some(factor) => whitened_spectrum_from_factors(factor, &identity)?,
        None => whitened_spectrum_direct(whitened_hessian, &identity)?,
    };
    let direction = whitening.latent(vector.as_slice());
    curvature_from_spectrum(eigenvalues, &nalgebra::DVector::<f64>::from_vec(direction))
}

/// A spectrum with its widest direction (`L v`), the sign fixed so that the largest-magnitude
/// component is positive.
fn curvature_from_spectrum(
    eigenvalues: Vec<f64>,
    widest: &nalgebra::DVector<f64>,
) -> Result<PriorWhitenedCurvature> {
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(MantraError::Numerical(
            "prior-whitened curvature: the eigenvalue decomposition did not produce finite values"
                .into(),
        ));
    }
    let mut widest_direction: Vec<f64> = widest.iter().copied().collect();
    let pivot = widest_direction
        .iter()
        .copied()
        .fold(0.0_f64, |best, value| {
            if value.abs() > best.abs() {
                value
            } else {
                best
            }
        });
    if pivot < 0.0 {
        for value in &mut widest_direction {
            *value = -*value;
        }
    }
    Ok(PriorWhitenedCurvature {
        eigenvalues,
        widest_direction,
    })
}

/// The spectrum of `L^T H L` (ascending) and the unit eigenvector of its smallest eigenvalue,
/// for a Hessian with a Cholesky factor, `H = R R^T`.
///
/// `L^T H L = M^T M` with `M = R^T L`, so its inverse is `N N^T` with `N = L^-1 R^-T`, and its
/// eigenvalues are `1 / sigma_i(N)^2`. A singular value decomposition is accurate to
/// `eps * sigma_max`, which for `N` is a *relative* accuracy at the small end of the spectrum of
/// `L^T H L`: the end the audit reads. Forming `L^T H L` and decomposing it is accurate to
/// `eps * lambda_max` instead, and with a prior whose variances span twenty decades (a fit that
/// has driven one to 1e20) that is a small eigenvalue lost entirely, its sign included. The
/// eigenvalues are positive by construction: a Hessian that has a Cholesky factor is never
/// reported as indefinite because of the prior it is whitened by. The large end of the spectrum
/// is the inaccurate one here; nothing reads it but [`PriorWhitenedCurvature::log_determinant`].
fn whitened_spectrum_from_factors(
    hessian_lower: &[Vec<f64>],
    prior_lower: &DMatrix<f64>,
) -> Result<(Vec<f64>, nalgebra::DVector<f64>)> {
    let n = hessian_lower.len();
    let singular = || {
        MantraError::Numerical(
            "prior-whitened curvature: a Cholesky factor is numerically singular".into(),
        )
    };
    let factor =
        DMatrix::<f64>::from_fn(n, n, |i, j| if j <= i { hessian_lower[i][j] } else { 0.0 });
    let factor_inverse = factor
        .solve_lower_triangular(&DMatrix::<f64>::identity(n, n))
        .ok_or_else(singular)?;
    let inverse_root = prior_lower
        .solve_lower_triangular(&factor_inverse.transpose())
        .ok_or_else(singular)?;
    let svd = nalgebra::SVD::new(inverse_root, true, false);
    let left = svd.u.ok_or_else(singular)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| svd.singular_values[*b].total_cmp(&svd.singular_values[*a]));
    let eigenvalues = order
        .iter()
        .map(|i| 1.0 / (svd.singular_values[*i] * svd.singular_values[*i]))
        .collect();
    Ok((eigenvalues, left.column(order[0]).into_owned()))
}

/// The same from `L^T H L` itself, for a Hessian with no Cholesky factor: its eigenvalues are
/// reported as measured, the non-positive ones included, by the one production eigensolver
/// (`mantra_model::eigen`, issue #348).
fn whitened_spectrum_direct(
    hessian: &[Vec<f64>],
    prior_lower: &DMatrix<f64>,
) -> Result<(Vec<f64>, nalgebra::DVector<f64>)> {
    let n = hessian.len();
    let h = DMatrix::<f64>::from_fn(n, n, |i, j| 0.5 * (hessian[i][j] + hessian[j][i]));
    let whitened = prior_lower.transpose() * h * prior_lower;
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| 0.5 * (whitened[(i, j)] + whitened[(j, i)]))
                .collect()
        })
        .collect();
    // Descending values, `vectors[k]` the unit eigenvector of `values[k]`.
    let eigen = mantra_model::eigen::symmetric_eigen(&rows)?;
    Ok((
        eigen.values.iter().rev().copied().collect(),
        nalgebra::DVector::from_vec(eigen.vectors[n - 1].clone()),
    ))
}

/// A Laplace block's curvature at a given point, with what identifies the matrix it was taken
/// from.
#[derive(Debug, Clone, PartialEq)]
pub struct ModeCurvature {
    pub curvature: PriorWhitenedCurvature,
    /// `ln|H|` of the audited matrix from an undamped Cholesky factor, `None` where `H` is not
    /// numerically positive definite. A caller compares it with the log-determinant the
    /// evaluation reported, so that an audit of a different matrix is caught and not reported.
    pub hessian_log_determinant: Option<f64>,
    /// The latent coordinate each row of the audited matrix belongs to, in order: indices into
    /// the block's full latent vector, with held-zero coordinates left out.
    pub coordinates: Vec<usize>,
}

/// The prior-whitened curvature of one subject's conditional Hessian at `eta`, on a single-level
/// plan: the same matrix `evaluate_subject_detailed`'s log-determinant is taken from (the exact
/// second-order pass at `eta`, held-zero `Omega` rows and columns removed) against the same
/// reduced `Omega`. `model` is the plan the subject was evaluated under; a mixture class is bound
/// by the caller (`bind_mixture_class`), covariates are bound here.
///
/// `Ok(None)` when no random effect is free: there is no Laplace term to audit.
pub fn subject_mode_curvature(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
) -> Result<Option<ModeCurvature>> {
    reject_occasion_level_random_effects(model, "subject_mode_curvature")?;
    reject_group_level_random_effects(model, "subject_mode_curvature")?;
    reject_non_subject_residual_effect_bindings(model, "subject_mode_curvature")?;
    let bound;
    let model = match covariates::bind_subject_covariates(model, subject)? {
        Some(plan) => {
            bound = plan;
            &bound
        }
        None => model,
    };
    let q = model.eta_dimension();
    let held_zero = model.held_zero_omega_indices();
    if held_zero.len() >= q {
        return Ok(None);
    }
    // The evaluation's own basis and its own matrix: `I + L^T A L` over the free etas, from the
    // observation term.
    let coordinates: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
    let basis = crate::EtaSearchBasis::new(
        model,
        coordinates.clone(),
        held_zero.iter().copied().collect(),
    )?;
    let observation = crate::observation_nll_gradient_hessian_internal(
        model,
        subject,
        eta,
        policy.generic_ode_solver,
    )?;
    let whitened = basis.curvature(&basis.coordinates(eta)?, &observation.hessian);
    if let Some(term) = basis.frem_term() {
        return Ok(Some(conditional_prior_mode_curvature(
            whitened,
            &basis.whitening,
            term,
            coordinates,
        )?));
    }
    Ok(Some(whitened_mode_curvature(
        whitened,
        &basis.whitening,
        coordinates,
    )?))
}

/// The audit of a FREM subject's block (issue #212) against its conditional prior: the
/// covariate term `g` is Gaussian in the response effects, so with it the prior is
/// `N(m_i, V_i)`, `V_i = L (I + M'M)^-1 L'`, and the audited matrix is `Lv' H Lv` for `Lv` the
/// lower factor of `V_i`. Its eigenvalues are `1` where the response data say nothing beyond
/// the covariates, as without FREM; `ln|H|` is the evaluation's, whatever the prior's factor.
fn conditional_prior_mode_curvature(
    whitened_hessian: Vec<Vec<f64>>,
    whitening: &PriorWhitening,
    term: &mantra_model::frem::FremSubjectTerm,
    coordinates: Vec<usize>,
) -> Result<ModeCurvature> {
    let [block] = whitening.blocks() else {
        return Err(MantraError::Validation(
            "a FREM block's audit needs the single response prior".into(),
        ));
    };
    let lower = &block.covariance_lower;
    let q = lower.len();
    // `I + M'M = U U'`.
    let mut precision = term.hessian(q);
    for (i, row) in precision.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    let u = cholesky(&precision)?;
    // `G = U^-T` is a square root of `(I + M'M)^-1`; `Lv` is the lower factor of
    // `(L G)(L G)'`, from a QR of `(L G)' = U^-1 L'`.
    let u = DMatrix::from_fn(q, q, |i, j| u[i][j]);
    let l = DMatrix::from_fn(q, q, |i, j| lower[i][j]);
    let transposed = u
        .solve_lower_triangular(&l.transpose())
        .ok_or_else(|| MantraError::Numerical("FREM conditional prior: U is singular".into()))?;
    let r = transposed.qr().r();
    let mut conditional = vec![vec![0.0; q]; q];
    for b in 0..q {
        let sign = if r[(b, b)] < 0.0 { -1.0 } else { 1.0 };
        for a in b..q {
            conditional[a][b] = sign * r[(b, a)];
        }
    }
    // `G' W G` with `G = L^-1 Lv`.
    let lv = DMatrix::from_fn(q, q, |i, j| conditional[i][j]);
    let g = l
        .solve_lower_triangular(&lv)
        .ok_or_else(|| MantraError::Numerical("FREM conditional prior: L is singular".into()))?;
    let w = DMatrix::from_fn(q, q, |i, j| whitened_hessian[i][j]);
    let audited = g.transpose() * w * &g;
    let audited: Vec<Vec<f64>> = (0..q)
        .map(|i| {
            (0..q)
                .map(|j| 0.5 * (audited[(i, j)] + audited[(j, i)]))
                .collect()
        })
        .collect();
    whitened_mode_curvature(audited, &PriorWhitening::single(conditional)?, coordinates)
}

/// `ModeCurvature` of a block whose Hessian is `whitened_hessian` in the basis where its prior
/// is the identity: `ln|H| = ln|W| - ln|Sigma|` from an undamped factor of `W`.
fn whitened_mode_curvature(
    whitened_hessian: Vec<Vec<f64>>,
    whitening: &PriorWhitening,
    coordinates: Vec<usize>,
) -> Result<ModeCurvature> {
    let lower = cholesky(&whitened_hessian).ok();
    Ok(ModeCurvature {
        curvature: whitened_curvature(&whitened_hessian, lower.as_deref(), whitening)?,
        hessian_log_determinant: lower
            .map(|lower| logdet_from_cholesky(&lower) - whitening.prior_log_determinant()),
        coordinates,
    })
}

/// `ModeCurvature` of a joint block over a whole latent vector, from its observation term's
/// Hessian `A` and its prior: `W = I + L^T A L`, every coordinate audited.
fn joint_mode_curvature(
    observation_hessian: &[Vec<f64>],
    prior: Vec<PriorBlock>,
) -> Result<ModeCurvature> {
    let n = observation_hessian.len();
    let whitening = PriorWhitening::new(prior, n)?;
    let mut whitened = whitening.curvature(observation_hessian);
    for (i, row) in whitened.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    whitened_mode_curvature(whitened, &whitening, (0..n).collect())
}

/// The prior-whitened curvature of a subject's joint `[eta; kappa_0..; period_0..]` Hessian at
/// `latent` (occasion-aware plans): the exact carrier `evaluate_subject_occasion_aware_laplace`
/// searches with, against `Omega`, one `Pi` per occasion group and one `Rho` per period group.
///
/// The Hessian is **not** damped here, and neither is the evaluation's own (issue #276): a block
/// whose Hessian has no Cholesky factor where its search ended has no Laplace term and its
/// evaluation fails. Listed at a point that is not an evaluation's, such a block reports
/// `hessian_log_determinant: None` and a non-positive eigenvalue.
pub fn occasion_mode_curvature(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<ModeCurvature> {
    let observation =
        crate::occasion_execution::occasion_aware_observation_gradient_hessian_and_period(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            generic_ode_solver,
        )?;
    let prior = LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?;
    joint_mode_curvature(&observation.hessian, prior.whitening_blocks(0))
}

/// The prior-whitened curvature of a group's joint `[kappa_g; eta_1; ..; eta_m]` Hessian at
/// `point` (one unparented group tier): `Sigma_group` for the group effects, `Omega` per member.
/// Undamped, as the search's own Laplace term is; only its Newton steps fall back to a
/// Gershgorin floor.
pub fn group_mode_curvature(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<ModeCurvature> {
    let observation = crate::group_execution::group_joint_observation_carrier(
        model,
        members,
        point,
        generic_ode_solver,
    )?;
    let prior = crate::group_execution::group_prior_blocks(model, members.len())?;
    joint_mode_curvature(&observation.hessian, prior)
}

/// The prior-whitened curvature of a unit's joint `[hub; latent_1; ..; latent_m]` Hessian at
/// `point` (group tiers above occasion-aware members): the covariance of each group of the hub, then
/// each member's own `Omega`, `Pi` and `Rho` blocks at that member's own widths.
pub fn group_occasion_mode_curvature(
    model: &ExecutableModelPlan,
    hub: &crate::group_membership::UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<ModeCurvature> {
    let observation = crate::group_occasion_execution::group_occasion_joint_observation_carrier(
        model,
        hub,
        members,
        schedules,
        point,
        generic_ode_solver,
    )?;
    let prior =
        crate::group_occasion_execution::group_occasion_prior_blocks(model, hub, schedules)?;
    joint_mode_curvature(&observation.hessian, prior)
}

/// The prior-whitened curvature of a unit's joint `[hub; eta_1; ..; eta_m]` Hessian at `point`
/// (a connected tree of group tiers): one `Sigma_tier` per distinct `(tier, instance)` the unit
/// reaches, at that instance's own hub offset, then `Omega` per member.
pub fn group_chain_mode_curvature(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<ModeCurvature> {
    let observation = crate::group_chain_execution::group_chain_joint_observation_carrier(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
    )?;
    let prior = crate::group_chain_execution::group_chain_prior_blocks(model, unit, members.len())?;
    joint_mode_curvature(&observation.hessian, prior)
}

/// A mixture class a block was evaluated under, with the posterior probability the subject
/// belongs to it.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockClass {
    pub class: String,
    /// Absent where the block was listed at a point that is not an evaluation's (a fit in
    /// progress whose random effects are not conditional modes).
    pub posterior_probability: Option<f64>,
}

/// One Laplace block of a population evaluation with the curvature recomputed at its reported
/// mode: what an audit of the population's Laplace terms reads.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockCurvature {
    /// The subject, group or unit the block belongs to.
    pub block: String,
    /// The mixture class, where the block is one class's term of a subject's marginal.
    pub class: Option<BlockClass>,
    /// The log-determinant the evaluation reported for the block, where it reported one.
    pub reported_log_determinant: Option<f64>,
    /// One label per row of the audited matrix.
    pub coordinate_labels: Vec<String>,
    /// The recomputed curvature, or why it could not be recomputed. A failure here is reported
    /// by the audit as a block it did not audit; it is never dropped.
    pub outcome: std::result::Result<ModeCurvature, String>,
}

/// A recomputed log-determinant further than this from the one the evaluation reported
/// (relative, with an absolute floor of the same size) is a different matrix.
pub const LOG_DETERMINANT_TOLERANCE: f64 = 1e-9;

// Why a block's conditional Hessian could not be audited (moved from `mantra-fit` under issue
// #346; no doc comment, so the schema stays the one it was).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NotAuditedReason {
    /// The block's Hessian could not be recomputed at its reported mode.
    HessianRecomputeFailed,
    /// The recomputed Hessian is positive definite but its log-determinant is not the one the
    /// evaluation reported, so it is not the matrix behind the block's term.
    LogDeterminantMismatch,
}

/// What one Laplace block's recomputed curvature says (issue #346): the one rule every reader of
/// a block's conditional Hessian applies, the fit's audit (issue #271), the saddle audit and the
/// design's draws alike.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockAuditVerdict<'a> {
    /// The curvature is not the block's: it could not be recomputed, or its log-determinant is
    /// not the one the evaluation reported.
    NotAudited {
        reason: NotAuditedReason,
        detail: String,
    },
    /// The Hessian has no undamped Cholesky factor: the strongest finding, at any threshold. A
    /// reported log-determinant is not held against it.
    NotPositiveDefinite(&'a ModeCurvature),
    /// Positive definite, with a prior-whitened eigenvalue strictly below the threshold.
    NearlySingular(&'a ModeCurvature),
    /// Positive definite with nothing below the threshold, including a block with no latent
    /// coordinate left to curve.
    Clear(&'a ModeCurvature),
}

impl BlockCurvature {
    /// This block's [`BlockAuditVerdict`] against `flag_below`. Whether the Hessian is positive
    /// definite is its own Cholesky factor's to say, never the sign of an eigenvalue computed
    /// through the prior.
    pub fn verdict(&self, flag_below: f64) -> BlockAuditVerdict<'_> {
        let curvature = match &self.outcome {
            Ok(curvature) => curvature,
            Err(error) => {
                return BlockAuditVerdict::NotAudited {
                    reason: NotAuditedReason::HessianRecomputeFailed,
                    detail: error.clone(),
                }
            }
        };
        let Some(recomputed) = curvature.hessian_log_determinant else {
            return BlockAuditVerdict::NotPositiveDefinite(curvature);
        };
        if let Some(reported) = self.reported_log_determinant {
            if (recomputed - reported).abs() > LOG_DETERMINANT_TOLERANCE * reported.abs().max(1.0) {
                return BlockAuditVerdict::NotAudited {
                    reason: NotAuditedReason::LogDeterminantMismatch,
                    detail: format!(
                        "the Hessian recomputed at the reported mode has log-determinant \
                         {recomputed}; the evaluation reported {reported}"
                    ),
                };
            }
        }
        match curvature.curvature.eigenvalues.first() {
            Some(smallest) if *smallest < flag_below => {
                BlockAuditVerdict::NearlySingular(curvature)
            }
            _ => BlockAuditVerdict::Clear(curvature),
        }
    }
}

fn effect_labels(model: &ExecutableModelPlan, coordinates: &[usize]) -> Vec<String> {
    coordinates
        .iter()
        .map(|index| model.eta_ids[*index].0.clone())
        .collect()
}

fn single_level_block(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    evaluation: &SubjectEvaluation,
    class: Option<BlockClass>,
    policy: &RuntimePolicy,
) -> Option<BlockCurvature> {
    let outcome = match subject_mode_curvature(model, subject, &evaluation.eta, policy) {
        Ok(None) => return None,
        Ok(Some(curvature)) => Ok(curvature),
        Err(error) => Err(error.to_string()),
    };
    Some(BlockCurvature {
        block: subject.subject.0.clone(),
        class,
        reported_log_determinant: Some(evaluation.hessian_log_determinant),
        coordinate_labels: outcome
            .as_ref()
            .map(|curvature| effect_labels(model, &curvature.coordinates))
            .unwrap_or_default(),
        outcome,
    })
}

/// Every Laplace block of a single-level population evaluation: one per evaluated subject, or
/// one per class per subject under a `population_mixture` (each class is its own Laplace term of
/// the subject's marginal, evaluated under that class's own `Omega`). Under adaptive
/// Gauss-Hermite quadrature the block is the grid's anchor: the Hessian the nodes are scaled by.
///
/// Subjects the evaluation failed are not blocks; they stay in the evaluation's own failures.
/// Subjects of a plan with no free random effect have no Laplace term and are left out.
pub fn single_level_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
) -> Vec<BlockCurvature> {
    let subjects: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let per_subject = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &evaluation.subjects,
        |subject_evaluation| {
            let Some(subject) = subjects.get(&subject_evaluation.subject) else {
                return vec![BlockCurvature {
                    block: subject_evaluation.subject.0.clone(),
                    class: None,
                    reported_log_determinant: Some(subject_evaluation.hessian_log_determinant),
                    coordinate_labels: Vec::new(),
                    outcome: Err("the subject is not in the population".into()),
                }];
            };
            let Some(mixture) = &subject_evaluation.mixture else {
                return single_level_block(model, subject, subject_evaluation, None, policy)
                    .into_iter()
                    .collect();
            };
            mixture
                .classes
                .iter()
                .filter_map(|class| {
                    let label = BlockClass {
                        class: class.class.0.clone(),
                        posterior_probability: Some(class.posterior_probability),
                    };
                    let bound = model
                        .population_mixture
                        .as_ref()
                        .and_then(|declared| {
                            declared.classes.iter().find(|item| item.id == class.class)
                        })
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "the plan declares no mixture class {}",
                                class.class.0
                            ))
                        })
                        .and_then(|declared| bind_mixture_class(model, declared));
                    match bound {
                        Ok(plan) => single_level_block(
                            &plan,
                            subject,
                            &class.evaluation,
                            Some(label),
                            policy,
                        ),
                        Err(error) => Some(BlockCurvature {
                            block: subject.subject.0.clone(),
                            class: Some(label),
                            reported_log_determinant: Some(
                                class.evaluation.hessian_log_determinant,
                            ),
                            coordinate_labels: Vec::new(),
                            outcome: Err(error.to_string()),
                        }),
                    }
                })
                .collect()
        },
    );
    per_subject.into_iter().flatten().collect()
}

/// Every Laplace block of a single-level population at given random effects, which need not be
/// conditional modes: `etas[i]` belongs to `population.subjects[i]` and, under a
/// `population_mixture`, holds every class's effects one after another in the order the classes
/// are declared. No log-determinant is reported for such a point, so none is compared.
pub fn single_level_block_curvatures_at(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    etas: &[Vec<f64>],
) -> Vec<BlockCurvature> {
    let q = model.eta_dimension();
    let classes: Vec<(Option<String>, Result<ExecutableModelPlan>)> =
        match &model.population_mixture {
            Some(mixture) => mixture
                .classes
                .iter()
                .map(|class| (Some(class.id.0.clone()), bind_mixture_class(model, class)))
                .collect(),
            None => vec![(None, Ok(model.clone()))],
        };
    let subjects: Vec<(&SubjectEvents, &Vec<f64>)> = population.subjects.iter().zip(etas).collect();
    let per_subject = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |(subject, eta)| {
        classes
            .iter()
            .enumerate()
            .filter_map(|(index, (class, plan))| {
                let label = class.as_ref().map(|class| BlockClass {
                    class: class.clone(),
                    posterior_probability: None,
                });
                let outcome = match plan {
                    Err(error) => Err(error.to_string()),
                    Ok(plan) => match eta.get(index * q..(index + 1) * q) {
                        None => Err(format!(
                            "{} random effects were given for {} classes of {q}",
                            eta.len(),
                            classes.len()
                        )),
                        Some(eta) => match subject_mode_curvature(plan, subject, eta, policy) {
                            Ok(None) => return None,
                            Ok(Some(curvature)) => Ok(curvature),
                            Err(error) => Err(error.to_string()),
                        },
                    },
                };
                Some(BlockCurvature {
                    block: subject.subject.0.clone(),
                    class: label,
                    reported_log_determinant: None,
                    coordinate_labels: outcome
                        .as_ref()
                        .map(|curvature| effect_labels(model, &curvature.coordinates))
                        .unwrap_or_default(),
                    outcome,
                })
            })
            .collect::<Vec<_>>()
    });
    per_subject.into_iter().flatten().collect()
}

/// Labels of a subject's occasion-aware latent vector, `[eta; kappa_0..; period_0..]`.
pub fn occasion_latent_labels(
    model: &ExecutableModelPlan,
    occasion_groups: usize,
    period_groups: usize,
    owner: Option<&str>,
) -> Vec<String> {
    let suffix = owner.map_or(String::new(), |owner| format!(" of {owner}"));
    let mut labels: Vec<String> = model
        .eta_ids
        .iter()
        .map(|id| format!("{}{suffix}", id.0))
        .collect();
    if let Some(block) = &model.occasion_block {
        for group in 0..occasion_groups {
            labels.extend(
                block
                    .kappa_ids
                    .iter()
                    .map(|id| format!("{}[occasion group {group}]{suffix}", id.0)),
            );
        }
    }
    if let Some(block) = &model.period_block {
        for group in 0..period_groups {
            labels.extend(
                block
                    .kappa_ids
                    .iter()
                    .map(|id| format!("{}[period group {group}]{suffix}", id.0)),
            );
        }
    }
    labels
}

/// Every Laplace block of an occasion-aware population evaluation: one per evaluated subject,
/// its joint `[eta; kappa; period]` Hessian recomputed at the reported mode. A subject whose
/// reported log-determinant came from another matrix (a composed treatment's truncated arrow or
/// its structurally marginalised problem) will not match the recomputed one; the audit reports
/// that as a block it did not audit.
pub fn occasion_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    evaluation: &OccasionPopulationEvaluation,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Vec<BlockCurvature> {
    let subjects: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let evaluated: Vec<_> = evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(evaluation) => Some(evaluation.as_ref()),
            OccasionSubjectOutcome::Failed(_) => None,
        })
        .collect();
    mantra_exec::map(
        mantra_exec::Axis::Subject,
        &evaluated,
        |subject_evaluation| {
            let recomputed = subjects
                .get(&subject_evaluation.subject)
                .ok_or_else(|| {
                    MantraError::Validation("the subject is not in the population".into())
                })
                .and_then(|subject| {
                    let (schedule, period_schedule) =
                        build_subject_schedules_with_period(model, subject)?;
                    let labels = occasion_latent_labels(
                        model,
                        schedule.group_count(),
                        period_schedule
                            .as_ref()
                            .map_or(0, SubjectPeriodSchedule::group_count),
                        None,
                    );
                    let curvature = occasion_mode_curvature(
                        model,
                        subject,
                        &schedule,
                        period_schedule.as_ref(),
                        &subject_evaluation.mode,
                        generic_ode_solver,
                    )?;
                    Ok((labels, curvature))
                });
            let (coordinate_labels, outcome) = match recomputed {
                Ok((labels, curvature)) => (labels, Ok(curvature)),
                Err(error) => (Vec::new(), Err(error.to_string())),
            };
            BlockCurvature {
                block: subject_evaluation.subject.0.clone(),
                class: None,
                reported_log_determinant: subject_evaluation.hessian_log_determinant,
                coordinate_labels,
                outcome,
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audited(
        eigenvalues: &[f64],
        recomputed: Option<f64>,
        reported: Option<f64>,
    ) -> BlockCurvature {
        BlockCurvature {
            block: "s1".into(),
            class: None,
            reported_log_determinant: reported,
            coordinate_labels: (0..eigenvalues.len()).map(|i| format!("ETA{i}")).collect(),
            outcome: Ok(ModeCurvature {
                curvature: PriorWhitenedCurvature {
                    eigenvalues: eigenvalues.to_vec(),
                    widest_direction: vec![1.0; eigenvalues.len()],
                },
                hessian_log_determinant: recomputed,
                coordinates: (0..eigenvalues.len()).collect(),
            }),
        }
    }

    /// One rule for every reader of a block's conditional Hessian (issue #346): its own factor
    /// decides positive definiteness before any eigenvalue or reported log-determinant is read, a
    /// different matrix is not audited, and the flag is strictly below the threshold.
    #[test]
    fn a_block_verdict_reads_the_factor_then_the_matrix_then_the_threshold() {
        let failed = BlockCurvature {
            outcome: Err("mode search failed".into()),
            ..audited(&[1.0], Some(0.0), None)
        };
        assert_eq!(
            failed.verdict(0.3),
            BlockAuditVerdict::NotAudited {
                reason: NotAuditedReason::HessianRecomputeFailed,
                detail: "mode search failed".into(),
            }
        );
        // No factor: not positive definite whatever its eigenvalue and reported log-determinant.
        assert!(matches!(
            audited(&[1e-17, 2.0], None, Some(5.0)).verdict(0.3),
            BlockAuditVerdict::NotPositiveDefinite(_)
        ));
        assert!(matches!(
            audited(&[0.9], Some(1.0), Some(1.0 + 2e-9)).verdict(0.3),
            BlockAuditVerdict::NotAudited {
                reason: NotAuditedReason::LogDeterminantMismatch,
                ..
            }
        ));
        // Within the relative tolerance, and with nothing reported, the matrix is the block's.
        assert!(matches!(
            audited(&[0.9], Some(1e3), Some(1e3 + 1e-7)).verdict(0.3),
            BlockAuditVerdict::Clear(_)
        ));
        assert!(matches!(
            audited(&[0.29], Some(1.0), None).verdict(0.3),
            BlockAuditVerdict::NearlySingular(_)
        ));
        assert!(matches!(
            audited(&[0.3], Some(1.0), None).verdict(0.3),
            BlockAuditVerdict::Clear(_)
        ));
        // A block with no latent coordinate left has nothing to curve.
        assert!(matches!(
            audited(&[], Some(0.0), None).verdict(0.3),
            BlockAuditVerdict::Clear(_)
        ));
    }

    fn block(offset: usize, covariance: &[Vec<f64>]) -> PriorBlock {
        PriorBlock {
            offset,
            covariance_lower: cholesky(covariance).unwrap(),
        }
    }

    fn inverse_2x2(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        vec![
            vec![m[1][1] / det, -m[0][1] / det],
            vec![-m[1][0] / det, m[0][0] / det],
        ]
    }

    /// With no data the Hessian is the prior precision, and every whitened eigenvalue is one —
    /// for a correlated prior too. `L H L^T` (the wrong orientation) gives 0.33 and 3.03 here.
    #[test]
    fn prior_precision_alone_is_the_identity() {
        let omega = vec![vec![0.5, 0.36], vec![0.36, 0.4]];
        let curvature =
            prior_whitened_curvature(&inverse_2x2(&omega), &[block(0, &omega)]).unwrap();
        for value in &curvature.eigenvalues {
            assert!((value - 1.0).abs() < 1e-12, "{:?}", curvature.eigenvalues);
        }
        assert!(curvature.log_determinant().unwrap().abs() < 1e-12);
    }

    /// `H = Omega^-1 + J` with `J = j e_1 e_1^T`: the whitened data term is rank one with the
    /// single eigenvalue `j * Omega_11`, so the spectrum is `{1, 1 + j * Omega_11}` whatever the
    /// correlation. For `j = -1.6` the un-whitened Hessian's smallest eigenvalue is 0.26,
    /// whitening by the diagonal of Omega alone gives 0.12, and `L H L^T` gives 0.098.
    #[test]
    fn rank_one_data_term_against_a_correlated_prior() {
        let omega = vec![vec![0.5, 0.36], vec![0.36, 0.4]];
        for (j, expected) in [(-1.6, [0.2, 1.0]), (3.0, [1.0, 2.5])] {
            let mut hessian = inverse_2x2(&omega);
            hessian[0][0] += j;
            let curvature = prior_whitened_curvature(&hessian, &[block(0, &omega)]).unwrap();
            assert!((curvature.eigenvalues[0] - expected[0]).abs() < 1e-12);
            assert!((curvature.eigenvalues[1] - expected[1]).abs() < 1e-12);
        }
    }

    /// The widest direction is the eta displacement of one prior standard deviation along the
    /// smallest eigenvalue: `d^T Omega^-1 d = 1`, and `d^T H d` is that eigenvalue.
    #[test]
    fn widest_direction_is_one_prior_standard_deviation_long() {
        let omega = vec![vec![0.5, 0.36], vec![0.36, 0.4]];
        let precision = inverse_2x2(&omega);
        let mut hessian = precision.clone();
        hessian[0][0] -= 1.6;
        let curvature = prior_whitened_curvature(&hessian, &[block(0, &omega)]).unwrap();
        let d = &curvature.widest_direction;
        let form = |m: &[Vec<f64>]| -> f64 {
            (0..2)
                .map(|i| (0..2).map(|j| d[i] * m[i][j] * d[j]).sum::<f64>())
                .sum()
        };
        assert!((form(&precision) - 1.0).abs() < 1e-12);
        assert!((form(&hessian) - curvature.smallest()).abs() < 1e-12);
        assert!(
            d.iter()
                .fold(0.0_f64, |b, v| if v.abs() > b.abs() { *v } else { b })
                > 0.0
        );
    }

    /// An indefinite Hessian is reported as measured, never clamped or refused.
    #[test]
    fn indefinite_hessian_reports_a_non_positive_eigenvalue() {
        let omega = vec![vec![0.25]];
        let curvature = prior_whitened_curvature(&[vec![-2.0]], &[block(0, &omega)]).unwrap();
        assert!((curvature.smallest() + 0.5).abs() < 1e-12);
        assert!(curvature.log_determinant().is_none());
    }

    /// Two prior blocks whiten their own coordinates: a joint `[kappa; eta]` Hessian equal to
    /// the block prior precision plus a coupling `c` between the two has the spectrum
    /// `1 -+ c * sd_kappa * sd_eta`. Whitening both by one block's factor would not.
    #[test]
    fn block_diagonal_prior_whitens_each_block_by_its_own_factor() {
        let (kappa_variance, eta_variance, coupling) = (4.0, 0.09, 0.5);
        let hessian = vec![
            vec![1.0 / kappa_variance, coupling],
            vec![coupling, 1.0 / eta_variance],
        ];
        let prior = [
            block(0, &[vec![kappa_variance]]),
            block(1, &[vec![eta_variance]]),
        ];
        let curvature = prior_whitened_curvature(&hessian, &prior).unwrap();
        let shift = coupling * (kappa_variance * eta_variance).sqrt();
        assert!((curvature.eigenvalues[0] - (1.0 - shift)).abs() < 1e-12);
        assert!((curvature.eigenvalues[1] - (1.0 + shift)).abs() < 1e-12);
    }

    /// A linear change of latent coordinates `z = A u` leaves the spectrum unchanged:
    /// `H_u = A^T H A`, `Sigma_u = A^-1 Sigma A^-T`.
    #[test]
    fn spectrum_is_invariant_to_a_linear_change_of_chart() {
        let omega = vec![vec![0.5, 0.36], vec![0.36, 0.4]];
        let mut hessian = inverse_2x2(&omega);
        hessian[0][0] -= 1.6;
        hessian[1][1] += 0.7;
        let a = [[2.0, 0.3], [-0.4, 0.5]];
        let a_inverse = inverse_2x2(&[a[0].to_vec(), a[1].to_vec()]);
        let mut hessian_u = vec![vec![0.0; 2]; 2];
        let mut omega_u = vec![vec![0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..2 {
                        hessian_u[i][j] += a[k][i] * hessian[k][l] * a[l][j];
                        omega_u[i][j] += a_inverse[i][k] * omega[k][l] * a_inverse[j][l];
                    }
                }
            }
        }
        let original = prior_whitened_curvature(&hessian, &[block(0, &omega)]).unwrap();
        let changed = prior_whitened_curvature(&hessian_u, &[block(0, &omega_u)]).unwrap();
        for (left, right) in original.eigenvalues.iter().zip(&changed.eigenvalues) {
            assert!((left - right).abs() < 1e-12);
        }
    }

    /// A prior with one variance of 4e20 beside one of 0.04, the state a diverging fit leaves
    /// `Omega` in. With `J = [[a, c], [c, b]]` and a diagonal prior the whitened matrix is
    /// `[[1 + w1 a, sqrt(w1 w2) c], [.., 1 + w2 b]]`, whose smallest eigenvalue is its
    /// determinant over its largest: about `1 + w1 (a - c^2 / b)`, 1.72 here. Decomposing that
    /// matrix as formed has an absolute error near `eps * 4e20`, so it returns noise of either
    /// sign for it, and a positive definite Hessian would read as indefinite.
    #[test]
    fn an_ill_conditioned_prior_does_not_lose_the_small_eigenvalue() {
        let (w1, w2, a, b, c) = (0.04_f64, 4e20_f64, 50.0_f64, 2.0_f64, 8.0_f64);
        let hessian = vec![vec![1.0 / w1 + a, c], vec![c, 1.0 / w2 + b]];
        let determinant = 1.0 + w1 * a + w2 * b + w1 * w2 * (a * b - c * c);
        let trace = 2.0 + w1 * a + w2 * b;
        let largest = 0.5 * (trace + (trace * trace - 4.0 * determinant).sqrt());
        let expected = determinant / largest;
        assert!((expected - (1.0 + w1 * (a - c * c / b))).abs() < 1e-9);
        let curvature =
            prior_whitened_curvature(&hessian, &[block(0, &[vec![w1, 0.0], vec![0.0, w2]])])
                .unwrap();
        assert!(
            (curvature.smallest() - expected).abs() < 1e-9 * expected,
            "{} vs {expected}",
            curvature.smallest()
        );
        // The widest direction is the well-informed effect's, one prior standard deviation long
        // to within the coupling.
        assert!((curvature.widest_direction[0] - w1.sqrt()).abs() < 1e-6);
    }

    /// A Hessian that has a Cholesky factor has a positive whitened spectrum whatever the prior:
    /// here the three-effect covariance of a diverged fit (condition 5e21) against a Hessian of
    /// ordinary size.
    #[test]
    fn a_hessian_with_a_cholesky_factor_is_never_reported_indefinite() {
        let omega = vec![
            vec![
                0.03847858168682883,
                0.03687639630123589,
                -0.025854619550819344,
            ],
            vec![
                0.03687639630123589,
                1.9964643675877766e20,
                -100684609490.53549,
            ],
            vec![
                -0.025854619550819344,
                -100684609490.53549,
                78374.23262463753,
            ],
        ];
        let hessian = vec![
            vec![260.0, 31.0, -4.0],
            vec![31.0, 180.0, 22.0],
            vec![-4.0, 22.0, 95.0],
        ];
        assert!(cholesky(&hessian).is_ok());
        let curvature = prior_whitened_curvature(&hessian, &[block(0, &omega)]).unwrap();
        assert!(curvature.eigenvalues.iter().all(|value| *value > 0.0));
        // The first effect's own direction: `H_11 - H_1r H_rr^-1 H_r1` times its prior variance,
        // up to its (1e-11) correlation with the others.
        // With `h = (31, -4)` and `H_rr = [[180, 22], [22, 95]]`, `h H_rr^-1 h^T` is
        // `(95 * 31^2 + 180 * 4^2 + 2 * 22 * 31 * 4) / det H_rr`.
        let schur = 260.0
            - (95.0 * 31.0 * 31.0 + 180.0 * 4.0 * 4.0 + 2.0 * 22.0 * 31.0 * 4.0)
                / (180.0 * 95.0 - 22.0 * 22.0);
        let expected = schur * omega[0][0];
        assert!(
            (curvature.smallest() - expected).abs() < 1e-6 * expected,
            "{} vs {expected}",
            curvature.smallest()
        );
    }

    #[test]
    fn prior_blocks_that_do_not_tile_the_hessian_are_refused() {
        let hessian = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let one = [vec![1.0]];
        for prior in [
            vec![block(0, &one)],
            vec![block(1, &one)],
            vec![block(0, &one), block(0, &one)],
            vec![block(0, &one), block(1, &one), block(2, &one)],
        ] {
            assert!(prior_whitened_curvature(&hessian, &prior).is_err());
        }
    }
}
