//! The first-order (FO) marginal law of a subject's observations and its Fisher-Rao information
//! (issue #49).
//!
//! Linearizing the observation model in the random effects at `eta = 0` gives, per subject, the
//! Gaussian law of the observed records
//!
//! ```text
//! y ~ N(mu, V),  mu = f(theta, 0),  V = J Omega J^T + diag(Var(y | mu)),  J = d f / d eta at 0
//! ```
//!
//! (on the log scale of the observation for a log-normal residual, `mu = ln f`, `J = (d f / d eta) / f`,
//! where the law is the FO law of `ln y`; a Fisher information does not depend on a fixed
//! transform of the observation). The FO law is a named approximation of the marginal law, not the
//! Laplace marginal a fit's objective uses.
//!
//! The Fisher-Rao information of that law over `theta = [fixed; residual; omega_log_cholesky]`
//! (the population closures' own layout and labels) is
//!
//! ```text
//! F_ab = d_a mu^T V^-1 d_b mu + 1/2 tr(V^-1 d_a V V^-1 d_b V)
//! ```
//!
//! summed over subjects. `full` keeps every term, including the dependence of `V` on the fixed
//! effects through `J` and through the residual variance of the mean; `block_diagonal` drops that
//! dependence from the fixed-effect block and zeroes the fixed-effect/variance cross block — the
//! "reduced" FIM of the population-design literature, a distinct quantity, never a silent
//! simplification of the full one. Every derivative is exact (forward-mode second-order
//! sensitivities and closed-form residual variances); nothing is differenced.
//!
//! The residual term of `V` is the observation's variance `Var(y | mu)`. The Omega and residual
//! expected-information blocks a fit's metric uses (`subject_linearization` in this crate) put
//! `1 / fisher_weight` there instead, a working variance that differs from `Var(y | mu)` wherever the
//! variance depends on the mean (proportional, combined, power, combined-SD error); the two are
//! different quantities and neither is read for the other.
//!
//! [`first_order_marginal_law`] is the law alone (mean and covariance, no derivatives), on every
//! plan whose random effects are subject- or occasion-level; it is the one builder of the FO law
//! in the workspace (model screening's marginal-law separation reads it too).

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::PredictionRecordState;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError, RuntimePolicy};
use mantra_types::{math, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, factorization_status, observation_model_label, subject_axis, zero_matrix,
    InformationDecomposition, InformationKind, InformationMatrix, SubjectInformationContribution,
    SubjectLevelInformation,
};

/// Which terms of the FO Fisher-Rao information are kept.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderInformationVariant {
    /// Every term of the Gaussian law's Fisher information.
    #[default]
    Full,
    /// The fixed-effect block without the dependence of `V` on the fixed effects, and no
    /// fixed-effect/variance cross block (the population-design literature's "reduced" FIM).
    BlockDiagonal,
}

impl FirstOrderInformationVariant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::BlockDiagonal => "block_diagonal",
        }
    }
}

/// Records of a subject the FO law leaves out, by state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FirstOrderSkippedRecords {
    pub censored: u64,
    pub missing: u64,
    pub excluded: u64,
    pub aggregate: u64,
}

/// One subject's FO marginal law over its observed records.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstOrderMarginalLaw {
    /// `(source_row, endpoint)` of each observed record, in record order.
    pub keys: Vec<(usize, usize)>,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub skipped: FirstOrderSkippedRecords,
}

/// Why a subject has no FO law. The `code` of each is stable (a report reads it).
#[derive(Debug, Clone, PartialEq)]
pub enum FirstOrderLawError {
    CovariateBinding(String),
    OccasionSchedule(String),
    SubjectSimulation(String),
    ZeroOrNonfiniteVariance { row: usize, subject: SubjectId },
}

impl std::fmt::Display for FirstOrderLawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CovariateBinding(e) => write!(f, "covariate_binding_failed: {e}"),
            Self::OccasionSchedule(e) => write!(f, "occasion_schedule_failed: {e}"),
            Self::SubjectSimulation(e) => write!(f, "subject_simulation_failed: {e}"),
            Self::ZeroOrNonfiniteVariance { row, subject } => {
                write!(f, "zero_or_nonfinite_variance: row {row} of {}", subject.0)
            }
        }
    }
}

/// The scale an endpoint's FO law is stated on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LawScale {
    /// The observation itself (the built-in normal family).
    Natural,
    /// The log of the observation (a log-normal residual).
    Log,
}

pub(crate) fn law_scale(residual: &ResidualError) -> Option<LawScale> {
    match residual {
        ResidualError::Additive { .. }
        | ResidualError::Proportional { .. }
        | ResidualError::Combined { .. }
        | ResidualError::Power { .. }
        | ResidualError::CombinedSd { .. } => Some(LawScale::Natural),
        ResidualError::LogNormal { .. } => Some(LawScale::Log),
        ResidualError::Custom(_) => None,
    }
}

/// The pieces of one subject's FO marginal law before they are assembled (issue #488): what a
/// reader that whitens records by the law, rather than scoring them under it, needs.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstOrderLawComponents {
    /// `(source_row, endpoint)` of each observed record, in record order.
    pub keys: Vec<(usize, usize)>,
    /// `mu`, on each record's law scale (`ln f` for a log-normal residual).
    pub mean: Vec<f64>,
    /// Whether the record's law is stated on the log of the observation.
    pub log_scale: Vec<bool>,
    /// `J = d mu / d latent` at zero, one row per record over the subject's latent vector.
    pub jacobian: Vec<Vec<f64>>,
    /// `Var(y | mu)` per record, the diagonal `R`.
    pub variance: Vec<f64>,
    /// The prior covariance `P` of the latent vector (`Omega`, with `Pi` per occasion group).
    pub prior: Vec<Vec<f64>>,
    pub skipped: FirstOrderSkippedRecords,
}

impl FirstOrderLawComponents {
    /// `V = J P J^T + diag(Var)`, by the one linearized-covariance builder.
    pub fn covariance(&self) -> Vec<Vec<f64>> {
        crate::linearization::linearized_covariance(&self.jacobian, &self.prior, &self.variance)
    }
}

/// The FO marginal law of `subject`'s observed records under `plan`: the mean at the zero latent
/// vector, and `J P J^T + diag(Var(y | mu))` with `J` the latent Jacobian at zero and `P` its prior
/// covariance (`Omega`, and on an occasion-level plan `Omega` and `Pi` once per occasion group of
/// the subject's schedule). Records whose residual is a log-normal one are stated on the log scale.
/// Censored, missing, excluded and aggregate records are left out and counted. The caller decides
/// which residual families and plan levels it accepts; a `custom` likelihood record is never given
/// a law (its variance is not a Gaussian one) and is reported as a simulation failure naming it.
pub fn first_order_marginal_law(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> std::result::Result<FirstOrderMarginalLaw, FirstOrderLawError> {
    let components = first_order_law_components(plan, subject, solver)?;
    let covariance = components.covariance();
    Ok(FirstOrderMarginalLaw {
        keys: components.keys,
        mean: components.mean,
        covariance,
        skipped: components.skipped,
    })
}

/// [`first_order_marginal_law`]'s pieces before the covariance is assembled: the same records,
/// scales, refusals and counts.
#[allow(clippy::needless_range_loop)]
pub fn first_order_law_components(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> std::result::Result<FirstOrderLawComponents, FirstOrderLawError> {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)
        .map_err(|e| FirstOrderLawError::CovariateBinding(e.to_string()))?;
    let plan = bound.as_ref().unwrap_or(plan);
    let q = plan.eta_ids.len();
    let (rows, prior): (Vec<(mantra_engine::Prediction, Vec<f64>)>, Vec<Vec<f64>>) = match &plan
        .occasion_block
    {
        Some(block) => {
            let schedule = block
                .observed_rule("the first-order marginal law")
                .and_then(|rule| mantra_engine::occasions::build_subject_schedule(rule, subject))
                .map_err(|e| FirstOrderLawError::OccasionSchedule(e.to_string()))?;
            let r = block.kappa_ids.len();
            let groups = schedule.groups.len();
            let latent = vec![0.0; q + r * groups];
            let joint =
                    mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_joint_sensitivities(
                        plan, subject, &schedule, &latent, solver,
                    )
                    .map_err(|e| FirstOrderLawError::SubjectSimulation(e.to_string()))?;
            let n = q + r * groups;
            let mut prior = vec![vec![0.0; n]; n];
            for a in 0..q {
                for b in 0..q {
                    prior[a][b] = plan.omega[a][b];
                }
            }
            for g in 0..groups {
                let base = q + r * g;
                for a in 0..r {
                    for b in 0..r {
                        prior[base + a][base + b] = block.pi[a][b];
                    }
                }
            }
            (
                joint
                    .into_iter()
                    .map(|j| (j.prediction, j.latent_gradient))
                    .collect(),
                prior,
            )
        }
        None => {
            let eta = vec![0.0; q];
            let sensitivities =
                mantra_engine::eta_first_order_sensitivities(plan, subject, &eta, solver)
                    .map_err(|e| FirstOrderLawError::SubjectSimulation(e.to_string()))?;
            (
                sensitivities
                    .into_iter()
                    .map(|s| (s.prediction, s.eta_derivatives))
                    .collect(),
                plan.omega.clone(),
            )
        }
    };
    let mut skipped = FirstOrderSkippedRecords::default();
    let mut keys = Vec::new();
    let mut mean = Vec::new();
    let mut log_scale = Vec::new();
    let mut jacobian: Vec<Vec<f64>> = Vec::new();
    let mut variance = Vec::new();
    for (p, gradient) in &rows {
        match p.record_state {
            PredictionRecordState::Observed => {}
            PredictionRecordState::Censored => {
                skipped.censored += 1;
                continue;
            }
            PredictionRecordState::Missing => {
                skipped.missing += 1;
                continue;
            }
            PredictionRecordState::Excluded => {
                skipped.excluded += 1;
                continue;
            }
            PredictionRecordState::Aggregate => {
                skipped.aggregate += 1;
                continue;
            }
        }
        let residual = plan.endpoint_residual(p.endpoint);
        let scale = law_scale(residual).ok_or_else(|| {
            FirstOrderLawError::SubjectSimulation(format!(
                "row {} of {} has a custom likelihood, which has no first-order Gaussian law",
                p.source_row, subject.subject.0
            ))
        })?;
        let (m, row, v) = match scale {
            LawScale::Natural => (
                p.prediction,
                gradient.clone(),
                residual.variance(p.prediction, p.lag),
            ),
            LawScale::Log => {
                let f = p.prediction;
                if !(f > 0.0 && f.is_finite()) {
                    return Err(FirstOrderLawError::ZeroOrNonfiniteVariance {
                        row: p.source_row,
                        subject: subject.subject.clone(),
                    });
                }
                (
                    math::ln(f),
                    gradient.iter().map(|g| g / f).collect(),
                    residual.variance(f, p.lag),
                )
            }
        };
        if !(v > 0.0 && v.is_finite() && m.is_finite()) {
            return Err(FirstOrderLawError::ZeroOrNonfiniteVariance {
                row: p.source_row,
                subject: subject.subject.clone(),
            });
        }
        keys.push((p.source_row, p.endpoint));
        mean.push(m);
        log_scale.push(scale == LawScale::Log);
        jacobian.push(row);
        variance.push(v);
    }
    Ok(FirstOrderLawComponents {
        keys,
        mean,
        log_scale,
        jacobian,
        variance,
        prior,
        skipped,
    })
}

// ---------------------------------------------------------------------------------------------
// The information, generic over a scalar so that its derivative in one record's time is the same
// code run on a dual number.
// ---------------------------------------------------------------------------------------------

/// The arithmetic the FO information is written in: `f64`, and [`Tangent`] for its directional
/// derivative.
pub(crate) trait Real:
    Copy
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    fn constant(value: f64) -> Self;
    fn value(self) -> f64;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;
    fn exp(self) -> Self;
    fn abs(self) -> Self {
        if self.value() < 0.0 {
            -self
        } else {
            self
        }
    }
    fn signum(self) -> f64 {
        self.value().signum()
    }
    /// Zero with every derivative it carries: a term multiplied by it is zero in every slot.
    fn is_exact_zero(self) -> bool;
}

impl Real for f64 {
    fn constant(value: f64) -> Self {
        value
    }
    fn value(self) -> f64 {
        self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn ln(self) -> Self {
        math::ln(self)
    }
    fn exp(self) -> Self {
        math::exp(self)
    }
    fn is_exact_zero(self) -> bool {
        self == 0.0
    }
}

/// A value and its derivative along one direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tangent {
    pub v: f64,
    pub d: f64,
}

impl std::ops::Add for Tangent {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
}
impl std::ops::Sub for Tangent {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }
}
impl std::ops::Mul for Tangent {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        }
    }
}
impl std::ops::Div for Tangent {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        Self {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        }
    }
}
impl std::ops::Neg for Tangent {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }
}
impl Real for Tangent {
    fn constant(value: f64) -> Self {
        Self { v: value, d: 0.0 }
    }
    fn value(self) -> f64 {
        self.v
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            d: self.d / (2.0 * s),
        }
    }
    fn ln(self) -> Self {
        Self {
            v: math::ln(self.v),
            d: self.d / self.v,
        }
    }
    fn exp(self) -> Self {
        let e = math::exp(self.v);
        Self {
            v: e,
            d: self.d * e,
        }
    }
    fn is_exact_zero(self) -> bool {
        self.v == 0.0 && self.d == 0.0
    }
}

/// `(Var, d Var / d prediction, [d Var / d scale_s])` of a natural-scale residual at `f`, scales in
/// the residual's own declared order (`ResidualError::scale_value`'s indices).
fn natural_variance<S: Real>(residual: &ResidualError, f: S) -> (S, S, Vec<S>) {
    let c = S::constant;
    match *residual {
        ResidualError::Additive { sigma_add } => {
            (c(sigma_add * sigma_add), c(0.0), vec![c(2.0 * sigma_add)])
        }
        ResidualError::Proportional { sigma_prop } => (
            c(sigma_prop * sigma_prop) * f * f,
            c(2.0 * sigma_prop * sigma_prop) * f,
            vec![c(2.0 * sigma_prop) * f * f],
        ),
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => (
            c(sigma_add * sigma_add) + c(sigma_prop * sigma_prop) * f * f,
            c(2.0 * sigma_prop * sigma_prop) * f,
            vec![c(2.0 * sigma_add), c(2.0 * sigma_prop) * f * f],
        ),
        ResidualError::Power { sigma_prop, power } => {
            let ln_a = f.abs().ln();
            let a2k = (c(2.0 * power) * ln_a).exp();
            let var = c(sigma_prop * sigma_prop) * a2k;
            (
                var,
                c(2.0 * power) * var / f,
                vec![c(2.0 * sigma_prop) * a2k, c(2.0) * ln_a * var],
            )
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let sd = c(sigma_add) + c(sigma_prop) * f.abs();
            (
                sd * sd,
                c(2.0 * sigma_prop * f.signum()) * sd,
                vec![c(2.0) * sd, c(2.0) * sd * f.abs()],
            )
        }
        ResidualError::LogNormal { sigma_log } => {
            (c(sigma_log * sigma_log), c(0.0), vec![c(2.0 * sigma_log)])
        }
        ResidualError::Custom(_) => unreachable!("a custom likelihood has no first-order law"),
    }
}

/// The plan shapes the FO Fisher-Rao information is defined on, refused by name otherwise.
pub(crate) fn require_first_order_information(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    require_first_order_law(model, entry_point, false)
}

/// [`require_first_order_information`], admitting where `at_zero` what the first-order Gaussian law
/// at `eta = 0` covers beyond it: an occasion-level (and period-level) block (issue #315), every
/// kappa linearized at zero too, and (issue #494) lumped occasion effects, continuous FREM
/// covariates, free `omega` and `sigma` reads and an exact process-noise law
/// (`first_order_extensions`). A group level is read in the plan's single-level form alone, whose
/// subjects are its groups: its law couples the subjects of a group.
pub(crate) fn require_first_order_law(
    model: &ExecutableModelPlan,
    entry_point: &str,
    at_zero: bool,
) -> Result<()> {
    if at_zero && !model.free_omega_sigma_reads().is_empty() {
        // Refused beside a mixture, another level or lumped effects, whose passes hold a read.
        mantra_engine::reject_free_omega_sigma_reads(model, entry_point)?;
    } else {
        mantra_engine::reject_population_mixture_for_information(model, entry_point)?;
    }
    if !at_zero {
        mantra_engine::reject_occasion_level_random_effects(model, entry_point)?;
        mantra_engine::reject_iov_lumped(model, entry_point)?;
        // A FREM plan's covariate density is no term of these laws, and its covariate coordinates
        // are no rows of their layout (issue #305).
        mantra_engine::reject_frem_covariate_density(model, entry_point)?;
    }
    mantra_engine::reject_group_level_random_effects(model, entry_point)?;
    mantra_engine::reject_residual_effect_bindings(model, entry_point)?;
    if model.uses_observed_lag() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: an observed-lag likelihood conditions each record on the previous \
             observation, which the first-order Gaussian law of the records does not"
        )));
    }
    if let (true, Some(noise)) = (at_zero, model.process_noise()) {
        noise.require_exact(entry_point)?;
        let beside = if model.occasion_block.is_some() || !model.iov_lumped.is_empty() {
            Some("occasion effects")
        } else if !model.free_omega_sigma_reads().is_empty() {
            Some("a free omega or sigma read")
        } else {
            None
        };
        return match beside {
            None => Ok(()),
            Some(feature) => Err(MantraError::Unsupported(format!(
                "{entry_point} does not take process noise beside {feature}: the records' \
                 covariance given the effects is not differentiated through it"
            ))),
        };
    }
    for endpoint in 0..model.endpoint_count() {
        if law_scale(model.endpoint_residual(endpoint)).is_none() {
            return Err(MantraError::Unsupported(format!(
                "{entry_point}: endpoint {} has a custom likelihood; the first-order law is a \
                 normal density of the records, whose mean and variance it reads from the built-in \
                 normal family or the log-normal residual, and this likelihood states neither. \
                 `rtr` and the other marginal optimizers fit it",
                model.model.endpoints[endpoint].id.0
            )));
        }
    }
    Ok(())
}

/// One observed record's prediction jets at `eta = 0` over the joint `[fixed (every declared);
/// eta]` coordinate, and its endpoint.
#[derive(Debug, Clone)]
pub(crate) struct RecordJets<S> {
    pub(crate) source_row: usize,
    pub(crate) endpoint: usize,
    /// The record's observed value (`None` only on a record that is not observed).
    pub(crate) observation: Option<f64>,
    pub(crate) value: S,
    gradient: Vec<S>,
    /// Only the `fixed x eta` block is read.
    hessian: Vec<Vec<S>>,
}

impl RecordJets<f64> {
    /// `d2 f / d fixed_i d eta`, the fixed parameter by its position in the whole declared list.
    pub(crate) fn fixed_eta_row(&self, i: usize, p_full: usize) -> Vec<f64> {
        self.hessian[i][p_full..].to_vec()
    }
}

/// One record's contribution to a linearized law and its derivatives over
/// `[fixed; residual; omega]`.
pub(crate) struct RecordTerms<S> {
    /// The law's mean on its own scale: `f` (or `ln f`) at `eta = 0`, and `g(eta_hat) - J eta_hat`
    /// for a law linearized at the conditional mode.
    pub(crate) mean: S,
    /// `d mean / d theta_a` over every coordinate (only the fixed effects at `eta = 0`).
    pub(crate) dmu: Vec<S>,
    pub(crate) j: Vec<S>,
    /// `d J / d theta_a` per coordinate, `None` where it is identically zero (every coordinate but
    /// the fixed effects at `eta = 0`).
    pub(crate) dj: Vec<Option<Vec<S>>>,
    pub(crate) var: S,
    /// `d Var / d theta_a` over every coordinate.
    pub(crate) dvar: Vec<S>,
}

/// Where a record's law is linearized when that is the subject's conditional mode (issue #222):
/// the mode, its total derivative `S = d eta_hat / d theta` over the law's coordinates (`q x d`),
/// and the record's jets at `eta = 0`, where the residual variance is read (the population
/// prediction, the no-interaction convention).
pub(crate) struct ModeLinearization<'a, S> {
    pub(crate) eta_hat: &'a [f64],
    pub(crate) sensitivity: &'a [Vec<f64>],
    pub(crate) population: &'a RecordJets<S>,
}

/// The coordinate layout of the FO information on one plan.
pub(crate) struct Layout {
    p_full: usize,
    /// The width of `omega`: the random effects, and a FREM plan's covariate coordinates after them.
    pub(crate) q: usize,
    pub(crate) free_fixed: Vec<usize>,
    pub(crate) free_residual: Vec<usize>,
    /// Each residual slot's row over the free residual coordinates where the plan relates residual
    /// parameters (issue #98); empty otherwise, and every slot then reads its own chart.
    pub(crate) slot_rows: Vec<Vec<(usize, f64)>>,
    chart: Vec<(f64, f64, f64, f64)>,
    /// Omega, or a FREM plan's joint covariance of effects and covariate coordinates (issue #494).
    omega: Vec<Vec<f64>>,
    /// Per Omega coordinate, then per FREM coordinate.
    omega_derivatives: Vec<Vec<Vec<f64>>>,
    /// The free FREM covariate means' coordinates.
    pub(crate) covariate_means: std::ops::Range<usize>,
    /// The occasion tier (issue #315): Pi, and `d Pi / d c` per Pi log-Cholesky coordinate,
    /// after Omega's in the layout; empty on a plan without an occasion block.
    pi: Vec<Vec<f64>>,
    pi_derivatives: Vec<Vec<Vec<f64>>>,
    /// The period tier: Rho and its derivatives, after Pi's; empty without a period block.
    rho: Vec<Vec<f64>>,
    rho_derivatives: Vec<Vec<Vec<f64>>>,
    pub(crate) dimension: usize,
}

/// How many occasion and period groups a subject's latent vector holds after its `eta`
/// (issue #315): `[eta; kappa_0; ...; kappa_{K-1}; rho_0; ...; rho_{M-1}]`. Zero for a subject of a
/// single-level plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LatentTiers {
    pub(crate) occasions: usize,
    pub(crate) periods: usize,
}

impl Layout {
    pub(crate) fn of(plan: &ExecutableModelPlan) -> Result<Self> {
        let free_fixed = plan.free_fixed_indices();
        let free_residual = plan.free_residual_indices();
        let mut omega_derivatives = crate::omega_log_cholesky_natural_derivatives(plan)?;
        let (mut omega, mut q, mut covariate_means) =
            (plan.omega.clone(), plan.eta_dimension(), 0..0);
        if let Some(block) = plan.frem() {
            let first = free_fixed.len() + free_residual.len() + omega_derivatives.len();
            covariate_means = first..first + block.free_means().len();
            q += block.dimension();
            let joint =
                crate::first_order_extensions::joint_prior(plan, block, &omega_derivatives)?;
            omega = joint.covariance;
            omega_derivatives = joint.derivatives;
        }
        let (pi, pi_derivatives) = match &plan.occasion_block {
            Some(block) => (
                block.pi.clone(),
                crate::pi_log_cholesky_natural_derivatives(plan)?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        let (rho, rho_derivatives) = match &plan.period_block {
            Some(block) => (
                block.rho.clone(),
                crate::rho_log_cholesky_natural_derivatives(plan)?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        let dimension = free_fixed.len()
            + free_residual.len()
            + omega_derivatives.len()
            + pi_derivatives.len()
            + rho_derivatives.len();
        Ok(Self {
            p_full: plan.fixed_parameter_ids.len(),
            q,
            free_fixed,
            free_residual,
            chart: plan.residual_chart_derivatives(),
            slot_rows: if plan.residual_fold().is_empty() {
                Vec::new()
            } else {
                plan.residual_slot_rows()
            },
            omega,
            omega_derivatives,
            covariate_means,
            pi,
            pi_derivatives,
            rho,
            rho_derivatives,
            dimension,
        })
    }

    pub(crate) fn p(&self) -> usize {
        self.free_fixed.len()
    }

    /// `d sigma / d c` of a residual slot on its own chart.
    pub(crate) fn chart_rate(&self, slot: usize) -> f64 {
        self.chart[slot].0
    }
}

/// Why one record has no term in the FO law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RecordTermFailure {
    /// A log-normal record's prediction is not positive and finite.
    NonpositiveLogNormalPrediction { row: usize, value: f64 },
    /// The record's residual variance is not positive and finite.
    ZeroOrNonfiniteVariance { row: usize, value: f64 },
}

impl RecordTermFailure {
    pub(crate) fn row(&self) -> usize {
        match *self {
            Self::NonpositiveLogNormalPrediction { row, .. }
            | Self::ZeroOrNonfiniteVariance { row, .. } => row,
        }
    }

    /// Worded as the information has always worded it.
    pub(crate) fn message(&self, subject: &SubjectId) -> String {
        match *self {
            Self::NonpositiveLogNormalPrediction { row, value } => format!(
                "first-order Fisher-Rao information: row {row} of {} predicts {value}, which a \
                 log-normal law cannot take",
                subject.0
            ),
            Self::ZeroOrNonfiniteVariance { row, value } => format!(
                "first-order Fisher-Rao information: row {row} of {} has residual variance {value}",
                subject.0
            ),
        }
    }
}

pub(crate) fn record_terms<S: Real>(
    plan: &ExecutableModelPlan,
    layout: &Layout,
    jets: &RecordJets<S>,
    subject: &SubjectId,
) -> Result<RecordTerms<S>> {
    record_terms_checked(plan, layout, jets)
        .map_err(|failure| MantraError::Numerical(failure.message(subject)))
}

/// One record's terms at `eta = 0`, or the typed reason it has none.
pub(crate) fn record_terms_checked<S: Real>(
    plan: &ExecutableModelPlan,
    layout: &Layout,
    jets: &RecordJets<S>,
) -> std::result::Result<RecordTerms<S>, RecordTermFailure> {
    record_terms_at(plan, layout, jets, None)
}

/// One record's terms of the law linearized at `jets`' point: `eta = 0` (`mode` absent), or the
/// subject's conditional mode, whose movement with every coordinate enters `J` and the mean by
/// the chain rule (`dJ_a = J_theta_a + J_eta S_a`, `d mean_a = g_theta_a - dJ_a eta_hat`; the
/// `J S_a` of `g`'s own total derivative cancels the one of `J eta_hat`).
#[allow(clippy::needless_range_loop)]
pub(crate) fn record_terms_at<S: Real>(
    plan: &ExecutableModelPlan,
    layout: &Layout,
    jets: &RecordJets<S>,
    mode: Option<&ModeLinearization<'_, S>>,
) -> std::result::Result<RecordTerms<S>, RecordTermFailure> {
    let (p, p_full) = (layout.p(), layout.p_full);
    // The record's latent width: `eta` alone on a single-level plan, every occasion's and
    // period's kappa after it on an occasion-level one (issue #315).
    let q = jets.gradient.len() - p_full;
    let endpoint = &plan.endpoints[jets.endpoint];
    let residual = &endpoint.residual;
    let scale = law_scale(residual).expect("checked by require_first_order_information");
    let f = jets.value;
    let fixed_gradient: Vec<S> = layout
        .free_fixed
        .iter()
        .map(|&i| jets.gradient[i])
        .collect();
    let eta_gradient: Vec<S> = (0..q).map(|k| jets.gradient[p_full + k]).collect();
    let cross: Vec<Vec<S>> = layout
        .free_fixed
        .iter()
        .map(|&i| (0..q).map(|k| jets.hessian[i][p_full + k]).collect())
        .collect();
    let (mean, dmu, j, dj) = match scale {
        LawScale::Natural => (f, fixed_gradient.clone(), eta_gradient.clone(), cross),
        LawScale::Log => {
            if !(f.value() > 0.0 && f.value().is_finite()) {
                return Err(RecordTermFailure::NonpositiveLogNormalPrediction {
                    row: jets.source_row,
                    value: f.value(),
                });
            }
            let dmu: Vec<S> = fixed_gradient.iter().map(|&v| v / f).collect();
            let j: Vec<S> = eta_gradient.iter().map(|&v| v / f).collect();
            let dj: Vec<Vec<S>> = (0..p)
                .map(|a| {
                    (0..q)
                        .map(|k| cross[a][k] / f - fixed_gradient[a] * eta_gradient[k] / (f * f))
                        .collect()
                })
                .collect();
            (f.ln(), dmu, j, dj)
        }
    };
    let zero = S::constant(0.0);
    let d = layout.dimension;
    let (mean, dmu, dj, variance_jets) = match mode {
        None => {
            let mut dmu_row = vec![zero; d];
            dmu_row[..p].copy_from_slice(&dmu);
            let dj = (0..d)
                .map(|a| (a < p).then(|| dj[a].clone()))
                .collect::<Vec<_>>();
            (mean, dmu_row, dj, jets)
        }
        Some(mode) => {
            let eta_hessian = |k: usize, m: usize| -> S {
                let h = jets.hessian[p_full + k][p_full + m];
                match scale {
                    LawScale::Natural => h,
                    LawScale::Log => h / f - eta_gradient[k] * eta_gradient[m] / (f * f),
                }
            };
            let total_dj: Vec<Vec<S>> = (0..d)
                .map(|a| {
                    (0..q)
                        .map(|k| {
                            let own = if a < p { dj[a][k] } else { zero };
                            (0..q).fold(own, |acc, m| {
                                acc + eta_hessian(k, m) * S::constant(mode.sensitivity[m][a])
                            })
                        })
                        .collect()
                })
                .collect();
            let shift =
                |row: &[S]| (0..q).fold(zero, |acc, k| acc + row[k] * S::constant(mode.eta_hat[k]));
            let dmu_row: Vec<S> = (0..d)
                .map(|a| {
                    let own = if a < p { dmu[a] } else { zero };
                    own - shift(&total_dj[a])
                })
                .collect();
            (
                mean - shift(&j),
                dmu_row,
                total_dj.into_iter().map(Some).collect(),
                mode.population,
            )
        }
    };
    // The residual variance at the population prediction `f(theta, 0)` (the record's own jets
    // at `eta = 0`, or the population jets of a conditional linearization).
    let f0 = variance_jets.value;
    let f0_gradient: Vec<S> = layout
        .free_fixed
        .iter()
        .map(|&i| variance_jets.gradient[i])
        .collect();
    let (var, dvar_df, dvar_dscale) = natural_variance(residual, f0);
    if !(var.value() > 0.0 && var.value().is_finite()) {
        return Err(RecordTermFailure::ZeroOrNonfiniteVariance {
            row: jets.source_row,
            value: var.value(),
        });
    }
    let mut dvar = vec![zero; d];
    if scale == LawScale::Natural {
        for a in 0..p {
            dvar[a] = dvar_df * f0_gradient[a];
        }
    }
    if layout.slot_rows.is_empty() {
        for (c, &ri) in layout.free_residual.iter().enumerate() {
            if endpoint.residual_range.contains(&ri) {
                let s = ri - endpoint.residual_range.start;
                dvar[p + c] = dvar_dscale[s] * S::constant(layout.chart[ri].0);
            }
        }
    } else {
        // A residual relation (issue #98): each of the endpoint's slots through its row over the
        // free coordinates, a dependent's through its source's and auxiliary's.
        for (s, ri) in endpoint.residual_range.clone().enumerate() {
            for &(c, derivative) in &layout.slot_rows[ri] {
                dvar[p + c] = dvar[p + c] + dvar_dscale[s] * S::constant(derivative);
            }
        }
    }
    Ok(RecordTerms {
        mean,
        dmu,
        j,
        dj,
        var,
        dvar,
    })
}

/// Lower Cholesky factor, `None` when the matrix is not positive definite.
#[allow(clippy::needless_range_loop)]
pub(crate) fn cholesky_of<S: Real>(m: &[Vec<S>]) -> Option<Vec<Vec<S>>> {
    // The factorization's acceptance is the plain f64 one, so a value and its tangent agree on it.
    let values: Vec<Vec<f64>> = m
        .iter()
        .map(|r| r.iter().map(|v| v.value()).collect())
        .collect();
    mantra_model::cholesky(&values).ok()?;
    let n = m.len();
    let zero = S::constant(0.0);
    let mut l = vec![vec![zero; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i][j];
            for k in 0..j {
                sum = sum - l[i][k] * l[j][k];
            }
            if i == j {
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Some(l)
}

/// `V^-1 b` from `V`'s lower factor.
pub(crate) fn solve<S: Real>(lower: &[Vec<S>], b: &[S]) -> Vec<S> {
    let n = b.len();
    let zero = S::constant(0.0);
    let mut y = vec![zero; n];
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v = v - lower[i][k] * y[k];
        }
        y[i] = v / lower[i][i];
    }
    let mut x = vec![zero; n];
    for i in (0..n).rev() {
        let mut v = y[i];
        for k in i + 1..n {
            v = v - lower[k][i] * x[k];
        }
        x[i] = v / lower[i][i];
    }
    x
}

/// One subject's FO Fisher-Rao information from its records' terms.
fn subject_information<S: Real>(
    layout: &Layout,
    terms: &[RecordTerms<S>],
    variant: FirstOrderInformationVariant,
    subject: &SubjectId,
) -> Result<Vec<Vec<S>>> {
    let law = subject_law(layout, terms, subject, true)?;
    Ok(law_information(&law, layout, variant))
}

/// One subject's differentiated FO law over its observed records: the one assembly its value,
/// score and Fisher-Rao information are all read from (issue #305).
pub(crate) struct SubjectLaw<S> {
    /// Observed records.
    pub(crate) n: usize,
    /// Lower Cholesky factor of `V`.
    pub(crate) lower: Vec<Vec<S>>,
    /// `d V / d theta_a`, one per coordinate (empty when derivatives were not asked for).
    pub(crate) derivatives: Vec<Vec<Vec<S>>>,
    /// `V^-1 d V / d theta_a`.
    pub(crate) scored: Vec<Vec<Vec<S>>>,
    /// `d mu / d theta_a`, one column per coordinate.
    pub(crate) dmu_columns: Vec<Vec<S>>,
    /// `V^-1 d mu / d theta_a`.
    pub(crate) solved_dmu: Vec<Vec<S>>,
}

/// `V = J Omega J^T + diag(Var)`, its factor and, with `derivatives`, every `d V / d theta_a` and
/// the solves the score and information read. An `Err` is a `V` that is not positive definite.
#[allow(clippy::needless_range_loop)]
pub(crate) fn subject_law<S: Real>(
    layout: &Layout,
    terms: &[RecordTerms<S>],
    subject: &SubjectId,
    derivatives: bool,
) -> Result<SubjectLaw<S>> {
    subject_law_tiered(
        layout,
        terms,
        subject,
        derivatives,
        LatentTiers::default(),
        None,
    )
}

/// [`subject_law`] over a latent vector `[eta; kappa_0..kappa_{K-1}; rho_0..rho_{M-1}]`
/// (issue #315): `V = J blockdiag(Omega, Pi x K, Rho x M) J^T + diag(Var)`, every block read in
/// place, so a dense prior of the whole latent width is never formed. With no occasion or period
/// group it is `subject_law`'s arithmetic, bit for bit. `records`, where the records are correlated
/// given the random effects (issue #494), is their covariance, which each `Var` then leaves out.
#[allow(clippy::needless_range_loop)]
pub(crate) fn subject_law_tiered<S: Real>(
    layout: &Layout,
    terms: &[RecordTerms<S>],
    subject: &SubjectId,
    derivatives: bool,
    tiers: LatentTiers,
    records: Option<&crate::first_order_extensions::RecordsCovariance>,
) -> Result<SubjectLaw<S>> {
    let (p, q, d) = (layout.p(), layout.q, layout.dimension);
    let (r, s) = (layout.pi.len(), layout.rho.len());
    let width = q + r * tiers.occasions + s * tiers.periods;
    // The prior's diagonal blocks, each at its offset in the latent vector.
    let mut blocks: Vec<(usize, &[Vec<f64>])> = vec![(0, &layout.omega)];
    for g in 0..tiers.occasions {
        blocks.push((q + g * r, &layout.pi));
    }
    for m in 0..tiers.periods {
        blocks.push((q + r * tiers.occasions + m * s, &layout.rho));
    }
    let residual_count = layout.free_residual.len();
    let n = terms.len();
    let zero = S::constant(0.0);
    if n == 0 {
        return Ok(SubjectLaw {
            n,
            lower: Vec::new(),
            derivatives: Vec::new(),
            scored: Vec::new(),
            dmu_columns: Vec::new(),
            solved_dmu: Vec::new(),
        });
    }
    // V = J P J^T + diag(Var), from the one linearized-law builder.
    let jacobian: Vec<Vec<S>> = terms.iter().map(|t| t.j.clone()).collect();
    if jacobian.iter().any(|row| row.len() != width) {
        return Err(MantraError::Validation(format!(
            "first-order law of {}: a record's latent Jacobian is not {width} wide",
            subject.0
        )));
    }
    let variances: Vec<S> = terms.iter().map(|t| t.var).collect();
    let mut covariance =
        crate::linearization::linearized_covariance_blocks(&jacobian, &blocks, &variances);
    let add = |to: &mut [Vec<S>], from: &[Vec<f64>]| {
        for (row, given) in to.iter_mut().zip(from) {
            for (cell, &value) in row.iter_mut().zip(given) {
                *cell = *cell + S::constant(value);
            }
        }
    };
    if let Some(records) = records {
        add(&mut covariance, &records.covariance);
    }
    let lower = cholesky_of(&covariance).ok_or_else(|| {
        MantraError::Numerical(format!(
            "{FIRST_ORDER_COVARIANCE_NOT_POSITIVE_DEFINITE}: {}",
            subject.0
        ))
    })?;
    if !derivatives {
        return Ok(SubjectLaw {
            n,
            lower,
            derivatives: Vec::new(),
            scored: Vec::new(),
            dmu_columns: Vec::new(),
            solved_dmu: Vec::new(),
        });
    }
    // J P, which every d V / d theta_a of a fixed coordinate reads, block by block.
    let j_omega: Vec<Vec<S>> = (0..n)
        .map(|i| {
            let mut row = vec![zero; width];
            for (offset, prior) in &blocks {
                let size = prior.len();
                for b in 0..size {
                    row[offset + b] = (0..size).fold(zero, |acc, a| {
                        acc + terms[i].j[offset + a] * S::constant(prior[a][b])
                    });
                }
            }
            row
        })
        .collect();
    // d V / d theta_a.
    let mut derivatives = Vec::with_capacity(d);
    for a in 0..d {
        let mut dv = vec![vec![zero; n]; n];
        // `dJ_a Omega J^T + J Omega dJ_a^T`, where `J` moves with the coordinate.
        if terms.iter().all(|t| t.dj[a].is_some()) {
            let dj = |i: usize, b: usize| terms[i].dj[a].as_ref().expect("checked")[b];
            for i in 0..n {
                for k in 0..n {
                    dv[i][k] = (0..width).fold(zero, |acc, b| {
                        acc + dj(i, b) * j_omega[k][b] + j_omega[i][b] * dj(k, b)
                    });
                }
            }
        }
        // `J dP_a J^T`: `dOmega_a` on the eta block, or `dPi_a` (`dRho_a`) on every occasion's
        // (period's) block.
        if a >= p + residual_count {
            let c = a - p - residual_count;
            let (n_omega, n_pi) = (layout.omega_derivatives.len(), layout.pi_derivatives.len());
            let (derivative, tier): (&[Vec<f64>], Vec<usize>) = if c < n_omega {
                (&layout.omega_derivatives[c], vec![0])
            } else if c < n_omega + n_pi {
                (
                    &layout.pi_derivatives[c - n_omega],
                    (0..tiers.occasions).map(|g| q + g * r).collect(),
                )
            } else {
                (
                    &layout.rho_derivatives[c - n_omega - n_pi],
                    (0..tiers.periods)
                        .map(|m| q + r * tiers.occasions + m * s)
                        .collect(),
                )
            };
            let size = derivative.len();
            for i in 0..n {
                for k in 0..n {
                    let mut value = zero;
                    for &offset in &tier {
                        for x in 0..size {
                            for y in 0..size {
                                if derivative[x][y] != 0.0 {
                                    value = value
                                        + terms[i].j[offset + x]
                                            * S::constant(derivative[x][y])
                                            * terms[k].j[offset + y];
                                }
                            }
                        }
                    }
                    dv[i][k] = dv[i][k] + value;
                }
            }
        }
        for i in 0..n {
            dv[i][i] = dv[i][i] + terms[i].dvar[a];
        }
        if let Some(records) = records {
            add(&mut dv, &records.derivatives[a]);
        }
        derivatives.push(dv);
    }
    // V^-1 dV_a, column by column.
    let scored: Vec<Vec<Vec<S>>> = derivatives
        .iter()
        .map(|dv| {
            let mut scored = vec![vec![zero; n]; n];
            for column in 0..n {
                let rhs: Vec<S> = (0..n).map(|row| dv[row][column]).collect();
                let solved = solve(&lower, &rhs);
                for row in 0..n {
                    scored[row][column] = solved[row];
                }
            }
            scored
        })
        .collect();
    let dmu_columns: Vec<Vec<S>> = (0..d)
        .map(|a| (0..n).map(|i| terms[i].dmu[a]).collect())
        .collect();
    let solved_dmu: Vec<Vec<S>> = dmu_columns.iter().map(|c| solve(&lower, c)).collect();
    Ok(SubjectLaw {
        n,
        lower,
        derivatives,
        scored,
        dmu_columns,
        solved_dmu,
    })
}

/// The Fisher-Rao information of one subject's differentiated law:
/// `F_ab = d_a mu^T V^-1 d_b mu + 1/2 tr(V^-1 d_a V V^-1 d_b V)` (see the module doc).
#[allow(clippy::needless_range_loop)]
pub(crate) fn law_information<S: Real>(
    law: &SubjectLaw<S>,
    layout: &Layout,
    variant: FirstOrderInformationVariant,
) -> Vec<Vec<S>> {
    let (p, d, n) = (layout.p(), layout.dimension, law.n);
    let zero = S::constant(0.0);
    let mut information = vec![vec![zero; d]; d];
    if n == 0 {
        return information;
    }
    let (scored, dmu_columns, solved_dmu) = (&law.scored, &law.dmu_columns, &law.solved_dmu);
    // The coordinates that move the mean alone or beside the covariance: the fixed effects and a FREM
    // plan's covariate means.
    let fixed = |a: usize| a < p || layout.covariate_means.contains(&a);
    for a in 0..d {
        for b in 0..=a {
            if variant == FirstOrderInformationVariant::BlockDiagonal && fixed(a) != fixed(b) {
                continue;
            }
            let mean_term = (0..n).fold(zero, |acc, i| acc + dmu_columns[a][i] * solved_dmu[b][i]);
            let drop_trace =
                variant == FirstOrderInformationVariant::BlockDiagonal && fixed(a) && fixed(b);
            let mut trace = zero;
            if !drop_trace {
                for i in 0..n {
                    for k in 0..n {
                        trace = trace + scored[a][i][k] * scored[b][k][i];
                    }
                }
            }
            let value = mean_term + S::constant(0.5) * trace;
            information[a][b] = value;
            information[b][a] = value;
        }
    }
    information
}

/// The stable code of a subject whose FO marginal covariance is not positive definite.
pub(crate) const FIRST_ORDER_COVARIANCE_NOT_POSITIVE_DEFINITE: &str =
    "first_order_marginal_covariance_not_positive_definite";

/// A record state the first-order law has no term for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderUnsupportedRecordState {
    Censored,
    Aggregate,
}

/// A subject's records by state, as the first-order law reads them (issue #305): dose records
/// shape the predictions and are not observation rows; missing and excluded records contribute
/// nothing; censored and aggregate records have no term in the law.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderRecordCounts {
    pub observed: u64,
    pub dose: u64,
    pub missing: u64,
    pub excluded: u64,
    pub censored: u64,
    pub aggregate: u64,
}

impl FirstOrderRecordCounts {
    pub(crate) fn add(&mut self, other: &Self) {
        self.observed += other.observed;
        self.dose += other.dose;
        self.missing += other.missing;
        self.excluded += other.excluded;
        self.censored += other.censored;
        self.aggregate += other.aggregate;
    }
}

/// One subject's records at `eta = 0`: the observed records' jets in record order, every
/// record counted by state, and the rows the law has no term for.
pub(crate) struct SubjectRecords {
    pub(crate) jets: Vec<RecordJets<f64>>,
    pub(crate) counts: FirstOrderRecordCounts,
    pub(crate) unsupported: Vec<(usize, FirstOrderUnsupportedRecordState)>,
}

/// The records of `subject` at `eta = 0` under `plan` (covariates bound), every one counted.
pub(crate) fn subject_records(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectRecords> {
    let eta = vec![0.0; plan.eta_dimension()];
    subject_records_at(plan, subject, &eta, solver)
}

/// [`subject_records`] with the jets taken at `eta`.
pub(crate) fn subject_records_at(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectRecords> {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let plan = bound.as_ref().unwrap_or(plan);
    let passes = mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
        plan, subject, eta, solver,
    )?;
    Ok(classified_records(subject, passes))
}

/// The records of `subject` of any plan the first-order law at `eta = 0` reads, with its latent
/// tiers (issue #315): a single-level plan's [`subject_records`], or an occasion-level plan's at
/// every latent zero, `[eta; kappa per occasion group; period kappa per period group]`, from the
/// occasion-aware pass and its occasion schedule.
pub(crate) fn subject_records_tiered(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> Result<(SubjectRecords, LatentTiers)> {
    if plan.occasion_block.is_none() {
        return Ok((
            subject_records(plan, subject, solver)?,
            LatentTiers::default(),
        ));
    }
    let (schedule, period_schedule) =
        mantra_engine::occasions::build_subject_schedules_with_period(plan, subject)?;
    let tiers = LatentTiers {
        occasions: schedule.group_count(),
        periods: period_schedule.as_ref().map_or(
            0,
            mantra_engine::occasions::SubjectPeriodSchedule::group_count,
        ),
    };
    let width = plan.eta_dimension()
        + plan.kappa_dimension() * tiers.occasions
        + plan.period_dimension() * tiers.periods;
    let passes =
        mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_joint_second_order_sensitivities(
            plan,
            subject,
            &schedule,
            period_schedule.as_ref(),
            &vec![0.0; width],
            solver,
        )?;
    Ok((classified_records(subject, passes), tiers))
}

/// Every pass's record classified by its state and counted; the observed ones' jets kept.
fn classified_records(
    subject: &SubjectEvents,
    passes: Vec<mantra_engine::PredictionJointSecondOrderSensitivity>,
) -> SubjectRecords {
    let mut counts = FirstOrderRecordCounts {
        dose: subject
            .events
            .iter()
            .filter(|e| matches!(e.event, mantra_data::EventKind::Dose { .. }))
            .count() as u64,
        ..FirstOrderRecordCounts::default()
    };
    let mut jets = Vec::new();
    let mut unsupported = Vec::new();
    for pass in passes {
        let prediction = &pass.prediction;
        match prediction.record_state {
            PredictionRecordState::Observed => counts.observed += 1,
            PredictionRecordState::Missing => {
                counts.missing += 1;
                continue;
            }
            PredictionRecordState::Excluded => {
                counts.excluded += 1;
                continue;
            }
            PredictionRecordState::Censored => {
                counts.censored += 1;
                unsupported.push((
                    prediction.source_row,
                    FirstOrderUnsupportedRecordState::Censored,
                ));
                continue;
            }
            PredictionRecordState::Aggregate => {
                counts.aggregate += 1;
                unsupported.push((
                    prediction.source_row,
                    FirstOrderUnsupportedRecordState::Aggregate,
                ));
                continue;
            }
        }
        jets.push(RecordJets {
            source_row: prediction.source_row,
            endpoint: prediction.endpoint,
            observation: prediction.observation,
            value: prediction.prediction,
            gradient: pass.gradient,
            hessian: pass.hessian,
        });
    }
    SubjectRecords {
        jets,
        counts,
        unsupported,
    }
}

/// The refusal of the first unsupported record, worded as the information has always worded it.
pub(crate) fn unsupported_record_error(
    what: &str,
    subject: &SubjectId,
    row: usize,
    state: FirstOrderUnsupportedRecordState,
) -> MantraError {
    match state {
        FirstOrderUnsupportedRecordState::Censored => MantraError::Unsupported(format!(
            "{what}: row {row} of {} is censored; the Gaussian law of the records has no \
             censored-record treatment",
            subject.0
        )),
        FirstOrderUnsupportedRecordState::Aggregate => MantraError::Unsupported(format!(
            "{what}: row {row} of {} is an aggregate record, whose law is not a single \
             observation's",
            subject.0
        )),
    }
}

/// The observed records' jets of `subject` at `eta = 0` under `plan` (covariates bound), in record
/// order; missing and excluded records left out, censored and aggregate ones refused.
fn subject_jets(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    what: &str,
) -> Result<Vec<RecordJets<f64>>> {
    let records = subject_records(plan, subject, solver)?;
    if let Some(&(row, state)) = records.unsupported.first() {
        return Err(unsupported_record_error(what, &subject.subject, row, state));
    }
    Ok(records.jets)
}

fn real_jets(jets: &RecordJets<f64>) -> RecordJets<f64> {
    jets.clone()
}

/// `jets` with the tangent `rate` (the record's own time derivative jets) on it.
fn tangent_jets(jets: &RecordJets<f64>, rate: Option<&RecordJets<f64>>) -> RecordJets<Tangent> {
    let t = |v: f64, d: f64| Tangent { v, d };
    match rate {
        None => RecordJets {
            source_row: jets.source_row,
            endpoint: jets.endpoint,
            observation: jets.observation,
            value: t(jets.value, 0.0),
            gradient: jets.gradient.iter().map(|&v| t(v, 0.0)).collect(),
            hessian: jets
                .hessian
                .iter()
                .map(|r| r.iter().map(|&v| t(v, 0.0)).collect())
                .collect(),
        },
        Some(rate) => RecordJets {
            source_row: jets.source_row,
            endpoint: jets.endpoint,
            observation: jets.observation,
            value: t(jets.value, rate.value),
            gradient: jets
                .gradient
                .iter()
                .zip(&rate.gradient)
                .map(|(&v, &d)| t(v, d))
                .collect(),
            hessian: jets
                .hessian
                .iter()
                .zip(&rate.hessian)
                .map(|(r, rd)| r.iter().zip(rd).map(|(&v, &d)| t(v, d)).collect())
                .collect(),
        },
    }
}

/// The record treatment stated beside a subject-level FO report.
pub(crate) const FIRST_ORDER_RECORD_TREATMENT: &str =
    "first-order Fisher-Rao information stops at subject granularity; record-level attribution is \
     not defined for the trace term of a marginal covariance";

/// The FO Fisher-Rao information over `population`, subject by subject (see the module doc).
pub fn first_order_fisher_rao_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> Result<SubjectLevelInformation> {
    require_first_order_information(model, "first_order_fisher_rao_information")?;
    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    let dimension = parameters.len();
    let (results, failed_subjects) = subject_axis::map_subjects(
        population,
        policy,
        "first-order Fisher-Rao information",
        |subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
            let plan = bound.as_ref().unwrap_or(model);
            let layout = Layout::of(plan)?;
            let jets = subject_jets(
                plan,
                subject,
                policy.generic_ode_solver,
                "first-order Fisher-Rao information",
            )?;
            let terms: Vec<RecordTerms<f64>> = jets
                .iter()
                .map(|j| record_terms(plan, &layout, &real_jets(j), &subject.subject))
                .collect::<Result<_>>()?;
            subject_information(&layout, &terms, variant, &subject.subject)
        },
    )?;
    let mut values = zero_matrix(dimension);
    let mut subjects = Vec::with_capacity(results.len());
    for (subject, contribution) in results {
        add_matrix(&mut values, &contribution);
        subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: contribution,
            damping: 0.0,
        });
    }
    let chart = format!(
        "{}; residual: {}; omega: log-cholesky",
        model.free_fixed_chart_description(),
        model.free_residual_coordinate_labels().join(", ")
    );
    Ok(SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::FirstOrderFisherRao {
                variant,
                linearization: crate::linearization::LinearizationPoint::Zero,
            },
            parameters,
            chart,
            expectation: format!(
                "Fisher information of each subject's first-order Gaussian marginal law of its \
                 observed records ({} variant), exact in theta",
                variant.name()
            ),
            random_effect_treatment: "marginalized to first order: linearized in eta at eta = 0, \
                 V = J Omega J^T + diag(Var(y | mu)); not the Laplace marginal"
                .into(),
            observation_model: observation_model_label(model),
            censoring_treatment: "censored records refused (no Gaussian-law treatment)".into(),
            missing_treatment: "missing and excluded records contribute nothing".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects,
        failed_subjects,
    })
}

/// One subject's `FirstOrderGaussianContinuous` law with its tangents whitened by its own factor
/// (issue #446): the rows whose Gram matrix is the subject's `Full` Fisher-Rao information, so a
/// rank decision reads the singular values of the rows and never those of their product.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstOrderWhitenedTangents {
    pub subject: SubjectId,
    /// `(source row, endpoint)` of each observed record, in the law's order.
    pub keys: Vec<(usize, usize)>,
    pub mean: Vec<f64>,
    /// The lower Cholesky factor `L` of the law's covariance.
    pub lower: Vec<Vec<f64>>,
    /// `n + n (n + 1) / 2` rows over the free chart coordinates (`[fixed; residual; omega]`):
    /// `(L^-1 d_a m)_i`, then for `i <= j` in row order the entries of
    /// `S_a = L^-1 d_a V L^-T`, the diagonal ones divided by `sqrt 2`, the others once. The Gram
    /// matrix of the rows is `d_a m' V^-1 d_b m + 1/2 tr(V^-1 d_a V V^-1 d_b V)`.
    pub rows: Vec<Vec<f64>>,
}

/// Each subject's [`FirstOrderWhitenedTangents`], from the one differentiated-law assembly
/// [`first_order_fisher_rao_information`] reads, under the same refusals. The second list names
/// the subjects that failed, under a policy that captures failures; otherwise the first failure
/// is the error.
pub fn first_order_whitened_tangents(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(Vec<FirstOrderWhitenedTangents>, Vec<SubjectId>)> {
    require_first_order_information(model, "first_order_whitened_tangents")?;
    let (results, failed) = subject_axis::map_subjects(
        population,
        policy,
        "first-order whitened tangents",
        |subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
            let plan = bound.as_ref().unwrap_or(model);
            let layout = Layout::of(plan)?;
            let jets = subject_jets(
                plan,
                subject,
                policy.generic_ode_solver,
                "first-order whitened tangents",
            )?;
            let terms: Vec<RecordTerms<f64>> = jets
                .iter()
                .map(|j| record_terms(plan, &layout, j, &subject.subject))
                .collect::<Result<_>>()?;
            let law = subject_law(&layout, &terms, &subject.subject, true)?;
            Ok(FirstOrderWhitenedTangents {
                subject: subject.subject.clone(),
                keys: jets.iter().map(|j| (j.source_row, j.endpoint)).collect(),
                mean: terms.iter().map(|t| t.mean).collect(),
                rows: whitened_rows(&law, layout.dimension),
                lower: law.lower,
            })
        },
    )?;
    Ok((results.into_iter().map(|(_, t)| t).collect(), failed))
}

/// The rows of [`FirstOrderWhitenedTangents::rows`].
fn whitened_rows(law: &SubjectLaw<f64>, dimension: usize) -> Vec<Vec<f64>> {
    let n = law.n;
    let mut rows = vec![vec![0.0; dimension]; n + n * (n + 1) / 2];
    // `L^-1 b` by forward substitution.
    let forward = |b: &[f64]| -> Vec<f64> {
        let mut x = vec![0.0; n];
        for i in 0..n {
            let known: f64 = (0..i).map(|k| law.lower[i][k] * x[k]).sum();
            x[i] = (b[i] - known) / law.lower[i][i];
        }
        x
    };
    if n == 0 {
        return rows;
    }
    for (a, (dmu, dv)) in law.dmu_columns.iter().zip(&law.derivatives).enumerate() {
        for (row, value) in rows.iter_mut().zip(forward(dmu)) {
            row[a] = value;
        }
        // `L^-1 dV`, by columns, then `L^-1 (L^-1 dV)^T`, whose columns are the rows of the first.
        let half: Vec<Vec<f64>> = (0..n)
            .map(|c| forward(&dv.iter().map(|row| row[c]).collect::<Vec<_>>()))
            .collect();
        let whole: Vec<Vec<f64>> = (0..n)
            .map(|i| forward(&half.iter().map(|column| column[i]).collect::<Vec<_>>()))
            .collect();
        let mut row = n;
        for (i, column) in whole.iter().enumerate() {
            for (j, value) in column.iter().enumerate().skip(i) {
                rows[row][a] = if i == j {
                    value * std::f64::consts::FRAC_1_SQRT_2
                } else {
                    *value
                };
                row += 1;
            }
        }
    }
    rows
}

/// [`first_order_fisher_rao_information`] with its per-record entries, for the dispatcher.
pub(crate) fn first_order_fisher_rao_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> Result<InformationDecomposition> {
    Ok(
        first_order_fisher_rao_information(model, population, variant, policy)?
            .with_record_entries(population, FIRST_ORDER_RECORD_TREATMENT),
    )
}

// ---------------------------------------------------------------------------------------------
// Exact derivatives in observation times
// ---------------------------------------------------------------------------------------------

/// The derivative of one subject's information in the time of one of its observed records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordTimeDerivative {
    pub subject: SubjectId,
    pub source_row: usize,
    pub values: Vec<Vec<f64>>,
}

/// The time derivative of a linear readout of one state: the expression with the state replaced by
/// its right-hand side. `None` where the readout is not of that form (then no exact time
/// derivative is defined here).
/// What a readout's time derivative is formed against: each state's right-hand side and the
/// individual parameters, so a parameter that reads a clock is known to vary (issue #303).
struct RateContext<'a> {
    rhs: &'a std::collections::BTreeMap<String, mantra_model::Expression>,
    individual: &'a std::collections::BTreeMap<String, mantra_model::Expression>,
}

impl RateContext<'_> {
    /// Whether `expression` varies with the observation time: it reads a state or a clock,
    /// directly or through an individual parameter.
    fn varies(&self, expression: &mantra_model::Expression) -> bool {
        fn walk(
            v: &serde_json::Value,
            individual: &std::collections::BTreeMap<String, mantra_model::Expression>,
            seen: &mut std::collections::BTreeSet<String>,
        ) -> bool {
            match v {
                serde_json::Value::Object(map) => {
                    let op = map.get("op").and_then(|o| o.as_str());
                    if matches!(
                        op,
                        Some(
                            "state"
                                | "time"
                                | "time_since"
                                | "time_until"
                                | "nominal_time"
                                | "regimen_cycle_time"
                                | "calendar"
                                | "phase"
                        )
                    ) {
                        return true;
                    }
                    if op == Some("individual") {
                        if let Some(id) = map.get("id").and_then(|i| i.as_str()) {
                            if seen.insert(id.to_owned()) {
                                if let Some(definition) = individual.get(id) {
                                    if serde_json::to_value(definition)
                                        .is_ok_and(|d| walk(&d, individual, seen))
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    map.values().any(|child| walk(child, individual, seen))
                }
                serde_json::Value::Array(items) => {
                    items.iter().any(|child| walk(child, individual, seen))
                }
                _ => false,
            }
        }
        serde_json::to_value(expression).is_ok_and(|value| {
            walk(
                &value,
                self.individual,
                &mut std::collections::BTreeSet::new(),
            )
        })
    }

    /// The time derivative of `expression`, or `None` where this exact path does not form one.
    /// A term that does not vary has rate zero; a state's rate is its right-hand side; a clock's
    /// is its own (issue #303): 1 for the literal time and an elapsed time since an anchor, -1 for
    /// a time until one, a phase's clock's over its period. `has_time_anchor` is constant between
    /// anchors. Sums, products (by the product rule), quotients by a time-invariant denominator,
    /// negation, and a `select` whose condition reads no state are differentiated; anything else
    /// that varies is not, and the caller refuses it by name.
    fn rate(&self, expression: &mantra_model::Expression) -> Option<mantra_model::Expression> {
        use mantra_model::Expression as E;
        let constant = |value: f64| E::Constant { value };
        if !self.varies(expression) {
            return Some(constant(0.0));
        }
        let sum = |mut terms: Vec<E>| match terms.len() {
            0 => constant(0.0),
            1 => terms.pop().expect("one term"),
            _ => E::Add { args: terms },
        };
        match expression {
            E::State { id } => self.rhs.get(&id.0).cloned(),
            E::Time { .. } | E::TimeSince(_) => Some(constant(1.0)),
            E::TimeUntil(_) => Some(constant(-1.0)),
            E::Phase {
                clock,
                period,
                range,
                ..
            } => Some(E::Multiply {
                args: vec![self.rate(clock)?, constant(range.turn() / period)],
            }),
            E::Add { args } => {
                let terms: Option<Vec<E>> = args
                    .iter()
                    .filter(|a| self.varies(a))
                    .map(|a| self.rate(a))
                    .collect();
                Some(sum(terms?))
            }
            E::Subtract { left, right } => Some(E::Subtract {
                left: Box::new(self.rate(left)?),
                right: Box::new(self.rate(right)?),
            }),
            E::Multiply { args } => {
                let mut terms = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    if self.varies(arg) {
                        let mut factors = args.clone();
                        factors[i] = self.rate(arg)?;
                        terms.push(E::Multiply { args: factors });
                    }
                }
                Some(sum(terms))
            }
            E::Divide {
                numerator,
                denominator,
            } if !self.varies(denominator) => Some(E::Divide {
                numerator: Box::new(self.rate(numerator)?),
                denominator: denominator.clone(),
            }),
            E::Negate { arg } => Some(E::Negate {
                arg: Box::new(self.rate(arg)?),
            }),
            E::Select {
                cmp,
                lhs,
                rhs,
                then,
                otherwise,
                smoothing: None,
            } if !self.reads_state(lhs) && !self.reads_state(rhs) => Some(E::Select {
                cmp: *cmp,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                then: Box::new(self.rate(then)?),
                otherwise: Box::new(self.rate(otherwise)?),
                smoothing: None,
            }),
            _ => None,
        }
    }

    fn reads_state(&self, expression: &mantra_model::Expression) -> bool {
        serde_json::to_value(expression)
            .is_ok_and(|value| value.to_string().contains("\"op\":\"state\""))
    }
}

/// The package whose endpoints observe the time derivative of what `package`'s endpoints observe
/// (issue #49): the component written as the `generic_ode` it solves
/// (`mantra_model::composition::lower::lower_package`), and each endpoint moved to an output port
/// whose expression is its readout with the observed state replaced by that state's right-hand
/// side. Its predictions, at every derivative order the engine carries, are the exact time
/// derivatives of the original's at the same records (the right-hand side evaluated on the state's
/// jets), a clock it reads contributing its own rate (issue #303). Refused by name where that is
/// not so: a readout this rewrite does not differentiate (anything beyond sums, products and
/// time-invariant quotients of states, clocks and constants, or a clock with no rate here), a
/// model with covariates (a time-varying covariate moves an individual parameter between records),
/// a component that does not lower.
pub fn observation_rate_package(
    package: &mantra_model::ModelPackage,
) -> Result<mantra_model::ModelPackage> {
    use mantra_model::{OutputPort, PredictionSource, StructuralComponent};
    let refuse = |m: String| {
        Err(MantraError::Unsupported(format!(
            "exact observation-time derivative: {m}; declare time_derivative central_difference"
        )))
    };
    if !package.scientific_model.covariates.is_empty() {
        return refuse(
            "the model reads covariates, whose values can change between records".into(),
        );
    }
    let lowered = mantra_model::composition::lower::lower_package(package)?.package;
    let mut rate = lowered.clone();
    let model = &mut rate.scientific_model;
    let [StructuralComponent::GenericOde {
        compartments,
        derivatives,
        dosing,
        ..
    }] = model.components.as_slice()
    else {
        return refuse("the lowered model has no single generic_ode component".into());
    };
    if matches!(dosing, mantra_model::GenericOdeDosing::Transit { .. }) {
        return refuse("transit dosing feeds a compartment through a forcing term the right-hand side does not hold".into());
    }
    let rhs: std::collections::BTreeMap<String, mantra_model::Expression> = compartments
        .iter()
        .zip(derivatives)
        .map(|(c, d)| (c.0.clone(), d.clone()))
        .collect();
    let outputs = model
        .interface
        .as_ref()
        .map(|i| i.outputs.clone())
        .unwrap_or_default();
    let mut new_outputs = outputs.clone();
    let individual: std::collections::BTreeMap<String, mantra_model::Expression> = model
        .individual_parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.expression.clone()))
        .collect();
    let context = RateContext {
        rhs: &rhs,
        individual: &individual,
    };
    for endpoint in &mut model.endpoints {
        let readout = match &endpoint.prediction {
            PredictionSource::Compartment { id } => {
                mantra_model::Expression::State { id: id.clone() }
            }
            PredictionSource::Output { id } => match outputs.iter().find(|o| &o.id == id) {
                Some(o) => o.expression.clone(),
                None => {
                    return refuse(format!(
                        "endpoint {} reads an unknown output {}",
                        endpoint.id.0, id.0
                    ))
                }
            },
            PredictionSource::CentralConcentration => {
                return refuse("a lowered endpoint still reads central_concentration".into())
            }
        };
        let Some(expression) = context.rate(&readout) else {
            return refuse(format!(
                "endpoint {}'s readout is not one whose time derivative this path forms (sums, \
products and time-invariant quotients of states, clocks and constants; issue #303)",
                endpoint.id.0
            ));
        };
        let id = mantra_types::SemanticId(format!("__observation_rate_{}", endpoint.id.0));
        new_outputs.push(OutputPort {
            id: id.clone(),
            unit: None,
            expression,
        });
        endpoint.prediction = PredictionSource::Output { id };
        endpoint.unit = None;
    }
    let interface = model.interface.get_or_insert_with(Default::default);
    interface.outputs = new_outputs;
    Ok(rate)
}

/// Whether `rate` can stand for `model`'s time derivative: the same coordinates in the same order.
fn require_rate_plan(model: &ExecutableModelPlan, rate: &ExecutableModelPlan) -> Result<()> {
    if model.fixed_parameter_ids != rate.fixed_parameter_ids
        || model.eta_ids != rate.eta_ids
        || model.residual_parameter_ids() != rate.residual_parameter_ids()
        || model.endpoint_count() != rate.endpoint_count()
    {
        return Err(MantraError::Validation(
            "the observation-rate plan does not share the model's coordinates".into(),
        ));
    }
    Ok(())
}

/// An infusion runs over `time`: then the observed compartment's rate has an input term the
/// right-hand side does not hold, and no exact derivative is claimed.
fn infusion_runs_at(subject: &SubjectEvents, time: f64) -> bool {
    subject.events.iter().any(|r| match &r.event {
        mantra_data::EventKind::Dose {
            amount,
            rate,
            duration,
            ..
        } => {
            let length = duration.or_else(|| match (amount, rate) {
                (Some(a), Some(r)) if *r > 0.0 => Some(a / r),
                _ => None,
            });
            length.is_some_and(|d| d > 0.0 && time > r.time && time < r.time + d)
        }
        _ => false,
    })
}

/// Each subject's observed records' time-derivative jets, by source row.
fn rate_jets(
    model: &ExecutableModelPlan,
    rate: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    what: &str,
) -> Result<(
    Vec<RecordJets<f64>>,
    std::collections::BTreeMap<usize, RecordJets<f64>>,
)> {
    require_rate_plan(model, rate)?;
    for record in &subject.events {
        if record.event.is_observation() && infusion_runs_at(subject, record.time) {
            return Err(MantraError::Unsupported(format!(
                "exact observation-time derivative: row {} of {} is observed while an infusion \
                 runs, an input the right-hand side does not hold; declare time_derivative \
                 central_difference",
                record.source_row, subject.subject.0
            )));
        }
    }
    let jets = subject_jets(model, subject, solver, what)?;
    let rates = subject_jets(rate, subject, solver, what)?;
    let mut by_row = std::collections::BTreeMap::new();
    for r in rates {
        by_row.insert(r.source_row, r);
    }
    for j in &jets {
        if !by_row.contains_key(&j.source_row) {
            return Err(MantraError::Numerical(format!(
                "the observation-rate plan has no record {} of {}",
                j.source_row, subject.subject.0
            )));
        }
    }
    Ok((jets, by_row))
}

/// The exact derivative of each subject's FO Fisher-Rao information in the time of each of its
/// observed records: the information formula run on dual numbers whose tangent is the record's
/// own time-derivative jets from `rate` (the plan of [`observation_rate_package`]).
pub fn first_order_fisher_rao_time_derivatives(
    model: &ExecutableModelPlan,
    rate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    variant: FirstOrderInformationVariant,
    policy: &RuntimePolicy,
) -> Result<Vec<RecordTimeDerivative>> {
    let what = "first-order Fisher-Rao time derivative";
    require_first_order_information(model, what)?;
    let (results, _) = subject_axis::map_subjects(population, policy, what, |subject| {
        let layout = Layout::of(model)?;
        let (jets, rates) = rate_jets(model, rate, subject, policy.generic_ode_solver, what)?;
        let mut out = Vec::with_capacity(jets.len());
        for (index, record) in jets.iter().enumerate() {
            let terms: Vec<RecordTerms<Tangent>> = jets
                .iter()
                .enumerate()
                .map(|(i, j)| {
                    let tangent = (i == index).then(|| &rates[&record.source_row]);
                    record_terms(model, &layout, &tangent_jets(j, tangent), &subject.subject)
                })
                .collect::<Result<_>>()?;
            let information = subject_information(&layout, &terms, variant, &subject.subject)?;
            out.push(RecordTimeDerivative {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                values: information
                    .iter()
                    .map(|r| r.iter().map(|v| v.d).collect())
                    .collect(),
            });
        }
        Ok(out)
    })?;
    Ok(results.into_iter().flat_map(|(_, v)| v).collect())
}

/// The Fisher weight of a record's observation about its prediction, `1/V + (V'/V)^2 / 2` for the
/// normal family and `1 / (sigma^2 f^2)` for the log-normal one (`ResidualError::fisher_weight`'s
/// closed forms), on any scalar.
fn fisher_weight_of<S: Real>(residual: &ResidualError, f: S) -> S {
    if let ResidualError::LogNormal { sigma_log } = residual {
        return S::constant(1.0) / (S::constant(sigma_log * sigma_log) * f * f);
    }
    let (var, dvar, _) = natural_variance(residual, f);
    let ratio = dvar / var;
    S::constant(1.0) / var + S::constant(0.5) * ratio * ratio
}

/// The exact derivative of each subject's individual expected FIM at `eta = 0` (the
/// `IndividualExpectedFimAtEtaZero` operator, `sum_r w(f_r) grad f_r grad f_r^T` over the free
/// fixed effects) in the time of each of its observed records.
pub fn expected_fim_eta_zero_time_derivatives(
    model: &ExecutableModelPlan,
    rate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<RecordTimeDerivative>> {
    let what = "eta-zero expected FIM time derivative";
    mantra_engine::reject_population_mixture_for_information(model, what)?;
    mantra_engine::reject_occasion_level_random_effects(model, what)?;
    mantra_engine::reject_group_level_random_effects(model, what)?;
    mantra_engine::reject_residual_effect_bindings(model, what)?;
    for endpoint in 0..model.endpoint_count() {
        if law_scale(model.endpoint_residual(endpoint)).is_none() {
            return Err(MantraError::Unsupported(format!(
                "{what}: endpoint {} has a custom likelihood, whose Fisher weight has no closed-form \
                 derivative here",
                model.model.endpoints[endpoint].id.0
            )));
        }
    }
    let free = model.free_fixed_indices();
    let (results, _) = subject_axis::map_subjects(population, policy, what, |subject| {
        let (jets, rates) = rate_jets(model, rate, subject, policy.generic_ode_solver, what)?;
        let mut out = Vec::with_capacity(jets.len());
        for record in &jets {
            let r = &rates[&record.source_row];
            let residual = &model.endpoints[record.endpoint].residual;
            let f = Tangent {
                v: record.value,
                d: r.value,
            };
            // A record at zero residual variance has no weight (issue #312).
            if residual.scorable_variance(record.value, None).is_none() {
                return Err(MantraError::Numerical(format!(
                    "zero_residual_variance: {what}: row {} of {} has residual variance {} at \
                     prediction {}, which has no Fisher weight (issue #312)",
                    record.source_row,
                    subject.subject.0,
                    residual.variance(record.value, None),
                    record.value
                )));
            }
            let w = fisher_weight_of(residual, f);
            let g: Vec<Tangent> = free
                .iter()
                .map(|&i| Tangent {
                    v: record.gradient[i],
                    d: r.gradient[i],
                })
                .collect();
            let values = g
                .iter()
                .map(|a| g.iter().map(|b| (w * *a * *b).d).collect())
                .collect();
            out.push(RecordTimeDerivative {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                values,
            });
        }
        Ok(out)
    })?;
    Ok(results.into_iter().flat_map(|(_, v)| v).collect())
}
