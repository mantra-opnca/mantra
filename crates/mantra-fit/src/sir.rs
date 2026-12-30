//! Supported iterative sampling-importance-resampling (SIR) uncertainty provider (issue #108).
//!
//! SIR here is frequentist: candidates are proposed in natural parameter space, scored by the
//! declared `LaplaceContinuous` objective against the fixed fitted point, importance-weighted by
//! `exp(-dOFV/2) / q`, and resampled. It is not posterior sampling and makes no claim of
//! equivalence with NONMEM/FOCEI or with PsN's `sir` (whose Box-Cox adaptation, correlation cap
//! and capped no-replacement resampling are available only as explicitly named compatibility
//! policies, never as defaults).
//!
//! The extractable result is the final resample, delivered inside a provider-neutral
//! [`ParameterUncertaintyReport`] (`SirReport::uncertainty`) so every consumer of that contract —
//! including one-draw-per-replicate stochastic simulation — accepts it unchanged. SIR's own
//! denominators (every candidate of every iteration, including outside-domain and failed ones)
//! live in [`SirReport::candidate_counts`] and each iteration's candidate records.
//!
//! Direction of the dOFV diagnostic: probability is horizontal, dOFV vertical. The *resample* is
//! adequate when its dOFV quantile curve lies at or below the chi-square curve within the declared
//! one-sided DKW allowance. That forward test cannot detect under-dispersion (a sample far
//! narrower than chi-square passes it), so a reverse-direction statistic
//! (`SirDofvDiagnostic::significantly_below_chi_square`) diagnoses the *proposal*: a proposal
//! whose dOFV curve is significantly below chi-square is under-dispersed.
use mantra_types::math;

use crate::geometric_uncertainty::{
    apply_box_cox, box_cox_log_abs_jacobian, deterministic_resample_indices,
    deterministic_resample_without_replacement, fit_box_cox_transforms, invert_box_cox,
    normalize_log_weights, standard_normal_draws, BoxCoxTransform, ExperimentalMetricKind,
    ExperimentalMetricProvenance, NaturalParameterKind, ParameterDerivation, ParameterPoint,
    PopulationMetricField,
};
use crate::metric_assembly::{ridge_cholesky_at, RidgeSchedule};
use crate::uncertainty::{
    build_parameter_summaries, chi_square_cdf, compile_fitted_plan, d_ofv_qualification,
    delta_covariance, empirical_matrix_summary, empirical_quantile, inverse_metric,
    regularized_field_and_metric_shaped_for, DofvQualification, DofvQualificationPolicy,
    DrawConstruction, DrawCounts, DrawQualification, MetricOperator, MetricRegularizationPolicy,
    MetricReport, ParameterChart, ParameterUncertaintyReport, ParameterUncertaintyRequest,
    UncertaintyDraw, UncertaintyDrawRequest, UncertaintyProvenance, UncertaintyProvider,
    UncertaintyQualification, PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
    PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
};
use crate::uncertainty_pipeline::RegularizedField;
use crate::FitResult;
use mantra_data::SegmentedPopulation;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SIR_REQUEST_SCHEMA: &str = "mantra.sir-request/v1alpha1";
pub const SIR_REPORT_SCHEMA: &str = "mantra.sir-report/v1alpha1";

/// Seed offsets keep the candidate-normal and resampling streams of different iterations disjoint.
const NORMAL_SEED_STRIDE: u64 = 10_000;
const RESAMPLE_SEED_OFFSET: u64 = 500_000;
/// Offset between the candidate-normal streams of successive first-proposal screening attempts.
const SCREEN_SEED_STRIDE: u64 = 1_000_000_007;
/// A resampled objective below the fitted objective by more than this is a fit artefact, since
/// the reference is the fixed fitted mode (no recentering).
const BELOW_FITTED_TOLERANCE: f64 = 1e-8;

/// Where the initial proposal covariance comes from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirProposalSource {
    /// The conventional source: the inverse of the observed `LaplaceContinuous` Hessian with the
    /// fixed-effect block kept dense and the residual and Omega coordinates decoupled from every
    /// other block (their own diagonal information only), pushed to natural scale by the
    /// coordinate Jacobian.
    #[default]
    FittedBlockCovariance,
    /// The full dense observed `LaplaceContinuous` Hessian, all cross-block curvature kept.
    FullObservedGeometry,
    /// The blockwise expected-product information (fixed at eta=0 or conditional Gauss-Newton,
    /// Omega and residual expected information).
    ExpectedProductGeometry,
}

/// The measure the importance weights are stated against.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirMeasure {
    /// Lebesgue measure on the natural parameter vector: `w = exp(-dOFV/2) / q_natural`, with the
    /// Box-Cox Jacobian included in `q_natural` when the proposal is Box-Cox adapted.
    #[default]
    Natural,
    /// Lebesgue measure on the declared coordinates: the natural weight times the coordinate
    /// Jacobian determinant. A sensitivity analysis, not a coordinate-invariant claim.
    DeclaredCoordinate,
    /// Compatibility policy: the proposal density in Box-Cox space without the back-transform
    /// Jacobian, as a tool that weights on its transformed scale would. Identical to `natural`
    /// for a proposal with no Box-Cox transform.
    TransformedSpaceCompatibility,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirResampling {
    /// Multinomial resampling with replacement: iid draws from the weighted candidate set.
    #[default]
    WithReplacement,
    /// Compatibility policy: sequential weighted resampling without replacement (PsN
    /// `cap_resampling`). Requires at least as many positive-weight candidates as resamples.
    CappedNoReplacement,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SirAdaptation {
    /// Every iteration reuses the initial proposal (times any inflation state).
    #[default]
    None,
    /// Next proposal: normal in natural space centred at the fixed fitted point with covariance
    /// equal to the normalized-weight second moment of all evaluated candidates about that point,
    /// `sum_i w_i (x_i - x_hat)(x_i - x_hat)^T`. Uses every evaluated candidate's weight (failed
    /// candidates carry weight zero) and never moves the fitted mode or the dOFV reference.
    WeightedSecondMoment,
    /// Compatibility policy: Box-Cox transforms fitted from the resampled vectors, normal in
    /// Box-Cox space centred at the transformed fitted point, covariance the plain sample
    /// covariance of the resampled vectors in that space, optionally with pairwise correlations
    /// capped.
    ResampleBoxCox { correlation_cap: Option<f64> },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SirProposalWidthPolicy {
    /// Never modify the proposal width beyond the requested initial inflation.
    #[default]
    Fixed,
    /// When an iteration's proposal dOFV curve is significantly below chi-square (under-dispersed),
    /// multiply the next proposal's covariance by `D / mean(proposal dOFV)`, clamped to
    /// `[1, maximum_factor]`. Moment heuristic: a Gaussian proposal with covariance `c * Sigma`
    /// has mean dOFV `c * D`.
    InflateWhenUnderDispersed { maximum_factor: f64 },
}

/// Standard-deviation multipliers on the initial proposal by parameter type, applied as
/// `S Sigma S` with `S = diag(multiplier)` so correlations are preserved. 1 means no inflation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirTypeInflation {
    #[serde(default = "default_variance_inflation")]
    pub fixed_effect_sd: f64,
    #[serde(default = "default_variance_inflation")]
    pub residual_sd: f64,
    #[serde(default = "default_variance_inflation")]
    pub omega_sd: f64,
}

impl Default for SirTypeInflation {
    fn default() -> Self {
        Self {
            fixed_effect_sd: 1.0,
            residual_sd: 1.0,
            omega_sd: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SirFirstProposalPolicy {
    /// Use the first proposal as built; an under-dispersed one is diagnosed and reported, and
    /// makes the result unqualified.
    #[default]
    Accept,
    /// Screen the first iteration's proposal before accepting it: while its dOFV curve is
    /// significantly below chi-square (under-dispersed), widen its variance by
    /// `max(D / mean(dOFV), 1.25)` (each step at most `maximum_factor`) and redraw the
    /// iteration's candidates from a fresh stream, up to `maximum_attempts` attempts. Every
    /// screened candidate stays in `candidate_counts`; the accepted attempt is iteration 1.
    ScreenAndInflate {
        maximum_attempts: usize,
        maximum_factor: f64,
    },
}

/// What SIR's qualification makes of candidates whose evaluation failed (issue #237).
///
/// Either way a failed candidate has no importance weight, is never resampled, and is counted
/// in `candidate_counts` and every iteration's record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirFailedEvaluations {
    /// Their fraction of all candidates is tested against `maximum_failure_fraction`.
    #[default]
    Tested,
    /// They are left out of the qualification's denominator: their fraction is reported and
    /// not tested, so they never unqualify the result. Declared, and recorded on the report.
    Excluded,
}

impl SirFailedEvaluations {
    fn is_tested(&self) -> bool {
        *self == Self::Tested
    }
}

/// The default `maximum_failure_fraction`: 1% of all candidates. A failed evaluation is a
/// candidate whose Laplace objective could not be evaluated, typically far in the proposal's
/// tail; the MIE bioequivalence calibration found studies whose SIR otherwise met every
/// condition with 0.0025% to 2.4% of 12,000 candidates failed (`validation/mie_bioequivalence`).
pub const DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION: f64 = 0.01;

fn default_maximum_failure_fraction() -> f64 {
    DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION
}

/// Where every conditional-mode search of the run starts, at the fitted point and at every
/// candidate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirModeSearchStart {
    /// The evaluator's own start.
    #[default]
    Cold,
    /// The block's conditional mode in the fit result, so that a search near the fit takes fewer
    /// steps. The stopping rule is unchanged, so values agree with a cold run's to the search's
    /// tolerance and not to the bit; where a block's conditional distribution has several modes,
    /// the start can decide which one is found. A block with no finite fitted mode starts cold.
    FittedModes,
}

impl SirModeSearchStart {
    fn is_cold(&self) -> bool {
        *self == Self::Cold
    }
}

/// Where the mode searches of a run under [`SirModeSearchStart::FittedModes`] started, the same at
/// every point of the run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirModeStarts {
    pub start: SirModeSearchStart,
    /// Blocks (a subject, or a class of a subject under a population mixture) whose searches
    /// started at their fitted mode.
    pub blocks_from_fitted_modes: usize,
    /// Blocks whose searches started cold, named in `cold_blocks`.
    pub blocks_cold: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cold_blocks: Vec<SirColdBlock>,
}

/// A block with no usable fitted mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirColdBlock {
    pub block: String,
    pub reason: String,
}

impl From<&crate::fitted_modes::Starts> for SirModeStarts {
    fn from(starts: &crate::fitted_modes::Starts) -> Self {
        Self {
            start: SirModeSearchStart::FittedModes,
            blocks_from_fitted_modes: starts.fitted,
            blocks_cold: starts.cold.len(),
            cold_blocks: starts
                .cold
                .iter()
                .map(|(block, reason)| SirColdBlock {
                    block: block.clone(),
                    reason: (*reason).into(),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SirStage {
    pub candidates: usize,
    pub resamples: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SirStopping {
    /// Run every scheduled iteration. The schedule is the whole stopping rule; nothing is called
    /// converged.
    #[default]
    ScheduleOnly,
    /// Stop after the first iteration at or beyond `minimum_iterations` at which the resampled
    /// dOFV curve has been adequate (at or below chi-square within the DKW allowance) with a
    /// proposal that is not under-dispersed, for `consecutive` iterations in a row; the schedule
    /// is the upper bound. Effective sample size plays no part.
    ResampledDofvAdequate {
        minimum_iterations: usize,
        consecutive: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirRequest {
    pub schema_version: String,
    #[serde(default)]
    pub proposal_source: SirProposalSource,
    #[serde(default)]
    pub measure: SirMeasure,
    #[serde(default)]
    pub resampling: SirResampling,
    #[serde(default)]
    pub adaptation: SirAdaptation,
    #[serde(default)]
    pub proposal_width: SirProposalWidthPolicy,
    /// Multiplier on the initial proposal covariance (1 = none). A proposal-width choice that is
    /// recorded, never silently applied.
    #[serde(default = "default_variance_inflation")]
    pub initial_variance_inflation: f64,
    /// Per-parameter-type standard-deviation multipliers on the initial proposal.
    #[serde(default)]
    pub initial_inflation: SirTypeInflation,
    #[serde(default)]
    pub first_proposal: SirFirstProposalPolicy,
    pub schedule: Vec<SirStage>,
    #[serde(default)]
    pub stopping: SirStopping,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_quantiles")]
    pub quantile_probabilities: Vec<f64>,
    /// Failed *evaluations* above this fraction of all candidates make the result unqualified
    /// (default 1%, `DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION`). Not read under
    /// `failed_evaluations: excluded`.
    #[serde(default = "default_maximum_failure_fraction")]
    pub maximum_failure_fraction: f64,
    /// Whether failed evaluations are tested against `maximum_failure_fraction` (the default) or
    /// left out of the qualification's denominator.
    #[serde(default, skip_serializing_if = "SirFailedEvaluations::is_tested")]
    pub failed_evaluations: SirFailedEvaluations,
    #[serde(default)]
    pub d_ofv: DofvQualificationPolicy,
    #[serde(default = "default_finite_difference_step")]
    pub finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    /// Keep every candidate record (including failed ones) in each iteration. Denominators are
    /// reported either way.
    #[serde(default = "default_true")]
    pub retain_candidates: bool,
    /// Where the conditional-mode searches start. Absent means `cold`.
    #[serde(default, skip_serializing_if = "SirModeSearchStart::is_cold")]
    pub mode_search_start: SirModeSearchStart,
}

fn default_variance_inflation() -> f64 {
    1.0
}
fn default_seed() -> u64 {
    20260908
}
fn default_quantiles() -> Vec<f64> {
    vec![0.025, 0.5, 0.975]
}
fn default_finite_difference_step() -> f64 {
    1e-4
}
fn default_true() -> bool {
    true
}

impl Default for SirRequest {
    fn default() -> Self {
        Self {
            schema_version: SIR_REQUEST_SCHEMA.into(),
            proposal_source: SirProposalSource::default(),
            measure: SirMeasure::default(),
            resampling: SirResampling::default(),
            adaptation: SirAdaptation::default(),
            proposal_width: SirProposalWidthPolicy::default(),
            initial_variance_inflation: 1.0,
            initial_inflation: SirTypeInflation::default(),
            first_proposal: SirFirstProposalPolicy::Accept,
            schedule: vec![
                SirStage {
                    candidates: 1000,
                    resamples: 200,
                },
                SirStage {
                    candidates: 1000,
                    resamples: 400,
                },
            ],
            stopping: SirStopping::default(),
            seed: default_seed(),
            quantile_probabilities: default_quantiles(),
            maximum_failure_fraction: DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION,
            failed_evaluations: SirFailedEvaluations::Tested,
            d_ofv: DofvQualificationPolicy::default(),
            finite_difference_step: default_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            retain_candidates: true,
            mode_search_start: SirModeSearchStart::Cold,
        }
    }
}

impl SirRequest {
    /// The failed-evaluation condition of SIR's qualification at a fraction of all candidates.
    pub fn draw_qualification(&self, failure_fraction: f64) -> DrawQualification {
        let failures_excluded = self.failed_evaluations == SirFailedEvaluations::Excluded;
        DrawQualification {
            failure_fraction,
            maximum_failure_fraction: self.maximum_failure_fraction,
            failure_fraction_adequate: failures_excluded
                || failure_fraction <= self.maximum_failure_fraction,
            failures_excluded,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let fail = |message: &str| Err(MantraError::Validation(message.into()));
        if self.schema_version != SIR_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported SIR request schema {}",
                self.schema_version
            )));
        }
        if self.schedule.is_empty() {
            return fail("SIR schedule must contain at least one iteration");
        }
        for (index, stage) in self.schedule.iter().enumerate() {
            if stage.candidates < 2 || stage.resamples < 2 {
                return Err(MantraError::Validation(format!(
                    "SIR iteration {} needs at least two candidates and two resamples",
                    index + 1
                )));
            }
            if self.resampling == SirResampling::CappedNoReplacement
                && stage.resamples > stage.candidates
            {
                return Err(MantraError::Validation(format!(
                    "SIR iteration {} requests more resamples than candidates under capped no-replacement resampling",
                    index + 1
                )));
            }
        }
        if !self.initial_variance_inflation.is_finite() || self.initial_variance_inflation <= 0.0 {
            return fail("initial_variance_inflation must be positive and finite");
        }
        let inflation = self.initial_inflation;
        if [
            inflation.fixed_effect_sd,
            inflation.residual_sd,
            inflation.omega_sd,
        ]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return fail("initial_inflation multipliers must be positive and finite");
        }
        if let SirFirstProposalPolicy::ScreenAndInflate {
            maximum_attempts,
            maximum_factor,
        } = self.first_proposal
        {
            if maximum_attempts == 0 || !maximum_factor.is_finite() || maximum_factor < 1.25 {
                return fail("first proposal screening needs maximum_attempts >= 1 and maximum_factor >= 1.25");
            }
        }
        if let SirProposalWidthPolicy::InflateWhenUnderDispersed { maximum_factor } =
            self.proposal_width
        {
            if !maximum_factor.is_finite() || maximum_factor < 1.0 {
                return fail("proposal width maximum_factor must be finite and at least one");
            }
        }
        if let SirAdaptation::ResampleBoxCox {
            correlation_cap: Some(cap),
        } = self.adaptation
        {
            if !cap.is_finite() || cap <= 0.0 || cap > 1.0 {
                return fail("Box-Cox correlation_cap must be in (0,1]");
            }
        }
        if let SirStopping::ResampledDofvAdequate {
            minimum_iterations,
            consecutive,
        } = self.stopping
        {
            if minimum_iterations == 0
                || minimum_iterations > self.schedule.len()
                || consecutive == 0
            {
                return fail("stopping requires 1 <= minimum_iterations <= schedule length and consecutive >= 1");
            }
        }
        if !self.maximum_failure_fraction.is_finite()
            || self.maximum_failure_fraction < 0.0
            || self.maximum_failure_fraction >= 1.0
        {
            return fail("maximum_failure_fraction must be in [0,1)");
        }
        if !self.d_ofv.alpha.is_finite() || self.d_ofv.alpha <= 0.0 || self.d_ofv.alpha >= 1.0 {
            return fail("d_ofv alpha must be in (0,1)");
        }
        if self.quantile_probabilities.is_empty()
            || self
                .quantile_probabilities
                .iter()
                .any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0)
            || self
                .quantile_probabilities
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return fail(
                "quantile_probabilities must be non-empty, strictly increasing, and in (0,1)",
            );
        }
        if !self.finite_difference_step.is_finite() || self.finite_difference_step <= 0.0 {
            return fail("finite_difference_step must be positive and finite");
        }
        if !self.regularization.initial_relative_ridge.is_finite()
            || self.regularization.initial_relative_ridge <= 0.0
            || !self.regularization.multiplier.is_finite()
            || self.regularization.multiplier <= 1.0
            || self.regularization.maximum_attempts == 0
        {
            return fail("regularization requires a positive finite initial ridge, multiplier greater than one, and at least one attempt");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SirCandidateDisposition {
    /// Proposed, inside the declared domain, and evaluated under `LaplaceContinuous`.
    Evaluated,
    /// The proposed natural vector lies outside the declared parameter domains (for example a
    /// negative variance) or outside the Box-Cox back-transform's support: target density zero,
    /// weight zero, still counted in the denominator.
    OutsideDeclaredDomain,
    /// The objective (or the chart/point evaluation) failed for a candidate inside the domain.
    EvaluationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirCandidate {
    pub attempt: usize,
    pub disposition: SirCandidateDisposition,
    pub standard_normal: Vec<f64>,
    pub coordinates: Option<Vec<f64>>,
    pub natural_values: Option<Vec<f64>>,
    pub d_ofv: Option<f64>,
    /// Log proposal density in the proposal's own (possibly Box-Cox) space, up to the constant
    /// covariance determinant that cancels in normalization.
    pub log_q_proposal_space: Option<f64>,
    pub log_q_natural: Option<f64>,
    pub log_q_declared: Option<f64>,
    /// Log importance weight under the request's `measure`; absent for a failed candidate.
    pub log_weight: Option<f64>,
    /// Normalized weight over this iteration's evaluated candidates; exactly zero when failed.
    pub normalized_weight: f64,
    pub error: Option<String>,
    /// The subjects whose conditional-mode search stopped short where this candidate's
    /// objective was evaluated (issue #283): its dOFV and weight are read away from those
    /// subjects' modes. Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirBoxCox {
    pub lambda: Option<f64>,
    pub shift: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirProposalRecord {
    /// Proposal centre in its own space (the fitted natural vector, Box-Cox transformed when the
    /// compatibility adaptation is active).
    pub center: Vec<f64>,
    pub box_cox: Vec<SirBoxCox>,
    /// Covariance of the proposal in its own space, after any inflation.
    pub covariance: Vec<Vec<f64>>,
    pub variance_inflation: f64,
    /// The relative ridge the proposal covariance took to factor (issue #106); zero where it
    /// factored as it is. `covariance` includes it.
    pub covariance_ridge: f64,
    pub origin: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirDofvDiagnostic {
    pub qualification: DofvQualification,
    /// Sample size behind `qualification.one_sided_dkw_allowance`: the candidate count for a
    /// proposal, `1 / (1/resamples + 1/ESS)` for a resample.
    pub dkw_effective_sample_size: f64,
    /// `sup_x (F_empirical(x) - F_chi-square(x))`, the reverse-direction DKW statistic. The
    /// `qualification` test above only rejects a curve *above* chi-square; a curve far *below* it
    /// (an under-dispersed sample) passes it trivially, so this is the statistic that detects
    /// under-dispersion.
    pub maximum_empirical_cdf_excess_over_chi_square: Option<f64>,
    /// The empirical CDF exceeds chi-square by more than the same one-sided DKW allowance: the
    /// sample's dOFV curve is significantly below chi-square (narrower than the reference).
    pub significantly_below_chi_square: bool,
    pub mean_d_ofv: Option<f64>,
    /// `mean_d_ofv / D`: moment-matching estimate of the empirical chi-square degrees of freedom
    /// over the true `D`.
    pub empirical_df_ratio: Option<f64>,
    pub below_fitted_objective: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirIteration {
    pub iteration: usize,
    pub candidates_requested: usize,
    pub candidates_evaluated: usize,
    pub candidates_successful: usize,
    pub candidates_outside_domain: usize,
    pub candidates_evaluation_failed: usize,
    /// Of `candidates_successful`, the ones whose dOFV was read at a conditional-mode search
    /// that stopped short, at the candidate or at the fitted point (issue #283). Absent when
    /// zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub candidates_unconverged: usize,
    pub resamples_requested: usize,
    pub distinct_resampled_candidates: usize,
    pub proposal: SirProposalRecord,
    pub effective_sample_size: f64,
    pub maximum_normalized_weight: f64,
    /// Diagnostic of the proposal's own dOFV distribution over successful candidates. A curve
    /// significantly below chi-square (`significantly_below_chi_square`) means the proposal is
    /// under-dispersed, which is not evidence that the SIR result is done.
    pub proposal_d_ofv: SirDofvDiagnostic,
    pub proposal_under_dispersed: bool,
    pub recommended_variance_inflation: Option<f64>,
    /// Diagnostic of the SIR resample; adequacy here is the stopping/qualification criterion.
    pub resample_d_ofv: SirDofvDiagnostic,
    pub resample_d_ofv_values: Vec<f64>,
    /// Attempt index of the candidate behind each resampled draw.
    pub resample_source_attempts: Vec<usize>,
    pub candidates: Vec<SirCandidate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirScreeningAttempt {
    pub attempt: usize,
    /// Global variance multiplier of the proposal drawn in this attempt.
    pub variance_inflation: f64,
    pub candidates_requested: usize,
    pub candidates_successful: usize,
    pub candidates_outside_domain: usize,
    pub candidates_evaluation_failed: usize,
    pub mean_d_ofv: Option<f64>,
    pub maximum_empirical_cdf_excess_over_chi_square: Option<f64>,
    pub dkw_allowance: Option<f64>,
    pub significantly_below_chi_square: bool,
    /// The attempt whose candidates became iteration 1.
    pub accepted: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirCandidateCounts {
    pub requested: usize,
    pub evaluated: usize,
    pub successful: usize,
    pub outside_declared_domain: usize,
    pub evaluation_failed: usize,
    pub evaluation_failure_fraction: f64,
    pub outside_domain_fraction: f64,
    /// Of `successful`, the ones whose dOFV was read at a conditional-mode search that stopped
    /// short, at the candidate or at the fitted point (issue #283). Absent when zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirStoppingReport {
    pub iterations_scheduled: usize,
    pub iterations_executed: usize,
    pub stopped_before_schedule_end: bool,
    /// The final resample satisfied the resampled-dOFV adequacy criterion (at or below
    /// chi-square within the DKW allowance).
    pub final_resample_adequate: bool,
    /// The final iteration's proposal was significantly below chi-square. Completion and
    /// qualification require this to be false: an under-dispersed proposal is not evidence the
    /// SIR result is done.
    pub final_proposal_under_dispersed: bool,
    pub criterion: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirAsymmetry {
    pub parameter: String,
    pub natural_skewness: Option<f64>,
    /// `(q_hi - median) / (median - q_lo)` over the outermost requested quantiles.
    pub upper_to_lower_quantile_ratio: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirProvenance<P = ExperimentalMetricProvenance> {
    pub proposal_source: SirProposalSource,
    /// Standard-deviation multiplier applied to each natural parameter of the initial proposal
    /// (parameter-type inflation), in natural-parameter order.
    pub initial_parameter_sd_multipliers: Vec<f64>,
    /// The proposal's metric as its structure's field declares it (issue #237: an occasion fit's
    /// is the occasion-aware field's).
    pub proposal_metric: P,
    pub effective_relative_ridge: f64,
    pub measure: SirMeasure,
    pub resampling: SirResampling,
    pub adaptation: SirAdaptation,
    pub description: String,
    pub compatibility_policies: Vec<String>,
    pub sampling_streams: String,
    pub non_claims: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SirReport<U = ParameterUncertaintyReport, P = ExperimentalMetricProvenance> {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub request: SirRequest,
    pub provenance: SirProvenance<P>,
    pub iterations: Vec<SirIteration>,
    pub stopping: SirStoppingReport,
    /// First-proposal screening attempts (empty under `accept`); the last is the accepted one.
    pub first_proposal_screening: Vec<SirScreeningAttempt>,
    /// SIR's own denominators across every candidate of every executed iteration, including
    /// candidates drawn in rejected screening attempts.
    pub candidate_counts: SirCandidateCounts,
    pub asymmetry: Vec<SirAsymmetry>,
    /// What every objective evaluation of the run, the fitted point's and every candidate's,
    /// said of the subjects' mode searches (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
    /// Where the mode searches started under a declared `mode_search_start: fitted_modes`.
    /// Absent under the default, whose searches all start cold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_starts: Option<SirModeStarts>,
    /// The final resample as the provider-neutral report of the fit's structure (a single-level
    /// fit's `ParameterUncertaintyReport`, an occasion fit's `OccasionParameterUncertaintyReport`,
    /// issue #237). `counts` describe the resample (every draw successful by construction);
    /// candidate-level failure accounting is `candidate_counts`, and `qualification.draws`
    /// applies `maximum_failure_fraction` to it.
    pub uncertainty: U,
}

/// SIR of an occasion-level fit (issue #237): the same algorithm over the occasion-aware field.
pub type OccasionSirReport = SirReport<
    crate::occasion_uncertainty::OccasionParameterUncertaintyReport,
    crate::geometric_uncertainty_occasion::OccasionMetricProvenance,
>;

struct Proposal {
    transforms: Vec<BoxCoxTransform>,
    center: Vec<f64>,
    lower: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    variance_inflation: f64,
    covariance_ridge: f64,
    origin: String,
}

struct Evaluated {
    record: SirCandidate,
    point: Option<ParameterPoint>,
    delta_nll: Option<f64>,
    log_weight: Option<f64>,
    /// What the candidate's objective evaluation said of each subject; empty when it failed.
    blocks: Vec<mantra_information::BlockEvaluation>,
    /// The candidate's dOFV was read at a search that stopped short, its own or the fitted
    /// point's.
    unconverged: bool,
}

fn identity_transforms(dimension: usize) -> Vec<BoxCoxTransform> {
    vec![
        BoxCoxTransform {
            lambda: None,
            shift: 0.0,
        };
        dimension
    ]
}

type Matrix = Vec<Vec<f64>>;

/// Cholesky of `covariance`, adding a growing relative diagonal ridge if it is numerically not
/// positive definite. Returns the factor, the covariance actually used and its ridge.
fn stabilized_cholesky(covariance: &[Vec<f64>]) -> Result<(Matrix, Matrix, f64)> {
    // Unregularized first, then 1e-10 and ten times more on each retry up to 1e2.
    let schedule = RidgeSchedule {
        initial: 0.0,
        second: Some(1e-10),
        multiplier: 10.0,
        attempts: 14,
    };
    // A covariance of draws, not a metric: the ridge is relative to each variance, and a
    // variance of exactly zero is lifted by the least a float holds.
    let floors = vec![f64::MIN_POSITIVE; covariance.len()];
    ridge_cholesky_at(covariance, &schedule, &floors)
        .map(|(candidate, lower, ridge)| (lower, candidate, ridge))
        .ok_or_else(|| {
            MantraError::Numerical(
                "SIR proposal covariance is not positive definite under the declared ridge sequence"
                    .into(),
            )
        })
}

fn scale_covariance(covariance: &[Vec<f64>], factor: f64) -> Vec<Vec<f64>> {
    covariance
        .iter()
        .map(|row| row.iter().map(|value| value * factor).collect())
        .collect()
}

fn make_proposal(
    transforms: Vec<BoxCoxTransform>,
    center: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    variance_inflation: f64,
    origin: String,
) -> Result<Proposal> {
    let inflated = scale_covariance(&covariance, variance_inflation);
    let (lower, used, covariance_ridge) = stabilized_cholesky(&inflated)?;
    Ok(Proposal {
        transforms,
        center,
        lower,
        covariance: used,
        variance_inflation,
        covariance_ridge,
        origin,
    })
}

fn sample_covariance(values: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = values.len();
    let d = values.first().map_or(0, Vec::len);
    let center: Vec<f64> = (0..d)
        .map(|j| values.iter().map(|v| v[j]).sum::<f64>() / n as f64)
        .collect();
    let mut cov = vec![vec![0.0; d]; d];
    for v in values {
        for i in 0..d {
            for j in 0..d {
                cov[i][j] += (v[i] - center[i]) * (v[j] - center[j]);
            }
        }
    }
    let denominator = (n.saturating_sub(1)).max(1) as f64;
    for row in &mut cov {
        for value in row {
            *value /= denominator;
        }
    }
    cov
}

fn cap_correlations(covariance: &mut [Vec<f64>], cap: f64) {
    for i in 0..covariance.len() {
        for j in 0..i {
            let denominator = (covariance[i][i] * covariance[j][j]).sqrt();
            if denominator > 0.0 {
                let correlation = covariance[i][j] / denominator;
                if correlation.abs() > cap {
                    covariance[i][j] = correlation.signum() * cap * denominator;
                    covariance[j][i] = covariance[i][j];
                }
            }
        }
    }
}

/// Second moment of the normalized-weight distribution about `center`.
fn weighted_second_moment(values: &[Vec<f64>], weights: &[f64], center: &[f64]) -> Vec<Vec<f64>> {
    let d = center.len();
    let mut moment = vec![vec![0.0; d]; d];
    for (value, weight) in values.iter().zip(weights) {
        for i in 0..d {
            for j in 0..d {
                moment[i][j] += weight * (value[i] - center[i]) * (value[j] - center[j]);
            }
        }
    }
    moment
}

fn skewness(values: &[f64]) -> Option<f64> {
    let n = values.len();
    if n < 3 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let m2 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let m3 = values.iter().map(|v| (v - mean).powi(3)).sum::<f64>() / n as f64;
    (m2 > 0.0)
        .then(|| m3 / math::powf(m2, 1.5))
        .filter(|v| v.is_finite())
}

fn sample_variance(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64
}

/// Dense fixed-effect block kept; every other coordinate keeps only its own information. Applied
/// to the unregularized metric, so the block covariance's own factorization is what decides
/// whether it takes a ridge (issue #106).
fn block_decouple(values: &mut [Vec<f64>], fixed_dimension: usize) {
    let dimension = values.len();
    let fixed = fixed_dimension.min(dimension);
    for (i, row) in values.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            if i != j && (i >= fixed || j >= fixed) {
                *value = 0.0;
            }
        }
    }
}

/// A candidate that failed, with what it is known by.
fn failed_candidate(
    mut record: SirCandidate,
    disposition: SirCandidateDisposition,
    error: &MantraError,
) -> Evaluated {
    record.disposition = disposition;
    record.error = Some(error.to_string());
    record.unconverged_blocks = Vec::new();
    Evaluated {
        record,
        point: None,
        delta_nll: None,
        log_weight: None,
        blocks: Vec::new(),
        unconverged: false,
    }
}

/// A candidate drawn, before its objective.
struct Drawn {
    record: SirCandidate,
    natural: Vec<f64>,
    point: ParameterPoint,
}

fn draw<F: SirField>(
    field: &F,
    proposal: &Proposal,
    attempt: usize,
    z: &[f64],
) -> std::result::Result<Box<Drawn>, Box<Evaluated>> {
    let record = SirCandidate {
        attempt,
        disposition: SirCandidateDisposition::Evaluated,
        standard_normal: z.to_vec(),
        coordinates: None,
        natural_values: None,
        d_ofv: None,
        log_q_proposal_space: None,
        log_q_natural: None,
        log_q_declared: None,
        log_weight: None,
        normalized_weight: 0.0,
        error: None,
        unconverged_blocks: Vec::new(),
    };
    let failed =
        |record, disposition, error| Err(Box::new(failed_candidate(record, disposition, &error)));
    let mut transformed = proposal.center.clone();
    for (i, value) in transformed.iter_mut().enumerate() {
        *value += (0..=i).map(|j| proposal.lower[i][j] * z[j]).sum::<f64>();
    }
    let domain = invert_box_cox(&transformed, &proposal.transforms).and_then(|natural| {
        let coordinates = field.coordinates_from_natural_values(&natural)?;
        Ok((natural, coordinates))
    });
    let (natural, coordinates) = match domain {
        Ok(pair) => pair,
        Err(error) => {
            return failed(
                record,
                SirCandidateDisposition::OutsideDeclaredDomain,
                error,
            )
        }
    };
    match field.parameter_point_at(&coordinates) {
        Ok(point) => Ok(Box::new(Drawn {
            record,
            natural,
            point,
        })),
        Err(error) => failed(record, SirCandidateDisposition::EvaluationFailed, error),
    }
}

/// The candidate weighed by its objective.
fn weigh(
    drawn: Drawn,
    evaluation: Result<mantra_information::ObjectiveEvaluation>,
    proposal: &Proposal,
    request: &SirRequest,
    base_nll: f64,
    base_unconverged: bool,
) -> Evaluated {
    let Drawn {
        mut record,
        natural,
        point,
    } = drawn;
    let z = &record.standard_normal;
    let failed = |record, disposition, error| failed_candidate(record, disposition, &error);
    let evaluated = evaluation.and_then(|evaluation| {
        let log_jacobian = box_cox_log_abs_jacobian(&natural, &proposal.transforms)?;
        Ok((evaluation, log_jacobian))
    });
    let (evaluation, log_jacobian) = match evaluated {
        Ok(pair) => pair,
        Err(error) => return failed(record, SirCandidateDisposition::EvaluationFailed, error),
    };
    let log_q_y = -0.5 * z.iter().map(|value| value * value).sum::<f64>();
    let nll = evaluation.objective;
    record.unconverged_blocks = evaluation.unconverged_blocks();
    if !nll.is_finite() {
        return failed(
            record,
            SirCandidateDisposition::EvaluationFailed,
            MantraError::Numerical("LaplaceContinuous objective is not finite".into()),
        );
    }
    let delta_nll = nll - base_nll;
    let log_q_natural = log_q_y + log_jacobian;
    let log_q_declared = log_q_natural + point.log_abs_natural_jacobian_determinant;
    let log_weight = -delta_nll
        - match request.measure {
            SirMeasure::Natural => log_q_natural,
            SirMeasure::DeclaredCoordinate => log_q_declared,
            SirMeasure::TransformedSpaceCompatibility => log_q_y,
        };
    if !log_weight.is_finite() {
        return failed(
            record,
            SirCandidateDisposition::EvaluationFailed,
            MantraError::Numerical("SIR log weight is not finite".into()),
        );
    }
    record.coordinates = Some(point.coordinates.clone());
    record.natural_values = Some(point.natural_values.clone());
    record.d_ofv = Some(2.0 * delta_nll);
    record.log_q_proposal_space = Some(log_q_y);
    record.log_q_natural = Some(log_q_natural);
    record.log_q_declared = Some(log_q_declared);
    record.log_weight = Some(log_weight);
    let unconverged = base_unconverged || !record.unconverged_blocks.is_empty();
    Evaluated {
        record,
        point: Some(point),
        delta_nll: Some(delta_nll),
        log_weight: Some(log_weight),
        blocks: evaluation.blocks,
        unconverged,
    }
}

/// `effective_n` is the sample size the one-sided DKW allowance is computed from. A plain iid
/// sample uses its own size; a SIR resample carries both resampling noise (`n` draws) and
/// importance-sampling noise (`ESS`), whose CDF-estimate variances add, so it uses
/// `1 / (1/n + 1/ESS)`. Using the raw resample size treats repeated candidates as independent
/// and rejects an exact SIR far more often than the declared alpha.
fn dofv_diagnostic(
    values: &[f64],
    dimension: usize,
    policy: &DofvQualificationPolicy,
    effective_n: f64,
    unconverged: usize,
) -> SirDofvDiagnostic {
    let below = values
        .iter()
        .filter(|value| **value < -2.0 * BELOW_FITTED_TOLERANCE)
        .count();
    let mean = (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64);
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let reverse_excess = (!ordered.is_empty()).then(|| {
        ordered
            .iter()
            .enumerate()
            .map(|(index, value)| {
                // The supremum of F_empirical - F_chi-square is attained at an empirical jump,
                // where the empirical CDF has just reached (index + 1) / n.
                (index + 1) as f64 / ordered.len() as f64 - chi_square_cdf(*value, dimension)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let mut qualification = d_ofv_qualification(values, dimension, policy, below, unconverged);
    if !values.is_empty() {
        let allowance = (math::ln(policy.alpha.recip()) / (2.0 * effective_n)).sqrt();
        qualification.one_sided_dkw_allowance = Some(allowance);
        qualification.cdf_adequate = qualification
            .maximum_chi_square_cdf_excess_over_empirical
            .is_some_and(|excess| excess <= allowance);
    }
    SirDofvDiagnostic {
        dkw_effective_sample_size: effective_n,
        significantly_below_chi_square: reverse_excess
            .zip(qualification.one_sided_dkw_allowance)
            .is_some_and(|(excess, allowance)| excess > allowance),
        maximum_empirical_cdf_excess_over_chi_square: reverse_excess,
        qualification,
        mean_d_ofv: mean,
        empirical_df_ratio: mean.map(|m| m / dimension as f64),
        below_fitted_objective: below,
    }
}

pub fn estimate_sir_uncertainty(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &SirRequest,
) -> Result<SirReport> {
    request.validate()?;
    crate::group_lasso::refuse_penalized(fit, "estimate_sir_uncertainty")?;
    if fit.population_prior.is_some() {
        return Err(mantra_types::MantraError::Validation(
            "estimate_sir_uncertainty: the fit is a maximum a posteriori fit under a population \
             prior; SIR's proposal and its dOFV test are calibrated for a likelihood, and its \
             draws are not posterior samples (issue #202; the parameter uncertainty report's \
             posterior_local is the posterior's local approximation)"
                .into(),
        ));
    }
    let (source_model_hash, fitted_model_hash, model) =
        compile_fitted_plan(package, fit, population)?;
    // Issue #494: an effect held at zero has no coordinate to sample.
    let (model, held_zero) = crate::held_zero_form::without_held_at_zero(model)?;
    let population = &*crate::entry_selection::population_read_by(
        fit,
        &model,
        population,
        "estimate_sir_uncertainty",
    )?;
    let (kind, operator, block_decouple_source) = match request.proposal_source {
        SirProposalSource::FittedBlockCovariance => (
            ExperimentalMetricKind::ObservedLaplaceHessian,
            MetricOperator::FullObservedLaplaceHessian,
            true,
        ),
        SirProposalSource::FullObservedGeometry => (
            ExperimentalMetricKind::ObservedLaplaceHessian,
            MetricOperator::FullObservedLaplaceHessian,
            false,
        ),
        SirProposalSource::ExpectedProductGeometry => (
            ExperimentalMetricKind::ExpectedBlockProduct,
            MetricOperator::ExpectedBlockProductInformation,
            false,
        ),
    };
    let fixed_dimension = model.free_fixed_coordinates().len();
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        ..
    } = regularized_field_and_metric_shaped_for(
        &model,
        population,
        policy,
        crate::uncertainty::fit_marginal_approximation(fit)?,
        kind,
        request.finite_difference_step,
        &request.regularization,
        |field| {
            if block_decouple_source {
                format!(
                    "block-decoupled {} (dense fixed-effect block, diagonal elsewhere)",
                    field.operator_label()
                )
            } else {
                field.operator_label()
            }
        },
        |values| {
            if block_decouple_source {
                block_decouple(values, fixed_dimension);
            }
        },
    )?;
    let target = SingleLevelSir {
        field,
        fit_qualification: crate::uncertainty::fit_qualification(fit, population),
        operator,
        source_model_hash,
        fitted_model_hash,
        policy,
        starts: (request.mode_search_start == SirModeSearchStart::FittedModes).then(|| {
            let modes = &fit.population_evaluation;
            let modes = crate::held_zero_form::modes_without(held_zero.as_ref(), modes);
            crate::fitted_modes::FittedModes::of(&modes, &population.subjects)
        }),
    };
    let mut report = run_sir(&target, &metric, effective_ridge, spectrum, policy, request)?;
    // Its resample's coordinates are the held plan's, as the report's of the same fit (#421).
    report.uncertainty.held = fit.held.clone();
    let named = held_zero.as_ref().map(crate::held_zero_form::finding);
    report.uncertainty.diagnostics.extend(named);
    Ok(report)
}

/// SIR of an occasion-level fit (issue #237): the proposal is the occasion-aware field's
/// expected block-product information (the one metric that field has) pushed to the natural
/// scale, candidates are scored by the occasion-aware `LaplaceContinuous` objective, and the
/// resample is reported as an occasion uncertainty report. Every other step is the single-level
/// algorithm's, unchanged.
pub fn estimate_occasion_sir_uncertainty(
    package: &ModelPackage,
    fit: &crate::occasion_fit::OccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &SirRequest,
) -> Result<OccasionSirReport> {
    request.validate()?;
    if fit.population_prior.is_some() {
        return Err(MantraError::Validation(
            "estimate_occasion_sir_uncertainty: the fit is a maximum a posteriori fit under a \
             population prior; SIR's proposal and its dOFV test are calibrated for a likelihood"
                .into(),
        ));
    }
    if request.proposal_source != SirProposalSource::ExpectedProductGeometry {
        return Err(MantraError::Unsupported(
            "SIR of an occasion-level fit takes its proposal from the occasion-aware expected \
             block-product information (`proposal_source: expected_product_geometry`); the \
             occasion field has no observed Laplace Hessian (issue #237)"
                .into(),
        ));
    }
    let (source_model_hash, fitted_model_hash, model) =
        crate::uncertainty_pipeline::compile_unheld_fit(
            package,
            &fit.model,
            fit.held.as_ref(),
            population,
        )?;
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "estimate_occasion_sir_uncertainty needs an occasion-level random-effect block".into(),
        ));
    }
    mantra_engine::occasions::validate_rule_against_declarations(
        model
            .occasion_block
            .as_ref()
            .expect("checked above")
            .observed_rule("estimate_occasion_sir_uncertainty")?,
        &population.declarations,
    )?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        let RegularizedField {
            field,
            metric,
            ridge: effective_ridge,
            spectrum,
            ..
        } = crate::uncertainty_pipeline::escalate_ridge(
            &request.regularization,
            |_| "occasion-aware expected block-product information".into(),
            |ridge| {
                crate::geometric_uncertainty_occasion::OccasionMetricField::new(
                    &model,
                    population,
                    policy,
                    crate::geometric_uncertainty_occasion::OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                    request.finite_difference_step,
                    ridge,
                )
            },
        )?;
        let target = OccasionSir {
            field,
            fit_qualification: crate::occasion_uncertainty::occasion_fit_qualification(fit),
            source_model_hash: source_model_hash.clone(),
            fitted_model_hash: fitted_model_hash.clone(),
            policy,
            starts: (request.mode_search_start == SirModeSearchStart::FittedModes).then(|| {
                crate::fitted_modes::FittedOccasionModes::of(
                    &fit.occasion_population_evaluation,
                    &population.subjects,
                )
            }),
        };
        run_sir(&target, &metric, effective_ridge, spectrum, policy, request)
    })?
}

/// SIR of a fit of any latent structure SIR supports (issue #237): single-level and
/// occasion-level fits; every group structure is refused by name.
pub fn estimate_sir_uncertainty_for(
    package: &ModelPackage,
    fit: &crate::AnyFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &SirRequest,
) -> Result<AnySirReport> {
    match fit {
        crate::AnyFitResult::SingleLevel(fit) => Ok(AnySirReport::SingleLevel(Box::new(
            estimate_sir_uncertainty(package, fit, population, policy, request)?,
        ))),
        crate::AnyFitResult::Occasion(fit) => Ok(AnySirReport::Occasion(Box::new(
            estimate_occasion_sir_uncertainty(package, fit, population, policy, request)?,
        ))),
        crate::AnyFitResult::SegmentedOccasion(_) => Err(MantraError::Unsupported(
            "SIR is not derived for a segmented occasion-level fit (issue #293): its uncertainty \
             is its objective's observed Hessian"
                .into(),
        )),
        crate::AnyFitResult::Group(_)
        | crate::AnyFitResult::GroupChain(_)
        | crate::AnyFitResult::GroupOccasion(_) => Err(MantraError::Unsupported(format!(
            "SIR is defined for single-level and occasion-level fits; this is a fit of {} plans",
            fit.latent_structure().name()
        ))),
    }
}

/// A SIR report of a single-level or an occasion-level fit (issue #237), serialized as the
/// report itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum AnySirReport {
    SingleLevel(Box<SirReport>),
    Occasion(Box<OccasionSirReport>),
}

/// The generic part of SIR over one structure's field. A model whose held parameters (or
/// structural zeros) own no coordinate is sampled over its estimated parameters, the constants
/// put back in every point it reports (issue #237: an occasion plan's independent effects are
/// held covariances); a model with none runs the core on its field as it is.
fn run_sir<F: SirField>(
    field: &F,
    metric: &mantra_manifolds::MetricTensor,
    effective_ridge: f64,
    spectrum: crate::metric_spectrum::MetricSpectrum,
    policy: &RuntimePolicy,
    request: &SirRequest,
) -> Result<SirReport<F::Report, F::Provenance>> {
    let parameters = field.sir_parameters()?;
    if parameters.iter().all(|parameter| parameter.independent) {
        return run_sir_core(field, metric, effective_ridge, spectrum, policy, request);
    }
    // A simplex reference or an ordinal latent scale is a function of other values that the
    // coordinate map reads; the core refuses it by name.
    if parameters
        .iter()
        .any(|parameter| !parameter.independent && !parameter.constant && !parameter.completed)
    {
        return run_sir_core(field, metric, effective_ridge, spectrum, policy, request);
    }
    let coordinates = field.coordinates()?;
    let fitted = field.parameter_point_at(&coordinates)?;
    let restricted = FreeNatural {
        inner: field,
        free: parameters
            .iter()
            .enumerate()
            .filter(|(_, parameter)| parameter.independent)
            .map(|(index, _)| index)
            .collect(),
        completed: parameters.iter().any(|parameter| parameter.completed),
        fitted,
    };
    run_sir_core(
        &restricted,
        metric,
        effective_ridge,
        spectrum,
        policy,
        request,
    )
}

/// The core of SIR over the natural parameters `field` reports, every one owning a coordinate.
fn run_sir_core<F: SirField>(
    field: &F,
    metric: &mantra_manifolds::MetricTensor,
    effective_ridge: f64,
    spectrum: crate::metric_spectrum::MetricSpectrum,
    policy: &RuntimePolicy,
    request: &SirRequest,
) -> Result<SirReport<F::Report, F::Provenance>> {
    let coordinates = field.coordinates()?;
    let fitted_point = field.parameter_point_at(&coordinates)?;
    let parameters = field.sir_parameters()?;
    let dimension = coordinates.len();
    if fitted_point.natural_values.len() != dimension
        || parameters.iter().any(|parameter| !parameter.independent)
    {
        let reference_cell = parameters
            .iter()
            .any(|parameter| parameter.frem_reference_cell);
        return Err(MantraError::Validation(format!(
            "SIR is not supported for a model with a simplex-reference or latent-scale parameter: its natural-space proposal requires every natural parameter to own one free coordinate, be a held constant, or be completed from the coordinates without the coordinate map reading it (a `same` replica, a relation's dependent, a held correlation){}",
            if reference_cell {
                " (a FREM model's categorical cell probabilities are such a simplex: the reference cell's probability owns no coordinate, issue #302)"
            } else {
                ""
            }
        )));
    }
    let coordinate_covariance = inverse_metric(metric)?;
    let initial_covariance =
        delta_covariance(&fitted_point.natural_jacobian, &coordinate_covariance);
    let base = field.laplace_evaluation_at(&coordinates)?;
    let base_nll = base.objective;
    let base_unconverged = !base.is_quiet();
    // Every objective evaluation of the run, the fitted point's first (issue #283).
    let mut block_evaluations = mantra_information::BlockEvaluations::default();
    block_evaluations.record(base.blocks.iter().cloned());
    let mut unconverged_candidates = 0usize;
    let sd_multipliers: Vec<f64> = parameters
        .iter()
        .map(|parameter| match parameter.inflation {
            SirInflation::Residual => request.initial_inflation.residual_sd,
            SirInflation::Omega => request.initial_inflation.omega_sd,
            SirInflation::FixedEffect => request.initial_inflation.fixed_effect_sd,
        })
        .collect();
    let initial_covariance: Vec<Vec<f64>> = initial_covariance
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, value)| value * sd_multipliers[i] * sd_multipliers[j])
                .collect()
        })
        .collect();
    let parameter_names: Vec<String> = parameters.iter().map(|p| p.name.clone()).collect();

    let mut proposal = make_proposal(
        identity_transforms(dimension),
        fitted_point.natural_values.clone(),
        initial_covariance.clone(),
        request.initial_variance_inflation,
        match request.proposal_source {
            SirProposalSource::FittedBlockCovariance => {
                "fitted block covariance pushed to natural scale".into()
            }
            SirProposalSource::FullObservedGeometry => {
                "inverse full observed Laplace Hessian pushed to natural scale".into()
            }
            SirProposalSource::ExpectedProductGeometry => {
                "inverse blockwise expected-product information pushed to natural scale".into()
            }
        },
    )?;

    let mut iterations: Vec<SirIteration> = Vec::new();
    let mut final_points: Vec<ParameterPoint> = Vec::new();
    let mut final_normals: Vec<Vec<f64>> = Vec::new();
    let mut final_dofv: Vec<f64> = Vec::new();
    let mut final_unconverged_blocks: Vec<Vec<String>> = Vec::new();
    let mut screening: Vec<SirScreeningAttempt> = Vec::new();
    let mut consecutive_adequate = 0usize;
    let mut stopped_early = false;
    let mut cumulative_variance_inflation = request.initial_variance_inflation;

    // Issue #76: the schedule's stages are what a SIR run reports; its draws come from `map_outer`.
    let stages_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::SirIteration,
        Some(request.schedule.len()),
    );
    let together = field.evaluates_together()?;
    for (index, stage) in request.schedule.iter().enumerate() {
        let mut attempt_number = 0usize;
        let evaluated: Vec<Evaluated> = loop {
            let normals = standard_normal_draws(
                request.seed
                    + NORMAL_SEED_STRIDE * index as u64
                    + SCREEN_SEED_STRIDE * attempt_number as u64,
                stage.candidates,
                dimension,
            );
            // Candidate draws are the outer axis: each evaluates the population objective, a
            // parallel region of its own, so they run on independent workers (see `mantra_exec`).
            let weighed = |drawn: Drawn, evaluation| {
                let base = (base_nll, base_unconverged);
                weigh(drawn, evaluation, &proposal, request, base.0, base.1)
            };
            let evaluated: Vec<Evaluated> = if together {
                // One batch over every candidate's subjects (issue #480).
                let drawn: Vec<_> = (0..normals.len())
                    .map(|attempt| draw(field, &proposal, attempt, &normals[attempt]))
                    .collect();
                let points: Vec<Vec<f64>> = drawn
                    .iter()
                    .flatten()
                    .map(|drawn| drawn.point.coordinates.clone())
                    .collect();
                let mut evaluations = field.laplace_evaluations_at(&points)?.into_iter();
                let one = |drawn: std::result::Result<Box<Drawn>, Box<Evaluated>>| match drawn {
                    Ok(drawn) => weighed(*drawn, evaluations.next().expect("one a point")),
                    Err(failed) => *failed,
                };
                drawn.into_iter().map(one).collect()
            } else {
                mantra_exec::map_outer(
                    mantra_exec::Axis::Draw,
                    policy.num_threads,
                    normals.len(),
                    |attempt| match draw(field, &proposal, attempt, &normals[attempt]) {
                        Ok(drawn) => {
                            let evaluation = field.laplace_evaluation_at(&drawn.point.coordinates);
                            weighed(*drawn, evaluation)
                        }
                        Err(failed) => *failed,
                    },
                )?
            };
            for item in &evaluated {
                block_evaluations.record(item.blocks.iter().cloned());
                unconverged_candidates += usize::from(item.unconverged);
            }
            let SirFirstProposalPolicy::ScreenAndInflate {
                maximum_attempts,
                maximum_factor,
            } = request.first_proposal
            else {
                break evaluated;
            };
            if index != 0 {
                break evaluated;
            }
            let attempt_dofv: Vec<f64> = evaluated
                .iter()
                .filter_map(|item| item.delta_nll.map(|value| 2.0 * value))
                .collect();
            let count = |disposition| {
                evaluated
                    .iter()
                    .filter(|item| item.record.disposition == disposition)
                    .count()
            };
            let diagnostic = dofv_diagnostic(
                &attempt_dofv,
                dimension,
                &request.d_ofv,
                attempt_dofv.len().max(1) as f64,
                evaluated.iter().filter(|item| item.unconverged).count(),
            );
            let flagged = diagnostic.significantly_below_chi_square;
            let last_attempt = attempt_number + 1 >= maximum_attempts;
            screening.push(SirScreeningAttempt {
                attempt: attempt_number,
                variance_inflation: proposal.variance_inflation,
                candidates_requested: stage.candidates,
                candidates_successful: attempt_dofv.len(),
                candidates_outside_domain: count(SirCandidateDisposition::OutsideDeclaredDomain),
                candidates_evaluation_failed: count(SirCandidateDisposition::EvaluationFailed),
                mean_d_ofv: diagnostic.mean_d_ofv,
                maximum_empirical_cdf_excess_over_chi_square: diagnostic
                    .maximum_empirical_cdf_excess_over_chi_square,
                dkw_allowance: diagnostic.qualification.one_sided_dkw_allowance,
                significantly_below_chi_square: flagged,
                accepted: !flagged || last_attempt,
            });
            if !flagged || last_attempt {
                break evaluated;
            }
            let factor = diagnostic
                .mean_d_ofv
                .filter(|mean| *mean > 0.0)
                .map_or(maximum_factor, |mean| dimension as f64 / mean)
                .clamp(1.25, maximum_factor);
            cumulative_variance_inflation = proposal.variance_inflation * factor;
            proposal = make_proposal(
                identity_transforms(dimension),
                fitted_point.natural_values.clone(),
                initial_covariance.clone(),
                cumulative_variance_inflation,
                format!(
                    "initial proposal widened by {factor:.3} after screening attempt {} found it under-dispersed",
                    attempt_number + 1
                ),
            )?;
            attempt_number += 1;
        };
        let successes: Vec<usize> = evaluated
            .iter()
            .enumerate()
            .filter(|(_, item)| item.point.is_some())
            .map(|(attempt, _)| attempt)
            .collect();
        let outside = evaluated
            .iter()
            .filter(|item| {
                item.record.disposition == SirCandidateDisposition::OutsideDeclaredDomain
            })
            .count();
        let eval_failed = evaluated
            .iter()
            .filter(|item| item.record.disposition == SirCandidateDisposition::EvaluationFailed)
            .count();
        if successes.is_empty() {
            let first = evaluated
                .iter()
                .find_map(|item| item.record.error.as_deref())
                .map(|error| format!("; the first: {error}"))
                .unwrap_or_default();
            return Err(MantraError::Numerical(format!(
                "SIR iteration {} has no successful candidate ({outside} outside the declared domain, {eval_failed} failed evaluations out of {}){first}",
                index + 1,
                stage.candidates
            )));
        }
        let log_weights: Vec<f64> = successes
            .iter()
            .map(|&attempt| evaluated[attempt].log_weight.expect("successful candidate"))
            .collect();
        let (weights, ess) = normalize_log_weights(&log_weights)?;
        let positive = weights.iter().filter(|weight| **weight > 0.0).count();
        if request.resampling == SirResampling::CappedNoReplacement && positive < stage.resamples {
            return Err(MantraError::Numerical(format!(
                "SIR iteration {} has {positive} positive-weight candidates for {} capped no-replacement resamples ({} requested, {outside} outside the declared domain, {eval_failed} failed evaluations)",
                index + 1,
                stage.resamples,
                stage.candidates
            )));
        }
        let resample_seed = request.seed + RESAMPLE_SEED_OFFSET + index as u64;
        let local_indices = match request.resampling {
            SirResampling::WithReplacement => {
                deterministic_resample_indices(&weights, stage.resamples, resample_seed)?
            }
            SirResampling::CappedNoReplacement => deterministic_resample_without_replacement(
                &weights,
                stage.resamples,
                resample_seed,
            )?,
        };
        let sources: Vec<usize> = local_indices
            .iter()
            .map(|&local| successes[local])
            .collect();
        let resample_dofv: Vec<f64> = sources
            .iter()
            .map(|&attempt| 2.0 * evaluated[attempt].delta_nll.expect("successful candidate"))
            .collect();
        let candidate_dofv: Vec<f64> = successes
            .iter()
            .map(|&attempt| 2.0 * evaluated[attempt].delta_nll.expect("successful candidate"))
            .collect();
        let candidates_unconverged = successes
            .iter()
            .filter(|&&attempt| evaluated[attempt].unconverged)
            .count();
        let proposal_diagnostic = dofv_diagnostic(
            &candidate_dofv,
            dimension,
            &request.d_ofv,
            candidate_dofv.len() as f64,
            candidates_unconverged,
        );
        let resample_diagnostic = dofv_diagnostic(
            &resample_dofv,
            dimension,
            &request.d_ofv,
            1.0 / (1.0 / resample_dofv.len() as f64 + 1.0 / ess),
            sources
                .iter()
                .filter(|&&attempt| evaluated[attempt].unconverged)
                .count(),
        );
        // Under-dispersed means significantly *below* chi-square: the forward test alone is
        // satisfied by any narrower-than-reference sample, so it cannot be the flag.
        let proposal_under_dispersed = proposal_diagnostic.significantly_below_chi_square;
        let recommended_inflation = proposal_under_dispersed
            .then_some(proposal_diagnostic.mean_d_ofv)
            .flatten()
            .filter(|mean| *mean > 0.0)
            .map(|mean| (dimension as f64 / mean).max(1.0));
        let mut distinct = sources.clone();
        distinct.sort_unstable();
        distinct.dedup();

        let mut records = Vec::new();
        if request.retain_candidates {
            let mut normalized_by_attempt = vec![0.0; stage.candidates];
            for (&attempt, &weight) in successes.iter().zip(&weights) {
                normalized_by_attempt[attempt] = weight;
            }
            records = evaluated
                .iter()
                .map(|item| {
                    let mut record = item.record.clone();
                    record.normalized_weight = normalized_by_attempt[record.attempt];
                    record
                })
                .collect();
        }
        let maximum_weight = weights.iter().copied().fold(0.0_f64, f64::max);
        iterations.push(SirIteration {
            iteration: index + 1,
            candidates_requested: stage.candidates,
            candidates_evaluated: stage.candidates,
            candidates_successful: successes.len(),
            candidates_outside_domain: outside,
            candidates_evaluation_failed: eval_failed,
            candidates_unconverged,
            resamples_requested: stage.resamples,
            distinct_resampled_candidates: distinct.len(),
            proposal: SirProposalRecord {
                center: proposal.center.clone(),
                box_cox: proposal
                    .transforms
                    .iter()
                    .map(|t| SirBoxCox {
                        lambda: t.lambda,
                        shift: t.shift,
                    })
                    .collect(),
                covariance: proposal.covariance.clone(),
                variance_inflation: proposal.variance_inflation,
                covariance_ridge: proposal.covariance_ridge,
                origin: proposal.origin.clone(),
            },
            effective_sample_size: ess,
            maximum_normalized_weight: maximum_weight,
            proposal_d_ofv: proposal_diagnostic,
            proposal_under_dispersed,
            recommended_variance_inflation: recommended_inflation,
            resample_d_ofv: resample_diagnostic.clone(),
            resample_d_ofv_values: resample_dofv.clone(),
            resample_source_attempts: sources.clone(),
            candidates: records,
        });
        stages_done.tick();

        final_points = sources
            .iter()
            .map(|&attempt| {
                evaluated[attempt]
                    .point
                    .clone()
                    .expect("successful candidate")
            })
            .collect();
        final_normals = sources
            .iter()
            .map(|&attempt| evaluated[attempt].record.standard_normal.clone())
            .collect();
        final_unconverged_blocks = sources
            .iter()
            .map(|&attempt| evaluated[attempt].record.unconverged_blocks.clone())
            .collect();
        final_dofv = resample_dofv;

        // The resample being at or below chi-square is not evidence of completion while the
        // proposal that produced it is itself significantly below chi-square (under-dispersed).
        consecutive_adequate =
            if resample_diagnostic.qualification.cdf_adequate && !proposal_under_dispersed {
                consecutive_adequate + 1
            } else {
                0
            };
        let is_last = index + 1 == request.schedule.len();
        if let SirStopping::ResampledDofvAdequate {
            minimum_iterations,
            consecutive,
        } = request.stopping
        {
            if index + 1 >= minimum_iterations && consecutive_adequate >= consecutive {
                stopped_early = !is_last;
                break;
            }
        }
        if is_last {
            break;
        }

        // Build the next iteration's proposal.
        let width_factor = match request.proposal_width {
            SirProposalWidthPolicy::InflateWhenUnderDispersed { maximum_factor } => {
                recommended_inflation.map(|factor| factor.min(maximum_factor))
            }
            SirProposalWidthPolicy::Fixed => None,
        };
        proposal = match request.adaptation {
            SirAdaptation::None => {
                if let Some(factor) = width_factor {
                    cumulative_variance_inflation *= factor;
                }
                make_proposal(
                    identity_transforms(dimension),
                    fitted_point.natural_values.clone(),
                    initial_covariance.clone(),
                    cumulative_variance_inflation,
                    "initial proposal reused (adaptation none)".into(),
                )?
            }
            SirAdaptation::WeightedSecondMoment => {
                let natural: Vec<Vec<f64>> = successes
                    .iter()
                    .map(|&attempt| {
                        evaluated[attempt]
                            .point
                            .as_ref()
                            .expect("successful candidate")
                            .natural_values
                            .clone()
                    })
                    .collect();
                let moment =
                    weighted_second_moment(&natural, &weights, &fitted_point.natural_values);
                make_proposal(
                    identity_transforms(dimension),
                    fitted_point.natural_values.clone(),
                    moment,
                    width_factor.unwrap_or(1.0),
                    format!(
                        "normalized-weight second moment of {} evaluated candidates about the fitted point (iteration {})",
                        successes.len(),
                        index + 1
                    ),
                )?
            }
            SirAdaptation::ResampleBoxCox { correlation_cap } => {
                let resampled: Vec<Vec<f64>> = final_points
                    .iter()
                    .map(|point| point.natural_values.clone())
                    .collect();
                let transforms = fit_box_cox_transforms(&resampled, &fitted_point.natural_values)?;
                let center = apply_box_cox(&fitted_point.natural_values, &transforms)?;
                let transformed: Vec<Vec<f64>> = resampled
                    .iter()
                    .map(|values| apply_box_cox(values, &transforms))
                    .collect::<Result<_>>()?;
                let mut covariance = sample_covariance(&transformed);
                if let Some(cap) = correlation_cap {
                    cap_correlations(&mut covariance, cap);
                }
                make_proposal(
                    transforms,
                    center,
                    covariance,
                    width_factor.unwrap_or(1.0),
                    format!(
                        "compatibility: Box-Cox fitted from the iteration {} resample, sample covariance in Box-Cox space{}",
                        index + 1,
                        correlation_cap
                            .map(|cap| format!(", correlations capped at {cap}"))
                            .unwrap_or_default()
                    ),
                )?
            }
        };
    }

    let last = iterations.last().expect("at least one iteration ran");
    let resample_count = final_points.len();
    let final_adequate = last.resample_d_ofv.qualification.cdf_adequate;
    let final_below_fitted = last.resample_d_ofv.below_fitted_objective;

    // Candidate-level denominators over every executed iteration. Rejected screening attempts'
    // candidates stay in them; the accepted attempt is iteration 1 and is already counted there.
    let rejected: Vec<&SirScreeningAttempt> = screening.iter().filter(|a| !a.accepted).collect();
    let requested: usize = iterations
        .iter()
        .map(|it| it.candidates_requested)
        .sum::<usize>()
        + rejected
            .iter()
            .map(|a| a.candidates_requested)
            .sum::<usize>();
    let successful: usize = iterations
        .iter()
        .map(|it| it.candidates_successful)
        .sum::<usize>()
        + rejected
            .iter()
            .map(|a| a.candidates_successful)
            .sum::<usize>();
    let outside: usize = iterations
        .iter()
        .map(|it| it.candidates_outside_domain)
        .sum::<usize>()
        + rejected
            .iter()
            .map(|a| a.candidates_outside_domain)
            .sum::<usize>();
    let eval_failed: usize = iterations
        .iter()
        .map(|it| it.candidates_evaluation_failed)
        .sum::<usize>()
        + rejected
            .iter()
            .map(|a| a.candidates_evaluation_failed)
            .sum::<usize>();
    let candidate_counts = SirCandidateCounts {
        requested,
        evaluated: requested,
        successful,
        outside_declared_domain: outside,
        evaluation_failed: eval_failed,
        evaluation_failure_fraction: eval_failed as f64 / requested as f64,
        outside_domain_fraction: outside as f64 / requested as f64,
        unconverged: unconverged_candidates,
    };

    // Summaries of the final resample.
    let coordinate_rows: Vec<Vec<f64>> =
        final_points.iter().map(|p| p.coordinates.clone()).collect();
    let natural_rows: Vec<Vec<f64>> = final_points
        .iter()
        .map(|p| p.natural_values.clone())
        .collect();
    let coordinate_variance: Vec<f64> = (0..dimension)
        .map(|j| sample_variance(&coordinate_rows.iter().map(|r| r[j]).collect::<Vec<_>>()))
        .collect();
    let natural_variance: Vec<f64> = (0..dimension)
        .map(|j| sample_variance(&natural_rows.iter().map(|r| r[j]).collect::<Vec<_>>()))
        .collect();
    let low = *request.quantile_probabilities.first().unwrap();
    let high = *request.quantile_probabilities.last().unwrap();
    let asymmetry: Vec<SirAsymmetry> = (0..dimension)
        .map(|j| {
            let column: Vec<f64> = natural_rows.iter().map(|r| r[j]).collect();
            let median = empirical_quantile(&column, 0.5);
            let lower_arm = median - empirical_quantile(&column, low);
            let upper_arm = empirical_quantile(&column, high) - median;
            SirAsymmetry {
                parameter: parameter_names[j].clone(),
                natural_skewness: skewness(&column),
                upper_to_lower_quantile_ratio: (lower_arm > 0.0).then(|| upper_arm / lower_arm),
            }
        })
        .collect();
    let coordinate_names = field.parameter_names()?;
    let empirical_coordinates =
        empirical_matrix_summary(coordinate_names.clone(), &coordinate_rows);
    let empirical_natural = empirical_matrix_summary(parameter_names.clone(), &natural_rows);

    let failure_fraction = candidate_counts.evaluation_failure_fraction;
    let draw_qualification = request.draw_qualification(failure_fraction);
    let fit_qualified = field.fit_qualified();
    let qualified = fit_qualified
        && spectrum.outcome.qualifies()
        && draw_qualification.failure_fraction_adequate
        && final_adequate
        && !last.proposal_under_dispersed
        && final_below_fitted == 0
        && last.resample_d_ofv.qualification.unconverged_draws == 0;
    let block_record = mantra_information::block_evaluations::report(
        &block_evaluations,
        field.block_kind(),
        base.blocks.len(),
        &base.blocks,
        mantra_information::BlockReader::SirCandidates,
    );
    let mut diagnostics = Vec::new();
    if !qualified {
        diagnostics.push(Diagnostic {
            code: "sir_unqualified".into(),
            status: Status::Warning,
            message: "SIR result did not satisfy every fit, proposal-metric, failure-fraction and resampled-dOFV qualification condition".into(),
            context: BTreeMap::new(),
        });
    }
    // A proposal read from a ridged metric has the ridge's width along the direction the metric
    // did not factor on, and along an exact null the weights cannot correct it: every candidate
    // there has the fitted objective (issue #106).
    diagnostics.extend(spectrum.diagnostic());
    if last.resample_d_ofv.significantly_below_chi_square {
        diagnostics.push(Diagnostic {
            code: "sir_resample_narrower_than_chi_square".into(),
            status: Status::Warning,
            message: "the final resample's dOFV curve lies significantly below chi-square: the one-sided adequacy rule is satisfied but the resample is narrower than the reference (see empirical_df_ratio)".into(),
            context: BTreeMap::new(),
        });
    }
    if last.proposal_under_dispersed {
        diagnostics.push(Diagnostic {
            code: "sir_proposal_under_dispersed".into(),
            status: Status::Warning,
            message: "the final iteration's proposal dOFV curve lies significantly below chi-square: the proposal is under-dispersed and may need inflation".into(),
            context: BTreeMap::new(),
        });
    }
    if let Some(record) = &block_record {
        diagnostics.extend(mantra_information::block_evaluations::diagnostics(record));
    }
    if let Some(record) = crate::metric_blocks::take_monte_carlo_block_record() {
        diagnostics.extend(mantra_information::block_evaluations::diagnostics(&record));
    }

    let draws: Vec<UncertaintyDraw> = final_points
        .iter()
        .zip(&final_normals)
        .zip(&final_dofv)
        .zip(final_unconverged_blocks)
        .enumerate()
        .map(
            |(draw, (((point, normal), d_ofv), unconverged_blocks))| UncertaintyDraw {
                draw,
                status: Status::Ok,
                standard_normal: normal.clone(),
                coordinates: Some(point.coordinates.clone()),
                natural_values: Some(point.natural_values.clone()),
                objective: Some(base_nll + 0.5 * d_ofv),
                delta_objective: Some(0.5 * d_ofv),
                d_ofv: Some(*d_ofv),
                error: None,
                unconverged_blocks,
            },
        )
        .collect();
    let proposal_metric = field.provenance()?;
    let mut compatibility = Vec::new();
    if request.resampling == SirResampling::CappedNoReplacement {
        compatibility.push("capped no-replacement resampling (PsN cap_resampling)".to_string());
    }
    if let SirAdaptation::ResampleBoxCox { correlation_cap } = request.adaptation {
        compatibility.push(format!(
            "Box-Cox resample adaptation{}",
            correlation_cap
                .map(|cap| format!(" with correlation cap {cap}"))
                .unwrap_or_default()
        ));
    }
    if request.measure == SirMeasure::TransformedSpaceCompatibility {
        compatibility
            .push("weights on the Box-Cox transformed scale (no back-transform Jacobian)".into());
    }
    let sir_provenance = SirProvenance {
        proposal_source: request.proposal_source,
        initial_parameter_sd_multipliers: sd_multipliers.clone(),
        proposal_metric: proposal_metric.clone(),
        effective_relative_ridge: effective_ridge,
        measure: request.measure,
        resampling: request.resampling,
        adaptation: request.adaptation,
        description: format!("frequentist sampling-importance-resampling over the declared {} objective; weights exp(-dOFV/2)/q against the fixed fitted mode; not posterior sampling", field.objective_label()),
        compatibility_policies: compatibility,
        sampling_streams: "KeyedRng(seed + 10000*iteration, draw, __population__, tangent_standard_normal) for candidate normals; KeyedRng(seed + 500000 + iteration, 0, __population__, sir_resampling[_without_replacement]) for resampling".into(),
        non_claims: "no equivalence with PsN or any NONMEM/FOCEI tool is claimed; failed candidates stay in the denominators".into(),
    };
    let status = if qualified {
        Status::Ok
    } else {
        Status::Warning
    };
    let uncertainty = field.build_report(SirReportParts {
        status,
        diagnostics: diagnostics.clone(),
        request,
        fitted_point,
        coordinate_names,
        metric,
        proposal_metric,
        effective_ridge,
        resample_count,
        draws,
        final_points: &final_points,
        coordinate_variance: &coordinate_variance,
        natural_variance: &natural_variance,
        empirical_coordinates,
        empirical_natural,
        qualified,
        draw_qualification,
        d_ofv: last.resample_d_ofv.qualification.clone(),
        spectrum,
        block_record: block_record.clone(),
    })?;
    let iterations_executed = iterations.len();
    let criterion = match request.stopping {
        SirStopping::ScheduleOnly => "requested schedule only".to_string(),
        SirStopping::ResampledDofvAdequate {
            minimum_iterations,
            consecutive,
        } => format!(
            "resampled dOFV adequate for {consecutive} consecutive iteration(s), not before iteration {minimum_iterations}"
        ),
    };
    Ok(SirReport {
        schema_version: SIR_REPORT_SCHEMA.into(),
        status,
        diagnostics,
        request: request.clone(),
        provenance: sir_provenance,
        stopping: SirStoppingReport {
            iterations_scheduled: request.schedule.len(),
            iterations_executed,
            stopped_before_schedule_end: stopped_early,
            final_resample_adequate: final_adequate,
            final_proposal_under_dispersed: last.proposal_under_dispersed,
            criterion,
        },
        iterations,
        first_proposal_screening: screening,
        candidate_counts,
        asymmetry,
        block_evaluations: block_record,
        mode_starts: field.mode_starts(),
        uncertainty,
    })
}

/// How a natural parameter's initial proposal is inflated (`SirRequest::initial_inflation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SirInflation {
    FixedEffect,
    Residual,
    /// A variance or covariance of a random-effect tier (Omega, and on an occasion plan Pi and
    /// Rho).
    Omega,
}

/// What SIR reads of one natural parameter (issue #237: the same of every structure's
/// descriptor).
struct SirParameter {
    name: String,
    inflation: SirInflation,
    /// It owns one free coordinate.
    independent: bool,
    /// A held value or a structural zero: it owns no coordinate and never moves.
    constant: bool,
    /// A value the coordinates determine and the coordinate map never reads (issue #353): a
    /// `same` replica, a relation's dependent, a held correlation's cell. SIR proposes the free
    /// values and completes these from the candidate's coordinates.
    completed: bool,
    /// A FREM cell probability's simplex reference (issue #302), named in the refusal.
    frem_reference_cell: bool,
}

/// What the generic SIR core needs of a structure: its field's chart and objective, and how its
/// resample is reported (issue #237).
trait SirField: Sync {
    type Report;
    type Provenance: Clone;
    fn coordinates(&self) -> Result<Vec<f64>>;
    fn coordinates_from_natural_values(&self, natural: &[f64]) -> Result<Vec<f64>>;
    fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint>;
    fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation>;
    /// Whether a stage's candidates go to [`Self::laplace_evaluations_at`] together: where a back
    /// end is installed, or else the refusal by name.
    fn evaluates_together(&self) -> Result<bool> {
        match mantra_engine::ode_batch::is_installed() {
            false => Ok(false),
            true => Err(MantraError::Unsupported(
                "a device takes the candidates of a single-level fit alone: this structure's \
                 blocks are searched on this machine's threads"
                    .into(),
            )),
        }
    }
    /// [`Self::laplace_evaluation_at`] of each point, in order.
    fn laplace_evaluations_at(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<Result<mantra_information::ObjectiveEvaluation>>> {
        let evaluate = |point: &Vec<f64>| self.laplace_evaluation_at(point);
        Ok(points.iter().map(evaluate).collect())
    }
    /// Where the searches of [`Self::laplace_evaluation_at`] start; `None` where all start cold.
    fn mode_starts(&self) -> Option<SirModeStarts>;
    fn sir_parameters(&self) -> Result<Vec<SirParameter>>;
    fn parameter_names(&self) -> Result<Vec<String>>;
    fn block_kind(&self) -> mantra_information::BlockKind;
    fn objective_label(&self) -> String;
    fn provenance(&self) -> Result<Self::Provenance>;
    /// Whether the fit qualifies its uncertainty (converged, every subject evaluated, no
    /// failure, no boundary diagnostic, and on an occasion fit every mode converged).
    fn fit_qualified(&self) -> bool;
    fn build_report(&self, parts: SirReportParts<'_, Self::Provenance>) -> Result<Self::Report>;
}

/// The final resample's report, before its structure's types.
struct SirReportParts<'a, P> {
    status: Status,
    diagnostics: Vec<Diagnostic>,
    request: &'a SirRequest,
    fitted_point: ParameterPoint,
    coordinate_names: Vec<String>,
    metric: &'a mantra_manifolds::MetricTensor,
    proposal_metric: P,
    effective_ridge: f64,
    resample_count: usize,
    draws: Vec<UncertaintyDraw>,
    final_points: &'a [ParameterPoint],
    coordinate_variance: &'a [f64],
    natural_variance: &'a [f64],
    empirical_coordinates: crate::uncertainty::MatrixSummary,
    empirical_natural: crate::uncertainty::MatrixSummary,
    qualified: bool,
    draw_qualification: DrawQualification,
    d_ofv: DofvQualification,
    spectrum: crate::metric_spectrum::MetricSpectrum,
    block_record: Option<mantra_information::BlockEvaluationReport>,
}

impl<P> SirReportParts<'_, P> {
    fn resample_draw_request(&self) -> UncertaintyDrawRequest {
        UncertaintyDrawRequest {
            count: self.resample_count,
            seed: self.request.seed,
            construction: DrawConstruction::SamplingImportanceResampling,
            quantile_probabilities: self.request.quantile_probabilities.clone(),
            metric_derivative_step: self.request.finite_difference_step,
            maximum_failure_fraction: self.request.maximum_failure_fraction,
        }
    }

    fn counts(&self) -> DrawCounts {
        DrawCounts {
            requested: self.resample_count,
            evaluated: self.resample_count,
            successful: self.resample_count,
            failed: 0,
        }
    }

    fn metric_report(&self) -> MetricReport {
        MetricReport {
            parameters: self.coordinate_names.clone(),
            values: self.metric.values().to_vec(),
            log_determinant: Some(self.metric.log_determinant()),
        }
    }
}

const SIR_COVARIANCE_APPROXIMATION: &str =
    "empirical covariance of the final SIR resample; the initial proposal metric is reported in \
     `metric`";
const SIR_DRAW_APPROXIMATION: &str = "final iteration's importance resample of natural-space \
     candidates; with replacement unless a capped compatibility policy is declared";
const SIR_SAMPLING_STREAM: &str = "KeyedRng(seed + 10000*iteration, candidate, __population__, \
     tangent_standard_normal); KeyedRng(seed + 500000 + iteration, 0, __population__, \
     sir_resampling)";

fn d_ofv_assessment(objective: &str) -> String {
    format!(
        "every successful candidate is evaluated under {objective} and compared with the fitted \
         objective; the resample's dOFV curve is tested against chi-square"
    )
}

/// SIR of a single-level fit.
struct SingleLevelSir<'a> {
    field: PopulationMetricField<'a>,
    fit_qualification: crate::uncertainty::FitQualification,
    operator: MetricOperator,
    source_model_hash: String,
    fitted_model_hash: String,
    policy: &'a RuntimePolicy,
    starts: Option<crate::fitted_modes::FittedModes>,
}

fn single_level_inflation(kind: NaturalParameterKind) -> SirInflation {
    match kind {
        NaturalParameterKind::ResidualScale => SirInflation::Residual,
        NaturalParameterKind::OmegaVariance | NaturalParameterKind::OmegaCovariance => {
            SirInflation::Omega
        }
        _ => SirInflation::FixedEffect,
    }
}

impl SirField for SingleLevelSir<'_> {
    type Report = ParameterUncertaintyReport;
    type Provenance = ExperimentalMetricProvenance;

    fn coordinates(&self) -> Result<Vec<f64>> {
        self.field.coordinates()
    }
    fn coordinates_from_natural_values(&self, natural: &[f64]) -> Result<Vec<f64>> {
        self.field.coordinates_from_natural_values(natural)
    }
    fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        self.field.parameter_point_at(coordinates)
    }
    fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        self.field
            .laplace_evaluation_from(coordinates, self.starts.as_ref())
    }
    fn evaluates_together(&self) -> Result<bool> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(false);
        }
        self.field.check_together().map(|()| true)
    }
    fn laplace_evaluations_at(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<Result<mantra_information::ObjectiveEvaluation>>> {
        self.field
            .laplace_evaluations_from(points, self.starts.as_ref())
    }
    fn mode_starts(&self) -> Option<SirModeStarts> {
        self.starts.as_ref().map(|modes| (&modes.starts).into())
    }
    fn sir_parameters(&self) -> Result<Vec<SirParameter>> {
        Ok(self
            .field
            .natural_parameter_descriptors()?
            .into_iter()
            .map(|descriptor| SirParameter {
                inflation: single_level_inflation(descriptor.kind),
                independent: matches!(descriptor.derivation, ParameterDerivation::Independent),
                constant: matches!(
                    descriptor.derivation,
                    ParameterDerivation::HeldFixed { .. } | ParameterDerivation::FixedZero
                ),
                completed: matches!(
                    descriptor.derivation,
                    ParameterDerivation::TiedTo { .. }
                        | ParameterDerivation::Derived { .. }
                        | ParameterDerivation::HeldCorrelation { .. }
                ),
                frem_reference_cell: matches!(
                    descriptor.derivation,
                    ParameterDerivation::MixtureWeightReference { .. }
                ) && descriptor.parameter.starts_with("frem_cell_probability"),
                name: descriptor.parameter,
            })
            .collect())
    }
    fn parameter_names(&self) -> Result<Vec<String>> {
        self.field.parameter_names()
    }
    fn block_kind(&self) -> mantra_information::BlockKind {
        self.field.block_kind()
    }
    fn objective_label(&self) -> String {
        self.field.objective_label()
    }
    fn provenance(&self) -> Result<ExperimentalMetricProvenance> {
        self.field.provenance()
    }
    fn fit_qualified(&self) -> bool {
        let fit = &self.fit_qualification;
        fit.converged
            && fit.all_subjects_evaluated
            && fit.no_subject_failures
            && fit.no_boundary_diagnostics
    }
    fn build_report(
        &self,
        parts: SirReportParts<'_, ExperimentalMetricProvenance>,
    ) -> Result<ParameterUncertaintyReport> {
        let parameters = self.field.natural_parameter_descriptors()?;
        let parameter_summaries = build_parameter_summaries(
            &parameters,
            &parts.fitted_point,
            parts.final_points,
            &parts.request.quantile_probabilities,
            parts.coordinate_variance,
            parts.natural_variance,
        );
        let draws = parts.resample_draw_request();
        let counts = parts.counts();
        let metric = parts.metric_report();
        let request = parts.request;
        Ok(ParameterUncertaintyReport {
            schema_version: PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
            status: parts.status,
            diagnostics: parts.diagnostics,
            source_model_hash: self.source_model_hash.clone(),
            fitted_model_hash: self.fitted_model_hash.clone(),
            request: ParameterUncertaintyRequest {
                schema_version: PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
                provider: UncertaintyProvider::Sir,
                metric_operator: self.operator,
                chart: ParameterChart::ModelDeclaredProduct,
                finite_difference_step: request.finite_difference_step,
                regularization: request.regularization.clone(),
                draws: Some(draws),
                d_ofv: Some(request.d_ofv.clone()),
                // Its weights read the censored likelihood itself.
                observation_limits: None,
                network_weights: Default::default(),
            },
            runtime_policy: self.policy.clone(),
            fitted_point: parts.fitted_point,
            parameters,
            metric,
            provenance: UncertaintyProvenance {
                provider: UncertaintyProvider::Sir,
                metric: parts.proposal_metric,
                chart: "declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky".into(),
                covariance_approximation: SIR_COVARIANCE_APPROXIMATION.into(),
                draw_construction: Some(DrawConstruction::SamplingImportanceResampling),
                draw_approximation: Some(SIR_DRAW_APPROXIMATION.into()),
                sampling_stream: Some(SIR_SAMPLING_STREAM.into()),
                d_ofv_assessment: d_ofv_assessment(&self.field.objective_label()),
                effective_relative_ridge: parts.effective_ridge,
            },
            counts,
            draws: parts.draws,
            parameter_summaries,
            coordinate_matrix_summary: parts.empirical_coordinates.clone(),
            natural_matrix_summary: parts.empirical_natural.clone(),
            draw_coordinate_matrix_summary: Some(parts.empirical_coordinates),
            draw_natural_matrix_summary: Some(parts.empirical_natural),
            qualification: UncertaintyQualification {
                qualified: parts.qualified,
                fit: self.fit_qualification.clone(),
                metric: parts.spectrum.outcome,
                draws: Some(parts.draw_qualification),
                d_ofv: Some(parts.d_ofv),
            },
            metric_spectrum: parts.spectrum,
            block_evaluations: parts.block_record,
            observation_limits: None,
            posterior_local: None,
            conditional_on_network_weights: None,
            // The single-level entry point sets the fit's held request (issue #421).
            held: None,
        })
    }
}

/// SIR of an occasion-level fit (issue #237).
struct OccasionSir<'a> {
    field: crate::geometric_uncertainty_occasion::OccasionMetricField<'a>,
    fit_qualification: crate::occasion_uncertainty::OccasionFitQualification,
    source_model_hash: String,
    fitted_model_hash: String,
    policy: &'a RuntimePolicy,
    starts: Option<crate::fitted_modes::FittedOccasionModes>,
}

/// An occasion descriptor as the single-level summary builder reads it: the kinds are the same
/// list (the single-level one has the occasion tiers since issue #319), and a parameter with no
/// derivation owns its coordinate.
fn occasion_descriptor_as_natural(
    descriptor: &crate::geometric_uncertainty_occasion::OccasionNaturalParameterDescriptor,
) -> crate::geometric_uncertainty::NaturalParameterDescriptor {
    use crate::geometric_uncertainty_occasion::OccasionNaturalParameterKind as O;
    crate::geometric_uncertainty::NaturalParameterDescriptor {
        parameter: descriptor.parameter.clone(),
        coordinate_parameter: descriptor.coordinate_parameter.clone(),
        kind: match descriptor.kind {
            O::FixedReal => NaturalParameterKind::FixedReal,
            O::FixedPositive => NaturalParameterKind::FixedPositive,
            O::FixedBounded => NaturalParameterKind::FixedBounded,
            O::FixedGreaterThan => NaturalParameterKind::FixedGreaterThan,
            O::FixedLessThan => NaturalParameterKind::FixedLessThan,
            O::FixedNonnegative => NaturalParameterKind::FixedNonnegative,
            O::ResidualScale => NaturalParameterKind::ResidualScale,
            O::OmegaVariance => NaturalParameterKind::OmegaVariance,
            O::OmegaCovariance => NaturalParameterKind::OmegaCovariance,
            O::PiVariance => NaturalParameterKind::PiVariance,
            O::PiCovariance => NaturalParameterKind::PiCovariance,
            O::RhoVariance => NaturalParameterKind::RhoVariance,
            O::RhoCovariance => NaturalParameterKind::RhoCovariance,
        },
        chart: descriptor.chart.clone(),
        lower_bound: descriptor.lower_bound,
        upper_bound: descriptor.upper_bound,
        percent_rse_meaningful: descriptor.percent_rse_meaningful,
        derivation: descriptor
            .derivation
            .clone()
            .unwrap_or(ParameterDerivation::Independent),
        endpoint: None,
    }
}

impl SirField for OccasionSir<'_> {
    type Report = crate::occasion_uncertainty::OccasionParameterUncertaintyReport;
    type Provenance = crate::geometric_uncertainty_occasion::OccasionMetricProvenance;

    fn coordinates(&self) -> Result<Vec<f64>> {
        self.field.coordinates()
    }
    fn coordinates_from_natural_values(&self, natural: &[f64]) -> Result<Vec<f64>> {
        self.field.coordinates_from_natural_values(natural)
    }
    fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        self.field.parameter_point_at(coordinates)
    }
    fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        self.field
            .laplace_evaluation_from(coordinates, self.starts.as_ref())
    }
    fn mode_starts(&self) -> Option<SirModeStarts> {
        self.starts.as_ref().map(|modes| (&modes.starts).into())
    }
    fn sir_parameters(&self) -> Result<Vec<SirParameter>> {
        use crate::geometric_uncertainty_occasion::OccasionNaturalParameterKind as O;
        Ok(self
            .field
            .natural_parameter_descriptors()?
            .into_iter()
            .map(|descriptor| SirParameter {
                inflation: match descriptor.kind {
                    O::ResidualScale => SirInflation::Residual,
                    O::OmegaVariance
                    | O::OmegaCovariance
                    | O::PiVariance
                    | O::PiCovariance
                    | O::RhoVariance
                    | O::RhoCovariance => SirInflation::Omega,
                    O::FixedReal
                    | O::FixedPositive
                    | O::FixedBounded
                    | O::FixedGreaterThan
                    | O::FixedLessThan
                    | O::FixedNonnegative => SirInflation::FixedEffect,
                },
                independent: descriptor.derivation.is_none(),
                constant: matches!(
                    descriptor.derivation,
                    Some(ParameterDerivation::HeldFixed { .. } | ParameterDerivation::FixedZero)
                ),
                completed: matches!(
                    descriptor.derivation,
                    Some(
                        ParameterDerivation::TiedTo { .. }
                            | ParameterDerivation::Derived { .. }
                            | ParameterDerivation::HeldCorrelation { .. }
                    )
                ),
                frem_reference_cell: false,
                name: descriptor.parameter,
            })
            .collect())
    }
    fn parameter_names(&self) -> Result<Vec<String>> {
        Ok(self.field.parameter_names())
    }
    fn block_kind(&self) -> mantra_information::BlockKind {
        self.field.block_kind()
    }
    fn objective_label(&self) -> String {
        self.field
            .provenance()
            .map_or_else(|_| "the occasion-aware objective".into(), |p| p.objective)
    }
    fn provenance(&self) -> Result<Self::Provenance> {
        self.field.provenance()
    }
    fn fit_qualified(&self) -> bool {
        let fit = &self.fit_qualification;
        fit.converged
            && fit.all_subjects_evaluated
            && fit.no_subject_failures
            && fit.no_non_converged_subjects
            && fit.no_boundary_diagnostics
    }
    fn build_report(&self, parts: SirReportParts<'_, Self::Provenance>) -> Result<Self::Report> {
        let parameters = self.field.natural_parameter_descriptors()?;
        let natural: Vec<_> = parameters
            .iter()
            .map(occasion_descriptor_as_natural)
            .collect();
        let parameter_summaries = build_parameter_summaries(
            &natural,
            &parts.fitted_point,
            parts.final_points,
            &parts.request.quantile_probabilities,
            parts.coordinate_variance,
            parts.natural_variance,
        )
        .into_iter()
        .zip(&parameters)
        .map(
            |(summary, descriptor)| crate::occasion_uncertainty::OccasionParameterSummary {
                descriptor: descriptor.clone(),
                coordinate: summary.coordinate,
                natural: summary.natural,
                relative_standard_error_percent: summary.relative_standard_error_percent,
                relative_standard_error_status: summary.relative_standard_error_status,
            },
        )
        .collect();
        let draws = parts.resample_draw_request();
        let counts = parts.counts();
        let metric = parts.metric_report();
        let request = parts.request;
        let objective = self.objective_label();
        Ok(
            crate::occasion_uncertainty::OccasionParameterUncertaintyReport {
                schema_version:
                    crate::occasion_uncertainty::OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
                status: parts.status,
                diagnostics: parts.diagnostics,
                source_model_hash: self.source_model_hash.clone(),
                fitted_model_hash: self.fitted_model_hash.clone(),
                request: crate::occasion_uncertainty::OccasionParameterUncertaintyRequest {
                    schema_version:
                        crate::occasion_uncertainty::OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA
                            .into(),
                    provider: UncertaintyProvider::Sir,
                    chart: ParameterChart::ModelDeclaredProduct,
                    finite_difference_step: request.finite_difference_step,
                    regularization: request.regularization.clone(),
                    draws: Some(draws),
                    d_ofv: Some(request.d_ofv.clone()),
                    // Its weights read the censored likelihood itself.
                    observation_limits: None,
                },
                runtime_policy: self.policy.clone(),
                fitted_point: parts.fitted_point,
                parameters,
                metric,
                metric_spectrum: parts.spectrum.clone(),
                provenance: crate::occasion_uncertainty::OccasionUncertaintyProvenance {
                    provider: UncertaintyProvider::Sir,
                    metric: parts.proposal_metric,
                    chart:
                        "declared fixed-effect domains; Omega, Pi and Rho row-major log-Cholesky; \
                        declared residual domains (the occasion-aware joint chart)"
                            .into(),
                    covariance_approximation: SIR_COVARIANCE_APPROXIMATION.into(),
                    draw_construction: Some(DrawConstruction::SamplingImportanceResampling),
                    draw_approximation: Some(SIR_DRAW_APPROXIMATION.into()),
                    sampling_stream: Some(SIR_SAMPLING_STREAM.into()),
                    d_ofv_assessment: d_ofv_assessment(&objective),
                    effective_relative_ridge: parts.effective_ridge,
                },
                counts,
                draws: parts.draws,
                parameter_summaries,
                coordinate_matrix_summary: parts.empirical_coordinates.clone(),
                natural_matrix_summary: parts.empirical_natural.clone(),
                draw_coordinate_matrix_summary: Some(parts.empirical_coordinates),
                draw_natural_matrix_summary: Some(parts.empirical_natural),
                qualification: crate::occasion_uncertainty::OccasionUncertaintyQualification {
                    qualified: parts.qualified,
                    fit: self.fit_qualification.clone(),
                    metric: parts.spectrum.outcome,
                    draws: Some(parts.draw_qualification),
                    d_ofv: Some(parts.d_ofv),
                },
                block_evaluations: parts.block_record,
                observation_limits: None,
                posterior_local: None,
            },
        )
    }
}

impl AnySirReport {
    /// SIR's candidate-level denominators.
    pub fn candidate_counts(&self) -> &SirCandidateCounts {
        match self {
            Self::SingleLevel(report) => &report.candidate_counts,
            Self::Occasion(report) => &report.candidate_counts,
        }
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        match self {
            Self::SingleLevel(report) => &report.diagnostics,
            Self::Occasion(report) => &report.diagnostics,
        }
    }

    /// Whether the resample's report qualifies.
    pub fn qualified(&self) -> bool {
        match self {
            Self::SingleLevel(report) => report.uncertainty.qualification.qualified,
            Self::Occasion(report) => report.uncertainty.qualification.qualified,
        }
    }

    /// The resample's own uncertainty report, serialized as its structure's type.
    pub fn uncertainty(&self) -> AnySirUncertainty<'_> {
        match self {
            Self::SingleLevel(report) => AnySirUncertainty::SingleLevel(&report.uncertainty),
            Self::Occasion(report) => AnySirUncertainty::Occasion(&report.uncertainty),
        }
    }
}

/// A SIR resample's report, serialized as its structure's own type.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(untagged)]
pub enum AnySirUncertainty<'a> {
    SingleLevel(&'a ParameterUncertaintyReport),
    Occasion(&'a crate::occasion_uncertainty::OccasionParameterUncertaintyReport),
}

/// SIR over a field's estimated parameters (issues #237, #353): the natural parameters that own
/// no coordinate are left out of the proposal. Those that never move (held values, structural
/// zeros) are put back at their fitted values; those the coordinates determine (`completed`: a
/// `same` replica, a relation's dependent, a held correlation's cell) are completed from each
/// candidate's coordinates. The proposal and its weights are then over the free natural values,
/// whose Jacobian determinant to the coordinates is the square block's.
struct FreeNatural<'a, F: SirField> {
    inner: &'a F,
    /// The estimated parameters' indices in the field's natural order.
    free: Vec<usize>,
    /// Whether any parameter is completed from the coordinates rather than held.
    completed: bool,
    /// The field's fitted point, every natural parameter in it.
    fitted: ParameterPoint,
}

impl<F: SirField> FreeNatural<'_, F> {
    fn expand(&self, free: &[f64]) -> Vec<f64> {
        let mut full = self.fitted.natural_values.clone();
        for (&index, value) in self.free.iter().zip(free) {
            full[index] = *value;
        }
        full
    }

    fn restrict(&self, mut point: ParameterPoint) -> ParameterPoint {
        point.natural_values = self.free.iter().map(|&i| point.natural_values[i]).collect();
        point.natural_jacobian = self
            .free
            .iter()
            .map(|&i| point.natural_jacobian[i].clone())
            .collect();
        point
    }

    fn expand_point(&self, point: &ParameterPoint) -> Result<ParameterPoint> {
        if self.completed {
            return self.inner.parameter_point_at(&point.coordinates);
        }
        let mut jacobian =
            vec![vec![0.0; point.coordinates.len()]; self.fitted.natural_values.len()];
        for (row, &index) in self.free.iter().enumerate() {
            jacobian[index] = point.natural_jacobian[row].clone();
        }
        Ok(ParameterPoint {
            coordinates: point.coordinates.clone(),
            natural_values: self.expand(&point.natural_values),
            natural_jacobian: jacobian,
            log_abs_natural_jacobian_determinant: point.log_abs_natural_jacobian_determinant,
        })
    }

    /// A draw's complete natural vector: its free values with the held ones put back, or, where
    /// values are completed, the field's own at the draw's coordinates.
    fn expand_draw(&self, free: Vec<f64>, coordinates: Option<&[f64]>) -> Result<Vec<f64>> {
        match coordinates {
            Some(coordinates) if self.completed => {
                Ok(self.inner.parameter_point_at(coordinates)?.natural_values)
            }
            _ => Ok(self.expand(&free)),
        }
    }
}

impl<F: SirField> SirField for FreeNatural<'_, F> {
    type Report = F::Report;
    type Provenance = F::Provenance;

    fn coordinates(&self) -> Result<Vec<f64>> {
        self.inner.coordinates()
    }
    fn coordinates_from_natural_values(&self, natural: &[f64]) -> Result<Vec<f64>> {
        let coordinates = self
            .inner
            .coordinates_from_natural_values(&self.expand(natural))?;
        if self.completed {
            // The completed values in `expand` are the fitted ones, which the map must not read:
            // the free values the coordinates give back are the ones proposed, or the candidate
            // is refused by name rather than evaluated somewhere else.
            let back = self.inner.parameter_point_at(&coordinates)?;
            for (&index, &value) in self.free.iter().zip(natural) {
                let returned = back.natural_values[index];
                if (returned - value).abs() > 1e-9 * value.abs().max(1.0) {
                    return Err(MantraError::Validation(format!(
                        "SIR candidate: natural parameter {index} maps to coordinates that give \
                         {returned} back, not the proposed {value}"
                    )));
                }
            }
        }
        Ok(coordinates)
    }
    fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        Ok(self.restrict(self.inner.parameter_point_at(coordinates)?))
    }
    fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        self.inner.laplace_evaluation_at(coordinates)
    }
    fn evaluates_together(&self) -> Result<bool> {
        self.inner.evaluates_together()
    }
    fn laplace_evaluations_at(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<Result<mantra_information::ObjectiveEvaluation>>> {
        self.inner.laplace_evaluations_at(points)
    }
    fn mode_starts(&self) -> Option<SirModeStarts> {
        self.inner.mode_starts()
    }
    fn sir_parameters(&self) -> Result<Vec<SirParameter>> {
        let mut parameters = self.inner.sir_parameters()?;
        let keep: std::collections::BTreeSet<usize> = self.free.iter().copied().collect();
        let mut index = 0;
        parameters.retain(|_| {
            let kept = keep.contains(&index);
            index += 1;
            kept
        });
        Ok(parameters)
    }
    fn parameter_names(&self) -> Result<Vec<String>> {
        self.inner.parameter_names()
    }
    fn block_kind(&self) -> mantra_information::BlockKind {
        self.inner.block_kind()
    }
    fn objective_label(&self) -> String {
        self.inner.objective_label()
    }
    fn provenance(&self) -> Result<Self::Provenance> {
        self.inner.provenance()
    }
    fn fit_qualified(&self) -> bool {
        self.inner.fit_qualified()
    }
    fn build_report(&self, parts: SirReportParts<'_, Self::Provenance>) -> Result<Self::Report> {
        let final_points: Vec<ParameterPoint> = parts
            .final_points
            .iter()
            .map(|point| self.expand_point(point))
            .collect::<Result<_>>()?;
        let mut natural_variance = vec![0.0; self.fitted.natural_values.len()];
        for (&index, value) in self.free.iter().zip(parts.natural_variance) {
            natural_variance[index] = *value;
        }
        if self.completed {
            // A completed value's variance over the resample, as a free one's is.
            let free: std::collections::BTreeSet<usize> = self.free.iter().copied().collect();
            for (index, variance) in natural_variance.iter_mut().enumerate() {
                if !free.contains(&index) {
                    *variance = sample_variance(
                        &final_points
                            .iter()
                            .map(|point| point.natural_values[index])
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
        let draws = parts
            .draws
            .into_iter()
            .map(|mut draw| {
                draw.natural_values = draw
                    .natural_values
                    .map(|free| self.expand_draw(free, draw.coordinates.as_deref()))
                    .transpose()?;
                Ok(draw)
            })
            .collect::<Result<_>>()?;
        self.inner.build_report(SirReportParts {
            fitted_point: self.fitted.clone(),
            final_points: &final_points,
            natural_variance: &natural_variance,
            draws,
            ..parts
        })
    }
}
