//! Supported, provider-neutral population-parameter uncertainty contracts.
//!
//! The first supported provider is geometry-first uncertainty. Every result names its
//! realized-data/expected operator, chart, random-effect treatment, covariance approximation,
//! and numerical regularization. Optional draws additionally name their construction. Covariance
//! and draws are local frequentist approximations, not posterior samples or exact confidence
//! regions.
use mantra_types::math;

use crate::geometric_uncertainty::{
    ExperimentalMetricKind, ExperimentalMetricProvenance, NaturalParameterDescriptor,
    ParameterDerivation, ParameterPoint, PopulationMetricField,
};
use crate::metric_spectrum::{MetricOutcome, MetricSpectrum};
use crate::uncertainty_pipeline::{
    d_ofv_assessment_for, draw_approximation, draw_qualification, matrix_summaries, qualified,
    sampling_stream, simulate_draws, unqualified_diagnostics, RegularizedField,
    COVARIANCE_APPROXIMATION,
};
use crate::FitResult;
use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectFailure;
use mantra_manifolds::MetricTensor;
use mantra_model::MarginalApproximation;
use mantra_model::{ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.parameter-uncertainty-request/v1alpha1";
pub const PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.parameter-uncertainty-report/v1alpha1";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyProvider {
    #[default]
    Geometry,
    /// Iterative sampling-importance-resampling over the declared `LaplaceContinuous`
    /// objective (issue #108, `crate::sir`).
    Sir,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricOperator {
    #[default]
    FullObservedLaplaceHessian,
    ExpectedBlockProductInformation,
    /// The Louis information (issue #54, `docs/saem.md`): the exact marginal likelihood's
    /// observed information by Louis' identity over Metropolis-Hastings draws of each subject's
    /// random effects, with the default kernels. Opt-in, single-level plans; a report built on it
    /// is never qualified (its metric is known to Monte Carlo error only), and the dOFV test and
    /// connection-aware draws refuse it by name.
    CompleteDataLouisInformation {
        #[serde(default = "default_louis_seed")]
        seed: u64,
        #[serde(default = "default_louis_chains")]
        chains: usize,
        #[serde(default = "default_louis_burn_in_sweeps")]
        burn_in_sweeps: usize,
        #[serde(default = "default_louis_draws")]
        draws: usize,
    },
}

fn default_louis_seed() -> u64 {
    mantra_information::louis::LouisRequest::default().seed
}
fn default_louis_chains() -> usize {
    mantra_information::louis::LouisRequest::default().chains
}
fn default_louis_burn_in_sweeps() -> usize {
    mantra_information::louis::LouisRequest::default().burn_in_sweeps
}
fn default_louis_draws() -> usize {
    mantra_information::louis::LouisRequest::default().draws
}

impl MetricOperator {
    /// Whether the metric is a Monte Carlo estimate with no exact value to be measured against.
    pub fn is_monte_carlo(self) -> bool {
        matches!(self, Self::CompleteDataLouisInformation { .. })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterChart {
    #[default]
    ModelDeclaredProduct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DrawConstruction {
    Affine,
    ConnectionAware,
    /// The draws are the final resample of an iterative SIR run (`crate::sir`), not an
    /// affine/connection pushforward of a local metric. Only `sir::estimate_sir_uncertainty`
    /// emits it; geometry requests reject it.
    SamplingImportanceResampling,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct UncertaintyDrawRequest {
    pub count: usize,
    pub seed: u64,
    pub construction: DrawConstruction,
    pub quantile_probabilities: Vec<f64>,
    pub metric_derivative_step: f64,
    pub maximum_failure_fraction: f64,
}

impl Default for UncertaintyDrawRequest {
    fn default() -> Self {
        Self {
            count: 1_000,
            seed: 20260908,
            construction: DrawConstruction::Affine,
            quantile_probabilities: vec![0.025, 0.5, 0.975],
            metric_derivative_step: 2e-4,
            maximum_failure_fraction: 0.0,
        }
    }
}

/// How the selected metric is made invertible where it does not factor as it is. The metric is
/// factored first with no ridge; only if that fails is it factored at `initial_relative_ridge`,
/// then `multiplier` times more, for `maximum_attempts` ridged attempts (issue #106). A covariance
/// read from a ridged metric is reported, with the metric's spectrum, and is not qualified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricRegularizationPolicy {
    pub initial_relative_ridge: f64,
    pub multiplier: f64,
    pub maximum_attempts: usize,
}

impl Default for MetricRegularizationPolicy {
    fn default() -> Self {
        Self {
            initial_relative_ridge: 1e-6,
            multiplier: 10.0,
            maximum_attempts: 14,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DofvQualificationPolicy {
    /// One-sided DKW tail probability, e.g. 0.01 for a 99% band.
    pub alpha: f64,
}

impl Default for DofvQualificationPolicy {
    fn default() -> Self {
        Self { alpha: 0.01 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub metric_operator: MetricOperator,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "default_finite_difference_step")]
    pub finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    #[serde(default)]
    pub draws: Option<UncertaintyDrawRequest>,
    #[serde(default)]
    pub d_ofv: Option<DofvQualificationPolicy>,
    /// What the report does with a network's weights (issue #103): held at their estimates by
    /// default, so the covariance is of every other parameter conditional on them.
    #[serde(
        default,
        skip_serializing_if = "NetworkWeightTreatment::is_conditional"
    )]
    pub network_weights: NetworkWeightTreatment,
    /// The lower limits of quantification the records were reported under (issue #51): the metric
    /// is then the expected information of the reported records. Absent, a report over censored
    /// records names them and is not qualified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsRequest>,
}

/// What a parameter uncertainty report does with the weights of a model's declared networks
/// (issue #103, `docs/neural-networks.md`). Meaningless for a model without networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NetworkWeightTreatment {
    /// Every network weight is held at its estimate: the metric, covariance and draws are of the
    /// other parameters conditional on the weights, which take no standard error. A parameter the
    /// network can trade off against (an output's scale against `CL` in `CL * network(...)`, a
    /// network flux against a linear clearance) has a conditional standard error below its
    /// marginal one, so such a report is never qualified. The metric is computed on the
    /// parameters it reports, whatever the network's size.
    #[default]
    Conditional,
    /// The weights are parameters of the metric like any other: the full observed information,
    /// refused by name where its closure is too large (`FULL_CLOSURE_SUBJECT_BYTES_LIMIT`). A fit
    /// under `--ode-gradient contracted_adjoint` has it from that sweep, at any size (issue #455).
    Included,
}

impl NetworkWeightTreatment {
    fn is_conditional(&self) -> bool {
        *self == Self::Conditional
    }
}

/// The network weights a report was conditioned on (issue #103).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConditionalOnNetworkWeights {
    /// The networks whose weights were held, in declaration order.
    pub networks: Vec<mantra_types::SemanticId>,
    /// How many distinct weight parameters were held at their estimates.
    pub held_weights: usize,
}

fn default_finite_difference_step() -> f64 {
    1e-4
}

impl Default for ParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            metric_operator: MetricOperator::FullObservedLaplaceHessian,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: default_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
            network_weights: NetworkWeightTreatment::Conditional,
            observation_limits: None,
        }
    }
}

impl ParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported parameter uncertainty request schema {}",
                self.schema_version
            )));
        }
        if self.provider != UncertaintyProvider::Geometry {
            return Err(MantraError::Validation(
                "the geometry uncertainty request supports only provider `geometry`; SIR has its own request (`mantra sir`)".into(),
            ));
        }
        if let MetricOperator::CompleteDataLouisInformation {
            seed,
            chains,
            burn_in_sweeps,
            draws,
        } = self.metric_operator
        {
            mantra_information::louis::LouisRequest {
                seed,
                chains,
                burn_in_sweeps,
                draws,
                ..mantra_information::louis::LouisRequest::default()
            }
            .validate()?;
            if self.d_ofv.is_some() {
                return Err(MantraError::Validation(
                    "the dOFV test reads draws against the fit's own marginal approximation; a \
                     Louis information is the exact marginal likelihood's, known to Monte Carlo \
                     error, and the test is not calibrated for the pair (issue #54)"
                        .into(),
                ));
            }
            if self
                .draws
                .as_ref()
                .is_some_and(|draws| draws.construction == DrawConstruction::ConnectionAware)
            {
                return Err(MantraError::Validation(
                    "connection-aware draws differentiate the metric along the chart; a Louis \
                     information is a Monte Carlo estimate with no derivative to take (issue #54)"
                        .into(),
                ));
            }
        }
        if let Some(limits) = &self.observation_limits {
            limits.validate(self.draws.as_ref())?;
            if self.metric_operator != MetricOperator::ExpectedBlockProductInformation {
                return Err(MantraError::Validation(
                    "observation_limits declare an expected information's reporting rule: request \
                     metric_operator expected_block_product_information. The observed Hessian and \
                     the Louis information read the censored likelihood of the records as they \
                     were reported and need no limit declared"
                        .into(),
                ));
            }
        }
        validate_regularization_and_draws(
            self.finite_difference_step,
            &self.regularization,
            &self.draws,
            &self.d_ofv,
        )
    }
}

/// The regularization/draws/dOFV checks common to [`ParameterUncertaintyRequest::validate`] and
/// `OccasionParameterUncertaintyRequest::validate` (`occasion_uncertainty.rs`) — a pure extraction,
/// no behavior change for the eta-only request.
pub(crate) fn validate_regularization_and_draws(
    finite_difference_step: f64,
    regularization: &MetricRegularizationPolicy,
    draws: &Option<UncertaintyDrawRequest>,
    d_ofv: &Option<DofvQualificationPolicy>,
) -> Result<()> {
    if !finite_difference_step.is_finite() || finite_difference_step <= 0.0 {
        return Err(MantraError::Validation(
            "finite_difference_step must be positive and finite".into(),
        ));
    }
    if !regularization.initial_relative_ridge.is_finite()
        || regularization.initial_relative_ridge <= 0.0
        || !regularization.multiplier.is_finite()
        || regularization.multiplier <= 1.0
        || regularization.maximum_attempts == 0
    {
        return Err(MantraError::Validation(
            "regularization requires a positive finite initial ridge, multiplier greater than one, and at least one attempt".into(),
        ));
    }
    if let Some(draws) = draws {
        if draws.construction == DrawConstruction::SamplingImportanceResampling {
            return Err(MantraError::Validation(
                "SamplingImportanceResampling draws are produced by the SIR provider (`mantra sir`), not requested from the geometry provider".into(),
            ));
        }
        if draws.count < 2 {
            return Err(MantraError::Validation(
                "parameter uncertainty draw count must be at least two".into(),
            ));
        }
        if !draws.metric_derivative_step.is_finite() || draws.metric_derivative_step <= 0.0 {
            return Err(MantraError::Validation(
                "metric_derivative_step must be positive and finite".into(),
            ));
        }
        if !draws.maximum_failure_fraction.is_finite()
            || draws.maximum_failure_fraction < 0.0
            || draws.maximum_failure_fraction >= 1.0
        {
            return Err(MantraError::Validation(
                "maximum_failure_fraction must be in [0,1)".into(),
            ));
        }
        if draws.quantile_probabilities.is_empty()
            || draws
                .quantile_probabilities
                .iter()
                .any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0)
            || draws
                .quantile_probabilities
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err(MantraError::Validation(
                "quantile_probabilities must be non-empty, strictly increasing, and in (0,1)"
                    .into(),
            ));
        }
    }
    if let Some(d_ofv) = d_ofv {
        if draws.is_none() {
            return Err(MantraError::Validation(
                "d_ofv assessment requires uncertainty draws".into(),
            ));
        }
        if !d_ofv.alpha.is_finite() || d_ofv.alpha <= 0.0 || d_ofv.alpha >= 1.0 {
            return Err(MantraError::Validation(
                "d_ofv alpha must be in (0,1)".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantileValue {
    pub probability: f64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaleSummary {
    pub estimate: f64,
    pub variance: Option<f64>,
    pub standard_deviation: Option<f64>,
    pub median: Option<f64>,
    pub quantiles: Vec<QuantileValue>,
    pub minimum_lower_boundary_distance: Option<f64>,
    pub minimum_upper_boundary_distance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterSummary {
    pub descriptor: NaturalParameterDescriptor,
    /// `None` for a natural parameter that isn't independently estimated (a covariance-
    /// replication `TiedTo`/`FixedZero` entry, issues #98/#186) — it has no coordinate of its
    /// own to summarize, and none is fabricated. Always `Some` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MatrixSummary {
    pub parameters: Vec<String>,
    pub method: String,
    pub covariance: Option<Vec<Vec<f64>>>,
    pub correlation: Option<Vec<Vec<Option<f64>>>>,
    /// Why there is no matrix where one was computed: an entry that is not finite (issue #352;
    /// the empirical covariance of draws whose natural values overflow, as a collapsed variance's
    /// do). JSON has no infinity, so such a matrix is never written, rather than written as a
    /// `null` its own readers refuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyDraw {
    pub draw: usize,
    pub status: Status,
    pub standard_normal: Vec<f64>,
    pub coordinates: Option<Vec<f64>>,
    pub natural_values: Option<Vec<f64>>,
    pub objective: Option<f64>,
    pub delta_objective: Option<f64>,
    pub d_ofv: Option<f64>,
    pub error: Option<String>,
    /// The blocks whose conditional-mode search stopped short where this draw's objective was
    /// evaluated (issue #283): its value is in `objective` and the dOFV summary, read away from
    /// those blocks' modes. Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawCounts {
    pub requested: usize,
    pub evaluated: usize,
    pub successful: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DofvQualification {
    pub degrees_of_freedom: usize,
    pub empirical_cdf_direction: String,
    pub evaluated_draws: usize,
    pub maximum_chi_square_cdf_excess_over_empirical: Option<f64>,
    pub one_sided_dkw_allowance: Option<f64>,
    pub cdf_adequate: bool,
    pub below_fitted_objective: usize,
    /// Of `evaluated_draws`, the ones whose dOFV was read at a conditional-mode search that
    /// stopped short, at the draw or at the fitted point (issue #283). They stay in the summary
    /// and the report is not qualified while there is one. Absent when zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_draws: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawQualification {
    pub failure_fraction: f64,
    pub maximum_failure_fraction: f64,
    pub failure_fraction_adequate: bool,
    /// The failures were declared out of the qualification's denominator (SIR's
    /// `failed_evaluations: excluded`): `failure_fraction` is reported, not tested, and
    /// `failure_fraction_adequate` is true. Absent when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failures_excluded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitQualification {
    pub converged: bool,
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub all_subjects_evaluated: bool,
    pub no_subject_failures: bool,
    pub no_boundary_diagnostics: bool,
    pub failures: Vec<SubjectFailure>,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyQualification {
    pub qualified: bool,
    pub fit: FitQualification,
    /// What became of the selected metric at the fitted point (issue #106): the report is
    /// qualified only where it factored with no ridge.
    pub metric: MetricOutcome,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: ExperimentalMetricProvenance,
    pub chart: String,
    pub covariance_approximation: String,
    pub draw_construction: Option<DrawConstruction>,
    pub draw_approximation: Option<String>,
    pub sampling_stream: Option<String>,
    pub d_ofv_assessment: String,
    pub effective_relative_ridge: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricReport {
    pub parameters: Vec<String>,
    pub values: Vec<Vec<f64>>,
    /// Absent only under a population prior where the likelihood's metric factors at no declared
    /// ridge (issue #383): `values` are then the unregularized metric, and the report's
    /// covariance is the local posterior's alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_determinant: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: ParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<NaturalParameterDescriptor>,
    pub metric: MetricReport,
    /// The selected metric at the fitted point before any ridge: its spectrum in chart units and
    /// what the ridge escalation did with it (issue #106).
    pub metric_spectrum: MetricSpectrum,
    pub provenance: UncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<ParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: UncertaintyQualification,
    /// What the objective evaluations behind the draws said of their Laplace blocks (issue
    /// #283). Absent where every mode search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
    /// The local Gaussian approximation of the posterior of a fit under a population prior
    /// (issue #202): what qualifies such a report, its other covariance being the likelihood's at
    /// the posterior mode. Absent for every fit without a prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_local: Option<crate::population_prior::PosteriorLocalReport>,
    /// The network weights this report is conditional on (issue #103,
    /// [`NetworkWeightTreatment::Conditional`]); absent for a model without networks and for a
    /// report that includes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_on_network_weights: Option<ConditionalOnNetworkWeights>,
    /// The held-parameter request of the fit this report was estimated from (issue #421): its
    /// coordinates and draws are the held plan's, one per free coordinate. A reader applies the
    /// same request before it reads a draw (`--held-request`) and is refused, before any work,
    /// where its request differs. Absent for a fit that held nothing, and in a report written
    /// before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// What the expected information under declared limits was estimated from (issue #51); absent
    /// where the request declares none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsReport>,
}

impl ParameterUncertaintyReport {
    /// Refuses by name a report whose coordinates leave out network weights (issue #103), for a
    /// `reader` that applies its draws or covariance to the whole model: its coordinates are the
    /// model's without the held weights, so read positionally they would be misplaced.
    pub fn refuse_conditional_on_network_weights(&self, reader: &str) -> Result<()> {
        match &self.conditional_on_network_weights {
            Some(condition) => Err(MantraError::Validation(format!(
                "{reader} reads a parameter uncertainty report over every coordinate of the model, \
                 and this report is conditional on {} network weight(s) held at their estimates \
                 (network_weights: conditional, issue #103); request the report with \
                 `network_weights: included` where the full closure allows it",
                condition.held_weights
            ))),
            None => Ok(()),
        }
    }
}

/// Puts the source's probabilities back in a fitted `truncated_categorical` count law (issue
/// #458): a fit writes its estimate there. The law's kind, its number of probabilities and every
/// other field of the process stay as the fit reported them, so they are still compared.
fn reset_fitted_count_law(
    actual: &mut mantra_model::RandomEffectLevel,
    expected: &mantra_model::RandomEffectLevel,
) {
    use mantra_model::{RandomEffectLevel::InferredOccasion, SegmentCountLaw};
    if let (InferredOccasion(actual), InferredOccasion(expected)) = (actual, expected) {
        if let (
            SegmentCountLaw::TruncatedCategorical { initial: actual },
            SegmentCountLaw::TruncatedCategorical { initial: expected },
        ) = (&mut actual.count_law, &expected.count_law)
        {
            if actual.len() == expected.len() {
                actual.clone_from(expected);
            }
        }
    }
}

pub fn validate_fit_structure(
    base: &ScientificModel,
    fitted: &ScientificModel,
    held: Option<&mantra_model::held::HeldParameterRequest>,
) -> Result<()> {
    // A fit that held a correlation beside a later column ran with that pair's shared effect first
    // (issue #325): its blocks are compared in the order the source declares.
    let mut normalized = fitted.in_effect_order_of(base)?;
    if normalized.parameters.len() != base.parameters.len()
        || normalized.random_effects.len() != base.random_effects.len()
    {
        return Err(MantraError::Validation(
            "fit result does not match the supplied model package structure".into(),
        ));
    }
    for (actual, expected) in normalized.parameters.iter_mut().zip(&base.parameters) {
        actual.value = expected.value;
    }
    for (actual, expected) in normalized
        .random_effects
        .iter_mut()
        .zip(&base.random_effects)
    {
        actual.covariance = expected.covariance.clone();
        actual.covariance_cholesky = expected.covariance_cholesky.clone();
        reset_fitted_count_law(&mut actual.level, &expected.level);
    }
    // Issue #175: `population_mixture`'s `MixtureWeights::Fit.initial` is a fitted quantity
    // exactly like `parameters[].value`/`random_effects[].covariance` above — a fit is expected
    // to move it, so it's normalized away here too, not compared structurally.
    if let (Some(actual_mixture), Some(expected_mixture)) = (
        normalized.population_mixture.as_mut(),
        base.population_mixture.as_ref(),
    ) {
        if let (
            mantra_model::MixtureWeights::Fit {
                initial: actual_initial,
            },
            mantra_model::MixtureWeights::Fit {
                initial: expected_initial,
            },
        ) = (&mut actual_mixture.weights, &expected_mixture.weights)
        {
            *actual_initial = expected_initial.clone();
        }
    }
    if normalized != *base {
        return Err(MantraError::Validation(
            "fit result differs from the supplied model package beyond fitted parameter values and Omega".into(),
        ));
    }
    // Issue #199: the check above only establishes that *some* value/covariance changed where
    // holding permits it; it says nothing about whether a held entry specifically stayed put.
    // `random_effects[].effects` (block membership/order) was left untouched by the zeroing
    // above and is therefore already known identical between `base` and `fitted` at this point,
    // so the same index into a block's `effects` names the same effect in both.
    if let Some(held_request) = held {
        use mantra_model::held::HeldTarget;
        for target in &held_request.held {
            match target {
                HeldTarget::Parameter { id } => {
                    let base_value = base
                        .parameters
                        .iter()
                        .find(|p| p.id == *id)
                        .map(|p| p.value);
                    let fitted_value = fitted
                        .parameters
                        .iter()
                        .find(|p| p.id == *id)
                        .map(|p| p.value);
                    if base_value != fitted_value {
                        return Err(MantraError::Validation(format!(
                            "held parameter {} drifted from its declared value between the \
                             source model and the fitted result ({base_value:?} vs {fitted_value:?})",
                            id.0
                        )));
                    }
                }
                HeldTarget::CovarianceCell { block, effects }
                | HeldTarget::CorrelationCell { block, effects } => {
                    // Only the held cell is compared (issue #209): its variances are fit. A held
                    // covariance is compared to the bit; a held correlation (issue #325) is the
                    // ratio the chart holds to rounding, its covariance following the variances.
                    let correlation = matches!(target, HeldTarget::CorrelationCell { .. });
                    let cell = |model: &ScientificModel| -> Option<f64> {
                        let found = model.random_effects.iter().find(|b| b.id == *block)?;
                        let at = |id: &mantra_model::SemanticId| {
                            found.effects.iter().position(|e| e == id)
                        };
                        let (i, j) = (at(&effects[0])?, at(&effects[1])?);
                        Some(if correlation {
                            found.covariance[i][j]
                                / (found.covariance[i][i] * found.covariance[j][j]).sqrt()
                        } else {
                            found.covariance[i][j]
                        })
                    };
                    let (declared, reported) = (cell(base), cell(fitted));
                    let drifted = match (declared, reported) {
                        (Some(a), Some(b)) if correlation => (a - b).abs() > 1e-12,
                        (a, b) => a != b,
                    };
                    if declared.is_none() || drifted {
                        return Err(MantraError::Validation(format!(
                            "held covariance cell of {} and {} (block {}) drifted from its \
                             declared value between the source model and the fitted result \
                             ({declared:?} vs {reported:?})",
                            effects[0].0, effects[1].0, block.0
                        )));
                    }
                }
                HeldTarget::RandomEffectGroup { block, effects } => {
                    let base_block = base
                        .random_effects
                        .iter()
                        .find(|b| b.id == *block)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "held-parameter request names random-effect block {}, which the \
                                 source model does not declare",
                                block.0
                            ))
                        })?;
                    let fitted_block = fitted
                        .random_effects
                        .iter()
                        .find(|b| b.id == *block)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "held-parameter request names random-effect block {}, which the \
                                 fitted model does not declare",
                                block.0
                            ))
                        })?;
                    for effect in effects {
                        let index = base_block
                            .effects
                            .iter()
                            .position(|e| e == effect)
                            .ok_or_else(|| {
                                MantraError::Validation(format!(
                                    "held-parameter request names effect {}, which is not one of \
                                     block {}'s own effects",
                                    effect.0, block.0
                                ))
                            })?;
                        if base_block.covariance[index] != fitted_block.covariance[index] {
                            return Err(MantraError::Validation(format!(
                                "held random-effect group effect {} (block {}) drifted from its \
                                 declared covariance row between the source model and the \
                                 fitted result",
                                effect.0, block.0
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn metric_kind(operator: MetricOperator) -> ExperimentalMetricKind {
    match operator {
        MetricOperator::FullObservedLaplaceHessian => {
            ExperimentalMetricKind::ObservedLaplaceHessian
        }
        MetricOperator::ExpectedBlockProductInformation => {
            ExperimentalMetricKind::ExpectedBlockProduct
        }
        MetricOperator::CompleteDataLouisInformation {
            seed,
            chains,
            burn_in_sweeps,
            draws,
        } => ExperimentalMetricKind::CompleteDataLouis {
            seed,
            chains,
            burn_in_sweeps,
            draws,
        },
    }
}

/// The marginal approximation a fit optimized (issue #252), read back from its declaration: the
/// uncertainty family evaluates curvature and objective values under the same approximation, or it
/// would report Laplace numbers for an adaptive Gauss-Hermite estimate.
pub(crate) fn fit_marginal_approximation(fit: &FitResult) -> Result<MarginalApproximation> {
    match &fit.marginal_approximation {
        None => Ok(MarginalApproximation::LaplaceContinuous),
        // Read back by the declared objective's name, so an expected-curvature fit (one node,
        // issue #222) is never re-read as Laplace.
        Some(declaration) => declaration.approximation(),
    }
}

/// The field and its regularized metric, `shape` applied to the field's own (the SIR
/// block covariance keeps only part of it), named by `operator`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn regularized_field_and_metric_shaped_for<'a>(
    model: &'a mantra_model::ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    approximation: MarginalApproximation,
    kind: ExperimentalMetricKind,
    finite_difference_step: f64,
    regularization: &MetricRegularizationPolicy,
    operator: impl FnOnce(&PopulationMetricField<'a>) -> String,
    shape: impl Fn(&mut Vec<Vec<f64>>),
) -> Result<RegularizedField<PopulationMetricField<'a>>> {
    crate::uncertainty_pipeline::escalate_ridge_shaped(
        regularization,
        operator,
        |ridge| {
            PopulationMetricField::new_with_approximation(
                model,
                population,
                policy,
                approximation,
                kind,
                finite_difference_step,
                ridge,
            )
        },
        shape,
    )
}

pub(crate) fn empirical_quantile(values: &[f64], probability: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    mantra_types::quantile::quantile_sorted(
        &ordered,
        probability,
        mantra_types::quantile::QuantileType::Type7,
    )
    .expect("a non-empty sample and a probability in [0, 1]")
}

pub(crate) fn scale_summary(
    values: &[f64],
    estimate: f64,
    variance: f64,
    probabilities: &[f64],
    lower: Option<f64>,
    upper: Option<f64>,
) -> ScaleSummary {
    let variance = (variance.is_finite() && variance >= 0.0).then_some(variance);
    ScaleSummary {
        estimate,
        variance,
        standard_deviation: variance.map(f64::sqrt),
        median: (!values.is_empty()).then(|| empirical_quantile(values, 0.5)),
        quantiles: probabilities
            .iter()
            .filter(|_| !values.is_empty())
            .map(|probability| QuantileValue {
                probability: *probability,
                value: empirical_quantile(values, *probability),
            })
            .collect(),
        minimum_lower_boundary_distance: (!values.is_empty())
            .then(|| {
                lower.map(|bound| {
                    values
                        .iter()
                        .map(|value| value - bound)
                        .fold(f64::INFINITY, f64::min)
                })
            })
            .flatten(),
        minimum_upper_boundary_distance: (!values.is_empty())
            .then(|| {
                upper.map(|bound| {
                    values
                        .iter()
                        .map(|value| bound - value)
                        .fold(f64::INFINITY, f64::min)
                })
            })
            .flatten(),
    }
}

pub(crate) fn covariance_summary(
    parameters: Vec<String>,
    method: impl Into<String>,
    covariance: Vec<Vec<f64>>,
) -> MatrixSummary {
    let d = parameters.len();
    let not_finite: Vec<&str> = (0..d)
        .filter(|&i| (0..d).any(|j| !covariance[i][j].is_finite()))
        .map(|i| parameters[i].as_str())
        .collect();
    if !not_finite.is_empty() {
        let unavailable = format!(
            "the covariance is not finite in the rows of {}",
            not_finite.join(", ")
        );
        return MatrixSummary {
            parameters,
            method: method.into(),
            covariance: None,
            correlation: None,
            unavailable: Some(unavailable),
        };
    }
    let correlation = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| {
                    let denominator = (covariance[i][i] * covariance[j][j]).sqrt();
                    (denominator.is_finite() && denominator > 0.0)
                        .then_some(covariance[i][j] / denominator)
                })
                .collect()
        })
        .collect();
    MatrixSummary {
        parameters,
        method: method.into(),
        covariance: Some(covariance),
        correlation: Some(correlation),
        unavailable: None,
    }
}

pub(crate) fn empirical_matrix_summary(
    parameters: Vec<String>,
    rows: &[Vec<f64>],
) -> MatrixSummary {
    if rows.len() < 2 {
        return MatrixSummary {
            parameters,
            method: "empirical covariance of successful draws".into(),
            covariance: None,
            correlation: None,
            unavailable: None,
        };
    }
    let d = parameters.len();
    let means: Vec<f64> = (0..d)
        .map(|column| rows.iter().map(|row| row[column]).sum::<f64>() / rows.len() as f64)
        .collect();
    let mut covariance = vec![vec![0.0; d]; d];
    for row in rows {
        for i in 0..d {
            for j in 0..d {
                covariance[i][j] += (row[i] - means[i]) * (row[j] - means[j]);
            }
        }
    }
    for row in &mut covariance {
        for value in row {
            *value /= (rows.len() - 1) as f64;
        }
    }
    covariance_summary(
        parameters,
        "empirical covariance of successful draws",
        covariance,
    )
}

pub(crate) fn inverse_metric(metric: &MetricTensor) -> Result<Vec<Vec<f64>>> {
    let dimension = metric.dimension();
    let mut inverse = vec![vec![0.0; dimension]; dimension];
    for column in 0..dimension {
        let mut basis = vec![0.0; dimension];
        basis[column] = 1.0;
        let solution = metric.inverse_action(&basis)?;
        for row in 0..dimension {
            inverse[row][column] = solution[row];
        }
    }
    Ok(inverse)
}

/// `J * coordinate * J^T`. `jacobian` is `natural_dimension x coordinate_dimension` — square
/// (`natural_dimension == coordinate_dimension`) for every model without covariance replication
/// (issues #98/#186), rectangular (more natural rows than free coordinate columns) for one with
/// it, since a replica's natural entry has no coordinate of its own. The inner contraction must
/// run over `coordinate`'s own dimension, not `jacobian`'s row count, or a rectangular Jacobian
/// indexes past the end of each row.
pub(crate) fn delta_covariance(jacobian: &[Vec<f64>], coordinate: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let natural_dimension = jacobian.len();
    let coordinate_dimension = coordinate.len();
    let mut result = vec![vec![0.0; natural_dimension]; natural_dimension];
    for i in 0..natural_dimension {
        for j in 0..natural_dimension {
            result[i][j] = (0..coordinate_dimension)
                .flat_map(|a| {
                    (0..coordinate_dimension)
                        .map(move |b| jacobian[i][a] * coordinate[a][b] * jacobian[j][b])
                })
                .sum();
        }
    }
    result
}

pub(crate) fn chi_square_cdf(value: f64, degrees_of_freedom: usize) -> f64 {
    mantra_model::chi_square::cdf(value, degrees_of_freedom)
}

pub(crate) fn d_ofv_qualification(
    values: &[f64],
    dimension: usize,
    policy: &DofvQualificationPolicy,
    below_fitted_objective: usize,
    unconverged_draws: usize,
) -> DofvQualification {
    let (maximum_excess, allowance, cdf_adequate) = if values.is_empty() {
        (None, None, false)
    } else {
        let mut ordered = values.to_vec();
        ordered.sort_by(f64::total_cmp);
        let maximum = ordered
            .iter()
            .enumerate()
            .map(|(index, value)| {
                // The supremum of F_chi-square - F_empirical occurs at the left limit of
                // an empirical jump, where the empirical CDF is index / n.
                chi_square_cdf(*value, dimension) - index as f64 / ordered.len() as f64
            })
            .fold(0.0, f64::max);
        let allowance = (math::ln(policy.alpha.recip()) / (2.0 * ordered.len() as f64)).sqrt();
        (Some(maximum), Some(allowance), maximum <= allowance)
    };
    DofvQualification {
        degrees_of_freedom: dimension,
        empirical_cdf_direction: "dOFV quantile curve at or below chi-square; equivalently chi-square CDF does not exceed the empirical CDF beyond the one-sided band".into(),
        evaluated_draws: values.len(),
        maximum_chi_square_cdf_excess_over_empirical: maximum_excess,
        one_sided_dkw_allowance: allowance,
        cdf_adequate,
        below_fitted_objective,
        unconverged_draws,
    }
}

/// Validates the package and fit, then recompiles the fitted plan exactly as every supported
/// population uncertainty provider needs it: series-backed covariates bound, occasion rules
/// checked against the event declarations, and the fit's held parameters re-applied. Returns the
/// source and fitted model hashes with the plan.
pub fn compile_fitted_plan(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> Result<(String, String, mantra_model::ExecutableModelPlan)> {
    package.validate()?;
    validate_fit_structure(&package.scientific_model, &fit.model, fit.held.as_ref())?;

    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let model = compile_with_held(&fitted_package, fit.held.as_ref(), population)?;
    Ok((source_model_hash, fitted_model_hash, model))
}

/// The source and fitted model hashes, the plan an uncertainty report is read on, and the network
/// weights it holds with their names, where it holds any.
type UncertaintyPlan = (
    String,
    String,
    mantra_model::ExecutableModelPlan,
    Option<(ConditionalOnNetworkWeights, Vec<String>)>,
);

/// [`compile_fitted_plan`] for the uncertainty step: under
/// [`NetworkWeightTreatment::Conditional`] every weight of a declared network the fit did not
/// already hold is held at its estimate as well (issue #103), and what was held is returned.
fn compile_fitted_plan_for_uncertainty(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    treatment: NetworkWeightTreatment,
) -> Result<UncertaintyPlan> {
    let (source_model_hash, fitted_model_hash, model) =
        compile_fitted_plan(package, fit, population)?;
    if treatment == NetworkWeightTreatment::Included || fit.model.networks.is_empty() {
        return Ok((source_model_hash, fitted_model_hash, model, None));
    }
    use mantra_model::held::{HeldParameterRequest, HeldTarget};
    let mut targets = fit
        .held
        .as_ref()
        .map_or_else(Vec::new, |held| held.held.clone());
    let already = |id: &mantra_types::SemanticId| {
        targets
            .iter()
            .any(|target| matches!(target, HeldTarget::Parameter { id: held } if held == id))
    };
    let mut weights: Vec<mantra_types::SemanticId> = Vec::new();
    for network in &fit.model.networks {
        for id in network.parameters() {
            if !already(&id) && !weights.contains(&id) {
                weights.push(id);
            }
        }
    }
    if weights.is_empty() {
        return Ok((source_model_hash, fitted_model_hash, model, None));
    }
    let held_weights = weights.len();
    let names = weights.iter().map(|id| id.0.clone()).collect();
    targets.extend(weights.into_iter().map(|id| HeldTarget::Parameter { id }));
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let model = compile_with_held(
        &fitted_package,
        Some(&HeldParameterRequest::new(targets)),
        population,
    )?;
    Ok((
        source_model_hash,
        fitted_model_hash,
        model,
        Some((
            ConditionalOnNetworkWeights {
                networks: fit
                    .model
                    .networks
                    .iter()
                    .map(|network| network.id.clone())
                    .collect(),
                held_weights,
            },
            names,
        )),
    ))
}

/// Compiles a package against a population as every fitted-point consumer needs it: the occasion
/// rule checked against the event declarations (issue #211), series-backed covariates classified
/// and bound (issue #60), and a held-parameter request re-resolved and applied (issue #199). The
/// one place a plan is rebuilt outside `mantra_cli`'s `compile_checked`; `compile_fitted_plan` and
/// the covariate screen's candidate plans go through it.
pub fn compile_with_held(
    package: &ModelPackage,
    held: Option<&mantra_model::held::HeldParameterRequest>,
    population: &SegmentedPopulation,
) -> Result<mantra_model::ExecutableModelPlan> {
    let model = package.compile()?;
    // Issue #211: `compile()` never checks an occasion rule's series/tag references against the
    // event document's declarations either (same reasoning as the covariate check below) — this
    // recompiled plan bypasses `mantra_cli`'s `compile_checked` chokepoint entirely, so a
    // `--model` that declares an occasion-level block needs its own check here.
    if let Some(occasion_block) = model.occasion_block.as_ref() {
        mantra_engine::occasions::validate_rule_against_declarations(
            occasion_block.observed_rule("the parameter uncertainty of an occasion-level fit")?,
            &population.declarations,
        )?;
    }
    // Issue #60, Stage 2: `compile()` alone never classifies/binds a series-backed covariate
    // (model and data are separate artifacts) — a recompiled plan needs the same
    // classify-then-bind pass `mantra_cli`'s own `compile_checked` already runs. A provable no-op
    // for every model that reads no covariate.
    let model =
        mantra_engine::covariates::bind_series_backed_covariates(model, &population.declarations)?;
    // Issue #199: `compile()` never carries a held annotation (holding lives outside
    // `ScientificModel` entirely) — re-resolve and re-apply the held set, so
    // `natural_parameter_descriptors()`/`coordinates()` see the identical held set the fit used.
    match held {
        Some(request) => {
            let held =
                mantra_model::held::resolve_held_parameters(&package.scientific_model, request)?;
            model.with_held_parameters(&held)
        }
        None => Ok(model),
    }
}

/// Issue #100: the output-trace report of a finished plain population fit, evaluated on the
/// fitted model: fitted estimates, and the fit's own conditional modes as the `conditional_modes`
/// context. The report records the fitted package's model hash (what the estimates were produced
/// from), so it is stamped against the fit's evaluation rather than the source package.
pub fn fitted_output_trace(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    event_fingerprint: &str,
    request: &mantra_engine::output_trace::OutputTraceRequest,
    solver: mantra_model::GenericOdeSolverPolicy,
    threads: usize,
) -> Result<mantra_engine::output_trace::OutputTraceReport> {
    let (_, fitted_hash, plan) = compile_fitted_plan(package, fit, population)?;
    let inputs = mantra_engine::output_trace::OutputTraceInputs {
        model_hash: fitted_hash.clone(),
        event_fingerprint: event_fingerprint.to_string(),
        solver,
        threads,
        evaluation: Some(mantra_engine::output_trace::EvaluationArtifact {
            evaluation: (&fit.population_evaluation).into(),
            model_hash: Some(fitted_hash),
            event_fingerprint: Some(event_fingerprint.to_string()),
        }),
    };
    mantra_engine::output_trace::compute_output_traces(&plan, population, request, &inputs)
}

/// Per-parameter coordinate/natural summaries of a set of successful draws. The reported
/// `variance` of each scale is supplied by the caller (`coordinate_variance` per free
/// coordinate, `natural_variance` per natural parameter): the geometry provider passes its
/// model-based delta-method variances, the SIR provider the empirical variance of its resample.
pub(crate) fn build_parameter_summaries(
    parameters: &[NaturalParameterDescriptor],
    fitted_point: &ParameterPoint,
    successful_points: &[ParameterPoint],
    probabilities: &[f64],
    coordinate_variance: &[f64],
    natural_variance: &[f64],
) -> Vec<ParameterSummary> {
    // Issues #98/#186: `parameters`/`fitted_point.natural_values` (one entry per natural
    // parameter, including a replica's) is longer than `coordinates`/`fitted_point.coordinates`
    // (one entry per *free* coordinate) whenever the model declares covariance replication. A
    // natural parameter has its own coordinate iff it is `Independent` (never a replica or a
    // forced-zero cross term) — and, walked in `parameters`' own declared order, the k-th
    // `Independent` entry is exactly the k-th coordinate (`natural_parameter_descriptors()` and
    // `coordinates()`/`apply_coordinates()` build both lists in the identical fixed/residual/
    // omega-lower-triangle order, and covariance replication only ever removes entries from the
    // *tail* of that correspondence, never reorders it). A `TiedTo`/`FixedZero` parameter has no
    // coordinate of its own; its `coordinate` summary is honestly omitted rather than fabricated.
    let mut coordinate_index_of = Vec::with_capacity(parameters.len());
    let mut next_coordinate_index = 0usize;
    for descriptor in parameters {
        if matches!(descriptor.derivation, ParameterDerivation::Independent) {
            coordinate_index_of.push(Some(next_coordinate_index));
            next_coordinate_index += 1;
        } else {
            coordinate_index_of.push(None);
        }
    }
    debug_assert_eq!(next_coordinate_index, fitted_point.coordinates.len());
    parameters
        .iter()
        .enumerate()
        .map(|(index, descriptor)| {
            let natural_values = successful_points
                .iter()
                .map(|point| point.natural_values[index])
                .collect::<Vec<_>>();
            let coordinate = coordinate_index_of[index].map(|coordinate_index| {
                let coordinate_values = successful_points
                    .iter()
                    .map(|point| point.coordinates[coordinate_index])
                    .collect::<Vec<_>>();
                scale_summary(
                    &coordinate_values,
                    fitted_point.coordinates[coordinate_index],
                    coordinate_variance[coordinate_index],
                    probabilities,
                    None,
                    None,
                )
            });
            let mut natural = scale_summary(
                &natural_values,
                fitted_point.natural_values[index],
                natural_variance[index],
                probabilities,
                descriptor.lower_bound,
                descriptor.upper_bound,
            );
            // Issue #199: a held parameter's natural-scale variance/SD would otherwise come out
            // as an honest-looking but misleading exact `0.0` from the delta method (its
            // natural-Jacobian row is all-zero: it depends on no free coordinate) — force `None`
            // instead, per `ParameterDerivation::HeldFixed`'s own contract. `median`/`quantiles`/
            // boundary distances are left alone: since a held value never moves across draws,
            // they honestly all equal the declared value, which is not a fabricated claim.
            if matches!(descriptor.derivation, ParameterDerivation::HeldFixed { .. }) {
                natural.variance = None;
                natural.standard_deviation = None;
            }
            let relative_standard_error_percent = descriptor
                .percent_rse_meaningful
                .then(|| {
                    natural
                        .standard_deviation
                        .map(|sd| 100.0 * sd / fitted_point.natural_values[index].abs())
                })
                .flatten()
                .filter(|value| value.is_finite());
            ParameterSummary {
                descriptor: descriptor.clone(),
                coordinate,
                natural,
                relative_standard_error_percent,
                relative_standard_error_status: if relative_standard_error_percent.is_some() {
                    "reported_for_natural_ratio_scale".into()
                } else {
                    "omitted_for_non_ratio_coupled_or_undefined_quantity".into()
                },
            }
        })
        .collect()
}

/// How far the fit an eta-only report is built on can be relied on: convergence, every subject
/// evaluated, no failures, no boundary diagnostics.
pub(crate) fn fit_qualification(
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> FitQualification {
    FitQualification {
        converged: fit.converged,
        total_subjects: population.subjects.len(),
        evaluated_subjects: fit.population_evaluation.evaluated_subjects,
        failed_subjects: fit.population_evaluation.failed_subjects,
        all_subjects_evaluated: fit.population_evaluation.evaluated_subjects
            == population.subjects.len(),
        no_subject_failures: fit.population_evaluation.failed_subjects == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
        failures: fit.population_evaluation.failures.clone(),
        boundary_diagnostics: fit.boundary_diagnostics.clone(),
    }
}

/// Refuses, before a fit runs, what its uncertainty step would refuse of the request alone: an
/// invalid request, and draws or the dOFV check for a fit under a population prior (issue #323).
/// What is left for the step after the fit is evaluating the uncertainty at the fitted point.
pub fn check_uncertainty_request_before_fit(
    request: &ParameterUncertaintyRequest,
    under_population_prior: bool,
) -> Result<()> {
    request.validate()?;
    crate::population_prior::posterior::refuse_frequentist_calibration(
        under_population_prior,
        request.draws.is_some(),
        request.d_ofv.is_some(),
        "the fit's parameter uncertainty",
    )
}

/// Estimates `fit`'s parameter uncertainty and stores the report on it; where the estimate ends in
/// a named error, stores that error in `uncertainty_unavailable` instead and keeps the fit (issue
/// #323: the outcome `validation/uncertainty_failure` calls unavailable). Returns the error where
/// there was one.
pub fn record_parameter_uncertainty(
    package: &ModelPackage,
    fit: &mut FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &ParameterUncertaintyRequest,
) -> Option<String> {
    // Issue #382: a fit that estimated nothing has no uncertainty to report, and that is no failure.
    if fit.uncertainty_not_applicable.is_some() {
        return None;
    }
    match estimate_parameter_uncertainty(package, fit, population, policy, request) {
        Ok(report) => {
            fit.uncertainty = Some(report);
            fit.uncertainty_unavailable = None;
            None
        }
        Err(error) => {
            let reason = error.to_string();
            fit.uncertainty = None;
            fit.uncertainty_unavailable = Some(reason.clone());
            Some(reason)
        }
    }
}

pub fn estimate_parameter_uncertainty(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &ParameterUncertaintyRequest,
) -> Result<ParameterUncertaintyReport> {
    request.validate()?;
    if let Some(reason) = &fit.uncertainty_not_applicable {
        return Err(MantraError::Validation(format!(
            "estimate_parameter_uncertainty: {reason}"
        )));
    }
    crate::group_lasso::refuse_penalized(fit, "estimate_parameter_uncertainty")?;
    crate::population_prior::posterior::refuse_frequentist_calibration(
        fit.population_prior.is_some(),
        request.draws.is_some(),
        request.d_ofv.is_some(),
        "estimate_parameter_uncertainty",
    )?;
    let (source_model_hash, fitted_model_hash, model, held_weights) =
        compile_fitted_plan_for_uncertainty(package, fit, population, request.network_weights)?;
    // Issue #494: an effect held at zero has no coordinate, so the estimated parameters and their
    // information are those of the model without it.
    let (model, held_zero) = crate::held_zero_form::without_held_at_zero(model)?;
    // Issue #401: the subjects under the fit's entry law, and the survival to entry its objective
    // divides by where it has one.
    let entered = crate::entry_selection::populations_of(fit, &model, population)?;
    let population = entered.as_ref().map_or(population, |under| &under.scored);
    let survival_to_entry = entered.as_ref().and_then(|under| under.normalizer.as_ref());
    // Issue #476: under `auto` the report takes the pass its fit named, where the plan it reads
    // is covered.
    let policy = &crate::joint_pass::for_a_report(policy, fit, &model, population);
    let (conditional_on_network_weights, held_weight_names) = match held_weights {
        Some((condition, names)) => (Some(condition), names),
        None => (None, Vec::new()),
    };
    let limits = crate::observation_limits::LimitMetric::of(
        request.observation_limits.as_ref(),
        &model,
        population,
    )?;
    let approximation = fit_marginal_approximation(fit)?;
    if limits.is_some() && approximation != MarginalApproximation::default() {
        return Err(MantraError::Unsupported(
            "observation_limits: the expected information under declared limits is \
             LaplaceContinuous's, and this fit's objective is another marginal approximation; \
             use the observed Hessian, which is the fit's own (issue #51)"
                .into(),
        ));
    }
    // Issue #383: under a population prior the report is qualified by the posterior's curvature,
    // so a likelihood metric that factors at no declared ridge (a direction only the prior
    // informs, or an observed Hessian indefinite at a MAP) leaves the posterior's report standing:
    // the likelihood's covariance is named unavailable with its own failure, never replaced.
    let (field, metric, effective_ridge, spectrum, unregularized, units, likelihood_unfactored) =
        match crate::uncertainty_pipeline::escalate_ridge_shaped(
            &request.regularization,
            PopulationMetricField::operator_label,
            |ridge| {
                PopulationMetricField::new_with_approximation(
                    &model,
                    population,
                    policy,
                    approximation,
                    metric_kind(request.metric_operator),
                    request.finite_difference_step,
                    ridge,
                )
                .and_then(|field| {
                    field
                        .with_limits(limits.as_ref())
                        .with_survival_to_entry(survival_to_entry)
                })
            },
            |_| {},
        ) {
            Ok(RegularizedField {
                field,
                metric,
                ridge,
                spectrum,
                unregularized,
                units,
            }) => (
                field,
                Some(metric),
                ridge,
                spectrum,
                unregularized,
                units,
                None,
            ),
            Err(MantraError::Numerical(failure)) if fit.population_prior.is_some() => {
                let field = PopulationMetricField::new_with_approximation(
                    &model,
                    population,
                    policy,
                    fit_marginal_approximation(fit)?,
                    metric_kind(request.metric_operator),
                    request.finite_difference_step,
                    0.0,
                )
                .map(|field| field.with_limits(limits.as_ref()))?;
                let at = field.coordinates()?;
                let (values, units) = field.unregularized_metric_at(&at)?;
                let spectrum = crate::metric_spectrum::spectrum_without_ridge(
                    &field.operator_label(),
                    field.parameter_names()?,
                    &values,
                    &units,
                )?;
                (field, None, 0.0, spectrum, values, units, Some(failure))
            }
            Err(error) => return Err(error),
        };
    let coordinates = field.coordinates()?;
    let fitted_point = field.parameter_point_at(&coordinates)?;
    let parameters = field.natural_parameter_descriptors()?;
    let parameter_names = parameters
        .iter()
        .map(|descriptor| descriptor.parameter.clone())
        .collect::<Vec<_>>();
    // Issues #98/#186: `coordinate_names` (one per *free* coordinate) and `parameter_names`
    // (one per natural parameter, including a replica's) are the same length and order for every
    // model without covariance replication, but diverge once a replica removes a natural
    // parameter's own coordinate — each must pair with the summary built on its own dimension
    // (`coordinate_covariance`/`coordinate_rows` vs. `natural_covariance`/`natural_rows`), never
    // the other's.
    let coordinate_names = field.parameter_names()?;
    let n = coordinates.len();
    let coordinate_covariance = match &metric {
        Some(metric) => inverse_metric(metric)?,
        None => vec![vec![f64::NAN; n]; n],
    };
    let natural_covariance =
        delta_covariance(&fitted_point.natural_jacobian, &coordinate_covariance);
    let draw_phase = match &metric {
        Some(metric) => simulate_draws(
            &field,
            metric,
            &coordinates,
            request.draws.as_ref(),
            request.d_ofv.is_some(),
        )?,
        // Draws and dOFV are refused under a prior before this point.
        None => crate::uncertainty_pipeline::DrawPhase::none(),
    };
    let successful_points = &draw_phase.successful_points;

    let probabilities = request
        .draws
        .as_ref()
        .map_or(&[][..], |draws| draws.quantile_probabilities.as_slice());
    let parameter_summaries = build_parameter_summaries(
        &parameters,
        &fitted_point,
        successful_points,
        probabilities,
        &(0..coordinates.len())
            .map(|i| coordinate_covariance[i][i])
            .collect::<Vec<_>>(),
        &(0..parameters.len())
            .map(|i| natural_covariance[i][i])
            .collect::<Vec<_>>(),
    );
    let counts = draw_phase.counts(request.draws.as_ref());
    let fit_qualification = fit_qualification(fit, population);
    let draw_qualification = draw_qualification(&counts, request.draws.as_ref());
    let d_ofv = draw_phase.d_ofv_qualification(request.d_ofv.as_ref(), coordinates.len());
    let fit_qualified = fit_qualification.converged
        && fit_qualification.all_subjects_evaluated
        && fit_qualification.no_subject_failures
        && fit_qualification.no_boundary_diagnostics;
    // Issue #202: a prior-informed fit's report is qualified by its posterior's curvature.
    let posterior_local = match fit.population_prior.as_deref() {
        Some(record) => Some(crate::population_prior::posterior::posterior_local(
            crate::population_prior::posterior::PosteriorInputs {
                record,
                plan: &model,
                layout: crate::read_coordinates(&model)?.layout(),
                order: crate::population_prior::VectorOrder::Theta,
                likelihood: &unregularized,
                units: &units,
                coordinates: &coordinates,
                coordinate_names: coordinate_names.clone(),
                natural_names: parameter_names.clone(),
                natural_jacobian: &fitted_point.natural_jacobian,
                regularization: &request.regularization,
                conditional_held: &held_weight_names,
                subjects: population.subjects.len(),
            },
        )?),
        None => None,
    };
    let qualifying_outcome = posterior_local
        .as_ref()
        .map_or(spectrum.outcome, |posterior| {
            posterior.metric_spectrum.outcome
        });
    // A Monte Carlo metric (issue #54) qualifies nothing: its spectrum is an estimate's.
    let monte_carlo = request.metric_operator.is_monte_carlo();
    // An observed Hessian reads the censored likelihood itself.
    let (observation_limits, censored) = match request.metric_operator {
        MetricOperator::ExpectedBlockProductInformation => {
            crate::observation_limits::expected_information_limits(
                limits.as_ref(),
                &model,
                population,
                policy,
            )?
        }
        MetricOperator::FullObservedLaplaceHessian
        | MetricOperator::CompleteDataLouisInformation { .. } => (None, None),
    };
    let qualified = !monte_carlo
        && censored.is_none()
        && conditional_on_network_weights.is_none()
        && qualified(
            fit_qualified,
            qualifying_outcome,
            draw_qualification.as_ref(),
            d_ofv.as_ref(),
        );
    let block_evaluations = draw_phase.block_evaluations(field.block_kind());
    let mut diagnostics = unqualified_diagnostics(
        qualified,
        "parameter_uncertainty_unqualified",
        "parameter uncertainty did not satisfy every enabled fit, metric, draw, and dOFV qualification condition",
        &spectrum,
        block_evaluations.as_ref(),
    );
    diagnostics.extend(censored);
    diagnostics.extend(held_zero.as_ref().map(crate::held_zero_form::finding));
    if let Some(condition) = &conditional_on_network_weights {
        diagnostics.push(Diagnostic {
            code: "conditional_on_network_weights".into(),
            status: Status::Warning,
            message: format!(
                "the metric, covariance and draws are of the other parameters conditional on {} \
                 network weight(s) held at their estimates (network_weights: conditional, issue \
                 #103): the weights have no standard error, and a parameter the network can trade \
                 off against has a conditional standard error below its marginal one, so the \
                 report is not qualified",
                condition.held_weights
            ),
            context: std::collections::BTreeMap::new(),
        });
    }
    if monte_carlo {
        diagnostics.push(Diagnostic {
            code: "metric_monte_carlo".into(),
            status: Status::Warning,
            message: format!(
                "the metric is the {}: a stochastic estimate, so its spectrum, its covariance \
                 and everything read from them carry Monte Carlo error that this report does not \
                 propagate; `mantra information --kind complete_data_louis` reports that error \
                 entry by entry",
                field.operator_label()
            ),
            context: std::collections::BTreeMap::new(),
        });
    }
    if let Some(failure) = &likelihood_unfactored {
        diagnostics.push(Diagnostic {
            code: "likelihood_metric_unfactored".into(),
            status: Status::Warning,
            message: format!(
                "the likelihood's metric alone factors at no declared ridge ({failure}); the \
                 population prior's curvature makes the posterior's proper, so posterior_local is \
                 the report's covariance and the likelihood's is unavailable: a direction only the \
                 prior informs is one the data do not"
            ),
            context: std::collections::BTreeMap::new(),
        });
    }
    let metric_provenance = field.provenance()?;
    let mut matrices = matrix_summaries(
        coordinate_names,
        parameter_names,
        coordinate_covariance,
        natural_covariance,
        &draw_phase,
        request.draws.is_some(),
    );
    if let Some(failure) = &likelihood_unfactored {
        for summary in [&mut matrices.coordinate, &mut matrices.natural] {
            summary.covariance = None;
            summary.correlation = None;
            summary.unavailable = Some(format!(
                "the likelihood's metric does not factor: {failure}"
            ));
        }
    }
    Ok(ParameterUncertaintyReport {
        schema_version: PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
        status: if qualified { Status::Ok } else { Status::Warning },
        diagnostics,
        source_model_hash,
        fitted_model_hash,
        request: request.clone(),
        runtime_policy: policy.clone(),
        fitted_point,
        parameters,
        metric: MetricReport {
            parameters: field.parameter_names()?,
            values: metric
                .as_ref()
                .map_or_else(|| unregularized.clone(), |m| m.values().to_vec()),
            log_determinant: metric.as_ref().map(|m| m.log_determinant()),
        },
        provenance: UncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky".into(),
            covariance_approximation: COVARIANCE_APPROXIMATION.into(),
            draw_construction: request.draws.as_ref().map(|draws| draws.construction),
            draw_approximation: draw_approximation(request.draws.as_ref()),
            sampling_stream: sampling_stream(request.draws.as_ref()),
            d_ofv_assessment: d_ofv_assessment_for(
                request.d_ofv.is_some(),
                &field.objective_label(),
            ),
            effective_relative_ridge: effective_ridge,
        },
        counts,
        draws: draw_phase.draws,
        parameter_summaries,
        coordinate_matrix_summary: matrices.coordinate,
        natural_matrix_summary: matrices.natural,
        draw_coordinate_matrix_summary: matrices.draw_coordinate,
        draw_natural_matrix_summary: matrices.draw_natural,
        qualification: UncertaintyQualification {
            qualified,
            fit: fit_qualification,
            metric: spectrum.outcome,
            draws: draw_qualification,
            d_ofv,
        },
        metric_spectrum: spectrum,
        block_evaluations,
        posterior_local,
        conditional_on_network_weights,
        held: fit.held.clone(),
        observation_limits,
    }
    .with_likelihood_block_named())
}

impl ParameterUncertaintyReport {
    /// Under a population prior, names the likelihood-only covariance for what it is.
    fn with_likelihood_block_named(mut self) -> Self {
        crate::population_prior::posterior::name_likelihood_block(
            &mut self.posterior_local,
            &mut self.coordinate_matrix_summary,
            &mut self.natural_matrix_summary,
        );
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometric_uncertainty::standard_normal_draws;

    /// Issue #352: draws whose natural values overflow (a collapsed variance's) gave the empirical
    /// covariance an infinite entry, which JSON wrote as `null` and every reader of the fit then
    /// refused. Such a matrix is named unavailable and the summary round-trips.
    #[test]
    fn a_non_finite_draw_covariance_is_named_and_the_summary_round_trips() {
        let names = vec!["CL".to_string(), "omega_variance[ETA_F]".to_string()];
        let rows = vec![vec![1.0, 1e300], vec![2.0, -1e300], vec![1.5, 2e300]];
        let summary = empirical_matrix_summary(names.clone(), &rows);
        assert_eq!(summary.covariance, None);
        assert_eq!(summary.correlation, None);
        let reason = summary.unavailable.as_deref().unwrap();
        assert!(reason.contains("omega_variance[ETA_F]") && !reason.contains("CL,"));
        let text = serde_json::to_string(&summary).unwrap();
        assert_eq!(
            serde_json::from_str::<MatrixSummary>(&text).unwrap(),
            summary
        );
        // A finite matrix is written as before, with no `unavailable` key.
        let finite = empirical_matrix_summary(names, &[vec![1.0, 0.1], vec![2.0, 0.3]]);
        assert!(finite.covariance.is_some() && finite.unavailable.is_none());
        assert!(!serde_json::to_string(&finite)
            .unwrap()
            .contains("unavailable"));
    }

    #[test]
    fn chi_square_cdf_matches_closed_form_and_reference_quantile() {
        let value = 2.75;
        assert!((chi_square_cdf(value, 2) - (1.0 - math::exp(-value / 2.0))).abs() < 1e-13);
        assert!((chi_square_cdf(3.841_458_820_694_124, 1) - 0.95).abs() < 2e-12);
    }

    #[test]
    fn request_defaults_to_covariance_only_and_rejects_invalid_draws() {
        let default = ParameterUncertaintyRequest::default();
        assert!(default.draws.is_none());
        assert!(default.d_ofv.is_none());
        assert!(default.validate().is_ok());

        let request = ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 1,
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        };
        assert!(request.validate().is_err());

        let request = ParameterUncertaintyRequest {
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..ParameterUncertaintyRequest::default()
        };
        assert!(request.validate().is_err());
    }

    #[test]
    fn keyed_draws_are_repeated_seed_stable_and_draw_count_prefix_stable() {
        let short = standard_normal_draws(20260908, 4, 3);
        let repeated = standard_normal_draws(20260908, 4, 3);
        let long = standard_normal_draws(20260908, 12, 3);
        let other_seed = standard_normal_draws(20260909, 4, 3);
        assert_eq!(short, repeated);
        assert_eq!(short, long[..4]);
        assert_ne!(short, other_seed);
    }

    /// A model where `ETA_KA` is declared `same` as `ETA_CL` (issues #98/#186): full-round-trip
    /// coverage of `estimate_parameter_uncertainty` against the non-gated
    /// `ExpectedBlockProductInformation` metric operator, catching the three bugs found while
    /// building `validation/covariance_replication/`'s worked example (a rectangular-Jacobian
    /// out-of-bounds panic in `delta_covariance`, a coordinate/natural parameter-name mix-up in
    /// the matrix summaries, and an unconditional exact-closure call inside `parameter_names()`).
    fn replicated_package() -> mantra_model::ModelPackage {
        use mantra_model::{
            AdministrationRoute, CovarianceReplicationGroup, Endpoint, Expression,
            IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
            PopulationParameter, PredictionSource, RandomEffectBlock, ScientificModel, SemanticId,
            StructuralComponent, Unit, MODEL_PACKAGE_SCHEMA,
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("Ka".into()),
                    value: 1.2,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_CL".into()),
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_KA".into()),
                ],
                covariance: vec![
                    vec![0.09, 0.00, 0.00],
                    vec![0.00, 0.16, 0.00],
                    vec![0.00, 0.00, 0.09],
                ],
                level: Default::default(),
                same: vec![CovarianceReplicationGroup {
                    source: vec![SemanticId("ETA_CL".into())],
                    replicas: vec![vec![SemanticId("ETA_KA".into())]],
                }],
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_V".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("Ka_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("Ka".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_KA".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::ExtravascularFirstOrder),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: Some(SemanticId("Ka_i".into())),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
            interface: None,
        };
        mantra_model::ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: model,
            data_bindings: Vec::new(),
            capability_requirements: Vec::new(),
            extensions: Default::default(),
        }
    }

    /// A fit result at `package`'s start (no iterations), on the oral fixture's events.
    fn fit_at_start(
        package: &mantra_model::ModelPackage,
    ) -> (FitResult, SegmentedPopulation, RuntimePolicy) {
        let model = package.compile().unwrap();
        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let population_evaluation =
            mantra_engine::evaluate_population(&model, &population, &policy).unwrap();
        let fit = FitResult {
            held_zero_form: None,
            diagnostics_unavailable: None,
            marginal_approximation: None,
            lanes: None,
            execution: None,
            ode_solver: None,
            conditional_hessian_audit: None,
            optimizer: "test_fixture_not_a_real_fit".into(),
            metric: "n/a".into(),
            model: package.scientific_model.clone(),
            objective: population_evaluation.objective.unwrap(),
            converged: false,
            iterations: Vec::new(),
            uncertainty: None,
            uncertainty_unavailable: None,
            uncertainty_not_applicable: None,
            boundary_diagnostics: Vec::new(),
            fit_metric_provenance: Vec::new(),
            diagnostics: None,
            population_evaluation,
            held: None,
            laplace_gradient_backend: None,
            gradient_realization: None,
            stopped_at_noise_floor: false,
            stopping_policy: None,
            pathway_overlap: None,
            saddle_audit: None,
            global_search: None,
            population_prior: None,
            entry_law: None,
            group_lasso: None,
            objective_decomposition: None,
            process_noise_confounding: None,
            process_noise_confounding_unavailable: None,
        };
        (fit, population, policy)
    }

    /// How the fit's own metric was built is provenance, not a finding about the point it
    /// reports (issue #390): a Monte Carlo or empirical metric note leaves the fit qualified, a
    /// boundary finding does not. Fails under a qualification that reads the provenance lines, as
    /// it did when they were boundary diagnostics.
    #[test]
    fn a_fit_metric_provenance_line_leaves_the_fit_qualified_and_a_boundary_line_does_not() {
        let package = replicated_package();
        let (mut fit, population, _) = fit_at_start(&package);
        fit.converged = true;
        fit.fit_metric_provenance = vec![
            "the metric came from the Monte Carlo score outer product in 3 assemblies".into(),
            "the residual-error metric block was replaced by the empirical \
             outer-product-of-scores information in 1 of 3 metric assemblies"
                .into(),
        ];
        let qualification = fit_qualification(&fit, &population);
        assert!(qualification.no_boundary_diagnostics);
        assert!(qualification.boundary_diagnostics.is_empty());
        fit.boundary_diagnostics = vec!["Omega is near-singular".into()];
        let qualification = fit_qualification(&fit, &population);
        assert!(!qualification.no_boundary_diagnostics);
    }

    #[test]
    fn estimate_parameter_uncertainty_round_trips_a_covariance_replicated_model() {
        let package = replicated_package();
        let model = package.compile().unwrap();
        let (fit, population, policy) = fit_at_start(&package);
        let request = ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        };
        let report =
            estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request).unwrap();

        let by_name = |name: &str| {
            report
                .parameter_summaries
                .iter()
                .find(|summary| summary.descriptor.parameter == name)
                .unwrap_or_else(|| panic!("missing summary {name}"))
        };
        let source = by_name("omega_variance[ETA_CL]");
        let replica = by_name("omega_variance[ETA_KA]");
        assert!(source.coordinate.is_some());
        assert!(
            replica.coordinate.is_none(),
            "a replica has no coordinate of its own"
        );
        assert_eq!(source.natural.estimate, replica.natural.estimate);
        assert_eq!(
            source.natural.standard_deviation,
            replica.natural.standard_deviation
        );
        let fixed_zero = by_name("omega_covariance[ETA_KA,ETA_CL]");
        assert!(fixed_zero.coordinate.is_none());
        assert_eq!(fixed_zero.natural.estimate, 0.0);
        assert_eq!(fixed_zero.natural.standard_deviation, Some(0.0));

        // Coordinate-space and natural-space matrix summaries must each carry their own,
        // differently-sized label list (issue found via this test: they were swapped).
        assert_eq!(
            report.coordinate_matrix_summary.parameters.len(),
            model.omega_coordinate_dimension() + 4 // + fixed(CL,V,Ka) + residual(SIGMA_PROP)
        );
        assert_eq!(
            report.natural_matrix_summary.parameters.len(),
            report.parameter_summaries.len()
        );
        assert!(report.coordinate_matrix_summary.parameters[0].starts_with("log_"));
    }

    /// Issue #199: `mantra uncertainty` must report a held parameter's derivation as
    /// `HeldFixed`, with no coordinate of its own and no fabricated `Some(0.0)` standard
    /// deviation — `validate_fit_structure` must accept the (legitimately unchanged) held value,
    /// and `FitResult::held` must be enough on its own to carry the holding forward through a
    /// fresh recompile from `package`/`fit.model` (neither of which stores a held annotation).
    #[test]
    fn estimate_parameter_uncertainty_reports_held_fixed_with_no_fabricated_se() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;

        let package = replicated_package();
        let model = package.compile().unwrap();
        let held_request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("V".into()),
        }]);
        let held = resolve_held_parameters(&package.scientific_model, &held_request).unwrap();
        let held_model = model.with_held_parameters(&held).unwrap();

        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let population_evaluation =
            mantra_engine::evaluate_population(&held_model, &population, &policy).unwrap();
        let fit = FitResult {
            held_zero_form: None,
            diagnostics_unavailable: None,
            marginal_approximation: None,
            lanes: None,
            execution: None,
            ode_solver: None,
            conditional_hessian_audit: None,
            optimizer: "test_fixture_not_a_real_fit".into(),
            metric: "n/a".into(),
            model: package.scientific_model.clone(),
            objective: population_evaluation.objective.unwrap(),
            converged: false,
            iterations: Vec::new(),
            uncertainty: None,
            uncertainty_unavailable: None,
            uncertainty_not_applicable: None,
            boundary_diagnostics: Vec::new(),
            fit_metric_provenance: Vec::new(),
            diagnostics: None,
            population_evaluation,
            held: held_model.held_parameter_request(),
            laplace_gradient_backend: None,
            gradient_realization: None,
            stopped_at_noise_floor: false,
            stopping_policy: None,
            pathway_overlap: None,
            saddle_audit: None,
            global_search: None,
            population_prior: None,
            entry_law: None,
            group_lasso: None,
            objective_decomposition: None,
            process_noise_confounding: None,
            process_noise_confounding_unavailable: None,
        };
        let request = ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        };
        let report =
            estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request).unwrap();

        let v = report
            .parameter_summaries
            .iter()
            .find(|summary| summary.descriptor.parameter == "V")
            .unwrap();
        assert!(
            matches!(
                v.descriptor.derivation,
                ParameterDerivation::HeldFixed { declared_value } if declared_value == 20.0
            ),
            "V must be reported HeldFixed at its declared value: {:?}",
            v.descriptor.derivation
        );
        assert!(
            v.coordinate.is_none(),
            "a held parameter has no coordinate of its own"
        );
        assert_eq!(v.natural.estimate, 20.0);
        assert_eq!(
            v.natural.standard_deviation, None,
            "a held parameter must report no fabricated standard deviation"
        );
        assert_eq!(v.natural.variance, None);

        // The independently-estimated CL must still get a genuine coordinate and SE.
        let cl = report
            .parameter_summaries
            .iter()
            .find(|summary| summary.descriptor.parameter == "CL")
            .unwrap();
        assert!(matches!(
            cl.descriptor.derivation,
            ParameterDerivation::Independent
        ));
        assert!(cl.coordinate.is_some());
    }

    /// A tampered held value must be rejected explicitly rather than silently accepted, since a
    /// drifted held parameter would make every reported quantity for the rest of the model
    /// unreliable (its "fixed" quantity secretly moved).
    /// Issue #323: an uncertainty step that ends in a named error keeps the fit with the error
    /// named, a report clears it, and a fit without one serializes as it did before.
    #[test]
    fn an_uncertainty_error_keeps_the_fit_with_the_error_named() {
        let package = replicated_package();
        let (mut fit, population, policy) = fit_at_start(&package);
        let before = serde_json::to_value(&fit).unwrap();
        assert!(before.get("uncertainty_unavailable").is_none());

        // A request that fails validation stands in for any error of the step.
        let invalid = ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 1,
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        };
        let reason =
            record_parameter_uncertainty(&package, &mut fit, &population, &policy, &invalid)
                .expect("the step failed");
        assert_eq!(
            fit.uncertainty_unavailable.as_deref(),
            Some(reason.as_str())
        );
        assert!(fit.uncertainty.is_none());
        let written = serde_json::to_value(&fit).unwrap();
        assert_eq!(written["uncertainty_unavailable"], reason.as_str());
        assert!(written["uncertainty"].is_null());
        let any = crate::AnyFitResult::SingleLevel(Box::new(fit.clone()));
        assert!(!any.uncertainty_qualified());
        assert_eq!(any.uncertainty_unavailable(), Some(reason.as_str()));

        let valid = ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        };
        assert!(
            record_parameter_uncertainty(&package, &mut fit, &population, &policy, &valid)
                .is_none()
        );
        assert!(fit.uncertainty.is_some());
        assert!(fit.uncertainty_unavailable.is_none());
    }

    /// Issue #323: the structured entry point records the error on whichever fit it holds, and a
    /// later estimate clears it.
    #[test]
    fn the_structured_entry_point_records_and_clears_the_error() {
        let package = replicated_package();
        let (fit, population, policy) = fit_at_start(&package);
        let mut any = crate::AnyFitResult::SingleLevel(Box::new(fit));
        let mismatched = crate::AnyUncertaintyRequest::parse(
            crate::LatentStructure::Occasion,
            None,
            None,
            false,
        )
        .unwrap();
        let reason =
            crate::record_uncertainty_for(&package, &mut any, &population, &policy, &mismatched)
                .expect("a request for another structure fails");
        assert!(reason.contains("occasion"), "{reason}");
        assert_eq!(any.uncertainty_unavailable(), Some(reason.as_str()));
        assert!(!any.has_uncertainty());
        assert!(!any.uncertainty_qualified());

        let request = crate::AnyUncertaintyRequest::SingleLevel(ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        });
        crate::estimate_uncertainty_for(&package, &mut any, &population, &policy, &request)
            .unwrap();
        assert!(any.has_uncertainty());
        assert!(any.uncertainty_unavailable().is_none());
    }

    /// Issue #323: what the step would refuse of the request alone is refused before the fit.
    #[test]
    fn a_request_is_checked_before_the_fit() {
        let draws = ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest::default()),
            ..ParameterUncertaintyRequest::default()
        };
        assert!(check_uncertainty_request_before_fit(&draws, false).is_ok());
        let refused = check_uncertainty_request_before_fit(&draws, true).unwrap_err();
        assert!(
            refused.to_string().contains("maximum a posteriori"),
            "{refused}"
        );
        assert!(check_uncertainty_request_before_fit(
            &ParameterUncertaintyRequest::default(),
            true
        )
        .is_ok());
        let structured = crate::AnyUncertaintyRequest::parse(
            crate::LatentStructure::Group,
            None,
            Some(20),
            false,
        )
        .unwrap();
        assert!(structured.check_before_fit(false).is_ok());
        assert!(structured.check_before_fit(true).is_err());
    }

    #[test]
    fn validate_fit_structure_rejects_a_drifted_held_value() {
        use mantra_model::held::{HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;

        let package = replicated_package();
        let mut fitted = package.scientific_model.clone();
        fitted
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value = 99.0;
        let held_request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("V".into()),
        }]);
        let error = validate_fit_structure(&package.scientific_model, &fitted, Some(&held_request))
            .unwrap_err();
        assert!(error.to_string().contains("held parameter"));
        assert!(error.to_string().contains("drifted"));
    }
}
