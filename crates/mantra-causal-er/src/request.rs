//! The causal exposure-response request (issue #281): an analysis artifact beside the popPK model
//! package, its fit, the event document and the runtime policy, never part of any of them.
//!
//! It declares the target estimand, how interval exposure is constructed from the fitted popPK
//! model, the longitudinal factorization (role-bound nuisance models), the identification
//! assumptions (provenance, never verified), the Monte Carlo numerics, the uncertainty treatment
//! and the positivity diagnostics. Nothing in it is inferred from the data.

use mantra_model::{Expression, TbsErrorModel};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The schema of a [`CausalErRequest`].
pub const CAUSAL_ER_REQUEST_SCHEMA: &str = "mantra.causal-er-request/v1alpha1";

/// Row features a nuisance expression may read by a `covariate` leaf, besides the declared
/// baseline covariates and mediators (and their `_lag1` forms).
pub const FEATURE_EXPOSURE: &str = "exposure";
pub const FEATURE_EXPOSURE_LAG1: &str = "exposure_lag1";
pub const FEATURE_INTERVAL: &str = "interval";
pub const FEATURE_INTERVAL_START: &str = "interval_start";
pub const FEATURE_INTERVAL_LENGTH: &str = "interval_length";
/// Suffix of a mediator's previous-interval value.
pub const LAG1_SUFFIX: &str = "_lag1";

/// A request for the average causal exposure-response curve by the parametric g-formula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CausalErRequest {
    pub schema_version: String,
    pub estimand: Estimand,
    pub exposure: ExposureConstruction,
    pub factorization: Factorization,
    pub identification: IdentificationDeclarations,
    pub numerics: Numerics,
    pub uncertainty: UncertaintyRequest,
    pub positivity: PositivityRequest,
    /// Optional parts of the report.
    #[serde(default)]
    pub outputs: Outputs,
    /// The estimator of the declared estimand (issue #338): the parametric g-formula unless
    /// another is named. A doubly robust estimator is never called a g-formula estimate, nor the
    /// reverse.
    #[serde(default, skip_serializing_if = "Estimator::is_default")]
    pub estimator: Estimator,
    /// The joint-model route (issue #338): the hazard integrated along the solve of a fitted joint
    /// PK/biomarker/event package, with the latent exposure drawn from the fitted model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_model: Option<JointModelRoute>,
}

/// The estimator of the estimand.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Estimator {
    /// The discrete-time parametric g-formula: declared transitions and hazard, Monte Carlo over
    /// mediator histories.
    #[default]
    ParametricGFormula,
    /// Longitudinal augmented inverse-probability weighting over a regular regime: the iterated
    /// conditional expectations with the inverse-probability augmentation, no targeting step.
    LongitudinalAipw(DoublyRobust),
    /// Longitudinal targeted minimum loss estimation over a regular regime: the iterated
    /// conditional expectations, each fluctuated along its clever covariate.
    LongitudinalTmle(DoublyRobust),
}

impl Estimator {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::ParametricGFormula)
    }

    /// The name the report carries.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ParametricGFormula => "ParametricGFormula",
            Self::LongitudinalAipw(_) => "LongitudinalAipw",
            Self::LongitudinalTmle(_) => "LongitudinalTmle",
        }
    }

    pub fn doubly_robust(&self) -> Option<&DoublyRobust> {
        match self {
            Self::ParametricGFormula => None,
            Self::LongitudinalAipw(dr) | Self::LongitudinalTmle(dr) => Some(dr),
        }
    }
}

/// The parts a doubly robust estimator declares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoublyRobust {
    /// The regular regime the declared levels (or shifts) are read as.
    pub regime: RegularRegime,
    /// The exposure's conditional law given the history: a `normal` family whose predictor reads
    /// the previous interval's exposure, the mediators, the baseline and the interval features.
    pub exposure_model: NuisanceModel,
    /// The iterated outcome regression's form, refit per interval: a `quasi_binomial_logit` family
    /// whose predictor reads the mediators, the baseline and the interval features (and the
    /// exposure under a shift, never under bins).
    pub outcome_model: NuisanceModel,
    /// The floor every regime probability or density ratio is held above; truncations are counted.
    pub propensity_floor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_fitting: Option<CrossFitting>,
}

/// A regular regime of the exposure history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RegularRegime {
    /// Each declared level `e` is the stochastic intervention that draws every interval's exposure
    /// from its natural conditional law restricted to `[e - half_width, e + half_width]`.
    Binned { half_width: f64 },
    /// Each declared shift is the modified treatment policy `a -> a + delta` in every interval.
    Shift { shifts: Vec<ExposureShift> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExposureShift {
    pub id: String,
    pub delta: f64,
}

/// Sample splitting of the nuisance fits: subjects are assigned to `folds` folds by a keyed
/// stream, and each subject's nuisance values come from fits on the other folds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CrossFitting {
    pub folds: usize,
}

/// The joint-model route: the hazard is integrated along the solve of an intervention package
/// whose parameters and random effects are those of the fitted joint package, with exposure set
/// through a declared time-invariant covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JointModelRoute {
    /// The intervention package: the fitted joint package's biomarker and event parts, reading
    /// exposure through `exposure_covariate`. A path relative to the request file.
    pub intervention_model: String,
    /// The time-invariant covariate the intervention package reads exposure from.
    pub exposure_covariate: String,
    /// The `time_to_event` endpoint of the intervention package whose prediction is the hazard.
    pub event_endpoint: SemanticId,
    /// The continuous-time identification assumptions, as declarations.
    pub assumptions: ContinuousTimeDeclarations,
}

/// The continuous-time identification assumptions; provenance, never verified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContinuousTimeDeclarations {
    pub exchangeability_given_latent_process_and_history: String,
    pub positivity: String,
    pub consistency: String,
    pub non_informative_visit_process: String,
}

/// Optional report contents.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Outputs {
    /// Write each grid's person-interval table (exposures, mediators, events, baselines) into the
    /// report: the data every model was fit to, for diagnostics and independent re-analysis.
    #[serde(default)]
    pub person_interval_rows: bool,
}

/// The target estimand: population, time grid(s), outcome, interventions and contrasts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Estimand {
    pub target_population: TargetPopulation,
    /// The interval grids. The first is the primary analysis; every further grid is the same
    /// analysis repeated on another discretization (the interval-grid / NMVT sensitivity).
    pub grids: Vec<IntervalGrid>,
    pub outcome: OutcomeDefinition,
    pub interventions: Interventions,
    /// Pairwise risk differences `psi(to) - psi(from)` at the horizon, in the declared direction.
    #[serde(default)]
    pub contrasts: Vec<Contrast>,
}

/// The population the curve is averaged over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TargetPopulation {
    /// The analysed subjects' own baseline attributes, each with equal weight: the empirical
    /// distribution of `L` (and of the first interval's mediator values) in the event document.
    EmpiricalBaseline,
}

/// A discrete time grid: interval `k` is `[boundaries[k-1], boundaries[k])`, `k = 1..n`; the horizon
/// is the last boundary. A subject is at risk in interval `k` when no event occurred in an earlier
/// interval and it is still followed at the interval's start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntervalGrid {
    pub id: String,
    pub boundaries: Vec<f64>,
}

impl IntervalGrid {
    pub fn intervals(&self) -> usize {
        self.boundaries.len().saturating_sub(1)
    }
    pub fn start(&self, k: usize) -> f64 {
        self.boundaries[k]
    }
    pub fn end(&self, k: usize) -> f64 {
        self.boundaries[k + 1]
    }
}

/// The event: an interval holds an event when any record of the outcome series timed in that
/// interval carries `event_value`. A subject's follow-up ends with the last interval holding an
/// outcome record; later intervals are administratively censored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutcomeDefinition {
    pub series: String,
    pub event_value: f64,
}

/// The exposure-history interventions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interventions {
    pub kind: InterventionKind,
    /// The constant interval-exposure levels `e` of the histories `(e, ..., e)` (`constant_static`
    /// only).
    #[serde(default)]
    pub levels: Vec<f64>,
    /// The dynamic regimes (`dynamic_exposure_rule` and `dynamic_dose_rule` only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regimes: Vec<Regime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InterventionKind {
    /// The same exposure level in every interval, set in advance (a static intervention).
    ConstantStatic,
    /// A rule on the drawn mediators sets each interval's exposure (a dynamic intervention).
    DynamicExposureRule,
    /// A rule on the drawn mediators holds or reduces each interval's dose; exposure follows from
    /// the fitted popPK model at the subject's conditional mode (a dynamic intervention).
    DynamicDoseRule,
}

/// A dynamic regime: a rule on a declared mediator, read after the interval's mediators are drawn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Regime {
    /// Exposure is `baseline_level` unless `mediator <comparison> threshold`, when `then` applies.
    ExposureRule {
        id: String,
        baseline_level: f64,
        mediator: String,
        comparison: Comparison,
        threshold: f64,
        then: ExposureAction,
    },
    /// The interval's dose is `dose` unless `mediator <comparison> threshold`, when `then` applies;
    /// the dose takes the administration of the subject's first observed dose.
    DoseRule {
        id: String,
        dose: DoseAssignment,
        mediator: String,
        comparison: Comparison,
        threshold: f64,
        then: DoseAction,
    },
}

impl Regime {
    pub fn id(&self) -> &str {
        match self {
            Self::ExposureRule { id, .. } | Self::DoseRule { id, .. } => id,
        }
    }

    pub fn mediator(&self) -> &str {
        match self {
            Self::ExposureRule { mediator, .. } | Self::DoseRule { mediator, .. } => mediator,
        }
    }

    pub fn kind(&self) -> InterventionKind {
        match self {
            Self::ExposureRule { .. } => InterventionKind::DynamicExposureRule,
            Self::DoseRule { .. } => InterventionKind::DynamicDoseRule,
        }
    }

    /// Whether the rule fires at a mediator value.
    pub fn fires(&self, value: f64) -> bool {
        let (comparison, threshold) = match self {
            Self::ExposureRule {
                comparison,
                threshold,
                ..
            }
            | Self::DoseRule {
                comparison,
                threshold,
                ..
            } => (*comparison, *threshold),
        };
        match comparison {
            Comparison::GreaterThan => value > threshold,
            Comparison::LessThan => value < threshold,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Comparison {
    GreaterThan,
    LessThan,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExposureAction {
    SetLevel { level: f64 },
    HoldZero,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseAssignment {
    /// The same amount at every interval start.
    Constant { amount: f64 },
    /// The amount a declared baseline covariate holds (an assigned arm).
    Covariate { id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseAction {
    /// The interval's dose is not given.
    Hold,
    /// The interval's dose is `fraction` of the assigned amount.
    Reduce { fraction: f64 },
}

/// One side of a contrast: a declared constant level (a number) or a declared regime or shift id
/// (a string).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Arm {
    Level(f64),
    Regime(String),
}

impl Arm {
    pub fn label(&self) -> String {
        match self {
            Self::Level(level) => format!("{level}"),
            Self::Regime(id) => id.clone(),
        }
    }
}

/// A directed risk difference between two declared arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    pub from: Arm,
    pub to: Arm,
}

/// How each subject's interval exposure is constructed from the fitted popPK model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExposureConstruction {
    /// The popPK endpoint whose residual-free prediction is the exposure.
    pub endpoint: SemanticId,
    pub functional: ExposureFunctional,
    pub imputation: ExposureImputation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExposureFunctional {
    /// The integral of the prediction over the interval divided by its length, the interval's
    /// average concentration. A dose at the interval start is inside it; one at its end is not.
    TimeWeightedAverage,
}

/// Which latent exposure a subject's interval exposure is computed at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExposureImputation {
    /// The subject's conditional mode of the random effects at the fitted estimates (the EBE).
    ConditionalMode,
}

/// The longitudinal factorization of the g-formula.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Factorization {
    /// Declared baseline covariates `L` (time-invariant covariates of the event document), read
    /// by the nuisance models by id.
    #[serde(default)]
    pub baseline: Vec<String>,
    /// The time-varying mediators/confounders, each with its transition model.
    pub mediators: Vec<Mediator>,
    /// The discrete-time event hazard among subjects still at risk (the g-formula estimator; the
    /// joint route refuses one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hazard: Option<NuisanceModel>,
    /// The history the conditionals depend on: the current and previous interval only.
    pub markov_order: u32,
}

/// A time-varying mediator: a numeric series of the event document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mediator {
    /// The row feature name the models read (`id`, and `id_lag1` for the previous interval).
    pub id: String,
    pub series: String,
    pub read: MediatorRead,
    /// Its value in interval `k >= 2` given the history; interval 1 is the observed value. The
    /// g-formula estimator requires one; the joint route refuses one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<NuisanceModel>,
}

/// Which record is a mediator's value in an interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MediatorRead {
    /// The record timed exactly at the interval's start; none is a missing value.
    ExactAtStart,
    /// The latest record at or before the interval's start, carried forward.
    LastAtOrBeforeStart,
}

/// A role-bound nuisance model: a parametric conditional law of one response given row features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NuisanceModel {
    pub parameters: Vec<NuisanceParameter>,
    pub family: NuisanceFamily,
    /// The family's location: the logit of the event probability for `bernoulli_logit`, the mean
    /// for `normal`. Reads `fixed` leaves (the parameters) and `covariate` leaves (row features).
    pub predictor: Expression,
    #[serde(default)]
    pub source: NuisanceSource,
    /// A floor applied to simulated draws (never to the fit), reported as an approximation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_floor: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NuisanceParameter {
    pub id: String,
    pub chart: ParameterChart,
    pub start: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterChart {
    Real,
    LogPositive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NuisanceFamily {
    /// `y in {0, 1}`, `P(y = 1) = expit(predictor)`: the distribution library's `bernoulli` with
    /// its probability bound to the predictor through the logit link.
    BernoulliLogit,
    /// `y ~ N(predictor, V(predictor))`, `V` the declared normal-family error kind's variance
    /// (`additive_normal`, `proportional_normal`, `combined_normal`, `power_normal`,
    /// `combined_sd_normal`, as an endpoint likelihood declares them).
    Normal { error: TbsErrorModel },
    /// `y in [0, 1]`, the quasi-binomial logistic law `softplus(predictor) - y predictor`: the
    /// iterated outcome regressions of a doubly robust estimator, whose pseudo-outcomes are
    /// probabilities. Refused for a hazard, a transition or a censoring model.
    QuasiBinomialLogit,
}

impl NuisanceFamily {
    /// The family's own parameters (a normal error's scales and exponent), in canonical order.
    pub fn error_parameters(&self) -> Vec<String> {
        match self {
            Self::BernoulliLogit | Self::QuasiBinomialLogit => Vec::new(),
            Self::Normal { error } => error.parameter_ids().into_iter().map(|id| id.0).collect(),
        }
    }

    /// The error's scale parameters, which must use the `log_positive` chart.
    fn scale_parameters(&self) -> Vec<String> {
        match self {
            Self::BernoulliLogit | Self::QuasiBinomialLogit => Vec::new(),
            Self::Normal {
                error: TbsErrorModel::PowerNormal { sigma_prop, .. },
            } => vec![sigma_prop.0.clone()],
            Self::Normal { .. } => self.error_parameters(),
        }
    }
}

/// Where a nuisance model's parameter values come from.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NuisanceSource {
    /// Fit by maximum likelihood to the observed person-interval rows.
    #[default]
    Fit,
    /// Declared values, used as given (never refit, in the bootstrap either).
    Supplied { values: BTreeMap<String, f64> },
}

/// The identification assumptions, as declarations. They are provenance copied into the report,
/// never verified from the data: a result is "identified under the declared assumptions".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentificationDeclarations {
    pub exchangeability: Exchangeability,
    pub positivity: String,
    pub consistency: String,
    pub no_multiple_versions_of_treatment: String,
    pub measurement_error: String,
    pub censoring: CensoringDeclaration,
    pub competing_events: CompetingEventsDeclaration,
    pub model_correctness: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Exchangeability {
    pub claim: String,
    /// The adjustment set: every baseline covariate and mediator the models condition on.
    pub adjustment_set: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "treatment", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)]
pub enum CensoringDeclaration {
    /// No subject's follow-up ends before the horizon without an event; any such subject is refused.
    NoneExpected,
    /// Follow-up that ends before the horizon is administrative and non-informative given the
    /// modelled history: censored intervals leave the risk set and contribute no rows.
    AdministrativeNonInformative { note: String },
    /// Dropout before the horizon depends on the observed history through a declared logistic
    /// model (issue #338): each at-risk row's probability of being the subject's last followed
    /// interval. Stabilized inverse-probability-of-censoring weights enter every nuisance fit;
    /// the weights' own estimation error is not in the sandwich covariances, and the report says
    /// so. With `dropout_sensitivity`, the analysis is repeated over declared log-odds shifts of
    /// dropout for a subject whose next interval holds the event (a selection model): results
    /// over the range, never a point claim.
    InformativeModelled {
        note: String,
        /// A `bernoulli_logit` model reading the hazard's features.
        model: NuisanceModel,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dropout_sensitivity: Option<DropoutSensitivity>,
    },
}

/// A tipping-point sensitivity for dropout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DropoutSensitivity {
    /// Log-odds shifts of the dropout probability for a subject whose next interval holds the
    /// event; zero is the declared censoring model itself.
    pub log_odds_shifts: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "treatment", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)]
pub enum CompetingEventsDeclaration {
    /// No competing event is defined; follow-up ends only by the event or administratively.
    NoneDefined,
    /// A competing event (issue #338): a second declared series whose event ends follow-up, with
    /// its own cause-specific discrete-time hazard, a declared order of the two events within an
    /// interval and a declared estimand.
    CauseSpecific {
        series: String,
        event_value: f64,
        order: WithinIntervalOrder,
        estimand: CompetingEstimand,
        /// A `bernoulli_logit` model reading the hazard's features.
        hazard: NuisanceModel,
    },
}

/// Which event is decided first within an interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WithinIntervalOrder {
    /// The competing event is decided first; the primary hazard is among those it spared.
    CompetingFirst,
    /// The primary event is decided first; the competing hazard is among those it spared.
    PrimaryFirst,
}

/// The estimand under a competing event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompetingEstimand {
    /// The cumulative incidence of the primary event with the competing event left to occur under
    /// the intervention (Young et al. 2020's total effect).
    TotalEffect,
    /// The cumulative incidence of the primary event with the competing event eliminated (the
    /// competing hazard set to zero): the controlled direct effect.
    ControlledDirectEffect,
}

/// The Monte Carlo approximation of the identifying functional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Numerics {
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Simulated mediator histories per subject per intervention (`K`). The Monte Carlo standard
    /// error needs `K >= 2`.
    pub draws_per_subject: usize,
    /// The metric the nuisance fits' trust region steps in: the model's expected (Fisher)
    /// information (the default), its observed Hessian (refused by the trust region where it is
    /// indefinite), or the chart's Euclidean metric. An optimizer choice, never causal evidence.
    #[serde(default)]
    pub nuisance_metric: crate::nuisance::fit::FitMetric,
}

/// The statistical uncertainty of the estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum UncertaintyRequest {
    /// None: the report carries the point estimate and its Monte Carlo error only.
    None,
    /// Subjects resampled with replacement (within `strata` levels of a baseline covariate when
    /// declared), every declared stage refit on each resample.
    SubjectBootstrap(SubjectBootstrap),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectBootstrap {
    pub replicates: usize,
    /// Two-sided percentile interval level, e.g. 0.95.
    pub level: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata: Option<String>,
    /// Whether the popPK model is refit on each resample (from the original estimates) and the
    /// exposure re-imputed, or the original fit's exposures are kept as data.
    pub pop_pk: PopPkTreatment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopPkTreatment {
    /// Refit on each resample, started at the original estimates; exposures recomputed.
    Refit,
    /// The original imputed exposures are data (the paper's bootstrap): popPK uncertainty is not
    /// propagated, and the report says so.
    FixedImputation,
}

/// The positivity diagnostics tied to the interventions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PositivityRequest {
    /// Half-width of the exposure window around each intervention level, in exposure units.
    pub bandwidth: f64,
    /// Observed at-risk rows within the window below which a stratum-interval is `sparse`.
    pub min_rows: usize,
    /// Number of quantile strata of the simulated mediator the support is checked within.
    pub mediator_strata: usize,
}

fn refuse(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("causal-er request: {}", message.into()))
}

impl CausalErRequest {
    /// Checks everything that can be checked without data.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CAUSAL_ER_REQUEST_SCHEMA {
            return Err(refuse(format!(
                "a causal exposure-response request is {CAUSAL_ER_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        let estimand = &self.estimand;
        if estimand.grids.is_empty() {
            return Err(refuse("the estimand declares no interval grid"));
        }
        let mut grid_ids = BTreeSet::new();
        for grid in &estimand.grids {
            if !grid_ids.insert(grid.id.as_str()) {
                return Err(refuse(format!("grid '{}' is declared twice", grid.id)));
            }
            if grid.boundaries.len() < 2 {
                return Err(refuse(format!("grid '{}' has no interval", grid.id)));
            }
            if grid.boundaries.iter().any(|b| !b.is_finite())
                || grid.boundaries.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(refuse(format!(
                    "grid '{}' boundaries must be finite and strictly increasing",
                    grid.id
                )));
            }
        }
        let factorization = &self.factorization;
        let mediator_ids: BTreeSet<&str> = factorization
            .mediators
            .iter()
            .map(|m| m.id.as_str())
            .collect();
        let estimator = self.estimator.name();
        let doubly_robust = self.estimator.doubly_robust();
        let joint = self.joint_model.as_ref();
        if let (Some(_), Some(_)) = (doubly_robust, joint) {
            return Err(refuse(format!(
                "the {estimator} estimator is not provided under the joint-model route; the \
joint route is the parametric g-formula over the fitted joint model"
            )));
        }
        self.validate_interventions(&mediator_ids)?;
        for contrast in &estimand.contrasts {
            for arm in [&contrast.from, &contrast.to] {
                if !self.arms().contains(arm) {
                    return Err(refuse(format!(
                        "contrast arm {} is not a declared intervention level, regime or shift",
                        arm.label()
                    )));
                }
            }
            if contrast.from == contrast.to {
                return Err(refuse("a contrast compares an arm with itself"));
            }
        }
        if factorization.markov_order != 1 {
            return Err(refuse(format!(
                "markov_order {} is not supported: v1alpha1 conditions on the current and previous \
interval only (markov_order 1)",
                factorization.markov_order
            )));
        }
        if factorization.mediators.is_empty() && joint.is_none() {
            return Err(refuse(
                "no mediator is declared; with no time-varying confounder the g-formula is direct \
standardization, which this command does not run",
            ));
        }
        if joint.is_some() && !factorization.mediators.is_empty() {
            return Err(refuse(
                "the joint-model route draws the biomarker from the fitted joint model's own \
states; the factorization declares mediators it would not read (declare none)",
            ));
        }
        let mut names = BTreeSet::new();
        let reserved = [
            FEATURE_EXPOSURE,
            FEATURE_EXPOSURE_LAG1,
            FEATURE_INTERVAL,
            FEATURE_INTERVAL_START,
            FEATURE_INTERVAL_LENGTH,
        ];
        for name in factorization
            .baseline
            .iter()
            .map(String::as_str)
            .chain(factorization.mediators.iter().map(|m| m.id.as_str()))
        {
            if reserved.contains(&name) || name.ends_with(LAG1_SUFFIX) {
                return Err(refuse(format!(
                    "feature name '{name}' is reserved (exposure, interval features and '_lag1' \
forms)"
                )));
            }
            if !names.insert(name) {
                return Err(refuse(format!("feature '{name}' is declared twice")));
            }
        }
        let competing_series = match &self.identification.competing_events {
            CompetingEventsDeclaration::NoneDefined => None,
            CompetingEventsDeclaration::CauseSpecific { series, .. } => Some(series.as_str()),
        };
        for mediator in &factorization.mediators {
            if mediator.series == estimand.outcome.series {
                return Err(refuse(format!(
                    "mediator '{}' reads the outcome series '{}'",
                    mediator.id, mediator.series
                )));
            }
            if Some(mediator.series.as_str()) == competing_series {
                return Err(refuse(format!(
                    "mediator '{}' reads the competing event series '{}'",
                    mediator.id, mediator.series
                )));
            }
            match (&mediator.transition, doubly_robust, joint) {
                (Some(transition), None, None) => {
                    validate_model(
                        &format!("transition of mediator '{}'", mediator.id),
                        transition,
                    )?;
                    if !matches!(transition.family, NuisanceFamily::Normal { .. }) {
                        return Err(refuse(format!(
                            "mediator '{}' is numeric: its transition family must be normal",
                            mediator.id
                        )));
                    }
                }
                (None, None, None) => {
                    return Err(refuse(format!(
                        "mediator '{}' declares no transition; the parametric g-formula draws its \
history from one",
                        mediator.id
                    )))
                }
                (Some(_), Some(_), _) => {
                    return Err(refuse(format!(
                        "the {estimator} estimator does not simulate mediator histories; mediator \
'{}' declares a transition it would not read",
                        mediator.id
                    )))
                }
                (Some(_), None, Some(_)) => {
                    return Err(refuse(format!(
                        "the joint-model route draws mediator '{}' from the fitted joint model; it \
declares a transition the route would not read",
                        mediator.id
                    )))
                }
                (None, Some(_), _) | (None, None, Some(_)) => {}
            }
        }
        match (&factorization.hazard, doubly_robust, joint) {
            (Some(hazard), None, None) => {
                if !matches!(hazard.family, NuisanceFamily::BernoulliLogit) {
                    return Err(refuse(
                        "the discrete-time hazard's family must be bernoulli_logit",
                    ));
                }
                validate_model("hazard", hazard)?;
                if hazard.simulation_floor.is_some() {
                    return Err(refuse(
                        "the hazard is never simulated; it declares no simulation floor",
                    ));
                }
            }
            (None, None, None) => {
                return Err(refuse(
                    "the factorization declares no hazard; the parametric g-formula reads the \
event from a discrete-time hazard",
                ))
            }
            (Some(_), Some(_), _) => {
                return Err(refuse(format!(
                    "the {estimator} estimator reads the event through its iterated outcome \
regressions; the factorization declares a discrete-time hazard it would not read"
                )))
            }
            (Some(_), None, Some(_)) => {
                return Err(refuse(
                    "the joint-model route integrates the fitted model's hazard along the solve; \
the factorization declares a discrete-time hazard the route would not read",
                ))
            }
            (None, Some(_), _) | (None, None, Some(_)) => {}
        }
        match &self.identification.censoring {
            CensoringDeclaration::NoneExpected
            | CensoringDeclaration::AdministrativeNonInformative { .. } => {}
            CensoringDeclaration::InformativeModelled {
                model,
                dropout_sensitivity,
                ..
            } => {
                if doubly_robust.is_some() {
                    return Err(refuse(format!(
                        "informative censoring (censoring: informative_modelled) is not provided \
under the {estimator} estimator; declare administrative_non_informative censoring or the \
parametric g-formula"
                    )));
                }
                if joint.is_some() {
                    return Err(refuse(
                        "informative censoring (censoring: informative_modelled) is not provided \
under the joint-model route",
                    ));
                }
                if !matches!(model.family, NuisanceFamily::BernoulliLogit) {
                    return Err(refuse(
                        "the censoring model's family must be bernoulli_logit",
                    ));
                }
                validate_model("censoring", model)?;
                if model.simulation_floor.is_some() {
                    return Err(refuse(
                        "the censoring model is never simulated; it declares no simulation floor",
                    ));
                }
                if let Some(sensitivity) = dropout_sensitivity {
                    if sensitivity.log_odds_shifts.is_empty() {
                        return Err(refuse("the dropout sensitivity declares no log-odds shift"));
                    }
                    if sensitivity.log_odds_shifts.iter().any(|d| !d.is_finite()) {
                        return Err(refuse("every dropout log-odds shift must be finite"));
                    }
                }
            }
        }
        match &self.identification.competing_events {
            CompetingEventsDeclaration::NoneDefined => {}
            CompetingEventsDeclaration::CauseSpecific {
                series,
                event_value,
                hazard,
                ..
            } => {
                if doubly_robust.is_some() {
                    return Err(refuse(format!(
                        "a competing event (competing_events: cause_specific) is not provided \
under the {estimator} estimator"
                    )));
                }
                if joint.is_some() {
                    return Err(refuse(
                        "a competing event (competing_events: cause_specific) is not provided \
under the joint-model route",
                    ));
                }
                if series == &estimand.outcome.series {
                    return Err(refuse(format!(
                        "the competing event reads the outcome series '{series}'"
                    )));
                }
                if !event_value.is_finite() {
                    return Err(refuse("the competing event value must be finite"));
                }
                if !matches!(hazard.family, NuisanceFamily::BernoulliLogit) {
                    return Err(refuse(
                        "the competing hazard's family must be bernoulli_logit",
                    ));
                }
                validate_model("competing_hazard", hazard)?;
                if hazard.simulation_floor.is_some() {
                    return Err(refuse(
                        "the competing hazard is never simulated; it declares no simulation floor",
                    ));
                }
            }
        }
        if let Some(dr) = doubly_robust {
            if !matches!(dr.exposure_model.family, NuisanceFamily::Normal { .. }) {
                return Err(refuse(format!(
                    "the {estimator} estimator's exposure model is the exposure's conditional \
density: its family must be normal"
                )));
            }
            validate_model("exposure_density", &dr.exposure_model)?;
            if !matches!(dr.outcome_model.family, NuisanceFamily::QuasiBinomialLogit) {
                return Err(refuse(format!(
                    "the {estimator} estimator's outcome model regresses probabilities: its family \
must be quasi_binomial_logit"
                )));
            }
            validate_model("outcome_regression", &dr.outcome_model)?;
            if dr.exposure_model.simulation_floor.is_some()
                || dr.outcome_model.simulation_floor.is_some()
            {
                return Err(refuse(format!(
                    "the {estimator} estimator simulates nothing; its models declare no \
simulation floor"
                )));
            }
            if !(dr.propensity_floor > 0.0 && dr.propensity_floor < 0.5) {
                return Err(refuse(
                    "the propensity floor must lie in (0, 0.5): a declared truncation, never none",
                ));
            }
            if let Some(cross) = &dr.cross_fitting {
                if cross.folds < 2 {
                    return Err(refuse("cross-fitting needs at least 2 folds"));
                }
            }
            match &dr.regime {
                RegularRegime::Binned { half_width } => {
                    if !(half_width.is_finite() && *half_width > 0.0) {
                        return Err(refuse("a binned regime's half width must be positive"));
                    }
                }
                RegularRegime::Shift { shifts } => {
                    if shifts.is_empty() {
                        return Err(refuse("a shift regime declares no shift"));
                    }
                    let mut ids = BTreeSet::new();
                    for shift in shifts {
                        if !shift.delta.is_finite() {
                            return Err(refuse(format!(
                                "shift '{}' has a non-finite delta",
                                shift.id
                            )));
                        }
                        if !ids.insert(shift.id.as_str()) {
                            return Err(refuse(format!("shift '{}' is declared twice", shift.id)));
                        }
                    }
                }
            }
        }
        if let Some(joint) = joint {
            if joint.intervention_model.is_empty() {
                return Err(refuse(
                    "the joint-model route names no intervention package",
                ));
            }
            if joint.exposure_covariate.is_empty() || joint.event_endpoint.0.is_empty() {
                return Err(refuse(
                    "the joint-model route names its exposure covariate and event endpoint",
                ));
            }
            if names.contains(joint.exposure_covariate.as_str()) {
                return Err(refuse(format!(
                    "the joint route's exposure covariate '{}' is also a baseline covariate or \
mediator of the factorization",
                    joint.exposure_covariate
                )));
            }
        }
        let mut adjustment: Vec<&str> = self
            .identification
            .exchangeability
            .adjustment_set
            .iter()
            .map(String::as_str)
            .collect();
        adjustment.sort_unstable();
        let mut expected: Vec<&str> = names.iter().copied().collect();
        expected.sort_unstable();
        if adjustment != expected {
            return Err(refuse(format!(
                "the declared adjustment set {adjustment:?} is not the baseline covariates and \
mediators the factorization conditions on, {expected:?}"
            )));
        }
        if self.numerics.draws_per_subject == 0 {
            return Err(refuse("draws_per_subject must be at least 1"));
        }
        if let UncertaintyRequest::SubjectBootstrap(boot) = &self.uncertainty {
            if boot.replicates < 2 {
                return Err(refuse("a subject bootstrap needs at least 2 replicates"));
            }
            if !(boot.level > 0.0 && boot.level < 1.0) {
                return Err(refuse("the interval level must lie in (0, 1)"));
            }
            if let Some(strata) = &boot.strata {
                if !factorization.baseline.contains(strata) {
                    return Err(refuse(format!(
                        "bootstrap strata '{strata}' is not a declared baseline covariate"
                    )));
                }
            }
        }
        let positivity = &self.positivity;
        if !(positivity.bandwidth.is_finite() && positivity.bandwidth > 0.0) {
            return Err(refuse("the positivity bandwidth must be positive"));
        }
        if positivity.mediator_strata == 0 {
            return Err(refuse("mediator_strata must be at least 1"));
        }
        Ok(())
    }

    /// The interventions against the estimator and route.
    fn validate_interventions(&self, mediators: &BTreeSet<&str>) -> Result<()> {
        let interventions = &self.estimand.interventions;
        let estimator = self.estimator.name();
        let doubly_robust = self.estimator.doubly_robust();
        let levels = &interventions.levels;
        let check_levels = |levels: &Vec<f64>| -> Result<()> {
            if levels.is_empty() {
                return Err(refuse("no intervention level is declared"));
            }
            if levels.iter().any(|l| !l.is_finite() || *l < 0.0) {
                return Err(refuse(
                    "intervention levels must be finite and non-negative",
                ));
            }
            let mut sorted = levels.clone();
            sorted.sort_by(f64::total_cmp);
            if sorted.windows(2).any(|w| w[0] == w[1]) {
                return Err(refuse("an intervention level is declared twice"));
            }
            Ok(())
        };
        match interventions.kind {
            InterventionKind::ConstantStatic => {
                if !interventions.regimes.is_empty() {
                    return Err(refuse(
                        "constant_static interventions declare levels, not regimes",
                    ));
                }
                match doubly_robust.map(|dr| &dr.regime) {
                    None | Some(RegularRegime::Binned { .. }) => check_levels(levels)?,
                    Some(RegularRegime::Shift { .. }) => {
                        if !levels.is_empty() {
                            return Err(refuse(format!(
                                "the {estimator} estimator under a shift regime reads no constant \
level: a constant level of a continuous exposure is an irregular estimand it does not \
estimate; declare the shifts and no levels"
                            )));
                        }
                    }
                }
            }
            InterventionKind::DynamicExposureRule | InterventionKind::DynamicDoseRule => {
                if doubly_robust.is_some() {
                    return Err(refuse(format!(
                        "dynamic interventions are not provided under the {estimator} estimator, \
whose regimes are the regular binned or shift regimes"
                    )));
                }
                if self.joint_model.is_some() {
                    return Err(refuse(
                        "dynamic interventions are not provided under the joint-model route, \
which takes constant static levels",
                    ));
                }
                if !levels.is_empty() {
                    return Err(refuse(
                        "a dynamic intervention declares regimes, not constant levels",
                    ));
                }
                if interventions.regimes.is_empty() {
                    return Err(refuse("no dynamic regime is declared"));
                }
                let mut ids = BTreeSet::new();
                for regime in &interventions.regimes {
                    if regime.kind() != interventions.kind {
                        return Err(refuse(format!(
                            "regime '{}' is a {:?} rule under {:?} interventions",
                            regime.id(),
                            regime.kind(),
                            interventions.kind
                        )));
                    }
                    if !ids.insert(regime.id()) {
                        return Err(refuse(format!(
                            "regime '{}' is declared twice",
                            regime.id()
                        )));
                    }
                    if !mediators.contains(regime.mediator()) {
                        return Err(refuse(format!(
                            "regime '{}' reads '{}', which is not a declared mediator; a rule on \
a response that is not a declared mediator has no simulated value to read",
                            regime.id(),
                            regime.mediator()
                        )));
                    }
                    match regime {
                        Regime::ExposureRule {
                            baseline_level,
                            threshold,
                            then,
                            ..
                        } => {
                            if !(baseline_level.is_finite() && *baseline_level >= 0.0)
                                || !threshold.is_finite()
                            {
                                return Err(refuse(format!(
                                    "regime '{}': the baseline level and threshold must be finite \
and the level non-negative",
                                    regime.id()
                                )));
                            }
                            if let ExposureAction::SetLevel { level } = then {
                                if !(level.is_finite() && *level >= 0.0) {
                                    return Err(refuse(format!(
                                        "regime '{}': the set level must be finite and \
non-negative",
                                        regime.id()
                                    )));
                                }
                            }
                        }
                        Regime::DoseRule {
                            dose,
                            threshold,
                            then,
                            ..
                        } => {
                            if !threshold.is_finite() {
                                return Err(refuse(format!(
                                    "regime '{}': the threshold must be finite",
                                    regime.id()
                                )));
                            }
                            match dose {
                                DoseAssignment::Constant { amount } => {
                                    if !(amount.is_finite() && *amount > 0.0) {
                                        return Err(refuse(format!(
                                            "regime '{}': the assigned amount must be positive",
                                            regime.id()
                                        )));
                                    }
                                }
                                DoseAssignment::Covariate { id } => {
                                    if !self.factorization.baseline.contains(id) {
                                        return Err(refuse(format!(
                                            "regime '{}': the dose covariate '{id}' is not a \
declared baseline covariate",
                                            regime.id()
                                        )));
                                    }
                                }
                            }
                            if let DoseAction::Reduce { fraction } = then {
                                if !(fraction.is_finite() && *fraction >= 0.0 && *fraction < 1.0) {
                                    return Err(refuse(format!(
                                        "regime '{}': the reduced fraction must lie in [0, 1)",
                                        regime.id()
                                    )));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Every arm in report order: the constant levels, then the regimes or shifts.
    pub fn arms(&self) -> Vec<Arm> {
        let interventions = &self.estimand.interventions;
        let mut arms: Vec<Arm> = interventions
            .levels
            .iter()
            .map(|l| Arm::Level(*l))
            .collect();
        arms.extend(
            interventions
                .regimes
                .iter()
                .map(|r| Arm::Regime(r.id().to_string())),
        );
        if let Some(RegularRegime::Shift { shifts }) =
            self.estimator.doubly_robust().map(|dr| &dr.regime)
        {
            arms.extend(shifts.iter().map(|s| Arm::Regime(s.id.clone())));
        }
        arms
    }

    pub fn digest(&self) -> Result<String> {
        mantra_data::canonical_hash(self)
    }

    /// Every row feature a nuisance model may read.
    pub fn features(&self) -> BTreeSet<String> {
        let mut out: BTreeSet<String> = [
            FEATURE_EXPOSURE,
            FEATURE_EXPOSURE_LAG1,
            FEATURE_INTERVAL,
            FEATURE_INTERVAL_START,
            FEATURE_INTERVAL_LENGTH,
        ]
        .into_iter()
        .map(String::from)
        .collect();
        out.extend(self.factorization.baseline.iter().cloned());
        for mediator in &self.factorization.mediators {
            out.insert(mediator.id.clone());
            out.insert(format!("{}{LAG1_SUFFIX}", mediator.id));
        }
        out
    }
}

fn validate_model(role: &str, model: &NuisanceModel) -> Result<()> {
    let mut ids = BTreeSet::new();
    for parameter in &model.parameters {
        if !ids.insert(parameter.id.as_str()) {
            return Err(refuse(format!(
                "{role}: parameter '{}' is declared twice",
                parameter.id
            )));
        }
        let ok = match parameter.chart {
            ParameterChart::Real => parameter.start.is_finite(),
            ParameterChart::LogPositive => parameter.start.is_finite() && parameter.start > 0.0,
        };
        if !ok {
            return Err(refuse(format!(
                "{role}: parameter '{}' starts outside its chart",
                parameter.id
            )));
        }
    }
    for id in model.family.error_parameters() {
        if !model.parameters.iter().any(|p| p.id == id) {
            return Err(refuse(format!(
                "{role}: the error parameter '{id}' is not declared"
            )));
        }
    }
    for id in model.family.scale_parameters() {
        if model
            .parameters
            .iter()
            .any(|p| p.id == id && p.chart != ParameterChart::LogPositive)
        {
            return Err(refuse(format!(
                "{role}: the error scale '{id}' must use the log_positive chart"
            )));
        }
    }
    if let NuisanceSource::Supplied { values } = &model.source {
        for parameter in &model.parameters {
            if !values.contains_key(&parameter.id) {
                return Err(refuse(format!(
                    "{role}: supplied values omit parameter '{}'",
                    parameter.id
                )));
            }
        }
        if values.len() != model.parameters.len() {
            return Err(refuse(format!(
                "{role}: supplied values name an undeclared parameter"
            )));
        }
    }
    if let Some(floor) = model.simulation_floor {
        if !floor.is_finite() {
            return Err(refuse(format!(
                "{role}: the simulation floor must be finite"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> CausalErRequest {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/causal_er/fixtures/dose.request.json"
        );
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    fn refused(edit: impl FnOnce(&mut CausalErRequest), needle: &str) {
        let mut r = request();
        edit(&mut r);
        let error = r.validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{error} does not name '{needle}'");
    }

    fn hazard(r: &mut CausalErRequest) -> &mut NuisanceModel {
        r.factorization.hazard.as_mut().unwrap()
    }

    fn transition(r: &mut CausalErRequest) -> &mut NuisanceModel {
        r.factorization.mediators[0].transition.as_mut().unwrap()
    }

    fn logistic(ids: &[&str]) -> NuisanceModel {
        NuisanceModel {
            parameters: ids
                .iter()
                .map(|id| NuisanceParameter {
                    id: id.to_string(),
                    chart: ParameterChart::Real,
                    start: 0.0,
                })
                .collect(),
            family: NuisanceFamily::BernoulliLogit,
            predictor: Expression::Fixed {
                id: SemanticId(ids[0].to_string()),
            },
            source: NuisanceSource::Fit,
            simulation_floor: None,
        }
    }

    fn doubly_robust() -> DoublyRobust {
        let mut exposure = logistic(&["G0", "SIGMA_E"]);
        exposure.parameters[1].chart = ParameterChart::LogPositive;
        exposure.parameters[1].start = 0.5;
        exposure.family = NuisanceFamily::Normal {
            error: TbsErrorModel::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_E".into()),
            },
        };
        let mut outcome = logistic(&["Q0"]);
        outcome.family = NuisanceFamily::QuasiBinomialLogit;
        DoublyRobust {
            regime: RegularRegime::Binned { half_width: 0.25 },
            exposure_model: exposure,
            outcome_model: outcome,
            propensity_floor: 0.01,
            cross_fitting: None,
        }
    }

    fn aipw(r: &mut CausalErRequest) {
        r.estimator = Estimator::LongitudinalAipw(doubly_robust());
        r.factorization.hazard = None;
        r.factorization.mediators[0].transition = None;
    }

    fn dynamic(r: &mut CausalErRequest) {
        r.estimand.interventions.kind = InterventionKind::DynamicExposureRule;
        r.estimand.interventions.levels.clear();
        r.estimand.interventions.regimes = vec![Regime::ExposureRule {
            id: "hold_when_low".into(),
            baseline_level: 2.0,
            mediator: "B".into(),
            comparison: Comparison::LessThan,
            threshold: 0.5,
            then: ExposureAction::HoldZero,
        }];
        r.estimand.contrasts.clear();
    }

    #[test]
    fn the_fixture_request_is_valid_and_its_digest_is_stable() {
        let r = request();
        r.validate().unwrap();
        assert_eq!(r.digest().unwrap(), r.clone().digest().unwrap());
        assert!(r.features().contains("B_lag1"));
        assert_eq!(r.estimator, Estimator::ParametricGFormula);
        // The default estimator is not written, so a request without it keeps its bytes.
        let text = serde_json::to_string(&r).unwrap();
        assert!(!text.contains("\"estimator\""));
        assert!(!text.contains("\"regimes\""));
    }

    #[test]
    fn the_new_kinds_round_trip_and_the_fixture_shapes_still_read() {
        let mut r = request();
        aipw(&mut r);
        r.validate().unwrap();
        let text = serde_json::to_string(&r).unwrap();
        assert!(text.contains("\"kind\":\"longitudinal_aipw\""));
        let back: CausalErRequest = serde_json::from_str(&text).unwrap();
        assert_eq!(back, r);
        let mut d = request();
        dynamic(&mut d);
        d.validate().unwrap();
        let back: CausalErRequest =
            serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();
        assert_eq!(back, d);
        assert_eq!(d.arms(), vec![Arm::Regime("hold_when_low".into())]);
        let contrast: Contrast =
            serde_json::from_str(r#"{"from": 1.0, "to": "hold_when_low"}"#).unwrap();
        assert_eq!(contrast.from, Arm::Level(1.0));
        assert_eq!(contrast.to, Arm::Regime("hold_when_low".into()));
    }

    #[test]
    fn every_contract_violation_is_refused_by_name() {
        refused(
            |r| r.schema_version = "mantra.causal-er-request/v0".into(),
            "not mantra.causal-er-request/v0",
        );
        refused(|r| r.estimand.grids.clear(), "no interval grid");
        refused(
            |r| r.estimand.grids[0].boundaries = vec![0.0, 2.0, 1.0],
            "strictly increasing",
        );
        refused(
            |r| r.estimand.grids.push(r.estimand.grids[0].clone()),
            "declared twice",
        );
        refused(
            |r| r.estimand.interventions.levels.clear(),
            "no intervention level",
        );
        refused(
            |r| r.estimand.interventions.levels.push(1.0),
            "declared twice",
        );
        refused(
            |r| r.estimand.contrasts[0].to = Arm::Level(7.0),
            "not a declared intervention level, regime or shift",
        );
        refused(|r| r.factorization.markov_order = 2, "markov_order 2");
        refused(
            |r| r.factorization.mediators.clear(),
            "direct standardization",
        );
        refused(
            |r| r.factorization.baseline.push("exposure".into()),
            "reserved",
        );
        refused(
            |r| r.factorization.mediators[0].series = "R".into(),
            "reads the outcome series",
        );
        refused(
            |r| {
                r.identification.exchangeability.adjustment_set.pop();
            },
            "adjustment set",
        );
        refused(|r| r.numerics.draws_per_subject = 0, "draws_per_subject");
        refused(|r| r.positivity.bandwidth = 0.0, "bandwidth");
        refused(
            |r| hazard(r).simulation_floor = Some(0.0),
            "never simulated",
        );
        refused(
            |r| {
                let family = transition(r).family.clone();
                hazard(r).family = family;
            },
            "bernoulli_logit",
        );
        refused(
            |r| transition(r).parameters[2].chart = ParameterChart::Real,
            "log_positive",
        );
        refused(
            |r| {
                transition(r).parameters.pop();
            },
            "not declared",
        );
        refused(
            |r| {
                r.uncertainty = UncertaintyRequest::SubjectBootstrap(SubjectBootstrap {
                    replicates: 1,
                    level: 0.95,
                    strata: None,
                    pop_pk: PopPkTreatment::Refit,
                })
            },
            "at least 2 replicates",
        );
        refused(
            |r| {
                r.uncertainty = UncertaintyRequest::SubjectBootstrap(SubjectBootstrap {
                    replicates: 10,
                    level: 0.95,
                    strata: Some("ARM".into()),
                    pop_pk: PopPkTreatment::Refit,
                })
            },
            "not a declared baseline covariate",
        );
        refused(
            |r| {
                hazard(r).source = NuisanceSource::Supplied {
                    values: BTreeMap::from([("A0".into(), 0.0)]),
                }
            },
            "omit parameter",
        );
        // Issue #338: the routes refuse by name what they do not read.
        refused(|r| r.factorization.hazard = None, "declares no hazard");
        refused(
            |r| r.factorization.mediators[0].transition = None,
            "declares no transition",
        );
        refused(
            |r| {
                r.estimand.interventions.regimes.push(Regime::ExposureRule {
                    id: "x".into(),
                    baseline_level: 1.0,
                    mediator: "B".into(),
                    comparison: Comparison::LessThan,
                    threshold: 0.5,
                    then: ExposureAction::HoldZero,
                })
            },
            "declare levels, not regimes",
        );
        refused(
            |r| {
                dynamic(r);
                r.estimand.interventions.levels.push(1.0);
            },
            "regimes, not constant levels",
        );
        refused(
            |r| {
                dynamic(r);
                r.estimand.interventions.regimes.clear();
            },
            "no dynamic regime",
        );
        refused(
            |r| {
                dynamic(r);
                if let Regime::ExposureRule { mediator, .. } =
                    &mut r.estimand.interventions.regimes[0]
                {
                    *mediator = "R".into();
                }
            },
            "not a declared mediator",
        );
        refused(
            |r| {
                dynamic(r);
                r.estimand.interventions.kind = InterventionKind::DynamicDoseRule;
            },
            "is a DynamicExposureRule rule under DynamicDoseRule",
        );
        refused(
            |r| {
                dynamic(r);
                r.estimand.interventions.regimes = vec![Regime::DoseRule {
                    id: "d".into(),
                    dose: DoseAssignment::Covariate { id: "ARM".into() },
                    mediator: "B".into(),
                    comparison: Comparison::LessThan,
                    threshold: 0.5,
                    then: DoseAction::Hold,
                }];
                r.estimand.interventions.kind = InterventionKind::DynamicDoseRule;
            },
            "not a declared baseline covariate",
        );
        refused(
            |r| {
                aipw(r);
                dynamic(r);
            },
            "dynamic interventions are not provided under the LongitudinalAipw",
        );
        refused(
            |r| {
                aipw(r);
                r.factorization.mediators[0].transition =
                    request().factorization.mediators[0].transition.clone();
            },
            "does not simulate mediator histories",
        );
        refused(
            |r| {
                aipw(r);
                r.factorization.hazard = request().factorization.hazard.clone();
            },
            "declares a discrete-time hazard it would not read",
        );
        refused(
            |r| {
                aipw(r);
                if let Estimator::LongitudinalAipw(dr) = &mut r.estimator {
                    dr.regime = RegularRegime::Shift {
                        shifts: vec![ExposureShift {
                            id: "up".into(),
                            delta: 0.5,
                        }],
                    };
                }
            },
            "a constant level of a continuous exposure is an irregular estimand",
        );
        refused(
            |r| {
                aipw(r);
                if let Estimator::LongitudinalAipw(dr) = &mut r.estimator {
                    dr.outcome_model.family = NuisanceFamily::BernoulliLogit;
                }
            },
            "must be quasi_binomial_logit",
        );
        refused(
            |r| {
                aipw(r);
                if let Estimator::LongitudinalAipw(dr) = &mut r.estimator {
                    dr.propensity_floor = 0.0;
                }
            },
            "propensity floor",
        );
        refused(
            |r| {
                aipw(r);
                r.identification.censoring = CensoringDeclaration::InformativeModelled {
                    note: String::new(),
                    model: logistic(&["C0"]),
                    dropout_sensitivity: None,
                };
            },
            "informative censoring (censoring: informative_modelled) is not provided under the \
LongitudinalAipw",
        );
        refused(
            |r| {
                r.identification.competing_events = CompetingEventsDeclaration::CauseSpecific {
                    series: "R".into(),
                    event_value: 1.0,
                    order: WithinIntervalOrder::CompetingFirst,
                    estimand: CompetingEstimand::TotalEffect,
                    hazard: logistic(&["D0"]),
                };
            },
            "reads the outcome series",
        );
        refused(
            |r| {
                r.identification.censoring = CensoringDeclaration::InformativeModelled {
                    note: String::new(),
                    model: logistic(&["C0"]),
                    dropout_sensitivity: Some(DropoutSensitivity {
                        log_odds_shifts: vec![],
                    }),
                };
            },
            "no log-odds shift",
        );
        let joint = || JointModelRoute {
            intervention_model: "pd.model.json".into(),
            exposure_covariate: "E".into(),
            event_endpoint: SemanticId("PFS".into()),
            assumptions: ContinuousTimeDeclarations {
                exchangeability_given_latent_process_and_history: String::new(),
                positivity: String::new(),
                consistency: String::new(),
                non_informative_visit_process: String::new(),
            },
        };
        refused(
            |r| r.joint_model = Some(joint()),
            "declares mediators it would not read",
        );
        refused(
            |r| {
                r.joint_model = Some(joint());
                r.factorization.mediators.clear();
                r.identification.exchangeability.adjustment_set = vec!["B0".into()];
            },
            "the joint-model route integrates the fitted model's hazard",
        );
        refused(
            |r| {
                r.joint_model = Some(joint());
                r.factorization.mediators.clear();
                r.factorization.hazard = None;
                r.identification.exchangeability.adjustment_set = vec!["B0".into()];
                r.estimand.interventions.kind = InterventionKind::DynamicExposureRule;
            },
            "dynamic interventions are not provided under the joint-model route",
        );
        refused(
            |r| {
                aipw(r);
                r.joint_model = Some(joint());
                r.factorization.mediators.clear();
                r.identification.exchangeability.adjustment_set = vec!["B0".into()];
            },
            "is not provided under the joint-model route",
        );
    }
}
