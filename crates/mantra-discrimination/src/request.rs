//! `mantra.model-discrimination-request/v1alpha1` (issue #238, `docs/model-discrimination.md`):
//! one prespecified pair of rival models, the statistic that compares their fits, the rule that
//! turns it into `prefer_a`, `prefer_b` or `indeterminate`, and the generators and designs the
//! rule's operating characteristics are estimated under. An analysis request beside two model
//! packages and the events, never part of either package.

use std::collections::{BTreeMap, BTreeSet};

use mantra_fit::OptimizerKind;
use mantra_model::held::HeldParameterRequest;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MODEL_DISCRIMINATION_REQUEST_SCHEMA: &str =
    "mantra.model-discrimination-request/v1alpha1";

/// One of the two candidates.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    A,
    B,
}

impl Side {
    pub fn word(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }
}

/// What the procedure returns for one dataset.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    PreferA,
    PreferB,
    Indeterminate,
}

impl Decision {
    pub fn word(self) -> &'static str {
        match self {
            Self::PreferA => "prefer_a",
            Self::PreferB => "prefer_b",
            Self::Indeterminate => "indeterminate",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiscriminationRequest {
    pub schema_version: String,
    pub models: Models,
    pub statistic: StatisticSpec,
    pub decision: DecisionRule,
    /// Data-generating scenarios; a study needs at least one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<ScenarioSpec>,
    /// The candidate designs; none means the events as given.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub designs: Vec<DesignSpec>,
    #[serde(default)]
    pub replicates: Replicates,
    /// Endpoints whose observation-class records are removed from every dataset before either
    /// model is fitted (the datasets are simulated whole). Each model's residual parameters of a
    /// left-out endpoint are held at its package's values, and the report names them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leave_out_endpoints: Vec<String>,
    /// The budget of a mapped analysis (`mantra discriminate mapped`); a study does not read it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mapped: Option<crate::mapped::MappedSpec>,
    /// The budget of the parametric accelerators (`mantra discriminate parametric`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parametric: Option<crate::parametric::ParametricSpec>,
    #[serde(default)]
    pub seed: u64,
    /// The level of every Monte Carlo interval.
    #[serde(default = "default_level")]
    pub interval_level: f64,
    #[serde(default, skip_serializing_if = "Gates::is_empty")]
    pub gates: Gates,
}

fn default_level() -> f64 {
    0.95
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Models {
    pub a: ModelSpec,
    pub b: ModelSpec,
}

impl Models {
    pub fn of(&self, side: Side) -> &ModelSpec {
        match side {
            Side::A => &self.a,
            Side::B => &self.b,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// What the model is called in the report; never read.
    pub label: String,
    #[serde(default)]
    pub fit: FitSpec,
}

/// How a candidate is fitted to every dataset: frozen across replicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitSpec {
    #[serde(default = "default_optimizer")]
    pub optimizer: OptimizerKind,
    #[serde(default = "default_iterations")]
    pub max_iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldParameterRequest>,
    /// The declared starts, each fitted; the fit kept is the converged one of lowest objective
    /// (the lowest of all where none converged). None means the package's own values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<StartSpec>,
    /// A population prior every fit of this model is under (issue #383,
    /// `docs/population-priors.md`): each fit is then the posterior mode named
    /// `map(<objective>)`, read only by `map_objective_difference`. A hierarchical (shrinkage)
    /// factor, which has no mode to report, is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<mantra_fit::population_prior::PopulationPriorDocument>>,
}

fn default_optimizer() -> OptimizerKind {
    OptimizerKind::Rtr
}

fn default_iterations() -> usize {
    mantra_fit::FitConfig::default().max_iterations
}

impl Default for FitSpec {
    fn default() -> Self {
        Self {
            optimizer: default_optimizer(),
            max_iterations: default_iterations(),
            held: None,
            starts: Vec::new(),
            population_prior: None,
        }
    }
}

/// Where one fit of a candidate starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StartSpec {
    /// The package's declared values.
    Package,
    /// The package's values with these population parameters replaced, by id.
    Values {
        id: String,
        values: BTreeMap<String, f64>,
    },
    /// The other candidate's kept fit, written into this package by the shared estimate transfer
    /// (`mantra_model::estimate_transfer`): parameters by id after `mappings`, covariance cells by
    /// their effects, everything the other model does not have at its declared value.
    FromFitOfOther {
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        mappings: BTreeMap<String, String>,
    },
}

impl StartSpec {
    pub fn id(&self) -> &str {
        match self {
            Self::Package => "package",
            Self::Values { id, .. } => id,
            Self::FromFitOfOther { .. } => "from_fit_of_other",
        }
    }
}

/// The sample size BIC counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleSize {
    /// Observed, censored and aggregate records.
    InformativeRecords,
    /// Subjects with at least one such record.
    Subjects,
}

/// The statistic `T` of one dataset. Every kind is oriented alike: a larger value is more
/// evidence for B over A.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StatisticSpec {
    /// `2 (NLL_A - NLL_B)` of the two fits' minimized objectives. `restricted` declares which
    /// model is nested in the other (never inferred): the statistic is then the likelihood-ratio
    /// statistic up to its sign, and a full fit above the restricted one by more than
    /// `negative_tolerance` is a failed statistic, the full fit having stopped at a local optimum.
    LikelihoodRatio {
        restricted: Side,
        #[serde(default = "default_negative_tolerance")]
        negative_tolerance: f64,
    },
    /// `sum_u (l_B,u - l_A,u)` over the independent units both objectives are summed over, each
    /// `l` the unit's term of its model's named marginal approximation at that model's fit.
    /// `standardized` divides by `sqrt(n) s`, `s` the units' sample standard deviation (Vuong's
    /// form); it is refused where a unit has no term in either fit.
    LogScoreDifference {
        #[serde(default)]
        standardized: bool,
    },
    /// `AIC_A - AIC_B`, `k` each model's estimated coordinates. A named policy, never a test.
    AicDifference,
    /// `BIC_A - BIC_B`. A named policy, never a test.
    BicDifference { sample_size: SampleSize },
    /// `sum_e w_e (D_A,e - D_B,e) + w_shared (S_A - S_B)`: each endpoint's conditional data NLL at
    /// its model's joint mode and the shared terms' sum, weighted. A composite decision utility,
    /// never a likelihood ratio; an endpoint with no weight is refused.
    WeightedEndpointUtility {
        weights: BTreeMap<String, f64>,
        shared: f64,
    },
    /// `MAP_A - MAP_B` (issue #383): the two fits' minimized objectives when each model is
    /// fitted under its own declared population prior, each `-log L~(D | psi) - log pi(psi)` at
    /// its posterior mode, recorded with those two parts. A difference of unnormalized log
    /// posterior densities at two modes: never a likelihood ratio, a Bayes factor or a marginal
    /// likelihood, so it has no nominal reference; its thresholds are empirical, or fixed where
    /// every factor of both priors is a normalized density.
    MapObjectiveDifference,
}

fn default_negative_tolerance() -> f64 {
    1e-6
}

impl StatisticSpec {
    pub fn word(&self) -> &'static str {
        match self {
            Self::LikelihoodRatio { .. } => "likelihood_ratio",
            Self::LogScoreDifference {
                standardized: false,
            } => "log_score_difference",
            Self::LogScoreDifference { standardized: true } => "standardized_log_score_difference",
            Self::AicDifference => "aic_difference",
            Self::BicDifference { .. } => "bic_difference",
            Self::WeightedEndpointUtility { .. } => "weighted_endpoint_utility",
            Self::MapObjectiveDifference => "map_objective_difference",
        }
    }

    /// Whether the statistic reads each unit's pair of terms.
    pub fn reads_units(&self) -> bool {
        matches!(self, Self::LogScoreDifference { standardized: true })
    }

    /// Whether the statistic reads the endpoint terms.
    pub fn reads_endpoints(&self) -> bool {
        matches!(self, Self::WeightedEndpointUtility { .. })
    }
}

/// The reference distribution of a nominal threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NominalReference {
    /// Chi-square with the difference of the two models' estimated coordinates as its degrees of
    /// freedom: the likelihood-ratio statistic's, for the side that rejects the restricted model.
    ChiSquare,
    /// The standard normal: the standardized log-score difference's.
    StandardNormal,
}

/// How an empirical threshold reads a null scenario of several truth points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompositeNull {
    /// The scenario has one truth point (a plug-in null); several are refused.
    #[default]
    PlugIn,
    /// The most conservative of the points' quantiles: error control at every point of the grid,
    /// and at no truth outside it.
    WorstCase,
    /// The quantile of the points' statistics pooled by their weights.
    Weighted,
}

/// Where a threshold comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "provider", rename_all = "snake_case", deny_unknown_fields)]
pub enum ThresholdSpec {
    /// This side never rejects.
    Never,
    Fixed {
        value: f64,
    },
    /// The reference distribution's quantile at `level`, under regularity the request declares
    /// (`regular: true` is required: the hypothesis is in the interior, every parameter is
    /// identified under it) and each dataset's fits are checked against; a dataset whose fits
    /// carry a boundary diagnostic is indeterminate, never judged by the nominal cutoff.
    Nominal {
        reference: NominalReference,
        level: f64,
        regular: bool,
    },
    /// The quantile of the statistic over the calibration replicates of `scenario`, at this
    /// design: the `1 - level` quantile for `reject_a_above`, the `level` quantile for
    /// `reject_b_below`. The calibration streams are never the evaluation's.
    Empirical {
        scenario: String,
        level: f64,
        #[serde(default)]
        composite: CompositeNull,
    },
}

/// A limit on how much the preferred model may lose on one endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointConstraint {
    pub endpoint: String,
    /// The largest amount, in nats, by which the preferred model's conditional data NLL of this
    /// endpoint may exceed the other's; beyond it the decision is indeterminate.
    pub max_harm_nll: f64,
}

/// The decision rule. A is rejected where `T` exceeds `reject_a_above`, B where `T` lies below
/// `reject_b_below`; the decision is `prefer_b` where only A is rejected, `prefer_a` where only B
/// is, and indeterminate where neither or both are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRule {
    pub reject_a_above: ThresholdSpec,
    pub reject_b_below: ThresholdSpec,
    /// Where set, a dataset whose distinguishability statistic `n s^2` (the units' variance of
    /// `l_B,u - l_A,u`, times their number) does not exceed it is indeterminate: the two fitted
    /// models are not told apart. A nominal reference is refused (its weighted chi-square law is
    /// not derived for a Laplace objective).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distinguishable_above: Option<ThresholdSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoint_constraints: Vec<EndpointConstraint>,
    /// Whether a fit that did not converge fails its dataset (the default) or is used as it is.
    #[serde(default = "yes")]
    pub require_convergence: bool,
}

fn yes() -> bool {
    true
}

impl DecisionRule {
    pub fn thresholds(&self) -> Vec<(&'static str, &ThresholdSpec)> {
        let mut all = vec![
            ("reject_a_above", &self.reject_a_above),
            ("reject_b_below", &self.reject_b_below),
        ];
        if let Some(spec) = &self.distinguishable_above {
            all.push(("distinguishable_above", spec));
        }
        all
    }

    pub fn reads_units(&self) -> bool {
        self.distinguishable_above.is_some()
    }

    pub fn reads_endpoints(&self) -> bool {
        !self.endpoint_constraints.is_empty()
    }
}

/// What generates a scenario's data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Generator {
    A,
    B,
    /// Neither candidate: a model package at a path beside the request.
    External {
        model: String,
    },
}

impl Generator {
    pub fn word(&self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
            Self::External { .. } => "external",
        }
    }
}

/// One data-generating truth: the generator's package with these population parameters replaced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TruthPoint {
    pub id: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, f64>,
    /// Its weight in a `weighted` composite; absent means one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// Which hypothesis a scenario is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Null,
    Alternative,
}

/// A scenario declared as a hypothesis: the decision that counts as rejecting the null. Its rate
/// is the type-I error under a `null` scenario and the power under an `alternative` one. Without
/// this a scenario's report is its decision probabilities and nothing is called an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Hypothesis {
    pub role: Role,
    pub rejection: Decision,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSpec {
    pub id: String,
    pub generator: Generator,
    /// The truth points; none means the generator's package as declared (one point, `declared`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truths: Vec<TruthPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis: Option<Hypothesis>,
}

impl ScenarioSpec {
    /// The scenario's truth points, the declared package standing for none.
    pub fn points(&self) -> Vec<TruthPoint> {
        if self.truths.is_empty() {
            vec![TruthPoint {
                id: "declared".into(),
                values: BTreeMap::new(),
                weight: None,
            }]
        } else {
            self.truths.clone()
        }
    }
}

/// One candidate design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DesignSpec {
    /// The events as given.
    Template { id: String },
    /// The events' subjects replicated to this many
    /// (`mantra_data::replication::replicate_subjects`), so a smaller design's subjects are among
    /// a larger one's.
    Subjects { id: String, subjects: usize },
    /// An event document at a path beside the request.
    Events { id: String, events: String },
}

impl DesignSpec {
    pub fn id(&self) -> &str {
        match self {
            Self::Template { id } | Self::Subjects { id, .. } | Self::Events { id, .. } => id,
        }
    }
}

/// When the evaluation replicates of a cell stop before their count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrecisionStop {
    /// Replicates are run in batches of this many, the rule read after each.
    pub batch: usize,
    /// Stop once the interval of every decision rate of the cell is no wider than twice this.
    /// The rule reads interval widths only, never which side of a gate an estimate lies on.
    pub max_half_width: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Replicates {
    /// Replicates of each scenario an empirical threshold names, on the calibration streams.
    #[serde(default)]
    pub calibration: usize,
    /// Replicates of every scenario on the evaluation streams (the most, under `stopping`).
    #[serde(default)]
    pub evaluation: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopping: Option<PrecisionStop>,
}

/// The nominal type-I error a null scenario's observed rate is held against.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypeOneGate {
    pub nominal: f64,
    /// The level of the binomial prediction region of the nominal rate at the cell's replicates.
    #[serde(default = "default_level")]
    pub region_level: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PowerGate {
    pub target: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gates {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_one_error: Option<TypeOneGate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<PowerGate>,
}

impl Gates {
    pub fn is_empty(&self) -> bool {
        self.type_one_error.is_none() && self.power.is_none()
    }
}

fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(MantraError::Validation(message.into()))
}

fn file_id(what: &str, id: &str) -> Result<()> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return refuse(format!(
            "{what} id `{id}` must be letters, digits, `_` or `-`"
        ));
    }
    Ok(())
}

fn rate(what: &str, value: f64) -> Result<()> {
    if !(value > 0.0 && value < 1.0) {
        return refuse(format!(
            "{what} must lie strictly between 0 and 1, not {value}"
        ));
    }
    Ok(())
}

impl DiscriminationRequest {
    /// The scenarios an empirical threshold names, each once.
    pub fn calibration_scenarios(&self) -> BTreeSet<String> {
        self.decision
            .thresholds()
            .into_iter()
            .filter_map(|(_, spec)| match spec {
                ThresholdSpec::Empirical { scenario, .. } => Some(scenario.clone()),
                _ => None,
            })
            .collect()
    }

    /// The designs, the events as given standing for none.
    pub fn designs(&self) -> Vec<DesignSpec> {
        if self.designs.is_empty() {
            vec![DesignSpec::Template {
                id: "template".into(),
            }]
        } else {
            self.designs.clone()
        }
    }

    pub fn scenario(&self, id: &str) -> Option<&ScenarioSpec> {
        self.scenarios.iter().find(|scenario| scenario.id == id)
    }

    /// What the request alone can be refused for.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != MODEL_DISCRIMINATION_REQUEST_SCHEMA {
            return refuse(format!(
                "schema_version must be {MODEL_DISCRIMINATION_REQUEST_SCHEMA}, not {}",
                self.schema_version
            ));
        }
        rate("interval_level", self.interval_level)?;
        for side in [Side::A, Side::B] {
            let spec = self.models.of(side);
            if spec.fit.max_iterations == 0 {
                return refuse(format!("model {}: max_iterations is zero", side.word()));
            }
            let mut ids = BTreeSet::new();
            for start in &spec.fit.starts {
                if !ids.insert(start.id()) {
                    return refuse(format!(
                        "model {}: two starts are named `{}`",
                        side.word(),
                        start.id()
                    ));
                }
            }
        }
        // One fit of one model must be able to run before the other's.
        let from_other = |side: Side| {
            self.models
                .of(side)
                .fit
                .starts
                .iter()
                .any(|start| matches!(start, StartSpec::FromFitOfOther { .. }))
        };
        if from_other(Side::A) && from_other(Side::B) {
            return refuse(
                "both models start from the other's fit: one of them must be fitted first",
            );
        }
        for side in [Side::A, Side::B] {
            if from_other(side)
                && self
                    .models
                    .of(side)
                    .fit
                    .starts
                    .iter()
                    .all(|start| matches!(start, StartSpec::FromFitOfOther { .. }))
                && self.models.of(side).fit.starts.len() > 1
            {
                return refuse(format!(
                    "model {}: more than one start from the other's fit",
                    side.word()
                ));
            }
        }
        match &self.statistic {
            StatisticSpec::LikelihoodRatio {
                negative_tolerance, ..
            } => {
                if !(negative_tolerance.is_finite() && *negative_tolerance >= 0.0) {
                    return refuse("likelihood_ratio: negative_tolerance must be finite and >= 0");
                }
            }
            StatisticSpec::WeightedEndpointUtility { weights, shared } => {
                if weights.is_empty() {
                    return refuse("weighted_endpoint_utility: no endpoint has a weight");
                }
                if weights.values().chain([shared]).any(|w| !w.is_finite()) {
                    return refuse("weighted_endpoint_utility: a weight is not finite");
                }
            }
            StatisticSpec::LogScoreDifference { .. }
            | StatisticSpec::AicDifference
            | StatisticSpec::BicDifference { .. }
            | StatisticSpec::MapObjectiveDifference => {}
        }
        self.validate_population_priors()?;
        for (name, spec) in self.decision.thresholds() {
            match spec {
                ThresholdSpec::Never => {
                    if name == "distinguishable_above" {
                        return refuse("distinguishable_above: `never` would make every dataset indeterminate; omit the threshold instead");
                    }
                }
                ThresholdSpec::Fixed { value } => {
                    if !value.is_finite() {
                        return refuse(format!("{name}: the fixed value is not finite"));
                    }
                }
                ThresholdSpec::Nominal {
                    reference,
                    level,
                    regular,
                } => {
                    rate(&format!("{name}: level"), *level)?;
                    if !regular {
                        return refuse(format!(
                            "{name}: a nominal threshold needs `regular: true`, the declaration \
                             that the hypothesis is interior and every parameter identified under \
                             it; without it use an empirical threshold"
                        ));
                    }
                    if name == "distinguishable_above" {
                        return refuse(
                            "distinguishable_above: no nominal reference is supported (the \
                             variance statistic's weighted chi-square law is not derived for a \
                             Laplace objective); use an empirical or fixed threshold",
                        );
                    }
                    match (reference, &self.statistic) {
                        (
                            NominalReference::ChiSquare,
                            StatisticSpec::LikelihoodRatio { restricted, .. },
                        ) => {
                            let rejects_restricted = match restricted {
                                Side::A => "reject_a_above",
                                Side::B => "reject_b_below",
                            };
                            if name != rejects_restricted {
                                return refuse(format!(
                                    "{name}: the chi-square reference is the likelihood-ratio \
                                     statistic's under the restricted model {}; it gives \
                                     `{rejects_restricted}` only",
                                    restricted.word()
                                ));
                            }
                        }
                        (
                            NominalReference::StandardNormal,
                            StatisticSpec::LogScoreDifference { standardized: true },
                        ) => {}
                        (reference, statistic) => {
                            return refuse(format!(
                                "{name}: {reference:?} is not a reference distribution of the \
                                 statistic `{}`: chi_square is the likelihood_ratio's and \
                                 standard_normal the standardized log_score_difference's; an \
                                 information criterion, a utility or a MAP objective difference \
                                 has none",
                                statistic.word()
                            ))
                        }
                    }
                }
                ThresholdSpec::Empirical {
                    scenario,
                    level,
                    composite,
                } => {
                    rate(&format!("{name}: level"), *level)?;
                    let Some(found) = self.scenario(scenario) else {
                        return refuse(format!(
                            "{name}: the calibration scenario `{scenario}` is not declared"
                        ));
                    };
                    if *composite == CompositeNull::PlugIn && found.truths.len() > 1 {
                        return refuse(format!(
                            "{name}: scenario `{scenario}` has {} truth points; a plug-in null \
                             has one, so declare `composite: worst_case` or `weighted`",
                            found.truths.len()
                        ));
                    }
                    if self.replicates.calibration == 0 {
                        return refuse(format!(
                            "{name}: an empirical threshold needs calibration replicates"
                        ));
                    }
                }
            }
        }
        for constraint in &self.decision.endpoint_constraints {
            if !(constraint.max_harm_nll.is_finite() && constraint.max_harm_nll >= 0.0) {
                return refuse(format!(
                    "endpoint constraint on `{}`: max_harm_nll must be finite and >= 0",
                    constraint.endpoint
                ));
            }
        }
        let mut ids = BTreeSet::new();
        for scenario in &self.scenarios {
            file_id("scenario", &scenario.id)?;
            if !ids.insert(&scenario.id) {
                return refuse(format!("two scenarios are named `{}`", scenario.id));
            }
            let mut points = BTreeSet::new();
            for point in &scenario.truths {
                file_id("truth point", &point.id)?;
                if !points.insert(&point.id) {
                    return refuse(format!(
                        "scenario `{}`: two truth points are named `{}`",
                        scenario.id, point.id
                    ));
                }
                if point.values.values().any(|v| !v.is_finite()) {
                    return refuse(format!(
                        "scenario `{}`, truth `{}`: a value is not finite",
                        scenario.id, point.id
                    ));
                }
                if point.weight.is_some_and(|w| !(w.is_finite() && w > 0.0)) {
                    return refuse(format!(
                        "scenario `{}`, truth `{}`: a weight must be positive",
                        scenario.id, point.id
                    ));
                }
            }
            if let Some(hypothesis) = &scenario.hypothesis {
                if hypothesis.rejection == Decision::Indeterminate {
                    return refuse(format!(
                        "scenario `{}`: an indeterminate decision rejects nothing",
                        scenario.id
                    ));
                }
            }
        }
        let mut ids = BTreeSet::new();
        for design in &self.designs {
            file_id("design", design.id())?;
            if !ids.insert(design.id()) {
                return refuse(format!("two designs are named `{}`", design.id()));
            }
            if let DesignSpec::Subjects { subjects: 0, .. } = design {
                return refuse(format!("design `{}` has no subjects", design.id()));
            }
        }
        if let Some(stop) = &self.replicates.stopping {
            if stop.batch == 0 {
                return refuse("stopping: batch is zero");
            }
            rate("stopping: max_half_width", stop.max_half_width)?;
        }
        if let Some(gate) = &self.gates.type_one_error {
            rate("gates.type_one_error.nominal", gate.nominal)?;
            rate("gates.type_one_error.region_level", gate.region_level)?;
            if !self.scenarios.iter().any(|s| {
                s.hypothesis
                    .is_some_and(|hypothesis| hypothesis.role == Role::Null)
            }) {
                return refuse(
                    "gates.type_one_error: no scenario is declared a null hypothesis, so no \
                     decision is a type-I error",
                );
            }
        }
        if let Some(gate) = &self.gates.power {
            rate("gates.power.target", gate.target)?;
            if !self.scenarios.iter().any(|s| {
                s.hypothesis
                    .is_some_and(|hypothesis| hypothesis.role == Role::Alternative)
            }) {
                return refuse(
                    "gates.power: no scenario is declared an alternative hypothesis, so no \
                     decision rate is a power",
                );
            }
        }
        Ok(())
    }

    /// What a study needs beyond [`Self::validate`].
    /// The population priors the request declares, against its statistic and rule (issue #383):
    /// `map_objective_difference` reads two fits each under its own prior and no other statistic
    /// reads a fit under one.
    fn validate_population_priors(&self) -> Result<()> {
        let declared = |side: Side| self.models.of(side).fit.population_prior.as_deref();
        for side in [Side::A, Side::B] {
            if let Some(document) = declared(side) {
                document
                    .validate()
                    .and_then(|()| {
                        mantra_fit::population_prior::refuse_hierarchical(
                            document,
                            "a discrimination fit",
                        )
                    })
                    .map_err(|error| {
                        MantraError::Validation(format!(
                            "model {}: population_prior: {error}",
                            side.word()
                        ))
                    })?;
            }
        }
        let map = matches!(self.statistic, StatisticSpec::MapObjectiveDifference);
        match (map, declared(Side::A), declared(Side::B)) {
            (true, Some(a), Some(b)) => {
                if self.decision.distinguishable_above.is_some() {
                    return refuse(
                        "distinguishable_above reads the units' terms, and a fit's prior term \
                         belongs to no unit: map_objective_difference has no unit additivity",
                    );
                }
                let unnormalized = [(Side::A, a), (Side::B, b)].into_iter().find_map(|(side, d)| {
                    d.factors
                        .iter()
                        .position(|factor| {
                            matches!(
                                factor,
                                mantra_fit::population_prior::PopulationPriorFactor::Flat { .. }
                                    | mantra_fit::population_prior::PopulationPriorFactor::NetworkRoughness { .. }
                            )
                        })
                        .map(|index| (side, index, d.factors[index].kind_label()))
                });
                if let Some((side, index, kind)) = unnormalized {
                    for (name, spec) in self.decision.thresholds() {
                        if matches!(spec, ThresholdSpec::Fixed { .. }) {
                            return refuse(format!(
                                "{name}: a fixed threshold on map_objective_difference needs \
                                 normalized priors, and model {}'s factor {index} ({kind}) is a \
                                 density only up to a constant; use an empirical threshold",
                                side.word()
                            ));
                        }
                    }
                }
                Ok(())
            }
            (true, _, _) => refuse(
                "map_objective_difference compares two posterior modes: both models must declare \
                 fit.population_prior (without priors the difference is log_score_difference)",
            ),
            (false, None, None) => Ok(()),
            (false, _, _) => refuse(format!(
                "a model declares fit.population_prior, so its fits are posterior modes, not \
                 marginal likelihoods: `{}` reads a likelihood; map_objective_difference is the \
                 statistic of two fits under priors",
                self.statistic.word()
            )),
        }
    }

    pub fn validate_for_study(&self) -> Result<()> {
        self.validate()?;
        if self.scenarios.is_empty() {
            return refuse("a study needs at least one data-generating scenario");
        }
        if self.replicates.evaluation == 0 {
            return refuse("a study needs evaluation replicates");
        }
        Ok(())
    }
}
