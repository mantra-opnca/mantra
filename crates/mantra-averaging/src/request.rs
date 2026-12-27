//! `mantra.model-averaging-request/v1alpha1` (issue #322, `docs/model-averaging.md`): a frozen set
//! of candidate models, the rule that weights them, the one quantity they all answer, how their
//! answers are combined and what is decided from the result. Each is declared apart.

use std::collections::{BTreeMap, BTreeSet};

use mantra_discrimination::request::{FitSpec, StartSpec};
use mantra_engine::derived_metrics::request::{NumericsPolicy, TrajectorySpec};
use mantra_evidence::mie_be::request::{Prespecification, SimulationTarget};
use mantra_model::metric_contract::MetricSpec;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MODEL_AVERAGING_REQUEST_SCHEMA: &str = "mantra.model-averaging-request/v1alpha1";

/// A file the request names, relative to the request's own directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileRef {
    pub path: String,
    /// The SHA-256 of the file, or of a run bundle's `manifest.json`. A file with another digest
    /// is refused. A request that declares its prespecification must give every one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelAveragingRequest {
    pub schema_version: String,
    /// The complete candidate set, at least two. Nothing is added to it or dropped from it.
    pub candidates: Vec<CandidateSpec>,
    #[serde(default)]
    pub duplicates: DuplicatePolicy,
    pub weights: WeightSpec,
    pub target: TargetSpec,
    #[serde(default)]
    pub combination: Combination,
    /// What of each fit's own uncertainty the result carries. `bootstrap_selection` refits every
    /// model instead and refuses a value other than `none`.
    #[serde(default)]
    pub parameter_uncertainty: ParameterUncertainty,
    /// The probability the reported intervals cover, in (0, 1).
    #[serde(default = "default_level")]
    pub interval_level: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionSpec>,
    #[serde(default)]
    pub failures: FailurePolicy,
    /// Keys the virtual subjects and the bootstrap samples.
    pub seed: u64,
    /// Caller-declared provenance, recorded and never verified.
    pub prespecification: Prespecification,
}

fn default_level() -> f64 {
    0.9
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateSpec {
    pub id: String,
    /// The model package the fit was run on.
    pub model: FileRef,
    /// Its fit: a fit result or a run bundle. Optional under `bootstrap_selection`, where a refit
    /// then starts from the package's values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FileRef>,
    /// The data the model was fitted to, where they are not the command's events. Only `fixed`
    /// weights take one: a criterion compares likelihoods of the same records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events: Option<FileRef>,
    /// How `bootstrap_selection` refits it.
    #[serde(default)]
    pub refit: FitSpec,
}

/// What two candidates of the same structure are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DuplicatePolicy {
    /// The request is refused, naming them.
    #[default]
    Refuse,
    /// Each keeps its own weight, which doubles the structure's.
    SeparateUnits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightSpec {
    /// Declared weights, one per candidate, nonnegative and summing to one. They carry no
    /// inferential meaning.
    Fixed {
        weights: BTreeMap<String, f64>,
        /// Where the weights come from.
        source: String,
        rationale: String,
    },
    /// `exp(-(AIC_m - AIC_min) / 2)`, normalized: relative support within this set of models,
    /// never a posterior model probability.
    AicRelative,
    /// Every candidate refitted to each bootstrap sample, one selected by the criterion, and the
    /// target computed from that fit. A selection frequency is not a weight of evidence.
    BootstrapSelection(BootstrapSpec),
}

impl WeightSpec {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Fixed { .. } => "fixed",
            Self::AicRelative => "aic_relative",
            Self::BootstrapSelection(_) => "bootstrap_selection",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapSpec {
    /// Bootstrap samples, at least two.
    pub replicates: usize,
    #[serde(default)]
    pub unit: ResamplingUnit,
    /// Time-invariant covariates whose combinations are resampled apart, each to its own size.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strata: Vec<String>,
    pub criterion: Criterion,
    #[serde(default)]
    pub failed_fit: FailedFitPolicy,
}

/// What one bootstrap draw copies.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResamplingUnit {
    #[default]
    Subject,
    /// Every subject with one value of a time-invariant covariate, a study for example.
    Cluster { covariate: String },
}

/// The criterion of a replicate's selection; the lowest wins. Equal values go to the model with
/// fewer estimated coordinates, then to the first in the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Criterion {
    Aic,
    /// Penalized by the logarithm of the number of subjects with observations.
    BicSubjects,
}

/// What a replicate in which some candidate has no converged fit is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailedFitPolicy {
    /// A failed replicate, kept in the denominator.
    #[default]
    FailReplicate,
    /// Selected among the converged fits. The replicate's record names the others.
    SelectAmongConverged,
}

/// The one question every candidate answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)]
pub enum TargetSpec {
    /// A derived metric of the residual-free trajectory in each of several scenarios, reduced
    /// over virtual subjects.
    DerivedMetric(MetricTarget),
    /// The geometric mean ratios of a model-integrated bioequivalence analysis
    /// (`docs/mie-bioequivalence.md`), whose interval and limits decide.
    MieBioequivalence {
        /// The `mantra.mie-bioequivalence-request/v1alpha1` every candidate is analysed by.
        request: FileRef,
        /// Its counterfactual template events.
        template: FileRef,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricTarget {
    /// The endpoint every candidate must declare.
    pub endpoint: String,
    /// The unit the endpoint must have in every candidate.
    pub unit: String,
    pub trajectory: TrajectorySpec,
    pub metric: MetricSpec,
    #[serde(default)]
    pub numerics: NumericsPolicy,
    /// The events every scenario is made from; virtual subject `j` reads its subject `j` modulo
    /// their number.
    pub template: FileRef,
    /// At least one, each in increasing `value`.
    pub scenarios: Vec<ScenarioSpec>,
    pub population: SimulationTarget,
    /// Each virtual subject's metric against its own in this scenario, before the reduction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast: Option<Contrast>,
    /// The reduction over a draw's virtual subjects.
    pub statistic: SubjectStatistic,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSpec {
    pub id: String,
    /// The scenario's place on the decision's axis, a dose for example.
    pub value: f64,
    /// The amount of every dose record; zero removes them. Absent keeps the template's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose: Option<f64>,
    /// Values given to time-invariant covariates the template declares.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub covariates: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    /// The reference scenario's id.
    pub reference: String,
    pub kind: ContrastKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContrastKind {
    Difference,
    Ratio,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SubjectStatistic {
    Mean,
    /// Refused for a value that is not positive.
    GeometricMean,
    /// The type 7 quantile over the virtual subjects.
    Quantile {
        probability: f64,
    },
    /// The fraction of virtual subjects on the stated side of a threshold: target attainment.
    Fraction {
        threshold: f64,
        direction: Direction,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    AtLeast,
    AtMost,
}

impl Direction {
    pub fn holds(self, value: f64, threshold: f64) -> bool {
        match self {
            Self::AtLeast => value >= threshold,
            Self::AtMost => value <= threshold,
        }
    }
}

/// What the weights average. None of these is a quantile of averaged quantiles, an average of
/// each model's decision, or an average of parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Combination {
    /// The weighted mixture of the models' distributions of the statistic.
    #[default]
    StatisticDistribution,
    /// The weighted mixture of the models' distributions of the virtual subjects' own metric
    /// values, over parameter draws: a prediction for a new subject.
    SubjectDistribution,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ParameterUncertainty {
    /// Every model at its estimates.
    #[default]
    None,
    /// The draws of each fit's recorded uncertainty report.
    Recorded {
        /// Read a report that is not qualified; the result is then not qualified either.
        #[serde(default)]
        allow_unqualified: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionSpec {
    /// The first scenario, by `value`, that meets the threshold under the combined result. Each
    /// model's own choice is reported beside it and never averaged.
    FirstScenario {
        threshold: f64,
        direction: Direction,
        /// Absent, the combined mean is held to the threshold; otherwise the combined
        /// probability of meeting it must be at least this.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        minimum_probability: Option<f64>,
        /// The decision is indeterminate where a scenario it rests on is within this many Monte
        /// Carlo standard errors of its bound.
        #[serde(default = "default_multiplier")]
        monte_carlo_multiplier: f64,
    },
}

fn default_multiplier() -> f64 {
    2.0
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailurePolicy {
    #[serde(default)]
    pub failed_candidate: FailedCandidate,
    /// The largest fraction of a model's parameter draws, or of the bootstrap replicates, that may
    /// have no value. Above it the model has no result.
    #[serde(default)]
    pub max_failed_draw_fraction: f64,
}

impl Default for FailurePolicy {
    fn default() -> Self {
        Self {
            failed_candidate: FailedCandidate::Incomplete,
            max_failed_draw_fraction: 0.0,
        }
    }
}

/// What a candidate with weight and no result leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailedCandidate {
    /// No combined result.
    #[default]
    Incomplete,
    /// The others' weights are renormalized: a sensitivity result, never qualified, with the
    /// weight that was removed.
    ExploratorySurvivors,
}

impl ModelAveragingRequest {
    /// Every check the request carries alone.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != MODEL_AVERAGING_REQUEST_SCHEMA {
            return invalid(format!(
                "schema_version `{}` is not `{MODEL_AVERAGING_REQUEST_SCHEMA}`",
                self.schema_version
            ));
        }
        if self.candidates.len() < 2 {
            return invalid("model averaging needs at least two candidates".into());
        }
        let mut ids = BTreeSet::new();
        for candidate in &self.candidates {
            if candidate.id.trim().is_empty() || !ids.insert(candidate.id.as_str()) {
                return invalid(format!(
                    "candidate id `{}` is empty or given twice",
                    candidate.id
                ));
            }
            if candidate.refit.max_iterations == 0 {
                return invalid(format!(
                    "candidate `{}`: a refit needs at least one iteration",
                    candidate.id
                ));
            }
            if candidate
                .refit
                .starts
                .iter()
                .any(|start| matches!(start, StartSpec::FromFitOfOther { .. }))
            {
                return invalid(format!(
                    "candidate `{}`: from_fit_of_other names the other model of a pair, and a \
                     candidate set has no pair",
                    candidate.id
                ));
            }
            if candidate.refit.population_prior.is_some() {
                return Err(MantraError::Unsupported(format!(
                    "candidate `{}`: a refit under a population prior is a posterior mode, which \
                     no information criterion compares",
                    candidate.id
                )));
            }
        }
        if !(self.interval_level > 0.0 && self.interval_level < 1.0) {
            return invalid("interval_level must be in (0, 1)".into());
        }
        if !(0.0..1.0).contains(&self.failures.max_failed_draw_fraction) {
            return invalid("max_failed_draw_fraction must be in [0, 1)".into());
        }
        let bootstrap = matches!(self.weights, WeightSpec::BootstrapSelection(_));
        for candidate in &self.candidates {
            if candidate.fit.is_none() && !bootstrap {
                return invalid(format!("candidate `{}` names no fit", candidate.id));
            }
            if candidate.events.is_some() && !matches!(self.weights, WeightSpec::Fixed { .. }) {
                return invalid(format!(
                    "candidate `{}` was fitted to its own events: {} compares likelihoods of the \
                     same records only",
                    candidate.id,
                    self.weights.name()
                ));
            }
        }
        match &self.weights {
            WeightSpec::Fixed {
                weights,
                source,
                rationale,
            } => {
                if source.trim().is_empty() || rationale.trim().is_empty() {
                    return invalid("fixed weights need a source and a rationale".into());
                }
                let named: BTreeSet<&str> = weights.keys().map(String::as_str).collect();
                if named != ids {
                    return invalid(
                        "fixed weights must name every candidate once and nothing else".into(),
                    );
                }
                let total: f64 = weights.values().sum();
                if weights.values().any(|w| !(w.is_finite() && *w >= 0.0))
                    || (total - 1.0).abs() > 1e-9
                {
                    return invalid(format!(
                        "fixed weights must be nonnegative and sum to one, not {total}"
                    ));
                }
            }
            WeightSpec::AicRelative => {}
            WeightSpec::BootstrapSelection(spec) => {
                if spec.replicates < 2 {
                    return invalid("bootstrap_selection needs at least two replicates".into());
                }
                if self.parameter_uncertainty != ParameterUncertainty::None {
                    return invalid(
                        "bootstrap_selection refits every model to each sample, which is its \
                         parameter uncertainty: parameter_uncertainty must be `none`, or that \
                         uncertainty would be counted twice"
                            .into(),
                    );
                }
                if self.failures.failed_candidate != FailedCandidate::Incomplete {
                    return invalid(
                        "bootstrap_selection says what a failed fit does by `failed_fit`".into(),
                    );
                }
            }
        }
        match &self.target {
            TargetSpec::DerivedMetric(target) => target.validate()?,
            TargetSpec::MieBioequivalence { .. } => {
                if self.combination != Combination::StatisticDistribution {
                    return invalid(
                        "a bioequivalence target averages the distribution of the geometric mean \
                         ratio (statistic_distribution)"
                            .into(),
                    );
                }
                if self.decision.is_some() {
                    return invalid(
                        "a bioequivalence target is decided by its own request's limits".into(),
                    );
                }
                if !bootstrap && self.parameter_uncertainty == ParameterUncertainty::None {
                    return invalid(
                        "a bioequivalence interval needs parameter_uncertainty `recorded` or \
                         bootstrap_selection"
                            .into(),
                    );
                }
            }
        }
        if let Some(DecisionSpec::FirstScenario {
            threshold,
            minimum_probability,
            monte_carlo_multiplier,
            ..
        }) = &self.decision
        {
            if !threshold.is_finite()
                || minimum_probability.is_some_and(|p| !(p > 0.0 && p < 1.0))
                || !(monte_carlo_multiplier.is_finite() && *monte_carlo_multiplier >= 0.0)
            {
                return invalid(
                    "the decision needs a finite threshold, a probability in (0, 1) and a \
                     nonnegative multiplier"
                        .into(),
                );
            }
        }
        if self.prespecification.declared {
            if let Some(path) = self.files().iter().find(|f| f.sha256.is_none()) {
                return invalid(format!(
                    "a prespecified analysis pins every file: `{}` has no sha256",
                    path.path
                ));
            }
        }
        Ok(())
    }

    /// Every file the request names, in its order.
    pub fn files(&self) -> Vec<&FileRef> {
        let mut files = Vec::new();
        for candidate in &self.candidates {
            files.push(&candidate.model);
            files.extend(&candidate.fit);
            files.extend(&candidate.events);
        }
        match &self.target {
            TargetSpec::DerivedMetric(target) => files.push(&target.template),
            TargetSpec::MieBioequivalence { request, template } => {
                files.extend([request, template])
            }
        }
        files
    }
}

impl MetricTarget {
    fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(MantraError::Validation(message));
        let mut ids = BTreeSet::new();
        if self.scenarios.is_empty()
            || self.scenarios.iter().any(|s| !s.value.is_finite())
            || !self.scenarios.windows(2).all(|w| w[0].value < w[1].value)
        {
            return invalid("scenarios need finite values in increasing order".into());
        }
        for scenario in &self.scenarios {
            if scenario.id.trim().is_empty() || !ids.insert(scenario.id.as_str()) {
                return invalid(format!(
                    "scenario id `{}` is empty or given twice",
                    scenario.id
                ));
            }
            if scenario.dose.is_some_and(|d| !(d.is_finite() && d >= 0.0)) {
                return invalid(format!(
                    "scenario `{}`: a dose is finite and nonnegative",
                    scenario.id
                ));
            }
        }
        if let Some(contrast) = &self.contrast {
            if !ids.contains(contrast.reference.as_str()) {
                return invalid(format!(
                    "the contrast's reference `{}` is no scenario",
                    contrast.reference
                ));
            }
        }
        if self.metric.series.is_some() {
            return Err(MantraError::Unsupported(
                "the target metric reads the endpoint's trajectory, not a declared series".into(),
            ));
        }
        if matches!(self.trajectory, TrajectorySpec::ObservedOutcome { .. }) {
            return Err(MantraError::Unsupported(
                "the target metric is of the residual-free trajectory; observed_outcome draws \
                 residual error"
                    .into(),
            ));
        }
        if let SimulationTarget::Population { virtual_subjects } = self.population {
            if virtual_subjects == 0 {
                return invalid("a population target needs at least one virtual subject".into());
            }
        }
        match self.statistic {
            SubjectStatistic::Quantile { probability }
                if !(probability > 0.0 && probability < 1.0) =>
            {
                invalid("a quantile's probability is in (0, 1)".into())
            }
            SubjectStatistic::Fraction { threshold, .. } if !threshold.is_finite() => {
                invalid("a fraction's threshold must be finite".into())
            }
            _ => Ok(()),
        }
    }
}
