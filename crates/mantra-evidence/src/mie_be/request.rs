//! `mantra.mie-bioequivalence-request/v1alpha1` (issue #237): everything the MIE analysis of one
//! study needs beside its model, data, fit and uncertainty, each role and policy declared, nothing
//! inferred from a name or defaulted where it changes the estimand.

use mantra_engine::derived_metrics::request::{NumericsPolicy, TrajectorySpec};
use mantra_model::metric_contract::{MetricKind, MetricSpec};
use mantra_types::quantile::QuantileType;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MIE_BE_REQUEST_SCHEMA: &str = "mantra.mie-bioequivalence-request/v1alpha1";

/// The MIE bioequivalence request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MieBeRequest {
    pub schema_version: String,
    pub design: CrossoverDesign,
    pub effects: EffectRoles,
    /// The endpoint every metric reads.
    pub endpoint: String,
    /// The PK metrics, each a complete derived-metric definition of the model trajectory.
    pub metrics: Vec<MieMetric>,
    pub target: SimulationTarget,
    /// How between-occasion (and period-level) effects are paired between a virtual subject's
    /// test and reference counterfactuals. Required for a population target on a plan that has
    /// occasion-level effects; never defaulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iov_pairing: Option<IovPairing>,
    pub interval: IntervalPolicy,
    pub limits: EquivalenceLimits,
    pub combination: MetricCombination,
    pub monte_carlo: MonteCarloPolicy,
    pub failures: FailurePolicy,
    /// The trajectory quadrature of every metric.
    #[serde(default)]
    pub numerics: NumericsPolicy,
    /// The seed of the virtual subjects' latent draws.
    pub seed: u64,
    /// Caller-declared provenance that the model, effects, metrics, limits and rule were fixed
    /// before the BE result was seen. Recorded, never verified.
    pub prespecification: Prespecification,
    /// Accept an unqualified uncertainty report. Recorded in the report.
    #[serde(default)]
    pub allow_unqualified_uncertainty: bool,
    /// Report every virtual subject's paired metric values (they are otherwise reproducible from
    /// the stream keys the report names).
    #[serde(default)]
    pub report_subject_metrics: bool,
}

/// The study design. Only the two-treatment, two-period, two-sequence crossover is defined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CrossoverDesign {
    pub kind: DesignKind,
    pub formulation: FormulationRole,
    pub period: PeriodRole,
    pub sequence: SequenceRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DesignKind {
    /// Two treatments, two periods, two sequences, one dose per period.
    TwoByTwoCrossover,
}

/// The formulation covariate: a numeric event series the model reads, one value per period.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormulationRole {
    pub covariate: String,
    pub test: f64,
    pub reference: f64,
}

/// The period covariate: a numeric event series, its level in each period in time order, and the
/// level the BE counterfactuals hold it at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PeriodRole {
    pub covariate: String,
    pub levels: [f64; 2],
    pub reference: f64,
}

/// The sequence covariate: a time-invariant numeric covariate, each level with its order of
/// formulations, and the level the counterfactuals hold it at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SequenceRole {
    pub covariate: String,
    pub levels: Vec<SequenceLevel>,
    pub reference: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SequenceLevel {
    pub value: f64,
    /// The formulation of the first and second period.
    pub order: [Formulation; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Formulation {
    Test,
    Reference,
}

impl Formulation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Test => "test",
            Self::Reference => "reference",
        }
    }
}

/// The model parameters of the treatment, period and sequence effects, and the individual
/// parameters they may reach: the absorption parameters (relative bioavailability, absorption
/// rate, ...). Static validation refuses an effect or a role covariate that reaches any other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectRoles {
    pub treatment: Vec<String>,
    pub period: Vec<String>,
    pub sequence: Vec<String>,
    pub absorption_parameters: Vec<String>,
}

/// One PK metric: a complete derived-metric definition on the continuous residual-free model
/// trajectory of the endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MieMetric {
    /// Whether the overall BE decision requires it.
    pub primary: bool,
    /// Must be `continuous_prediction`: a model metric, never an observed-sample one.
    pub trajectory: TrajectorySpec,
    /// `maximum`, `integral` or `integral_to_infinity`; its `id` is the metric's name.
    pub metric: MetricSpec,
}

/// Which population the GMR is of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SimulationTarget {
    /// One virtual subject with every random effect at zero: the typical-subject ratio, never a
    /// population GMR.
    Typical,
    /// `virtual_subjects` virtual subjects per parameter draw, their effects drawn from the
    /// draw's own covariance tiers.
    Population { virtual_subjects: usize },
}

/// How occasion-level (and period-level) effects enter the paired counterfactuals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IovPairing {
    /// Every occasion- and period-level effect at zero; between-subject effects only.
    Zero,
    /// One draw per virtual subject and occasion group, the same under test and reference.
    Shared,
    /// Independent draws under test and reference.
    Independent,
}

impl IovPairing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Shared => "shared",
            Self::Independent => "independent",
        }
    }
}

/// The empirical interval of the GMR across draws.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntervalPolicy {
    /// `1 - 2 alpha`, normally 0.90.
    pub confidence_level: f64,
    /// The Hyndman-Fan quantile definition of the interval's endpoints.
    pub quantile_type: QuantileType,
}

/// The equivalence limits on the ratio scale.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquivalenceLimits {
    pub lower: f64,
    pub upper: f64,
    pub boundary: BoundaryRule,
}

/// Whether an interval endpoint equal to a limit lies inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryRule {
    /// `L < lower` and `upper < U`.
    Exclusive,
    /// `L <= lower` and `upper <= U`.
    Inclusive,
}

/// How the metrics' decisions make the overall one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricCombination {
    /// Every primary metric passes.
    AllPrimary,
}

/// The Monte Carlo resolution of the interval endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloPolicy {
    pub resolution: MonteCarloResolution,
    /// The level of each endpoint's distribution-free order-statistic interval.
    pub level: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MonteCarloResolution {
    /// A metric whose endpoint's Monte Carlo interval contains a limit is indeterminate.
    Required,
    /// The Monte Carlo intervals are reported and decide nothing.
    ReportOnly,
}

/// What failures leave a decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailurePolicy {
    /// A metric with more failed parameter draws than this fraction of the requested ones is
    /// indeterminate. A failed draw is never replaced.
    pub max_failed_draw_fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Prespecification {
    /// The caller declares the analysis was fixed before the result was seen.
    pub declared: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement: Option<String>,
}

impl MieBeRequest {
    /// The checks the request carries alone, every refusal by name.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != MIE_BE_REQUEST_SCHEMA {
            return invalid(format!(
                "MIE request schema_version `{}` is not `{MIE_BE_REQUEST_SCHEMA}`",
                self.schema_version
            ));
        }
        let design = &self.design;
        if design.formulation.test == design.formulation.reference {
            return invalid("the test and reference formulation levels are equal".into());
        }
        if design.period.levels[0] == design.period.levels[1] {
            return invalid("the two period levels are equal".into());
        }
        if !design.period.levels.contains(&design.period.reference) {
            return invalid("the reference period is not one of the period levels".into());
        }
        if design.sequence.levels.len() != 2 {
            return invalid(format!(
                "a 2x2 crossover has two sequences, not {}",
                design.sequence.levels.len()
            ));
        }
        let [first, second] = [&design.sequence.levels[0], &design.sequence.levels[1]];
        if first.value == second.value {
            return invalid("the two sequence levels are equal".into());
        }
        for level in &design.sequence.levels {
            if level.order[0] == level.order[1] {
                return invalid(format!(
                    "sequence {} gives the same formulation in both periods",
                    level.value
                ));
            }
        }
        if first.order == second.order {
            return invalid("the two sequences give the same order of formulations".into());
        }
        if !design
            .sequence
            .levels
            .iter()
            .any(|level| level.value == design.sequence.reference)
        {
            return invalid("the reference sequence is not one of the sequence levels".into());
        }
        let roles = [
            &design.formulation.covariate,
            &design.period.covariate,
            &design.sequence.covariate,
        ];
        if roles[0] == roles[1] || roles[0] == roles[2] || roles[1] == roles[2] {
            return invalid("the formulation, period and sequence covariates must differ".into());
        }
        if self.effects.treatment.is_empty() {
            return invalid("the request names no treatment effect".into());
        }
        if self.effects.absorption_parameters.is_empty() {
            return invalid("the request names no absorption parameter".into());
        }
        if self.metrics.is_empty() || !self.metrics.iter().any(|metric| metric.primary) {
            return invalid("the request names no primary metric".into());
        }
        let mut names = std::collections::BTreeSet::new();
        for metric in &self.metrics {
            if !names.insert(metric.metric.id.clone()) {
                return invalid(format!("metric `{}` is named twice", metric.metric.id));
            }
            if metric.metric.series.is_some() {
                return invalid(format!(
                    "metric `{}` reads a declared series; an MIE metric reads the endpoint \
                     trajectory",
                    metric.metric.id
                ));
            }
            if !matches!(
                metric.trajectory,
                TrajectorySpec::ContinuousPrediction { .. }
            ) {
                return Err(MantraError::Unsupported(format!(
                    "metric `{}`: an MIE metric is of the continuous residual-free model \
                     trajectory; a sampled or observed schedule's metric is an observed-sample \
                     estimand, not this one",
                    metric.metric.id
                )));
            }
            if !matches!(
                metric.metric.kind,
                MetricKind::Maximum | MetricKind::Integral | MetricKind::IntegralToInfinity
            ) {
                return Err(MantraError::Unsupported(format!(
                    "metric `{}`: v1 defines model Cmax (`maximum`), AUC over a window \
                     (`integral`) and the certified AUC to infinity (`integral_to_infinity`)",
                    metric.metric.id
                )));
            }
        }
        if let SimulationTarget::Population { virtual_subjects } = self.target {
            if virtual_subjects == 0 {
                return invalid("a population target needs at least one virtual subject".into());
            }
        }
        let level = self.interval.confidence_level;
        if !(level > 0.0 && level < 1.0) {
            return invalid(format!("confidence level {level} is not in (0, 1)"));
        }
        let limits = self.limits;
        if !(limits.lower > 0.0 && limits.lower < 1.0 && limits.upper > 1.0)
            || !limits.upper.is_finite()
        {
            return invalid(format!(
                "equivalence limits {}..{} must satisfy 0 < lower < 1 < upper",
                limits.lower, limits.upper
            ));
        }
        if !(self.monte_carlo.level > 0.0 && self.monte_carlo.level < 1.0) {
            return invalid("the Monte Carlo level is not in (0, 1)".into());
        }
        let maximum = self.failures.max_failed_draw_fraction;
        if !(0.0..=1.0).contains(&maximum) {
            return invalid("max_failed_draw_fraction is not in [0, 1]".into());
        }
        Ok(())
    }

    /// The sequence level of `value`.
    pub fn sequence(&self, value: f64) -> Option<&SequenceLevel> {
        self.design
            .sequence
            .levels
            .iter()
            .find(|level| level.value == value)
    }

    /// The formulation covariate's level of `formulation`.
    pub fn formulation_level(&self, formulation: Formulation) -> f64 {
        match formulation {
            Formulation::Test => self.design.formulation.test,
            Formulation::Reference => self.design.formulation.reference,
        }
    }
}
