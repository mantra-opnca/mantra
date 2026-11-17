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
    /// The constant interval-exposure levels `e` of the histories `(e, ..., e)`.
    pub levels: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InterventionKind {
    /// The same exposure level in every interval, set in advance (a static intervention).
    ConstantStatic,
}

/// A directed risk difference between two declared intervention levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    pub from: f64,
    pub to: f64,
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
    /// The discrete-time event hazard among subjects still at risk.
    pub hazard: NuisanceModel,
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
    /// Its value in interval `k >= 2` given the history; interval 1 is the observed value.
    pub transition: NuisanceModel,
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
}

impl NuisanceFamily {
    /// The family's own parameters (a normal error's scales and exponent), in canonical order.
    pub fn error_parameters(&self) -> Vec<String> {
        match self {
            Self::BernoulliLogit => Vec::new(),
            Self::Normal { error } => error.parameter_ids().into_iter().map(|id| id.0).collect(),
        }
    }

    /// The error's scale parameters, which must use the `log_positive` chart.
    fn scale_parameters(&self) -> Vec<String> {
        match self {
            Self::BernoulliLogit => Vec::new(),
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
pub enum CensoringDeclaration {
    /// No subject's follow-up ends before the horizon without an event; any such subject is refused.
    NoneExpected,
    /// Follow-up that ends before the horizon is administrative and non-informative given the
    /// modelled history: censored intervals leave the risk set and contribute no rows.
    AdministrativeNonInformative { note: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "treatment", rename_all = "snake_case", deny_unknown_fields)]
pub enum CompetingEventsDeclaration {
    /// No competing event is defined; follow-up ends only by the event or administratively.
    NoneDefined,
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
        let levels = &estimand.interventions.levels;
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
        for contrast in &estimand.contrasts {
            for level in [contrast.from, contrast.to] {
                if !levels.contains(&level) {
                    return Err(refuse(format!(
                        "contrast level {level} is not a declared intervention level"
                    )));
                }
            }
            if contrast.from == contrast.to {
                return Err(refuse("a contrast compares a level with itself"));
            }
        }
        let factorization = &self.factorization;
        if factorization.markov_order != 1 {
            return Err(refuse(format!(
                "markov_order {} is not supported: v1alpha1 conditions on the current and previous \
interval only (markov_order 1)",
                factorization.markov_order
            )));
        }
        if factorization.mediators.is_empty() {
            return Err(refuse(
                "no mediator is declared; with no time-varying confounder the g-formula is direct \
standardization, which this command does not run",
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
        for mediator in &factorization.mediators {
            if mediator.series == estimand.outcome.series {
                return Err(refuse(format!(
                    "mediator '{}' reads the outcome series '{}'",
                    mediator.id, mediator.series
                )));
            }
            validate_model(
                &format!("transition of mediator '{}'", mediator.id),
                &mediator.transition,
            )?;
            if matches!(mediator.transition.family, NuisanceFamily::BernoulliLogit) {
                return Err(refuse(format!(
                    "mediator '{}' is numeric: its transition family must be normal",
                    mediator.id
                )));
            }
        }
        if !matches!(factorization.hazard.family, NuisanceFamily::BernoulliLogit) {
            return Err(refuse(
                "the discrete-time hazard's family must be bernoulli_logit",
            ));
        }
        validate_model("hazard", &factorization.hazard)?;
        if factorization.hazard.simulation_floor.is_some() {
            return Err(refuse(
                "the hazard is never simulated; it declares no simulation floor",
            ));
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

    #[test]
    fn the_fixture_request_is_valid_and_its_digest_is_stable() {
        let r = request();
        r.validate().unwrap();
        assert_eq!(r.digest().unwrap(), r.clone().digest().unwrap());
        assert!(r.features().contains("B_lag1"));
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
            |r| r.estimand.contrasts[0].to = 7.0,
            "not a declared intervention level",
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
            |r| r.factorization.hazard.simulation_floor = Some(0.0),
            "never simulated",
        );
        refused(
            |r| {
                r.factorization.hazard.family =
                    r.factorization.mediators[0].transition.family.clone()
            },
            "bernoulli_logit",
        );
        refused(
            |r| r.factorization.mediators[0].transition.parameters[2].chart = ParameterChart::Real,
            "log_positive",
        );
        refused(
            |r| {
                r.factorization.mediators[0].transition.parameters.pop();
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
                r.factorization.hazard.source = NuisanceSource::Supplied {
                    values: BTreeMap::from([("A0".into(), 0.0)]),
                }
            },
            "omit parameter",
        );
    }
}
