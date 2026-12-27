//! `mantra.model-averaging-report/v1alpha1` (issue #322): the frozen candidates with every
//! eligibility reason, each model's own answer, the combined one, and what may be said of it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::combine::Combined;
use crate::request::{Combination, ModelAveragingRequest};

pub const MODEL_AVERAGING_REPORT_SCHEMA: &str = "mantra.model-averaging-report/v1alpha1";

pub const NON_CLAIMS: &str =
    "an average over the declared candidates only: it does not say that any of them is true, a \
     weight is no posterior model probability, a selection frequency is neither, and no operating \
     characteristic or regulatory acceptance is claimed";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelAveragingReport {
    pub schema_version: String,
    pub non_claims: String,
    pub request: ModelAveragingRequest,
    pub status: ReportStatus,
    /// No candidate failed, every uncertainty report read is qualified and nothing was
    /// renormalized.
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
    /// The one data set the criterion compares, by digest.
    pub events_digest: String,
    pub outputs: Vec<OutputIdentity>,
    pub candidates: Vec<CandidateReport>,
    /// What the combined intervals carry and what they do not.
    pub interval_meaning: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combined: Option<CombinedReport>,
    /// The same answers under other weights: the highest-weighted model alone, equal weights and
    /// each model left out. None for `bootstrap_selection`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sensitivity: Vec<SensitivityReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionReport>,
    pub streams: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReportStatus {
    Complete,
    /// A candidate with weight has no result, so there is no combined one.
    Incomplete,
    /// The survivors of a failed candidate, renormalized by the request's declaration.
    ExploratorySurvivors,
}

/// One scenario of a derived-metric target, or one metric of a bioequivalence target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputIdentity {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateReport {
    pub id: String,
    pub model_hash: String,
    /// Why the candidate gives no result; empty where it does.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ineligible_because: Vec<String>,
    /// What a reader should know of a candidate that gives one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_name: Option<String>,
    /// The fit's own objective, a negative log-likelihood.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// The objective of the fitted model on the request's events, evaluated here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_on_events: Option<f64>,
    /// The coordinates the fit estimated, by name; the criterion's `k` is their number.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub estimated_coordinates: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aic: Option<f64>,
    /// The candidate's weight: declared, AIC-relative, or its selection frequency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    pub draws_requested: usize,
    pub draws_with_values: usize,
    /// The first reasons of draws without a value, at most ten.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draw_failures: Vec<String>,
    /// The model's own distribution of each output; empty without a result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<Combined>,
    /// What the declared decision rule says of this model alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CombinedReport {
    pub combination: Combination,
    /// The weights the result took, in candidate order.
    pub weights: Vec<f64>,
    /// The declared weight of failed candidates, where it was renormalized away.
    pub removed_weight: f64,
    pub outputs: Vec<Combined>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensitivityReport {
    /// `winner_only`, `equal` or `without:<candidate>`.
    pub rule: String,
    pub weights: Vec<f64>,
    pub outputs: Vec<Combined>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapReport {
    pub replicates_requested: usize,
    pub replicates_with_values: usize,
    pub units: usize,
    pub replicates: Vec<ReplicateReport>,
}

/// One bootstrap sample: every candidate's refit, the model selected and the target it gave.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplicateReport {
    pub replicate: usize,
    pub fits: Vec<RefitReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    /// The selected fit's outputs, in the report's order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<f64>,
    /// Its virtual subjects' values, for `subject_distribution`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitReport {
    pub id: String,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionReport {
    pub verdict: DecisionVerdict,
    /// The chosen scenario of a `first_scenario` decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<String>,
    pub reason: String,
    /// What the rule read of each output of the combined result.
    pub read: Vec<DecisionReading>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionVerdict {
    /// A scenario was chosen, or bioequivalence concluded.
    Met,
    /// No scenario meets the rule, or bioequivalence was not concluded.
    NotMet,
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionReading {
    pub output: String,
    /// The combined mean, the combined probability of meeting the threshold, or the end of the
    /// ratio's interval nearest its limit.
    pub value: f64,
    /// Its Monte Carlo standard error, where the draws show one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monte_carlo_error: Option<f64>,
    pub verdict: DecisionVerdict,
}
