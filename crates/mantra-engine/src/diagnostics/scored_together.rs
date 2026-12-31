//! The sections of endpoints whose records are scored together with their subject, or in sequence
//! (issue #512): each from the function that already computes it for its own command.

use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::geometric::{GeometricFailure, GeometricRecord, RecordCounts};
use crate::hidden_markov_decoding::{ChainDecoding, EndpointDecoding};

/// The hidden chains decoded at each subject's conditional mode: what `mantra decode` reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenChainDiagnostics {
    /// What the state probabilities and the forward pseudo-residuals are conditional on.
    pub conditioning: String,
    /// The seed of the draw that randomises a discrete record's pseudo-residual within its jump.
    pub seed: u64,
    pub endpoints: Vec<EndpointDecoding>,
    /// The chains several endpoints share.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chains: Vec<ChainDecoding>,
}

/// One `geometric_distance` endpoint's records against each subject's curve at its conditional
/// mode: what `mantra geometric-residuals` reports for it under the model's own geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricDistanceDiagnostics {
    pub endpoint: SemanticId,
    pub conditioning: String,
    pub time_scale: f64,
    pub response_scale: f64,
    pub interval_start: f64,
    pub interval_end: f64,
    pub dispersion: f64,
    pub counts: RecordCounts,
    pub records: Vec<GeometricRecord>,
    /// Subjects whose curve could not be resolved, and records whose law failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<GeometricFailure>,
}

/// The one-step prediction errors of a model with process noise, from its Kalman filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InnovationDiagnostics {
    pub conditioning: String,
    pub scored_records: usize,
    /// The mean and spread of the standardized innovations, 0 and 1 in expectation under the law;
    /// absent with fewer than two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standardized_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standardized_sd: Option<f64>,
    pub records: Vec<SubjectInnovation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectInnovation {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    /// Present where the model has several endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    /// `y - E[y | the subject's earlier records]`.
    pub innovation: f64,
    /// `Var[y | the subject's earlier records]`.
    pub variance: f64,
    /// `innovation / sqrt(variance)`.
    pub standardized: f64,
}

pub(super) const HIDDEN_CHAIN_CONDITIONING: &str = "each subject's random effects at its \
conditional mode and the model's parameter values: predicted, filtered and smoothed state \
probabilities by forward-backward, the Viterbi path, and forward pseudo-residuals, which condition \
on the subject's earlier records and not on the later ones";

pub(super) const GEOMETRIC_CONDITIONING: &str = "each subject's curve at its conditional mode; \
`law.probability` is the probability transform of the response at the record's fixed time, uniform \
under the law given the random effects";

pub(super) const INNOVATION_CONDITIONING: &str =
    "each record given the subject's earlier records, \
with the random effects at the conditional mode: standardized innovations are independent standard \
normal under the law given those effects";
