//! The request preview (issue #189): what `mantra job submit --dry-run` prints instead of
//! creating a job directory. It is the command as it would be submitted, resolved as far as
//! the command resolves it before it starts its work: every setting marked as given or left at
//! its default, the inputs by digest, the runtime policy, where the result would go, and what
//! the command would refuse. A preview is a report; nothing reads one back.

use crate::record::JobResult;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const REQUEST_PREVIEW_SCHEMA: &str = "mantra.request-preview/v1alpha1";

/// Whether the request would be accepted as it stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreviewStatus {
    /// Nothing checked refuses it.
    Ready,
    /// The command refuses it; `refusals` says why. No job would be created.
    Refused,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra request preview")]
pub struct RequestPreview {
    /// Always `mantra.request-preview/v1alpha1`.
    pub schema_version: String,
    /// The subcommand.
    pub command: String,
    /// The argument vector the job's `request.json` would hold, paths made absolute.
    pub argv: Vec<String>,
    pub cwd: String,
    pub status: PreviewStatus,
    /// What the command refuses, in its own words. The command stops at its first refusal, so
    /// this is the first one it reaches, never a promise that there is no other.
    pub refusals: Vec<String>,
    /// How far the request was checked: a fit is resolved up to its first evaluation; another
    /// command's arguments, inputs and destination only.
    pub checked: String,
    pub inputs: Vec<PreviewInput>,
    /// Every option of the command with its value and whether that value is the default.
    pub settings: Vec<PreviewSetting>,
    /// The runtime policy the command would run under, where it has one. Not part of the model
    /// or of the analysis request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_policy: Option<serde_json::Value>,
    /// The fit as it resolved, for a `fit` that nothing refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitPreview>,
    pub result: JobResult,
    /// Whether something is already at the result path.
    pub result_exists: bool,
    /// What the job leaves at the result path.
    pub expected_artifact: String,
    /// The jobs root a job directory would be created under.
    pub jobs_root: String,
    /// What the command said while it resolved (compilation notices, warnings).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
}

/// One input file of the request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreviewInput {
    /// The argument that names it (`model`, `events`, `--held-request`, ...).
    pub role: String,
    pub path: String,
    /// The file's SHA-256; absent where it does not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// A model package's semantic hash, or a canonical event document's fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<String>,
    /// What the file is, where the preview read it (a model's id, the events' subject and
    /// record counts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// One option of the command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreviewSetting {
    /// `--flag`, or `<NAME>` for a positional argument.
    pub flag: String,
    /// The value or values; empty for an option that is not set and has no default.
    pub value: Vec<String>,
    /// True where the value was not given on the command line.
    pub default: bool,
}

/// A fit as the command resolved it, before its first evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitPreview {
    /// The plan's latent structure, which picks the fitter.
    pub latent_structure: String,
    /// The objective by the name the result will report (`LaplaceContinuous`,
    /// `AdaptiveGaussHermiteContinuous`, `map(...)` under a population prior, ...).
    pub objective: String,
    pub optimizer: String,
    pub max_iterations: u64,
    /// The held-parameter request, where one is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<serde_json::Value>,
    /// The population prior, where one is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<serde_json::Value>,
    /// What the uncertainty step after the fit would do.
    pub uncertainty: String,
    /// The fit configuration as the bundle would record it.
    pub configuration: serde_json::Value,
    /// The structured-fit settings, read only by an occasion- or group-level plan's fitter.
    pub latent_settings: serde_json::Value,
}
