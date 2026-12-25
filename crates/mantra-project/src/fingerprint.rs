//! The analysis fingerprint: a versioned hash of the fully resolved execution inputs. Distinct
//! from an attempt id (an occurrence) and from an output digest. Thread and lane counts, and
//! every presentation flag, are left out, because they never change a result.

use crate::identity::{canonical_sha256, Digest};
use crate::manifests::RequestRef;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FINGERPRINT_PREFIX: &str = "afp1";

/// Runtime-policy fields that are runtime, not analysis: left out of the fingerprint.
pub const RUNTIME_ONLY_POLICY_FIELDS: &[&str] = &["num_threads", "lanes"];

/// Argument ids that are runtime, not analysis (`--threads`, `--lanes`, `--device`): left out of the
/// fingerprint and of the analysis's recorded arguments, as their policy fields are.
pub const RUNTIME_ONLY_ARGUMENTS: &[&str] = &["threads", "lanes", "device"];

/// Argument ids that are presentation: left out of the fingerprint.
pub const PRESENTATION_ARGUMENTS: &[&str] = &[
    "progress",
    "verbosity",
    "quiet",
    "verbose",
    "progress_interval",
    "progress_format",
    "progress_destination",
    "progress_file",
    "color",
    "solver_telemetry",
];

/// What the fingerprint is taken over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedAnalysis {
    pub command: String,
    pub model_digest: Digest,
    pub model_semantic_hash: String,
    pub view_id: String,
    pub effective_events_digest: Digest,
    #[serde(default)]
    pub requests: BTreeMap<String, RequestRef>,
    /// The runtime policy document with `RUNTIME_ONLY_POLICY_FIELDS` removed.
    pub runtime_policy: serde_json::Value,
    /// Resolved arguments with `PRESENTATION_ARGUMENTS` removed.
    #[serde(default)]
    pub arguments: BTreeMap<String, serde_json::Value>,
    pub engine_version: String,
    /// The schema versions of the model package and events consumed.
    #[serde(default)]
    pub schema_versions: BTreeMap<String, String>,
}

impl ResolvedAnalysis {
    /// Applies the exclusions, so a caller may hand in the raw policy and arguments.
    pub fn normalized(mut self) -> Self {
        if let Some(object) = self.runtime_policy.as_object_mut() {
            for field in RUNTIME_ONLY_POLICY_FIELDS {
                object.remove(*field);
            }
        }
        for argument in PRESENTATION_ARGUMENTS.iter().chain(RUNTIME_ONLY_ARGUMENTS) {
            self.arguments.remove(*argument);
        }
        self
    }
}

/// `afp1:<sha256 of the canonical JSON of the normalized analysis>`.
pub fn analysis_fingerprint(analysis: &ResolvedAnalysis) -> Result<String, String> {
    let normalized = analysis.clone().normalized();
    Ok(format!(
        "{FINGERPRINT_PREFIX}:{}",
        canonical_sha256(&normalized)?
    ))
}
