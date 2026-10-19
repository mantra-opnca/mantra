//! The copyable step directory: the small subtree an external project manager (improve,
//! Pirana, a plain `cp -r`) duplicates to start a new piece of work from a recorded one.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const STEP_SCHEMA: &str = "mantra.step/v1alpha1";
pub const STEP_RECEIPT_SCHEMA: &str = "mantra.step-receipt/v1alpha1";

/// How a step finds its project store. A locator, never identity: an author's absolute path
/// is not baked into anything scientific, and a directory is never bound to a store by its
/// name alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Resolver {
    /// A path relative to the step's `source/` directory (`../../..` for the standard layout).
    Relative { path: String },
    /// An environment variable holding the project root.
    Env { var: String },
    /// A named entry in the user's resolver configuration (staged or remote execution).
    Configured { name: String },
}

/// The identity of the project a step belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepProject {
    pub project_id: String,
    pub name: String,
}

/// The manager's own identifiers, kept namespaced beside MANTRA's. In a step's origin they are
/// the ids of the step the inputs were last recorded from: a plain copy keeps its source's ids,
/// so a copy's own ids are the ones its submission is given (`submit --manager ...`), which the
/// receipt and the attempt keep.
pub type ExternalStep = mantra_jobs::ExternalIds;

/// The last recorded source this step's inputs were refreshed from. Pinned ids, so a copy made
/// later starts from the intended revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepOrigin {
    pub revision_id: String,
    pub view_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<ExternalStep>,
}

/// The editable files beside `step.json`, by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepInputs {
    pub model: String,
    pub analysis: String,
    pub runtime_policy: String,
}

/// `source/step.json`. By contract it holds no attempt id, submission token, result or
/// completion marker: a copy of the source directory is a new piece of work, not a record of
/// the old one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra step descriptor")]
pub struct StepDescriptor {
    /// Always `mantra.step/v1alpha1`.
    pub schema_version: String,
    pub project: StepProject,
    pub resolver: Resolver,
    pub origin: StepOrigin,
    pub inputs: StepInputs,
}

impl StepDescriptor {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != STEP_SCHEMA {
            return Err(format!("step schema `{}`", self.schema_version));
        }
        crate::identity::IdKind::Revision.validate(&self.origin.revision_id)?;
        crate::identity::IdKind::View.validate(&self.origin.view_id)?;
        for (name, file) in [
            ("model", &self.inputs.model),
            ("analysis", &self.inputs.analysis),
            ("runtime_policy", &self.inputs.runtime_policy),
        ] {
            if !is_plain_file_name(file) {
                return Err(format!(
                    "step input {name} `{file}` must be a file name beside step.json"
                ));
            }
        }
        Ok(())
    }
}

/// What a submission found the step's inputs to be.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StepInputDisposition {
    /// The model bytes equal the origin revision's: that revision was reused.
    ReusedOrigin,
    /// The model bytes differ: a new revision `transformed_from` the origin with `capture:
    /// unknown` was recorded.
    NewRevision,
}

/// `output/receipt-<attempt>.json`: written per submission, outside the copy boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra step receipt")]
pub struct StepReceipt {
    /// Always `mantra.step-receipt/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    pub attempt_id: String,
    pub analysis_id: String,
    pub revision_id: String,
    pub disposition: StepInputDisposition,
    /// RFC 3339 UTC.
    pub submitted_at: String,
    /// The job directory the attempt ran in.
    pub job_dir: String,
    /// The ids the submitting manager gave this submission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<ExternalStep>,
}

/// A name that is one file beside its descriptor on every platform: no separator of either
/// kind, no drive or stream colon, no parent reference.
pub(crate) fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['/', '\\', ':']) && !name.contains("..")
}
