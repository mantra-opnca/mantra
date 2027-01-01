//! The project's manifests. Every one is a small JSON document with a `schema_version`; the
//! content-addressed ones (`ModelRevision`, `DataArtifact`, `DataView`, `Analysis`) compute
//! their id from their content with the id field left out, and the occurrence ones (`Attempt`)
//! carry the job id they ran as.

use crate::identity::{content_id, Digest, IdKind};
use crate::provenance::{Capture, Derivation};
use mantra_interop::bundle::{BundleEnvironment, RunBundleStatus};
use mantra_jobs::{ExitOutcome, JobState};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PROJECT_SCHEMA: &str = "mantra.project/v1alpha1";
pub const PROJECT_REFS_SCHEMA: &str = "mantra.project-refs/v1alpha1";
pub const MODEL_REVISION_SCHEMA: &str = "mantra.model-revision/v1alpha1";
pub const DATA_ARTIFACT_SCHEMA: &str = "mantra.data-artifact/v1alpha1";
pub const DATA_VIEW_SCHEMA: &str = "mantra.data-view/v1alpha1";
pub const ANALYSIS_SCHEMA: &str = "mantra.analysis/v1alpha1";
pub const ATTEMPT_SCHEMA: &str = "mantra.attempt/v1alpha1";

/// `project.json`: written once at `init`, never changed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra project")]
pub struct Project {
    /// Always `mantra.project/v1alpha1`.
    pub schema_version: String,
    /// An occurrence id for the project itself: `proj-<yyyymmdd>-<hhmmss>-<4 hex>`, in the job
    /// id's form.
    pub project_id: String,
    pub name: String,
    /// RFC 3339 UTC.
    pub created_at: String,
    pub layout_version: u32,
    pub store: StoreDeclaration,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StoreDeclaration {
    /// Objects and manifests under the project directory.
    Local,
}

/// What a name points at.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefTarget {
    pub kind: RefKind,
    pub id: String,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RefKind {
    Revision,
    Data,
    View,
    Analysis,
    Attempt,
    Run,
    Comparison,
    Decision,
    Correction,
    Theme,
    Plotset,
    Figure,
    TuningInventory,
    TuningReport,
}

/// `refs.json`: the mutable names. Replaced whole, with a compare-and-swap on `generation`.
/// A name is organization: it is in no hash, and a historical record pins ids, never names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra project refs")]
pub struct ProjectRefs {
    /// Always `mantra.project-refs/v1alpha1`.
    pub schema_version: String,
    /// Incremented on every replacement; a writer that read `n` may only write `n + 1`.
    pub generation: u64,
    pub refs: BTreeMap<String, RefTarget>,
}

/// The model a revision materializes: the complete package, by digest and by the two scientific
/// hashes `mantra-model` defines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub digest: Digest,
    pub model_id: String,
    pub semantic_hash: String,
    pub package_hash: String,
    /// The package's `schema_version`.
    pub schema_version: String,
}

/// Who recorded a manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Agent {
    /// `mantra`, `mantra-ui`, `mantra-r`, an adapter.
    pub frontend: String,
    /// The recording user's name, read from the `USER` environment variable; absent where that is
    /// unset or empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// `manifests/revisions/<id>.json`: a complete, validated model package plus the derivation that
/// produced it. It opens without its ancestors: the digest is the whole model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra model revision")]
pub struct ModelRevision {
    /// Always `mantra.model-revision/v1alpha1`.
    pub schema_version: String,
    /// `rev:<64 hex>`, the content id of this manifest without this field.
    pub revision_id: String,
    pub model: ModelEntry,
    pub derivation: Derivation,
    pub capture: Capture,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
    /// A free note. Organizational labels are refs, not here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The build of a `.mantra` document that gave this model here (issue #503).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub built: Option<crate::built::BuildOrigin>,
}

impl ModelRevision {
    /// The store objects it names beside the model itself.
    pub fn objects(&self) -> Vec<&Digest> {
        let built = self.built.iter().flat_map(|built| built.objects());
        self.derivation.objects().into_iter().chain(built).collect()
    }

    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::Revision, self)
    }

    /// Sets `revision_id` from the content.
    pub fn with_id(mut self) -> Result<Self, String> {
        self.revision_id = self.computed_id()?;
        Ok(self)
    }

    /// The id is the content's, the digest is well formed, and the derivation does not name
    /// this revision.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MODEL_REVISION_SCHEMA {
            return Err(format!("revision schema `{}`", self.schema_version));
        }
        IdKind::Revision.validate(&self.revision_id)?;
        let computed = self.computed_id()?;
        if computed != self.revision_id {
            return Err(format!(
                "revision id {} is not its content's id {computed}",
                self.revision_id
            ));
        }
        self.model.digest.validate()?;
        if self
            .derivation
            .sources()
            .contains(&self.revision_id.as_str())
        {
            return Err(format!(
                "revision {} is derived from itself",
                self.revision_id
            ));
        }
        if let Derivation::ComposedFrom { sources, .. } = &self.derivation {
            if sources.is_empty() {
                return Err("a composition names at least one source".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DataKind {
    /// Source bytes as supplied (a CSV).
    SourceCsv,
    /// A `mantra.data-binding/v1alpha2` profile.
    BindingProfile,
    /// A `mantra.data-binding-report/v1alpha2`.
    BindingReport,
    /// A canonical event document.
    CanonicalEvents,
    /// The request a virtual population's events were generated from (issue #470).
    VirtualPopulationRequest,
    /// The report `mantra generate-events` wrote with them.
    VirtualPopulationReport,
}

/// What a canonical event payload holds, read once at registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventsSummary {
    pub schema_version: String,
    pub record_count: u64,
    pub subject_count: u64,
    /// `mantra_data::semantic_fingerprint` of the document.
    pub semantic_fingerprint: String,
}

/// How a canonical payload was derived from its source, when it was bound here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataDerivation {
    pub source: String,
    pub binding: String,
    pub report: String,
}

/// The declared request a canonical payload was generated from, and its report (issue #470).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataGeneration {
    pub request: String,
    pub report: String,
}

/// `manifests/data/<id>.json`: one immutable payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra data artifact")]
pub struct DataArtifact {
    /// Always `mantra.data-artifact/v1alpha1`.
    pub schema_version: String,
    /// `data:<64 hex>`.
    pub data_id: String,
    pub kind: DataKind,
    pub payload: Digest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events: Option<EventsSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_from: Option<DataDerivation>,
    /// For the events of a virtual population: what they were generated from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_from: Option<DataGeneration>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl DataArtifact {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::Data, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.data_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != DATA_ARTIFACT_SCHEMA {
            return Err(format!("data artifact schema `{}`", self.schema_version));
        }
        IdKind::Data.validate(&self.data_id)?;
        if self.computed_id()? != self.data_id {
            return Err(format!("data id {} is not its content's id", self.data_id));
        }
        self.payload.validate()?;
        if self.kind == DataKind::CanonicalEvents && self.events.is_none() {
            return Err("a canonical events artifact carries its events summary".into());
        }
        if self.kind != DataKind::CanonicalEvents && self.events.is_some() {
            return Err("only a canonical events artifact carries an events summary".into());
        }
        if self.generated_from.is_some()
            && (self.kind != DataKind::CanonicalEvents || self.derived_from.is_some())
        {
            return Err("only a canonical events artifact that was not bound is generated".into());
        }
        Ok(())
    }
}

/// How a view selects from its source: the whole document, or declared operations applied in
/// order (`crate::views::resolve` is the one resolution rule). A filtered view's dataset is
/// derived from its source on demand, never stored; its digest is pinned in `effective`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Selection {
    Whole,
    Select { operations: Vec<SelectionOperation> },
}

/// One operation of a selection. Each must change the dataset; none drops a record silently.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SelectionOperation {
    /// Restricts the analysis population to these subjects, in source order.
    KeepSubjects { subjects: Vec<String> },
    /// Removes these subjects from the analysis population, with the reason.
    DropSubjects {
        subjects: Vec<String>,
        reason: String,
    },
    /// Marks observed records excluded (`excluded_observation`, value kept, reason given); the
    /// record count is unchanged and no other record state may be excluded.
    ExcludeRecords { records: Vec<RecordExclusion> },
    /// A subject-level resample with explicit multiplicity: each draw copies a source subject's
    /// records under a synthetic id, in draw order. `seed` records how the draws were made; the
    /// resolution reads only the draws.
    Resample { seed: u64, draws: Vec<ResampleDraw> },
}

/// A record named by its subject and source row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordExclusion {
    pub subject: String,
    pub source_row: u64,
    pub reason: String,
}

/// One draw of a resample: the source subject and the synthetic id its copy takes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResampleDraw {
    pub source_subject: String,
    pub subject: String,
}

/// The dataset a view resolves to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectiveData {
    pub digest: Digest,
    pub record_count: u64,
    pub subject_count: u64,
}

/// `manifests/views/<id>.json`: a source artifact plus a selection, resolved to an exact
/// effective dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra data view")]
pub struct DataView {
    /// Always `mantra.data-view/v1alpha1`.
    pub schema_version: String,
    /// `view:<64 hex>`.
    pub view_id: String,
    /// A `data_id` of kind `canonical_events`.
    pub source: String,
    pub selection: Selection,
    pub effective: EffectiveData,
}

impl DataView {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::View, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.view_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != DATA_VIEW_SCHEMA {
            return Err(format!("data view schema `{}`", self.schema_version));
        }
        IdKind::View.validate(&self.view_id)?;
        if self.computed_id()? != self.view_id {
            return Err(format!("view id {} is not its content's id", self.view_id));
        }
        IdKind::Data.validate(&self.source)?;
        self.effective.digest.validate()
    }
}

/// A request document an analysis uses, by role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestRef {
    pub digest: Digest,
    pub schema_version: String,
}

/// `manifests/analyses/<id>.json`: exact resolved execution inputs. Defaults are resolved and
/// names are pinned before this is written; the fingerprint is `fingerprint::analysis_fingerprint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra analysis")]
pub struct Analysis {
    /// Always `mantra.analysis/v1alpha1`.
    pub schema_version: String,
    /// `an:<64 hex>`.
    pub analysis_id: String,
    /// The subcommand (`fit`, `simulate`, ...).
    pub command: String,
    pub model: String,
    pub data: String,
    /// Request documents by role (`held`, `uncertainty`, `metrics`, `output_trace`, ...).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requests: BTreeMap<String, RequestRef>,
    pub runtime_policy: Digest,
    /// Resolved command arguments after defaults, flag name to value, with no presentation
    /// flag.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arguments: BTreeMap<String, serde_json::Value>,
    /// `afp1:<64 hex>`.
    pub fingerprint: String,
    pub engine_version: String,
}

impl Analysis {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::Analysis, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.analysis_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != ANALYSIS_SCHEMA {
            return Err(format!("analysis schema `{}`", self.schema_version));
        }
        IdKind::Analysis.validate(&self.analysis_id)?;
        if self.computed_id()? != self.analysis_id {
            return Err(format!(
                "analysis id {} is not its content's id",
                self.analysis_id
            ));
        }
        IdKind::Revision.validate(&self.model)?;
        IdKind::View.validate(&self.data)?;
        self.runtime_policy.validate()?;
        if !self.fingerprint.starts_with("afp1:") {
            return Err(format!("fingerprint `{}` is not afp1", self.fingerprint));
        }
        Ok(())
    }
}

/// Where an attempt's job directory was.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttemptJob {
    pub job_id: String,
    pub jobs_root: JobsRootKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobsRootKind {
    Project,
    User,
}

/// The execution lifecycle of an attempt, as the job contract reports it. Not the scientific
/// status: that is `Attempt::scientific_status`, and a `completed` execution may hold an
/// unconverged fit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecutionRecord {
    pub state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<ExitOutcome>,
}

/// Runtime choices that never enter a fingerprint and are recorded on the occurrence.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimeRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<u64>,
}

/// `manifests/attempts/<id>.json`: one occurrence of an analysis. Failed, cancelled and lost
/// attempts are recorded exactly as completed ones; nothing is a denominator's loss.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra attempt")]
pub struct Attempt {
    /// Always `mantra.attempt/v1alpha1`.
    pub schema_version: String,
    /// The job id (`fit-20261017-141832-9c3f`), or `import-...` for an ingested bundle.
    pub attempt_id: String,
    pub analysis_id: String,
    pub fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<AttemptJob>,
    pub execution: ExecutionRecord,
    pub environment: BundleEnvironment,
    #[serde(default)]
    pub runtime: RuntimeRecord,
    /// The result's own status, where a result was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scientific_status: Option<RunBundleStatus>,
    pub warnings_count: u64,
    pub failures_count: u64,
    /// The run record, where a result was written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The attempt whose result this one reused instead of computing (exact-input reuse, when
    /// enabled). A reused result is never a new replicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reused_from: Option<String>,
    /// Why the command failed, in its own words: the message of the run's terminal failure
    /// event, kept so a failed attempt says why in the project and in any archive of it, after
    /// its job directory is gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The ids an external project manager gave the submission (its request's `external`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external: Option<mantra_jobs::ExternalIds>,
    /// The project activity the attempt is a member of (its request's binding `activity`; issue
    /// #176: a tuning sweep's trial, found by its inventory and candidate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activity: Option<mantra_jobs::ProjectActivity>,
}

impl Attempt {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != ATTEMPT_SCHEMA {
            return Err(format!("attempt schema `{}`", self.schema_version));
        }
        mantra_jobs::JobId::parse(&self.attempt_id)?;
        IdKind::Analysis.validate(&self.analysis_id)?;
        if self.execution.state.is_terminal() && self.execution.ended_at.is_none() {
            return Err(format!(
                "attempt {} ended ({}) without an end time",
                self.attempt_id,
                self.execution.state.word()
            ));
        }
        if self.run_id.is_some() && self.scientific_status.is_none() {
            return Err("an attempt with a run record carries the result's status".into());
        }
        Ok(())
    }
}
