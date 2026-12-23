//! What the workspace opens, and how: through the existing APIs only. An artifact that does
//! not open is listed with its reason, never dropped, and an invalid bundle keeps its
//! verification errors beside whatever of it still reads.

use mantra_api::bundle::{self, RunBundleManifest, RunBundleVerificationReport};
use mantra_api::data::CanonicalEventDocument;
use mantra_api::engine::diagnostics::{PopulationDiagnostics, DIAGNOSTICS_REPORT_SCHEMA};
use mantra_api::engine::output_trace::OutputTraceReport;
use mantra_api::engine::{SimulationReport, SIMULATION_REPORT_SCHEMA};
use mantra_api::fit::pipeline::{PipelineResult, StageOutcome, FIT_PIPELINE_RESULT_SCHEMA};
use mantra_api::fit::stage::{FitDocument, RefusedDocument, StageResult, STAGE_RESULT_SCHEMA};
use mantra_api::jobs::{job_state, JobFiles, JobState, ProgressTail};
use mantra_api::model::ModelPackage;
use mantra_api::project::{self as project, PayloadState, Store};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One outer iteration of a fit, as its result stores it.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct IterationSummary {
    #[serde(default)]
    pub iteration: u64,
    #[serde(default)]
    pub objective: f64,
    #[serde(default)]
    pub gradient_norm: f64,
    #[serde(default)]
    pub step: Option<f64>,
    #[serde(default)]
    pub trust_region_radius: Option<f64>,
    #[serde(default)]
    pub rejection_reason: Option<serde_json::Value>,
    #[serde(default)]
    pub rejection_detail: Option<String>,
}

impl IterationSummary {
    pub fn rejected(&self) -> bool {
        self.rejection_reason.as_ref().is_some_and(|r| !r.is_null())
    }

    pub fn rejection(&self) -> Option<String> {
        self.rejection_reason.as_ref().and_then(|r| match r {
            serde_json::Value::Null => None,
            serde_json::Value::String(s) => Some(s.clone()),
            other => Some(other.to_string()),
        })
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ParameterSummary {
    pub id: String,
    #[serde(default)]
    pub value: f64,
    #[serde(default)]
    pub unit: Option<serde_json::Value>,
    #[serde(default)]
    pub domain: Option<serde_json::Value>,
    #[serde(default)]
    pub role: Option<String>,
}

impl ParameterSummary {
    pub fn unit_symbol(&self) -> Option<String> {
        self.unit
            .as_ref()
            .and_then(|u| u.get("symbol"))
            .and_then(|s| s.as_str())
            .map(str::to_string)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PredictionSummary {
    #[serde(default)]
    pub time: f64,
    #[serde(default)]
    pub prediction: f64,
    #[serde(default)]
    pub observation: Option<f64>,
    pub record_state: mantra_api::engine::PredictionRecordState,
    #[serde(default)]
    pub source_row: Option<u64>,
    /// The record's endpoint index (absent for the first).
    #[serde(default)]
    pub endpoint: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SubjectSummary {
    pub subject: String,
    #[serde(default)]
    pub converged: Option<bool>,
    #[serde(default)]
    pub iterations: Option<u64>,
    #[serde(default)]
    pub predictions: Vec<PredictionSummary>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PopulationSummary {
    #[serde(default)]
    pub objective_name: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub objective: Option<f64>,
    #[serde(default)]
    pub total_subjects: u64,
    #[serde(default)]
    pub evaluated_subjects: u64,
    #[serde(default)]
    pub failed_subjects: u64,
    #[serde(default)]
    pub subjects: Vec<SubjectSummary>,
    #[serde(default)]
    pub failures: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ModelSummary {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    parameters: Vec<ParameterSummary>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct AuditSummary {
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    flagged: Vec<serde_json::Value>,
    #[serde(default)]
    not_audited: Vec<serde_json::Value>,
}

/// A fit result (`estimates.json`, or a `--output` file), read tolerantly: the fit result has
/// no schema, and the fields a view needs are read with their names.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct FitSummary {
    #[serde(default)]
    pub optimizer: Option<String>,
    #[serde(default)]
    pub metric: Option<String>,
    #[serde(default)]
    pub objective: f64,
    #[serde(default)]
    pub converged: bool,
    #[serde(default)]
    pub stopped_at_noise_floor: Option<bool>,
    #[serde(default)]
    pub marginal_approximation: Option<serde_json::Value>,
    #[serde(default)]
    pub iterations: Vec<IterationSummary>,
    #[serde(default)]
    model: ModelSummary,
    #[serde(default)]
    pub boundary_diagnostics: Vec<String>,
    #[serde(default)]
    conditional_hessian_audit: Option<AuditSummary>,
    #[serde(default)]
    pub population_evaluation: Option<PopulationSummary>,
    #[serde(default)]
    pub execution: Option<serde_json::Value>,
    /// The named error the fit's uncertainty step ended in, where it did (issue #323).
    #[serde(default)]
    pub uncertainty_unavailable: Option<String>,
    /// Why the fit has no uncertainty step at all, in the fitter's words.
    #[serde(default)]
    pub uncertainty_not_applicable: Option<String>,
    #[serde(default)]
    pub diagnostics_unavailable: Option<String>,
    /// The uncertainty report and the diagnostics a `--output` result carries inline.
    #[serde(default)]
    uncertainty: Option<serde_json::Value>,
    #[serde(default)]
    diagnostics: Option<serde_json::Value>,
    /// A structured fit's tag (`occasion`, `group`, ...); absent on a single-level fit.
    #[serde(default)]
    pub latent_structure: Option<String>,
    /// The objective a structured fit names at its top level (the segmented one, issue #293).
    #[serde(default, rename = "objective_name")]
    top_objective_name: Option<String>,
    /// The prior a MAP fit minimized under (`map(<objective>)`, issue #202) and the penalty of
    /// a penalized one (`lasso(<objective>)`, issue #368), each as the fit recorded it.
    #[serde(default)]
    pub population_prior: Option<serde_json::Value>,
    #[serde(default)]
    pub group_lasso: Option<serde_json::Value>,
    #[serde(default)]
    pub held: Option<serde_json::Value>,
    #[serde(default)]
    pub stopping_policy: Option<serde_json::Value>,
    #[serde(default)]
    pub global_search: Option<serde_json::Value>,
    #[serde(default)]
    pub saddle_audit: Option<serde_json::Value>,
    #[serde(default)]
    pub objective_decomposition: Option<serde_json::Value>,
    #[serde(default)]
    pub laplace_gradient_backend: Option<serde_json::Value>,
    #[serde(default)]
    pub gradient_realization: Option<serde_json::Value>,
}

/// What a result that names no objective is shown as: never a default objective's name.
pub const OBJECTIVE_NOT_NAMED: &str = "objective not named by this result";

impl FitSummary {
    pub fn parameters(&self) -> &[ParameterSummary] {
        &self.model.parameters
    }

    pub fn model_id(&self) -> Option<&str> {
        self.model.id.as_deref()
    }

    /// The declared objective: `AdaptiveGaussHermiteContinuous` with its node count where the
    /// fit declares one, else what the population evaluation names.
    pub fn objective_name(&self) -> String {
        // The declared name every surface states (issue #339).
        if let Some(declaration) = self.marginal_approximation.as_ref().and_then(|value| {
            serde_json::from_value::<mantra_api::model::MarginalApproximationDeclaration>(
                value.clone(),
            )
            .ok()
        }) {
            if declaration.nodes_per_dimension > 1 {
                return mantra_api::model::ApproximationKind::AdaptiveGaussHermite(
                    mantra_api::model::AgqSpec::new(
                        declaration.nodes_per_dimension,
                        declaration.grid_factor,
                    ),
                )
                .declared_objective_name();
            }
        }
        self.likelihood_name()
    }

    /// What the fit minimized, by the name its own records give it: a penalized fit's
    /// `lasso(<objective>)`, a fit under a prior's `map(<objective>)`, else the likelihood's
    /// objective. The value shown beside it is of this function.
    pub fn minimized_name(&self) -> String {
        let recorded = |record: &Option<serde_json::Value>| {
            record
                .as_ref()
                .and_then(|r| r.get("objective"))
                .and_then(|o| o.as_str())
                .map(str::to_string)
        };
        recorded(&self.group_lasso)
            .or_else(|| recorded(&self.population_prior))
            .unwrap_or_else(|| self.objective_name())
    }

    /// The likelihood's objective where the result names one. A structured fit other than the
    /// segmented one minimizes `LaplaceContinuous` by its fitter's own rule
    /// (`AnyFitResult::objective_name`); a result that names nothing is said to name nothing.
    fn likelihood_name(&self) -> String {
        if let Some(name) = self
            .population_evaluation
            .as_ref()
            .and_then(|p| p.objective_name.clone())
            .or_else(|| self.top_objective_name.clone())
        {
            return name;
        }
        match self.latent_structure.as_deref() {
            Some("occasion" | "group" | "group_chain" | "group_occasion") => {
                mantra_api::model::LAPLACE_CONTINUOUS_NAME.to_string()
            }
            _ => OBJECTIVE_NOT_NAMED.to_string(),
        }
    }

    /// The two parts of a penalized or prior-informed objective, as the record states them:
    /// the likelihood's value and the prior's or the penalty's, each with its word.
    pub fn objective_parts(&self) -> Option<(f64, &'static str, f64)> {
        let parts = |record: &Option<serde_json::Value>, second: &str| {
            let components = record.as_ref()?.get("components")?;
            Some((
                components.get("likelihood")?.as_f64()?,
                components.get(second)?.as_f64()?,
            ))
        };
        parts(&self.group_lasso, "penalty")
            .map(|(l, p)| (l, "penalty", p))
            .or_else(|| {
                parts(&self.population_prior, "population_prior").map(|(l, p)| (l, "prior", p))
            })
    }

    /// The uncertainty report a `--output` result carries inline.
    pub fn inline_uncertainty(&self) -> Option<UncertaintySummary> {
        self.uncertainty
            .as_ref()
            .filter(|v| !v.is_null())
            .map(UncertaintySummary::from_value)
    }

    /// The diagnostics a `--output` result carries inline, where they read.
    pub fn inline_diagnostics(&self) -> Option<PopulationDiagnostics> {
        self.diagnostics
            .as_ref()
            .filter(|v| !v.is_null())
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }

    pub fn audit_message(&self) -> Option<String> {
        let audit = self.conditional_hessian_audit.as_ref()?;
        if audit.flagged.is_empty() && audit.not_audited.is_empty() {
            return None;
        }
        audit.message.clone().or_else(|| {
            Some(format!(
                "{} flagged, {} not audited",
                audit.flagged.len(),
                audit.not_audited.len()
            ))
        })
    }

    pub fn rejected_iterations(&self) -> usize {
        self.iterations.iter().filter(|i| i.rejected()).count()
    }

    pub fn last_gradient_norm(&self) -> Option<f64> {
        self.iterations.last().map(|i| i.gradient_norm)
    }

    /// `converged`, `converged at the noise floor` or `not converged`: never a bare yes.
    pub fn convergence_word(&self) -> &'static str {
        match (self.converged, self.stopped_at_noise_floor) {
            (true, Some(true)) => "converged at the noise floor",
            (true, _) => "converged",
            (false, _) => "not converged",
        }
    }
}

/// The parameter uncertainty report's parts a view shows.
#[derive(Debug, Clone, Default)]
pub struct UncertaintySummary {
    pub status: Option<String>,
    pub qualified: Option<bool>,
    pub metric_outcome: Option<String>,
    /// Percent RSE on the natural scale, by parameter, where meaningful.
    pub percent_rse: BTreeMap<String, f64>,
}

impl UncertaintySummary {
    fn from_value(value: &serde_json::Value) -> Self {
        let mut summary = Self {
            status: value
                .get("status")
                .and_then(|s| s.as_str())
                .map(str::to_string),
            qualified: value
                .get("qualification")
                .and_then(|q| q.get("qualified"))
                .and_then(|q| q.as_bool()),
            metric_outcome: value
                .get("qualification")
                .and_then(|q| q.get("metric"))
                .and_then(|m| m.as_str())
                .map(str::to_string),
            percent_rse: BTreeMap::new(),
        };
        if let Some(entries) = value.get("parameter_summaries").and_then(|p| p.as_array()) {
            for entry in entries {
                let descriptor = entry.get("descriptor");
                let name = descriptor
                    .and_then(|d| d.get("parameter"))
                    .and_then(|p| p.as_str());
                let meaningful = descriptor
                    .and_then(|d| d.get("percent_rse_meaningful"))
                    .and_then(|m| m.as_bool())
                    .unwrap_or(false);
                let natural = entry.get("natural");
                let estimate = natural
                    .and_then(|n| n.get("estimate"))
                    .and_then(|e| e.as_f64());
                let sd = natural
                    .and_then(|n| n.get("standard_deviation"))
                    .and_then(|e| e.as_f64());
                if let (Some(name), true, Some(estimate), Some(sd)) =
                    (name, meaningful, estimate, sd)
                {
                    if estimate != 0.0 && estimate.is_finite() && sd.is_finite() {
                        summary
                            .percent_rse
                            .insert(name.to_string(), 100.0 * sd / estimate.abs());
                    }
                }
            }
        }
        summary
    }
}

/// Where a bundle entry's bytes came from: a bundle directory, or a project's run record whose
/// payloads were read from the store's objects (issue #290). A project run is the bundle
/// `mantra project materialize` would write, read without writing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleOrigin {
    Directory,
    ProjectRun {
        project: PathBuf,
        run_id: String,
        attempt_id: String,
    },
}

/// The analysis data of a project run: the view its analysis pinned, what the view selects
/// from its source and the exact dataset that came out. A display filter in the workspace
/// never changes any of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataCut {
    pub analysis_id: String,
    pub revision_id: String,
    pub view_id: String,
    /// `all records`, or each selection operation in its order.
    pub selection: Vec<String>,
    pub records: u64,
    pub subjects: u64,
    pub digest: String,
}

fn data_cut(store: &Store, attempt_id: &str) -> Option<DataCut> {
    let attempt = store.attempt(attempt_id).ok()?;
    let analysis = store.analysis(&attempt.analysis_id).ok()?;
    let view = store.view(&analysis.data).ok()?;
    let selection = match &view.selection {
        project::manifests::Selection::Whole => vec!["all records of the source".to_string()],
        project::manifests::Selection::Select { operations } => operations
            .iter()
            .map(|op| match op {
                project::manifests::SelectionOperation::KeepSubjects { subjects } => {
                    format!("keep {} subjects", subjects.len())
                }
                project::manifests::SelectionOperation::DropSubjects { subjects, reason } => {
                    format!("drop {} subjects: {reason}", subjects.len())
                }
                project::manifests::SelectionOperation::ExcludeRecords { records } => {
                    format!(
                        "exclude {} observed records (kept, marked excluded)",
                        records.len()
                    )
                }
                project::manifests::SelectionOperation::Resample { seed, draws } => {
                    format!("resample {} subjects, seed {seed}", draws.len())
                }
            })
            .collect(),
    };
    Some(DataCut {
        analysis_id: analysis.analysis_id.clone(),
        revision_id: analysis.model.clone(),
        view_id: view.view_id.clone(),
        selection,
        records: view.effective.record_count,
        subjects: view.effective.subject_count,
        digest: view.effective.digest.hex.clone(),
    })
}

#[derive(Debug)]
pub struct StageNote {
    pub objective_name: String,
    pub kind: mantra_api::fit::stage::StageKind,
    pub converged: bool,
    pub terminal_reason: String,
    /// Why a reader of a marginal fit refuses it, in the words every such reader uses.
    pub reading: String,
    /// The stage's own result, for its page.
    pub result: Box<StageResult>,
}

#[derive(Debug)]
pub struct BundleEntry {
    pub path: PathBuf,
    pub origin: BundleOrigin,
    /// A project run's analysis data, where the store reads it.
    pub data_cut: Option<DataCut>,
    pub manifest: RunBundleManifest,
    pub verification: RunBundleVerificationReport,
    pub model: Option<ModelPackage>,
    pub events: Option<CanonicalEventDocument>,
    pub fit: Option<FitSummary>,
    /// A stage result that is not a marginal fit (issue #339): what it is, never a fit.
    pub stage: Option<StageNote>,
    /// A `fit-pipeline` run's result (issue #315): every stage, ran or not.
    pub pipeline: Option<Box<PipelineResult>>,
    pub uncertainty: Option<UncertaintySummary>,
    /// A `simulate` bundle's report.
    pub simulation: Option<SimulationReport>,
    /// A `diagnostics` or `fit` bundle's population diagnostics.
    pub diagnostics: Option<PopulationDiagnostics>,
    /// A fit bundle's output-trace reports (issue #327), in the manifest's order, each with the
    /// digest of its bytes: the observation view's sampled curves.
    pub output_traces: Vec<(OutputTraceReport, String)>,
    /// Files that were present but did not read, by name and error.
    pub problems: Vec<String>,
}

#[derive(Debug)]
pub struct ModelEventsEntry {
    pub model_path: PathBuf,
    pub events_path: PathBuf,
    pub model: ModelPackage,
    pub events: CanonicalEventDocument,
    pub model_semantic_hash: Option<String>,
    pub compilation_notices: Vec<String>,
}

/// A model package opened on its own: read, shown and edited, with nothing to plot.
#[derive(Debug)]
pub struct ModelEntry {
    pub path: PathBuf,
    pub model: ModelPackage,
    pub model_semantic_hash: Option<String>,
    /// Why the package does not compile, where it does not.
    pub compile_error: Option<String>,
    pub compilation_notices: Vec<String>,
}

#[derive(Debug)]
pub struct FitOutputEntry {
    pub path: PathBuf,
    pub fit: FitSummary,
    /// The result's own uncertainty report and diagnostics, where it carries them.
    pub uncertainty: Option<UncertaintySummary>,
    pub diagnostics: Option<PopulationDiagnostics>,
}

impl FitOutputEntry {
    fn new(path: &Path, fit: FitSummary) -> Self {
        Self {
            path: path.to_path_buf(),
            uncertainty: fit.inline_uncertainty(),
            diagnostics: fit.inline_diagnostics(),
            fit,
        }
    }
}

/// A result document opened on its own: a stage's result or a pipeline's.
#[derive(Debug)]
pub struct DocumentEntry {
    pub path: PathBuf,
    pub body: DocumentBody,
}

#[derive(Debug)]
pub enum DocumentBody {
    Stage(Box<StageResult>),
    Pipeline(Box<PipelineResult>),
    /// A `mantra.plot-spec` figure file: what `mantra plot ... --output` wrote.
    Figure(Box<mantra_api::plot::Figure>),
    /// A predictive check's summary (`mantra vpc`, `mantra nca-check`).
    Check(Box<crate::check::CheckDocument>),
}

#[derive(Debug)]
pub struct ProgressEntry {
    pub path: PathBuf,
    pub tail: ProgressTail,
    /// The job directory the feed belongs to, where it is one.
    pub job: Option<(PathBuf, JobFiles)>,
    /// For a project job that has ended: its attempt recorded (its id), or why it was not.
    /// Decided once, on the read that found the exit record (issue #358).
    pub registration: Option<Result<String, String>>,
    /// The ended job's result as the monitor reads it (`views::monitor`), read once.
    pub ended_result: std::cell::OnceCell<Option<(serde_json::Value, Option<serde_json::Value>)>>,
    /// An ended job's stage result, where its bundle holds one in place of a fit's estimates.
    pub ended_stage: std::cell::OnceCell<Option<Box<StageResult>>>,
}

/// A simulation report written with `--output` (`mantra.simulation-report/v1alpha1`).
#[derive(Debug)]
pub struct SimulationEntry {
    pub path: PathBuf,
    pub report: SimulationReport,
}

/// A diagnostics report written with `--output` (`mantra.diagnostics-report/v1alpha2`).
#[derive(Debug)]
pub struct DiagnosticsEntry {
    pub path: PathBuf,
    pub report: PopulationDiagnostics,
}

/// A source CSV bound by its declared profile, in memory: what `mantra bind-data` would
/// write, previewed. Nothing is written until `bind save`.
#[derive(Debug)]
pub struct BindingEntry {
    pub source_path: PathBuf,
    pub profile_path: PathBuf,
    pub definitions_path: Option<PathBuf>,
    pub report: mantra_api::data::DataBindingReport,
    /// The canonical events, where the binding succeeded.
    pub events: Option<CanonicalEventDocument>,
    /// The source's header line and its data rows as written (row 0 is the file's second
    /// line), for showing the row a record came from.
    pub header: String,
    pub rows: Vec<String>,
}

impl BindingEntry {
    /// What the binding recorded of one source row: the canonical records it became and the
    /// derivations applied.
    pub fn lineage_of(&self, source_row: usize) -> Option<&mantra_api::data::BindingLineage> {
        self.report
            .lineage
            .iter()
            .find(|l| l.source_row == source_row)
    }

    pub fn bound(&self) -> bool {
        self.events.is_some()
    }
}

#[derive(Debug)]
pub enum Opened {
    Binding(Box<BindingEntry>),
    Bundle(Box<BundleEntry>),
    ModelEvents(Box<ModelEventsEntry>),
    Model(Box<ModelEntry>),
    FitOutput(Box<FitOutputEntry>),
    Simulation(Box<SimulationEntry>),
    Diagnostics(Box<DiagnosticsEntry>),
    Progress(Box<ProgressEntry>),
    Document(Box<DocumentEntry>),
    Invalid { path: PathBuf, reason: String },
}

impl Opened {
    /// The short name a list shows.
    pub fn name(&self) -> String {
        match self {
            Self::Bundle(b) => match &b.origin {
                BundleOrigin::ProjectRun { attempt_id, .. } => attempt_id.clone(),
                BundleOrigin::Directory => b.manifest.bundle_id.clone(),
            },
            Self::Binding(b) => file_name(&b.source_path),
            Self::ModelEvents(m) => file_name(&m.model_path),
            Self::Model(m) => file_name(&m.path),
            Self::FitOutput(f) => file_name(&f.path),
            Self::Simulation(s) => file_name(&s.path),
            Self::Diagnostics(d) => file_name(&d.path),
            Self::Document(d) => file_name(&d.path),
            Self::Progress(p) => match &p.job {
                Some((dir, _)) => file_name(dir),
                None => file_name(&p.path),
            },
            Self::Invalid { path, .. } => file_name(path),
        }
    }

    pub fn kind_word(&self) -> &str {
        match self {
            Self::Bundle(b) => match b.origin {
                BundleOrigin::ProjectRun { .. } => "project run",
                BundleOrigin::Directory => "bundle",
            },
            Self::Binding(_) => "data binding",
            Self::ModelEvents(_) => "model + events",
            Self::Model(_) => "model",
            Self::FitOutput(_) => "fit output",
            Self::Simulation(_) => "simulation report",
            Self::Diagnostics(_) => "diagnostics report",
            Self::Document(d) => match &d.body {
                DocumentBody::Stage(_) => "stage result",
                DocumentBody::Pipeline(_) => "pipeline result",
                DocumentBody::Figure(_) => "figure",
                DocumentBody::Check(check) => &check.kind,
            },
            Self::Progress(p) => {
                if p.job.is_some() {
                    "job"
                } else {
                    "progress"
                }
            }
            Self::Invalid { .. } => "invalid",
        }
    }

    pub fn path(&self) -> &Path {
        match self {
            Self::Bundle(b) => &b.path,
            Self::Binding(b) => &b.source_path,
            Self::ModelEvents(m) => &m.model_path,
            Self::Model(m) => &m.path,
            Self::FitOutput(f) => &f.path,
            Self::Simulation(s) => &s.path,
            Self::Diagnostics(d) => &d.path,
            Self::Document(d) => &d.path,
            Self::Progress(p) => &p.path,
            Self::Invalid { path, .. } => path,
        }
    }

    /// The command that made it, where one is recorded.
    pub fn command(&self) -> String {
        match self {
            Self::Bundle(b) => b.manifest.command.clone(),
            Self::ModelEvents(_) | Self::Model(_) => "open".into(),
            Self::Binding(_) => "bind-data".into(),
            Self::FitOutput(f) => f.fit.optimizer.clone().unwrap_or_else(|| "fit".into()),
            Self::Simulation(_) => "simulate".into(),
            Self::Diagnostics(_) => "diagnostics".into(),
            Self::Document(d) => match &d.body {
                DocumentBody::Stage(stage) => stage.header.optimizer.clone(),
                DocumentBody::Pipeline(_) => "fit-pipeline".into(),
                DocumentBody::Figure(_) => "plot".into(),
                DocumentBody::Check(check) if check.contract.is_some() => "document".into(),
                DocumentBody::Check(check) if check.kind.starts_with("NCA") => "nca-check".into(),
                DocumentBody::Check(_) => "vpc".into(),
            },
            Self::Progress(p) => p.tail.command.clone().unwrap_or_else(|| "progress".into()),
            Self::Invalid { .. } => String::new(),
        }
    }

    /// The execution state's word. Never the scientific status: that is shown beside it.
    pub fn status_word(&self) -> String {
        match self {
            Self::Bundle(b) => {
                if !b.verification.valid {
                    "invalid".into()
                } else {
                    match b.manifest.status {
                        bundle::RunBundleStatus::Success => "completed".into(),
                        bundle::RunBundleStatus::Partial => "partial".into(),
                        bundle::RunBundleStatus::Failed => "failed".into(),
                    }
                }
            }
            Self::ModelEvents(_) | Self::Model(_) => "opened".into(),
            Self::Binding(b) => if b.bound() { "bound" } else { "failed" }.into(),
            Self::FitOutput(_) => "completed".into(),
            Self::Simulation(s) => {
                if s.report.simulation_failure.is_some() {
                    "failed".into()
                } else if s.report.failures.is_empty() {
                    "completed".into()
                } else {
                    "partial".into()
                }
            }
            Self::Diagnostics(d) => {
                if d.report.unavailable_residuals.is_empty() {
                    "completed".into()
                } else {
                    "partial".into()
                }
            }
            // A pipeline with a stage that failed or did not run is partial: every stage stays
            // in its count.
            Self::Document(d) => match &d.body {
                DocumentBody::Stage(_) => "completed".into(),
                DocumentBody::Pipeline(p) if p.failed + p.not_run > 0 => "partial".into(),
                DocumentBody::Pipeline(_) => "completed".into(),
                // A document read whole says nothing of a run: it is opened, no more.
                DocumentBody::Figure(_) | DocumentBody::Check(_) => "opened".into(),
            },
            Self::Progress(p) => match &p.job {
                Some((_, files)) => job_state(files).word().into(),
                None => match p.tail.status() {
                    mantra_api::jobs::progress_event::Status::Running => "running".into(),
                    mantra_api::jobs::progress_event::Status::Completed => "completed".into(),
                    mantra_api::jobs::progress_event::Status::Partial => "partial".into(),
                    mantra_api::jobs::progress_event::Status::Failed => "failed".into(),
                },
            },
            Self::Invalid { .. } => "invalid".into(),
        }
    }

    pub fn events(&self) -> Option<&CanonicalEventDocument> {
        match self {
            Self::Bundle(b) => b.events.as_ref(),
            Self::ModelEvents(m) => Some(&m.events),
            Self::Binding(b) => b.events.as_ref(),
            _ => None,
        }
    }

    /// The model package the artifact carries: a model file's, a pair's, or the one a bundle
    /// or a project run recorded.
    pub fn model(&self) -> Option<&ModelPackage> {
        match self {
            Self::Bundle(b) => b.model.as_ref(),
            Self::ModelEvents(m) => Some(&m.model),
            Self::Model(m) => Some(&m.model),
            _ => None,
        }
    }

    /// The model file an edit would be saved to: a model opened as a file, never a run's record.
    pub fn model_file(&self) -> Option<&Path> {
        match self {
            Self::ModelEvents(m) => Some(&m.model_path),
            Self::Model(m) => Some(&m.path),
            _ => None,
        }
    }

    /// The project and attempt a project run came from.
    pub fn project_run(&self) -> Option<(&Path, &str)> {
        match self {
            Self::Bundle(b) => match &b.origin {
                BundleOrigin::ProjectRun {
                    project,
                    attempt_id,
                    ..
                } => Some((project.as_path(), attempt_id.as_str())),
                BundleOrigin::Directory => None,
            },
            _ => None,
        }
    }

    pub fn binding(&self) -> Option<&BindingEntry> {
        match self {
            Self::Binding(b) => Some(b.as_ref()),
            _ => None,
        }
    }

    pub fn fit(&self) -> Option<&FitSummary> {
        match self {
            Self::Bundle(b) => b.fit.as_ref(),
            Self::FitOutput(f) => Some(&f.fit),
            _ => None,
        }
    }

    /// A stage result that is not a marginal fit, where the artifact is one or holds one.
    pub fn stage_result(&self) -> Option<&StageResult> {
        match self {
            Self::Bundle(b) => b.stage.as_ref().map(|s| s.result.as_ref()),
            Self::Document(d) => match &d.body {
                DocumentBody::Stage(stage) => Some(stage.as_ref()),
                _ => None,
            },
            _ => None,
        }
    }

    /// A predictive check's summary, where the artifact is one.
    pub fn check(&self) -> Option<&crate::check::CheckDocument> {
        match self {
            Self::Document(d) => match &d.body {
                DocumentBody::Check(check) => Some(check.as_ref()),
                _ => None,
            },
            _ => None,
        }
    }

    /// A figure file's figure, where the artifact is one.
    pub fn figure(&self) -> Option<&mantra_api::plot::Figure> {
        match self {
            Self::Document(d) => match &d.body {
                DocumentBody::Figure(figure) => Some(figure.as_ref()),
                _ => None,
            },
            _ => None,
        }
    }

    /// A pipeline's result, where the artifact is one or holds one.
    pub fn pipeline(&self) -> Option<&PipelineResult> {
        match self {
            Self::Bundle(b) => b.pipeline.as_deref(),
            Self::Document(d) => match &d.body {
                DocumentBody::Pipeline(pipeline) => Some(pipeline.as_ref()),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn progress(&self) -> Option<&ProgressEntry> {
        match self {
            Self::Progress(p) => Some(p.as_ref()),
            _ => None,
        }
    }

    pub fn simulation(&self) -> Option<&SimulationReport> {
        match self {
            Self::Simulation(s) => Some(&s.report),
            Self::Bundle(b) => b.simulation.as_ref(),
            _ => None,
        }
    }

    pub fn diagnostics(&self) -> Option<&PopulationDiagnostics> {
        match self {
            Self::Diagnostics(d) => Some(&d.report),
            Self::Bundle(b) => b.diagnostics.as_ref(),
            Self::FitOutput(f) => f.diagnostics.as_ref(),
            _ => None,
        }
    }

    /// The output-trace reports a run holds (issue #327), each with its bytes' digest.
    pub fn output_traces(&self) -> &[(OutputTraceReport, String)] {
        match self {
            Self::Bundle(b) => &b.output_traces,
            _ => &[],
        }
    }

    /// The job directory and its records, where the entry is a job.
    pub fn job(&self) -> Option<(&Path, &JobFiles)> {
        match self {
            Self::Progress(p) => p.job.as_ref().map(|(dir, files)| (dir.as_path(), files)),
            _ => None,
        }
    }

    pub fn progress_mut(&mut self) -> Option<&mut ProgressEntry> {
        match self {
            Self::Progress(p) => Some(p.as_mut()),
            _ => None,
        }
    }

    /// The files the entry was read from, where a change to one means the entry no longer
    /// shows what is on disk. A project run's payloads are immutable objects and a feed is
    /// followed live, so neither is watched.
    pub fn watched_files(&self) -> Vec<PathBuf> {
        match self {
            Self::Bundle(b) => match b.origin {
                BundleOrigin::Directory => vec![b.path.join("manifest.json")],
                BundleOrigin::ProjectRun { .. } => Vec::new(),
            },
            Self::Binding(b) => std::iter::once(b.source_path.clone())
                .chain(std::iter::once(b.profile_path.clone()))
                .chain(b.definitions_path.clone())
                .collect(),
            Self::ModelEvents(m) => vec![m.model_path.clone(), m.events_path.clone()],
            Self::Model(m) => vec![m.path.clone()],
            Self::FitOutput(f) => vec![f.path.clone()],
            Self::Simulation(s) => vec![s.path.clone()],
            Self::Diagnostics(d) => vec![d.path.clone()],
            Self::Document(d) => vec![d.path.clone()],
            Self::Progress(_) | Self::Invalid { .. } => Vec::new(),
        }
    }

    pub fn warnings_count(&self) -> u64 {
        match self {
            Self::Bundle(b) => b.manifest.warnings_count as u64,
            Self::Progress(p) => p.tail.warnings.len() as u64,
            Self::Diagnostics(d) => d.report.unavailable_residuals.len() as u64,
            _ => 0,
        }
    }

    pub fn failures_count(&self) -> u64 {
        match self {
            Self::Bundle(b) => b.manifest.failures_count as u64,
            Self::FitOutput(f) => f
                .fit
                .population_evaluation
                .as_ref()
                .map(|p| p.failed_subjects)
                .unwrap_or(0),
            Self::Simulation(s) => {
                s.report.failures.len() as u64 + u64::from(s.report.simulation_failure.is_some())
            }
            _ => 0,
        }
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// Opens each path, pairing a model file with the events file that follows it. A directory
/// with a `manifest.json` is a bundle; one with a `request.json` is a job; any other directory
/// is scanned one level for bundles and jobs.
pub fn open_paths(paths: &[PathBuf]) -> Vec<Opened> {
    let mut opened = Vec::new();
    let mut i = 0;
    while i < paths.len() {
        let path = &paths[i];
        if path.is_dir() {
            opened.extend(open_directory(path));
            i += 1;
            continue;
        }
        let name = path.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".jsonl") {
            opened.push(open_progress(path, None));
            i += 1;
            continue;
        }
        // A source CSV followed by its binding profile, and the unit definitions after it
        // where the next path is one.
        if name.ends_with(".csv") {
            let profile = paths
                .get(i + 1)
                .filter(|n| is_schema(n, "mantra.data-binding/"));
            match profile {
                Some(profile) => {
                    let definitions = paths
                        .get(i + 2)
                        .filter(|n| is_schema(n, "mantra.unit-definitions/"));
                    opened.push(open_binding(
                        path,
                        profile,
                        definitions.map(|p| p.as_path()),
                    ));
                    i += if definitions.is_some() { 3 } else { 2 };
                }
                None => {
                    opened.push(Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: "a CSV is not canonical events: give its binding profile after it (bind SOURCE.csv PROFILE), and nothing is inferred from its columns".into(),
                    });
                    i += 1;
                }
            }
            continue;
        }
        // A model file followed by an events file.
        if let Some(next) = paths.get(i + 1).filter(|n| !n.is_dir()) {
            if let Some(entry) = open_model_events(path, next) {
                opened.push(entry);
                i += 2;
                continue;
            }
        }
        opened.push(open_file(path));
        i += 1;
    }
    opened
}

/// Whether the file at `path` is a JSON document of the schema family `prefix`.
pub fn is_schema(path: &Path, prefix: &str) -> bool {
    !path.is_dir()
        && read_json(path).is_ok_and(|v| {
            v.get("schema_version")
                .and_then(|s| s.as_str())
                .is_some_and(|s| s.starts_with(prefix))
        })
}

/// Binds `source` by `profile` in memory, as `mantra bind-data` does, and keeps the report
/// whether or not the binding succeeded.
pub fn open_binding(source: &Path, profile: &Path, definitions: Option<&Path>) -> Opened {
    let invalid = |reason: String| Opened::Invalid {
        path: source.to_path_buf(),
        reason,
    };
    let source_bytes = match std::fs::read(source) {
        Ok(bytes) => bytes,
        Err(error) => return invalid(format!("read {}: {error}", source.display())),
    };
    let profile_bytes = match std::fs::read(profile) {
        Ok(bytes) => bytes,
        Err(error) => return invalid(format!("read {}: {error}", profile.display())),
    };
    let unit_definitions = match definitions {
        Some(path) => match read_json(path).and_then(|v| {
            serde_json::from_value::<mantra_api::types::unit_definitions::UnitDefinitions>(v)
                .map_err(|e| format!("parse {}: {e}", path.display()))
        }) {
            Ok(definitions) => Some(definitions),
            Err(reason) => return invalid(reason),
        },
        None => None,
    };
    let outcome = mantra_api::data::bind_csv_profile_bytes_with_definitions(
        &profile_bytes,
        &source_bytes,
        unit_definitions.as_ref(),
    );
    let text = String::from_utf8_lossy(&source_bytes);
    let mut lines = text.lines().map(str::to_string);
    let header = lines.next().unwrap_or_default();
    Opened::Binding(Box::new(BindingEntry {
        source_path: source.to_path_buf(),
        profile_path: profile.to_path_buf(),
        definitions_path: definitions.map(Path::to_path_buf),
        report: outcome.report,
        events: outcome.document,
        header,
        rows: lines.collect(),
    }))
}

fn open_directory(path: &Path) -> Vec<Opened> {
    if path.join("project.json").is_file() {
        return open_project(path);
    }
    if path.join("manifest.json").is_file() {
        return vec![open_bundle(path)];
    }
    if path.join("request.json").is_file() {
        return vec![open_progress(&path.join("progress.jsonl"), Some(path))];
    }
    let mut children: Vec<PathBuf> = match std::fs::read_dir(path) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect(),
        Err(error) => {
            return vec![Opened::Invalid {
                path: path.to_path_buf(),
                reason: format!("read directory: {error}"),
            }]
        }
    };
    children.sort();
    let mut opened: Vec<Opened> = children
        .iter()
        .filter(|child| {
            child.join("manifest.json").is_file() || child.join("request.json").is_file()
        })
        .flat_map(|child| open_directory(child))
        .collect();
    if opened.is_empty() {
        opened.push(Opened::Invalid {
            path: path.to_path_buf(),
            reason: "no bundle (manifest.json) or job (request.json) here or one level down".into(),
        });
    }
    opened
}

fn read_json(path: &Path) -> Result<serde_json::Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn open_bundle(path: &Path) -> Opened {
    let manifest: RunBundleManifest = match read_json(&path.join("manifest.json"))
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
    {
        Ok(manifest) => manifest,
        Err(reason) => {
            return Opened::Invalid {
                path: path.to_path_buf(),
                reason,
            }
        }
    };
    let verification = match bundle::verify_run_bundle(path) {
        Ok(report) => report,
        Err(error) => RunBundleVerificationReport {
            valid: false,
            bundle_id: manifest.bundle_id.clone(),
            verified_files: 0,
            errors: vec![error.to_string()],
        },
    };
    let read = |relative: &str| -> Result<Vec<u8>, String> {
        let file = path.join(relative);
        std::fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))
    };
    open_bundle_from(path, manifest, verification, &read, BundleOrigin::Directory)
}

/// A project's runs, each read from the store's objects by its run record, then the
/// project's `jobs/` where it holds a job. A store that does not open is listed invalid with
/// its reason, and `jobs/` is still opened.
fn open_project(path: &Path) -> Vec<Opened> {
    // The jobs are read first: one that ended with no attempt is registered as it is opened
    // (issue #358), so the run it wrote reads that attempt below. They are listed after the runs.
    let jobs = path.join(project::layout::JOBS_DIR);
    let has_jobs = std::fs::read_dir(&jobs)
        .map(|entries| {
            entries
                .flatten()
                .any(|e| e.path().join("request.json").is_file())
        })
        .unwrap_or(false);
    let job_entries = if has_jobs {
        open_directory(&jobs)
    } else {
        Vec::new()
    };
    let mut opened = Vec::new();
    match Store::open(path) {
        Ok(store) => match store.list_ids(project::layout::RUNS_DIR) {
            Ok(ids) => {
                // In attempt order: the occurrence is what a run list is a list of.
                let mut runs: Vec<(String, String)> = ids
                    .iter()
                    .map(|id| {
                        (
                            store
                                .run(id)
                                .map(|r| r.attempt_id)
                                .unwrap_or_else(|_| id.clone()),
                            id.clone(),
                        )
                    })
                    .collect();
                runs.sort();
                for (_, run_id) in runs {
                    opened.push(open_project_run(path, &store, &run_id));
                }
            }
            Err(error) => opened.push(Opened::Invalid {
                path: path.to_path_buf(),
                reason: error.to_string(),
            }),
        },
        Err(error) => opened.push(Opened::Invalid {
            path: path.to_path_buf(),
            reason: error.to_string(),
        }),
    }
    opened.extend(job_entries);
    if opened.is_empty() {
        opened.push(Opened::Invalid {
            path: path.to_path_buf(),
            reason: "the project holds no run record and no job".into(),
        });
    }
    opened
}

/// One run record as the bundle it materializes to, its payloads read from the store and its
/// verification the state of every payload the record names.
fn open_project_run(path: &Path, store: &Store, run_id: &str) -> Opened {
    let display = path.join(project::layout::manifest_path(
        project::layout::RUNS_DIR,
        run_id,
    ));
    let record = match store.run(run_id) {
        Ok(record) => record,
        Err(error) => {
            return Opened::Invalid {
                path: display,
                reason: error.to_string(),
            }
        }
    };
    let manifest = record.to_bundle_manifest();
    let mut files: Vec<(&str, &project::Digest)> = vec![
        (record.model.path.as_str(), &record.model.digest),
        (record.events.path.as_str(), &record.events.digest),
        (
            record.runtime_policy.path.as_str(),
            &record.runtime_policy.digest,
        ),
    ];
    files.extend(
        record
            .artifacts
            .iter()
            .map(|a| (a.path.as_str(), &a.digest)),
    );
    let mut errors = Vec::new();
    let mut verified_files = 0;
    for (relative, digest) in &files {
        match store.payload_state(digest) {
            PayloadState::Present | PayloadState::Derivable { .. } => verified_files += 1,
            other => errors.push(format!("{relative}: {} ({digest})", other.word())),
        }
    }
    let verification = RunBundleVerificationReport {
        valid: errors.is_empty(),
        bundle_id: manifest.bundle_id.clone(),
        verified_files,
        errors,
    };
    let read = |relative: &str| -> Result<Vec<u8>, String> {
        let digest = files
            .iter()
            .find(|(p, _)| *p == relative)
            .map(|(_, d)| *d)
            .ok_or_else(|| format!("{relative}: not in the run record"))?;
        store.read_object(digest).map_err(|e| e.to_string())
    };
    let mut opened = open_bundle_from(
        &display,
        manifest,
        verification,
        &read,
        BundleOrigin::ProjectRun {
            project: path.to_path_buf(),
            run_id: record.run_id.clone(),
            attempt_id: record.attempt_id.clone(),
        },
    );
    if let Opened::Bundle(bundle) = &mut opened {
        bundle.data_cut = data_cut(store, &record.attempt_id);
    }
    opened
}

/// A bundle from its manifest and a reader of its bundle-relative paths: the one path a
/// directory bundle and a project run share.
fn open_bundle_from(
    path: &Path,
    manifest: RunBundleManifest,
    verification: RunBundleVerificationReport,
    read: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    origin: BundleOrigin,
) -> Opened {
    let mut problems = Vec::new();
    let model = read(&manifest.model.path)
        .and_then(|bytes| {
            mantra_api::model::load_model_package(&bytes)
                .map(|r| r.package)
                .map_err(|e| e.to_string())
        })
        .map_err(|e| problems.push(format!("{}: {e}", manifest.model.path)))
        .ok();
    let events = read(&manifest.events.path)
        .and_then(|bytes| {
            mantra_api::data::load_event_document(&bytes)
                .map(|r| r.document)
                .map_err(|e| e.to_string())
        })
        .map_err(|e| problems.push(format!("{}: {e}", manifest.events.path)))
        .ok();
    let artifact = |kind: &str| -> Option<String> {
        manifest
            .artifacts
            .iter()
            .find(|a| a.kind == kind)
            .map(|a| a.path.clone())
    };
    let read_value = |relative: &str| -> Result<serde_json::Value, String> {
        let bytes = read(relative)?;
        serde_json::from_slice(&bytes).map_err(|e| format!("parse {relative}: {e}"))
    };
    // The run's one fit result (issue #339): a fit's estimates read leniently as before, or a
    // stage result read through the typed reader every fit reader shares. A stage that is a
    // marginal fit shows as one; any other is a stage note under its own objective's name, never
    // a fit with an objective it does not have.
    let mut stage = None;
    let pipeline = artifact("fit_pipeline_result").and_then(|p| {
        match read(&p).and_then(|bytes| {
            serde_json::from_slice::<PipelineResult>(&bytes).map_err(|e| format!("{p}: {e}"))
        }) {
            Ok(result) => Some(Box::new(result)),
            Err(e) => {
                problems.push(e);
                None
            }
        }
    });
    let fit_artifacts = manifest
        .artifacts
        .iter()
        .filter(|a| bundle::is_fit_result_kind(&a.kind))
        .count();
    let fit = match bundle::the_fit_artifact(&manifest.artifacts, |a| &a.kind, |a| &a.path) {
        Ok(entry) if entry.kind == bundle::FIT_ESTIMATES_KIND => {
            match read_value(&entry.path)
                .and_then(|v| serde_json::from_value::<FitSummary>(v).map_err(|e| e.to_string()))
            {
                Ok(fit) => Some(fit),
                Err(e) => {
                    problems.push(e);
                    None
                }
            }
        }
        Ok(entry) => {
            match read(&entry.path)
                .and_then(|bytes| FitDocument::from_json(&bytes).map_err(|e| e.to_string()))
            {
                Ok(document) => {
                    let result = document.stage().cloned();
                    let header = result.as_ref().map(|s| s.header.clone());
                    match document.into_marginal_fit() {
                        Ok(fit) => serde_json::to_value(&fit)
                            .and_then(serde_json::from_value::<FitSummary>)
                            .map_err(|e| problems.push(format!("{}: {e}", entry.path)))
                            .ok(),
                        Err(refused) => {
                            match (header, result, refused.kind) {
                                (Some(header), Some(result), RefusedDocument::Stage(kind)) => {
                                    stage = Some(StageNote {
                                        objective_name: header.objective_name,
                                        kind,
                                        converged: header.converged,
                                        terminal_reason: header.terminal_reason,
                                        reading: refused.describe(&entry.path),
                                        result: Box::new(result),
                                    });
                                }
                                // A QSP calibration result (issue #329) has no stage header: its
                                // refusal is shown as what it is, never dropped.
                                _ => problems.push(refused.describe(&entry.path)),
                            }
                            None
                        }
                    }
                }
                Err(e) => {
                    problems.push(format!("{}: {e}", entry.path));
                    None
                }
            }
        }
        // Several fit results are a pipeline's stages where its result names them: each is
        // on the pipeline's page, and none is shown as the run's one fit.
        // The fit views read the authoritative stage's fit, where the pipeline names one: no
        // other stage's result is shown as the run's fit.
        Err(_) if fit_artifacts > 1 && pipeline.is_some() => pipeline
            .as_deref()
            .and_then(|p| stage_of(p, p.authoritative_stage.as_deref()?))
            .and_then(|stage| stage.clone().into_marginal_fit().ok())
            .and_then(|fit| serde_json::to_value(&fit).ok())
            .and_then(|value| serde_json::from_value::<FitSummary>(value).ok()),
        Err(why) if fit_artifacts > 1 => {
            problems.push(format!("the bundle holds {why}"));
            None
        }
        Err(_) => None,
    };
    let uncertainty = artifact("parameter_uncertainty_report").and_then(|p| match read_value(&p) {
        Ok(value) => Some(UncertaintySummary::from_value(&value)),
        Err(e) => {
            problems.push(e);
            None
        }
    });
    // A `simulate` bundle's report is its `simulation_report` artifact, read only when its
    // schema is the simulation report's.
    let simulation = artifact("simulation_report").and_then(|p| match read_value(&p) {
        Ok(value)
            if value.get("schema_version").and_then(|s| s.as_str())
                == Some(SIMULATION_REPORT_SCHEMA) =>
        {
            match serde_json::from_value::<SimulationReport>(value) {
                Ok(report) => Some(report),
                Err(e) => {
                    problems.push(format!("{p}: {e}"));
                    None
                }
            }
        }
        Ok(_) => None,
        Err(e) => {
            problems.push(e);
            None
        }
    });
    // Every output-trace report the run holds (issue #327).
    let mut output_traces = Vec::new();
    for entry in manifest
        .artifacts
        .iter()
        .filter(|a| a.kind == "output_trace_report")
    {
        match read(&entry.path).and_then(|bytes| {
            serde_json::from_slice::<OutputTraceReport>(&bytes)
                .map(|report| (report, mantra_api::plot::bytes_digest(&bytes)))
                .map_err(|e| e.to_string())
        }) {
            Ok(trace) => output_traces.push(trace),
            Err(e) => problems.push(format!("{}: {e}", entry.path)),
        }
    }
    let diagnostics = artifact("population_diagnostics").and_then(|p| {
        match read_value(&p).and_then(|v| {
            serde_json::from_value::<PopulationDiagnostics>(v).map_err(|e| e.to_string())
        }) {
            Ok(report) => Some(report),
            Err(e) => {
                problems.push(format!("{p}: {e}"));
                None
            }
        }
    });
    Opened::Bundle(Box::new(BundleEntry {
        path: path.to_path_buf(),
        origin,
        data_cut: None,
        manifest,
        verification,
        model,
        events,
        fit,
        stage,
        pipeline,
        uncertainty,
        simulation,
        diagnostics,
        output_traces,
        problems,
    }))
}

fn open_model_events(model_path: &Path, events_path: &Path) -> Option<Opened> {
    let model_bytes = std::fs::read(model_path).ok()?;
    let loaded = mantra_api::model::load_model_package(&model_bytes).ok()?;
    let events_bytes = std::fs::read(events_path).ok()?;
    let events = mantra_api::data::load_event_document(&events_bytes).ok()?;
    let model = loaded.package;
    let compilation_notices = model
        .compile()
        .map(|plan| {
            plan.compilation_notices()
                .iter()
                .map(|n| n.reason.clone())
                .collect()
        })
        .unwrap_or_default();
    Some(Opened::ModelEvents(Box::new(ModelEventsEntry {
        model_path: model_path.to_path_buf(),
        events_path: events_path.to_path_buf(),
        model_semantic_hash: model.semantic_hash().ok(),
        model,
        events: events.document,
        compilation_notices,
    })))
}

fn open_file(path: &Path) -> Opened {
    match read_json(path) {
        Ok(value) => {
            if value.get("iterations").is_some() && value.get("objective").is_some() {
                match serde_json::from_value::<FitSummary>(value) {
                    Ok(fit) => Opened::FitOutput(Box::new(FitOutputEntry::new(path, fit))),
                    Err(e) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: format!("fit result: {e}"),
                    },
                }
            } else if value.get("schema_version").and_then(|s| s.as_str())
                == Some(bundle::RUN_BUNDLE_SCHEMA)
            {
                open_bundle(path.parent().unwrap_or(path))
            } else if value.get("schema_version").and_then(|s| s.as_str())
                == Some(SIMULATION_REPORT_SCHEMA)
            {
                match serde_json::from_value::<SimulationReport>(value) {
                    Ok(report) => Opened::Simulation(Box::new(SimulationEntry {
                        path: path.to_path_buf(),
                        report,
                    })),
                    Err(e) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: format!("simulation report: {e}"),
                    },
                }
            } else if value.get("schema_version").and_then(|s| s.as_str())
                == Some(DIAGNOSTICS_REPORT_SCHEMA)
            {
                match serde_json::from_value::<PopulationDiagnostics>(value) {
                    Ok(report) => Opened::Diagnostics(Box::new(DiagnosticsEntry {
                        path: path.to_path_buf(),
                        report,
                    })),
                    Err(e) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: format!("diagnostics report: {e}"),
                    },
                }
            } else if value
                .get("schema_version")
                .and_then(|s| s.as_str())
                .is_some_and(|s| s.starts_with("mantra.model-package/"))
            {
                open_model(path)
            } else if value.get("schema_version").and_then(|s| s.as_str())
                == Some(STAGE_RESULT_SCHEMA)
            {
                match serde_json::from_value::<StageResult>(value) {
                    Ok(stage) => Opened::Document(Box::new(DocumentEntry {
                        path: path.to_path_buf(),
                        body: DocumentBody::Stage(Box::new(stage)),
                    })),
                    Err(e) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: format!("stage result: {e}"),
                    },
                }
            } else if value.get("schema_version").and_then(|s| s.as_str())
                == Some(FIT_PIPELINE_RESULT_SCHEMA)
            {
                match serde_json::from_value::<PipelineResult>(value) {
                    Ok(pipeline) => Opened::Document(Box::new(DocumentEntry {
                        path: path.to_path_buf(),
                        body: DocumentBody::Pipeline(Box::new(pipeline)),
                    })),
                    Err(e) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason: format!("pipeline result: {e}"),
                    },
                }
            } else if let Some(schema) = value
                .get("schema_version")
                .and_then(|s| s.as_str())
                .filter(|s| crate::check::reads(s))
                .map(str::to_string)
            {
                match crate::check::read(&schema, value) {
                    Ok(check) => Opened::Document(Box::new(DocumentEntry {
                        path: path.to_path_buf(),
                        body: DocumentBody::Check(Box::new(check)),
                    })),
                    Err(reason) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason,
                    },
                }
            } else if value
                .get("schema_version")
                .and_then(|s| s.as_str())
                .is_some_and(|s| s.starts_with("mantra.plot-spec/"))
            {
                // The figure reader `mantra plot render` uses: a version or an extension it
                // does not draw is its refusal, by name.
                let read = std::fs::read(path)
                    .map_err(|e| format!("read {}: {e}", path.display()))
                    .and_then(|bytes| {
                        mantra_api::plot::read_figure(
                            &bytes,
                            mantra_api::plot_render::SUPPORTED_CAPABILITIES,
                        )
                        .map_err(|e| format!("figure: {e}"))
                    });
                match read {
                    Ok(figure) => Opened::Document(Box::new(DocumentEntry {
                        path: path.to_path_buf(),
                        body: DocumentBody::Figure(Box::new(figure)),
                    })),
                    Err(reason) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason,
                    },
                }
            } else if let Some(read) = crate::check::read_contract(path, value.clone()) {
                // A registered contract with no reader of its own here: a report, a request,
                // a record, shown by its own fields under the catalog's name for it.
                match read {
                    Ok(document) => Opened::Document(Box::new(DocumentEntry {
                        path: path.to_path_buf(),
                        body: DocumentBody::Check(Box::new(document)),
                    })),
                    Err(reason) => Opened::Invalid {
                        path: path.to_path_buf(),
                        reason,
                    },
                }
            } else {
                Opened::Invalid {
                    path: path.to_path_buf(),
                    reason: match value.get("schema_version").and_then(|s| s.as_str()) {
                        Some(schema) => format!("{schema} is not something the workspace opens on its own (a model needs its events file after it)"),
                        None => "not a fit result, a simulation or diagnostics report, a predictive-check summary, a figure, a bundle manifest or a progress stream".into(),
                    },
                }
            }
        }
        Err(reason) => Opened::Invalid {
            path: path.to_path_buf(),
            reason,
        },
    }
}

/// A model package on its own. One that loads against the grammar opens whether or not it
/// compiles (a model is built step by step); one that does not load is listed with the reason.
pub fn open_model(path: &Path) -> Opened {
    let invalid = |reason: String| Opened::Invalid {
        path: path.to_path_buf(),
        reason,
    };
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => return invalid(format!("read {}: {error}", path.display())),
    };
    match model_entry(path, &bytes) {
        Ok(entry) => Opened::Model(Box::new(entry)),
        Err(reason) => invalid(reason),
    }
}

/// The entry of a model package's bytes, as if read from `path`.
pub fn model_entry(path: &Path, bytes: &[u8]) -> Result<ModelEntry, String> {
    // A package that validates loads as every command loads it (older schema versions
    // migrated); one still being built is read as the authoring commands read it, against the
    // grammar alone.
    let model = match mantra_api::model::load_model_package(bytes) {
        Ok(loaded) => loaded.package,
        Err(_) => {
            let document =
                mantra_api::authoring::package_document(bytes, mantra_api::authoring::Gate::Load)
                    .map_err(|e| format!("model package: {e}"))?;
            serde_json::from_value(document).map_err(|e| format!("model package: {e}"))?
        }
    };
    let (compile_error, compilation_notices) = match model.compile() {
        Ok(plan) => (
            None,
            plan.compilation_notices()
                .iter()
                .map(|n| n.reason.clone())
                .collect(),
        ),
        Err(error) => (Some(error.to_string()), Vec::new()),
    };
    Ok(ModelEntry {
        path: path.to_path_buf(),
        model_semantic_hash: model.semantic_hash().ok(),
        model,
        compile_error,
        compilation_notices,
    })
}

fn open_progress(path: &Path, job_dir: Option<&Path>) -> Opened {
    let mut tail = ProgressTail::new(2_000);
    if let Err(error) = tail.read_from(path) {
        return Opened::Invalid {
            path: path.to_path_buf(),
            reason: format!("read progress: {error}"),
        };
    }
    let job = job_dir.map(|dir| (dir.to_path_buf(), JobFiles::read(dir)));
    if job.is_none() && tail.last_event.is_none() && !path.exists() {
        return Opened::Invalid {
            path: path.to_path_buf(),
            reason: "no such file".into(),
        };
    }
    let mut entry = ProgressEntry {
        path: path.to_path_buf(),
        tail,
        job,
        registration: None,
        ended_result: std::cell::OnceCell::new(),
        ended_stage: std::cell::OnceCell::new(),
    };
    entry.record_attempt();
    Opened::Progress(Box::new(entry))
}

impl ProgressEntry {
    /// Reads what the feed appended; true when something changed.
    pub fn poll(&mut self) -> bool {
        let consumed = self.tail.read_from(&self.path).unwrap_or(0);
        // An ended job's records are final: nothing is read again on a tick (`sync`,
        // `cancel` and `refresh` re-read on their own).
        let ended = self.job_state().is_some_and(|state| state.is_terminal());
        if let Some((dir, files)) = self.job.as_mut().filter(|_| !ended) {
            let fresh = JobFiles::read(dir);
            if job_state(&fresh) != job_state(files) {
                *files = fresh;
                self.record_attempt();
                return true;
            }
        }
        consumed > 0
    }

    /// Registers a project job that has ended as its project's attempt, unless it is recorded
    /// already: the supervisor writes the exit record first and registers after, and a reader
    /// that finds an exit record with no attempt registers it (`docs/project-contract.md`
    /// section 10), through the CLI's own `project record-attempt --job`. It runs on the read
    /// that finds the exit record, so the workspace never shows a project job ended while its
    /// attempt is missing (issue #358).
    fn record_attempt(&mut self) {
        let Some((dir, files)) = &self.job else {
            return;
        };
        let (Some(request), Some(_)) = (&files.request, &files.exit) else {
            return;
        };
        let Some(binding) = &request.project else {
            return;
        };
        if self.registration.is_some() {
            return;
        }
        let id = request.job_id.as_str().to_string();
        let recorded = Store::open(Path::new(&binding.root))
            .and_then(|store| store.attempt(&id))
            .is_ok_and(|attempt| attempt.execution.state != JobState::Unknown);
        self.registration = Some(if recorded {
            Ok(id)
        } else {
            let words = [
                "project",
                "record-attempt",
                "--project",
                &binding.root,
                "--job",
                &dir.display().to_string(),
            ]
            .map(str::to_string);
            crate::draft::run_cli(&words).map(|_| id)
        });
    }

    pub fn job_state(&self) -> Option<JobState> {
        self.job.as_ref().map(|(_, files)| job_state(files))
    }

    /// Re-reads the job's records now (after a cancel request, say).
    pub fn reread_job(&mut self) {
        if let Some((dir, files)) = &mut self.job {
            *files = JobFiles::read(dir);
        }
        self.ended_result = std::cell::OnceCell::new();
        self.ended_stage = std::cell::OnceCell::new();
        // A later poll sees no change of state: this read is the one that registers.
        self.record_attempt();
    }
}

/// A model's parameters as the views list them.
pub fn parameters_of(model: &mantra_api::model::ScientificModel) -> Vec<ParameterSummary> {
    serde_json::to_value(model)
        .ok()
        .and_then(|value| serde_json::from_value::<ModelSummary>(value).ok())
        .map(|summary| summary.parameters)
        .unwrap_or_default()
}

/// A pipeline stage's result, where the stage ran.
pub fn stage_of<'p>(pipeline: &'p PipelineResult, id: &str) -> Option<&'p StageResult> {
    pipeline
        .stages
        .iter()
        .find_map(|stage| match &stage.outcome {
            StageOutcome::Ran { result } if stage.stage_id == id => Some(result.as_ref()),
            StageOutcome::Ran { .. }
            | StageOutcome::Failed { .. }
            | StageOutcome::NotRun { .. } => None,
        })
}
