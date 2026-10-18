//! What the workspace opens, and how: through the existing APIs only. An artifact that does
//! not open is listed with its reason, never dropped, and an invalid bundle keeps its
//! verification errors beside whatever of it still reads.

use mantra_api::bundle::{self, RunBundleManifest, RunBundleVerificationReport};
use mantra_api::data::CanonicalEventDocument;
use mantra_api::engine::diagnostics::{PopulationDiagnostics, DIAGNOSTICS_REPORT_SCHEMA};
use mantra_api::engine::{SimulationReport, SIMULATION_REPORT_SCHEMA};
use mantra_api::jobs::{job_state, JobFiles, JobState, ProgressTail};
use mantra_api::model::ModelPackage;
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

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PredictionSummary {
    #[serde(default)]
    pub time: f64,
    #[serde(default)]
    pub prediction: f64,
    #[serde(default)]
    pub observation: Option<f64>,
    #[serde(default)]
    pub record_state: String,
    #[serde(default)]
    pub source_row: Option<u64>,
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
}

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
        if let Some(approximation) = &self.marginal_approximation {
            if let Some(nodes) = approximation
                .get("nodes_per_dimension")
                .and_then(|n| n.as_u64())
            {
                if nodes > 1 {
                    return format!("AdaptiveGaussHermiteContinuous (n = {nodes})");
                }
            }
        }
        self.population_evaluation
            .as_ref()
            .and_then(|p| p.objective_name.clone())
            .unwrap_or_else(|| "LaplaceContinuous".to_string())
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

#[derive(Debug)]
pub struct BundleEntry {
    pub path: PathBuf,
    pub manifest: RunBundleManifest,
    pub verification: RunBundleVerificationReport,
    pub model: Option<ModelPackage>,
    pub events: Option<CanonicalEventDocument>,
    pub fit: Option<FitSummary>,
    pub uncertainty: Option<UncertaintySummary>,
    /// A `simulate` bundle's report.
    pub simulation: Option<SimulationReport>,
    /// A `diagnostics` or `fit` bundle's population diagnostics.
    pub diagnostics: Option<PopulationDiagnostics>,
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

#[derive(Debug)]
pub struct FitOutputEntry {
    pub path: PathBuf,
    pub fit: FitSummary,
}

#[derive(Debug)]
pub struct ProgressEntry {
    pub path: PathBuf,
    pub tail: ProgressTail,
    /// The job directory the feed belongs to, where it is one.
    pub job: Option<(PathBuf, JobFiles)>,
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

#[derive(Debug)]
pub enum Opened {
    Bundle(Box<BundleEntry>),
    ModelEvents(Box<ModelEventsEntry>),
    FitOutput(Box<FitOutputEntry>),
    Simulation(Box<SimulationEntry>),
    Diagnostics(Box<DiagnosticsEntry>),
    Progress(Box<ProgressEntry>),
    Invalid { path: PathBuf, reason: String },
}

impl Opened {
    /// The short name a list shows.
    pub fn name(&self) -> String {
        match self {
            Self::Bundle(b) => b.manifest.bundle_id.clone(),
            Self::ModelEvents(m) => file_name(&m.model_path),
            Self::FitOutput(f) => file_name(&f.path),
            Self::Simulation(s) => file_name(&s.path),
            Self::Diagnostics(d) => file_name(&d.path),
            Self::Progress(p) => match &p.job {
                Some((dir, _)) => file_name(dir),
                None => file_name(&p.path),
            },
            Self::Invalid { path, .. } => file_name(path),
        }
    }

    pub fn kind_word(&self) -> &'static str {
        match self {
            Self::Bundle(_) => "bundle",
            Self::ModelEvents(_) => "model + events",
            Self::FitOutput(_) => "fit output",
            Self::Simulation(_) => "simulation report",
            Self::Diagnostics(_) => "diagnostics report",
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
            Self::ModelEvents(m) => &m.model_path,
            Self::FitOutput(f) => &f.path,
            Self::Simulation(s) => &s.path,
            Self::Diagnostics(d) => &d.path,
            Self::Progress(p) => &p.path,
            Self::Invalid { path, .. } => path,
        }
    }

    /// The command that made it, where one is recorded.
    pub fn command(&self) -> String {
        match self {
            Self::Bundle(b) => b.manifest.command.clone(),
            Self::ModelEvents(_) => "open".into(),
            Self::FitOutput(f) => f.fit.optimizer.clone().unwrap_or_else(|| "fit".into()),
            Self::Simulation(_) => "simulate".into(),
            Self::Diagnostics(_) => "diagnostics".into(),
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
            Self::ModelEvents(_) => "opened".into(),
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
            _ => None,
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

fn open_directory(path: &Path) -> Vec<Opened> {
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
    let mut problems = Vec::new();
    let model = std::fs::read(path.join(&manifest.model.path))
        .map_err(|e| e.to_string())
        .and_then(|bytes| {
            mantra_api::model::load_model_package(&bytes)
                .map(|r| r.package)
                .map_err(|e| e.to_string())
        })
        .map_err(|e| problems.push(format!("{}: {e}", manifest.model.path)))
        .ok();
    let events = std::fs::read(path.join(&manifest.events.path))
        .map_err(|e| e.to_string())
        .and_then(|bytes| {
            mantra_api::data::load_event_document(&bytes)
                .map(|r| r.document)
                .map_err(|e| e.to_string())
        })
        .map_err(|e| problems.push(format!("{}: {e}", manifest.events.path)))
        .ok();
    let artifact = |kind: &str| {
        manifest
            .artifacts
            .iter()
            .find(|a| a.kind == kind)
            .map(|a| path.join(&a.path))
    };
    let fit = artifact("fit_estimates").and_then(|p| {
        match read_json(&p)
            .and_then(|v| serde_json::from_value::<FitSummary>(v).map_err(|e| e.to_string()))
        {
            Ok(fit) => Some(fit),
            Err(e) => {
                problems.push(e);
                None
            }
        }
    });
    let uncertainty = artifact("parameter_uncertainty_report").and_then(|p| match read_json(&p) {
        Ok(value) => Some(UncertaintySummary::from_value(&value)),
        Err(e) => {
            problems.push(e);
            None
        }
    });
    // A `simulate` bundle's report is its `report` artifact; any other command's `report`
    // artifact is left alone by its schema.
    let simulation = artifact("report").and_then(|p| match read_json(&p) {
        Ok(value)
            if value.get("schema_version").and_then(|s| s.as_str())
                == Some(SIMULATION_REPORT_SCHEMA) =>
        {
            match serde_json::from_value::<SimulationReport>(value) {
                Ok(report) => Some(report),
                Err(e) => {
                    problems.push(format!("{}: {e}", p.display()));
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
    let diagnostics = artifact("population_diagnostics").and_then(|p| {
        match read_json(&p).and_then(|v| {
            serde_json::from_value::<PopulationDiagnostics>(v).map_err(|e| e.to_string())
        }) {
            Ok(report) => Some(report),
            Err(e) => {
                problems.push(format!("{}: {e}", p.display()));
                None
            }
        }
    });
    Opened::Bundle(Box::new(BundleEntry {
        path: path.to_path_buf(),
        manifest,
        verification,
        model,
        events,
        fit,
        uncertainty,
        simulation,
        diagnostics,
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
                    Ok(fit) => Opened::FitOutput(Box::new(FitOutputEntry {
                        path: path.to_path_buf(),
                        fit,
                    })),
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
            } else {
                Opened::Invalid {
                    path: path.to_path_buf(),
                    reason: match value.get("schema_version").and_then(|s| s.as_str()) {
                        Some(schema) => format!("{schema} is not something the workspace opens on its own (a model needs its events file after it)"),
                        None => "not a fit result, a simulation or diagnostics report, a bundle manifest or a progress stream".into(),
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
    Opened::Progress(Box::new(ProgressEntry {
        path: path.to_path_buf(),
        tail,
        job,
    }))
}

impl ProgressEntry {
    /// Reads what the feed appended; true when something changed.
    pub fn poll(&mut self) -> bool {
        let consumed = self.tail.read_from(&self.path).unwrap_or(0);
        if let Some((dir, files)) = &mut self.job {
            let fresh = JobFiles::read(dir);
            if job_state(&fresh) != job_state(files) {
                *files = fresh;
                return true;
            }
        }
        consumed > 0
    }

    pub fn job_state(&self) -> Option<JobState> {
        self.job.as_ref().map(|(_, files)| job_state(files))
    }

    /// Re-reads the job's records now (after a cancel request, say).
    pub fn reread_job(&mut self) {
        if let Some((dir, files)) = &mut self.job {
            *files = JobFiles::read(dir);
        }
    }
}
