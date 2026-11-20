//! `mantra objective-decomposition` (issue #225, `docs/objective-decomposition.md`): reads an
//! evaluation, a fit, a stage or pipeline result, or a run bundle, and reports its objective
//! decomposed into each endpoint's conditional data term at the joint mode and the shared terms,
//! as tables or as `mantra.objective-decomposition-report/v1alpha1` JSON. With `--against` it
//! compares two inputs, aligning endpoints by their fingerprints and refusing inputs on different
//! data or under different objectives.

use super::Ctx;
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::engine::objective_decomposition::{
    DecompositionStatus, EndpointContribution, PopulationObjectiveDecomposition, SharedTerm,
    SharedTermKind, TermLevel, UnavailableReason,
};
use mantra_api::engine::EvaluationSource;
use mantra_api::fit::objective_trace::{
    FitObjectiveDecomposition, PointLabel, TraceKind, Transition, UnitDecomposition,
};
use mantra_api::{bundle, engine, fit, information};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

pub const OBJECTIVE_DECOMPOSITION_REPORT_SCHEMA: &str =
    "mantra.objective-decomposition-report/v1alpha1";

/// What kind of document an input was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    PopulationEvaluation,
    OccasionPopulationEvaluation,
    GroupModesEvaluation,
    FirstOrderEvaluation,
    FitResult,
    IterativeTwoStageResult,
    SaemResult,
    StageResult,
    PipelineResult,
}

/// One input as the report names it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputSummary {
    pub path: String,
    pub kind: InputKind,
    pub objective_name: String,
    /// The stage a stage or pipeline result's decomposition is read from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// The bundle the document was read from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<EvaluationSource>,
}

/// A fit's path, as the report gives it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathSummary {
    pub trace_kind: TraceKind,
    pub accepted_points: usize,
    pub transitions: Vec<Transition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_to_final: Option<Transition>,
}

/// One endpoint of the input against the endpoint of the other input with the same records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedEndpoint {
    pub endpoint: String,
    pub against_endpoint: String,
    /// The two endpoints score their records under different likelihood declarations.
    pub likelihood_differs: bool,
    pub data_nll: f64,
    pub against_data_nll: f64,
    /// `data_nll - against_data_nll`: negative where the input's term is lower.
    pub delta_nll: f64,
    pub delta_ofv: f64,
}

/// One shared term of either input against the other's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedShared {
    pub term: SharedTermKind,
    pub level: TermLevel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub against_nll: Option<f64>,
    /// Absent where only one input has the term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_nll: Option<f64>,
}

/// The input against `--against`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub against: InputSummary,
    /// The two inputs were evaluated under different model packages.
    pub model_differs: bool,
    /// The two inputs summed the same number of units with the same number of failures.
    pub same_units: bool,
    pub endpoints: Vec<ComparedEndpoint>,
    pub shared: Vec<ComparedShared>,
    pub total_nll: f64,
    pub against_total_nll: f64,
    /// `total_nll - against_total_nll`.
    pub delta_total_nll: f64,
    pub delta_total_ofv: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// The report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveDecompositionReport {
    pub schema_version: String,
    pub input: InputSummary,
    pub status: DecompositionStatus,
    /// The decomposition at the reported point (a fit's final point).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<PopulationObjectiveDecomposition>,
    /// Each unit's decomposition, as many as `--subjects` asks for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub units: Vec<UnitDecomposition>,
    pub units_total: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<Comparison>,
}

/// An input read and normalized.
struct Loaded {
    summary: InputSummary,
    status: DecompositionStatus,
    population: Option<PopulationObjectiveDecomposition>,
    units: Vec<UnitDecomposition>,
    path: Option<FitObjectiveDecomposition>,
}

fn unavailable(reason: UnavailableReason, detail: &str) -> DecompositionStatus {
    DecompositionStatus::Unavailable {
        reason,
        detail: detail.into(),
    }
}

/// The status a population decomposition gives, or that it is absent.
fn status_of(population: Option<&PopulationObjectiveDecomposition>) -> DecompositionStatus {
    match population {
        Some(p) => p.status.clone(),
        None => unavailable(
            UnavailableReason::NotRecorded,
            "the document carries no objective decomposition: it was written before one was \
             recorded, or by a path that records none",
        ),
    }
}

fn subject_units(evaluation: &engine::PopulationEvaluation) -> Vec<UnitDecomposition> {
    evaluation
        .subjects
        .iter()
        .filter_map(|s| {
            Some(UnitDecomposition {
                unit: s.subject.0.clone(),
                decomposition: s.objective_decomposition.as_deref()?.clone(),
            })
        })
        .collect()
}

fn summary(path: &Path, kind: InputKind, objective_name: &str) -> InputSummary {
    InputSummary {
        path: path.display().to_string(),
        kind,
        objective_name: objective_name.into(),
        stage: None,
        bundle_id: None,
        source: None,
    }
}

/// A fit's decomposition as an input: the final point's population and units.
fn from_fit_path(mut summary: InputSummary, path: Option<&FitObjectiveDecomposition>) -> Loaded {
    let Some(path) = path else {
        return Loaded {
            summary,
            status: status_of(None),
            population: None,
            units: Vec::new(),
            path: None,
        };
    };
    summary.source = path.source.clone();
    let final_point = path.final_point.as_ref();
    Loaded {
        status: match &path.status {
            DecompositionStatus::Available => status_of(final_point.map(|p| &p.population)),
            other => other.clone(),
        },
        population: final_point.map(|p| p.population.clone()),
        units: final_point.map(|p| p.units.clone()).unwrap_or_default(),
        path: Some(path.clone()),
        summary,
    }
}

fn from_stage(
    path: &Path,
    stage: &fit::stage::StageResult,
    stage_id: Option<String>,
) -> Result<Loaded> {
    use fit::stage::StagePayload;
    let name = stage.header.objective_name.as_str();
    let mut loaded = match &stage.payload {
        StagePayload::MarginalFit(result) => from_fit_path(
            summary(path, InputKind::StageResult, name),
            result.objective_decomposition.as_deref(),
        ),
        StagePayload::StructuredFit(result) => from_fit_path(
            summary(path, InputKind::StageResult, name),
            result.objective_decomposition(),
        ),
        StagePayload::IterativeTwoStage(result) => from_fit_path(
            summary(path, InputKind::StageResult, name),
            result.objective_decomposition.as_deref(),
        ),
        StagePayload::Saem(result) => from_fit_path(
            summary(path, InputKind::StageResult, name),
            result.objective_decomposition.as_deref(),
        ),
        // An importance-sampling estimate sums draws, not the terms a decomposition regroups;
        // an importance-sampling EM stage's objective is such an estimate (issue #304).
        // A posterior sample has no point whose objective a decomposition could regroup, and a
        // support distribution's objective is a sum over support points, not Laplace terms.
        StagePayload::ImportanceEvaluation(_)
        | StagePayload::ImportanceEm(_)
        | StagePayload::PosteriorSample(_)
        | StagePayload::SupportDistribution(_) => {
            from_fit_path(summary(path, InputKind::StageResult, name), None)
        }
        StagePayload::FirstOrderGaussian(result) => from_fit_path(
            summary(path, InputKind::StageResult, name),
            result.objective_decomposition.as_deref(),
        ),
    };
    loaded.summary.stage = stage_id;
    Ok(loaded)
}

/// Reads one input: a JSON document, or a run bundle directory.
fn load(path: &Path) -> Result<Loaded> {
    if path.is_dir() {
        return load_bundle(path);
    }
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    load_document(path, &bytes)
}

fn load_bundle(dir: &Path) -> Result<Loaded> {
    let report = bundle::verify_run_bundle(dir).map_err(anyhow::Error::msg)?;
    if !report.valid {
        bail!(
            "{} is not a valid run bundle: {}",
            dir.display(),
            report.errors.join("; ")
        );
    }
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(dir.join("manifest.json")).context("read the bundle's manifest")?,
    )?;
    let artifacts = manifest["artifacts"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let pick = |kind: &str| {
        artifacts
            .iter()
            .find(|a| a["kind"] == kind)
            .and_then(|a| a["path"].as_str().map(str::to_string))
    };
    // A pipeline's result (its authoritative or last stage), else a fit bundle's one fit
    // artifact, of either kind (#344), else a population evaluation.
    let is_fit = |a: &Value| {
        a["kind"] == bundle::FIT_ESTIMATES_KIND || a["kind"] == bundle::FIT_STAGE_RESULT_KIND
    };
    let file = if let Some(pipeline) = pick("fit_pipeline_result") {
        Some(pipeline)
    } else if artifacts.iter().any(is_fit) {
        let artifact = bundle::the_fit_artifact(
            &artifacts,
            |a| a["kind"].as_str().unwrap_or_default(),
            |a| a["path"].as_str().unwrap_or_default(),
        )
        .map_err(|why| anyhow!("the bundle {} holds {why}", dir.display()))?;
        artifact["path"].as_str().map(str::to_string)
    } else {
        pick("population_evaluation")
    }
    .ok_or_else(|| {
        anyhow!(
            "the bundle {} holds neither fit estimates nor a population evaluation",
            dir.display()
        )
    })?;
    let path = dir.join(file);
    let mut loaded = load_document(&path, &std::fs::read(&path)?)?;
    loaded.summary.bundle_id = Some(report.bundle_id);
    Ok(loaded)
}

fn load_document(path: &Path, bytes: &[u8]) -> Result<Loaded> {
    let value: Value =
        serde_json::from_slice(bytes).with_context(|| format!("{} is not JSON", path.display()))?;
    let schema = value["schema_version"].as_str().unwrap_or_default();
    if schema == fit::stage::STAGE_RESULT_SCHEMA {
        let stage: fit::stage::StageResult = serde_json::from_value(value)?;
        let id = stage.header.stage_id.clone();
        return from_stage(path, &stage, Some(id));
    }
    // By schema: `authoritative_stage` is left out of a pipeline that has none (issue #324).
    if schema == fit::pipeline::FIT_PIPELINE_RESULT_SCHEMA {
        let pipeline: fit::pipeline::PipelineResult = serde_json::from_value(value)?;
        let ran: Vec<(&str, &fit::stage::StageResult)> = pipeline
            .stages
            .iter()
            .filter_map(|s| match &s.outcome {
                fit::pipeline::StageOutcome::Ran { result } => {
                    Some((s.stage_id.as_str(), result.as_ref()))
                }
                _ => None,
            })
            .collect();
        let (id, stage) = match &pipeline.authoritative_stage {
            Some(id) => ran
                .iter()
                .find(|(stage, _)| stage == id)
                .copied()
                .ok_or_else(|| anyhow!("the authoritative stage {id} has no result"))?,
            None => *ran
                .last()
                .ok_or_else(|| anyhow!("the pipeline ran no stage"))?,
        };
        let mut loaded = from_stage(path, stage, Some(id.to_string()))?;
        loaded.summary.kind = InputKind::PipelineResult;
        return Ok(loaded);
    }
    if schema == information::FIRST_ORDER_EVALUATION_SCHEMA {
        let name = value["evaluation"]["objective_name"]
            .as_str()
            .unwrap_or("first-order Gaussian law");
        let mut summary = summary(path, InputKind::FirstOrderEvaluation, name);
        summary.source = serde_json::from_value(value["source"].clone()).ok();
        return Ok(Loaded {
            summary,
            status: unavailable(
                UnavailableReason::JointGaussianLaw,
                "the law's covariance couples each subject's records across endpoints",
            ),
            population: None,
            units: Vec::new(),
            path: None,
        });
    }
    if value.get("groups").is_some() && value.get("objective_name").is_none() {
        let evaluation: engine::group_occasion_population::GroupModesEvaluation =
            serde_json::from_value(value)?;
        let mut summary = summary(
            path,
            InputKind::GroupModesEvaluation,
            mantra_api::model::LAPLACE_CONTINUOUS_NAME,
        );
        summary.source = evaluation.source.clone();
        let population = evaluation.objective_decomposition.as_deref().cloned();
        return Ok(Loaded {
            summary,
            status: status_of(population.as_ref()),
            units: evaluation
                .groups
                .iter()
                .filter_map(|g| {
                    Some(UnitDecomposition {
                        unit: g.group_label.clone(),
                        decomposition: g.objective_decomposition.as_deref()?.clone(),
                    })
                })
                .collect(),
            population,
            path: None,
        });
    }
    if value.get("non_converged_subjects").is_some() {
        let evaluation: engine::occasion_population::OccasionPopulationEvaluation =
            serde_json::from_value(value)?;
        let mut summary = summary(
            path,
            InputKind::OccasionPopulationEvaluation,
            mantra_api::model::LAPLACE_CONTINUOUS_NAME,
        );
        summary.source = evaluation.source.clone();
        let population = evaluation.objective_decomposition.as_deref().cloned();
        let units = evaluation
            .subjects
            .iter()
            .filter_map(|outcome| match outcome {
                engine::occasion_population::OccasionSubjectOutcome::Evaluated(e) => {
                    Some(UnitDecomposition {
                        unit: e.subject.0.clone(),
                        decomposition: e.objective_decomposition.as_deref()?.clone(),
                    })
                }
                _ => None,
            })
            .collect();
        return Ok(Loaded {
            summary,
            status: status_of(population.as_ref()),
            population,
            units,
            path: None,
        });
    }
    if value.get("surrogate").is_some() && value.get("chains").is_some() {
        let result: fit::SaemFitResult = serde_json::from_value(value)?;
        return Ok(from_fit_path(
            summary(path, InputKind::SaemResult, &result.evaluator),
            result.objective_decomposition.as_deref(),
        ));
    }
    if value.get("surrogate").is_some() && value.get("rules").is_some() {
        let result: fit::iterative_two_stage::IterativeTwoStageFitResult =
            serde_json::from_value(value)?;
        return Ok(from_fit_path(
            summary(path, InputKind::IterativeTwoStageResult, &result.evaluator),
            result.objective_decomposition.as_deref(),
        ));
    }
    if value.get("iterations").is_some() {
        let result = fit::AnyFitResult::from_json(bytes).map_err(anyhow::Error::msg)?;
        let name = match &result {
            fit::AnyFitResult::SingleLevel(r) => r.population_evaluation.objective_name.clone(),
            _ => mantra_api::model::LAPLACE_CONTINUOUS_NAME.to_string(),
        };
        return Ok(from_fit_path(
            summary(path, InputKind::FitResult, &name),
            result.objective_decomposition(),
        ));
    }
    if value.get("objective_name").is_some() && value.get("subjects").is_some() {
        let evaluation: engine::PopulationEvaluation = serde_json::from_value(value)?;
        let mut summary = summary(
            path,
            InputKind::PopulationEvaluation,
            &evaluation.objective_name,
        );
        summary.source = evaluation.source.clone();
        let population = evaluation.objective_decomposition.as_deref().cloned();
        return Ok(Loaded {
            summary,
            status: status_of(population.as_ref()),
            units: subject_units(&evaluation),
            population,
            path: None,
        });
    }
    bail!(
        "{} is none of the documents objective-decomposition reads: a population evaluation \
         (`evaluate-population`), a fit result, a stage or pipeline result, or a run bundle",
        path.display()
    )
}

type SharedKey = (SharedTermKind, TermLevel, Option<usize>);

fn shared_key(term: &SharedTerm) -> SharedKey {
    (term.term, term.level, term.tier)
}

/// The input against the other, refused where the two are not on the same data under the same
/// objective.
fn compare(input: &Loaded, against: &Loaded) -> Result<Comparison> {
    let refuse = |why: String| -> Result<Comparison> {
        bail!(
            "{} cannot be compared with {}: {why}",
            input.summary.path,
            against.summary.path
        )
    };
    for side in [input, against] {
        if side.status != DecompositionStatus::Available {
            return refuse(format!(
                "{} has no available decomposition ({:?})",
                side.summary.path, side.status
            ));
        }
    }
    let (Some(a), Some(b)) = (&input.population, &against.population) else {
        return refuse("an input carries no population decomposition".into());
    };
    if input.summary.objective_name != against.summary.objective_name {
        return refuse(format!(
            "they are values of different objectives ({} and {})",
            input.summary.objective_name, against.summary.objective_name
        ));
    }
    let (Some(source_a), Some(source_b)) = (&input.summary.source, &against.summary.source) else {
        return refuse(
            "an input records no model hash or event fingerprint, so its data cannot be \
             identified"
                .into(),
        );
    };
    if source_a.event_fingerprint != source_b.event_fingerprint {
        return refuse(format!(
            "they were evaluated on different data (event fingerprints {} and {})",
            source_a.event_fingerprint, source_b.event_fingerprint
        ));
    }
    let (Some(total_a), Some(total_b)) = (a.total_nll, b.total_nll) else {
        return refuse("an input has no objective value".into());
    };
    let mut endpoints = Vec::new();
    let mut matched = vec![false; b.endpoints.len()];
    for endpoint in &a.endpoints {
        let Some(fingerprint) = &endpoint.fingerprint else {
            return refuse(format!(
                "endpoint {} carries no fingerprint, so its records cannot be identified",
                endpoint.endpoint.0
            ));
        };
        let candidates: Vec<(usize, &EndpointContribution)> = b
            .endpoints
            .iter()
            .enumerate()
            .filter(|(_, other)| {
                other
                    .fingerprint
                    .as_ref()
                    .is_some_and(|f| f.records_digest == fingerprint.records_digest)
            })
            .collect();
        let [(index, other)] = candidates.as_slice() else {
            return refuse(format!(
                "endpoint {} has {} counterpart(s) scoring the same records in {}",
                endpoint.endpoint.0,
                candidates.len(),
                against.summary.path
            ));
        };
        matched[*index] = true;
        let delta = endpoint.data_nll - other.data_nll;
        endpoints.push(ComparedEndpoint {
            endpoint: endpoint.endpoint.0.clone(),
            against_endpoint: other.endpoint.0.clone(),
            likelihood_differs: other.fingerprint.as_ref().map(|f| &f.likelihood_digest)
                != Some(&fingerprint.likelihood_digest),
            data_nll: endpoint.data_nll,
            against_data_nll: other.data_nll,
            delta_nll: delta,
            delta_ofv: 2.0 * delta,
        });
    }
    if let Some(unmatched) = matched.iter().position(|m| !m) {
        return refuse(format!(
            "endpoint {} of {} has no counterpart scoring the same records",
            b.endpoints[unmatched].endpoint.0, against.summary.path
        ));
    }
    let mut keys: Vec<SharedKey> = a.shared.iter().map(shared_key).collect();
    for key in b.shared.iter().map(shared_key) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let value = |terms: &[SharedTerm], key: SharedKey| {
        let mine: Vec<f64> = terms
            .iter()
            .filter(|t| shared_key(t) == key)
            .map(|t| t.nll)
            .collect();
        (!mine.is_empty()).then(|| mine.iter().sum::<f64>())
    };
    let shared = keys
        .into_iter()
        .map(|key| {
            let (nll, against_nll) = (value(&a.shared, key), value(&b.shared, key));
            ComparedShared {
                term: key.0,
                level: key.1,
                tier: key.2,
                nll,
                against_nll,
                delta_nll: nll.zip(against_nll).map(|(x, y)| x - y),
            }
        })
        .collect();
    let model_differs = source_a.model_hash != source_b.model_hash;
    let same_units = a.units_in_terms == b.units_in_terms && a.failed_subjects == b.failed_subjects;
    let mut notes = Vec::new();
    if model_differs {
        notes.push(
            "the two inputs were evaluated under different model packages: each endpoint term is \
             at its own model's joint mode"
                .into(),
        );
    }
    if !same_units {
        notes.push(format!(
            "the inputs summed different units ({} with {} failed, against {} with {} failed): \
             their totals are over different subjects",
            a.units_in_terms, a.failed_subjects, b.units_in_terms, b.failed_subjects
        ));
    }
    Ok(Comparison {
        against: against.summary.clone(),
        model_differs,
        same_units,
        endpoints,
        shared,
        total_nll: total_a,
        against_total_nll: total_b,
        delta_total_nll: total_a - total_b,
        delta_total_ofv: 2.0 * (total_a - total_b),
        notes,
    })
}

/// Builds the report of `input` (and `against`), with `subjects` units listed (`None`: all).
pub fn report(
    input: &Path,
    against: Option<&Path>,
    subjects: Option<usize>,
) -> Result<ObjectiveDecompositionReport> {
    let loaded = load(input)?;
    let comparison = match against {
        Some(other) => Some(compare(&loaded, &load(other)?)?),
        None => None,
    };
    let units_total = loaded.units.len();
    let units = match subjects {
        Some(n) => loaded.units.into_iter().take(n).collect(),
        None => loaded.units,
    };
    Ok(ObjectiveDecompositionReport {
        schema_version: OBJECTIVE_DECOMPOSITION_REPORT_SCHEMA.into(),
        input: loaded.summary,
        status: loaded.status,
        population: loaded.population,
        units,
        units_total,
        path: loaded.path.map(|p| PathSummary {
            trace_kind: p.trace_kind,
            accepted_points: p.accepted.len(),
            transitions: p.transitions,
            initial_to_final: p.initial_to_final,
        }),
        comparison,
    })
}

fn term_label(term: SharedTermKind, level: TermLevel, tier: Option<usize>) -> String {
    let term = serde_json::to_value(term)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    let level = serde_json::to_value(level)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default();
    match tier {
        Some(tier) => format!("{term} ({level}, tier {tier})"),
        None => format!("{term} ({level})"),
    }
}

fn point_label(label: PointLabel) -> String {
    match label {
        PointLabel::Initial => "initial".into(),
        PointLabel::Accepted { step } => format!("step {step}"),
        PointLabel::Final => "final".into(),
    }
}

/// A plain-text table: a header row and rows, each column padded to its widest cell.
fn table(out: &mut String, header: &[String], rows: &[Vec<String>]) {
    let mut widths: Vec<usize> = header.iter().map(String::len).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(cell.len());
        }
    }
    let line = |cells: &[String]| {
        cells
            .iter()
            .zip(&widths)
            .enumerate()
            .map(|(i, (cell, w))| {
                if i == 0 {
                    format!("{cell:<w$}")
                } else {
                    format!("{cell:>w$}")
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_string()
    };
    let _ = writeln!(out, "{}", line(header));
    for row in rows {
        let _ = writeln!(out, "{}", line(row));
    }
}

fn num(value: f64) -> String {
    format!("{value:.6}")
}

/// The report as tables. JSON (`--format json`) is the full-fidelity form.
pub fn render_text(report: &ObjectiveDecompositionReport) -> String {
    let mut out = String::new();
    let input = &report.input;
    let _ = writeln!(
        out,
        "Objective {} of {} ({}). Scale: negative log-likelihood (NLL); OFV = 2 NLL.",
        input.objective_name,
        input.path,
        serde_json::to_value(input.kind)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default()
    );
    let Some(population) = &report.population else {
        let _ = writeln!(out, "No decomposition: {:?}", report.status);
        return out;
    };
    if report.status != DecompositionStatus::Available {
        let _ = writeln!(out, "No decomposition: {:?}", report.status);
        return out;
    }
    let total = population.total_nll.map_or("undefined".to_string(), |t| {
        format!("{} (OFV {})", num(t), num(2.0 * t))
    });
    let _ = writeln!(
        out,
        "Total NLL {total}; {} unit(s) in the terms, {} of {} subject(s) failed.",
        population.units_in_terms, population.failed_subjects, population.total_subjects
    );
    let _ = writeln!(
        out,
        "Endpoint terms are each endpoint's conditional data NLL at the joint mode, not its own \
         marginal likelihood; shared terms are never divided among endpoints.\n"
    );
    let rows: Vec<Vec<String>> = population
        .endpoints
        .iter()
        .map(|e| {
            let r = &e.records;
            vec![
                e.endpoint.0.clone(),
                e.likelihood.clone(),
                format!(
                    "{}/{}/{}/{}/{}",
                    r.observed, r.censored, r.aggregate, r.missing, r.excluded
                ),
                r.scored.to_string(),
                e.failed_subject_records.map_or("-".into(), |f| {
                    (f.observed + f.censored + f.aggregate).to_string()
                }),
                num(e.data_nll),
                num(e.data_ofv),
            ]
        })
        .collect();
    table(
        &mut out,
        &[
            "Endpoint".into(),
            "Likelihood".into(),
            "Obs/Cens/Aggr/Miss/Excl".into(),
            "Scored".into(),
            "In failed subjects".into(),
            "Data NLL".into(),
            "Data OFV".into(),
        ],
        &rows,
    );
    out.push('\n');
    let rows: Vec<Vec<String>> = population
        .shared
        .iter()
        .map(|t| {
            let mut label = term_label(t.term, t.level, t.tier);
            if let Some(carrier) = t.carrier {
                let carrier = serde_json::to_value(carrier)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                label.push_str(&format!(" [{carrier}]"));
            }
            if let Some(nodes) = t.nodes_per_dimension {
                label.push_str(&format!(" [{nodes} nodes per dimension]"));
            }
            vec![label, t.blocks.to_string(), num(t.nll), num(t.ofv)]
        })
        .collect();
    table(
        &mut out,
        &[
            "Shared term (level)".into(),
            "Blocks".into(),
            "NLL".into(),
            "OFV".into(),
        ],
        &rows,
    );
    if let Some(r) = &population.reconciliation {
        let _ = writeln!(
            out,
            "\nTerms sum to {}; residual {:.3e} against the rounding bound {:.3e} ({}).",
            num(r.sum_of_terms),
            r.residual,
            r.tolerance,
            if r.within_tolerance {
                "within"
            } else {
                "EXCEEDED"
            }
        );
    }
    if !report.units.is_empty() {
        out.push('\n');
        let mut header = vec!["Unit".to_string(), "Total NLL".to_string()];
        header.extend(
            population
                .endpoints
                .iter()
                .map(|e| format!("{} NLL", e.endpoint.0)),
        );
        let shared_keys: Vec<SharedKey> = population.shared.iter().map(shared_key).collect();
        header.extend(
            shared_keys
                .iter()
                .map(|&(term, level, tier)| term_label(term, level, tier)),
        );
        let rows: Vec<Vec<String>> = report
            .units
            .iter()
            .map(|u| {
                let d = &u.decomposition;
                let mut row = vec![u.unit.clone(), num(d.objective_nll)];
                row.extend(d.endpoints.iter().map(|e| num(e.data_nll)));
                row.extend(shared_keys.iter().map(|&key| {
                    let mine: Vec<f64> = d
                        .shared
                        .iter()
                        .filter(|t| shared_key(t) == key)
                        .map(|t| t.nll)
                        .collect();
                    if mine.is_empty() {
                        "-".into()
                    } else {
                        num(mine.iter().sum())
                    }
                }));
                row
            })
            .collect();
        table(&mut out, &header, &rows);
        if report.units.len() < report.units_total {
            let _ = writeln!(
                out,
                "({} of {} units shown; --subjects all lists every one.)",
                report.units.len(),
                report.units_total
            );
        }
    }
    if let Some(path) = &report.path {
        out.push('\n');
        let _ = writeln!(
            out,
            "Path ({}): {} accepted point(s). Each change is after minus before; negative is an \
             improvement.",
            serde_json::to_value(path.trace_kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default(),
            path.accepted_points
        );
        let mut header = vec!["From".to_string(), "To".to_string(), "dNLL".to_string()];
        header.extend(
            population
                .endpoints
                .iter()
                .map(|e| format!("d {}", e.endpoint.0)),
        );
        let shared_keys: Vec<SharedKey> = population.shared.iter().map(shared_key).collect();
        header.extend(
            shared_keys
                .iter()
                .map(|&(term, level, tier)| format!("d {}", term_label(term, level, tier))),
        );
        header.push("Residual".into());
        let rows: Vec<Vec<String>> = path
            .transitions
            .iter()
            .chain(path.initial_to_final.iter())
            .map(|t| {
                let mut row = vec![point_label(t.from), point_label(t.to)];
                if !t.comparable {
                    row.push(format!(
                        "not comparable: {}",
                        t.reason.as_deref().unwrap_or("")
                    ));
                    return row;
                }
                row.push(num(t.delta_total_nll.unwrap_or(f64::NAN)));
                row.extend(t.endpoints.iter().map(|e| num(e.delta_nll)));
                row.extend(shared_keys.iter().map(|&(term, level, tier)| {
                    t.shared
                        .iter()
                        .find(|s| s.term == term && s.level == level && s.tier == tier)
                        .map_or("-".into(), |s| num(s.delta_nll))
                }));
                row.push(format!("{:.1e}", t.residual.unwrap_or(f64::NAN)));
                row
            })
            .collect();
        table(&mut out, &header, &rows);
    }
    if let Some(c) = &report.comparison {
        out.push('\n');
        let _ = writeln!(
            out,
            "Against {}: dNLL {} (dOFV {}), input minus against.",
            c.against.path,
            num(c.delta_total_nll),
            num(c.delta_total_ofv)
        );
        for note in &c.notes {
            let _ = writeln!(out, "Note: {note}.");
        }
        let rows: Vec<Vec<String>> = c
            .endpoints
            .iter()
            .map(|e| {
                vec![
                    if e.endpoint == e.against_endpoint {
                        e.endpoint.clone()
                    } else {
                        format!("{} / {}", e.endpoint, e.against_endpoint)
                    },
                    if e.likelihood_differs {
                        "differs".into()
                    } else {
                        "same".into()
                    },
                    num(e.data_nll),
                    num(e.against_data_nll),
                    num(e.delta_nll),
                ]
            })
            .collect();
        table(
            &mut out,
            &[
                "Endpoint".into(),
                "Likelihood".into(),
                "Data NLL".into(),
                "Against".into(),
                "dNLL".into(),
            ],
            &rows,
        );
        out.push('\n');
        let rows: Vec<Vec<String>> = c
            .shared
            .iter()
            .map(|s| {
                let show = |v: Option<f64>| v.map_or("-".into(), num);
                vec![
                    term_label(s.term, s.level, s.tier),
                    show(s.nll),
                    show(s.against_nll),
                    show(s.delta_nll),
                ]
            })
            .collect();
        table(
            &mut out,
            &[
                "Shared term (level)".into(),
                "NLL".into(),
                "Against".into(),
                "dNLL".into(),
            ],
            &rows,
        );
    }
    out
}

/// Runs the command.
pub(crate) fn run(
    ctx: &Ctx<'_>,
    input: &Path,
    against: Option<&Path>,
    format: &str,
    subjects: &str,
    output: Option<&Path>,
) -> Result<()> {
    let subjects = match subjects {
        "all" => None,
        n => Some(
            n.parse::<usize>()
                .map_err(|_| anyhow!("--subjects takes a count or `all`, got {n}"))?,
        ),
    };
    let report = report(input, against, subjects)?;
    match format {
        "json" => ctx.write_json(&report, output),
        _ => {
            let text = render_text(&report);
            match output {
                Some(path) => {
                    std::fs::write(path, &text)
                        .with_context(|| format!("write {}", path.display()))?;
                    Ok(())
                }
                None => {
                    ctx.frontend.stdout(text.trim_end());
                    Ok(())
                }
            }
        }
    }
}
