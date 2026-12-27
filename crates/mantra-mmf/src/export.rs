//! The packet: `mantra.mmf-export-manifest/v1alpha1` and the directory it lists. Building freezes
//! the exact bytes an assessment read, with two renderings of it; verifying reads the directory
//! alone, checks every byte, and computes the assessment and the renderings again.

use crate::assess::{
    assessed_package, bundle_manifests, completed, document_bytes, Inputs, Recorded, ENGINE_VERSION,
};
use crate::assessment::{EvidenceSource, MmfAssessment, OutcomeCounts, WithheldItem};
use crate::evidence::{FileSet, Payload};
use crate::render;
use crate::request::plain_id;
use mantra_interop::bundle::{
    compute_sha256, publish_directory_atomically, relative_files, write_file_with_parents,
};
use mantra_project::run_record::safe_relative_path;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const MMF_EXPORT_MANIFEST_SCHEMA: &str = "mantra.mmf-export-manifest/v1alpha1";

pub const MANIFEST_FILE: &str = "manifest.json";
const REQUEST: &str = "request.json";
const PLAN: &str = "evidence-plan.json";
const ASSESSMENT: &str = "assessment.json";
const RESULT: &str = "assessment-result.json";
const SUPERSEDED_PLAN: &str = "history/superseded-plan.json";
const PREVIOUS: &str = "history/previous-assessment.json";
const REPORT: &str = "report/model-analysis-report.md";
const ORIENTATION: &str = "report/orientation.md";

/// What the packet is not, in the packet itself.
pub const NOTICE: &str = "A draft evidence packet assembled by software for people to review. It is not a submission or an eCTD sequence, and it records no regulatory decision.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExportRole {
    Request,
    EvidencePlan,
    /// The assessment as its author wrote it.
    Assessment,
    /// The same with its result.
    AssessmentResult,
    SupersededPlan,
    PreviousAssessment,
    ModelAnalysisReport,
    Orientation,
    Evidence,
    Data,
    SupportingFile,
}

impl ExportRole {
    pub fn words(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::EvidencePlan => "evidence plan",
            Self::Assessment => "assessment as written",
            Self::AssessmentResult => "assessment with its result (the ledger)",
            Self::SupersededPlan => "superseded evidence plan",
            Self::PreviousAssessment => "previous assessment",
            Self::ModelAnalysisReport => "draft model analysis report",
            Self::Orientation => "orientation",
            Self::Evidence => "evidence",
            Self::Data => "dataset",
            Self::SupportingFile => "supporting file",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Disposition {
    Included,
    /// The file is not in the packet; its digest and size are what the assessment read.
    Withheld {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportedFile {
    pub path: String,
    pub role: ExportRole,
    /// The evidence, data or supporting file it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    pub sha256: String,
    pub size_bytes: u64,
    pub disposition: Disposition,
}

impl ExportedFile {
    pub fn included(&self) -> bool {
        match self.disposition {
            Disposition::Included => true,
            Disposition::Withheld { .. } => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Disclosure {
    /// Every file the assessment read is in the packet.
    Full,
    /// At least one is withheld or was never supplied.
    Restricted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotReproducible {
    pub item: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "MANTRA Model Master File export manifest")]
pub struct MmfExportManifest {
    /// Always `mantra.mmf-export-manifest/v1alpha1`.
    pub schema_version: String,
    pub request_id: String,
    pub title: String,
    /// What this packet is not.
    pub notice: String,
    pub built_with: String,
    pub request_sha256: String,
    pub plan_sha256: String,
    pub claims_sha256: String,
    pub counts: OutcomeCounts,
    pub disclosure: Disclosure,
    /// Every file but this one, withheld files too.
    pub files: Vec<ExportedFile>,
    /// What a reader cannot make again from this packet, and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_reproducible: Vec<NotReproducible>,
    /// Included files computed from a withheld dataset. They may still hold values of its subjects;
    /// withholding a dataset does not redact its results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from_withheld_data: Vec<String>,
}

struct Entry {
    file: ExportedFile,
    bytes: Vec<u8>,
}

/// A file's reason for being withheld, by the item it belongs to or by its exact bytes.
struct Withheld {
    evidence: BTreeMap<String, String>,
    files: BTreeMap<String, String>,
    digests: BTreeMap<String, String>,
    data: BTreeSet<String>,
}

impl Withheld {
    fn of(inputs: &Inputs) -> Self {
        let mut withheld = Self {
            evidence: BTreeMap::new(),
            files: BTreeMap::new(),
            digests: BTreeMap::new(),
            data: BTreeSet::new(),
        };
        for withholding in &inputs.assessment.withheld {
            let reason = withholding.reason.clone();
            match &withholding.item {
                WithheldItem::Evidence { id } => {
                    withheld.evidence.insert(id.clone(), reason);
                }
                WithheldItem::SupportingFile { id } => {
                    // Its bytes are withheld under any other name too.
                    if let Some((_, bytes)) = inputs.supporting_files.get(id) {
                        withheld
                            .digests
                            .insert(compute_sha256(bytes), reason.clone());
                    }
                    withheld.files.insert(id.clone(), reason);
                }
                WithheldItem::Data { id } => {
                    for pin in inputs.request.subject.data.iter().filter(|d| d.id == *id) {
                        withheld.digests.insert(pin.sha256.clone(), reason.clone());
                        withheld.data.insert(id.clone());
                    }
                }
            }
        }
        withheld
    }

    fn reason(&self, role: ExportRole, item: Option<&str>, sha256: &str) -> Option<String> {
        let by_item = match role {
            ExportRole::Evidence => item.and_then(|id| self.evidence.get(id)),
            ExportRole::SupportingFile => item.and_then(|id| self.files.get(id)),
            ExportRole::Data
            | ExportRole::Request
            | ExportRole::EvidencePlan
            | ExportRole::Assessment
            | ExportRole::AssessmentResult
            | ExportRole::SupersededPlan
            | ExportRole::PreviousAssessment
            | ExportRole::ModelAnalysisReport
            | ExportRole::Orientation => None,
        };
        by_item.or_else(|| self.digests.get(sha256)).cloned()
    }
}

/// Builds the packet in `dir`, whole or not at all. An existing directory is refused.
pub fn build(inputs: &Inputs, dir: &Path) -> Result<MmfExportManifest, String> {
    let document = completed(inputs)?;
    let result = document
        .result
        .as_ref()
        .ok_or("the assessment has no result")?;
    let withheld = Withheld::of(inputs);
    let mut entries = Vec::new();
    let mut add = |path: String, role, item: Option<&str>, bytes: &[u8]| -> Result<(), String> {
        safe_relative_path(&path).map_err(|why| format!("`{path}` {why}"))?;
        let sha256 = compute_sha256(bytes);
        let disposition = match withheld.reason(role, item, &sha256) {
            Some(reason) => Disposition::Withheld { reason },
            None => Disposition::Included,
        };
        entries.push(Entry {
            file: ExportedFile {
                path,
                role,
                item: item.map(str::to_string),
                sha256,
                size_bytes: bytes.len() as u64,
                disposition,
            },
            bytes: bytes.to_vec(),
        });
        Ok(())
    };
    add(
        REQUEST.into(),
        ExportRole::Request,
        None,
        &inputs.request_bytes,
    )?;
    add(
        PLAN.into(),
        ExportRole::EvidencePlan,
        None,
        &inputs.plan_bytes,
    )?;
    add(
        ASSESSMENT.into(),
        ExportRole::Assessment,
        None,
        &inputs.assessment_bytes,
    )?;
    add(
        RESULT.into(),
        ExportRole::AssessmentResult,
        None,
        &document_bytes(&document)?,
    )?;
    if let Some(bytes) = &inputs.superseded_plan {
        add(
            SUPERSEDED_PLAN.into(),
            ExportRole::SupersededPlan,
            None,
            bytes,
        )?;
    }
    if let Some(bytes) = &inputs.previous {
        add(PREVIOUS.into(), ExportRole::PreviousAssessment, None, bytes)?;
    }
    for (id, payload) in &inputs.payloads {
        if let Payload::Files(files) = payload {
            for (path, bytes) in files {
                add(
                    format!("evidence/{id}/{path}"),
                    ExportRole::Evidence,
                    Some(id),
                    bytes,
                )?;
            }
        }
    }
    for (id, bytes) in &inputs.datasets {
        add(
            format!("data/{id}.events.json"),
            ExportRole::Data,
            Some(id),
            bytes,
        )?;
    }
    for (id, (name, bytes)) in &inputs.supporting_files {
        add(
            format!("files/{id}/{name}"),
            ExportRole::SupportingFile,
            Some(id),
            bytes,
        )?;
    }
    let report = render::model_analysis_report(&inputs.request, &inputs.plan, &document)?;
    add(
        REPORT.into(),
        ExportRole::ModelAnalysisReport,
        None,
        report.as_bytes(),
    )?;

    let absent = inputs
        .assessment
        .evidence
        .iter()
        .any(|e| !matches!(inputs.payloads.get(&e.evidence), Some(Payload::Files(_))))
        || result.data.iter().any(|d| !d.read);
    let restricted = absent || entries.iter().any(|e| !e.file.included());
    let mut manifest = MmfExportManifest {
        schema_version: MMF_EXPORT_MANIFEST_SCHEMA.into(),
        request_id: inputs.request.request_id.clone(),
        title: inputs.request.title.clone(),
        notice: NOTICE.into(),
        built_with: ENGINE_VERSION.into(),
        request_sha256: result.request_sha256.clone(),
        plan_sha256: result.plan_sha256.clone(),
        claims_sha256: result.claims_sha256.clone(),
        counts: result.counts,
        disclosure: if restricted {
            Disclosure::Restricted
        } else {
            Disclosure::Full
        },
        files: entries.iter().map(|e| e.file.clone()).collect(),
        not_reproducible: not_reproducible(inputs, &entries),
        derived_from_withheld_data: derived_from_withheld(inputs, &withheld, &entries),
    };
    let orientation =
        render::orientation(&inputs.request, &inputs.plan, &document, &manifest)?.into_bytes();
    let file = ExportedFile {
        path: ORIENTATION.into(),
        role: ExportRole::Orientation,
        item: None,
        sha256: compute_sha256(&orientation),
        size_bytes: orientation.len() as u64,
        disposition: Disposition::Included,
    };
    manifest.files.push(file.clone());
    entries.push(Entry {
        file,
        bytes: orientation,
    });
    let bytes = document_bytes(&manifest)?;
    publish_directory_atomically(dir, false, |staging| {
        for entry in entries.iter().filter(|e| e.file.included()) {
            write_file_with_parents(&staging.join(&entry.file.path), &entry.bytes)?;
        }
        write_file_with_parents(&staging.join(MANIFEST_FILE), &bytes)
    })
    .map_err(|e| e.to_string())?;
    Ok(manifest)
}

fn not_reproducible(inputs: &Inputs, entries: &[Entry]) -> Vec<NotReproducible> {
    let mut out = Vec::new();
    for supplied in &inputs.assessment.evidence {
        let id = &supplied.evidence;
        let withheld = entries
            .iter()
            .filter(|e| e.file.role == ExportRole::Evidence && e.file.item.as_ref() == Some(id))
            .filter(|e| !e.file.included())
            .count();
        let planned_command = inputs
            .plan
            .planned(id)
            .is_some_and(|planned| planned.command.is_some());
        let reason = match inputs.payloads.get(id) {
            Some(Payload::None) => "an external reference; its payload was never supplied".into(),
            Some(Payload::Unavailable(why)) => format!("its payload could not be read: {why}"),
            None => "its payload was not read".into(),
            Some(Payload::Files(_)) if withheld > 0 => {
                format!("{withheld} of its files are withheld")
            }
            Some(Payload::Files(files))
                if !files.contains_key("manifest.json") && !planned_command =>
            {
                "a document that records no command, and the plan states none".into()
            }
            Some(Payload::Files(_)) => continue,
        };
        out.push(NotReproducible {
            item: format!("evidence {id}"),
            reason,
        });
    }
    out
}

fn derived_from_withheld(inputs: &Inputs, withheld: &Withheld, entries: &[Entry]) -> Vec<String> {
    let digests: BTreeSet<&str> = inputs
        .request
        .subject
        .data
        .iter()
        .filter(|d| withheld.data.contains(&d.id))
        .map(|d| d.sha256.as_str())
        .collect();
    let mut derived = BTreeSet::new();
    for (id, payload) in &inputs.payloads {
        let one = BTreeMap::from([(id.clone(), payload.clone())]);
        for (_, manifest) in bundle_manifests(&one) {
            if digests.contains(manifest.events.sha256.as_str()) {
                derived.extend(
                    manifest
                        .artifacts
                        .iter()
                        .map(|a| format!("evidence/{id}/{}", a.path)),
                );
            }
        }
    }
    entries
        .iter()
        .filter(|e| e.file.included() && derived.contains(&e.file.path))
        .map(|e| e.file.path.clone())
        .collect()
}

/// What a verification found. Not an artifact of the packet, and not a judgement of its claims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerificationReport {
    /// Whether the packet is the one its manifest describes.
    pub valid: bool,
    pub manifest_sha256: String,
    pub claims_sha256: Option<String>,
    pub files_checked: usize,
    pub files_withheld: usize,
    pub disclosure: Option<Disclosure>,
    /// Whether the assessment and both renderings were computed again and compared.
    pub recomputed: bool,
    /// What could not be computed again, because its bytes are not in the packet.
    pub taken_as_recorded: Vec<String>,
    pub errors: Vec<String>,
}

/// Verifies a packet from its own directory: no project, network or clock. `expect` pins the
/// manifest itself, which nothing inside the packet can.
pub fn verify(dir: &Path, expect: Option<&str>) -> Result<VerificationReport, String> {
    let path = dir.join(MANIFEST_FILE);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut report = VerificationReport {
        valid: false,
        manifest_sha256: compute_sha256(&bytes),
        claims_sha256: None,
        files_checked: 0,
        files_withheld: 0,
        disclosure: None,
        recomputed: false,
        taken_as_recorded: Vec::new(),
        errors: Vec::new(),
    };
    if let Some(expected) = expect {
        if expected.trim_start_matches("sha256:") != report.manifest_sha256 {
            report.errors.push(format!(
                "the manifest has sha256 {}, not the {expected} expected",
                report.manifest_sha256
            ));
        }
    }
    let manifest: MmfExportManifest = match serde_json::from_slice(&bytes) {
        Ok(manifest) => manifest,
        Err(error) => {
            report.errors.push(format!("{MANIFEST_FILE}: {error}"));
            return Ok(report);
        }
    };
    if manifest.schema_version != MMF_EXPORT_MANIFEST_SCHEMA {
        report.errors.push(format!(
            "schema version `{}` is not {MMF_EXPORT_MANIFEST_SCHEMA}",
            manifest.schema_version
        ));
        return Ok(report);
    }
    report.claims_sha256 = Some(manifest.claims_sha256.clone());
    report.disclosure = Some(manifest.disclosure);
    let files = check_files(dir, &manifest, &mut report);
    // Nothing is computed from bytes that are not the packet's.
    if report.errors.is_empty() {
        if let Err(error) = recompute(&manifest, &files, &mut report) {
            report
                .errors
                .push(format!("the assessment cannot be computed again: {error}"));
        }
    }
    report.valid = report.errors.is_empty();
    Ok(report)
}

fn check_files(
    dir: &Path,
    manifest: &MmfExportManifest,
    report: &mut VerificationReport,
) -> FileSet {
    let mut files = FileSet::new();
    let mut listed = BTreeSet::from([MANIFEST_FILE.to_string()]);
    for file in &manifest.files {
        let path = &file.path;
        if let Err(why) = safe_relative_path(path) {
            report
                .errors
                .push(format!("unsafe path `{path}`: it {why}"));
            continue;
        }
        if !listed.insert(path.clone()) {
            report.errors.push(format!("`{path}` is listed twice"));
            continue;
        }
        if !file.included() {
            report.files_withheld += 1;
            if dir.join(path).symlink_metadata().is_ok() {
                report.errors.push(format!(
                    "`{path}` is listed as withheld and is in the packet"
                ));
            }
            continue;
        }
        if let Some(link) = first_link(dir, path) {
            report
                .errors
                .push(format!("unsafe path `{path}`: `{link}` is a link"));
            continue;
        }
        let bytes = match std::fs::read(dir.join(path)) {
            Ok(bytes) => bytes,
            Err(error) => {
                report
                    .errors
                    .push(format!("missing file `{path}`: {error}"));
                continue;
            }
        };
        report.files_checked += 1;
        let found = compute_sha256(&bytes);
        if found != file.sha256 || bytes.len() as u64 != file.size_bytes {
            report.errors.push(format!(
                "`{path}` has sha256 {found} and {} bytes, not the {} and {} listed",
                bytes.len(),
                file.sha256,
                file.size_bytes
            ));
            continue;
        }
        files.insert(path.clone(), bytes);
    }
    match relative_files(dir) {
        Ok(found) => {
            for path in found.into_iter().filter(|path| !listed.contains(path)) {
                report
                    .errors
                    .push(format!("`{path}` is in the packet and not in its manifest"));
            }
        }
        Err(error) => report
            .errors
            .push(format!("the packet cannot be listed: {error}")),
    }
    files
}

/// The first component of `path` under `dir` that is a symbolic link.
fn first_link(dir: &Path, path: &str) -> Option<String> {
    let mut at = dir.to_path_buf();
    path.split('/').find_map(|part| {
        at.push(part);
        at.symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink())
            .then(|| part.to_string())
    })
}

/// The assessment's inputs from the packet's own files.
fn packet_inputs(
    manifest: &MmfExportManifest,
    files: &FileSet,
) -> Result<(Inputs, MmfAssessment), String> {
    let need = |path: &str| {
        files
            .get(path)
            .ok_or_else(|| format!("the packet has no `{path}`"))
    };
    let mut inputs = Inputs::new(
        need(REQUEST)?.clone(),
        need(PLAN)?.clone(),
        Some(need(ASSESSMENT)?),
    )?;
    let recorded: MmfAssessment =
        serde_json::from_slice(need(RESULT)?).map_err(|e| format!("{RESULT}: {e}"))?;
    let result = recorded
        .result
        .clone()
        .ok_or_else(|| format!("`{RESULT}` holds no result"))?;
    inputs.superseded_plan = files.get(SUPERSEDED_PLAN).cloned();
    inputs.previous = files.get(PREVIOUS).cloned();
    let mut kept = Recorded {
        result,
        evidence: BTreeSet::new(),
        data: BTreeSet::new(),
        artifacts: BTreeMap::new(),
    };
    let fully_withheld: BTreeSet<&str> = inputs
        .assessment
        .withheld
        .iter()
        .filter_map(|w| match &w.item {
            WithheldItem::Evidence { id } => Some(id.as_str()),
            WithheldItem::Data { .. } | WithheldItem::SupportingFile { .. } => None,
        })
        .collect();
    for supplied in &inputs.assessment.evidence {
        let id = &supplied.evidence;
        plain_id("evidence", id)?;
        let prefix = format!("evidence/{id}/");
        let held: FileSet = files
            .iter()
            .filter_map(|(path, bytes)| Some((path.strip_prefix(&prefix)?.into(), bytes.clone())))
            .collect();
        let reference = match &supplied.source {
            EvidenceSource::Reference { .. } => true,
            EvidenceSource::RunBundle { .. }
            | EvidenceSource::ProjectAttempt { .. }
            | EvidenceSource::Document { .. } => false,
        };
        // A withheld or unreadable payload, or a document withheld as a dataset's bytes.
        if fully_withheld.contains(id.as_str()) || (held.is_empty() && !reference) {
            kept.evidence.insert(id.clone());
            for file in &manifest.files {
                if file.role == ExportRole::Evidence && file.item.as_ref() == Some(id) {
                    kept.artifacts.insert(file.sha256.clone(), id.clone());
                }
            }
        }
        let payload = if reference {
            Payload::None
        } else {
            Payload::Files(held)
        };
        inputs.payloads.insert(id.clone(), payload);
    }
    for dataset in &inputs.assessment.datasets {
        if let Some(bytes) = files.get(&format!("data/{}.events.json", dataset.data)) {
            inputs.datasets.insert(dataset.data.clone(), bytes.clone());
        }
    }
    let present: BTreeSet<String> = files.values().map(|b| compute_sha256(b)).collect();
    kept.data = inputs
        .request
        .subject
        .data
        .iter()
        .filter(|d| !present.contains(&d.sha256))
        .filter(|d| manifest.files.iter().any(|f| f.sha256 == d.sha256))
        .map(|d| d.id.clone())
        .collect();
    // The assessed model names a lone endpoint; without it a dataset is described differently.
    if !kept.evidence.is_empty() && assessed_package(&inputs).is_none() {
        kept.data = inputs
            .request
            .subject
            .data
            .iter()
            .map(|d| d.id.clone())
            .collect();
    }
    inputs.recorded = Some(kept);
    Ok((inputs, recorded))
}

fn recompute(
    manifest: &MmfExportManifest,
    files: &FileSet,
    report: &mut VerificationReport,
) -> Result<(), String> {
    let (inputs, recorded) = packet_inputs(manifest, files)?;
    let result = recorded
        .result
        .as_ref()
        .ok_or("the packet holds no result")?;
    if result.assessed_with != ENGINE_VERSION {
        report.taken_as_recorded.push(format!(
            "every claim and both renderings: the packet was assessed with version {}, and this is {ENGINE_VERSION}",
            result.assessed_with
        ));
        return Ok(());
    }
    if let Some(kept) = &inputs.recorded {
        report
            .taken_as_recorded
            .extend(kept.evidence.iter().map(|id| format!("evidence {id}")));
        report
            .taken_as_recorded
            .extend(kept.data.iter().map(|id| format!("data {id}")));
    }
    let document = completed(&inputs)?;
    let fresh = document.result.as_ref().ok_or("no result")?;
    let mut differ = |what: &str| {
        report
            .errors
            .push(format!("{what} is not what the packet's evidence gives"));
    };
    if files.get(RESULT) != Some(&document_bytes(&document)?) {
        differ(RESULT);
        for (now, then) in fresh.criteria.iter().zip(&result.criteria) {
            if now != then {
                differ(&format!("the recorded claim of `{}`", then.criterion));
            }
        }
    }
    if (
        &manifest.request_sha256,
        &manifest.plan_sha256,
        &manifest.claims_sha256,
        &manifest.counts,
    ) != (
        &fresh.request_sha256,
        &fresh.plan_sha256,
        &fresh.claims_sha256,
        &fresh.counts,
    ) {
        differ("the manifest's own digests or counts");
    }
    let text = render::model_analysis_report(&inputs.request, &inputs.plan, &document)?;
    if files.get(REPORT).map(Vec::as_slice) != Some(text.as_bytes()) {
        differ(REPORT);
    }
    let before_orientation = MmfExportManifest {
        files: manifest
            .files
            .iter()
            .filter(|f| f.role != ExportRole::Orientation)
            .cloned()
            .collect(),
        ..manifest.clone()
    };
    let text = render::orientation(
        &inputs.request,
        &inputs.plan,
        &document,
        &before_orientation,
    )?;
    if files.get(ORIENTATION).map(Vec::as_slice) != Some(text.as_bytes()) {
        differ(ORIENTATION);
    }
    // A restricted packet that says it is full would be silently incomplete.
    let missing = manifest.files.iter().any(|f| !f.included())
        || fresh.data.iter().any(|d| !d.read)
        || inputs.assessment.evidence.iter().any(|e| {
            !matches!(inputs.payloads.get(&e.evidence), Some(Payload::Files(f)) if !f.is_empty())
        });
    let stated = manifest.disclosure == Disclosure::Restricted;
    if missing != stated {
        differ("the manifest's disclosure");
    }
    report.recomputed = true;
    Ok(())
}
