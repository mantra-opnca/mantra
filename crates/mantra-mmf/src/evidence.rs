//! What the artifacts say, read from their bytes. A run's model, data, objective, engine, counts
//! and qualifications come from the run; nothing here is read from what the plan or the person
//! supplying it calls it.

use crate::assess::Recorded;
use crate::assessment::{
    Binding, CountOf, DataRecord, Estimate, Finding, FindingCode, LedgerEntry, SuppliedEvidence,
};
use crate::plan::{EvidenceClass, MmfEvidencePlan, PlannedEvidence, ResultsSeen};
use crate::request::{DataRole, MmfRequest, ModelRole};
use mantra_fit::AnyFitResult;
use mantra_interop::bundle::{
    compute_sha256, relative_files, the_fit_artifact, verify_run_bundle, RunBundleManifest,
    RunBundleStatus, FIT_ESTIMATES_KIND,
};
use mantra_project::store::{PayloadState, Store};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// The files of one piece of evidence by their relative path.
pub type FileSet = BTreeMap<String, Vec<u8>>;

const BUNDLE_MANIFEST: &str = "manifest.json";
const ATTEMPT_FILE: &str = "attempt.json";

/// What supplying a piece of evidence gave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Payload {
    Files(FileSet),
    /// It was named and could not be read, by the reason.
    Unavailable(String),
    /// A reference: there is nothing to read.
    None,
}

/// A run bundle's files. One the verifier refuses is unavailable by the verifier's words, so a
/// damaged bundle stays in the ledger and meets nothing.
pub fn load_run_bundle(dir: &Path) -> Payload {
    // The packet quotes the reason, and says nothing of where the bundle was looked for.
    let unavailable = |why: String| {
        Payload::Unavailable(why.replace(&dir.display().to_string(), "the run bundle"))
    };
    let report = match verify_run_bundle(dir) {
        Ok(report) => report,
        Err(error) => return unavailable(error.to_string()),
    };
    if !report.valid {
        return unavailable(format!("it does not verify: {}", report.errors.join("; ")));
    }
    let read = || -> std::io::Result<FileSet> {
        relative_files(dir)?
            .into_iter()
            .map(|path| std::fs::read(dir.join(&path)).map(|bytes| (path, bytes)))
            .collect()
    };
    match read() {
        Ok(files) => Payload::Files(files),
        Err(error) => unavailable(error.to_string()),
    }
}

/// A document's one file, under its own name.
pub fn load_document(path: &Path) -> Payload {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match std::fs::read(path) {
        Ok(bytes) => Payload::Files(FileSet::from([(name, bytes)])),
        Err(error) => Payload::Unavailable(format!("{name}: {error}")),
    }
}

/// An attempt's run as the bundle it materializes to, from the store's own objects; or, where the
/// attempt wrote no run, its manifest, so a failed attempt is evidence of a failure. The one error
/// is an id that is not an attempt's.
pub fn load_project_attempt(store: &Store, attempt_id: &str) -> Result<Payload, String> {
    let attempt = store.attempt(attempt_id).map_err(|error| {
        format!("`{attempt_id}` is not an attempt id of this project ({error}); a ref is not pinned evidence")
    })?;
    let Some(run_id) = &attempt.run_id else {
        let bytes = serde_json::to_vec_pretty(&attempt).map_err(|e| e.to_string())?;
        return Ok(Payload::Files(FileSet::from([(
            ATTEMPT_FILE.into(),
            bytes,
        )])));
    };
    let read = || -> Result<Payload, String> {
        let run = store.run(run_id).map_err(|e| e.to_string())?;
        run.validate()?;
        let mut files = FileSet::new();
        files.insert(
            BUNDLE_MANIFEST.into(),
            serde_json::to_vec_pretty(&run.to_bundle_manifest()).map_err(|e| e.to_string())?,
        );
        let entries = [
            (&run.model.path, &run.model.digest),
            (&run.events.path, &run.events.digest),
            (&run.runtime_policy.path, &run.runtime_policy.digest),
        ];
        for (path, digest) in entries
            .into_iter()
            .chain(run.artifacts.iter().map(|a| (&a.path, &a.digest)))
        {
            match store.payload_state(digest) {
                PayloadState::Present | PayloadState::Derivable { .. } => {}
                state => {
                    return Ok(Payload::Unavailable(format!(
                        "run {run_id}: `{path}` is {} in the project",
                        state.word()
                    )))
                }
            }
            files.insert(
                path.clone(),
                store.read_object(digest).map_err(|e| e.to_string())?,
            );
        }
        Ok(Payload::Files(files))
    };
    Ok(read().unwrap_or_else(Payload::Unavailable))
}

/// A ledger entry and the parsed artifacts a rule reads.
#[derive(Debug, Clone)]
pub struct Reading {
    pub entry: LedgerEntry,
    pub fit: Option<AnyFitResult>,
    /// The fit result, simulation report or document as JSON.
    pub json: Value,
}

struct Context<'a> {
    request: &'a MmfRequest,
    plan: &'a MmfEvidencePlan,
    data: &'a [DataRecord],
    /// Every artifact digest of the supplied runs, and every bundle id, with the evidence it is of.
    artifacts: BTreeMap<String, String>,
}

/// Reads every planned piece of evidence, in the plan's order: runs first, so that a document can
/// be traced to the runs it was computed from.
pub fn read_all(
    request: &MmfRequest,
    plan: &MmfEvidencePlan,
    supplied: &[SuppliedEvidence],
    payloads: &BTreeMap<String, Payload>,
    data: &[DataRecord],
    recorded: Option<&Recorded>,
) -> Result<Vec<Reading>, String> {
    let mut context = Context {
        request,
        plan,
        data,
        artifacts: BTreeMap::new(),
    };
    let mut readings: BTreeMap<&str, Reading> = BTreeMap::new();
    if let Some(recorded) = recorded {
        context.artifacts.clone_from(&recorded.artifacts);
        for entry in &recorded.result.ledger {
            let Some(planned) = plan
                .planned(&entry.evidence)
                .filter(|p| recorded.evidence.contains(&p.id))
            else {
                continue;
            };
            if let Some(run_id) = &entry.run_id {
                context.artifacts.insert(run_id.clone(), planned.id.clone());
            }
            readings.insert(
                &planned.id,
                Reading {
                    entry: entry.clone(),
                    fit: None,
                    json: Value::Null,
                },
            );
        }
    }
    for (id, payload) in payloads {
        let Payload::Files(files) = payload else {
            continue;
        };
        if let Some(manifest) = bundle_manifest(files) {
            let manifest = manifest?;
            context
                .artifacts
                .insert(manifest.bundle_id.clone(), id.clone());
            for artifact in &manifest.artifacts {
                context
                    .artifacts
                    .insert(artifact.sha256.clone(), id.clone());
            }
        }
    }
    // A fit, then the simulations made from fits, then the documents made from either.
    let rank = |id: &str| match payloads.get(id) {
        Some(Payload::Files(files)) if files.contains_key(BUNDLE_MANIFEST) => {
            match bundle_manifest(files) {
                Some(Ok(m)) if m.artifacts.iter().any(|a| a.kind == FIT_ESTIMATES_KIND) => 0,
                Some(_) | None => 1,
            }
        }
        Some(Payload::Files(_) | Payload::Unavailable(_) | Payload::None) | None => 2,
    };
    let mut order: Vec<&PlannedEvidence> = plan.evidence.iter().collect();
    order.sort_by_key(|planned| rank(&planned.id));
    for planned in order {
        if readings.contains_key(planned.id.as_str()) {
            continue;
        }
        let reading = context.read(
            planned,
            supplied.iter().find(|s| s.evidence == planned.id),
            payloads.get(&planned.id),
            &readings,
        )?;
        readings.insert(&planned.id, reading);
    }
    Ok(plan
        .evidence
        .iter()
        .filter_map(|planned| readings.remove(planned.id.as_str()))
        .collect())
}

fn bundle_manifest(files: &FileSet) -> Option<Result<RunBundleManifest, String>> {
    files.get(BUNDLE_MANIFEST).map(|bytes| {
        serde_json::from_slice(bytes).map_err(|error| format!("a bundle's manifest: {error}"))
    })
}

fn finding(code: FindingCode, message: impl Into<String>) -> Finding {
    Finding {
        code,
        message: message.into(),
    }
}

fn count(name: &str, count: usize, of: usize) -> CountOf {
    CountOf {
        name: name.into(),
        count: count as u64,
        of: of as u64,
    }
}

impl Context<'_> {
    fn read(
        &self,
        planned: &PlannedEvidence,
        supplied: Option<&SuppliedEvidence>,
        payload: Option<&Payload>,
        earlier: &BTreeMap<&str, Reading>,
    ) -> Result<Reading, String> {
        let mut reading = Reading {
            entry: LedgerEntry {
                evidence: planned.id.clone(),
                planned_class: planned.class,
                source: supplied.map(|s| s.source.clone()),
                sha256: None,
                artifact: "nothing supplied".into(),
                run_id: None,
                status: None,
                command: Vec::new(),
                created_at: None,
                engine_version: None,
                platform: None,
                model: None,
                data: None,
                objective: None,
                optimizer: None,
                numerical_mode: None,
                made_from: Vec::new(),
                counts: Vec::new(),
                estimates: Vec::new(),
                findings: Vec::new(),
            },
            fit: None,
            json: Value::Null,
        };
        let files = match (supplied, payload) {
            (None, _) | (Some(_), None) => {
                reading.entry.findings.push(finding(
                    FindingCode::EvidenceNotSupplied,
                    "the planned evidence was not supplied",
                ));
                return Ok(reading);
            }
            (Some(_), Some(Payload::None)) => {
                reading.entry.artifact = "external reference".into();
                reading.entry.findings.push(finding(
                    FindingCode::ReferenceWithoutPayload,
                    "a citation with no payload in the packet; it is listed and decides nothing",
                ));
                return Ok(reading);
            }
            (Some(_), Some(Payload::Unavailable(why))) => {
                reading.entry.artifact = "unavailable".into();
                reading
                    .entry
                    .findings
                    .push(finding(FindingCode::PayloadUnavailable, why.clone()));
                return Ok(reading);
            }
            (Some(_), Some(Payload::Files(files))) => files,
        };
        if let Some(manifest) = bundle_manifest(files) {
            self.read_run(&mut reading, files, &manifest?, planned, earlier)?;
        } else if let Some(bytes) = files.get(ATTEMPT_FILE) {
            read_attempt(&mut reading, bytes)?;
        } else {
            self.read_document(&mut reading, files, earlier)?;
        }
        self.check_binding(&mut reading, planned);
        self.check_time(&mut reading, planned);
        Ok(reading)
    }

    fn read_run(
        &self,
        reading: &mut Reading,
        files: &FileSet,
        manifest: &RunBundleManifest,
        planned: &PlannedEvidence,
        earlier: &BTreeMap<&str, Reading>,
    ) -> Result<(), String> {
        let entry = &mut reading.entry;
        entry.sha256 = files.get(BUNDLE_MANIFEST).map(|b| compute_sha256(b));
        entry.artifact = format!("run of `{}`", manifest.command);
        entry.run_id = Some(manifest.bundle_id.clone());
        entry.status = Some(
            match manifest.status {
                RunBundleStatus::Success => "success",
                RunBundleStatus::Partial => "partial",
                RunBundleStatus::Failed => "failed",
            }
            .into(),
        );
        entry.command = manifest.environment.cli_args.clone();
        entry.created_at = Some(manifest.created_at.clone());
        entry.engine_version = Some(manifest.engine_version.clone());
        entry.platform = Some(format!(
            "{} {}, {}",
            manifest.environment.os, manifest.environment.arch, manifest.environment.rustc_version
        ));
        entry.model = Some(Binding {
            recorded: manifest.model.semantic_hash.clone(),
            pinned_as: self
                .request
                .subject
                .models
                .iter()
                .find(|m| m.semantic_hash == manifest.model.semantic_hash)
                .map(|m| m.id.clone()),
        });
        entry.data = Some(Binding {
            recorded: manifest.events.sha256.clone(),
            pinned_as: self
                .request
                .subject
                .data
                .iter()
                .find(|d| d.sha256 == manifest.events.sha256)
                .map(|d| d.id.clone()),
        });
        if manifest.status == RunBundleStatus::Failed {
            entry.findings.push(finding(
                FindingCode::RunFailed,
                format!(
                    "the run failed ({} failures recorded)",
                    manifest.failures_count
                ),
            ));
        }
        if let Ok(artifact) = the_fit_artifact(&manifest.artifacts, |a| &a.kind, |a| &a.path) {
            let bytes = files
                .get(&artifact.path)
                .ok_or_else(|| format!("`{}` is not in the bundle", artifact.path))?;
            reading.json = serde_json::from_slice(bytes).unwrap_or(Value::Null);
            if artifact.kind == FIT_ESTIMATES_KIND {
                match AnyFitResult::from_json(bytes) {
                    Ok(fit) => {
                        read_fit(&mut reading.entry, &fit, &reading.json);
                        reading.fit = Some(fit);
                    }
                    Err(error) => reading.entry.findings.push(finding(
                        FindingCode::PayloadUnavailable,
                        format!("`{}` cannot be read: {error}", artifact.path),
                    )),
                }
            } else {
                // A stage's or a mechanistic calibration's result is another law's estimate: its
                // objective is named, and no measure of a marginal fit is read from it.
                reading.entry.objective = reading
                    .json
                    .pointer("/header/objective_name")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
        } else if let Some((report, simulation)) = manifest.artifacts.iter().find_map(|artifact| {
            let value: Value = serde_json::from_slice(files.get(&artifact.path)?).ok()?;
            let simulation = simulation_of(&value)?;
            Some((value, simulation))
        }) {
            reading.entry.made_from = self.made_from(simulation.fitted_estimates.as_deref());
            if reading.entry.made_from.is_empty() {
                match &simulation.fitted_estimates {
                    Some(digest) => reading.entry.findings.push(finding(
                        FindingCode::UpstreamNotInLedger,
                        format!("it was made from the fit `{digest}`, which no supplied run holds"),
                    )),
                    // Recovery and sensitivity runs simulate at declared values.
                    None if matches!(
                        planned.class,
                        EvidenceClass::PredictiveValidation | EvidenceClass::ExternalValidation
                    ) =>
                    {
                        reading.entry.findings.push(finding(
                            FindingCode::UpstreamNotInLedger,
                            "it was simulated at the package's values and names no fit",
                        ));
                    }
                    None => {}
                }
            }
            inherit(&mut reading.entry, earlier);
            if let Some(tasks) = simulation
                .replicates
                .checked_mul(manifest.events.subject_count)
            {
                reading.entry.counts.push(count(
                    "failed simulation tasks",
                    simulation.failed,
                    tasks,
                ));
            }
            if simulation.failed > 0 {
                reading.entry.findings.push(finding(
                    FindingCode::FailedSimulationTasks,
                    format!(
                        "{} of {} x {} subject tasks failed",
                        simulation.failed, simulation.replicates, manifest.events.subject_count
                    ),
                ));
            }
            reading.json = report;
        }
        // The run's own declared exclusion (issue #312), which its data's states do not show.
        let exclusion = manifest
            .artifacts
            .iter()
            .find(|a| a.name == "zero_variance_exclusion")
            .and_then(|a| serde_json::from_slice::<Value>(files.get(&a.path)?).ok());
        if let Some(exclusion) = exclusion {
            let excluded = exclusion["excluded"].as_array().map_or(0, Vec::len);
            let records = exclusion["record_states"]
                .as_object()
                .into_iter()
                .flat_map(|states| states.values())
                .filter_map(Value::as_u64)
                .sum::<u64>() as usize;
            reading.entry.counts.push(count(
                "records the run excluded for a zero residual variance",
                excluded,
                records,
            ));
            if excluded > 0 {
                reading.entry.findings.push(finding(
                    FindingCode::RecordsExcluded,
                    format!("the run excluded {excluded} of {records} records, whose residual variance is zero"),
                ));
            }
        }
        // The specific findings say more than the run's status does.
        if manifest.status == RunBundleStatus::Partial && reading.entry.findings.is_empty() {
            reading.entry.findings.push(finding(
                FindingCode::RunPartial,
                format!(
                    "the run is partial: {} warnings, {} failures",
                    manifest.warnings_count, manifest.failures_count
                ),
            ));
        }
        Ok(())
    }

    /// The ledger evidence whose artifact has this digest, written with or without `sha256:`.
    fn made_from(&self, digest: Option<&str>) -> Vec<String> {
        digest
            .and_then(|d| self.artifacts.get(d.trim_start_matches("sha256:")))
            .cloned()
            .into_iter()
            .collect()
    }

    fn read_document(
        &self,
        reading: &mut Reading,
        files: &FileSet,
        earlier: &BTreeMap<&str, Reading>,
    ) -> Result<(), String> {
        let (name, bytes) = files
            .first_key_value()
            .ok_or("a document has no file".to_string())?;
        reading.entry.sha256 = Some(compute_sha256(bytes));
        let value: Value = match serde_json::from_slice(bytes) {
            Ok(value) => value,
            Err(error) => {
                reading.entry.artifact = "not JSON".into();
                reading.entry.findings.push(finding(
                    FindingCode::PayloadUnavailable,
                    format!("`{name}` is not JSON: {error}"),
                ));
                return Ok(());
            }
        };
        let entry = &mut reading.entry;
        let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
        entry.artifact = text("schema_version").map_or_else(
            || "a JSON report that names no schema".into(),
            |schema| format!("a JSON report, `{schema}`"),
        );
        entry.engine_version = text("engine_version");
        entry.created_at = text("created_at");

        // A predictive check names the simulation, the fit and the events it was made from.
        let source = |key: &str| {
            value
                .pointer("/sources")
                .and_then(|s| s.get(key))
                .and_then(Value::as_str)
        };
        if let Some(fingerprint) = source("events_fingerprint") {
            entry.data = Some(Binding {
                recorded: fingerprint.into(),
                pinned_as: self
                    .data
                    .iter()
                    .find(|d| d.scenario_fingerprint.as_deref() == Some(fingerprint))
                    .map(|d| d.data.clone()),
            });
            for key in ["fitted_estimates", "simulation_bundle"] {
                let Some(digest) = source(key) else { continue };
                let from = self.made_from(Some(digest));
                if from.is_empty() {
                    entry.findings.push(finding(
                        FindingCode::UpstreamNotInLedger,
                        format!("it was made from {key} `{digest}`, which no supplied run holds"),
                    ));
                }
                for id in from {
                    if !entry.made_from.contains(&id) {
                        entry.made_from.push(id);
                    }
                }
            }
            if source("fitted_estimates").is_none() {
                entry.findings.push(finding(
                    FindingCode::UpstreamNotInLedger,
                    "it names no fit its replicates were simulated from",
                ));
            }
        }
        inherit(entry, earlier);
        if let Some((undefined, _, cells)) = vpc_cells(&value) {
            entry.counts.push(count(
                "check cells without a value from every replicate",
                undefined,
                cells,
            ));
            if undefined > 0 {
                entry.findings.push(finding(
                    FindingCode::UndefinedCheckCells,
                    format!("{undefined} of {cells} bin and quantile cells have no value from every replicate"),
                ));
            }
        }
        if entry.engine_version.is_none() || entry.created_at.is_none() {
            entry.findings.push(finding(
                FindingCode::ProvenanceNotRecorded,
                "the document does not record both the engine version and the time that made it",
            ));
        }
        reading.json = value;
        Ok(())
    }

    /// Whether the artifact is about the subject the request pins, and can speak to its class.
    fn check_binding(&self, reading: &mut Reading, planned: &PlannedEvidence) {
        let entry = &mut reading.entry;
        let subject = &self.request.subject;
        let mut found = Vec::new();
        if let Some(engine) = &entry.engine_version {
            if *engine != subject.engine_version {
                found.push(finding(
                    FindingCode::OtherEngineVersion,
                    format!(
                        "made by engine {engine}, and the request pins {}",
                        subject.engine_version
                    ),
                ));
            }
        }
        if !planned.class.about_a_model() {
            if entry.model.is_some() || entry.data.is_some() {
                found.push(finding(
                    FindingCode::WrongEvidenceClass,
                    "a run of a model on data is not a verification of the software",
                ));
            }
            entry.findings.extend(found);
            return;
        }
        let (Some(model), Some(data)) = (&entry.model, &entry.data) else {
            if !entry
                .findings
                .iter()
                .any(|f| f.code == FindingCode::RunFailed)
            {
                found.push(finding(
                    FindingCode::WrongEvidenceClass,
                    format!(
                        "it records no model and data the packet can trace, so it cannot be {} evidence about this model; a software verification report stays one whatever it is called",
                        planned.class.name()
                    ),
                ));
            }
            entry.findings.extend(found);
            return;
        };
        let model_pin = model
            .pinned_as
            .as_ref()
            .and_then(|id| subject.models.iter().find(|m| m.id == *id));
        let data_pin = data
            .pinned_as
            .as_ref()
            .and_then(|id| subject.data.iter().find(|d| d.id == *id));
        let any_assessed = subject.models.iter().any(|m| m.role == ModelRole::Assessed);
        match model_pin {
            None => found.push(finding(
                FindingCode::OtherModel,
                format!(
                    "made with model {}, which the request does not pin",
                    model.recorded
                ),
            )),
            Some(pin) => {
                let needs_assessed = match planned.class {
                    EvidenceClass::ModelEstimation
                    | EvidenceClass::PredictiveValidation
                    | EvidenceClass::ExternalValidation
                    | EvidenceClass::Applicability => any_assessed,
                    EvidenceClass::ParameterRecovery
                    | EvidenceClass::SensitivityUncertainty
                    | EvidenceClass::SoftwareVerification => false,
                };
                if needs_assessed && pin.role != ModelRole::Assessed {
                    found.push(finding(
                        FindingCode::OtherModel,
                        format!("made with `{}`, which is not the assessed model", pin.id),
                    ));
                }
            }
        }
        match data_pin {
            None => found.push(finding(
                FindingCode::OtherDataCut,
                format!(
                    "made on data {}, which the request does not pin",
                    data.recorded
                ),
            )),
            Some(pin) => {
                let needed = match planned.class {
                    EvidenceClass::ModelEstimation
                    | EvidenceClass::PredictiveValidation
                    | EvidenceClass::SensitivityUncertainty => Some(DataRole::Development),
                    EvidenceClass::ExternalValidation => Some(DataRole::ExternalValidation),
                    EvidenceClass::ParameterRecovery => Some(DataRole::Simulated),
                    EvidenceClass::Applicability | EvidenceClass::SoftwareVerification => None,
                };
                if let Some(needed) = needed.filter(|needed| *needed != pin.role) {
                    found.push(finding(
                        FindingCode::WrongEvidenceClass,
                        format!(
                            "made on `{}`, {} data; {} evidence is made on {} data",
                            pin.id,
                            pin.role.word(),
                            planned.class.name(),
                            needed.word()
                        ),
                    ));
                }
            }
        }
        // A sensitivity alternative may be fitted under another objective: that is what it varies.
        let varies_objective = planned.class == EvidenceClass::SensitivityUncertainty
            && model_pin.is_some_and(|m| m.role == ModelRole::SensitivityAlternative);
        if let Some(objective) = &entry.objective {
            if *objective != subject.objective && !varies_objective {
                found.push(finding(
                    FindingCode::OtherObjective,
                    format!(
                        "its objective is `{objective}`, and the request pins `{}`",
                        subject.objective
                    ),
                ));
            }
        }
        entry.findings.extend(found);
    }

    /// Whether the result existed, or had been seen, when the plan was written.
    fn check_time(&self, reading: &mut Reading, planned: &PlannedEvidence) {
        let seen = match self.plan.revision.as_ref().map(|r| &r.results_seen) {
            Some(ResultsSeen::Seen { evidence, .. }) => evidence.contains(&planned.id),
            Some(ResultsSeen::None) | None => false,
        };
        if seen {
            reading.entry.findings.push(finding(
                FindingCode::SeenBeforeRevision,
                format!(
                    "plan version {} was written after this result had been seen",
                    self.plan.version
                ),
            ));
            return;
        }
        let made = reading
            .entry
            .created_at
            .as_deref()
            .and_then(|t| t.get(..10));
        if let Some(made) = made.filter(|made| *made < self.plan.declared_on.as_str()) {
            reading.entry.findings.push(finding(
                FindingCode::MadeBeforePlan,
                format!(
                    "made on {made}, before the plan was declared on {}, and the plan does not say it was seen",
                    self.plan.declared_on
                ),
            ));
        }
    }
}

/// What is wrong with a run is wrong with everything computed from it.
fn inherit(entry: &mut LedgerEntry, earlier: &BTreeMap<&str, Reading>) {
    for id in entry.made_from.clone() {
        let Some(upstream) = earlier.get(id.as_str()) else {
            continue;
        };
        if entry.model.is_none() {
            entry.model.clone_from(&upstream.entry.model);
        }
        if entry.objective.is_none() {
            entry.objective.clone_from(&upstream.entry.objective);
        }
        for f in &upstream.entry.findings {
            match f.code {
                // The uncertainty of a fit is no part of a check at its estimates.
                FindingCode::UncertaintyUnqualified | FindingCode::UncertaintyUnavailable => {}
                // An artifact's own date and class are read from it.
                FindingCode::MadeBeforePlan
                | FindingCode::SeenBeforeRevision
                | FindingCode::WrongEvidenceClass => {}
                FindingCode::EvidenceNotSupplied
                | FindingCode::ReferenceWithoutPayload
                | FindingCode::PayloadUnavailable
                | FindingCode::OtherModel
                | FindingCode::OtherDataCut
                | FindingCode::OtherObjective
                | FindingCode::OtherEngineVersion
                | FindingCode::UpstreamNotInLedger
                | FindingCode::MeasureUnavailable
                | FindingCode::NoHumanAssertion
                | FindingCode::RunFailed
                | FindingCode::RunPartial
                | FindingCode::FitNotConverged
                | FindingCode::FailedSubjects
                | FindingCode::RecordsExcluded
                | FindingCode::ModeSearchStoppedShort
                | FindingCode::ConditionalHessianFlagged
                | FindingCode::BoundaryDiagnostic
                | FindingCode::FailedSimulationTasks
                | FindingCode::UndefinedCheckCells
                | FindingCode::TooFewUnits
                | FindingCode::ProvenanceNotRecorded => {
                    let message = if f.message.starts_with("from `") {
                        f.message.clone()
                    } else {
                        format!("from `{id}`: {}", f.message)
                    };
                    let inherited = finding(f.code, message);
                    if !entry.findings.contains(&inherited) {
                        entry.findings.push(inherited);
                    }
                }
            }
        }
    }
}

/// An attempt that wrote no run: the record of a failure, with no value to read.
fn read_attempt(reading: &mut Reading, bytes: &[u8]) -> Result<(), String> {
    let attempt: mantra_project::manifests::Attempt =
        serde_json::from_slice(bytes).map_err(|error| format!("an attempt: {error}"))?;
    let state = attempt.execution.state.word().to_string();
    let entry = &mut reading.entry;
    entry.sha256 = Some(compute_sha256(bytes));
    entry.artifact = "attempt with no run".into();
    entry.status = Some(state.clone());
    entry.command = attempt.environment.cli_args;
    entry.created_at = attempt.execution.started_at;
    entry.findings.push(finding(
        FindingCode::RunFailed,
        format!(
            "the attempt ended `{state}` and wrote no result: {}",
            attempt
                .failure
                .as_deref()
                .unwrap_or("no failure message was recorded")
        ),
    ));
    Ok(())
}

/// The objective by the name every surface states it under, with its quadrature, prior or penalty.
fn objective_of(fit: &AnyFitResult) -> String {
    if let Some(prior) = fit.population_prior() {
        return prior.objective.clone();
    }
    if let Some(lasso) = fit.group_lasso() {
        return lasso.objective.clone();
    }
    match mantra_project::comparison::declared_objective(fit) {
        (name, None) => name,
        (name, Some(quadrature)) => {
            format!("{name}, grid factor {}", quadrature.grid_factor)
        }
    }
}

fn read_fit(entry: &mut LedgerEntry, fit: &AnyFitResult, json: &Value) {
    entry.objective = Some(objective_of(fit));
    entry.optimizer = Some(fit.optimizer().to_string());
    entry.numerical_mode = json
        .pointer("/execution/numerical_mode")
        .and_then(Value::as_str)
        .map(str::to_string);
    entry.estimates = fit
        .model()
        .parameters
        .iter()
        .map(|p| Estimate {
            parameter: p.id.0.clone(),
            value: p.value,
            unit: p.unit.symbol.clone(),
            rse_percent: rse_percent(json, &p.id.0),
        })
        .collect();
    if !fit.converged() {
        entry.findings.push(finding(
            FindingCode::FitNotConverged,
            format!(
                "the fit did not converge in {} iterations",
                fit.iterations().len()
            ),
        ));
    }
    if let Some((failed, total)) = failed_subjects(json) {
        entry.counts.push(count("failed subjects", failed, total));
        if failed > 0 {
            entry.findings.push(finding(
                FindingCode::FailedSubjects,
                format!("{failed} of {total} subjects have no evaluation"),
            ));
        }
    }
    if let Some((stopped, total)) = stopped_searches(json) {
        entry.counts.push(count(
            "conditional-mode searches stopped short",
            stopped,
            total,
        ));
        if stopped > 0 {
            entry.findings.push(finding(
                FindingCode::ModeSearchStoppedShort,
                format!("{stopped} of {total} conditional-mode searches stopped short"),
            ));
        }
    }
    if let Some((flagged, total)) = flagged_blocks(fit) {
        entry.counts.push(count(
            "blocks the conditional-Hessian audit names",
            flagged,
            total,
        ));
        if flagged > 0 {
            entry.findings.push(finding(
                FindingCode::ConditionalHessianFlagged,
                format!("the conditional-Hessian audit names {flagged} of {total} blocks"),
            ));
        }
    }
    for line in fit.boundary_diagnostics() {
        entry
            .findings
            .push(finding(FindingCode::BoundaryDiagnostic, line.clone()));
    }
    match uncertainty(fit) {
        Uncertainty::Qualified => {}
        Uncertainty::Unqualified(why) => entry
            .findings
            .push(finding(FindingCode::UncertaintyUnqualified, why)),
        Uncertainty::Unavailable(why) => entry
            .findings
            .push(finding(FindingCode::UncertaintyUnavailable, why)),
    }
}

/// A parameter's relative standard error as the fit's own uncertainty report gives it.
pub(crate) fn rse_percent(fit: &Value, parameter: &str) -> Option<f64> {
    fit.pointer("/uncertainty/parameter_summaries")?
        .as_array()?
        .iter()
        .find(|s| s.pointer("/descriptor/parameter").and_then(Value::as_str) == Some(parameter))?
        .get("relative_standard_error_percent")?
        .as_f64()
}

pub(crate) enum Uncertainty {
    Qualified,
    Unqualified(String),
    Unavailable(String),
}

pub(crate) fn uncertainty(fit: &AnyFitResult) -> Uncertainty {
    if let Some(why) = fit.uncertainty_unavailable() {
        return Uncertainty::Unavailable(format!("the uncertainty step failed: {why}"));
    }
    if let Some(why) = fit.uncertainty_not_applicable() {
        return Uncertainty::Unavailable(why.to_string());
    }
    if !fit.has_uncertainty() {
        return Uncertainty::Unavailable("the fit holds no uncertainty report".into());
    }
    if fit.uncertainty_qualified() {
        Uncertainty::Qualified
    } else {
        Uncertainty::Unqualified("the parameter uncertainty report is not qualified".into())
    }
}

pub(crate) fn failed_subjects(fit: &Value) -> Option<(usize, usize)> {
    let evaluation = fit.get("population_evaluation")?;
    let number = |key: &str| evaluation.get(key)?.as_u64().map(|n| n as usize);
    Some((number("failed_subjects")?, number("total_subjects")?))
}

/// Mode searches that stopped short, from a structured fit's own record or a single-level fit's
/// subjects.
pub(crate) fn stopped_searches(fit: &Value) -> Option<(usize, usize)> {
    if let Some(blocks) = fit.get("block_evaluations").filter(|b| !b.is_null()) {
        let number = |key: &str| blocks.get(key)?.as_u64().map(|n| n as usize);
        return Some((
            number("unconverged_block_evaluations")?,
            number("block_evaluations")?,
        ));
    }
    let subjects = fit.pointer("/population_evaluation/subjects")?.as_array()?;
    let stopped = subjects
        .iter()
        .filter(|s| s.get("converged").and_then(Value::as_bool) == Some(false))
        .count();
    Some((stopped, subjects.len()))
}

pub(crate) fn flagged_blocks(fit: &AnyFitResult) -> Option<(usize, usize)> {
    fit.conditional_hessian_audit().map(|audit| {
        (
            audit.flagged.len() + audit.not_audited.len(),
            audit.total_blocks,
        )
    })
}

pub(crate) struct Simulation {
    pub replicates: usize,
    pub failed: usize,
    fitted_estimates: Option<String>,
}

/// A simulation report's counts, or `None` where the value is no simulation report.
pub(crate) fn simulation_of(report: &Value) -> Option<Simulation> {
    let replicates = report.pointer("/provenance/replicates")?.as_u64()? as usize;
    report.get("records")?.as_array()?;
    Some(Simulation {
        replicates,
        failed: report
            .get("failures")
            .and_then(Value::as_array)
            .map_or(0, Vec::len),
        fitted_estimates: report
            .pointer("/provenance/fitted_estimates/digest")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}

/// `(cells that not every replicate gives a value for, observed quantiles outside their interval, all cells)` of a binned VPC
/// summary, every stratum's bins and quantiles counted; `None` where the value is no such summary.
pub(crate) fn vpc_cells(summary: &Value) -> Option<(usize, usize, usize)> {
    if summary.get("kind").and_then(Value::as_str) != Some("vpc") {
        return None;
    }
    let replicates = summary.get("replicates").and_then(Value::as_u64);
    let (mut undefined, mut outside, mut cells) = (0, 0, 0);
    for bin in summary
        .get("strata")?
        .as_array()?
        .iter()
        .filter_map(|s| s.get("bins")?.as_array())
        .flatten()
    {
        let list = |key: &str| bin.get(key).and_then(Value::as_array);
        let (Some(observed), Some(simulated)) = (list("observed"), list("simulated")) else {
            continue;
        };
        for (o, s) in observed.iter().zip(simulated) {
            cells += 1;
            let number = |v: &Value, key: &str| v.get(key).and_then(Value::as_f64);
            match (number(o, "value"), number(s, "lower"), number(s, "upper")) {
                (Some(value), Some(lower), Some(upper)) => {
                    if value < lower || value > upper {
                        outside += 1;
                    }
                    if s.get("defined_replicates").and_then(Value::as_u64) != replicates {
                        undefined += 1;
                    }
                }
                _ => undefined += 1,
            }
        }
    }
    (cells > 0).then_some((undefined, outside, cells))
}
