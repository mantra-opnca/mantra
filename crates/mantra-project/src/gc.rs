//! Garbage collection of a project store (issue #274; `docs/project-contract.md` section 18).
//!
//! Every manifest is kept, and so is every payload a revision, data, view or analysis manifest
//! names: inputs are never collected, so a step copied anywhere still resolves. What a
//! collection may remove is the outputs of runs no root reaches, objects no manifest names,
//! the temporary files of interrupted writes, the evictable caches, and, on request, the job
//! directories of attempts already registered as ended. The roots are the refs (names are the
//! pins), every comparison and decision, every plotset's pinned sources and every figure's
//! sources and objects, the attempts a revision was initialized from, the
//! attempts the project's own steps name, and the leases: a run no attempt records, or whose
//! attempt is `unknown`, is in flight or awaiting registration and is kept.
//!
//! A plan is read-only. An application takes the collection lock exclusively (refused while
//! any publication, export or materialization holds it shared), plans again under it, and
//! leaves a marker for every named payload it removes, so verification reports `collected`,
//! never `missing`.

use crate::figures::SourceRule;
use crate::identity::Digest;
use crate::layout::*;
use crate::manifests::{RefKind, Selection};
use crate::provenance::Derivation;
use crate::step::StepDescriptor;
use crate::store::{read_json, CollectedMarker, PayloadState, Store, StoreError};
use mantra_jobs::{write_json_atomically, JobState};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const PROJECT_GC_SCHEMA: &str = "mantra.project-gc/v1alpha1";

type Result<T> = std::result::Result<T, StoreError>;

fn io(path: &Path, error: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        error,
    }
}

/// What a collection is asked to do.
#[derive(Debug, Clone, Default)]
pub struct GcOptions {
    /// Remove what the plan lists; without it nothing is written.
    pub apply: bool,
    /// Also remove the job directories of attempts registered as ended (their logs).
    pub evict_jobs: bool,
    /// The time an application records in its markers.
    pub recorded_at: String,
}

/// A run the collection keeps, with every root that reached it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetainedRun {
    pub run_id: String,
    /// `ref <name>`, `comparison <id>`, `decision <id>`, `plotset <id>`, `figure <id>`,
    /// `revision <id> initialized from it`,
    /// `step <name>`, `lease: no attempt records it` or `lease: attempt <id> is unknown`.
    pub because: Vec<String>,
}

/// A run output the collection removes, or would.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CollectedOutput {
    pub digest: Digest,
    /// The runs that name it, none of them reached.
    pub runs: Vec<String>,
}

/// An output of unreached runs that is not present as stored: kept, so its damage is still
/// reported rather than hidden by a removal.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeptOutput {
    pub digest: Digest,
    /// Its state word (`altered`, `inaccessible`, `missing`, ...).
    pub state: String,
    pub runs: Vec<String>,
}

/// A file or directory the collection removes, or would, relative to the project root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CollectedPath {
    pub path: String,
    pub size_bytes: u64,
}

/// Bytes by category.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GcBytes {
    pub run_outputs: u64,
    pub orphans: u64,
    pub temporary_files: u64,
    pub caches: u64,
    pub job_directories: u64,
    pub total: u64,
}

/// `mantra project gc`: what a collection keeps and removes, and whether it did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra project garbage collection")]
pub struct GcReport {
    /// Always `mantra.project-gc/v1alpha1`.
    pub schema_version: String,
    pub project_id: String,
    /// Whether the listed removals were made; a dry run writes nothing.
    pub applied: bool,
    /// When an application recorded its markers; absent on a dry run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_at: Option<String>,
    pub retained_runs: Vec<RetainedRun>,
    /// Runs no root reached: their manifests and attempts are kept, their outputs are not.
    pub unreached_runs: Vec<String>,
    pub run_outputs: Vec<CollectedOutput>,
    pub kept_outputs: Vec<KeptOutput>,
    /// Objects no manifest names.
    pub orphans: Vec<CollectedPath>,
    /// Interrupted writes: `objects/tmp/` and the temporary files of atomic manifest writes.
    pub temporary_files: Vec<CollectedPath>,
    /// `cache/derived/` and `index/` entries, rebuilt on demand.
    pub caches: Vec<CollectedPath>,
    /// Job directories of attempts registered as ended; listed only with `evict_jobs`.
    pub job_directories: Vec<CollectedPath>,
    pub bytes: GcBytes,
}

/// What a collection keeps and removes, read without writing anything.
pub fn plan_collection(store: &Store, options: &GcOptions) -> Result<GcReport> {
    let root = store.root();

    // Inputs: every payload a revision, data, view or analysis names is kept.
    let mut kept: BTreeSet<String> = BTreeSet::new();
    let mut initialized_from: Vec<(String, String)> = Vec::new();
    for id in store.list_ids(REVISIONS_DIR)? {
        let revision = store.revision(&id)?;
        kept.insert(revision.model.digest.hex.clone());
        for digest in revision.derivation.objects() {
            kept.insert(digest.hex.clone());
        }
        if let Derivation::InitializedFrom { attempt, .. } = &revision.derivation {
            initialized_from.push((attempt.clone(), id.clone()));
        }
    }
    for id in store.list_ids(DATA_DIR)? {
        kept.insert(store.data(&id)?.payload.hex);
    }
    for id in store.list_ids(VIEWS_DIR)? {
        let view = store.view(&id)?;
        // A filtered view's dataset is derived, not stored; naming it keeps nothing extra, but
        // a whole view's digest is its source's payload, kept above.
        if matches!(view.selection, Selection::Whole) {
            kept.insert(view.effective.digest.hex);
        }
    }
    for id in store.list_ids(ANALYSES_DIR)? {
        let analysis = store.analysis(&id)?;
        kept.insert(analysis.runtime_policy.hex.clone());
        for request in analysis.requests.values() {
            kept.insert(request.digest.hex.clone());
        }
    }

    // Runs, the attempts that record them, and the roots that reach them.
    let run_ids = store.list_ids(RUNS_DIR)?;
    let mut attempts_of_run: BTreeMap<String, Vec<(String, JobState)>> = BTreeMap::new();
    let mut run_of_attempt: BTreeMap<String, String> = BTreeMap::new();
    // Issue #176: a tuning inventory holds every trial linked to it, from the moment the trial is
    // recorded, so a collection in the middle of a sweep (before its report) keeps them.
    let inventories: std::collections::BTreeSet<String> = store
        .list_ids(TUNING_INVENTORIES_DIR)?
        .into_iter()
        .collect();
    let mut activity_roots: Vec<(String, String)> = Vec::new();
    for id in store.list_ids(ATTEMPTS_DIR)? {
        let attempt = store.attempt(&id)?;
        if let Some(activity) = attempt
            .activity
            .as_ref()
            .filter(|a| inventories.contains(&a.record))
        {
            activity_roots.push((id.clone(), format!("tuning inventory {}", activity.record)));
        }
        if let Some(run_id) = &attempt.run_id {
            attempts_of_run
                .entry(run_id.clone())
                .or_default()
                .push((id.clone(), attempt.execution.state));
            run_of_attempt.insert(id.clone(), run_id.clone());
        }
    }
    // Roots by attempt, resolved to runs below, and roots by run.
    let mut by_attempt: Vec<(String, String)> = Vec::new();
    let mut because: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut reach_attempt = |attempt: &str, why: String| by_attempt.push((attempt.into(), why));
    for (name, target) in store.refs()?.refs {
        match target.kind {
            RefKind::Attempt => reach_attempt(&target.id, format!("ref {name}")),
            RefKind::Run => because
                .entry(target.id.clone())
                .or_default()
                .push(format!("ref {name}")),
            _ => {}
        }
    }
    for id in store.list_ids(COMPARISONS_DIR)? {
        let comparison = store.comparison(&id)?;
        reach_attempt(&comparison.reference, format!("comparison {id}"));
        for candidate in &comparison.candidates {
            reach_attempt(&candidate.attempt_id, format!("comparison {id}"));
        }
    }
    for id in store.list_ids(DECISIONS_DIR)? {
        let decision = store.decision(&id)?;
        for attempt in &decision.candidates {
            reach_attempt(attempt, format!("decision {id}"));
        }
    }
    for (attempt, why) in activity_roots {
        reach_attempt(&attempt, why);
    }
    // A plotset pins the runs it reads, and a figure the runs it was drawn from: a figure is
    // verified by drawing it again, so its sources stay as long as it does.
    let mut by_run: Vec<(String, String)> = Vec::new();
    for id in store.list_ids(PLOTSETS_DIR)? {
        let plotset = store.plotset(&id)?;
        for rule in plotset.sources.values() {
            match rule {
                SourceRule::Run { run } => by_run.push((run.clone(), format!("plotset {id}"))),
                SourceRule::Attempt { attempt } => reach_attempt(attempt, format!("plotset {id}")),
                SourceRule::Ref { .. } | SourceRule::Latest { .. } => {}
            }
        }
    }
    for id in store.list_ids(FIGURES_DIR)? {
        let figure = store.figure(&id)?;
        for digest in figure.payloads() {
            kept.insert(digest.hex.clone());
        }
        for source in &figure.sources {
            by_run.push((source.run_id.clone(), format!("figure {id}")));
        }
    }
    for (run, why) in by_run {
        because.entry(run).or_default().push(why);
    }
    for (attempt, revision) in &initialized_from {
        reach_attempt(attempt, format!("revision {revision} initialized from it"));
    }
    for (name, descriptor) in project_steps(root) {
        if let Some(attempt) = &descriptor.origin.attempt_id {
            reach_attempt(attempt, format!("step {name}"));
        }
    }
    for (attempt, why) in by_attempt {
        if let Some(run_id) = run_of_attempt.get(&attempt) {
            because.entry(run_id.clone()).or_default().push(why);
        }
    }
    for run_id in &run_ids {
        match attempts_of_run.get(run_id) {
            None => because
                .entry(run_id.clone())
                .or_default()
                .push("lease: no attempt records it".into()),
            Some(attempts) => {
                for (attempt, state) in attempts {
                    if *state == JobState::Unknown {
                        because
                            .entry(run_id.clone())
                            .or_default()
                            .push(format!("lease: attempt {attempt} is unknown"));
                    }
                }
            }
        }
    }

    let mut retained_runs = Vec::new();
    let mut unreached_runs = Vec::new();
    let mut named_by_unreached: BTreeMap<String, (Digest, Vec<String>)> = BTreeMap::new();
    for run_id in &run_ids {
        let run = store.run(run_id)?;
        match because.remove(run_id) {
            Some(mut reasons) => {
                reasons.sort();
                reasons.dedup();
                for digest in run.digests() {
                    kept.insert(digest.hex.clone());
                }
                retained_runs.push(RetainedRun {
                    run_id: run_id.clone(),
                    because: reasons,
                });
            }
            None => {
                for digest in run.digests() {
                    named_by_unreached
                        .entry(digest.hex.clone())
                        .or_insert_with(|| (digest.clone(), Vec::new()))
                        .1
                        .push(run_id.clone());
                }
                unreached_runs.push(run_id.clone());
            }
        }
    }

    let mut bytes = GcBytes::default();
    let mut run_outputs = Vec::new();
    let mut kept_outputs = Vec::new();
    for (hex, (digest, runs)) in &named_by_unreached {
        if kept.contains(hex) {
            continue;
        }
        match store.payload_state(digest) {
            PayloadState::Present => {
                bytes.run_outputs += digest.size_bytes;
                run_outputs.push(CollectedOutput {
                    digest: digest.clone(),
                    runs: runs.clone(),
                });
            }
            // Already removed, deliberately absent, or derived: nothing to collect.
            PayloadState::Collected { .. }
            | PayloadState::Withheld { .. }
            | PayloadState::External { .. }
            | PayloadState::Derivable { .. } => {}
            damaged => kept_outputs.push(KeptOutput {
                digest: digest.clone(),
                state: damaged.word().into(),
                runs: runs.clone(),
            }),
        }
    }

    // Objects no manifest names.
    let mut orphans = Vec::new();
    let objects = root.join(OBJECTS_DIR);
    for algorithm in read_dirs(&objects)? {
        let name = file_name(&algorithm);
        if ["tmp", "withheld", "collected"].contains(&name.as_str()) {
            continue;
        }
        for prefix in read_dirs(&algorithm)? {
            for object in read_files(&prefix)? {
                let hex = file_name(&object);
                if !kept.contains(&hex) && !named_by_unreached.contains_key(&hex) {
                    let entry = collected_path(root, &object)?;
                    bytes.orphans += entry.size_bytes;
                    orphans.push(entry);
                }
            }
        }
    }

    // Interrupted writes.
    let mut temporary_files = Vec::new();
    for file in read_files(&root.join(OBJECTS_TMP_DIR))? {
        temporary_files.push(collected_path(root, &file)?);
    }
    let mut marker_and_manifest_dirs: Vec<&str> = vec![WITHHELD_DIR, COLLECTED_DIR];
    marker_and_manifest_dirs.extend(crate::store::manifest_kinds().map(|(_, _, dir)| dir));
    for dir in marker_and_manifest_dirs {
        for file in read_files(&root.join(dir))? {
            let name = file_name(&file);
            if name.starts_with('.') && name.ends_with(".tmp") {
                temporary_files.push(collected_path(root, &file)?);
            }
        }
    }
    bytes.temporary_files = temporary_files.iter().map(|p| p.size_bytes).sum();

    // Evictable caches.
    let mut caches = Vec::new();
    for dir in [DERIVED_CACHE_DIR, INDEX_DIR] {
        for entry in read_entries(&root.join(dir))? {
            caches.push(collected_path(root, &entry)?);
        }
    }
    bytes.caches = caches.iter().map(|p| p.size_bytes).sum();

    // Job directories of attempts registered as ended.
    let mut job_directories = Vec::new();
    if options.evict_jobs {
        for job in read_dirs(&root.join(JOBS_DIR))? {
            let id = file_name(&job);
            if !store.manifest_exists(ATTEMPTS_DIR, &id) {
                continue;
            }
            if store.attempt(&id)?.execution.state != JobState::Unknown {
                job_directories.push(collected_path(root, &job)?);
            }
        }
    }
    bytes.job_directories = job_directories.iter().map(|p| p.size_bytes).sum();
    bytes.total = bytes.run_outputs
        + bytes.orphans
        + bytes.temporary_files
        + bytes.caches
        + bytes.job_directories;

    Ok(GcReport {
        schema_version: PROJECT_GC_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        applied: false,
        recorded_at: None,
        retained_runs,
        unreached_runs,
        run_outputs,
        kept_outputs,
        orphans,
        temporary_files,
        caches,
        job_directories,
        bytes,
    })
}

/// Plans with `options` and, when `options.apply`, makes the removals under the exclusive
/// collection lock: refused by name while a publication holds it, and planned again under it so
/// nothing published since a dry run is removed. A named run output gets its marker before its
/// object goes.
pub fn collect(store: &Store, options: &GcOptions) -> Result<GcReport> {
    if !options.apply {
        return plan_collection(store, options);
    }
    if options.recorded_at.is_empty() {
        return Err(StoreError::Invalid(
            "an applied collection records a time; none was given".into(),
        ));
    }
    let _lock = store.collection_lock()?;
    let mut report = plan_collection(store, options)?;
    let root = store.root();
    for output in &report.run_outputs {
        let marker = CollectedMarker {
            digest: output.digest.clone(),
            runs: output.runs.clone(),
            recorded_at: options.recorded_at.clone(),
        };
        let path = store.collected_path(&output.digest);
        write_json_atomically(&path, &marker).map_err(|e| io(&path, e))?;
        remove_file(&store.object_path(&output.digest))?;
    }
    for entry in report
        .orphans
        .iter()
        .chain(&report.temporary_files)
        .chain(&report.caches)
        .chain(&report.job_directories)
    {
        let path = root.join(&entry.path);
        if path.is_dir() {
            remove_tree(&path)?;
        } else {
            remove_file(&path)?;
        }
    }
    report.applied = true;
    report.recorded_at = Some(options.recorded_at.clone());
    Ok(report)
}

/// The project's own steps, by directory name, whose descriptors parse.
fn project_steps(root: &Path) -> Vec<(String, StepDescriptor)> {
    let mut steps = Vec::new();
    for dir in read_dirs(&root.join(STEPS_DIR)).unwrap_or_default() {
        let descriptor = dir.join(crate::steps::SOURCE_DIR).join("step.json");
        if let Ok(parsed) = read_json::<StepDescriptor>(&descriptor) {
            steps.push((file_name(&dir), parsed));
        }
    }
    steps
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The entries of `dir`, sorted; none when it does not exist.
fn read_entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(io(dir, error)),
    };
    let mut paths: Vec<PathBuf> = entries
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<_>>()
        .map_err(|e| io(dir, e))?;
    paths.sort();
    Ok(paths)
}

fn read_dirs(dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(read_entries(dir)?
        .into_iter()
        .filter(|p| p.is_dir())
        .collect())
}

fn read_files(dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(read_entries(dir)?
        .into_iter()
        .filter(|p| p.is_file())
        .collect())
}

fn size_of(path: &Path) -> Result<u64> {
    let metadata = fs::symlink_metadata(path).map_err(|e| io(path, e))?;
    if !metadata.is_dir() {
        return Ok(metadata.len());
    }
    let mut total = 0;
    for entry in read_entries(path)? {
        total += size_of(&entry)?;
    }
    Ok(total)
}

fn collected_path(root: &Path, path: &Path) -> Result<CollectedPath> {
    let relative = path.strip_prefix(root).unwrap_or(path);
    Ok(CollectedPath {
        path: relative.to_string_lossy().replace('\\', "/"),
        size_bytes: size_of(path)?,
    })
}

/// Removes a file, clearing the read-only bit an object carries first.
fn remove_file(path: &Path) -> Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(io(path, error)),
    };
    let mut permissions = metadata.permissions();
    if permissions.readonly() {
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(path, permissions).map_err(|e| io(path, e))?;
    }
    fs::remove_file(path).map_err(|e| io(path, e))
}

fn remove_tree(path: &Path) -> Result<()> {
    for entry in read_entries(path)? {
        if entry.is_dir() {
            remove_tree(&entry)?;
        } else {
            remove_file(&entry)?;
        }
    }
    fs::remove_dir(path).map_err(|e| io(path, e))
}
