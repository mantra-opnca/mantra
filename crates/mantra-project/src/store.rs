//! The local project store (issue #288; `docs/project-contract.md` section 8): digest-addressed
//! objects published by temporary file, fsync and rename and then made read-only;
//! content-addressed manifests compared by bytes; `refs.json` replaced whole under a
//! compare-and-swap on its generation with the writer lock taken on `lock`. Readers take no
//! lock. Nothing here computes anything scientific.

use crate::comparison::Comparison;
use crate::correction::DataCorrection;
use crate::decision::Decision;
use crate::figures::{FigureManifest, Plotset, ThemeRecord};
use crate::identity::{Digest, IdKind};
use crate::layout::*;
use crate::manifests::*;
use crate::run_record::RunRecord;
use crate::tuning::{TuningInventory, TuningReport};
use mantra_jobs::{write_file_atomically, write_json_atomically};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// What went wrong in the store, by name.
#[derive(Debug)]
pub enum StoreError {
    /// `root` holds no `project.json`.
    NotAProject {
        root: PathBuf,
    },
    /// `root` already holds a project.
    AlreadyAProject {
        root: PathBuf,
    },
    /// A layout version this build does not read.
    Layout {
        found: u32,
        supported: u32,
    },
    Io {
        path: PathBuf,
        error: std::io::Error,
    },
    Parse {
        path: PathBuf,
        error: String,
    },
    /// A manifest of this id exists with other content.
    Conflict {
        path: PathBuf,
    },
    /// The refs moved between the caller's read and its write.
    RefsMoved {
        expected: u64,
        found: u64,
    },
    /// Another writer holds the refs lock, or a publication holds the collection lock that
    /// garbage collection needs alone.
    Locked {
        path: PathBuf,
    },
    /// A manifest, id or payload the caller named does not hold.
    Invalid(String),
    /// A manifest id that is not in the store.
    NotFound {
        kind: &'static str,
        id: String,
    },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAProject { root } => {
                write!(f, "{} is not a project: no project.json", root.display())
            }
            Self::AlreadyAProject { root } => {
                write!(f, "{} already holds a project", root.display())
            }
            Self::Layout { found, supported } => write!(
                f,
                "project layout version {found} is not the supported {supported}"
            ),
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Parse { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Conflict { path } => write!(
                f,
                "{} exists with different content; a manifest is never overwritten",
                path.display()
            ),
            Self::RefsMoved { expected, found } => write!(
                f,
                "refs.json moved from generation {expected} to {found} since it was read; reread and retry"
            ),
            Self::Locked { path } => {
                write!(f, "another writer holds {}", path.display())
            }
            Self::Invalid(message) => f.write_str(message),
            Self::NotFound { kind, id } => write!(f, "no {kind} {id} in the project"),
        }
    }
}

impl std::error::Error for StoreError {}

type Result<T> = std::result::Result<T, StoreError>;

fn io(path: &Path, error: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        error,
    }
}

/// The condition of one payload, never merged with another: the states of section 8.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PayloadState {
    Present,
    /// No object and no withheld marker.
    Missing,
    /// The object's bytes do not hash to its name.
    Altered {
        actual_hex: String,
        actual_size: u64,
    },
    /// The object cannot be read here (permissions, a dead mount).
    Inaccessible {
        error: String,
    },
    /// Deliberately not exported, with the reason the exporter gave.
    Withheld {
        reason: String,
    },
    /// Kept outside the project, at a declared locator; verification here does not read it.
    External {
        locator: String,
        reason: String,
    },
    /// Not stored, by design: a filtered view pins this digest and its source is present, so
    /// the bytes are derived from the source when they are needed (`Store::payload_path`).
    Derivable {
        view: String,
    },
    /// Removed by garbage collection: an output of runs no root reached, recorded with the
    /// runs that named it (`docs/project-contract.md` section 18). Explicit removal, never a
    /// cache miss: its runs no longer materialize.
    Collected {
        recorded_at: String,
        runs: Vec<String>,
    },
}

impl PayloadState {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::Missing => "missing",
            Self::Altered { .. } => "altered",
            Self::Inaccessible { .. } => "inaccessible",
            Self::Withheld { .. } => "withheld",
            Self::External { .. } => "external",
            Self::Derivable { .. } => "derivable",
            Self::Collected { .. } => "collected",
        }
    }
}

/// The marker garbage collection leaves for a run output it removes:
/// `objects/collected/<hex>.json`, written before the object is removed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CollectedMarker {
    pub digest: Digest,
    /// The runs that named the payload, none of which a root reached.
    pub runs: Vec<String>,
    pub recorded_at: String,
}

/// A shared hold on the collection lock: while one is held, garbage collection cannot start,
/// so an object a publication found present stays present until the manifest naming it is
/// written. Released when dropped.
#[derive(Debug)]
pub struct PublicationGuard {
    _file: File,
}

/// The exclusive hold garbage collection takes on the collection lock. Released when dropped.
#[derive(Debug)]
pub struct CollectionLock {
    _file: File,
}

/// The marker an export leaves for a payload it withholds: `objects/withheld/<hex>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WithheldMarker {
    pub digest: Digest,
    pub reason: String,
    pub recorded_at: String,
    /// Where the payload is kept when it is external rather than withheld; a marker without
    /// one is a withheld payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<String>,
}

/// What a manifest write found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestWrite {
    Written,
    /// A manifest with these exact bytes was already there: discarded.
    Identical,
}

/// One manifest's condition in a verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestCheck {
    pub kind: String,
    pub id: String,
    pub errors: Vec<String>,
}

/// One payload's condition in a verification, with the manifests that name it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayloadCheck {
    pub digest: Digest,
    pub referenced_by: Vec<String>,
    #[serde(flatten)]
    pub state: PayloadState,
}

/// `mantra project verify`: every manifest parsed and validated, every payload a manifest names
/// resolved to one of five states, every ref resolved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreVerification {
    pub project_id: String,
    pub valid: bool,
    pub manifests: Vec<ManifestCheck>,
    pub payloads: Vec<PayloadCheck>,
    /// Names whose target manifest is absent.
    pub dangling_refs: Vec<String>,
    pub counts: BTreeMap<String, u64>,
}

/// An open project.
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
    project: Project,
}

const MANIFEST_DIRS: &[(&str, &str)] = &[
    ("revision", REVISIONS_DIR),
    ("data", DATA_DIR),
    ("view", VIEWS_DIR),
    ("analysis", ANALYSES_DIR),
    ("attempt", ATTEMPTS_DIR),
    ("run", RUNS_DIR),
    ("comparison", COMPARISONS_DIR),
    ("decision", DECISIONS_DIR),
    ("correction", CORRECTIONS_DIR),
    ("theme", THEMES_DIR),
    ("plotset", PLOTSETS_DIR),
    ("figure", FIGURES_DIR),
    ("tuning-inventory", TUNING_INVENTORIES_DIR),
    ("tuning-report", TUNING_REPORTS_DIR),
];

/// Every manifest kind with its listing name and directory, for a listing or a verification.
pub fn manifest_kinds() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    MANIFEST_DIRS
        .iter()
        .map(|(kind, dir)| (*kind, plural(kind), *dir))
}

/// The directory a ref kind's targets live in.
fn ref_dir(kind: RefKind) -> &'static str {
    match kind {
        RefKind::Revision => REVISIONS_DIR,
        RefKind::Data => DATA_DIR,
        RefKind::View => VIEWS_DIR,
        RefKind::Analysis => ANALYSES_DIR,
        RefKind::Attempt => ATTEMPTS_DIR,
        RefKind::Run => RUNS_DIR,
        RefKind::Comparison => COMPARISONS_DIR,
        RefKind::Decision => DECISIONS_DIR,
        RefKind::Correction => CORRECTIONS_DIR,
        RefKind::Theme => THEMES_DIR,
        RefKind::Plotset => PLOTSETS_DIR,
        RefKind::Figure => FIGURES_DIR,
        RefKind::TuningInventory => TUNING_INVENTORIES_DIR,
        RefKind::TuningReport => TUNING_REPORTS_DIR,
    }
}

/// The listing name of a manifest kind.
fn plural(kind: &str) -> &'static str {
    match kind {
        "revision" => "revisions",
        "data" => "data",
        "view" => "views",
        "analysis" => "analyses",
        "attempt" => "attempts",
        "run" => "runs",
        "comparison" => "comparisons",
        "decision" => "decisions",
        "correction" => "corrections",
        "theme" => "themes",
        "plotset" => "plotsets",
        "figure" => "figures",
        "tuning-inventory" => "tuning_inventories",
        "tuning-report" => "tuning_reports",
        other => unreachable!("manifest kind {other}"),
    }
}

impl Store {
    /// Creates the layout under `root` and writes `project.json` and an empty `refs.json`.
    /// `root` may exist and be empty; one that already holds a project is refused.
    pub fn init(root: &Path, project: Project) -> Result<Self> {
        if root.join(PROJECT_FILE).exists() {
            return Err(StoreError::AlreadyAProject {
                root: root.to_path_buf(),
            });
        }
        if project.schema_version != PROJECT_SCHEMA {
            return Err(StoreError::Invalid(format!(
                "project schema `{}`",
                project.schema_version
            )));
        }
        mantra_jobs::JobId::parse(&project.project_id).map_err(StoreError::Invalid)?;
        for dir in [
            OBJECTS_DIR,
            "objects/sha256",
            OBJECTS_TMP_DIR,
            WITHHELD_DIR,
            REVISIONS_DIR,
            DATA_DIR,
            VIEWS_DIR,
            ANALYSES_DIR,
            ATTEMPTS_DIR,
            RUNS_DIR,
            COMPARISONS_DIR,
            DECISIONS_DIR,
            JOBS_DIR,
            STEPS_DIR,
        ] {
            let path = root.join(dir);
            fs::create_dir_all(&path).map_err(|e| io(&path, e))?;
        }
        let refs = ProjectRefs {
            schema_version: PROJECT_REFS_SCHEMA.into(),
            generation: 0,
            refs: BTreeMap::new(),
        };
        let refs_path = root.join(REFS_FILE);
        write_json_atomically(&refs_path, &refs).map_err(|e| io(&refs_path, e))?;
        // The collection lock exists from the start, so a reader of a committed store that holds
        // it shared (an export, a materialization) writes nothing there.
        let lock_path = root.join(COLLECTION_LOCK_FILE);
        File::create(&lock_path).map_err(|e| io(&lock_path, e))?;
        let project_path = root.join(PROJECT_FILE);
        write_json_atomically(&project_path, &project).map_err(|e| io(&project_path, e))?;
        Ok(Self {
            root: root.to_path_buf(),
            project,
        })
    }

    /// Opens the project at `root`. Relocation is nothing: every path inside is relative.
    pub fn open(root: &Path) -> Result<Self> {
        let project_path = root.join(PROJECT_FILE);
        if !project_path.is_file() {
            return Err(StoreError::NotAProject {
                root: root.to_path_buf(),
            });
        }
        let project: Project = read_json(&project_path)?;
        if project.schema_version != PROJECT_SCHEMA {
            return Err(StoreError::Parse {
                path: project_path,
                error: format!("project schema `{}`", project.schema_version),
            });
        }
        if project.layout_version != LAYOUT_VERSION {
            return Err(StoreError::Layout {
                found: project.layout_version,
                supported: LAYOUT_VERSION,
            });
        }
        Ok(Self {
            root: root.to_path_buf(),
            project,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    // ---- objects -------------------------------------------------------------------------

    pub fn object_path(&self, digest: &Digest) -> PathBuf {
        self.root.join(OBJECTS_DIR).join(digest.object_path())
    }

    fn withheld_path(&self, digest: &Digest) -> PathBuf {
        self.root
            .join(WITHHELD_DIR)
            .join(format!("{}.json", digest.hex))
    }

    pub(crate) fn collected_path(&self, digest: &Digest) -> PathBuf {
        self.root
            .join(COLLECTED_DIR)
            .join(format!("{}.json", digest.hex))
    }

    /// Whether garbage collection's marker for `digest` is here.
    pub fn collected_marker_exists(&self, digest: &Digest) -> bool {
        self.collected_path(digest).is_file()
    }

    fn collection_lock_file(&self) -> Result<(PathBuf, File)> {
        let path = self.root.join(COLLECTION_LOCK_FILE);
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| io(&path, e))?;
        Ok((path, file))
    }

    /// Holds the collection lock shared, waiting while a collection runs. Every sequence that
    /// finds an object present and then writes a manifest naming it, or reads objects for an
    /// export or a materialization, holds one throughout; guards nest.
    pub fn publication_guard(&self) -> Result<PublicationGuard> {
        let (path, file) = self.collection_lock_file()?;
        file.lock_shared().map_err(|e| io(&path, e))?;
        Ok(PublicationGuard { _file: file })
    }

    /// Takes the collection lock exclusively, or refuses by name while any publication holds
    /// it: a collection never waits behind, or interleaves with, a writer.
    pub fn collection_lock(&self) -> Result<CollectionLock> {
        let (path, file) = self.collection_lock_file()?;
        match file.try_lock() {
            Ok(()) => Ok(CollectionLock { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => Err(StoreError::Locked { path }),
            Err(std::fs::TryLockError::Error(error)) => Err(io(&path, error)),
        }
    }

    /// Publishes `bytes` as an object and returns its digest. An object already present under
    /// that digest is left as it is: two registrations of identical bytes share one object.
    pub fn publish_object(&self, bytes: &[u8]) -> Result<Digest> {
        let digest = Digest::of_bytes(bytes);
        self.install(&digest, |file| file.write_all(bytes))?;
        Ok(digest)
    }

    /// Publishes `bytes` whose digest the caller has just computed from these same bytes (a run
    /// bundle's manifest), so a large payload is not hashed a second time.
    pub(crate) fn publish_object_as(&self, bytes: &[u8], digest: &Digest) -> Result<()> {
        debug_assert_eq!(digest.size_bytes, bytes.len() as u64);
        self.install(digest, |file| file.write_all(bytes))
    }

    /// Publishes the file at `path` as an object without holding it in memory, and returns its
    /// digest. With `expected`, an object already present under it is not read again; the copy
    /// is hashed as it is made, and bytes that do not hash to the digest the file was published
    /// under (a file that changed, or an archive payload that was altered) are refused and
    /// nothing is published.
    pub fn publish_file(&self, path: &Path, expected: Option<&Digest>) -> Result<Digest> {
        let digest = match expected {
            Some(digest) => digest.clone(),
            None => File::open(path)
                .and_then(Digest::of_reader)
                .map_err(|e| io(path, e))?,
        };
        self.install(&digest, |file| {
            let actual = Digest::copy_hashing(File::open(path)?, file)?;
            if actual == digest {
                Ok(())
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "its bytes hash to {} ({} bytes), not {digest}",
                        actual.hex, actual.size_bytes
                    ),
                ))
            }
        })
        .map_err(|error| match error {
            StoreError::Io { error, .. } if error.kind() == std::io::ErrorKind::InvalidData => {
                StoreError::Invalid(format!("{} is altered: {error}", path.display()))
            }
            other => other,
        })?;
        Ok(digest)
    }

    /// Writes the object `digest` names through `objects/tmp/`: filled by `fill`, fsynced,
    /// renamed into place and made read-only, its directory fsynced. An object already present
    /// is left as it is and `fill` is not called.
    fn install(
        &self,
        digest: &Digest,
        fill: impl FnOnce(&mut File) -> std::io::Result<()>,
    ) -> Result<()> {
        let _guard = self.publication_guard()?;
        let target = self.object_path(digest);
        if target.exists() {
            return Ok(());
        }
        let tmp_dir = self.root.join(OBJECTS_TMP_DIR);
        fs::create_dir_all(&tmp_dir).map_err(|e| io(&tmp_dir, e))?;
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let temporary = tmp_dir.join(format!("{}.{}.{count}", digest.hex, std::process::id()));
        let result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            fill(&mut file)?;
            file.sync_all()?;
            drop(file);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            match fs::rename(&temporary, &target) {
                Ok(()) => {}
                // Another writer published the same bytes first: theirs is as good as ours.
                Err(_) if target.exists() => {
                    let _ = fs::remove_file(&temporary);
                }
                Err(error) => return Err(error),
            }
            let mut permissions = fs::metadata(&target)?.permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&target, permissions)?;
            if let Some(parent) = target.parent() {
                if let Ok(dir) = File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
            // The same bytes published again after a collection: present, not collected.
            match fs::remove_file(self.collected_path(digest)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            Ok(())
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary);
            return Err(io(&target, error));
        }
        Ok(())
    }

    /// The payload's state: present only when its bytes hash to its name; derivable when no
    /// object is kept but a filtered view pins the digest over a source that is present.
    pub fn payload_state(&self, digest: &Digest) -> PayloadState {
        match self.stored_state(digest) {
            PayloadState::Missing => match self.deriving_view(digest) {
                Some(view) => match self.data(&view.source) {
                    Ok(source) if self.stored_state(&source.payload) == PayloadState::Present => {
                        PayloadState::Derivable { view: view.view_id }
                    }
                    _ => PayloadState::Missing,
                },
                None => PayloadState::Missing,
            },
            state => state,
        }
    }

    /// The filtered view whose effective dataset is `digest`, if one is recorded.
    pub fn deriving_view(&self, digest: &Digest) -> Option<DataView> {
        self.list_ids(VIEWS_DIR)
            .ok()?
            .into_iter()
            .filter_map(|id| self.view(&id).ok())
            .find(|view| {
                !matches!(view.selection, Selection::Whole) && view.effective.digest == *digest
            })
    }

    /// A path holding the payload's bytes: its object, or for a derivable payload the cached
    /// derivation under `cache/derived/`, made from the view's source if it is absent and
    /// checked against the pinned digest. A cache entry whose bytes do not match is derived
    /// again, never served; a source that no longer resolves to the digest is refused by name.
    pub fn payload_path(&self, digest: &Digest) -> Result<PathBuf> {
        match self.payload_state(digest) {
            PayloadState::Present => Ok(self.object_path(digest)),
            PayloadState::Derivable { view } => self.derive(digest, &self.view(&view)?),
            other => Err(StoreError::Invalid(format!(
                "payload {digest} is {}: {}",
                other.word(),
                serde_json::to_string(&other).unwrap_or_default()
            ))),
        }
    }

    fn derive(&self, digest: &Digest, view: &DataView) -> Result<PathBuf> {
        let cache = self.root.join(DERIVED_CACHE_DIR);
        let target = cache.join(&digest.hex);
        if let Ok(cached) = File::open(&target).and_then(Digest::of_reader) {
            if cached == *digest {
                return Ok(target);
            }
        }
        let source = self.data(&view.source)?;
        let bytes =
            crate::views::resolve(&self.read_object(&source.payload)?, &view.selection)?.bytes;
        let derived = Digest::of_bytes(&bytes);
        if derived != *digest {
            return Err(StoreError::Invalid(format!(
                "view {} no longer resolves to its dataset {digest}: its selection gives {} ({} bytes)",
                view.view_id, derived.hex, derived.size_bytes
            )));
        }
        fs::create_dir_all(&cache).map_err(|e| io(&cache, e))?;
        let temporary = cache.join(format!("{}.{}.tmp", digest.hex, std::process::id()));
        let result = (|| -> std::io::Result<()> {
            let mut file = File::create(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            fs::rename(&temporary, &target)
        })();
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary);
            return Err(io(&target, error));
        }
        Ok(target)
    }

    /// The state of the stored object alone, with its markers; never derivable.
    fn stored_state(&self, digest: &Digest) -> PayloadState {
        let path = self.object_path(digest);
        match File::open(&path).and_then(Digest::of_reader) {
            Ok(actual) => {
                if actual == *digest {
                    PayloadState::Present
                } else {
                    PayloadState::Altered {
                        actual_hex: actual.hex,
                        actual_size: actual.size_bytes,
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match read_json::<WithheldMarker>(&self.withheld_path(digest)) {
                    Ok(WithheldMarker {
                        locator: Some(locator),
                        reason,
                        ..
                    }) => PayloadState::External { locator, reason },
                    Ok(marker) => PayloadState::Withheld {
                        reason: marker.reason,
                    },
                    Err(_) => match read_json::<CollectedMarker>(&self.collected_path(digest)) {
                        Ok(marker) => PayloadState::Collected {
                            recorded_at: marker.recorded_at,
                            runs: marker.runs,
                        },
                        Err(_) => PayloadState::Missing,
                    },
                }
            }
            Err(error) => PayloadState::Inaccessible {
                error: error.to_string(),
            },
        }
    }

    /// Reads a payload and checks it against its digest; any other state is the error.
    pub fn read_object(&self, digest: &Digest) -> Result<Vec<u8>> {
        let path = self.object_path(digest);
        match self.payload_state(digest) {
            PayloadState::Present => fs::read(&path).map_err(|e| io(&path, e)),
            PayloadState::Derivable { .. } => {
                let derived = self.payload_path(digest)?;
                fs::read(&derived).map_err(|e| io(&derived, e))
            }
            other => Err(StoreError::Invalid(format!(
                "payload {digest} is {}: {}",
                other.word(),
                serde_json::to_string(&other).unwrap_or_default()
            ))),
        }
    }

    /// Copies a payload to `target` without holding it in memory, hashing the copy as it is
    /// made: bytes that do not hash to the digest are refused and `target` removed. A payload
    /// in any state but present is the error, as for `read_object`.
    pub fn copy_object_to(&self, digest: &Digest, target: &Path) -> Result<()> {
        let path = self.object_path(digest);
        let opened = match File::open(&path) {
            Ok(file) => Ok(file),
            Err(_) if matches!(self.payload_state(digest), PayloadState::Derivable { .. }) => {
                let derived = self.payload_path(digest)?;
                File::open(&derived).map_err(|e| io(&derived, e))
            }
            Err(error) => Err(io(&path, error)),
        };
        let source = match opened {
            Ok(file) => file,
            Err(_) => {
                let state = self.payload_state(digest);
                return Err(StoreError::Invalid(format!(
                    "payload {digest} is {}: {}",
                    state.word(),
                    serde_json::to_string(&state).unwrap_or_default()
                )));
            }
        };
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
        }
        let copied = File::create(target)
            .and_then(|out| Digest::copy_hashing(source, out))
            .map_err(|e| io(target, e))?;
        if copied != *digest {
            let _ = fs::remove_file(target);
            return Err(StoreError::Invalid(format!(
                "payload {digest} is altered: its bytes hash to {} ({} bytes)",
                copied.hex, copied.size_bytes
            )));
        }
        Ok(())
    }

    /// Marks a payload withheld with `reason` and removes its object: what a restricted export
    /// does to a payload it does not ship (Stage 2 writes these; Stage 1 reads them).
    pub fn withhold(&self, digest: &Digest, reason: &str, recorded_at: &str) -> Result<()> {
        self.mark(digest, reason, recorded_at, None)
    }

    /// Marks a payload external: kept at `locator` outside the project, not read here. The
    /// object, if any, is removed, as for a withheld one; the state is distinct.
    pub fn withhold_external(
        &self,
        digest: &Digest,
        locator: &str,
        reason: &str,
        recorded_at: &str,
    ) -> Result<()> {
        self.mark(digest, reason, recorded_at, Some(locator.to_string()))
    }

    /// Records a payload as collected without a collection: what an import does for a payload
    /// its archive declares collected, so the record survives the move. A present object is
    /// left as it is.
    pub(crate) fn record_collected(
        &self,
        digest: &Digest,
        runs: &[String],
        recorded_at: &str,
    ) -> Result<()> {
        let _guard = self.publication_guard()?;
        if self.object_path(digest).exists() {
            return Ok(());
        }
        let marker = CollectedMarker {
            digest: digest.clone(),
            runs: runs.to_vec(),
            recorded_at: recorded_at.to_string(),
        };
        let path = self.collected_path(digest);
        write_json_atomically(&path, &marker).map_err(|e| io(&path, e))
    }

    fn mark(
        &self,
        digest: &Digest,
        reason: &str,
        recorded_at: &str,
        locator: Option<String>,
    ) -> Result<()> {
        let _guard = self.publication_guard()?;
        let marker = WithheldMarker {
            digest: digest.clone(),
            reason: reason.to_string(),
            recorded_at: recorded_at.to_string(),
            locator,
        };
        let path = self.withheld_path(digest);
        write_json_atomically(&path, &marker).map_err(|e| io(&path, e))?;
        let object = self.object_path(digest);
        if object.exists() {
            let mut permissions = fs::metadata(&object)
                .map_err(|e| io(&object, e))?
                .permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            fs::set_permissions(&object, permissions).map_err(|e| io(&object, e))?;
            fs::remove_file(&object).map_err(|e| io(&object, e))?;
        }
        Ok(())
    }

    // ---- manifests -----------------------------------------------------------------------

    fn manifest_file(&self, dir: &str, id: &str) -> PathBuf {
        self.root.join(manifest_path(dir, id))
    }

    /// Writes a manifest under its id. One that exists with the same bytes is discarded; one
    /// with other bytes is a conflict, never overwritten.
    pub fn write_manifest<T: Serialize>(
        &self,
        dir: &str,
        id: &str,
        value: &T,
    ) -> Result<ManifestWrite> {
        let path = self.manifest_file(dir, id);
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| StoreError::Parse {
            path: path.clone(),
            error: e.to_string(),
        })?;
        bytes.push(b'\n');
        self.write_manifest_bytes(dir, id, &bytes)
    }

    /// Writes a manifest's exact bytes under its id, by the same rule: an import carries a
    /// manifest's bytes as they were, so a merge into a store that holds it finds it identical.
    pub fn write_manifest_bytes(&self, dir: &str, id: &str, bytes: &[u8]) -> Result<ManifestWrite> {
        let _guard = self.publication_guard()?;
        let path = self.manifest_file(dir, id);
        if path.exists() {
            let existing = fs::read(&path).map_err(|e| io(&path, e))?;
            return if existing == bytes {
                Ok(ManifestWrite::Identical)
            } else {
                Err(StoreError::Conflict { path })
            };
        }
        write_file_atomically(&path, bytes).map_err(|e| io(&path, e))?;
        Ok(ManifestWrite::Written)
    }

    /// Replaces a manifest whatever it held: only for an attempt whose earlier record was
    /// `unknown` and is now reconciled; every other manifest is written once.
    pub fn replace_manifest<T: Serialize>(&self, dir: &str, id: &str, value: &T) -> Result<()> {
        let path = self.manifest_file(dir, id);
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| StoreError::Parse {
            path: path.clone(),
            error: e.to_string(),
        })?;
        bytes.push(b'\n');
        let _guard = self.publication_guard()?;
        write_file_atomically(&path, &bytes).map_err(|e| io(&path, e))
    }

    pub fn manifest_exists(&self, dir: &str, id: &str) -> bool {
        self.manifest_file(dir, id).is_file()
    }

    pub fn read_manifest<T: DeserializeOwned>(&self, dir: &str, id: &str) -> Result<T> {
        let path = self.manifest_file(dir, id);
        if !path.is_file() {
            return Err(StoreError::NotFound {
                kind: MANIFEST_DIRS
                    .iter()
                    .find(|(_, d)| *d == dir)
                    .map(|(kind, _)| *kind)
                    .unwrap_or("manifest"),
                id: id.to_string(),
            });
        }
        read_json(&path)
    }

    /// The ids under a manifest directory, sorted.
    pub fn list_ids(&self, dir: &str) -> Result<Vec<String>> {
        let path = self.root.join(dir);
        let mut ids = Vec::new();
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(ids),
            Err(error) => return Err(io(&path, error)),
        };
        for entry in entries {
            let entry = entry.map_err(|e| io(&path, e))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(stem) = name.strip_suffix(".json") {
                ids.push(id_from_file_stem(dir, stem));
            }
        }
        ids.sort();
        Ok(ids)
    }

    pub fn record_revision(&self, revision: &ModelRevision) -> Result<ManifestWrite> {
        revision.validate().map_err(StoreError::Invalid)?;
        self.write_manifest(REVISIONS_DIR, &revision.revision_id, revision)
    }

    pub fn record_data(&self, data: &DataArtifact) -> Result<ManifestWrite> {
        data.validate().map_err(StoreError::Invalid)?;
        self.write_manifest(DATA_DIR, &data.data_id, data)
    }

    pub fn record_view(&self, view: &DataView) -> Result<ManifestWrite> {
        view.validate().map_err(StoreError::Invalid)?;
        if !self.manifest_exists(DATA_DIR, &view.source) {
            return Err(StoreError::NotFound {
                kind: "data",
                id: view.source.clone(),
            });
        }
        self.write_manifest(VIEWS_DIR, &view.view_id, view)
    }

    pub fn record_analysis(&self, analysis: &Analysis) -> Result<ManifestWrite> {
        analysis.validate().map_err(StoreError::Invalid)?;
        if !self.manifest_exists(REVISIONS_DIR, &analysis.model) {
            return Err(StoreError::NotFound {
                kind: "revision",
                id: analysis.model.clone(),
            });
        }
        if !self.manifest_exists(VIEWS_DIR, &analysis.data) {
            return Err(StoreError::NotFound {
                kind: "view",
                id: analysis.data.clone(),
            });
        }
        self.write_manifest(ANALYSES_DIR, &analysis.analysis_id, analysis)
    }

    pub fn record_run(&self, run: &RunRecord) -> Result<ManifestWrite> {
        run.validate().map_err(StoreError::Invalid)?;
        let _guard = self.publication_guard()?;
        for digest in run.digests() {
            if !matches!(
                self.payload_state(digest),
                PayloadState::Present | PayloadState::Derivable { .. }
            ) {
                return Err(StoreError::Invalid(format!(
                    "run {} names payload {digest}, which is {}; objects are published before the manifests that name them",
                    run.run_id,
                    self.payload_state(digest).word()
                )));
            }
        }
        self.write_manifest(RUNS_DIR, &run.run_id, run)
    }

    pub fn record_attempt(&self, attempt: &Attempt) -> Result<ManifestWrite> {
        attempt.validate().map_err(StoreError::Invalid)?;
        if !self.manifest_exists(ANALYSES_DIR, &attempt.analysis_id) {
            return Err(StoreError::NotFound {
                kind: "analysis",
                id: attempt.analysis_id.clone(),
            });
        }
        if let Some(run_id) = &attempt.run_id {
            if !self.manifest_exists(RUNS_DIR, run_id) {
                return Err(StoreError::NotFound {
                    kind: "run",
                    id: run_id.clone(),
                });
            }
        }
        match self.write_manifest(ATTEMPTS_DIR, &attempt.attempt_id, attempt) {
            Err(StoreError::Conflict { path }) => {
                // The one replacement allowed: an attempt recorded `unknown` that a later
                // registration found ended.
                let existing: Attempt = read_json(&path)?;
                if existing.execution.state == mantra_jobs::JobState::Unknown
                    && attempt.execution.state != mantra_jobs::JobState::Unknown
                {
                    self.replace_manifest(ATTEMPTS_DIR, &attempt.attempt_id, attempt)?;
                    Ok(ManifestWrite::Written)
                } else {
                    Err(StoreError::Conflict { path })
                }
            }
            other => other,
        }
    }

    /// Records a comparison; every candidate it names must be an attempt of this store.
    /// A comparison computed before a collection removed a candidate's outputs is refused: once
    /// recorded it is a root, and the evidence behind it must still be here.
    pub fn record_comparison(&self, comparison: &Comparison) -> Result<ManifestWrite> {
        comparison.validate().map_err(StoreError::Invalid)?;
        let _guard = self.publication_guard()?;
        for candidate in &comparison.candidates {
            if !self.manifest_exists(ATTEMPTS_DIR, &candidate.attempt_id) {
                return Err(StoreError::NotFound {
                    kind: "attempt",
                    id: candidate.attempt_id.clone(),
                });
            }
            let Some(run_id) = self.attempt(&candidate.attempt_id)?.run_id else {
                continue;
            };
            let run = self.run(&run_id)?;
            if let Some(digest) = run
                .digests()
                .into_iter()
                .find(|digest| self.collected_path(digest).is_file())
            {
                return Err(StoreError::Invalid(format!(
                    "candidate {}'s output {digest} was collected after this comparison was computed; compute it again",
                    candidate.attempt_id
                )));
            }
        }
        self.write_manifest(COMPARISONS_DIR, &comparison.comparison_id, comparison)
    }

    /// Records a decision; its comparison and any decision it supersedes must be here. Nothing
    /// else is written and nothing is removed.
    pub fn record_decision(&self, decision: &Decision) -> Result<ManifestWrite> {
        decision.validate().map_err(StoreError::Invalid)?;
        if !self.manifest_exists(COMPARISONS_DIR, &decision.comparison) {
            return Err(StoreError::NotFound {
                kind: "comparison",
                id: decision.comparison.clone(),
            });
        }
        if let Some(earlier) = &decision.supersedes {
            if !self.manifest_exists(DECISIONS_DIR, earlier) {
                return Err(StoreError::NotFound {
                    kind: "decision",
                    id: earlier.clone(),
                });
            }
        }
        self.write_manifest(DECISIONS_DIR, &decision.decision_id, decision)
    }

    /// Records a data correction; both views must be here.
    pub fn record_correction(&self, correction: &DataCorrection) -> Result<ManifestWrite> {
        correction.validate().map_err(StoreError::Invalid)?;
        for view in [&correction.supersedes, &correction.by] {
            if !self.manifest_exists(VIEWS_DIR, view) {
                return Err(StoreError::NotFound {
                    kind: "view",
                    id: view.clone(),
                });
            }
        }
        self.write_manifest(CORRECTIONS_DIR, &correction.correction_id, correction)
    }

    /// Records a theme.
    pub fn record_theme(&self, theme: &ThemeRecord) -> Result<ManifestWrite> {
        theme.validate().map_err(StoreError::Invalid)?;
        self.write_manifest(THEMES_DIR, &theme.theme_id, theme)
    }

    /// Records a plotset; a theme record it starts from, the runs and attempts it pins and any
    /// plotset it supersedes must be here.
    pub fn record_plotset(&self, plotset: &Plotset) -> Result<ManifestWrite> {
        plotset.validate().map_err(StoreError::Invalid)?;
        self.plotset_references(plotset)
            .map_err(StoreError::Invalid)?;
        self.write_manifest(PLOTSETS_DIR, &plotset.plotset_id, plotset)
    }

    fn plotset_references(&self, plotset: &Plotset) -> std::result::Result<(), String> {
        use crate::figures::SourceRule;
        if plotset.theme.base.starts_with("thm:")
            && !self.manifest_exists(THEMES_DIR, &plotset.theme.base)
        {
            return Err(format!(
                "theme {} is not in the project",
                plotset.theme.base
            ));
        }
        for (name, rule) in &plotset.sources {
            match rule {
                SourceRule::Run { run } if !self.manifest_exists(RUNS_DIR, run) => {
                    return Err(format!("sources.{name}: run {run} is not in the project"));
                }
                SourceRule::Attempt { attempt } if !self.manifest_exists(ATTEMPTS_DIR, attempt) => {
                    return Err(format!(
                        "sources.{name}: attempt {attempt} is not in the project"
                    ));
                }
                _ => {}
            }
        }
        if let Some(earlier) = &plotset.supersedes {
            if !self.manifest_exists(PLOTSETS_DIR, earlier) {
                return Err(format!(
                    "superseded plotset {earlier} is not in the project"
                ));
            }
        }
        Ok(())
    }

    /// Records a figure; every object it names, the runs it read, its plotset and any figure it
    /// supersedes must be here.
    pub fn record_figure(&self, figure: &FigureManifest) -> Result<ManifestWrite> {
        figure.validate().map_err(StoreError::Invalid)?;
        self.figure_references(figure)
            .map_err(StoreError::Invalid)?;
        for digest in figure.payloads() {
            if self.payload_state(digest) != PayloadState::Present {
                return Err(StoreError::Invalid(format!(
                    "figure {}: object {digest} is not present",
                    figure.figure_id
                )));
            }
        }
        self.write_manifest(FIGURES_DIR, &figure.figure_id, figure)
    }

    fn figure_references(&self, figure: &FigureManifest) -> std::result::Result<(), String> {
        for source in &figure.sources {
            if !self.manifest_exists(RUNS_DIR, &source.run_id) {
                return Err(format!(
                    "source {}: run {} is not in the project",
                    source.name, source.run_id
                ));
            }
        }
        if let Some(plot) = &figure.plotset {
            if !self.manifest_exists(PLOTSETS_DIR, &plot.plotset_id) {
                return Err(format!("plotset {} is not in the project", plot.plotset_id));
            }
        }
        if let Some(earlier) = &figure.supersedes {
            if !self.manifest_exists(FIGURES_DIR, earlier) {
                return Err(format!("superseded figure {earlier} is not in the project"));
            }
        }
        Ok(())
    }

    /// Records a tuning inventory (issue #176): its request object, its base revision and view,
    /// every candidate's revision and analysis and every fold's views and analyses must be here.
    pub fn record_tuning_inventory(&self, inventory: &TuningInventory) -> Result<ManifestWrite> {
        inventory.validate().map_err(StoreError::Invalid)?;
        self.tuning_inventory_references(inventory)
            .map_err(StoreError::Invalid)?;
        if self.payload_state(&inventory.request) != PayloadState::Present {
            return Err(StoreError::Invalid(format!(
                "tuning inventory {}: request object {} is not present",
                inventory.inventory_id, inventory.request
            )));
        }
        self.write_manifest(TUNING_INVENTORIES_DIR, &inventory.inventory_id, inventory)
    }

    fn tuning_inventory_references(
        &self,
        inventory: &TuningInventory,
    ) -> std::result::Result<(), String> {
        let need = |dir: &str, id: &str, what: &str| {
            if self.manifest_exists(dir, id) {
                Ok(())
            } else {
                Err(format!("{what} {id} is not in the project"))
            }
        };
        need(REVISIONS_DIR, &inventory.base.revision_id, "base revision")?;
        need(VIEWS_DIR, &inventory.base.view_id, "base view")?;
        for candidate in &inventory.candidates {
            need(REVISIONS_DIR, &candidate.revision_id, "candidate revision")?;
            need(ANALYSES_DIR, &candidate.analysis_id, "candidate analysis")?;
            for fold in &candidate.folds {
                need(ANALYSES_DIR, &fold.analysis_id, "fold analysis")?;
            }
        }
        if let Some(held) = &inventory.held_out {
            for views in &held.views {
                need(VIEWS_DIR, &views.training_view, "training view")?;
                need(VIEWS_DIR, &views.held_out_view, "held-out view")?;
            }
        }
        Ok(())
    }

    /// Records a tuning report: its inventory, every attempt it names, its comparison and
    /// decision and any report it supersedes must be here.
    pub fn record_tuning_report(&self, report: &TuningReport) -> Result<ManifestWrite> {
        report.validate().map_err(StoreError::Invalid)?;
        self.tuning_report_references(report)
            .map_err(StoreError::Invalid)?;
        self.write_manifest(TUNING_REPORTS_DIR, &report.report_id, report)
    }

    /// A report is checked against the manifests it names: its candidates are its inventory's,
    /// in canonical order, with the inventory's counts of duplicate and infeasible tuples, and
    /// every attempt it lists is an attempt of the project whose activity names this inventory,
    /// this candidate and the role the report gives it.
    fn tuning_report_references(&self, report: &TuningReport) -> std::result::Result<(), String> {
        let inventory = self.tuning_inventory(&report.inventory).map_err(|_| {
            format!(
                "tuning inventory {} is not in the project",
                report.inventory
            )
        })?;
        let keys: Vec<&str> = report.candidates.iter().map(|c| c.key.as_str()).collect();
        let frozen: Vec<&str> = inventory
            .candidates
            .iter()
            .map(|c| c.key.as_str())
            .collect();
        if keys != frozen {
            return Err(format!(
                "the report's candidates are not inventory {}'s, in its order",
                inventory.inventory_id
            ));
        }
        if report.counts.duplicate_tuples != inventory.counts.duplicates
            || report.counts.infeasible_tuples != inventory.counts.infeasible
            || report.request_hash != inventory.request_hash
        {
            return Err(format!(
                "the report's tuple counts or request are not inventory {}'s",
                inventory.inventory_id
            ));
        }
        for candidate in &report.candidates {
            for trial in &candidate.attempts {
                let attempt = self.attempt(&trial.attempt_id).map_err(|_| {
                    format!(
                        "candidate {}: attempt {} is not in the project",
                        candidate.label, trial.attempt_id
                    )
                })?;
                let linked = attempt.activity.as_ref().is_some_and(|activity| {
                    activity.kind == crate::tuning::TUNING_ACTIVITY
                        && activity.record == report.inventory
                        && activity.member == candidate.key
                        && activity.role == trial.role
                        && activity.fold == trial.fold
                });
                if !linked {
                    return Err(format!(
                        "candidate {}: attempt {} is not linked to inventory {} as its {} trial",
                        candidate.label, trial.attempt_id, report.inventory, trial.role
                    ));
                }
            }
        }
        for (dir, id) in [
            (COMPARISONS_DIR, &report.comparison),
            (DECISIONS_DIR, &report.decision),
            (TUNING_REPORTS_DIR, &report.supersedes),
        ] {
            if let Some(id) = id {
                if !self.manifest_exists(dir, id) {
                    return Err(format!("{id} is not in the project"));
                }
            }
        }
        Ok(())
    }

    pub fn tuning_inventory(&self, id: &str) -> Result<TuningInventory> {
        self.read_manifest(TUNING_INVENTORIES_DIR, id)
    }

    pub fn tuning_report(&self, id: &str) -> Result<TuningReport> {
        self.read_manifest(TUNING_REPORTS_DIR, id)
    }

    pub fn theme(&self, id: &str) -> Result<ThemeRecord> {
        self.read_manifest(THEMES_DIR, id)
    }

    pub fn plotset(&self, id: &str) -> Result<Plotset> {
        self.read_manifest(PLOTSETS_DIR, id)
    }

    pub fn figure(&self, id: &str) -> Result<FigureManifest> {
        self.read_manifest(FIGURES_DIR, id)
    }

    pub fn comparison(&self, id: &str) -> Result<Comparison> {
        self.read_manifest(COMPARISONS_DIR, id)
    }

    pub fn decision(&self, id: &str) -> Result<Decision> {
        self.read_manifest(DECISIONS_DIR, id)
    }

    pub fn revision(&self, id: &str) -> Result<ModelRevision> {
        self.read_manifest(REVISIONS_DIR, id)
    }

    pub fn data(&self, id: &str) -> Result<DataArtifact> {
        self.read_manifest(DATA_DIR, id)
    }

    pub fn view(&self, id: &str) -> Result<DataView> {
        self.read_manifest(VIEWS_DIR, id)
    }

    pub fn analysis(&self, id: &str) -> Result<Analysis> {
        self.read_manifest(ANALYSES_DIR, id)
    }

    pub fn attempt(&self, id: &str) -> Result<Attempt> {
        self.read_manifest(ATTEMPTS_DIR, id)
    }

    pub fn run(&self, id: &str) -> Result<RunRecord> {
        self.read_manifest(RUNS_DIR, id)
    }

    /// The one artifact of `kind` a run holds (issue #430: `mantra project artifact`), with the
    /// run it was read from. `id` is a run id or an attempt id, the latter read through the run
    /// it recorded. Refused by name: an id that is neither, an attempt that recorded no run, a
    /// run that holds no artifact of `kind` (its kinds listed), one that holds more than one, and
    /// a payload in any state but present (withheld, external, collected, missing, altered:
    /// its bytes no longer hash to its digest).
    pub fn run_artifact(
        &self,
        id: &str,
        kind: &str,
    ) -> Result<(RunRecord, crate::run_record::RecordArtifactEntry)> {
        let run_id = if id.starts_with("run-") {
            id.to_string()
        } else if mantra_jobs::JobId::parse(id).is_ok() {
            let attempt = self.attempt(id)?;
            attempt.run_id.ok_or_else(|| {
                StoreError::Invalid(format!(
                    "attempt {id} recorded no run (it is {}); it has no artifacts",
                    attempt.execution.state.word()
                ))
            })?
        } else {
            let (manifest_kind, _) = self.manifest_by_id(id)?;
            return Err(StoreError::Invalid(format!(
                "{id} is a {manifest_kind}, not a run or an attempt; only a run holds artifacts"
            )));
        };
        let run = self.run(&run_id)?;
        let matching: Vec<_> = run.artifacts.iter().filter(|a| a.kind == kind).collect();
        let entry = match matching.as_slice() {
            [one] => (*one).clone(),
            [] => {
                let kinds: std::collections::BTreeSet<&str> =
                    run.artifacts.iter().map(|a| a.kind.as_str()).collect();
                return Err(StoreError::Invalid(format!(
                    "run {run_id} holds no artifact of kind `{kind}`; its kinds are {}",
                    if kinds.is_empty() {
                        "none".to_string()
                    } else {
                        kinds.into_iter().collect::<Vec<_>>().join(", ")
                    }
                )));
            }
            many => {
                return Err(StoreError::Invalid(format!(
                    "run {run_id} holds {} artifacts of kind `{kind}` ({}); name one by its \
                     digest instead",
                    many.len(),
                    many.iter()
                        .map(|a| format!("{} at {}", a.name, a.path))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        };
        match self.payload_state(&entry.digest) {
            PayloadState::Present => Ok((run, entry)),
            PayloadState::Altered {
                actual_hex,
                actual_size,
            } => Err(StoreError::Invalid(format!(
                "artifact `{kind}` ({}) of run {run_id} does not match its digest: the store's \
                 object {} hashes to {actual_hex} ({actual_size} bytes)",
                entry.path, entry.digest
            ))),
            other => Err(StoreError::Invalid(format!(
                "artifact `{kind}` ({}) of run {run_id} is {}: {}",
                entry.path,
                other.word(),
                serde_json::to_string(&other).unwrap_or_default()
            ))),
        }
    }

    /// Any manifest by id, as JSON, with the kind its id names.
    pub fn manifest_by_id(&self, id: &str) -> Result<(&'static str, serde_json::Value)> {
        let dir = match id.split(':').next() {
            Some("rev") => REVISIONS_DIR,
            Some("data") => DATA_DIR,
            Some("view") => VIEWS_DIR,
            Some("an") => ANALYSES_DIR,
            Some("cmp") => COMPARISONS_DIR,
            Some("dec") => DECISIONS_DIR,
            Some("cor") => CORRECTIONS_DIR,
            Some("thm") => THEMES_DIR,
            Some("pls") => PLOTSETS_DIR,
            Some("fig") => FIGURES_DIR,
            Some("tinv") => TUNING_INVENTORIES_DIR,
            Some("tun") => TUNING_REPORTS_DIR,
            _ if id.starts_with("run-") => RUNS_DIR,
            _ => ATTEMPTS_DIR,
        };
        let kind = MANIFEST_DIRS
            .iter()
            .find(|(_, d)| *d == dir)
            .map(|(kind, _)| *kind)
            .unwrap_or("manifest");
        Ok((kind, self.read_manifest(dir, id)?))
    }

    // ---- refs ----------------------------------------------------------------------------

    pub fn refs(&self) -> Result<ProjectRefs> {
        read_json(&self.root.join(REFS_FILE))
    }

    /// Resolves a name to its target, or passes an id through.
    pub fn resolve(&self, name_or_id: &str) -> Result<String> {
        if name_or_id.contains(':')
            || mantra_jobs::JobId::parse(name_or_id).is_ok()
            || name_or_id.starts_with("run-")
        {
            return Ok(name_or_id.to_string());
        }
        let refs = self.refs()?;
        refs.refs
            .get(name_or_id)
            .map(|target| target.id.clone())
            .ok_or_else(|| StoreError::NotFound {
                kind: "ref",
                id: name_or_id.to_string(),
            })
    }

    /// Replaces the refs under the writer lock. With `expected` the write is a compare-and-swap:
    /// the generation on disk must be the one the caller read, and the new file carries the next.
    /// Without it the current generation is taken under the lock.
    pub fn update_refs(
        &self,
        expected: Option<u64>,
        edit: impl FnOnce(&mut BTreeMap<String, RefTarget>),
    ) -> Result<ProjectRefs> {
        let lock_path = self.root.join(LOCK_FILE);
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| io(&lock_path, e))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(StoreError::Locked { path: lock_path });
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(io(&lock_path, error)),
        }
        let result = (|| {
            let mut refs = self.refs()?;
            if let Some(expected) = expected {
                if refs.generation != expected {
                    return Err(StoreError::RefsMoved {
                        expected,
                        found: refs.generation,
                    });
                }
            }
            edit(&mut refs.refs);
            for (name, target) in &refs.refs {
                if name.contains(':') || name.is_empty() {
                    return Err(StoreError::Invalid(format!(
                        "ref name `{name}` is empty or holds a colon"
                    )));
                }
                if !self.manifest_exists(ref_dir(target.kind), &target.id) {
                    return Err(StoreError::Invalid(format!(
                        "ref `{name}` names {}, which is not in the project",
                        target.id
                    )));
                }
            }
            refs.generation += 1;
            let path = self.root.join(REFS_FILE);
            write_json_atomically(&path, &refs).map_err(|e| io(&path, e))?;
            Ok(refs)
        })();
        let _ = lock.unlock();
        result
    }

    /// Points `name` at `target`, under the lock.
    pub fn set_ref(&self, name: &str, target: RefTarget) -> Result<ProjectRefs> {
        self.update_refs(None, |refs| {
            refs.insert(name.to_string(), target);
        })
    }

    // ---- verification --------------------------------------------------------------------

    /// Parses and validates every manifest, resolves every payload they name, and every ref.
    /// `verify`, and every filtered view re-resolved from its source and held to the digest it
    /// pins: a selection whose bytes no longer resolve fails its view by name. The ordinary
    /// verification does not re-resolve; every materialization of a derived dataset does.
    pub fn verify_rederiving(&self) -> Result<StoreVerification> {
        let mut report = self.verify()?;
        for check in report.manifests.iter_mut().filter(|m| m.kind == "view") {
            let Ok(view) = self.view(&check.id) else {
                continue;
            };
            if matches!(view.selection, Selection::Whole) {
                continue;
            }
            let outcome = self
                .data(&view.source)
                .and_then(|source| self.read_object(&source.payload))
                .and_then(|bytes| crate::views::resolve(&bytes, &view.selection));
            match outcome {
                Ok(resolved) if resolved.effective == view.effective => {}
                Ok(resolved) => check.errors.push(format!(
                    "its selection resolves to {} ({} records, {} subjects), not the pinned {} ({} records, {} subjects)",
                    resolved.effective.digest,
                    resolved.effective.record_count,
                    resolved.effective.subject_count,
                    view.effective.digest,
                    view.effective.record_count,
                    view.effective.subject_count
                )),
                Err(error) => check.errors.push(format!("its selection does not resolve: {error}")),
            }
        }
        report.valid = report.valid && report.manifests.iter().all(|m| m.errors.is_empty());
        Ok(report)
    }

    pub fn verify(&self) -> Result<StoreVerification> {
        let mut manifests = Vec::new();
        let mut referenced: BTreeMap<String, (Digest, Vec<String>)> = BTreeMap::new();
        let mut counts: BTreeMap<String, u64> = BTreeMap::new();
        let mut reference = |digest: &Digest, by: &str| {
            referenced
                .entry(digest.hex.clone())
                .or_insert_with(|| (digest.clone(), Vec::new()))
                .1
                .push(by.to_string());
        };
        for (kind, dir) in MANIFEST_DIRS {
            for id in self.list_ids(dir)? {
                *counts.entry(plural(kind).to_string()).or_default() += 1;
                let mut errors = Vec::new();
                let path = self.manifest_file(dir, &id);
                let outcome: std::result::Result<(), String> = match *kind {
                    "revision" => read_json::<ModelRevision>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            reference(&m.model.digest, &id);
                            for digest in m.derivation.objects() {
                                reference(digest, &id);
                            }
                            Ok(())
                        }),
                    "data" => read_json::<DataArtifact>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            reference(&m.payload, &id);
                            Ok(())
                        }),
                    "view" => read_json::<DataView>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            let source = self.data(&m.source).map_err(|_| {
                                format!("source {} is not in the project", m.source)
                            })?;
                            match &m.selection {
                                // A whole view is its source's payload; a filtered one is derived
                                // from it, so verifying the source verifies what it derives from.
                                Selection::Whole => {
                                    if m.effective.digest != source.payload {
                                        return Err(format!(
                                            "a whole view of {} pins {}, not its payload {}",
                                            m.source, m.effective.digest, source.payload
                                        ));
                                    }
                                    reference(&m.effective.digest, &id);
                                }
                                Selection::Select { .. } => {
                                    reference(&m.effective.digest, &id);
                                }
                            }
                            Ok(())
                        }),
                    "analysis" => read_json::<Analysis>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            reference(&m.runtime_policy, &id);
                            for request in m.requests.values() {
                                reference(&request.digest, &id);
                            }
                            Ok(())
                        }),
                    "attempt" => read_json::<Attempt>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| m.validate()),
                    "run" => read_json::<RunRecord>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            for digest in m.digests() {
                                reference(digest, &id);
                            }
                            Ok(())
                        }),
                    "comparison" => read_json::<Comparison>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            for candidate in &m.candidates {
                                if !self.manifest_exists(ATTEMPTS_DIR, &candidate.attempt_id) {
                                    return Err(format!(
                                        "candidate {} is not an attempt of the project",
                                        candidate.attempt_id
                                    ));
                                }
                            }
                            Ok(())
                        }),
                    "decision" => read_json::<Decision>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            if !self.manifest_exists(COMPARISONS_DIR, &m.comparison) {
                                return Err(format!(
                                    "comparison {} is not in the project",
                                    m.comparison
                                ));
                            }
                            if let Some(earlier) = &m.supersedes {
                                if !self.manifest_exists(DECISIONS_DIR, earlier) {
                                    return Err(format!(
                                        "superseded decision {earlier} is not in the project"
                                    ));
                                }
                            }
                            Ok(())
                        }),
                    "correction" => read_json::<DataCorrection>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            for view in [&m.supersedes, &m.by] {
                                if !self.manifest_exists(VIEWS_DIR, view) {
                                    return Err(format!("view {view} is not in the project"));
                                }
                            }
                            Ok(())
                        }),
                    "theme" => read_json::<ThemeRecord>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| m.validate()),
                    "plotset" => read_json::<Plotset>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            self.plotset_references(&m)
                        }),
                    "figure" => read_json::<FigureManifest>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            for digest in m.payloads() {
                                reference(digest, &id);
                            }
                            self.figure_references(&m)
                        }),
                    "tuning-inventory" => read_json::<TuningInventory>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            reference(&m.request, &id);
                            self.tuning_inventory_references(&m)
                        }),
                    "tuning-report" => read_json::<TuningReport>(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            m.validate()?;
                            self.tuning_report_references(&m)
                        }),
                    other => unreachable!("manifest kind {other}"),
                };
                if let Err(error) = outcome {
                    errors.push(error);
                }
                manifests.push(ManifestCheck {
                    kind: kind.to_string(),
                    id,
                    errors,
                });
            }
        }
        let payloads: Vec<PayloadCheck> = referenced
            .into_values()
            .map(|(digest, referenced_by)| PayloadCheck {
                state: self.payload_state(&digest),
                digest,
                referenced_by,
            })
            .collect();
        let refs = self.refs()?;
        let dangling_refs: Vec<String> = refs
            .refs
            .iter()
            .filter(|(_, target)| !self.manifest_exists(ref_dir(target.kind), &target.id))
            .map(|(name, _)| name.clone())
            .collect();
        for payload in &payloads {
            *counts
                .entry(format!("payloads_{}", payload.state.word()))
                .or_default() += 1;
        }
        // A withheld or external payload is a declared absence, counted by its own word; the
        // project is still not whole here, so it does not verify as one that is. A collected
        // one is the project's own recorded retention decision (section 18), counted by its
        // word, and the project is whole by its own rules.
        let valid = manifests.iter().all(|m| m.errors.is_empty())
            && payloads.iter().all(|p| {
                matches!(
                    p.state,
                    PayloadState::Present
                        | PayloadState::Derivable { .. }
                        | PayloadState::Collected { .. }
                )
            })
            && dangling_refs.is_empty();
        Ok(StoreVerification {
            project_id: self.project.project_id.clone(),
            valid,
            manifests,
            payloads,
            dangling_refs,
            counts,
        })
    }
}

/// The id a manifest file name encodes: `rev-<hex>.json` holds `rev:<hex>`, an attempt or run
/// file holds its name.
pub fn id_from_file_stem(dir: &str, stem: &str) -> String {
    let prefix = match dir {
        REVISIONS_DIR => Some(IdKind::Revision.prefix()),
        DATA_DIR => Some(IdKind::Data.prefix()),
        VIEWS_DIR => Some(IdKind::View.prefix()),
        ANALYSES_DIR => Some(IdKind::Analysis.prefix()),
        COMPARISONS_DIR => Some(IdKind::Comparison.prefix()),
        DECISIONS_DIR => Some(IdKind::Decision.prefix()),
        CORRECTIONS_DIR => Some(IdKind::Correction.prefix()),
        THEMES_DIR => Some(IdKind::Theme.prefix()),
        PLOTSETS_DIR => Some(IdKind::Plotset.prefix()),
        FIGURES_DIR => Some(IdKind::Figure.prefix()),
        TUNING_INVENTORIES_DIR => Some(IdKind::TuningInventory.prefix()),
        TUNING_REPORTS_DIR => Some(IdKind::TuningReport.prefix()),
        _ => None,
    };
    match prefix {
        Some(prefix) => match stem.strip_prefix(prefix).and_then(|r| r.strip_prefix('-')) {
            Some(hex) => format!("{prefix}:{hex}"),
            None => stem.to_string(),
        },
        None => stem.to_string(),
    }
}

/// Reads and parses a JSON file, naming the file in the error.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|e| io(path, e))?;
    serde_json::from_slice(&bytes).map_err(|e| StoreError::Parse {
        path: path.to_path_buf(),
        error: e.to_string(),
    })
}
