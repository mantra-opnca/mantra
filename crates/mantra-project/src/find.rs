//! `mantra project find` (issue #467): the projects under a directory, so that a frontend does not
//! have to know which directories of a store are its own.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::archive::ARCHIVE_FILE;
use crate::layout::{
    INDEX_DIR, JOBS_DIR, LAYOUT_VERSION, MANIFESTS_DIR, OBJECTS_DIR, PROJECT_FILE, STEPS_DIR,
};
use crate::store::{manifest_kinds, Store, StoreError};

type Result<T> = std::result::Result<T, StoreError>;

pub const PROJECT_FIND_SCHEMA: &str = "mantra.project-find/v1alpha1";

/// The projects under a directory (`mantra project find`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectFind {
    /// Always `mantra.project-find/v1alpha1`.
    pub schema_version: String,
    /// The directory searched, as it was given.
    pub root: PathBuf,
    /// How many directories below `root` were searched; absent is all of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth: Option<usize>,
    /// Every project found, by path.
    pub projects: Vec<FoundProject>,
    /// Directories that could not be read, each with the reason: a project below one is not
    /// listed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unread: Vec<UnreadDirectory>,
}

/// One project. What its `project.json` does not say is null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoundProject {
    /// The project's directory, `root` joined with the way to it.
    pub path: PathBuf,
    pub project_id: Option<String>,
    pub name: Option<String>,
    pub layout_version: Option<u32>,
    /// Whether this version of MANTRA opens it.
    pub opens: bool,
    /// Why it does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The generation of `refs.json`, which every change of a name raises; null where the project
    /// does not open.
    pub refs_generation: Option<u64>,
    /// Manifests by kind, under the names `mantra project ls --kind` takes, a kind with none
    /// included; null where the project does not open.
    pub manifests: Option<BTreeMap<String, usize>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnreadDirectory {
    pub path: PathBuf,
    pub reason: String,
}

/// The directories a project keeps for itself, never searched. `cache` holds `cache/derived`.
const STORE_DIRS: &[&str] = &[
    OBJECTS_DIR,
    MANIFESTS_DIR,
    JOBS_DIR,
    STEPS_DIR,
    INDEX_DIR,
    "cache",
];

/// Finds the projects at and under `root`, down to `max_depth` directories below it (0 is `root`
/// alone). A project's own directories are not searched, but others inside it are, so a nested
/// project is found. An archive (`project export`) also holds a `project.json` and is not a
/// project: it is skipped with everything in it. Symbolic links are not followed.
pub fn find_projects(root: &Path, max_depth: Option<usize>) -> Result<ProjectFind> {
    if !root.is_dir() {
        return Err(StoreError::Io {
            path: root.to_path_buf(),
            error: std::io::Error::from(std::io::ErrorKind::NotADirectory),
        });
    }
    let mut found = ProjectFind {
        schema_version: PROJECT_FIND_SCHEMA.into(),
        root: root.to_path_buf(),
        max_depth,
        projects: Vec::new(),
        unread: Vec::new(),
    };
    let mut pending = vec![(root.to_path_buf(), 0)];
    while let Some((dir, depth)) = pending.pop() {
        if dir.join(ARCHIVE_FILE).is_file() {
            continue;
        }
        let is_project = dir.join(PROJECT_FILE).is_file();
        if is_project {
            found.projects.push(describe(&dir));
        }
        if max_depth.is_some_and(|limit| depth >= limit) {
            continue;
        }
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) => {
                found.unread.push(UnreadDirectory {
                    path: dir,
                    reason: error.to_string(),
                });
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    found.unread.push(UnreadDirectory {
                        path: dir.clone(),
                        reason: error.to_string(),
                    });
                    continue;
                }
            };
            // `file_type` does not follow a symbolic link.
            if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let name = entry.file_name();
            if is_project && STORE_DIRS.iter().any(|own| name == *own) {
                continue;
            }
            pending.push((entry.path(), depth + 1));
        }
    }
    found.projects.sort_by(|a, b| a.path.cmp(&b.path));
    found.unread.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(found)
}

/// What a directory holding a `project.json` says of itself, one this version cannot open too.
fn describe(dir: &Path) -> FoundProject {
    let declared = fs::read(dir.join(PROJECT_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or(Value::Null);
    let text = |field: &str| declared[field].as_str().map(str::to_string);
    let layout_version = declared["layout_version"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok());
    let mut project = FoundProject {
        path: dir.to_path_buf(),
        project_id: text("project_id"),
        name: text("name"),
        layout_version,
        opens: false,
        reason: None,
        refs_generation: None,
        manifests: None,
    };
    if let Some(found) = layout_version.filter(|v| *v != LAYOUT_VERSION) {
        // Said first: a later layout may also have fields this version refuses.
        project.reason = Some(
            StoreError::Layout {
                found,
                supported: LAYOUT_VERSION,
            }
            .to_string(),
        );
        return project;
    }
    let read = Store::open(dir).and_then(|store| {
        let generation = store.refs()?.generation;
        let counts = manifest_kinds()
            .map(|(_, listing, kind_dir)| {
                Ok((listing.to_string(), store.list_ids(kind_dir)?.len()))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok((generation, counts))
    });
    match read {
        Ok((generation, counts)) => {
            project.opens = true;
            project.refs_generation = Some(generation);
            project.manifests = Some(counts);
        }
        Err(error) => project.reason = Some(error.to_string()),
    }
    project
}
