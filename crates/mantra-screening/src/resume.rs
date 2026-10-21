//! Checkpoints (issue #50): a completed candidate's evaluation is written whole, by temporary
//! file and rename, under the request's hash, so an interrupted run resumes without evaluating
//! it again or counting any stage twice. What was reused is written beside the checkpoints and
//! said on stderr; it never enters the report, so a resumed report is byte-identical to a fresh
//! one.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use mantra_types::{MantraError, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct Checkpoint {
    dir: PathBuf,
}

impl Checkpoint {
    /// Checkpoints under `dir/<request_hash>/`.
    pub fn new(dir: impl Into<PathBuf>, request_hash: &str) -> Result<Self> {
        let dir = dir.into().join(request_hash);
        fs::create_dir_all(&dir).map_err(|e| MantraError::Io(e.to_string()))?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.json", name.replace(':', "_")))
    }

    /// The checkpoint `name`, where one was written.
    pub fn load<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>> {
        let path = self.path(name);
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(|e| MantraError::Io(e.to_string()))?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| MantraError::Serialization(format!("{}: {e}", path.display())))
    }

    /// Writes `value` as the checkpoint `name`: a temporary file, synced, then renamed.
    pub fn store<T: Serialize>(&self, name: &str, value: &T) -> Result<()> {
        let path = self.path(name);
        let temporary = path.with_extension("json.tmp");
        let bytes =
            serde_json::to_vec(value).map_err(|e| MantraError::Serialization(e.to_string()))?;
        let mut file = fs::File::create(&temporary).map_err(|e| MantraError::Io(e.to_string()))?;
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|e| MantraError::Io(e.to_string()))?;
        fs::rename(&temporary, &path).map_err(|e| MantraError::Io(e.to_string()))
    }

    /// Records what a run reused, beside the checkpoints.
    pub fn note_reuse(&self, reused: &[String], evaluated: &[String]) -> Result<()> {
        self.store(
            "summary",
            &serde_json::json!({
                "reused_candidates": reused,
                "evaluated_candidates": evaluated,
            }),
        )
    }
}
