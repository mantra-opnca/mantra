//! An append-only NDJSON checkpoint of keyed outcomes (issue #238; lifted from the MIE design
//! evaluation of issue #237): each line one outcome, a resumed run reading every line first. A
//! checkpoint opened with a fingerprint starts with a header line naming it, and a file whose
//! header names another, or that holds outcomes under no header, is refused by name: outcomes
//! computed for one request are never read as another's. A last line cut short by an interruption
//! is no outcome: it is removed, and its outcome is computed again.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use mantra_types::{MantraError, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    checkpoint_of: String,
}

/// The fingerprint of what a checkpoint's outcomes were computed from: the SHA-256 of the parts,
/// each prefixed by its length, so that no two lists of parts share a digest by concatenation.
pub fn fingerprint(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// A checkpoint of outcomes `V`, each under the key `key` gives it.
pub struct Checkpoint<V> {
    path: PathBuf,
    done: BTreeMap<String, V>,
    writer: Mutex<std::fs::File>,
}

impl<V: Serialize + DeserializeOwned + Clone> Checkpoint<V> {
    /// Opens (or creates) the checkpoint at `path`. With a `fingerprint`, a new file gets a
    /// header naming it and an existing one must carry the same header.
    pub fn open(
        path: &Path,
        fingerprint: Option<&str>,
        key: impl Fn(&V) -> String,
    ) -> Result<Self> {
        let refuse = |what: String| {
            MantraError::Validation(format!("checkpoint {}: {what}", path.display()))
        };
        let io = |error: std::io::Error| refuse(error.to_string());
        let mut done = BTreeMap::new();
        let mut header = None;
        if path.exists() {
            let mut text = std::fs::read_to_string(path).map_err(io)?;
            if !text.is_empty() && !text.ends_with('\n') {
                let whole = text.rfind('\n').map_or(0, |end| end + 1);
                if serde_json::from_str::<serde_json::Value>(&text[whole..]).is_ok() {
                    text.push('\n');
                } else {
                    text.truncate(whole);
                }
                std::fs::write(path, &text).map_err(io)?;
            }
            for (index, line) in text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .enumerate()
            {
                if index == 0 {
                    if let Ok(found) = serde_json::from_str::<Header>(line) {
                        header = Some(found.checkpoint_of);
                        continue;
                    }
                }
                let outcome: V = serde_json::from_str(line)
                    .map_err(|error| refuse(format!("a line is not an outcome ({error})")))?;
                done.insert(key(&outcome), outcome);
            }
        }
        match (fingerprint, &header) {
            (Some(expected), Some(found)) if expected != found => {
                return Err(refuse(format!(
                    "it holds the outcomes of other inputs (fingerprint {found}, this run's is \
                     {expected})"
                )))
            }
            (Some(_), None) if !done.is_empty() => {
                return Err(refuse(
                    "it holds outcomes under no fingerprint, so what they were computed from is \
                     not known"
                        .into(),
                ))
            }
            _ => {}
        }
        let mut writer = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io)?;
        if let (Some(expected), None) = (fingerprint, &header) {
            use std::io::Write;
            let mut line = serde_json::to_vec(&Header {
                checkpoint_of: expected.into(),
            })
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
            line.push(b'\n');
            writer
                .write_all(&line)
                .and_then(|()| writer.flush())
                .map_err(io)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            done,
            writer: Mutex::new(writer),
        })
    }

    /// The outcome read under `key` when the checkpoint was opened.
    pub fn completed(&self, key: &str) -> Option<V> {
        self.done.get(key).cloned()
    }

    /// How many outcomes were read when the checkpoint was opened.
    pub fn len(&self) -> usize {
        self.done.len()
    }

    pub fn is_empty(&self) -> bool {
        self.done.is_empty()
    }

    /// Appends one outcome and flushes it.
    pub fn record(&self, outcome: &V) -> Result<()> {
        use std::io::Write;
        let mut line = serde_json::to_vec(outcome)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        line.push(b'\n');
        let mut writer = self
            .writer
            .lock()
            .expect("the checkpoint writer is not poisoned");
        writer
            .write_all(&line)
            .and_then(|()| writer.flush())
            .map_err(|error| {
                MantraError::Validation(format!("checkpoint {}: {error}", self.path.display()))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Outcome {
        replicate: usize,
        value: f64,
    }

    fn key(outcome: &Outcome) -> String {
        outcome.replicate.to_string()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mantra-checkpoint-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("checkpoint.ndjson")
    }

    #[test]
    fn a_reopened_checkpoint_holds_what_was_recorded_and_the_last_line_of_a_key_wins() {
        let path = scratch("reopen");
        {
            let store = Checkpoint::open(&path, Some("abc"), key).unwrap();
            assert!(store.is_empty());
            for (replicate, value) in [(0, 1.0), (1, 2.0), (0, 3.0)] {
                store.record(&Outcome { replicate, value }).unwrap();
            }
            // What is recorded in this run is not read back by it.
            assert!(store.completed("0").is_none());
        }
        let store = Checkpoint::<Outcome>::open(&path, Some("abc"), key).unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.completed("0").unwrap().value, 3.0);
        assert_eq!(store.completed("1").unwrap().value, 2.0);
        assert!(store.completed("2").is_none());
        // One header however often the file is opened.
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.matches("checkpoint_of").count(), 1);
        assert_eq!(text.lines().count(), 4);
    }

    #[test]
    fn what_is_no_checkpoint_is_refused_by_its_path() {
        let path = scratch("unreadable");
        let open = |path: &Path| match Checkpoint::<Outcome>::open(path, None, key) {
            Ok(_) => panic!("{} was opened", path.display()),
            Err(error) => error.to_string(),
        };
        // A directory cannot be read, and a file in one that is not there cannot be made.
        let directory = path.parent().unwrap();
        for wrong in [directory.to_path_buf(), directory.join("gone/outcomes")] {
            let said = open(&wrong);
            assert!(said.contains(&wrong.display().to_string()), "{said}");
        }
        std::fs::write(&path, "{\"replicate\": 1}\n").unwrap();
        let said = open(&path);
        assert!(said.contains("a line is not an outcome"), "{said}");
    }

    #[test]
    fn a_last_line_cut_short_is_computed_again_and_a_whole_one_is_kept() {
        let path = scratch("torn");
        Checkpoint::<Outcome>::open(&path, Some("abc"), key).unwrap();
        let header = std::fs::read_to_string(&path).unwrap();
        let first = "{\"replicate\":0,\"value\":1.0}";
        std::fs::write(&path, format!("{header}{first}\n{{\"replicate\":1,\"va")).unwrap();
        let store = Checkpoint::<Outcome>::open(&path, Some("abc"), key).unwrap();
        assert_eq!(store.len(), 1);
        store
            .record(&Outcome {
                replicate: 1,
                value: 2.0,
            })
            .unwrap();
        assert_eq!(
            Checkpoint::<Outcome>::open(&path, Some("abc"), key)
                .unwrap()
                .len(),
            2
        );
        // Only its newline is missing.
        std::fs::write(&path, format!("{header}{first}")).unwrap();
        let store = Checkpoint::<Outcome>::open(&path, Some("abc"), key).unwrap();
        store
            .record(&Outcome {
                replicate: 1,
                value: 2.0,
            })
            .unwrap();
        assert_eq!(
            Checkpoint::<Outcome>::open(&path, Some("abc"), key)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn another_fingerprint_and_outcomes_under_none_are_refused_by_name() {
        let path = scratch("fingerprint");
        Checkpoint::open(&path, Some("abc"), key)
            .unwrap()
            .record(&Outcome {
                replicate: 0,
                value: 1.0,
            })
            .unwrap();
        let error = Checkpoint::<Outcome>::open(&path, Some("abd"), key)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("outcomes of other inputs"), "{error}");
        assert!(error.contains("abc") && error.contains("abd"), "{error}");

        let bare = scratch("bare");
        Checkpoint::open(&bare, None, key)
            .unwrap()
            .record(&Outcome {
                replicate: 0,
                value: 1.0,
            })
            .unwrap();
        assert!(!std::fs::read_to_string(&bare)
            .unwrap()
            .contains("checkpoint_of"));
        // Without a fingerprint the file is read as it always was.
        assert_eq!(
            Checkpoint::<Outcome>::open(&bare, None, key).unwrap().len(),
            1
        );
        let error = Checkpoint::<Outcome>::open(&bare, Some("abc"), key)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("under no fingerprint"), "{error}");

        std::fs::write(&bare, "{\"replicate\": \"x\"}\n").unwrap();
        let error = Checkpoint::<Outcome>::open(&bare, None, key)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("a line is not an outcome"), "{error}");
    }

    #[test]
    fn a_fingerprint_separates_parts_that_concatenate_alike() {
        assert_ne!(fingerprint(&[b"ab", b"c"]), fingerprint(&[b"a", b"bc"]));
        assert_eq!(fingerprint(&[b"ab", b"c"]), fingerprint(&[b"ab", b"c"]));
        assert_eq!(fingerprint(&[]).len(), 64);
    }
}
