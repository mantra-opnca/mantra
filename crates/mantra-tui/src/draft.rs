//! A model being edited (issue #189, Stage 5): the file as it was read, the bytes as the edits
//! left them, and each edit with the report the CLI printed for it. Nothing here interprets an
//! edit: a typed `model <leaf> ...` is run by the CLI's own command, in process, on a working
//! copy, so the workspace's operations, diff, compile report and semantic hash are the CLI's by
//! construction. The model file itself changes only on `model save`.

use crate::open::{model_entry, ModelEntry};
use mantra_api::authoring::{self, ModelDiff};
use serde_json::Value;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The `mantra model` leaves that edit nothing and take no draft.
pub const READING_LEAVES: [&str; 8] = [
    "new",
    "show",
    "check",
    "kinds",
    "templates",
    "explain",
    "status",
    "review",
];

/// What the CLI printed, kept instead of written to a terminal.
#[derive(Default)]
pub struct Capture {
    pub stdout: RefCell<String>,
    pub warnings: RefCell<Vec<String>>,
}

impl mantra_cli::Frontend for Capture {
    fn stdout(&self, text: &str) {
        let mut out = self.stdout.borrow_mut();
        out.push_str(text);
        if !text.ends_with('\n') {
            out.push('\n');
        }
    }
    fn warning(&self, message: &str) {
        self.warnings.borrow_mut().push(message.to_string());
    }
    fn environment(&self) -> mantra_api::bundle::BundleEnvironment {
        mantra_api::bundle::BundleEnvironment::capture(vec!["mantra-ui".into()])
    }
}

/// Runs `mantra model WORDS...` in process and returns what it printed.
pub fn run_model_leaf(words: &[String]) -> Result<String, String> {
    let mut argv = vec!["model".to_string()];
    argv.extend(words.iter().cloned());
    run_cli(&argv)
}

/// Runs `mantra WORDS...` in process, the CLI's own command, and returns what it printed.
pub fn run_cli(words: &[String]) -> Result<String, String> {
    let capture = Capture::default();
    let mut argv = vec!["mantra".to_string()];
    argv.extend(words.iter().cloned());
    // A refusal is one line here: the parser's usage block is folded into it.
    mantra_cli::run_args(argv, &capture).map_err(|e| {
        format!("{e:#}")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .trim_start_matches("error: ")
            .to_string()
    })?;
    Ok(capture.stdout.into_inner())
}

/// One edit: what was typed, the CLI's report of it, and the bytes it started from.
#[derive(Debug, Clone)]
pub struct Step {
    pub typed: String,
    pub report: Value,
    before: Vec<u8>,
}

#[derive(Debug)]
pub struct Draft {
    /// The model file a save writes.
    pub path: PathBuf,
    /// The file's bytes as read: what a save must still find there.
    pub read: Vec<u8>,
    pub current: Vec<u8>,
    pub steps: Vec<Step>,
    /// The draft's package as the model view shows it.
    pub entry: ModelEntry,
    /// The directory of the working copy the CLI's leaves edit.
    work: PathBuf,
    /// The project and revision a revision draft was started from (`model revise`): it is
    /// recorded as a new revision (`model commit`), never saved over a file.
    pub revision: Option<(PathBuf, String)>,
}

static WORKING_COPIES: AtomicUsize = AtomicUsize::new(0);

impl Drop for Draft {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.work);
    }
}

impl Draft {
    /// Starts a draft from the model file as it is on disk now.
    pub fn start(path: &Path) -> Result<Self, String> {
        let read = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let entry = model_entry(path, &read)?;
        let work = std::env::temp_dir().join(format!(
            "mantra-ui-draft-{}-{}",
            std::process::id(),
            WORKING_COPIES.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&work).map_err(|e| format!("create {}: {e}", work.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            current: read.clone(),
            read,
            steps: Vec::new(),
            entry,
            work,
            revision: None,
        })
    }

    /// Starts a draft from a project's recorded revision. Its bytes are written under the
    /// draft's own working directory, so the store is never touched until `model commit`.
    pub fn from_revision(project: &Path, revision_id: &str, bytes: &[u8]) -> Result<Self, String> {
        let directory = std::env::temp_dir().join(format!(
            "mantra-ui-revision-{}-{}",
            std::process::id(),
            WORKING_COPIES.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&directory)
            .map_err(|e| format!("create {}: {e}", directory.display()))?;
        let short: String = revision_id
            .trim_start_matches("rev:")
            .chars()
            .take(12)
            .collect();
        let path = directory.join(format!("revision-{short}.model.json"));
        std::fs::write(&path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        let mut draft = Self::start(&path)?;
        // The revision's file goes with the draft.
        let _ = std::fs::remove_dir_all(&draft.work);
        draft.work = directory;
        draft.revision = Some((project.to_path_buf(), revision_id.to_string()));
        Ok(draft)
    }

    /// Every edit's operations, in order: what `model commit` records.
    pub fn operations(&self) -> Result<Vec<authoring::TransformOperation>, String> {
        let mut operations = Vec::new();
        for step in &self.steps {
            for operation in step.report["operations"].as_array().into_iter().flatten() {
                operations.push(serde_json::from_value(operation.clone()).map_err(|e| {
                    format!("the operations of `{}` did not read: {e}", step.typed)
                })?);
            }
        }
        Ok(operations)
    }

    fn working_copy(&self) -> PathBuf {
        self.work.join(
            self.path
                .file_name()
                .map(|n| n.to_os_string())
                .unwrap_or_else(|| "model.json".into()),
        )
    }

    /// Runs one `mantra model` editing leaf on the working copy: `words` are the leaf and its
    /// arguments as typed, the model path left out. Returns the CLI's report and whether the
    /// draft took the edit (`--dry-run` reports and changes nothing). A refused edit leaves
    /// the draft exactly as it was.
    pub fn apply(&mut self, words: &[String], typed: &str) -> Result<(Value, bool), String> {
        let Some((leaf, rest)) = words.split_first() else {
            return Err("name an edit".into());
        };
        if rest
            .iter()
            .any(|w| w == "--output" || w.starts_with("--output="))
        {
            return Err("--output is the CLI's; here `model save [PATH]` writes the draft".into());
        }
        let copy = self.working_copy();
        std::fs::write(&copy, &self.current)
            .map_err(|e| format!("write {}: {e}", copy.display()))?;
        let mut argv = vec![leaf.clone(), copy.display().to_string()];
        argv.extend(rest.iter().cloned());
        // The working copy's path is the CLI's business, not the user's.
        let printed =
            run_model_leaf(&argv).map_err(|e| e.replace(&copy.display().to_string(), "MODEL"))?;
        let report: Value = serde_json::from_str(&printed)
            .map_err(|e| format!("the edit's report did not parse: {e}"))?;
        let edited = std::fs::read(&copy).map_err(|e| format!("read {}: {e}", copy.display()))?;
        if edited == self.current {
            return Ok((report, false));
        }
        let entry = model_entry(&self.path, &edited)?;
        self.steps.push(Step {
            typed: typed.to_string(),
            report: report.clone(),
            before: std::mem::replace(&mut self.current, edited),
        });
        self.entry = entry;
        Ok((report, true))
    }

    /// Runs a `mantra model` leaf that edits nothing (`status`, `review`) on the working copy
    /// of the draft and returns what it printed, the copy's path given as `MODEL`.
    pub fn read(&self, leaf: &str, rest: &[String]) -> Result<String, String> {
        let copy = self.working_copy();
        std::fs::write(&copy, &self.current)
            .map_err(|e| format!("write {}: {e}", copy.display()))?;
        let mut argv = vec![leaf.to_string(), copy.display().to_string()];
        argv.extend(rest.iter().cloned());
        let place = |text: String| text.replace(&copy.display().to_string(), "MODEL");
        run_model_leaf(&argv).map(place).map_err(place)
    }

    fn reparse(&mut self) -> Result<(), String> {
        self.entry = model_entry(&self.path, &self.current)?;
        Ok(())
    }

    /// Takes the last edit back; what was typed for it is returned.
    pub fn undo(&mut self) -> Result<String, String> {
        let step = self
            .steps
            .pop()
            .ok_or("nothing to undo: the draft is the file as read")?;
        self.current = step.before;
        self.reparse()?;
        Ok(step.typed)
    }

    /// Back to the file as read; how many edits went.
    pub fn revert(&mut self) -> Result<usize, String> {
        let count = self.steps.len();
        self.steps.clear();
        self.current = self.read.clone();
        self.reparse()?;
        Ok(count)
    }

    /// Whether the model file is no longer what was read. A revision is immutable.
    pub fn changed_on_disk(&self) -> bool {
        if self.revision.is_some() {
            return false;
        }
        std::fs::read(&self.path).map_or(true, |bytes| bytes != self.read)
    }

    /// Writes the draft, atomically. To its own file only while that file is still what was
    /// read; to another path only where nothing is there. The draft's own file saved, the
    /// draft is the file again.
    pub fn save(&mut self, to: Option<&Path>) -> Result<PathBuf, String> {
        if let (Some((_, revision)), None) = (&self.revision, to) {
            return Err(format!(
                "a draft of revision {revision} is recorded as a new revision (`model commit [--note TEXT] [--name NAME]`), never saved over a file; `model save PATH` writes it to a new file"
            ));
        }
        match to.filter(|path| *path != self.path) {
            Some(other) => {
                if other.exists() {
                    return Err(format!(
                        "{} exists: a draft is written to its own file or to a new one",
                        other.display()
                    ));
                }
                mantra_api::jobs::write_file_atomically(other, &self.current)
                    .map_err(|e| format!("write {}: {e}", other.display()))?;
                Ok(other.to_path_buf())
            }
            None => {
                if self.changed_on_disk() {
                    return Err(format!(
                        "{} changed on disk since it was read: nothing was written. `model reload` takes the file's and drops the draft's {} edits; `model save PATH` writes the draft elsewhere",
                        self.path.display(),
                        self.steps.len()
                    ));
                }
                mantra_api::jobs::write_file_atomically(&self.path, &self.current)
                    .map_err(|e| format!("write {}: {e}", self.path.display()))?;
                self.read = self.current.clone();
                self.steps.clear();
                Ok(self.path.clone())
            }
        }
    }

    /// The structural diff from the file as read to the draft.
    pub fn diff(&self) -> ModelDiff {
        let parse = |bytes: &[u8]| serde_json::from_slice::<Value>(bytes).unwrap_or(Value::Null);
        authoring::diff(&parse(&self.read), &parse(&self.current))
    }

    /// The draft's state in a few words.
    pub fn word(&self) -> String {
        format!(
            "draft: {} {}, {}",
            self.steps.len(),
            if self.steps.len() == 1 {
                "edit"
            } else {
                "edits"
            },
            if self.entry.compile_error.is_none() {
                "compiles"
            } else {
                "does not compile yet"
            }
        )
    }

    /// The draft page: each edit with its operations, whether the draft compiles, its hash
    /// beside the file's, and the diff against the file as read.
    pub fn text(&self) -> String {
        let compact = |value: &Value| {
            let text = value.to_string();
            if text.chars().count() > 96 {
                format!("{}...", text.chars().take(93).collect::<String>())
            } else {
                text
            }
        };
        let name = match &self.revision {
            Some((_, revision)) => format!("revision {revision}"),
            None => self
                .path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        };
        let mut out = vec![format!(
            "draft of {name}: {} {} not saved",
            self.steps.len(),
            if self.steps.len() == 1 {
                "edit"
            } else {
                "edits"
            }
        )];
        match &self.entry.compile_error {
            None => out.push("compiles: yes".into()),
            Some(reason) => {
                out.push("compiles: not yet, so nothing can be run on it".into());
                out.push(format!("  {reason}"));
            }
        }
        let saved_hash = model_entry(&self.path, &self.read)
            .ok()
            .and_then(|e| e.model_semantic_hash);
        out.push(format!(
            "semantic hash: {} (the file as read: {})",
            self.entry.model_semantic_hash.as_deref().unwrap_or("none"),
            saved_hash.as_deref().unwrap_or("none")
        ));
        out.push(String::new());
        out.push("edits".into());
        if self.steps.is_empty() {
            out.push("  none: the draft is the file as read".into());
        }
        for (index, step) in self.steps.iter().enumerate() {
            out.push(format!("  {}. {}", index + 1, step.typed));
            for operation in step.report["operations"].as_array().into_iter().flatten() {
                out.push(format!("       {}", compact(operation)));
            }
        }
        let diff = self.diff();
        out.push(String::new());
        out.push(format!(
            "diff against the file as read ({} {})",
            diff.changes.len(),
            if diff.changes.len() == 1 {
                "change"
            } else {
                "changes"
            }
        ));
        for change in &diff.changes {
            let kind = serde_json::to_value(change.change)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default();
            let sides = match (&change.before, &change.after) {
                (Some(before), Some(after)) => format!("{} -> {}", compact(before), compact(after)),
                (None, Some(after)) => compact(after),
                (Some(before), None) => compact(before),
                (None, None) => String::new(),
            };
            out.push(format!("  {kind:<8} {}: {sides}", change.path));
        }
        out.push(String::new());
        out.push(match self.revision {
            Some(_) => "`model commit [--note TEXT] [--name NAME]` records it as a new revision (the compile gate); `model undo` takes the last edit back, `model revert` all of them".into(),
            None => "`model save` writes the file; `model undo` takes the last edit back, `model revert` all of them".into(),
        });
        out.join("\n")
    }
}
