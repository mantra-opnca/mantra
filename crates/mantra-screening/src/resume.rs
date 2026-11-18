//! Checkpoints (issue #50): a completed candidate's evaluation is written whole under the
//! request's hash (`mantra_jobs::Checkpoint`), so an interrupted run resumes without evaluating
//! it again or counting any stage twice. What was reused is written beside the checkpoints and
//! said on stderr; it never enters the report, so a resumed report is byte-identical to a fresh
//! one.

use mantra_jobs::Checkpoint;
use mantra_types::{MantraError, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

fn io_error(error: std::io::Error) -> MantraError {
    MantraError::Io(error.to_string())
}

pub(crate) fn load<T: DeserializeOwned>(checkpoint: &Checkpoint, name: &str) -> Result<Option<T>> {
    checkpoint.load(name).map_err(io_error)
}

pub(crate) fn store<T: Serialize>(checkpoint: &Checkpoint, name: &str, value: &T) -> Result<()> {
    checkpoint.store(name, value).map_err(io_error)
}

/// Records what a run reused, beside the checkpoints.
pub(crate) fn note_reuse(
    checkpoint: &Checkpoint,
    reused: &[String],
    evaluated: &[String],
) -> Result<()> {
    store(
        checkpoint,
        "summary",
        &serde_json::json!({
            "reused_candidates": reused,
            "evaluated_candidates": evaluated,
        }),
    )
}
