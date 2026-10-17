//! The typed progress event (`mantra.progress-event/v1alpha1`) both renderers consume.
//!
//! The type lives in `mantra-jobs` (issue #189): a job directory's `progress.jsonl` is this stream,
//! and a reader of a job (the TUI, `mantra job attach`) must not depend on the CLI to parse it. It
//! is re-exported here so the CLI's own code keeps its path.

pub use mantra_api::jobs::progress_event::*;
