//! Live status of a long command (issue #76; `docs/cli-output.md`).
//!
//! The scientific crates return typed results and report progress to a
//! [`mantra_exec::progress::Observer`]; this module decides, once per invocation, whether and where
//! status is shown, rate-limits and coalesces it, and renders it as human text or as
//! `mantra.progress-event/v1alpha1` JSON lines. Status is presentation of one process: it never
//! reaches a result, a report, a run bundle's scientific content or a seed, and it never shares a
//! stream with a structured result.

mod controller;
pub mod event;
mod options;
pub(crate) mod render;
mod reporter;
mod resolve;
pub mod snapshot;

pub use controller::Outcome;
pub use options::{
    ColorChoice, Destination, ProgressArgs, ProgressFormat, ProgressMode, StatusSnapshotMode,
    Verbosity,
};
pub use reporter::{Phase, Reporter, SnapshotTarget};
pub use resolve::{resolve, Resolved, Sink, Streams};

use crate::Frontend;

/// The frontend a command writes through while status is on: a redrawn status line is erased
/// before a warning or a result is printed, a warning is counted for the summary, and a result
/// can never be printed on the stream status was given.
pub(crate) struct Guarded<'a> {
    pub inner: &'a dyn Frontend,
    pub reporter: &'a Reporter,
}

impl Frontend for Guarded<'_> {
    fn stdout(&self, text: &str) {
        self.reporter.before_print(true);
        self.inner.stdout(text);
    }

    fn warning(&self, message: &str) {
        self.reporter.before_print(false);
        self.inner.warning(message);
        self.reporter.warning(message);
    }

    fn completed(&self, completion: &crate::outcome::Completion) {
        self.inner.completed(completion);
    }

    fn device_ended(&self, device: &crate::outcome::DeviceOutcome) {
        self.inner.device_ended(device);
    }

    fn static_order_ended(&self, solves: &crate::outcome::StaticOrderSolves) {
        self.inner.static_order_ended(solves);
    }

    fn note(&self, text: &str) {
        self.reporter.before_print(false);
        self.inner.note(text);
    }

    fn environment(&self) -> crate::bundle::BundleEnvironment {
        self.inner.environment()
    }

    fn streams(&self) -> Streams {
        self.inner.streams()
    }

    fn progress_host(&self) -> Option<std::sync::mpsc::SyncSender<String>> {
        self.inner.progress_host()
    }

    fn owns_process(&self) -> bool {
        self.inner.owns_process()
    }

    fn launch_interactive(&self, program: &str, args: &[String]) -> anyhow::Result<crate::Exit> {
        self.inner.launch_interactive(program, args)
    }

    fn prompt_line(&self, prompt: &str) -> anyhow::Result<Option<String>> {
        self.reporter.before_print(false);
        self.inner.prompt_line(prompt)
    }
}
