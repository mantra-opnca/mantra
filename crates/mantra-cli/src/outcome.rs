//! How one command ended, as a record a caller reads instead of stderr (issue #464), and the two
//! environment variables a caller of the `mantra` binary sets for one invocation:
//!
//! - `MANTRA_OUTCOME=FILE`: the binary writes a `mantra.command-outcome/v1alpha1` document there
//!   as it ends, on a refused command line and on a panic too.
//! - `MANTRA_FRONTEND=JSON`: the caller's `BundleFrontend` (name, version, call), recorded in the
//!   `environment.frontend` of a run bundle (issue #463).
//!
//! Neither changes an exit status, a stream, `cli_args` or a result. [`InvocationVariables::take`]
//! removes both from the process's environment at its start, so no program the command starts (a
//! detached job, `mantra ui`) writes over the caller's file or records the caller as its own.
//!
//! A language binding, which runs commands in process, gets the same record from [`recorded`].

use crate::{bundle, progress, Exit, Frontend};
use anyhow::{Context, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

pub const COMMAND_OUTCOME_SCHEMA: &str = "mantra.command-outcome/v1alpha1";
pub const OUTCOME_VARIABLE: &str = "MANTRA_OUTCOME";
pub const FRONTEND_VARIABLE: &str = "MANTRA_FRONTEND";

/// How a command ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeStatus {
    /// The command ran and wrote its result (exit status 0); `--help` and `--version` too.
    Success,
    /// The command ran and wrote its result (exit status 0), and the result is incomplete: the
    /// run captured the failures counted in `failures`, or its run bundle's status is `partial`.
    Partial,
    /// The command ran and wrote its report, and the report says its subject failed: a bundle
    /// that does not verify, a check that does not pass (exit status 1), or a run bundle whose
    /// status is `failed`.
    Failure,
    /// The command gave no result: it was refused or stopped on an error, and `error` says why.
    Error,
}

/// The outcome of one invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra command outcome")]
pub struct CommandOutcome {
    /// Always `mantra.command-outcome/v1alpha1`.
    pub schema_version: String,
    pub status: OutcomeStatus,
    /// The captured failures the result carries, by kind (`failed_subjects`, ...).
    pub failures: BTreeMap<String, u64>,
    /// Each warning, as the binary prints it after `warning: `.
    pub warnings: Vec<String>,
    /// The error and what caused it, outermost first; empty unless `status` is `error`.
    pub error: Vec<String>,
    /// What a device did of the command's work (issue #482), where one was asked for (`--device`)
    /// and opened; absent after a panic. No result depends on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<DeviceOutcome>,
    /// The solves asked of `rodas4_static_bdf` and those it handed to `bdf`, by reason (issue
    /// #483), where `--generic-ode-solver-value-only` selected it and a solve ran. The fallback
    /// is part of that method, so the results are the declared method's either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_order: Option<StaticOrderSolves>,
}

/// What the device solved and what the host's threads did instead.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceOutcome {
    /// The device's name, as the binary prints it.
    pub name: String,
    /// The items every solve of which was the device's.
    pub items_on_device: u64,
    /// The items the host's threads solved, by reason. With `items_on_device`, every item handed
    /// to a batch; there are none where the command stopped before its first.
    pub items_on_host: BTreeMap<String, u64>,
    /// Of `items_on_device`, those whose observation term the device formed as well.
    #[serde(default)]
    pub items_scored_on_device: u64,
    /// Of `items_on_device`, those whose observation term the host formed from the device's
    /// states, by reason. An item that is no observation term is in neither.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub items_scored_on_host: BTreeMap<String, u64>,
    /// The distinct sets of records whose first number from the device was held against the
    /// host's, before any of theirs was used.
    #[serde(default)]
    pub record_sets_checked: u64,
    /// Seconds of starting the device and compiling for it.
    pub start_seconds: f64,
    /// Seconds of the batches' passes on the host before their solves, summed over the batches that
    /// ran at once (a sampler's chains), so more than passed where several did.
    pub before_solves_seconds: f64,
    /// Seconds in which at least one batch was at the device, each moment once however many waited:
    /// never more than the command took. `start_seconds` may overlap it.
    pub in_solves_seconds: f64,
    /// As `before_solves_seconds`, of the passes over the device's answers.
    pub after_solves_seconds: f64,
}

pub use mantra_api::engine::telemetry::StaticOrderSolves;

/// The solves of `rodas4_static_bdf`, for a person.
pub(crate) fn static_order_account(solves: &StaticOrderSolves) -> String {
    let returned: u64 = solves.returned_to_bdf.values().sum();
    let mut line = format!(
        "rodas4_static_bdf: {} of {} solves in the fixed elimination order",
        solves.solves - returned,
        solves.solves
    );
    for (reason, count) in &solves.returned_to_bdf {
        line.push_str(&format!(
            "\n  {count} handed to bdf, as the method declares: {reason}"
        ));
    }
    line
}

/// The warning where `bdf` answered more than half of them.
pub(crate) fn mostly_returned(solves: &StaticOrderSolves) -> Option<String> {
    let returned: u64 = solves.returned_to_bdf.values().sum();
    (2 * returned > solves.solves).then(|| {
        format!(
            "rodas4_static_bdf handed {returned} of {} solves to bdf after trying them; \
             `--generic-ode-solver-value-only bdf` does this work once",
            solves.solves
        )
    })
}

/// What a command that ended without an error says of its result, handed to
/// [`Frontend::completed`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Completion {
    /// The captured failures, by kind.
    pub failures: BTreeMap<String, u64>,
    /// The least complete status among the run bundles written; none was written without one.
    pub bundle: Option<bundle::RunBundleStatus>,
}

impl CommandOutcome {
    fn new(status: OutcomeStatus, warnings: Vec<String>) -> Self {
        Self {
            schema_version: COMMAND_OUTCOME_SCHEMA.to_string(),
            status,
            failures: BTreeMap::new(),
            warnings,
            error: Vec::new(),
            device: None,
            static_order: None,
        }
    }

    /// The outcome of an invocation refused before any command ran.
    pub fn of_error(error: &anyhow::Error) -> Self {
        Self {
            error: error.chain().map(ToString::to_string).collect(),
            ..Self::new(OutcomeStatus::Error, Vec::new())
        }
    }

    fn of(result: &Result<Exit>, completion: Completion, warnings: Vec<String>) -> Self {
        use bundle::RunBundleStatus;
        let status = match result {
            Err(error) => {
                return Self {
                    warnings,
                    ..Self::of_error(error)
                }
            }
            Ok(Exit::Failure) => OutcomeStatus::Failure,
            Ok(Exit::Success) => match completion.bundle {
                Some(RunBundleStatus::Failed) => OutcomeStatus::Failure,
                Some(RunBundleStatus::Partial) => OutcomeStatus::Partial,
                Some(RunBundleStatus::Success) | None if completion.failures.is_empty() => {
                    OutcomeStatus::Success
                }
                Some(RunBundleStatus::Success) | None => OutcomeStatus::Partial,
            },
        };
        Self {
            failures: completion.failures,
            ..Self::new(status, warnings)
        }
    }

    /// The outcome of a command line clap did not run: `--help` and `--version` succeed, anything
    /// else is an error whose text is clap's.
    pub fn of_parse(error: &clap::Error) -> Self {
        if error.use_stderr() {
            Self {
                error: vec![error.render().to_string().trim_end().to_string()],
                ..Self::new(OutcomeStatus::Error, Vec::new())
            }
        } else {
            Self::new(OutcomeStatus::Success, Vec::new())
        }
    }
}

/// Runs `work` on a frontend that passes everything on to `inner` and keeps what the outcome
/// needs. `declared`, where given, is the frontend a run bundle's environment records (issue
/// #463); a binding whose own `Frontend::environment` names it passes none. A panic is caught,
/// recorded as an error, and returned for the caller to resume or report.
pub fn recorded(
    inner: &dyn Frontend,
    declared: Option<bundle::BundleFrontend>,
    work: impl FnOnce(&dyn Frontend) -> Result<Exit>,
) -> (CommandOutcome, std::thread::Result<Result<Exit>>) {
    let recorder = Recorder {
        inner,
        declared,
        warnings: Mutex::new(Vec::new()),
        completion: Mutex::new(Completion::default()),
        device: Mutex::new(None),
        static_order: Mutex::new(None),
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&recorder)));
    let warnings = recorder
        .warnings
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let completion = recorder
        .completion
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut outcome = match &result {
        Ok(result) => CommandOutcome::of(result, completion, warnings),
        Err(panic) => CommandOutcome {
            error: vec![panic_message(panic.as_ref())],
            ..CommandOutcome::new(OutcomeStatus::Error, warnings)
        },
    };
    outcome.device = recorder
        .device
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    outcome.static_order = recorder
        .static_order
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    (outcome, result)
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    let text = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("unknown panic");
    format!("mantra panicked: {text}")
}

struct Recorder<'a> {
    inner: &'a dyn Frontend,
    declared: Option<bundle::BundleFrontend>,
    warnings: Mutex<Vec<String>>,
    completion: Mutex<Completion>,
    device: Mutex<Option<DeviceOutcome>>,
    static_order: Mutex<Option<StaticOrderSolves>>,
}

impl Frontend for Recorder<'_> {
    fn stdout(&self, text: &str) {
        self.inner.stdout(text);
    }

    fn warning(&self, message: &str) {
        if let Ok(mut warnings) = self.warnings.lock() {
            warnings.push(message.to_string());
        }
        self.inner.warning(message);
    }

    fn note(&self, text: &str) {
        self.inner.note(text);
    }

    fn environment(&self) -> bundle::BundleEnvironment {
        let mut environment = self.inner.environment();
        if let Some(declared) = &self.declared {
            environment.frontend = Some(declared.clone());
        }
        environment
    }

    fn streams(&self) -> progress::Streams {
        self.inner.streams()
    }

    fn progress_host(&self) -> Option<std::sync::mpsc::SyncSender<String>> {
        self.inner.progress_host()
    }

    fn owns_process(&self) -> bool {
        self.inner.owns_process()
    }

    fn launch_interactive(&self, program: &str, args: &[String]) -> Result<Exit> {
        self.inner.launch_interactive(program, args)
    }

    fn prompt_line(&self, prompt: &str) -> Result<Option<String>> {
        self.inner.prompt_line(prompt)
    }

    fn completed(&self, completion: &Completion) {
        if let Ok(mut kept) = self.completion.lock() {
            *kept = completion.clone();
        }
        self.inner.completed(completion);
    }

    fn device_ended(&self, device: &DeviceOutcome) {
        if let Ok(mut kept) = self.device.lock() {
            *kept = Some(device.clone());
        }
        self.inner.device_ended(device);
    }

    fn static_order_ended(&self, solves: &StaticOrderSolves) {
        if let Ok(mut kept) = self.static_order.lock() {
            *kept = Some(solves.clone());
        }
        self.inner.static_order_ended(solves);
    }
}

/// The two variables of one invocation of the binary, taken out of its environment.
pub struct InvocationVariables {
    frontend: Option<std::ffi::OsString>,
    outcome: Option<std::ffi::OsString>,
}

impl InvocationVariables {
    /// Reads and removes both. Called first in `main`, before the process has a second thread.
    pub fn take() -> Self {
        let take = |name: &str| {
            let value = std::env::var_os(name);
            std::env::remove_var(name);
            value
        };
        Self {
            frontend: take(FRONTEND_VARIABLE),
            outcome: take(OUTCOME_VARIABLE),
        }
    }

    /// The file the outcome goes to. A file left there by an earlier run is removed now, so one
    /// that is there afterwards is this run's; a path that cannot be written is refused.
    pub fn outcome_file(&self) -> Result<Option<OutcomeFile>> {
        let Some(value) = &self.outcome else {
            return Ok(None);
        };
        anyhow::ensure!(!value.is_empty(), "{OUTCOME_VARIABLE} names no file");
        let path = PathBuf::from(value);
        anyhow::ensure!(
            !path.exists() || path.is_file(),
            "{OUTCOME_VARIABLE} names `{}`, which is not a file",
            path.display()
        );
        std::fs::File::create(&path)
            .and_then(|_| std::fs::remove_file(&path))
            .with_context(|| {
                format!("{OUTCOME_VARIABLE}: `{}` cannot be written", path.display())
            })?;
        Ok(Some(OutcomeFile(path)))
    }

    /// The declared frontend, refused by name where it is not a `BundleFrontend` with a name and
    /// a version.
    pub fn frontend(&self) -> Result<Option<bundle::BundleFrontend>> {
        let Some(value) = &self.frontend else {
            return Ok(None);
        };
        let expected = "a JSON object with the strings `name`, `version` and `call`";
        let text = value
            .to_str()
            .with_context(|| format!("{FRONTEND_VARIABLE} is not UTF-8; it is {expected}"))?;
        let frontend: bundle::BundleFrontend = serde_json::from_str(text)
            .with_context(|| format!("{FRONTEND_VARIABLE} is not {expected}"))?;
        anyhow::ensure!(
            !frontend.name.trim().is_empty() && !frontend.version.trim().is_empty(),
            "{FRONTEND_VARIABLE} has an empty `name` or `version`; it is {expected}"
        );
        Ok(Some(frontend))
    }
}

/// Where the binary writes its outcome.
pub struct OutcomeFile(PathBuf);

impl OutcomeFile {
    /// Writes the record whole or not at all. A failure is said on stderr and changes no exit
    /// status: the command has already ended.
    pub fn write(&self, outcome: &CommandOutcome) {
        if let Err(error) = mantra_api::jobs::write_json_atomically(&self.0, outcome) {
            eprintln!(
                "warning: {OUTCOME_VARIABLE}: `{}` was not written: {error:#}",
                self.0.display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bdf_answering_more_than_half_is_a_warning() {
        let of = |pivots, steps| StaticOrderSolves {
            solves: 10,
            returned_to_bdf: [("pivots".to_string(), pivots), ("steps".to_string(), steps)].into(),
        };
        assert_eq!(mostly_returned(&of(3, 2)), None);
        let warning = mostly_returned(&of(3, 3)).unwrap();
        assert!(warning.contains("handed 6 of 10 solves"), "{warning}");
    }

    struct Silent;

    impl Frontend for Silent {
        fn stdout(&self, _: &str) {}
        fn warning(&self, _: &str) {}
        fn environment(&self) -> bundle::BundleEnvironment {
            bundle::BundleEnvironment::capture(Vec::new())
        }
    }

    fn completed(
        failures: &[(&str, u64)],
        bundle: Option<bundle::RunBundleStatus>,
        exit: Exit,
    ) -> CommandOutcome {
        let (outcome, result) = recorded(&Silent, None, |frontend| {
            frontend.warning("one");
            frontend.completed(&Completion {
                failures: failures.iter().map(|(k, n)| (k.to_string(), *n)).collect(),
                bundle,
            });
            Ok(exit)
        });
        assert!(result.is_ok());
        assert_eq!(outcome.warnings, ["one"]);
        assert!(outcome.error.is_empty());
        outcome
    }

    #[test]
    fn a_result_is_whole_partial_or_a_failure_report() {
        use bundle::RunBundleStatus::{Failed, Partial, Success};
        use OutcomeStatus as S;
        for (failures, bundle, exit, status) in [
            (&[][..], None, Exit::Success, S::Success),
            (&[], Some(Success), Exit::Success, S::Success),
            (&[("failed_subjects", 2)], None, Exit::Success, S::Partial),
            (&[], Some(Partial), Exit::Success, S::Partial),
            (&[], Some(Failed), Exit::Success, S::Failure),
            (&[], None, Exit::Failure, S::Failure),
        ] {
            let outcome = completed(failures, bundle, exit);
            assert_eq!(outcome.status, status, "{failures:?} {bundle:?} {exit:?}");
            assert_eq!(outcome.failures.len(), failures.len());
        }
    }

    #[test]
    fn an_error_keeps_its_chain_and_a_panic_is_an_error() {
        let (outcome, result) = recorded(&Silent, None, |_| {
            Err(anyhow::anyhow!("the cause").context("the act"))
        });
        assert!(result.unwrap().is_err());
        assert_eq!(outcome.status, OutcomeStatus::Error);
        assert_eq!(outcome.error, ["the act", "the cause"]);

        let (outcome, result) = recorded(&Silent, None, |frontend| {
            frontend.warning("before");
            panic!("at {}", 3)
        });
        assert!(result.is_err());
        assert_eq!(outcome.status, OutcomeStatus::Error);
        assert_eq!(outcome.error, ["mantra panicked: at 3"]);
        assert_eq!(outcome.warnings, ["before"]);
    }
}
