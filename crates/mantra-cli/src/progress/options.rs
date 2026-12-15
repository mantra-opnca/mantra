//! The global progress flags (issue #76). Presentation policy of one process: none of them reaches
//! a model package, a data binding, an analysis request, `RuntimePolicy` or a run bundle's
//! scientific content, and none changes a result.

use clap::{Args, ValueEnum};
use std::path::PathBuf;
use std::time::Duration;

/// Whether live status is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProgressMode {
    /// Only where a safe interactive stream exists (a terminal that carries no result).
    Auto,
    /// Never.
    Off,
    /// On the selected destination even when it is not a terminal.
    On,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ValueEnum)]
pub enum Verbosity {
    /// No status; fatal errors and `warning:` diagnostics still print.
    Quiet,
    /// Phases, rate-limited snapshots, warning counts and a final summary.
    Normal,
    /// Also execution choices, every outer-iteration summary (still rate limited), artifacts and
    /// rejection summaries.
    Verbose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProgressFormat {
    /// Text for a person; redrawn in place on a terminal.
    Human,
    /// One `mantra.progress-event/v1alpha1` JSON object per line.
    Jsonl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Destination {
    /// Decided from the terminals and from whether stdout carries this command's result.
    Auto,
    Stdout,
    Stderr,
}

/// Whether a run keeps a status snapshot another process can read (issue #417, `mantra status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum StatusSnapshotMode {
    /// In the `mantra` binary, unless `MANTRA_STATUS_SNAPSHOT=off`; in a language binding only
    /// with `MANTRA_STATUS_SNAPSHOT=on`.
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorChoice {
    /// On a capable terminal, unless `NO_COLOR` is set.
    Auto,
    Always,
    Never,
}

/// Live status of a long command (issue #76; see `docs/cli-output.md`). The defaults keep a
/// captured or redirected invocation silent and its stdout exactly the result.
#[derive(Debug, Clone, Args)]
pub struct ProgressArgs {
    /// Live status: `auto` (default) shows it only on a terminal that does not carry the result;
    /// `off` never; `on` also on a destination that is not a terminal. See `docs/cli-output.md`.
    #[arg(long, global = true, value_enum, value_name = "MODE")]
    pub progress: Option<ProgressMode>,
    /// How much status: `quiet`, `normal` (default) or `verbose`. Never one line per subject,
    /// record, solve or evaluation (`--solver-telemetry` is the cost diagnostic). `quiet` keeps
    /// fatal errors and `warning:` diagnostics.
    #[arg(long, global = true, value_enum, value_name = "LEVEL", conflicts_with_all = ["quiet", "verbose"])]
    pub verbosity: Option<Verbosity>,
    /// `--verbosity quiet`.
    #[arg(short = 'q', long, global = true, conflicts_with = "verbose")]
    pub quiet: bool,
    /// `--verbosity verbose`.
    #[arg(short = 'v', long, global = true)]
    pub verbose: bool,
    /// Least time between two periodic status snapshots, as `ms`, `s` or `m` (`500ms`, `2s`);
    /// from 250ms to 60s, default 2s. Phase changes and the final summary are not delayed.
    #[arg(long, global = true, value_name = "DURATION", value_parser = validated_interval)]
    pub progress_interval: Option<String>,
    /// Status format: `human` (default) or `jsonl`. Formats status only, never a result, and does
    /// not turn status on by itself: add `--progress on` or `--progress-file`.
    #[arg(long, global = true, value_enum, value_name = "FORMAT")]
    pub progress_format: Option<ProgressFormat>,
    /// Status stream: `auto` (default), `stdout` or `stderr`. `stdout` is refused when this
    /// command writes its result or bundle manifest there.
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "STREAM",
        conflicts_with = "progress_file"
    )]
    pub progress_destination: Option<Destination>,
    /// Write status to this file (created or truncated before any work); turns status on under
    /// `--progress auto`. The way to monitor a run from another program.
    #[arg(long, global = true, value_name = "PATH")]
    pub progress_file: Option<PathBuf>,
    /// Color of human status: `auto` (default), `always` or `never`. `jsonl` is never colored.
    #[arg(long, global = true, value_enum, value_name = "WHEN")]
    pub color: Option<ColorChoice>,
    /// Keep this run's latest status in a snapshot file `mantra status` reads (issue #417):
    /// `auto` (default: on in the `mantra` binary, off in a language binding; the environment
    /// variable `MANTRA_STATUS_SNAPSHOT=on|off` changes what `auto` means), `on` or `off`. Like
    /// all status, it changes no result.
    #[arg(long, global = true, value_enum, value_name = "WHEN")]
    pub status_snapshot: Option<StatusSnapshotMode>,
}

pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(2);
pub const MIN_INTERVAL: Duration = Duration::from_millis(250);
pub const MAX_INTERVAL: Duration = Duration::from_secs(60);

impl ProgressArgs {
    pub fn mode(&self) -> ProgressMode {
        self.progress.unwrap_or(ProgressMode::Auto)
    }

    pub fn verbosity(&self) -> Verbosity {
        match (self.verbosity, self.quiet, self.verbose) {
            (Some(level), _, _) => level,
            (None, true, _) => Verbosity::Quiet,
            (None, _, true) => Verbosity::Verbose,
            _ => Verbosity::Normal,
        }
    }

    pub fn interval(&self) -> Duration {
        self.progress_interval
            .as_deref()
            .map(|text| parse_interval(text).expect("validated by the parser"))
            .unwrap_or(DEFAULT_INTERVAL)
    }

    pub fn format(&self) -> ProgressFormat {
        self.progress_format.unwrap_or(ProgressFormat::Human)
    }

    pub fn color(&self) -> ColorChoice {
        self.color.unwrap_or(ColorChoice::Auto)
    }

    /// Whether this run keeps a status snapshot (issue #417): the flag, else the environment
    /// variable, else the frontend's default (`owns_process`: the `mantra` binary).
    pub fn keeps_status_snapshot(&self, owns_process: bool) -> bool {
        match self.status_snapshot.unwrap_or(StatusSnapshotMode::Auto) {
            StatusSnapshotMode::On => true,
            StatusSnapshotMode::Off => false,
            StatusSnapshotMode::Auto => {
                match std::env::var(super::snapshot::STATUS_SNAPSHOT_ENV).as_deref() {
                    Ok("on") => true,
                    Ok("off") => false,
                    _ => owns_process,
                }
            }
        }
    }
}

/// The flag's text, once [`parse_interval`] accepts it: kept as text so a binding passes it as one.
fn validated_interval(text: &str) -> Result<String, String> {
    parse_interval(text).map(|_| text.to_string())
}

/// `250ms`, `2s`, `1.5s`, `1m`: a duration from 250 ms to 60 s.
pub fn parse_interval(text: &str) -> Result<Duration, String> {
    let text = text.trim();
    let (number, scale) = if let Some(number) = text.strip_suffix("ms") {
        (number, 1e-3)
    } else if let Some(number) = text.strip_suffix('s') {
        (number, 1.0)
    } else if let Some(number) = text.strip_suffix('m') {
        (number, 60.0)
    } else {
        return Err(format!(
            "`{text}` has no unit: write it as milliseconds, seconds or minutes (`500ms`, `2s`, `1m`)"
        ));
    };
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| format!("`{text}` is not a duration"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("`{text}` is not a duration"));
    }
    let duration = Duration::from_secs_f64(value * scale);
    if duration < MIN_INTERVAL || duration > MAX_INTERVAL {
        return Err(format!(
            "a progress interval must be from 250ms to 60s, not `{text}`"
        ));
    }
    Ok(duration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interval_is_read_in_its_unit_and_bounded() {
        assert_eq!(parse_interval("250ms"), Ok(Duration::from_millis(250)));
        assert_eq!(parse_interval("2s"), Ok(Duration::from_secs(2)));
        assert_eq!(parse_interval("1.5s"), Ok(Duration::from_millis(1500)));
        assert_eq!(parse_interval("1m"), Ok(Duration::from_secs(60)));
        assert_eq!(parse_interval("60s"), Ok(Duration::from_secs(60)));
        for refused in [
            "249ms", "61s", "2m", "0s", "2", "two s", "-1s", "NaNs", "infs",
        ] {
            assert!(parse_interval(refused).is_err(), "{refused} was accepted");
        }
    }
}
