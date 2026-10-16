//! Where status goes for one invocation (issue #76): decided once, before any input is read,
//! from the flags, the frontend's streams and whether this command writes a structured result
//! or bundle manifest to stdout. Status never shares a stream with such a payload.

use super::options::{
    ColorChoice, Destination, ProgressArgs, ProgressFormat, ProgressMode, Verbosity,
};
use std::path::PathBuf;
use std::time::Duration;

/// What a frontend can tell about the process's streams. The default is what a library caller
/// has: no terminal, so automatic status stays off.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Streams {
    pub stdout_tty: bool,
    pub stderr_tty: bool,
    /// `TERM`, when set.
    pub term: Option<String>,
    /// `NO_COLOR` is set to a non-empty value.
    pub no_color: bool,
    /// `COLUMNS`, when set and a number: a width a terminal line is cut to, never required.
    pub columns: Option<usize>,
}

impl Streams {
    /// The process's own streams and environment.
    pub fn of_process() -> Self {
        use std::io::IsTerminal;
        Self {
            stdout_tty: std::io::stdout().is_terminal(),
            stderr_tty: std::io::stderr().is_terminal(),
            term: std::env::var("TERM").ok(),
            no_color: std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty()),
            columns: std::env::var("COLUMNS")
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .filter(|&columns: &usize| columns > 0),
        }
    }
}

/// The stream status is written to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sink {
    Stdout,
    Stderr,
    File(PathBuf),
    /// The frontend's own channel (the R package), which renders the events itself.
    Host,
}

/// The status of one invocation, resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub sink: Sink,
    pub format: ProgressFormat,
    pub verbosity: Verbosity,
    pub interval: Duration,
    /// Human status is redrawn in place: the sink is a terminal.
    pub in_place: bool,
    pub color: bool,
    pub columns: Option<usize>,
}

/// `None` when status is off.
pub fn resolve(
    args: &ProgressArgs,
    stdout_payload: bool,
    streams: &Streams,
    host: bool,
) -> Result<Option<Resolved>, String> {
    let mode = args.mode();
    let explicit = args.progress_destination.unwrap_or(Destination::Auto);
    if explicit == Destination::Stdout && stdout_payload && mode != ProgressMode::Off {
        return Err(
            "--progress-destination stdout would mix status into the result this \
command writes to stdout; pass --output PATH for the result, or send status to \
--progress-destination stderr or a --progress-file PATH"
                .to_string(),
        );
    }
    if mode == ProgressMode::Off {
        return Ok(None);
    }
    let forced = mode == ProgressMode::On;
    let sink = if let Some(path) = &args.progress_file {
        Some(Sink::File(path.clone()))
    } else {
        match explicit {
            Destination::Stdout => (forced || streams.stdout_tty).then_some(Sink::Stdout),
            Destination::Stderr => (forced || streams.stderr_tty).then_some(Sink::Stderr),
            Destination::Auto if host => forced.then_some(Sink::Host),
            Destination::Auto if stdout_payload => {
                (forced || streams.stderr_tty).then_some(Sink::Stderr)
            }
            Destination::Auto if streams.stdout_tty => Some(Sink::Stdout),
            Destination::Auto => (forced || streams.stderr_tty).then_some(Sink::Stderr),
        }
    };
    let Some(sink) = sink else {
        return Ok(None);
    };
    let terminal = match sink {
        Sink::Stdout => streams.stdout_tty,
        Sink::Stderr => streams.stderr_tty,
        Sink::File(_) | Sink::Host => false,
    };
    // A host renders the events itself, from their JSON.
    let format = if sink == Sink::Host {
        ProgressFormat::Jsonl
    } else {
        args.format()
    };
    let human = format == ProgressFormat::Human;
    let capable = streams
        .term
        .as_deref()
        .is_some_and(|term| !term.is_empty() && term != "dumb");
    let color = human
        && match args.color() {
            ColorChoice::Always => true,
            ColorChoice::Never => false,
            ColorChoice::Auto => terminal && capable && !streams.no_color,
        };
    Ok(Some(Resolved {
        in_place: human && terminal && capable,
        sink,
        format,
        verbosity: args.verbosity(),
        interval: args.interval(),
        color,
        columns: terminal.then_some(streams.columns).flatten(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Flags {
        #[command(flatten)]
        progress: ProgressArgs,
    }

    fn args(flags: &[&str]) -> ProgressArgs {
        Flags::try_parse_from(std::iter::once("mantra").chain(flags.iter().copied()))
            .unwrap()
            .progress
    }

    fn streams(stdout_tty: bool, stderr_tty: bool) -> Streams {
        Streams {
            stdout_tty,
            stderr_tty,
            term: Some("xterm-256color".into()),
            ..Streams::default()
        }
    }

    fn sink(flags: &[&str], payload: bool, streams: &Streams) -> Option<Sink> {
        resolve(&args(flags), payload, streams, false)
            .unwrap()
            .map(|resolved| resolved.sink)
    }

    #[test]
    fn the_default_destination_follows_the_issue_table() {
        // A result or manifest on stdout: stderr, only when it is a terminal.
        assert_eq!(sink(&[], true, &streams(true, true)), Some(Sink::Stderr));
        assert_eq!(sink(&[], true, &streams(true, false)), None);
        assert_eq!(sink(&[], true, &streams(false, false)), None);
        // The result goes to a file: stdout when it is a terminal, else stderr, else off.
        assert_eq!(sink(&[], false, &streams(true, true)), Some(Sink::Stdout));
        assert_eq!(sink(&[], false, &streams(false, true)), Some(Sink::Stderr));
        assert_eq!(sink(&[], false, &streams(false, false)), None);
        // A progress file is a request, under `auto` too.
        assert_eq!(
            sink(
                &["--progress-file", "p.jsonl"],
                true,
                &streams(false, false)
            ),
            Some(Sink::File("p.jsonl".into()))
        );
        assert_eq!(
            sink(&["--progress", "off"], false, &streams(true, true)),
            None
        );
    }

    #[test]
    fn jsonl_alone_does_not_turn_redirected_status_on() {
        let none = streams(false, false);
        assert_eq!(sink(&["--progress-format", "jsonl"], true, &none), None);
        assert_eq!(
            sink(
                &["--progress-format", "jsonl", "--progress", "on"],
                true,
                &none
            ),
            Some(Sink::Stderr)
        );
        assert_eq!(
            sink(&["--progress", "on"], false, &none),
            Some(Sink::Stderr),
            "forced status with no terminal and no payload goes to stderr"
        );
    }

    #[test]
    fn an_explicit_destination_is_honoured_or_refused() {
        let error = resolve(
            &args(&["--progress-destination", "stdout"]),
            true,
            &streams(true, true),
            false,
        )
        .unwrap_err();
        for suggestion in [
            "--output",
            "--progress-destination stderr",
            "--progress-file",
        ] {
            assert!(error.contains(suggestion), "{error}");
        }
        // `on` does not waive the collision check.
        assert!(resolve(
            &args(&["--progress-destination", "stdout", "--progress", "on"]),
            true,
            &streams(false, false),
            false
        )
        .is_err());
        assert_eq!(
            sink(
                &["--progress-destination", "stdout"],
                false,
                &streams(true, false)
            ),
            Some(Sink::Stdout)
        );
        // Not a terminal: only `on` writes there.
        assert_eq!(
            sink(
                &["--progress-destination", "stderr"],
                true,
                &streams(false, false)
            ),
            None
        );
        assert_eq!(
            sink(
                &["--progress-destination", "stderr", "--progress", "on"],
                true,
                &streams(false, false)
            ),
            Some(Sink::Stderr)
        );
        // A file and an explicit stream are one choice, made once.
        assert!(Flags::try_parse_from([
            "mantra",
            "--progress-file",
            "p",
            "--progress-destination",
            "stderr"
        ])
        .is_err());
    }

    #[test]
    fn aliases_conflict_rather_than_resolve_by_order() {
        assert_eq!(args(&["-q"]).verbosity(), Verbosity::Quiet);
        assert_eq!(args(&["-v"]).verbosity(), Verbosity::Verbose);
        assert_eq!(args(&[]).verbosity(), Verbosity::Normal);
        for conflicting in [
            &["-q", "-v"][..],
            &["-q", "--verbosity", "normal"],
            &["--verbosity", "quiet", "-v"],
        ] {
            assert!(
                Flags::try_parse_from(std::iter::once("mantra").chain(conflicting.iter().copied()))
                    .is_err(),
                "{conflicting:?} was accepted"
            );
        }
        // No undocumented trace level from repetition.
        assert!(Flags::try_parse_from(["mantra", "-v", "-v"]).is_err());
    }

    #[test]
    fn color_needs_a_capable_terminal_and_no_no_color() {
        let color = |flags: &[&str], streams: &Streams| {
            resolve(&args(flags), true, streams, false)
                .unwrap()
                .unwrap()
                .color
        };
        let tty = streams(false, true);
        assert!(color(&[], &tty));
        assert!(!color(
            &[],
            &Streams {
                no_color: true,
                ..tty.clone()
            }
        ));
        let dumb = Streams {
            term: Some("dumb".into()),
            ..tty.clone()
        };
        assert!(!color(&[], &dumb));
        assert!(!color(
            &[],
            &Streams {
                term: None,
                ..tty.clone()
            }
        ));
        assert!(!color(&["--color", "never"], &tty));
        // `always` overrides the environment, `NO_COLOR` included.
        assert!(color(
            &["--color", "always"],
            &Streams {
                no_color: true,
                ..dumb.clone()
            }
        ));
        // Not a terminal: off under `auto`.
        assert!(!color(&["--progress", "on"], &streams(false, false)));
        // `jsonl` is never colored.
        assert!(!color(
            &["--color", "always", "--progress-format", "jsonl"],
            &tty
        ));
        // A dumb terminal is not redrawn in place.
        assert!(
            !resolve(&args(&[]), true, &dumb, false)
                .unwrap()
                .unwrap()
                .in_place
        );
        assert!(
            resolve(&args(&[]), true, &tty, false)
                .unwrap()
                .unwrap()
                .in_place
        );
    }

    #[test]
    fn a_host_receives_jsonl_only_when_status_is_asked_for() {
        let none = Streams::default();
        assert_eq!(resolve(&args(&[]), false, &none, true).unwrap(), None);
        let resolved = resolve(&args(&["--progress", "on"]), true, &none, true)
            .unwrap()
            .unwrap();
        assert_eq!(resolved.sink, Sink::Host);
        assert_eq!(resolved.format, ProgressFormat::Jsonl);
    }
}
