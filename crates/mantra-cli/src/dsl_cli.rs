//! `mantra dsl` (issue #503, `docs/model-text.md`): checking, building, laying out and exporting
//! `.mantra` documents. The language is `mantra-model-text`; what is here is files, streams and
//! exit codes. A command that finds an error writes no file.

use super::frem_cli::write_new;
use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Subcommand, ValueEnum};
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::ModelPackage;
use mantra_model_text::{
    analyze, export, format, reference, Analysis, CheckReport, Position, Severity,
};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How often `--watch` reads the file again.
const WATCH_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CheckFormat {
    /// Each finding under its line, then the outcome.
    Human,
    /// One `mantra.model-text-check/v1alpha1` object; under `--watch`, one per line.
    Json,
}

#[derive(Debug, Subcommand)]
pub enum DslCommand {
    /// Reads a document and says everything that is wrong with it, each finding at its line, and
    /// whether the compiler takes the model. It writes no file. The exit code is 1 where the
    /// document is no model.
    Check {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// `human`, or `json`: codes that do not change, severities, and each place in bytes and
        /// in lines and columns.
        #[arg(long, value_enum, default_value = "human")]
        format: CheckFormat,
        /// Keeps reading the file and reports each time its text changes, until interrupted.
        #[arg(long)]
        watch: bool,
    },
    /// Builds the model package a document says. Without `--output` the package goes to standard
    /// output. Nothing is written where the document has an error.
    Build {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// Where the package goes.
        #[arg(short, long, value_name = "MODEL.json")]
        output: Option<PathBuf>,
        /// Replace an existing file.
        #[arg(long, requires = "output")]
        overwrite: bool,
    },
    /// Lays a document out again: space moves, and nothing else. A row that cannot be read is left
    /// as written. Without a flag the new text goes to standard output.
    Fmt {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// Writes nothing; the exit code is 1 where the layout would change.
        #[arg(long, conflicts_with_all = ["write", "diff"])]
        check: bool,
        /// Rewrites the file.
        #[arg(long, conflicts_with = "diff")]
        write: bool,
        /// Shows the lines that would change, and writes nothing.
        #[arg(long)]
        diff: bool,
    },
    /// Writes a model package as a document. The text is read back and compared before it is
    /// given, and a package the language cannot say whole is refused by the path of what it
    /// cannot say.
    Export {
        /// The model package, or `-` for standard input.
        model: PathBuf,
        /// Where the document goes; without it, standard output.
        #[arg(short, long, value_name = "MODEL.mantra")]
        output: Option<PathBuf>,
        /// Replace an existing file.
        #[arg(long, requires = "output")]
        overwrite: bool,
    },
    /// Prints the reference page: every heading, every readable row and every diagnostic code.
    Reference,
}

impl DslCommand {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "dsl-check",
            Self::Build { .. } => "dsl-build",
            Self::Fmt { .. } => "dsl-fmt",
            Self::Export { .. } => "dsl-export",
            Self::Reference => "dsl-reference",
        }
    }
}

fn is_stream(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// The source as findings name it.
fn source_name(path: &Path) -> String {
    if is_stream(path) {
        "<stdin>".into()
    } else {
        path.display().to_string()
    }
}

/// The whole of `path`, or of standard input for `-`.
fn read(path: &Path) -> Result<String> {
    let text = if is_stream(path) {
        std::io::read_to_string(std::io::stdin())
    } else {
        std::fs::read_to_string(path)
    };
    text.with_context(|| format!("read {}", source_name(path)))
}

/// Refuses an output that is the file the command read.
fn refuse_input(output: &Path, input: &Path) -> Result<()> {
    let same = !is_stream(input)
        && output
            .canonicalize()
            .is_ok_and(|there| input.canonicalize().is_ok_and(|read| read == there));
    if same {
        bail!(
            "{} is the file being read; write to another path",
            output.display()
        );
    }
    Ok(())
}

fn exit(good: bool) -> Exit {
    if good {
        Exit::Success
    } else {
        Exit::Failure
    }
}

pub(crate) fn run(ctx: &Ctx<'_>, command: DslCommand) -> Result<Exit> {
    match command {
        DslCommand::Check {
            file,
            format,
            watch: false,
        } => {
            let text = read(&file)?;
            let report = CheckReport::of(&source_name(&file), &text, &analyze(&text, 1));
            ctx.frontend.stdout(&match format {
                CheckFormat::Human => report.text(),
                CheckFormat::Json => serde_json::to_string_pretty(&report)?,
            });
            Ok(exit(report.compiles()))
        }
        DslCommand::Check {
            file,
            format,
            watch: true,
        } => {
            if is_stream(&file) {
                bail!("`--watch` reads a file again and again; standard input is read once");
            }
            watch(
                &source_name(&file),
                || read(&file).map_err(|e| format!("{e:#}")),
                |seen| match (seen, format) {
                    (Seen::Report(report), CheckFormat::Human) => {
                        ctx.frontend.stdout(&report.text())
                    }
                    (Seen::Report(report), CheckFormat::Json) => ctx
                        .frontend
                        .stdout(&serde_json::to_string(&report).expect("a report serializes")),
                    (Seen::Unreadable(why), _) => ctx.frontend.warning(&why),
                },
                || {
                    std::thread::sleep(WATCH_INTERVAL);
                    true
                },
            );
            Ok(Exit::Success)
        }
        DslCommand::Build {
            file,
            output,
            overwrite,
        } => {
            let text = read(&file)?;
            let analysis = analyze(&text, 1);
            let Some(package) = built(ctx, &file, &text, &analysis) else {
                return Ok(Exit::Failure);
            };
            let bytes = package_text(package)?;
            deliver(ctx, &file, &bytes, output.as_deref(), overwrite)
        }
        DslCommand::Fmt {
            file,
            check,
            write,
            diff,
        } => fmt(ctx, &file, check, write, diff),
        DslCommand::Export {
            model,
            output,
            overwrite,
        } => {
            let text = read(&model)?;
            let name = source_name(&model);
            let loaded = mantra_api::model::load_model_package(text.as_bytes())
                .map_err(|e| anyhow!("{name}: {e}"))?;
            let document = export(&loaded.package).map_err(|e| anyhow!("{name}: {e}"))?;
            deliver(ctx, &model, &document, output.as_deref(), overwrite)
        }
        DslCommand::Reference => {
            ctx.frontend.stdout(reference().trim_end_matches('\n'));
            Ok(Exit::Success)
        }
    }
}

fn fmt(ctx: &Ctx<'_>, file: &Path, check: bool, write: bool, diff: bool) -> Result<Exit> {
    if write && is_stream(file) {
        bail!("`--write` rewrites a file; without it the new text goes to standard output");
    }
    let text = read(file)?;
    let formatted = format(&text);
    let name = source_name(file);
    if !formatted.kept.is_empty() {
        let lines: Vec<String> = formatted
            .kept
            .iter()
            .map(|range| Position::of(&text, range.start).line.to_string())
            .collect();
        ctx.frontend.note(&format!(
            "{name}: left as written: line {}",
            lines.join(", ")
        ));
    }
    let changed = formatted.text != text;
    if check {
        if changed {
            ctx.frontend.stdout(&format!("{name}: would change"));
        }
        return Ok(exit(!changed));
    }
    if diff {
        if changed {
            let shown = unified(&name, &text, &formatted.text);
            ctx.frontend.stdout(shown.trim_end_matches('\n'));
        }
    } else if !write {
        ctx.frontend.stdout(formatted.text.trim_end_matches('\n'));
    } else if changed {
        // The rename replaces a name, so a link is followed to its file first.
        file.canonicalize()
            .and_then(|target| write_file_atomically(&target, formatted.text.as_bytes()))
            .with_context(|| format!("write {name}"))?;
    }
    Ok(Exit::Success)
}

/// The package of a document the compiler takes; what is wrong with it otherwise, and every
/// warning, goes to standard error.
fn built<'a>(
    ctx: &Ctx<'_>,
    file: &Path,
    text: &str,
    analysis: &'a Analysis,
) -> Option<&'a ModelPackage> {
    let name = source_name(file);
    let report = CheckReport::of(&name, text, analysis);
    if !report.compiles() {
        ctx.frontend.note(&report.text());
        return None;
    }
    for diagnostic in &analysis.diagnostics {
        if diagnostic.severity == Severity::Warning {
            ctx.frontend.note(&diagnostic.render(&name, text));
        }
    }
    analysis.package.as_ref()
}

fn package_text(package: &ModelPackage) -> Result<String> {
    Ok(format!("{}\n", serde_json::to_string_pretty(package)?))
}

/// `text` at `output`, or on standard output.
fn deliver(
    ctx: &Ctx<'_>,
    input: &Path,
    text: &str,
    output: Option<&Path>,
    overwrite: bool,
) -> Result<Exit> {
    match output {
        None => ctx.frontend.stdout(text.trim_end_matches('\n')),
        Some(path) => {
            refuse_input(path, input)?;
            write_new(path, text.as_bytes(), overwrite)?;
            ctx.frontend.note(&format!("wrote {}", path.display()));
        }
    }
    Ok(Exit::Success)
}

/// What one reading of a watched file gave.
enum Seen {
    Report(CheckReport),
    Unreadable(String),
}

/// Reads until `wait` says to stop, and emits once for each reading that differs from the one
/// before it: a report of the text just read, or why there is no text. A file that is gone and
/// comes back with the text it had is reported again.
fn watch(
    source: &str,
    mut read: impl FnMut() -> Result<String, String>,
    mut emit: impl FnMut(Seen),
    mut wait: impl FnMut() -> bool,
) {
    let mut last: Option<Result<String, String>> = None;
    let mut revision = 0;
    loop {
        let now = read();
        if last.as_ref() != Some(&now) {
            emit(match &now {
                Ok(text) => {
                    revision += 1;
                    Seen::Report(CheckReport::of(source, text, &analyze(text, revision)))
                }
                Err(why) => Seen::Unreadable(why.clone()),
            });
            last = Some(now);
        }
        if !wait() {
            return;
        }
    }
}

/// The lines around a change that a diff shows.
const CONTEXT: usize = 3;

/// The change from `before` to `after` as a unified diff, by the longest common subsequence of
/// their lines.
fn unified(name: &str, before: &str, after: &str) -> String {
    let old: Vec<&str> = before.split_inclusive('\n').collect();
    let new: Vec<&str> = after.split_inclusive('\n').collect();
    // `common[i][j]`: the longest common subsequence of `old[i..]` and `new[j..]`.
    let mut common = vec![vec![0u32; new.len() + 1]; old.len() + 1];
    for i in (0..old.len()).rev() {
        for j in (0..new.len()).rev() {
            common[i][j] = if old[i] == new[j] {
                common[i + 1][j + 1] + 1
            } else {
                common[i + 1][j].max(common[i][j + 1])
            };
        }
    }
    // Each line with its sign and the lines of the two texts before it.
    let mut edits: Vec<(char, &str, usize, usize)> = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        if i < old.len() && j < new.len() && old[i] == new[j] {
            edits.push((' ', old[i], i, j));
            i += 1;
            j += 1;
        } else if j == new.len() || (i < old.len() && common[i + 1][j] >= common[i][j + 1]) {
            edits.push(('-', old[i], i, j));
            i += 1;
        } else {
            edits.push(('+', new[j], i, j));
            j += 1;
        }
    }
    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for (at, _) in edits.iter().enumerate().filter(|(_, e)| e.0 != ' ') {
        let from = at.saturating_sub(CONTEXT);
        let to = (at + CONTEXT + 1).min(edits.len());
        match hunks.last_mut() {
            Some(hunk) if from <= hunk.1 => hunk.1 = to,
            _ => hunks.push((from, to)),
        }
    }
    let mut out = format!("--- {name}\n+++ {name}\n");
    for (from, to) in hunks {
        let lines = &edits[from..to];
        let count = |other: char| lines.iter().filter(|e| e.0 != other).count();
        let (olds, news) = (count('+'), count('-'));
        // A side with no line is given by the line before it.
        let start = |line: usize, n: usize| if n == 0 { line } else { line + 1 };
        out.push_str(&format!(
            "@@ -{},{olds} +{},{news} @@\n",
            start(lines[0].2, olds),
            start(lines[0].3, news)
        ));
        for (sign, line, ..) in lines {
            out.push(*sign);
            out.push_str(line);
            if !line.ends_with('\n') {
                out.push_str("\n\\ No newline at end of file\n");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "Model one\n\nStructural parameters\n    CL = 5 [L/h] positive\n";

    /// What a watch emits for the readings, given in turn.
    fn watched(readings: &[Result<&str, &str>]) -> Vec<String> {
        let next = std::cell::Cell::new(0);
        let mut out = Vec::new();
        watch(
            "one.mantra",
            || {
                let reading = readings[next.get()];
                next.set(next.get() + 1);
                reading.map(String::from).map_err(String::from)
            },
            |seen| {
                out.push(match seen {
                    Seen::Report(r) => format!("{}:{}", r.revision, r.diagnostics.len()),
                    Seen::Unreadable(why) => why,
                })
            },
            || next.get() < readings.len(),
        );
        out
    }

    #[test]
    fn a_watch_reports_each_text_once_and_a_lost_file_ends_the_last_answer() {
        let n = |text: &str| analyze(text, 1).diagnostics.len();
        let other = format!("{MODEL}    CL = 6 [L/h] positive\n");
        assert_ne!(n(MODEL), n(&other));
        assert_eq!(
            watched(&[
                Ok(MODEL),
                Ok(MODEL),
                Ok(&other),
                Err("gone"),
                Err("gone"),
                Ok(&other),
                Ok(MODEL),
            ]),
            [
                format!("1:{}", n(MODEL)),
                format!("2:{}", n(&other)),
                "gone".into(),
                format!("3:{}", n(&other)),
                format!("4:{}", n(MODEL)),
            ]
        );
    }

    #[test]
    fn a_diff_names_the_lines_of_both_sides() {
        let before = "a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\nl\n";
        let after = "a\nB\nc\nd\ne\nf\ng\nh\ni\nj\nl\nm\n";
        assert_eq!(
            unified("x", before, after),
            "--- x\n+++ x\n@@ -1,5 +1,5 @@\n a\n-b\n+B\n c\n d\n e\n\
             @@ -8,5 +8,5 @@\n h\n i\n j\n-k\n l\n+m\n"
        );
        assert_eq!(
            unified("x", "", "a\n"),
            "--- x\n+++ x\n@@ -0,0 +1,1 @@\n+a\n"
        );
        assert_eq!(
            unified("x", "a", "a\n"),
            "--- x\n+++ x\n@@ -1,1 +1,1 @@\n-a\n\\ No newline at end of file\n+a\n"
        );
    }
}
