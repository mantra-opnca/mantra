//! `mantra dsl` (issue #503, `docs/model-text.md`): checking, building, laying out and exporting
//! `.mantra` documents. The language is `mantra-model-text`; what is here is files, streams and
//! exit codes. A command that finds an error writes no file.

use super::build_record::{Association, ASSOCIATION_SCHEMA};
use super::document_catalog::{reg, reg_unread};
use super::dsl_after_fit::{self, Places, PostFitFigures, POST_FIT_SCHEMA};
use super::dsl_build::{self, json_text, BuildManifest, Origin, Runner, BUILD_MANIFEST_SCHEMA};
use super::dsl_bundle;
use super::dsl_compose;
use super::dsl_coverage;
use super::dsl_extensions::{self, Lock, Modules, LOCK_SCHEMA};
use super::dsl_fit::{self, DslFitArgs};
use super::dsl_plot::{self, PlotFiles};
use super::frem_cli::write_new;
use super::{Ctx, Exit};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Subcommand, ValueEnum};
use mantra_api::bundle::compute_sha256;
use mantra_api::jobs::write_file_atomically;
use mantra_api::model::composition::document::ModelComposition;
use mantra_document::catalog::{Entry, Role};
use mantra_model_text::{
    analyze_in, analyze_plot, export, extension_reference, format_in, syntax::is_plot, Analysis,
    BuildRefusal, BuildRequest, Built, CallReport, CheckReport, Diagnostic, Host, Position,
    Severity, CHECK_REPORT_SCHEMA,
};
use schemars::JsonSchema;
use serde::Serialize;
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
    /// whether the compiler takes the model, or the figure format the figure. It writes no file and
    /// runs no recipe. The exit code is 1 where anything in the document is an error.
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
        /// A fit that a figure reads: the name its `Input` row has, and the run bundle of `mantra
        /// fit`. Without it the figure's columns are checked, and not its values.
        #[arg(long = "input", value_name = "NAME=RUN")]
        inputs: Vec<String>,
    },
    /// Makes one of a document's builds: the model with the requests and recipes a `Build`
    /// section names, or the model as written. With `--out-dir` everything a fit takes is
    /// written, and the `mantra fit` command is printed. Without a destination the package goes
    /// to standard output. Nothing is written where the build has an error. A document that is a
    /// figure is written as one figure specification with every value in it, which `mantra plot
    /// render` draws.
    Build {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// The build to make: a `Build` section's name, or `base` for the model as written.
        /// Without it, the one `Default build` names, and `base` where the document names none.
        #[arg(long, value_name = "NAME")]
        build: Option<String>,
        /// The `Fit settings` in force over the common ones, or `default` for the common ones
        /// alone. Without it, the set the build names, then the one `Default settings` names.
        #[arg(long, value_name = "NAME")]
        settings: Option<String>,
        /// The events of the printed fit, in place of those `Data` names, and what a `Construct
        /// FREM` recipe reads where the document names none for it.
        #[arg(long, value_name = "EVENTS.json")]
        events: Option<PathBuf>,
        /// Where the package goes, alone; or the figure.
        #[arg(short, long, value_name = "MODEL.json", group = "destination")]
        output: Option<PathBuf>,
        /// The directory the whole build goes to: the package, the held parameters and the prior
        /// it has, what its recipes report, and `manifest.json`, which says what each file is.
        #[arg(long, value_name = "DIR", group = "destination")]
        out_dir: Option<PathBuf>,
        /// Where the record of a composition goes, as `mantra compose --record` writes it. The
        /// directory of `--out-dir` has it already.
        #[arg(long, value_name = "RECORD.json", requires = "output")]
        record: Option<PathBuf>,
        /// A fit that a figure reads: the name its `Input` row has, and the run bundle of `mantra
        /// fit`.
        #[arg(long = "input", value_name = "NAME=RUN")]
        inputs: Vec<String>,
        /// Replace an existing file, or a directory this command wrote.
        #[arg(long, requires = "destination")]
        overwrite: bool,
    },
    /// Makes one of a document's builds and fits it: `mantra dsl build --out-dir` and then the
    /// `mantra fit` command that prints, which the run records as its own. Any flag of `mantra
    /// fit` given here stands over the document's `Fit settings`. Nothing is fitted where the
    /// build has an error.
    Fit(Box<DslFitArgs>),
    /// Draws the `After fit` figures of a build again, from a finished run of it. Nothing is
    /// fitted and the run is not changed. What is the same as before is left as it is.
    Figures {
        /// The `.mantra` document.
        file: PathBuf,
        /// The run of the build: the directory `mantra dsl fit` gave its `--bundle`, or `runs/BUILD-N`.
        #[arg(long, value_name = "RUN")]
        bundle: PathBuf,
        /// The build whose figures are drawn. Without it, the one that is fitted where none is
        /// named.
        #[arg(long, value_name = "NAME")]
        build: Option<String>,
        /// The project that figures of a plotset are drawn from.
        #[arg(long, value_name = "DIR")]
        project: Option<PathBuf>,
        /// Where the figures go. Without it, `RUN-figures` beside the run.
        #[arg(long, value_name = "DIR")]
        figures_dir: Option<PathBuf>,
    },
    /// Lists the builds of a document: what each is made of, what its recipes read, and which is
    /// made where none is named. It runs nothing.
    Builds {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// `human`, or `json`.
        #[arg(long, value_enum, default_value = "human")]
        format: CheckFormat,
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
    /// cannot say. A composition document with its models (`--child`) is written as a document for
    /// each, which stay apart: the composition's, and one named after each child beside it. The
    /// bundle of a fit (`--bundle`) is written as the document of that fit: the model it started
    /// from, what it held, its prior, its events and its settings.
    Export {
        /// The model package, or `-` for standard input; or a composition document.
        #[arg(required_unless_present = "bundle")]
        model: Option<PathBuf>,
        /// The run bundle of a fit. The files its settings name go to a directory beside the
        /// document, and the document is given only where its fit would be the run's: the same
        /// configuration and runtime policy. Nothing is fitted.
        #[arg(long, value_name = "RUN", conflicts_with_all = ["model", "children"])]
        bundle: Option<PathBuf>,
        /// With `--bundle`, the model the run started from and nothing else the run was given. It
        /// says what it leaves out.
        #[arg(long, requires = "bundle")]
        model_only: bool,
        /// A held-parameter request to write beside the model, as `Held parameters`.
        #[arg(long, value_name = "HELD.json", conflicts_with_all = ["bundle", "children"])]
        held_request: Option<PathBuf>,
        /// A population prior to write beside the model, as `Population prior`.
        #[arg(long, value_name = "PRIOR.json", conflicts_with_all = ["bundle", "children"])]
        population_prior: Option<PathBuf>,
        /// A model of a composition: its package, which must be the one the composition pins.
        #[arg(long = "child", value_name = "NAME=MODEL.json", requires = "output")]
        children: Vec<String>,
        /// Where the document goes; without it, standard output. The document of a run needs it.
        #[arg(short, long, value_name = "MODEL.mantra")]
        output: Option<PathBuf>,
        /// Replace an existing file.
        #[arg(long, requires = "output")]
        overwrite: bool,
    },
    /// Gives back the document a run was built from, byte for byte, where its bundle keeps it
    /// (`mantra fit --keep-source`, which `mantra dsl fit` takes too). It runs nothing.
    Restore {
        /// The run bundle.
        #[arg(long, value_name = "RUN")]
        bundle: PathBuf,
        /// Where the document goes; without it, standard output.
        #[arg(short, long, value_name = "MODEL.mantra")]
        output: Option<PathBuf>,
        /// Writes the models and Lua modules the document is written with too, each at its path
        /// from the document.
        #[arg(long, requires = "output")]
        with_dependencies: bool,
        /// Replace existing files.
        #[arg(long, requires = "output")]
        overwrite: bool,
    },
    /// Writes a document in the language's own rows: each call of an extension is replaced by the
    /// rows it stands for, which a colleague without the modules can read and edit. It runs no
    /// recipe. An `Expand model` stays as it is written: what that makes is a package, which
    /// `mantra dsl build` gives.
    Expand {
        /// The `.mantra` document, or `-` for standard input.
        file: PathBuf,
        /// Where the document goes; without it, standard output.
        #[arg(short, long, value_name = "MODEL.mantra")]
        output: Option<PathBuf>,
        /// Where a record goes of each call, what it was given, the rows it wrote and the modules
        /// by digest (`mantra.model-text-expansion/v1alpha1`).
        #[arg(long, value_name = "REPORT.json")]
        report: Option<PathBuf>,
        /// Replace an existing file.
        #[arg(long)]
        overwrite: bool,
    },
    /// Runs a project's `mantra.lua` and writes `mantra.lock` beside it, which pins that file and
    /// every module by digest. Nothing else updates a pin. It needs `--trust-project`.
    Lock {
        /// A directory of the project; its `mantra.lua` is there or above.
        #[arg(default_value = ".")]
        directory: PathBuf,
    },
    /// Lists the extensions a document may use: what each adds to the language, its rows and its
    /// table. Those of a project are listed under `--trust-project`.
    Extensions {
        /// The directory of the document.
        #[arg(default_value = ".")]
        directory: PathBuf,
        /// `human`, or `json`.
        #[arg(long, value_enum, default_value = "human")]
        format: CheckFormat,
        /// Prints the Lua of an extension that comes with MANTRA, to read or to start from.
        #[arg(long, value_name = "ID", conflicts_with = "directory")]
        source: Option<String>,
    },
    /// Prints the reference page: every heading, every readable row and every diagnostic code.
    Reference {
        /// Prints instead where a document says each request, operation and command, or why it does
        /// not.
        #[arg(long)]
        coverage: bool,
    },
}

impl DslCommand {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "dsl-check",
            Self::Build { .. } => "dsl-build",
            Self::Fit(_) => "dsl-fit",
            Self::Figures { .. } => "dsl-figures",
            Self::Builds { .. } => "dsl-builds",
            Self::Fmt { .. } => "dsl-fmt",
            Self::Export { .. } => "dsl-export",
            Self::Restore { .. } => "dsl-restore",
            Self::Expand { .. } => "dsl-expand",
            Self::Lock { .. } => "dsl-lock",
            Self::Extensions { .. } => "dsl-extensions",
            Self::Reference { .. } => "dsl-reference",
        }
    }
}

fn is_stream(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// The source as findings name it.
pub(super) fn source_name(path: &Path) -> String {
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

/// Refuses a fit given to a document that is no figure.
fn refuse_inputs(file: &Path, inputs: &dsl_plot::Inputs) -> Result<()> {
    if inputs.is_empty() {
        return Ok(());
    }
    bail!(
        "`--input` gives a fit to a figure, and {} says a model",
        source_name(file)
    )
}

/// Refuses an output that is the file the command read.
pub(super) fn refuse_input(output: &Path, input: &Path) -> Result<()> {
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

fn refuse_output(output: Option<&Path>, read: &Path) -> Result<()> {
    output.map_or(Ok(()), |output| refuse_input(output, read))
}

pub(super) fn exit(good: bool) -> Exit {
    if good {
        Exit::Success
    } else {
        Exit::Failure
    }
}

pub(crate) fn run(ctx: &Ctx<'_>, command: DslCommand, trusted: bool) -> Result<Exit> {
    match command {
        DslCommand::Check {
            file,
            format,
            watch: false,
            inputs,
        } => {
            let text = read(&file)?;
            let inputs = dsl_plot::inputs(&inputs)?;
            if is_plot(&text) {
                return dsl_plot::check(ctx, &file, &text, format, &inputs);
            }
            refuse_inputs(&file, &inputs)?;
            let host = Runner::new(ctx, &file, None, trusted);
            let report = CheckReport::of(
                &source_name(&file),
                &text,
                &analyze_in(&text, 1, &host),
                &host,
            );
            ctx.frontend.stdout(&match format {
                CheckFormat::Human => report.text(),
                CheckFormat::Json => serde_json::to_string_pretty(&report)?,
            });
            Ok(exit(report.is_good()))
        }
        DslCommand::Check {
            file,
            format,
            watch: true,
            inputs,
        } => {
            let inputs = dsl_plot::inputs(&inputs)?;
            if is_stream(&file) {
                bail!("`--watch` reads a file again and again; standard input is read once");
            }
            watch(
                &source_name(&file),
                &Runner::new(ctx, &file, None, trusted),
                &|| PlotFiles::new(&file, &inputs),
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
            build,
            settings,
            events,
            output,
            out_dir,
            record,
            inputs,
            overwrite,
        } => {
            let (name, text) = source(&file)?;
            let inputs = dsl_plot::inputs(&inputs)?;
            if is_plot(&text) {
                let flags = [
                    ("--build", build.is_some()),
                    ("--settings", settings.is_some()),
                    ("--events", events.is_some()),
                    ("--out-dir", out_dir.is_some()),
                    ("--record", record.is_some()),
                ];
                dsl_plot::refuse_model_flags(&file, &flags)?;
                return dsl_plot::build(ctx, &file, &text, &inputs, output.as_deref(), overwrite);
            }
            refuse_inputs(&file, &inputs)?;
            let runner = Runner::new(ctx, &file, events.as_deref(), trusted);
            let analysis = analyze_in(&text, 1, &runner);
            let request = BuildRequest {
                build: build.as_deref(),
                settings: settings.as_deref(),
                flags: &[],
            };
            let Some(built) = make(ctx, &name, &text, &analysis, &request, &runner)? else {
                return Ok(Exit::Failure);
            };
            if let Some(directory) = &out_dir {
                let origin = Origin {
                    name: &name,
                    file: &file,
                    text: &text,
                };
                let command =
                    dsl_build::write_directory(&built, &origin, &runner, directory, overwrite)?;
                ctx.frontend.note(&format!("wrote {}", directory.display()));
                ctx.frontend.stdout(&dsl_build::shell_line(&command));
                return Ok(Exit::Success);
            }
            if let Some(warning) = dsl_build::left_behind(&built) {
                ctx.frontend.note(&warning);
            }
            let children = built.composition.iter().flat_map(|c| &c.children);
            let children = children.map(|c| &c.source);
            let outputs = [output.as_deref(), record.as_deref()];
            for read in built.sources.iter().chain(children) {
                for output in outputs {
                    refuse_output(output, &runner.directory.join(read))?;
                }
            }
            for read in runner.events_read(&built) {
                refuse_output(output.as_deref(), &read)?;
            }
            if let Some(record) = &record {
                let Some(composed) = &built.composition else {
                    bail!("{name} is no composition, so there is no record of one to write");
                };
                refuse_output(Some(record), &file)?;
                if output.as_ref() == Some(record) {
                    bail!("--record and -o name one file, {}", record.display());
                }
                for path in output.iter().chain([record]) {
                    if path.exists() && !overwrite {
                        bail!("{} exists; pass --overwrite to replace it", path.display());
                    }
                }
                write_new(record, json_text(&composed.record)?.as_bytes(), overwrite)?;
                ctx.frontend.note(&format!("wrote {}", record.display()));
            }
            let package = json_text(&built.package)?;
            deliver(ctx, &file, &package, output.as_deref(), overwrite)
        }
        DslCommand::Fit(fit) => dsl_fit::build(ctx, &fit, trusted),
        DslCommand::Figures {
            file,
            bundle,
            build,
            project,
            figures_dir,
        } => {
            let places = Places {
                bundle: Some(&bundle),
                figures: figures_dir.as_deref(),
                project: project.as_deref(),
            };
            dsl_after_fit::again(ctx, &file, build.as_deref(), places, trusted)
        }
        DslCommand::Builds { file, format } => {
            let text = read(&file)?;
            if is_plot(&text) {
                return Err(dsl_plot::refuse_command(&file, "which has no builds"));
            }
            let analysis = analyze_in(&text, 1, &Runner::new(ctx, &file, None, trusted));
            let builds = analysis.builds();
            let name = source_name(&file);
            ctx.frontend.stdout(&match format {
                CheckFormat::Human => dsl_build::listing(&builds, &analysis.sets()),
                CheckFormat::Json => serde_json::to_string_pretty(&serde_json::json!({
                    "source": name,
                    "builds": builds,
                    "settings": analysis.sets(),
                }))?,
            });
            let broken = analysis.has_errors() || builds.iter().any(|b| b.broken);
            if broken {
                ctx.frontend
                    .note(&format!("{name} has errors; `mantra dsl check` says where"));
            }
            Ok(Exit::Success)
        }
        DslCommand::Fmt {
            file,
            check,
            write,
            diff,
        } => {
            let runner = Runner::new(ctx, &file, None, trusted);
            fmt(ctx, &file, &runner, [check, write, diff])
        }
        DslCommand::Expand {
            file,
            output,
            report,
            overwrite,
        } => {
            let runner = Runner::new(ctx, &file, None, trusted);
            expand(ctx, &file, &runner, [output, report], overwrite)
        }
        DslCommand::Lock { directory } => {
            let (file, modules, changed) = dsl_extensions::write_lock(&directory, trusted)?;
            let done = if changed {
                "wrote"
            } else {
                "nothing changed in"
            };
            ctx.frontend.note(&format!("{done} {}", file.display()));
            ctx.frontend
                .stdout(&serde_json::to_string_pretty(&modules)?);
            Ok(Exit::Success)
        }
        DslCommand::Extensions {
            source: Some(id), ..
        } => {
            let text = dsl_extensions::source_of(&id)?;
            ctx.frontend.stdout(text.trim_end_matches('\n'));
            Ok(Exit::Success)
        }
        DslCommand::Extensions {
            directory, format, ..
        } => {
            let all = Modules::of(&directory, trusted).all();
            let all = all.map_err(|e| anyhow!("{e}"))?;
            ctx.frontend.stdout(&match format {
                CheckFormat::Human => {
                    let pages = all.iter().map(|(_, e)| extension_reference(e));
                    pages.collect::<String>().trim().to_string()
                }
                CheckFormat::Json => {
                    let all = all.iter().map(|(pin, extension)| {
                        serde_json::json!({"module": pin, "extension": extension})
                    });
                    serde_json::to_string_pretty(&all.collect::<Vec<_>>())?
                }
            });
            Ok(Exit::Success)
        }
        DslCommand::Restore {
            bundle,
            output,
            with_dependencies,
            overwrite,
        } => dsl_bundle::restore(
            ctx,
            &bundle,
            output.as_deref(),
            with_dependencies,
            overwrite,
        ),
        DslCommand::Export {
            bundle: Some(bundle),
            model_only,
            output,
            overwrite,
            ..
        } => {
            if model_only {
                let document = dsl_bundle::export_model(ctx, &bundle)?;
                return deliver(ctx, &bundle, &document, output.as_deref(), overwrite);
            }
            let Some(output) = output else {
                bail!(
                    "the document of a run has its events and requests in files beside it; say \
                     where with -o, or export the model alone with --model-only"
                );
            };
            dsl_bundle::export(ctx, &bundle, &output, overwrite)
        }
        DslCommand::Export {
            model,
            children,
            held_request,
            population_prior,
            output,
            overwrite,
            ..
        } => {
            let model = model.expect("the parser asks for a model or a bundle");
            let text = read(&model)?;
            let name = source_name(&model);
            let beside = held_request.is_some() || population_prior.is_some();
            if let Some(composition) = composition(&text).with_context(|| name.clone())? {
                if beside {
                    bail!("{name} is a composition; --held-request and --population-prior go with a package");
                }
                return dsl_compose::export(
                    ctx,
                    &composition,
                    &model,
                    &children,
                    output.as_deref(),
                    overwrite,
                );
            }
            if !children.is_empty() {
                bail!("{name} is a model package, which has no children; leave --child out");
            }
            let loaded = mantra_api::model::load_model_package(text.as_bytes())
                .map_err(|e| anyhow!("{name}: {e}"))?;
            let document = if beside {
                let runner = Runner::new(ctx, &model, None, trusted);
                let held = held_request.as_deref();
                let prior = population_prior.as_deref();
                dsl_bundle::export_with(&model, &loaded.package, held, prior, &runner)?
            } else {
                export(&loaded.package).map_err(|e| anyhow!("{name}: {e}"))?
            };
            deliver(ctx, &model, &document, output.as_deref(), overwrite)
        }
        DslCommand::Reference { coverage } => {
            let page = match coverage {
                false => dsl_extensions::reference(),
                true => dsl_coverage::page().map_err(|missing| {
                    anyhow!(
                        "the coverage tables lack a place for: {}",
                        missing.join("; ")
                    )
                })?,
            };
            ctx.frontend.stdout(page.trim_end_matches('\n'));
            Ok(Exit::Success)
        }
    }
}

/// The composition `text` is, where it says it is one.
fn composition(text: &str) -> Result<Option<ModelComposition>> {
    let value: serde_json::Value = serde_json::from_str(text).unwrap_or_default();
    let version = value["schema_version"].as_str().unwrap_or_default();
    if !version.starts_with("mantra.model-composition/") {
        return Ok(None);
    }
    Ok(Some(serde_json::from_value(value)?))
}

/// A document by the name findings give it, and its text.
pub(super) fn source(file: &Path) -> Result<(String, String)> {
    Ok((source_name(file), read(file)?))
}

/// Makes a build and says what it is made of, or shows what is wrong and gives none.
pub(super) fn make(
    ctx: &Ctx<'_>,
    name: &str,
    text: &str,
    analysis: &Analysis,
    request: &BuildRequest<'_>,
    runner: &Runner<'_>,
) -> Result<Option<Built>> {
    let say = |found: &[Diagnostic]| {
        for diagnostic in found {
            ctx.frontend.note(&diagnostic.render(name, text));
        }
    };
    let built = match analysis.build_with(request, runner) {
        Ok(built) => built,
        Err(BuildRefusal::Selection(message)) => bail!("{name}: {message}"),
        Err(BuildRefusal::Findings(found)) => {
            say(&found);
            ctx.frontend.note(&format!("{name}: nothing was built"));
            return Ok(None);
        }
    };
    let warnings = analysis.diagnostics.iter();
    let warnings = warnings.filter(|d| d.severity == Severity::Warning);
    say(&warnings.cloned().collect::<Vec<_>>());
    ctx.frontend.note(&dsl_build::headline(&built));
    let lines = dsl_build::created(&built).into_iter();
    for line in lines.chain(dsl_build::read(&built, runner)) {
        ctx.frontend.note(&line);
    }
    if let Some(table) = dsl_build::settings(&built) {
        ctx.frontend.note(&table);
    }
    Ok(Some(built))
}

fn fmt(
    ctx: &Ctx<'_>,
    file: &Path,
    host: &dyn Host,
    [check, write, diff]: [bool; 3],
) -> Result<Exit> {
    if write && is_stream(file) {
        bail!("`--write` rewrites a file; without it the new text goes to standard output");
    }
    let text = read(file)?;
    let formatted = format_in(&text, host);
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

/// The form of what `mantra dsl expand --report` writes.
pub(crate) const EXPANSION_SCHEMA: &str = "mantra.model-text-expansion/v1alpha1";

/// What the extensions of a document wrote.
#[derive(Debug, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpansionRecord<'a> {
    schema_version: &'static str,
    mantra_version: &'static str,
    lua_version: String,
    document: super::dsl_build::DocumentRecord,
    /// Of the core rows, which the command writes.
    expanded_sha256: String,
    modules: Vec<super::dsl_extensions::Pin>,
    calls: &'a [CallReport],
    /// Absent where the document has no model of its own.
    semantic_hash: Option<&'a str>,
    canonical_digest: Option<String>,
}

/// The reports `mantra dsl` writes, and the lock.
pub(crate) fn contracts() -> Result<Vec<Entry>> {
    Ok(vec![
        reg_unread::<CheckReport>(
            Role::Output,
            "model-text-check",
            CHECK_REPORT_SCHEMA,
            "MANTRA model text check report",
        )?,
        reg_unread::<BuildManifest>(
            Role::Output,
            "model-text-build",
            BUILD_MANIFEST_SCHEMA,
            "MANTRA model text build manifest",
        )?,
        reg_unread::<ExpansionRecord<'static>>(
            Role::Output,
            "model-text-expansion",
            EXPANSION_SCHEMA,
            "MANTRA model text expansion report",
        )?,
        reg_unread::<PostFitFigures>(
            Role::Output,
            "post-fit-figures",
            POST_FIT_SCHEMA,
            "MANTRA figures after a fit",
        )?,
        reg_unread::<Association>(
            Role::Output,
            "model-text-association",
            ASSOCIATION_SCHEMA,
            "MANTRA model text run association",
        )?,
        reg::<Lock>(
            Role::Output,
            "extension-lock",
            LOCK_SCHEMA,
            "MANTRA extension lock",
        )?,
    ])
}

/// The document in core rows, and the record of its calls.
fn expand(
    ctx: &Ctx<'_>,
    file: &Path,
    runner: &Runner<'_>,
    [output, report]: [Option<PathBuf>; 2],
    overwrite: bool,
) -> Result<Exit> {
    let (name, text) = source(file)?;
    if is_plot(&text) {
        return Err(dsl_plot::refuse_command(file, "which no extension adds to"));
    }
    let analysis = analyze_in(&text, 1, runner);
    if !analysis.unexpanded().is_empty() {
        for diagnostic in analysis.unexpanded() {
            ctx.frontend.note(&diagnostic.render(&name, &text));
        }
        ctx.frontend.note(&format!("{name}: nothing was expanded"));
        return Ok(Exit::Failure);
    }
    let core = match analysis.core() {
        Some(core) => core.to_string(),
        None => format_in(&text, runner).text,
    };
    // What is given out is the same model, read on its own.
    let again = analyze_in(&core, 1, runner);
    let digest = |a: &Analysis| a.compiled.as_ref().map(|c| c.canonical_digest.clone());
    if !again.calls().is_empty() || digest(&again) != digest(&analysis) {
        bail!("{name}: its core rows do not read as the same model, so they are not given");
    }
    for path in output.iter().chain(&report) {
        refuse_input(path, file)?;
        if path.exists() && !overwrite {
            bail!("{} exists; pass --overwrite to replace it", path.display());
        }
    }
    if let Some(report) = &report {
        if output.as_ref() == Some(report) {
            bail!("--report and -o name one file, {}", report.display());
        }
        let used = analysis.calls().iter().map(|c| c.extension.as_str());
        let modules = runner.modules.pins(used).map_err(|e| anyhow!("{e}"))?;
        let record = ExpansionRecord {
            schema_version: EXPANSION_SCHEMA,
            mantra_version: env!("CARGO_PKG_VERSION"),
            lua_version: mantra_lua::lua_version().to_string(),
            document: super::dsl_build::DocumentRecord {
                path: name.clone(),
                sha256: compute_sha256(text.as_bytes()),
            },
            expanded_sha256: compute_sha256(core.as_bytes()),
            modules,
            calls: analysis.calls(),
            semantic_hash: analysis.compiled.as_ref().map(|c| c.semantic_hash.as_str()),
            canonical_digest: digest(&analysis),
        };
        write_new(report, json_text(&record)?.as_bytes(), overwrite)?;
        ctx.frontend.note(&format!("wrote {}", report.display()));
    }
    deliver(ctx, file, &core, output.as_deref(), overwrite)
}

/// `text` at `output`, or on standard output.
pub(super) fn deliver(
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
    Report(Box<CheckReport>),
    Unreadable(String),
}

/// Reads until `wait` says to stop, and emits once for each reading that differs from the one
/// before it: a report of the text just read, or why there is no text. A file that is gone and
/// comes back with the text it had is reported again.
fn watch<'f>(
    source: &str,
    host: &dyn Host,
    files: &dyn Fn() -> PlotFiles<'f>,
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
                    let report = if is_plot(text) {
                        CheckReport::of_plot(source, text, &analyze_plot(text, revision, &files()))
                    } else {
                        let analysis = analyze_in(text, revision, host);
                        CheckReport::of(source, text, &analysis, host)
                    };
                    Seen::Report(Box::new(report))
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

    use mantra_model_text::analyze;

    const MODEL: &str = "Model one\n\nStructural parameters\n    CL = 5 [L/h] positive\n";

    /// What a watch emits for the readings, given in turn.
    fn watched(readings: &[Result<&str, &str>]) -> Vec<String> {
        struct Nothing;
        impl Host for Nothing {
            fn prior(
                &self,
                _: &mantra_api::model::ModelPackage,
                _: Option<&mantra_api::model::held::HeldParameterRequest>,
                _: &serde_json::Value,
            ) -> Result<serde_json::Value, String> {
                unreachable!("the texts have no prior")
            }
            fn expand(&self, _: &str) -> Result<mantra_model_text::Expansion, String> {
                unreachable!("a check runs no recipe")
            }
            fn has_events(&self) -> bool {
                false
            }
            fn construct_frem(
                &self,
                _: &mantra_api::model::ModelPackage,
                _: &serde_json::Value,
                _: Option<&str>,
            ) -> Result<mantra_model_text::Construction, String> {
                unreachable!("a check runs no recipe")
            }
        }
        let inputs = dsl_plot::Inputs::new();
        let next = std::cell::Cell::new(0);
        let mut out = Vec::new();
        watch(
            "one.mantra",
            &Nothing,
            &|| PlotFiles::new(Path::new("one.mantra"), &inputs),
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
