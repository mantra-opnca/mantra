//! `mantra document` (issue #384, `docs/document-authoring.md`): the generic document service
//! from the command line. Discovery (`schemas`), explanation and inspection (`show`), layered
//! checks (`check`), typed drafts (`new`, `open`, `set`, ... `export`) and guided entry (`prompt`,
//! `build --interactive`) over every registered contract, all read from the one catalog
//! (`document_catalog.rs`). No leaf runs a consumer: saving a document is never a fit, a
//! simulation, a check or a rendering.

use super::{Ctx, Exit};
use crate::document_catalog::catalog;
use anyhow::{bail, Context as _, Result};
use clap::{Subcommand, ValueEnum};
use mantra_document::catalog::{Authoring, Catalog, Context, Role};
use mantra_document::check::{self, CheckReport};
use mantra_document::draft::{Applied, Draft, Literal, Operation, DOCUMENT_DRAFT_SCHEMA};
use mantra_document::guided;
use mantra_document::status::{
    self, EditReport, ExportReport, DOCUMENT_EDIT_SCHEMA, DOCUMENT_EXPORT_SCHEMA,
};
use mantra_document::view::{self, ViewOptions};
use mantra_document::{lossless, Diagnostic};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Format {
    Text,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RoleFilter {
    Input,
    Output,
    Both,
    Record,
    Stream,
    Legacy,
    /// Every contract built with `mantra document` or a specialized command.
    Authorable,
}

#[derive(Debug, Subcommand)]
pub enum DocumentCommand {
    /// The registered contracts: key, version, role, how each is built, the owner layers that
    /// check it, the context it can be checked against and the command arguments that read it.
    /// Versions held by more than one contract are listed; such a document is identified only by
    /// an explicit `--schema`.
    Schemas {
        #[arg(long, value_enum)]
        role: Option<RoleFilter>,
        /// Only the contracts a command argument reads, as `COMMAND:ARGUMENT` (`vpc:request`,
        /// `plot render:spec`), or every argument of `COMMAND`.
        #[arg(long, value_name = "COMMAND[:ARGUMENT]")]
        consumer: Option<String>,
        #[arg(long, value_enum, default_value = "text")]
        format: Format,
    },
    /// Explain a contract's fields (`--schema KEY`) or show a document's values (`--file PATH`)
    /// at a JSON Pointer (`--at /binning`; RFC 6901, `~1` for `/` and `~0` for `~` in a key).
    /// A schema view gives each field's type, whether it is required, its constraints, its
    /// alternatives by name, its description and its schema default and examples, each labelled;
    /// a file view gives each value, the alternative it selects and how, the fields it leaves out
    /// and the required ones it lacks, and every check layer. Nothing is written, filled or
    /// normalized.
    Show {
        /// The contract, by catalog key (`mantra document schemas`).
        #[arg(long, value_name = "KEY", required_unless_present = "file")]
        schema: Option<String>,
        /// A document to show; its contract is identified by its version unless `--schema` names
        /// it.
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,
        #[arg(long, value_name = "POINTER", default_value = "")]
        at: String,
        /// Levels of fields shown below `--at` (default 2 for a schema, all for a file).
        #[arg(long)]
        depth: Option<usize>,
        /// Resolve a union for the view, as `POINTER=ALTERNATIVE` (repeatable).
        #[arg(long = "choose", value_name = "POINTER=ALTERNATIVE")]
        choose: Vec<String>,
        /// Text output: the first line shown (0-based).
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Text output: at most this many lines, the rest named in a closing line.
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, value_enum, default_value = "text")]
        format: Format,
        /// Write the view here instead of stdout.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Check a document layer by layer (`mantra.document-check/v1alpha1`): strict JSON and the
    /// registered schema; the owning type's reader and versions; the owner's own rules; the owner's
    /// checks against artifacts given as `--context NAME=PATH`; and execution, which only the
    /// consuming command performs. A layer that cannot run says why. Exits 1 when a layer that
    /// ran failed or the schema and typed layers did not both pass.
    Check {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long, value_name = "KEY")]
        schema: Option<String>,
        /// An artifact the owner checks against, as `NAME=PATH` (repeatable; `mantra document
        /// show --schema KEY` lists the names).
        #[arg(long = "context", value_name = "NAME=PATH")]
        context: Vec<String>,
        #[arg(long, value_enum, default_value = "json")]
        format: Format,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Start a draft of a contract (`mantra.document-draft/v1alpha1`, a sidecar file: the
    /// document is written only by `export`). The draft holds the required constants the
    /// contract fixes, and nothing else.
    New {
        #[arg(long, value_name = "KEY")]
        schema: String,
        #[arg(long, value_name = "PATH")]
        draft: PathBuf,
        /// Replace a draft already at PATH.
        #[arg(long)]
        force: bool,
    },
    /// Start a draft from an existing document; an export of it unchanged writes the file's own
    /// bytes.
    Open {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long, value_name = "PATH")]
        draft: PathBuf,
        #[arg(long, value_name = "KEY")]
        schema: Option<String>,
        #[arg(long)]
        force: bool,
    },
    /// Write one value at a pointer, of the kind named: a string stays a string however numeric
    /// it looks. Objects the path needs are created where the schema is unambiguous.
    Set {
        draft: PathBuf,
        /// RFC 6901 pointer (`/binning/bins`; `~1` for `/` and `~0` for `~` in a key).
        pointer: String,
        #[command(flatten)]
        value: ValueArgs,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Remove an object's field.
    Unset {
        draft: PathBuf,
        pointer: String,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Choose an alternative of the union at a pointer (`mantra document show --schema KEY --at
    /// POINTER` lists them). A choice that would drop values is refused and names them; rerun
    /// with `--discard` to accept exactly those.
    Choose {
        draft: PathBuf,
        pointer: String,
        alternative: String,
        #[arg(long)]
        discard: bool,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Insert an array element at an index, or at the end with `-` (`/quantiles/-`).
    Insert {
        draft: PathBuf,
        pointer: String,
        #[command(flatten)]
        value: ValueArgs,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Remove an array element or an object's field.
    Remove {
        draft: PathBuf,
        pointer: String,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Move a value from one pointer to another (reorder an array: `/layers/2` to `/layers/0`).
    Move {
        draft: PathBuf,
        from: String,
        to: String,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Place a JSON value whole at a pointer, read from a file: the expert's escape hatch,
    /// recorded as `import` in the draft's operations.
    Import {
        draft: PathBuf,
        pointer: String,
        #[arg(long, value_name = "PATH")]
        json: PathBuf,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// Apply a list of operations (a JSON array of `mantra.document-draft` operations, as a
    /// draft's `operations` holds them) in order: all of them, or none.
    Apply {
        draft: PathBuf,
        #[arg(long, value_name = "PATH")]
        ops: PathBuf,
        #[command(flatten)]
        edit: EditArgs,
    },
    /// What the draft lacks: required fields, unresolved choices, every check layer, and the
    /// commands that move it on (`mantra.document-status/v1alpha1`).
    Status {
        draft: PathBuf,
        #[arg(long = "context", value_name = "NAME=PATH")]
        context: Vec<String>,
        #[arg(long, value_enum, default_value = "json")]
        format: Format,
    },
    /// Write the draft's document. Refused unless the schema, typed and standalone layers pass
    /// (and every context layer supplied); an existing file is replaced only with `--force`, and
    /// always atomically. Never runs the command that reads the document.
    Export {
        draft: PathBuf,
        #[arg(long, value_name = "PATH")]
        output: PathBuf,
        #[arg(long = "context", value_name = "NAME=PATH")]
        context: Vec<String>,
        #[arg(long)]
        force: bool,
        /// Write nothing; report the bytes' digest and what they would replace.
        #[arg(long)]
        preview: bool,
        /// Refuse unless the bytes have this digest (a preview's `sha256`).
        #[arg(long, value_name = "SHA256")]
        expect_digest: Option<String>,
    },
    /// One step of guided entry on a draft (`mantra.document-prompt/v1alpha1`): with no
    /// `--answer`, what is asked; with one, the answer applied (or refused, the draft unchanged)
    /// and what is asked next. Answers are plain text (`3.5`, `square`, `yes`); words such as
    /// `:skip`, `:back`, `:done` and `:help` navigate. The headless form scripts and R drive.
    Prompt {
        draft: PathBuf,
        #[arg(long, value_name = "TEXT", allow_hyphen_values = true)]
        answer: Option<String>,
        #[arg(long = "context", value_name = "NAME=PATH")]
        context: Vec<String>,
        #[arg(long, value_enum, default_value = "json")]
        format: Format,
    },
    /// Guided entry at a terminal: asks for each field in turn on stderr and writes the
    /// document through the export gate on `:done`. Refused off a terminal; `:quit` or the end
    /// of input writes nothing (the draft too, unless `:save` wrote it to `--draft`).
    Build {
        /// Start a new document of this contract.
        #[arg(long, value_name = "KEY", conflicts_with = "file")]
        schema: Option<String>,
        /// Start from an existing document.
        #[arg(long, value_name = "PATH")]
        file: Option<PathBuf>,
        /// Ask the questions (required: there is no unattended build; the typed leaves are that).
        #[arg(long)]
        interactive: bool,
        #[arg(long, value_name = "PATH")]
        output: PathBuf,
        /// Where `:save` writes the draft; with neither --schema nor --file, the draft resumed.
        #[arg(long, value_name = "PATH")]
        draft: Option<PathBuf>,
        #[arg(long = "context", value_name = "NAME=PATH")]
        context: Vec<String>,
        /// Replace an existing --output.
        #[arg(long)]
        force: bool,
    },
    /// Rewrite a document of an older version as the current one, where its owner migrates it
    /// (`mantra.plot-spec/v1alpha1`).
    Migrate {
        #[arg(long, value_name = "PATH")]
        file: PathBuf,
        #[arg(long, value_name = "PATH")]
        output: PathBuf,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        preview: bool,
    },
}

/// The value an operation writes; exactly one.
#[derive(Debug, clap::Args)]
#[group(required = true, multiple = false)]
pub struct ValueArgs {
    #[arg(long, value_name = "TEXT", allow_hyphen_values = true)]
    string: Option<String>,
    /// A JSON number, kept as its text (`7`, `0.5`, `-1e-3`); written as an integer where it has
    /// no fraction or exponent, or where the field is integral and the number whole.
    #[arg(long, value_name = "NUMBER", allow_hyphen_values = true, value_parser = json_number)]
    number: Option<JsonNumber>,
    /// An exact integer (64-bit).
    #[arg(long, value_name = "INTEGER", allow_hyphen_values = true)]
    integer: Option<String>,
    #[arg(long, value_name = "true|false")]
    boolean: Option<bool>,
    #[arg(long)]
    null: bool,
    /// An empty object (with the constants its schema fixes).
    #[arg(long)]
    object: bool,
    /// An empty array.
    #[arg(long)]
    array: bool,
}

/// A number as JSON writes it, kept as its text so nothing is rounded before the draft reads it
/// (a binding's spec lists it as a `number`).
#[derive(Debug, Clone)]
pub struct JsonNumber(pub String);

fn json_number(text: &str) -> std::result::Result<JsonNumber, String> {
    // JSON's own number syntax: no leading zero, sign `+`, bare `.5` or `NaN`.
    if serde_json::from_str::<serde_json::Number>(text).is_err() {
        return Err(format!(
            "{text:?} is not a JSON number (write it as JSON does: `7`, `0.5`, `-1e-3`)"
        ));
    }
    Ok(JsonNumber(text.to_string()))
}

/// How an editing leaf writes the draft.
#[derive(Debug, clap::Args)]
pub struct EditArgs {
    /// Print the report and write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Write nothing; the report's `result_digest` is what a commit would write.
    #[arg(long)]
    preview: bool,
    /// Refuse the edit unless the draft bytes it writes have this digest.
    #[arg(long, value_name = "SHA256")]
    expect_digest: Option<String>,
}

impl DocumentCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Schemas { .. } => "document-schemas",
            Self::Show { .. } => "document-show",
            Self::Check { .. } => "document-check",
            Self::New { .. } => "document-new",
            Self::Open { .. } => "document-open",
            Self::Set { .. } => "document-set",
            Self::Unset { .. } => "document-unset",
            Self::Choose { .. } => "document-choose",
            Self::Insert { .. } => "document-insert",
            Self::Remove { .. } => "document-remove",
            Self::Move { .. } => "document-move",
            Self::Import { .. } => "document-import",
            Self::Apply { .. } => "document-apply",
            Self::Status { .. } => "document-status",
            Self::Export { .. } => "document-export",
            Self::Migrate { .. } => "document-migrate",
            Self::Prompt { .. } => "document-prompt",
            Self::Build { .. } => "document-build",
        }
    }

    /// Whether the invocation's result goes to stdout.
    pub fn result_on_stdout(&self) -> bool {
        match self {
            Self::Schemas { .. } => true,
            Self::Show { output, .. } | Self::Check { output, .. } => output.is_none(),
            _ => true,
        }
    }
}

pub(crate) fn run(ctx: &Ctx, action: DocumentCommand) -> Result<Exit> {
    let catalog = catalog()?;
    match action {
        DocumentCommand::Schemas {
            role,
            consumer,
            format,
        } => schemas(ctx, catalog, role, consumer.as_deref(), format),
        DocumentCommand::Show {
            schema,
            file,
            at,
            depth,
            choose,
            offset,
            limit,
            format,
            output,
        } => {
            let choices = parse_choices(&choose)?;
            let view = match &file {
                None => {
                    let entry = catalog
                        .require(schema.as_deref().unwrap_or_default())
                        .map_err(refusal)?;
                    view::schema_view(
                        entry,
                        &ViewOptions {
                            at: &at,
                            depth: depth.unwrap_or(2),
                            choices: &choices,
                        },
                    )
                    .map_err(|e| refusal(e.diagnostic(mantra_document::Layer::Operation)))?
                }
                Some(path) => {
                    let bytes = read(path)?;
                    let report =
                        check::check_bytes(catalog, &bytes, schema.as_deref(), &Context::default())
                            .map_err(refusal)?;
                    let entry = catalog.require(&report.key).map_err(refusal)?;
                    if entry.role.is_stream() {
                        bail!(
                            "{} is a stream; show one line with --at /LINE after `mantra document check`, or read the lines directly",
                            entry.key
                        );
                    }
                    let (value, _) = lossless::parse(&bytes)
                        .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
                    let sha256 = report.sha256.clone();
                    view::file_view(
                        entry,
                        &value,
                        &ViewOptions {
                            at: &at,
                            depth: depth.unwrap_or(usize::MAX / 2),
                            choices: &choices,
                        },
                        sha256,
                        report,
                    )
                    .map_err(|e| refusal(e.diagnostic(mantra_document::Layer::Operation)))?
                }
            };
            match format {
                Format::Json => write_value(ctx, &view, output.as_deref())?,
                Format::Text => {
                    let lines = view::page(view::render_text(&view), offset, limit);
                    write_text(ctx, &lines.join("\n"), output.as_deref())?;
                }
            }
            Ok(Exit::Success)
        }
        DocumentCommand::Check {
            file,
            schema,
            context,
            format,
            output,
        } => {
            let bytes = read(&file)?;
            let context = parse_context(&context)?;
            let report = check::check_bytes(catalog, &bytes, schema.as_deref(), &context)
                .map_err(refusal)?;
            match format {
                Format::Json => write_value(ctx, &report, output.as_deref())?,
                Format::Text => write_text(ctx, &check_text(&report), output.as_deref())?,
            }
            Ok(if report.passed {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
        DocumentCommand::New {
            schema,
            draft,
            force,
        } => {
            let entry = catalog.require(&schema).map_err(refusal)?;
            refuse_unbuildable(entry)?;
            refuse_existing(&draft, force)?;
            let (document, applied) = Draft::new(&entry.key, &entry.schema_id, entry.graph());
            let report = edit_report(
                entry,
                &draft,
                Vec::new(),
                applied,
                &Value::Null,
                &document,
                true,
            )?;
            write_draft(&draft, &document)?;
            ctx.write_json_value(&report, None)?;
            Ok(Exit::Success)
        }
        DocumentCommand::Open {
            file,
            draft,
            schema,
            force,
        } => {
            let bytes = read(&file)?;
            let report =
                check::check_bytes(catalog, &bytes, schema.as_deref(), &Context::default())
                    .map_err(refusal)?;
            let entry = catalog.require(&report.key).map_err(refusal)?;
            refuse_unbuildable(entry)?;
            if report.legacy {
                bail!(
                    "{} is {} {}, an older version; `mantra document migrate` writes the current one",
                    file.display(),
                    entry.key,
                    report.document_version.as_deref().unwrap_or("?")
                );
            }
            refuse_existing(&draft, force)?;
            let (value, _) = lossless::parse(&bytes)
                .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
            let document = Draft::open(
                &entry.key,
                &entry.schema_id,
                value,
                &file.display().to_string(),
                &report.sha256,
            );
            let edit = edit_report(
                entry,
                &draft,
                Vec::new(),
                Applied::default(),
                &document.instance,
                &document,
                true,
            )?;
            write_draft(&draft, &document)?;
            ctx.write_json_value(&edit, None)?;
            Ok(Exit::Success)
        }
        DocumentCommand::Set {
            draft,
            pointer,
            value,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            Ok(vec![Operation::Set {
                path: pointer.clone(),
                value: literal(&value)?,
            }])
        }),
        DocumentCommand::Unset {
            draft,
            pointer,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            Ok(vec![Operation::Unset {
                path: pointer.clone(),
            }])
        }),
        DocumentCommand::Remove {
            draft,
            pointer,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            Ok(vec![Operation::Remove {
                path: pointer.clone(),
            }])
        }),
        DocumentCommand::Insert {
            draft,
            pointer,
            value,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            Ok(vec![Operation::Insert {
                path: pointer.clone(),
                value: literal(&value)?,
            }])
        }),
        DocumentCommand::Move {
            draft,
            from,
            to,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            Ok(vec![Operation::Move {
                from: from.clone(),
                to: to.clone(),
            }])
        }),
        DocumentCommand::Import {
            draft,
            pointer,
            json,
            edit,
        } => edit_draft(ctx, &draft, &edit, |_| {
            let (value, _) = lossless::parse(&read(&json)?)
                .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
            Ok(vec![Operation::Import {
                path: pointer.clone(),
                json: value,
            }])
        }),
        DocumentCommand::Apply { draft, ops, edit } => edit_draft(ctx, &draft, &edit, |_| {
            let (value, _) = lossless::parse(&read(&ops)?)
                .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
            serde_json::from_value::<Vec<Operation>>(value).with_context(|| {
                format!(
                    "{} is not a list of document operations (a draft's `operations`)",
                    ops.display()
                )
            })
        }),
        DocumentCommand::Choose {
            draft,
            pointer,
            alternative,
            discard,
            edit,
        } => {
            // A choice with `--discard` accepts exactly what the refusal without it names.
            let document = read_draft(&draft)?;
            let entry = catalog.require(&document.key).map_err(refusal)?;
            let mut trial = document.clone();
            trial
                .choose(entry.graph(), &pointer, &alternative, discard)
                .map_err(|d| draft_refusals(&draft, d))?;
            let recorded = trial.operations.last().cloned().expect("applied above");
            edit_draft(ctx, &draft, &edit, |_| Ok(vec![recorded.clone()]))
        }
        DocumentCommand::Status {
            draft,
            context,
            format,
        } => {
            let document = read_draft(&draft)?;
            let entry = catalog.require(&document.key).map_err(refusal)?;
            let context = parse_context(&context)?;
            let found = status::status(entry, &document, &context, &shell_word(&draft));
            match format {
                Format::Json => ctx.write_json_value(&found, None)?,
                Format::Text => ctx.frontend.stdout(&status_text(&found)),
            }
            Ok(if found.complete {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
        DocumentCommand::Export {
            draft,
            output,
            context,
            force,
            preview,
            expect_digest,
        } => {
            let document = read_draft(&draft)?;
            let entry = catalog.require(&document.key).map_err(refusal)?;
            let context = parse_context(&context)?;
            let report = export(
                entry,
                &document,
                &output,
                &context,
                force,
                preview,
                expect_digest.as_deref(),
            )?;
            ctx.write_json_value(&report, None)?;
            Ok(export_exit(ctx, &report))
        }
        DocumentCommand::Prompt {
            draft,
            answer,
            context,
            format,
        } => {
            let mut document = read_draft(&draft)?;
            let entry = catalog.require(&document.key).map_err(refusal)?;
            let context = parse_context(&context)?;
            let reply = answer.map(|text| guided::answer(entry, &mut document, &context, &text));
            if let Some(reply) = &reply {
                if matches!(
                    reply.outcome,
                    guided::Outcome::Applied
                        | guided::Outcome::Skipped
                        | guided::Outcome::Back
                        | guided::Outcome::Closed
                        | guided::Outcome::Included
                        | guided::Outcome::Saved
                ) {
                    write_draft(&draft, &document)?;
                }
            }
            let mut prompt = guided::next(entry, &document, &context);
            prompt.reply = reply.map(|mut reply| {
                reply.message = reply
                    .message
                    .map(|m| m.replace("DRAFT", &shell_word(&draft)));
                if reply.outcome == guided::Outcome::Done {
                    reply.message = Some(format!(
                        "write it with: mantra document export {} --output FILE",
                        shell_word(&draft)
                    ));
                }
                reply
            });
            match format {
                Format::Json => ctx.write_json_value(&prompt, None)?,
                Format::Text => ctx.frontend.stdout(&prompt_text(&prompt)),
            }
            Ok(Exit::Success)
        }
        DocumentCommand::Build {
            schema,
            file,
            interactive,
            output,
            draft,
            context,
            force,
        } => build(
            ctx,
            catalog,
            schema,
            file,
            interactive,
            &output,
            draft,
            &context,
            force,
        ),
        DocumentCommand::Migrate {
            file,
            output,
            force,
            preview,
        } => {
            let bytes = read(&file)?;
            let report =
                check::check_bytes(catalog, &bytes, None, &Context::default()).map_err(refusal)?;
            let entry = catalog.require(&report.key).map_err(refusal)?;
            if !report.legacy {
                bail!(
                    "{} is already {} {}: nothing to migrate",
                    file.display(),
                    entry.key,
                    entry.schema_id
                );
            }
            let Some(migrate) = &entry.owner.migrate else {
                bail!(
                    "{} reads {} only in memory; no owner writes it as the current version",
                    entry.key,
                    report.document_version.as_deref().unwrap_or("?")
                );
            };
            let (value, _) = lossless::parse(&bytes)
                .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
            let migrated = migrate(&value).map_err(anyhow::Error::msg)?;
            let document = Draft::open(&entry.key, &entry.schema_id, migrated, "", "");
            let mut document = document;
            document.source = None;
            let report = export(
                entry,
                &document,
                &output,
                &Context::default(),
                force,
                preview,
                None,
            )?;
            ctx.write_json_value(&report, None)?;
            Ok(export_exit(ctx, &report))
        }
    }
}

/// A guided step for a person.
fn prompt_text(prompt: &guided::Prompt) -> String {
    let mut lines = Vec::new();
    if let Some(reply) = &prompt.reply {
        if let Some(message) = &reply.message {
            lines.push(message.clone());
        }
    }
    match prompt.state {
        guided::PromptState::Ask => {
            if let Some(question) = &prompt.question {
                lines.push(question.text.clone());
            }
        }
        guided::PromptState::Review => {
            lines.push(format!(
                "{}: nothing left to ask, but not complete:",
                prompt.key
            ));
            lines.extend(prompt.problems.iter().map(|p| format!("  {p}")));
            lines.push(
                "  :include POINTER or :edit POINTER to change a field, :back to take back".into(),
            );
        }
        guided::PromptState::Complete => {
            lines.push(format!("{}: complete; :done writes it", prompt.key));
        }
    }
    lines.join("\n")
}

/// Guided entry at a terminal (`build --interactive`), through the frontend's `prompt_line`.
#[allow(clippy::too_many_arguments)]
fn build(
    ctx: &Ctx,
    catalog: &Catalog,
    schema: Option<String>,
    file: Option<PathBuf>,
    interactive: bool,
    output: &Path,
    draft_path: Option<PathBuf>,
    context: &[String],
    force: bool,
) -> Result<Exit> {
    if !interactive {
        bail!(
            "`mantra document build` asks questions: give --interactive. Without a person, build with the typed operations (`mantra document new`, `set`, `choose`, ... then `export`)"
        );
    }
    let context = parse_context(context)?;
    let mut document = match (&schema, &file, &draft_path) {
        (Some(schema), None, _) => {
            let entry = catalog.require(schema).map_err(refusal)?;
            refuse_unbuildable(entry)?;
            Draft::new(&entry.key, &entry.schema_id, entry.graph()).0
        }
        (None, Some(file), _) => {
            let bytes = read(file)?;
            let report = check::check_bytes(catalog, &bytes, None, &Context::default())
                .map_err(refusal)?;
            let entry = catalog.require(&report.key).map_err(refusal)?;
            refuse_unbuildable(entry)?;
            let (value, _) = lossless::parse(&bytes)
                .map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
            Draft::open(
                &entry.key,
                &entry.schema_id,
                value,
                &file.display().to_string(),
                &report.sha256,
            )
        }
        (None, None, Some(path)) => read_draft(path)?,
        _ => bail!("give --schema KEY (a new document), --file PATH (an existing one) or --draft PATH (a draft to resume)"),
    };
    let entry = catalog.require(&document.key).map_err(refusal)?;
    if output.exists() && !force {
        bail!("{} exists; give --force to replace it", output.display());
    }
    loop {
        let prompt = guided::next(entry, &document, &context);
        let Some(line) = ctx
            .frontend
            .prompt_line(&format!("{}\n> ", prompt_text(&prompt)))?
        else {
            ctx.frontend.note("end of input: nothing was written");
            return Ok(Exit::Failure);
        };
        let reply = guided::answer(entry, &mut document, &context, &line);
        match reply.outcome {
            guided::Outcome::Quit => {
                ctx.frontend.note("quit: nothing was written");
                return Ok(Exit::Failure);
            }
            guided::Outcome::Saved => match &draft_path {
                Some(path) => {
                    write_draft(path, &document)?;
                    ctx.frontend.note(&format!(
                        "draft saved to {}; resume with --draft",
                        path.display()
                    ));
                }
                None => ctx
                    .frontend
                    .note("there is nowhere to save: give --draft PATH"),
            },
            guided::Outcome::Done => {
                let report = export(entry, &document, output, &context, force, false, None)?;
                if report.written {
                    if let Some(path) = &draft_path {
                        write_draft(path, &document)?;
                    }
                    ctx.write_json_value(&report, None)?;
                    return Ok(Exit::Success);
                }
                ctx.frontend.note(&check_text(&report.check));
            }
            _ => {
                if let Some(message) = &reply.message {
                    ctx.frontend.note(message);
                }
            }
        }
    }
}

/// A contract the generic builder does not build: by its own command, or not at all.
fn refuse_unbuildable(entry: &mantra_document::catalog::Entry) -> Result<()> {
    match entry.authoring() {
        Authoring::Generic => Ok(()),
        Authoring::Specialized { command } => bail!(
            "{} is built with `{command}`, which knows its grammar; `mantra document show` and `check` read it",
            entry.key
        ),
        Authoring::ReadOnly { reason } => bail!("{} is not built by hand: {reason}", entry.key),
        Authoring::Refused { reason } => bail!("{} cannot be built here: {reason}", entry.key),
    }
}

fn refuse_existing(path: &Path, force: bool) -> Result<()> {
    if path.exists() && !force {
        bail!("{} exists; give --force to replace it", path.display());
    }
    Ok(())
}

fn refusals(diagnostics: Vec<Diagnostic>) -> anyhow::Error {
    anyhow::anyhow!(
        "{}",
        diagnostics
            .iter()
            .map(Diagnostic::line)
            .collect::<Vec<_>>()
            .join("; ")
    )
}

/// Refusals of an edit to the draft at `path`, their repairs naming it.
fn draft_refusals(path: &Path, diagnostics: Vec<Diagnostic>) -> anyhow::Error {
    let name = shell_word(path);
    refusals(
        diagnostics
            .into_iter()
            .map(|mut d| {
                d.repair = d.repair.map(|r| r.replace("DRAFT", &name));
                d
            })
            .collect(),
    )
}

fn read_draft(path: &Path) -> Result<Draft> {
    let bytes = read(path)?;
    let (value, _) =
        lossless::parse(&bytes).map_err(|errors| refusal(errors.into_iter().next().unwrap()))?;
    if value.get("schema_version").and_then(Value::as_str) != Some(DOCUMENT_DRAFT_SCHEMA) {
        bail!(
            "{} is not a draft ({DOCUMENT_DRAFT_SCHEMA}); start one with `mantra document new` or `open`",
            path.display()
        );
    }
    serde_json::from_value(value).with_context(|| format!("read the draft {}", path.display()))
}

fn draft_bytes(document: &Draft) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(document)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn write_draft(path: &Path, document: &Draft) -> Result<()> {
    mantra_api::jobs::write_file_atomically(path, &draft_bytes(document)?)
        .with_context(|| format!("write {}", path.display()))
}

/// How a repair names the draft: its path, quoted for a shell where it needs it.
fn shell_word(path: &Path) -> String {
    let text = path.display().to_string();
    if text
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c))
    {
        text
    } else {
        format!("'{}'", text.replace('\'', "'\\''"))
    }
}

fn edit_report(
    entry: &mantra_document::catalog::Entry,
    path: &Path,
    operations: Vec<Operation>,
    applied: Applied,
    before: &Value,
    after: &Draft,
    written: bool,
) -> Result<EditReport> {
    Ok(EditReport {
        schema_version: DOCUMENT_EDIT_SCHEMA.into(),
        draft: path.display().to_string(),
        key: entry.key.clone(),
        operations,
        applied,
        changes: status::diff(before, &after.instance),
        result_digest: check::sha256_hex(&draft_bytes(after)?),
        written,
        status: status::status(entry, after, &Context::default(), &shell_word(path)),
    })
}

/// Applies the operations `make` gives to the draft at `path`, all or none, and reports.
fn edit_draft(
    ctx: &Ctx,
    path: &Path,
    edit: &EditArgs,
    make: impl FnOnce(&Draft) -> Result<Vec<Operation>>,
) -> Result<Exit> {
    let catalog = catalog()?;
    let mut document = read_draft(path)?;
    let entry = catalog.require(&document.key).map_err(refusal)?;
    let before = document.instance.clone();
    let operations = make(&document)?;
    let mut applied = Applied::default();
    for (index, operation) in operations.iter().enumerate() {
        let done = document
            .apply(entry.graph(), operation.clone())
            .map_err(|d| {
                if operations.len() > 1 {
                    anyhow::anyhow!(
                        "operation {} ({}) refused, nothing written: {}",
                        index + 1,
                        operation.word(),
                        draft_refusals(path, d)
                    )
                } else {
                    draft_refusals(path, d)
                }
            })?;
        applied.filled.extend(done.filled);
        applied.created.extend(done.created);
        applied.discarded.extend(done.discarded);
    }
    let write = !(edit.dry_run || edit.preview);
    let report = edit_report(entry, path, operations, applied, &before, &document, write)?;
    if let Some(expected) = &edit.expect_digest {
        if expected != &report.result_digest {
            bail!(
                "the draft this edit writes has digest {}, not the expected {expected}: the draft or the operation changed since the preview; nothing was written",
                report.result_digest
            );
        }
    }
    if write {
        write_draft(path, &document)?;
    }
    ctx.write_json_value(&report, None)?;
    Ok(Exit::Success)
}

fn literal(value: &ValueArgs) -> Result<Literal> {
    Ok(if let Some(text) = &value.string {
        Literal::String(text.clone())
    } else if let Some(JsonNumber(text)) = &value.number {
        // A number written without a fraction or exponent is written as written: `0`, not
        // `0.0`, and exactly.
        if !text.contains(['.', 'e', 'E']) {
            if let Ok(n) = text.parse::<i64>() {
                return Ok(Literal::Integer(n.into()));
            }
            if let Ok(n) = text.parse::<u64>() {
                return Ok(Literal::Integer(n.into()));
            }
        }
        let x: f64 = text
            .parse()
            .with_context(|| format!("--number {text:?} is not a number"))?;
        if !x.is_finite() {
            bail!("--number {text:?} is not a finite JSON number");
        }
        if let Some(finding) = lossless::number_finding(text, "") {
            if finding.is_error() {
                bail!("--number {text}: {}", finding.message);
            }
        }
        Literal::Number(x)
    } else if let Some(text) = &value.integer {
        let number = if let Ok(n) = text.parse::<i64>() {
            serde_json::Number::from(n)
        } else if let Ok(n) = text.parse::<u64>() {
            serde_json::Number::from(n)
        } else {
            bail!(
                "--integer {text:?} is not an integer within 64 bits (-9223372036854775808 to 18446744073709551615)"
            );
        };
        Literal::Integer(number)
    } else if let Some(flag) = value.boolean {
        Literal::Boolean(flag)
    } else if value.null {
        Literal::Null
    } else if value.object {
        Literal::Object
    } else if value.array {
        Literal::Array
    } else {
        bail!(
            "give the value: --string, --number, --integer, --boolean, --null, --object or --array"
        )
    })
}

/// Writes (or previews) a draft's document at `output` through the export gate.
fn export(
    entry: &mantra_document::catalog::Entry,
    document: &Draft,
    output: &Path,
    context: &Context,
    force: bool,
    preview: bool,
    expect_digest: Option<&str>,
) -> Result<ExportReport> {
    // An unchanged opened document is written as the bytes it was read from, where they are
    // still the bytes it was opened with.
    let source_bytes = document.source.as_ref().and_then(|source| {
        if !document.unchanged() {
            return None;
        }
        let bytes = fs::read(&source.path).ok()?;
        (check::sha256_hex(&bytes) == source.sha256).then_some(bytes)
    });
    let (bytes, kind) = match source_bytes {
        Some(bytes) => (bytes, "source"),
        None => (status::serialize(&document.instance), "serialized"),
    };
    let sha256 = check::sha256_hex(&bytes);
    let report = check::check_value(
        entry,
        &document.instance,
        mantra_document::catalog::IdentifiedBy::Requested,
        sha256.clone(),
        Vec::new(),
        context,
    );
    let replaces = match fs::read(output) {
        Ok(existing) => match lossless::parse(&existing) {
            Ok((value, _)) => status::diff(&value, &document.instance),
            Err(_) => vec![status::Change {
                op: "replace".into(),
                path: String::new(),
                before: None,
                after: None,
            }],
        },
        Err(_) => Vec::new(),
    };
    let mut out = ExportReport {
        schema_version: DOCUMENT_EXPORT_SCHEMA.into(),
        output: output.display().to_string(),
        key: entry.key.clone(),
        schema_id: entry.schema_id.clone(),
        sha256,
        bytes: kind.into(),
        replaces,
        written: false,
        check: report,
    };
    if !out.check.gate() {
        // Refused: the report says which layer.
        return Ok(out);
    }
    if let Some(expected) = expect_digest {
        if expected != out.sha256 {
            bail!(
                "the export's bytes have digest {}, not the expected {expected}; nothing was written",
                out.sha256
            );
        }
    }
    if preview {
        return Ok(out);
    }
    if output.exists() && !force {
        bail!(
            "{} exists; give --force to replace it (--preview shows what changes)",
            output.display()
        );
    }
    mantra_api::jobs::write_file_atomically(output, &bytes)
        .with_context(|| format!("write {}", output.display()))?;
    out.written = true;
    Ok(out)
}

/// A refused export says so on stderr too, with its first problem; the report on stdout has all.
fn export_exit(ctx: &Ctx, report: &ExportReport) -> Exit {
    if report.check.gate() {
        return Exit::Success;
    }
    let errors = report.check.errors();
    let first = errors.first().map(|d| {
        let at = if d.instance_pointer.is_empty() {
            "(document)"
        } else {
            &d.instance_pointer
        };
        format!("; first: {} at {at}: {}", d.code, d.message)
    });
    ctx.frontend.note(&format!(
        "not written: {} did not pass its check ({} problem(s){})",
        report.output,
        errors.len(),
        first.unwrap_or_default()
    ));
    Exit::Failure
}

/// A status for a person.
fn status_text(found: &status::Status) -> String {
    let mut lines = vec![format!(
        "{} ({}): {}",
        found.key,
        found.schema_id,
        if found.complete {
            "complete"
        } else {
            "incomplete"
        }
    )];
    for unresolved in &found.unresolved {
        lines.push(format!(
            "  choose at {}: one of {}",
            unresolved.pointer,
            unresolved.candidates.join(", ")
        ));
    }
    for missing in &found.missing {
        let mut line = format!("  missing {} ({})", missing.pointer, missing.kind);
        if !missing.alternatives.is_empty() {
            line.push_str(&format!(": one of {}", missing.alternatives.join(", ")));
        } else if !missing.allowed.is_empty() {
            line.push_str(&format!(": one of {}", missing.allowed.join(", ")));
        }
        lines.push(line);
    }
    lines.push(check_text(&found.check));
    lines.push("next:".into());
    lines.extend(found.next.iter().map(|n| format!("  {n}")));
    lines.join("\n")
}

fn schemas(
    ctx: &Ctx,
    catalog: &Catalog,
    role: Option<RoleFilter>,
    consumer: Option<&str>,
    format: Format,
) -> Result<Exit> {
    let (command, argument) = match consumer {
        Some(text) => match text.split_once(':') {
            Some((command, argument)) => (Some(command.to_string()), Some(argument.to_string())),
            None => (Some(text.to_string()), None),
        },
        None => (None, None),
    };
    if let Some(command) = &command {
        // A consumer read by every command (`*`) would match any word: the word must name a
        // `mantra` command first.
        use clap::CommandFactory;
        let mut found = crate::Cli::command();
        for word in command.split_whitespace() {
            match found.find_subcommand(word) {
                Some(sub) => found = sub.clone(),
                None => bail!("`{command}` is not a mantra command"),
            }
        }
    }
    let listing = catalog.listing(|entry| {
        let role_ok = match role {
            None => true,
            Some(RoleFilter::Input) => entry.role == Role::Input,
            Some(RoleFilter::Output) => entry.role == Role::Output,
            Some(RoleFilter::Both) => entry.role == Role::Both,
            Some(RoleFilter::Record) => entry.role == Role::Record,
            Some(RoleFilter::Stream) => entry.role.is_stream(),
            Some(RoleFilter::Legacy) => entry.role == Role::Legacy,
            Some(RoleFilter::Authorable) => !matches!(
                entry.authoring(),
                mantra_document::catalog::Authoring::ReadOnly { .. }
            ),
        };
        let consumer_ok = match (&command, &argument) {
            (None, _) => true,
            (Some(command), None) => entry.consumers.iter().any(|c| c.reads_command(command)),
            (Some(command), Some(argument)) => {
                entry.consumers.iter().any(|c| c.matches(command, argument))
            }
        };
        role_ok && consumer_ok
    });
    if let (Some(command), true) = (&command, listing.entries.is_empty()) {
        bail!(
            "no registered contract is read by `{command}{}`",
            argument
                .as_deref()
                .map(|a| format!(":{a}"))
                .unwrap_or_default()
        );
    }
    match format {
        Format::Json => write_value(ctx, &listing, None)?,
        Format::Text => {
            let mut lines = Vec::new();
            for entry in &listing.entries {
                let how = match &entry.authoring {
                    mantra_document::catalog::Authoring::Generic => "build".to_string(),
                    mantra_document::catalog::Authoring::Specialized { command } => {
                        format!("build with {command}")
                    }
                    mantra_document::catalog::Authoring::ReadOnly { .. } => "read-only".into(),
                    mantra_document::catalog::Authoring::Refused { .. } => {
                        "not buildable (see show)".into()
                    }
                };
                let readers: Vec<String> = entry
                    .consumers
                    .iter()
                    .map(|c| match c.command.as_str() {
                        "*" => format!("every {}", c.flag()),
                        command => format!("{command} {}", c.flag()),
                    })
                    .collect();
                lines.push(format!(
                    "{:<44} {:<13} {:<22} {}{}",
                    entry.key,
                    entry.role.word(),
                    how,
                    entry.schema_id,
                    if readers.is_empty() {
                        String::new()
                    } else {
                        format!("  <- {}", readers.join(", "))
                    }
                ));
            }
            for (version, keys) in &listing.shared_versions {
                lines.push(format!(
                    "shared version {version}: {} (name one with --schema)",
                    keys.join(", ")
                ));
            }
            write_text(ctx, &lines.join("\n"), None)?;
        }
    }
    Ok(Exit::Success)
}

/// A check report for a person.
pub(crate) fn check_text(report: &CheckReport) -> String {
    let mut lines = vec![format!(
        "{} ({}){}: {}",
        report.key,
        report.schema_id,
        if report.legacy {
            ", legacy version"
        } else {
            ""
        },
        if report.passed {
            "passed"
        } else {
            "not passed"
        }
    )];
    for layer in &report.layers {
        let name = serde_json::to_value(layer.layer)
            .ok()
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default();
        let state = serde_json::to_value(layer.state)
            .ok()
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default();
        match &layer.reason {
            Some(reason) => lines.push(format!("  {name}: {state} ({reason})")),
            None => lines.push(format!("  {name}: {state}")),
        }
        for diagnostic in &layer.diagnostics {
            lines.push(format!("    - {}", diagnostic.line()));
        }
    }
    for notice in &report.notices {
        lines.push(format!("  notice: {}", notice.line()));
    }
    lines.join("\n")
}

pub(crate) fn refusal(diagnostic: Diagnostic) -> anyhow::Error {
    anyhow::anyhow!("{}", diagnostic.line())
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {}", path.display()))
}

pub(crate) fn parse_choices(choose: &[String]) -> Result<BTreeMap<String, String>> {
    choose
        .iter()
        .map(|text| {
            let (pointer, label) = text
                .rsplit_once('=')
                .with_context(|| format!("--choose {text:?} is not POINTER=ALTERNATIVE"))?;
            mantra_document::pointer::parse(pointer)?;
            Ok((pointer.to_string(), label.to_string()))
        })
        .collect()
}

pub(crate) fn parse_context(context: &[String]) -> Result<Context> {
    let mut supplied = BTreeMap::new();
    for text in context {
        let (name, path) = text
            .split_once('=')
            .with_context(|| format!("--context {text:?} is not NAME=PATH"))?;
        if supplied
            .insert(name.to_string(), PathBuf::from(path))
            .is_some()
        {
            bail!("--context {name} is given twice");
        }
    }
    Ok(Context { supplied })
}

fn write_value<T: Serialize>(ctx: &Ctx, value: &T, output: Option<&Path>) -> Result<()> {
    ctx.write_json_value(value, output)
}

fn write_text(ctx: &Ctx, text: &str, output: Option<&Path>) -> Result<()> {
    match output {
        Some(path) => {
            let mut bytes = text.as_bytes().to_vec();
            bytes.push(b'\n');
            mantra_api::jobs::write_file_atomically(path, &bytes)
                .with_context(|| format!("write {}", path.display()))
        }
        None => {
            ctx.frontend.stdout(text);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::document_adapters::{CONSUMERS, NOT_A_DOCUMENT};
    use crate::document_catalog::catalog;
    use serde_json::Value;

    fn path_arguments() -> Vec<(String, String, Value)> {
        let spec = crate::command_spec();
        let mut out = Vec::new();
        for command in spec["commands"].as_array().unwrap() {
            let name = command["name"].as_str().unwrap().to_string();
            for argument in command["arguments"].as_array().unwrap() {
                if argument["value_type"] == "path" {
                    out.push((
                        name.clone(),
                        argument["id"].as_str().unwrap().to_string(),
                        argument.clone(),
                    ));
                }
            }
        }
        out
    }

    /// Every path argument names the contracts it reads or what else it is, never both: a new
    /// argument that reads a registered document without saying so fails here.
    #[test]
    fn every_path_argument_is_a_consumer_or_named_otherwise() {
        let mut unclassified = Vec::new();
        for (command, id, argument) in path_arguments() {
            let documents = argument.get("documents").is_some();
            let other = argument.get("not_a_document").is_some();
            if documents == other {
                unclassified.push(format!("{command} --{id}"));
            }
        }
        assert!(
            unclassified.is_empty(),
            "path arguments with no document association: {unclassified:?}"
        );
    }

    /// An argument that takes a document as text, or as `@FILE`, names its contract too, and a
    /// `*` row of path arguments never reaches a text argument of the same id (issue #468).
    #[test]
    fn a_text_argument_names_a_contract_only_under_its_own_command() {
        let spec = crate::command_spec();
        let mut found = Vec::new();
        for command in spec["commands"].as_array().unwrap() {
            for argument in command["arguments"].as_array().unwrap() {
                if argument["value_type"] == "path" {
                    continue;
                }
                assert!(argument.get("not_a_document").is_none(), "{argument}");
                if let Some(documents) = argument.get("documents") {
                    assert_eq!(documents, &serde_json::json!(["transform-operations"]));
                    found.push(format!(
                        "{} {}",
                        command["name"].as_str().unwrap(),
                        argument["id"].as_str().unwrap()
                    ));
                }
            }
        }
        found.sort();
        assert_eq!(
            found,
            ["model apply operations", "project transform operations"]
        );
    }

    /// Every association names a registered key and an argument the spec has, and every
    /// `NOT_A_DOCUMENT` row is used: neither table holds a stale row.
    #[test]
    fn association_tables_hold_no_stale_row() {
        let catalog = catalog().unwrap();
        let arguments = path_arguments();
        let spec = crate::command_spec();
        let takes_text = |command: &str, id: &str, key: &str| {
            spec["commands"].as_array().unwrap().iter().any(|c| {
                c["name"] == command
                    && c["arguments"].as_array().unwrap().iter().any(|a| {
                        a["id"] == id
                            && a["documents"]
                                .as_array()
                                .is_some_and(|d| d.iter().any(|k| k == key))
                    })
            })
        };
        for (key, consumers) in CONSUMERS {
            assert!(catalog.get(key).is_some(), "unregistered key {key}");
            for (command, argument) in *consumers {
                assert!(
                    arguments
                        .iter()
                        .any(|(c, a, _)| a == argument && (*command == "*" || c == command))
                        || takes_text(command, argument, key),
                    "{key}: no argument {command} --{argument}"
                );
            }
        }
        for (command, argument, _) in NOT_A_DOCUMENT {
            assert!(
                arguments.iter().any(|(c, a, v)| a == argument
                    && (*command == "*" || c == command)
                    && v.get("not_a_document").is_some()),
                "NOT_A_DOCUMENT row {command} --{argument} classifies no argument"
            );
        }
    }

    /// A hint names a field its contract declares.
    #[test]
    fn no_hint_is_dangling() {
        for entry in catalog().unwrap().entries() {
            let dangling = entry.hints.dangling(entry.graph());
            assert!(dangling.is_empty(), "{}: {dangling:?}", entry.key);
        }
    }

    /// `vpc --request` reads all six VPC families; `document schemas --consumer vpc:request`
    /// finds the same entries.
    #[test]
    fn vpc_request_lists_every_family() {
        let (_, _, argument) = path_arguments()
            .into_iter()
            .find(|(c, a, _)| c == "vpc" && a == "request")
            .unwrap();
        let keys: Vec<&str> = argument["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k.as_str().unwrap())
            .collect();
        assert_eq!(
            keys.len(),
            6,
            "expected the six VPC request families, found {keys:?}"
        );
        for key in [
            "vpc-request",
            "categorical-vpc-request",
            "survival-vpc-request",
            "event-process-vpc-request",
            "derived-metric-vpc-request",
            "state-occupancy-vpc-request",
        ] {
            assert!(keys.contains(&key));
        }
    }

    /// The contracts the issue's workflows author (#384): every field they reach is described,
    /// by the owning type's doc comments. The coverage matrix reports every other contract's
    /// share.
    pub(crate) const DESCRIBED: [&str; 11] = [
        "data-binding",
        "vpc-request",
        "categorical-vpc-request",
        "survival-vpc-request",
        "event-process-vpc-request",
        "derived-metric-vpc-request",
        "state-occupancy-vpc-request",
        "plot-spec",
        "plot-theme",
        "plotset",
        "mie-bioequivalence-request",
    ];

    #[test]
    fn workflow_contracts_describe_every_field() {
        let catalog = catalog().unwrap();
        let mut missing = Vec::new();
        for key in DESCRIBED {
            let entry = catalog.get(key).unwrap();
            for (pointer, described) in entry.graph().described_properties() {
                if !described {
                    missing.push(format!("{key} {pointer}"));
                }
            }
        }
        assert!(
            missing.is_empty(),
            "{} undescribed fields:\n{}",
            missing.len(),
            missing.join("\n")
        );
    }
}

/// `mantra document build` driven in process by a frontend that answers from a script, as a person
/// at a terminal would (issue #384's guided loop, under #376's coverage).
#[cfg(test)]
mod guided_build {
    use crate::{bundle, run_args, Exit, Frontend};
    use serde_json::Value;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::fs;
    use std::path::{Path, PathBuf};

    /// The answers in order, then end of input; what the command prints and notes is kept.
    struct Scripted {
        answers: RefCell<VecDeque<String>>,
        prompts: RefCell<Vec<String>>,
        stdout: RefCell<Vec<String>>,
        notes: RefCell<Vec<String>>,
    }

    impl Scripted {
        fn new(answers: &[&str]) -> Self {
            Self {
                answers: RefCell::new(answers.iter().map(|a| a.to_string()).collect()),
                prompts: RefCell::new(Vec::new()),
                stdout: RefCell::new(Vec::new()),
                notes: RefCell::new(Vec::new()),
            }
        }

        fn noted(&self, text: &str) -> bool {
            self.notes.borrow().iter().any(|note| note.contains(text))
        }
    }

    impl Frontend for Scripted {
        fn stdout(&self, text: &str) {
            self.stdout.borrow_mut().push(text.to_string());
        }

        fn warning(&self, message: &str) {
            self.notes.borrow_mut().push(message.to_string());
        }

        fn note(&self, text: &str) {
            self.notes.borrow_mut().push(text.to_string());
        }

        fn environment(&self) -> bundle::BundleEnvironment {
            bundle::BundleEnvironment::capture(vec!["in-process".into()])
        }

        fn prompt_line(&self, prompt: &str) -> anyhow::Result<Option<String>> {
            self.prompts.borrow_mut().push(prompt.to_string());
            Ok(self.answers.borrow_mut().pop_front())
        }
    }

    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mantra-guided-build-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn s(path: &Path) -> &str {
        path.to_str().unwrap()
    }

    fn build(frontend: &Scripted, extra: &[&str]) -> Exit {
        let mut args = vec!["mantra", "document", "build", "--interactive"];
        args.extend_from_slice(extra);
        run_args(args, frontend).unwrap()
    }

    /// The committed binless request's answers, in the order its prompts ask them (as
    /// `guided_entry_reproduces_a_committed_request_from_plain_answers` gives them one at a time).
    const VPC_ANSWERS: [&str; 17] = [
        "1",
        "binless",
        "kernel_quantile",
        "silverman",
        "49",
        "0.05",
        "0.5",
        "0.95",
        ":done",
        "type7",
        "0.9",
        "none",
        "5",
        "dosing and sampling as recorded; no dropout; no adaptive dosing",
        "keep_in_denominator",
        ":include /simulated_lloq",
        "0.05",
    ];

    #[test]
    fn a_session_that_ends_or_quits_writes_nothing() {
        let dir = scratch("ends");
        let out = dir.join("theme.json");
        // End of input at the first question.
        let frontend = Scripted::new(&[]);
        assert_eq!(
            build(&frontend, &["--schema", "plot-theme", "--output", s(&out)]),
            Exit::Failure
        );
        assert!(frontend.noted("end of input: nothing was written"));
        assert!(frontend.prompts.borrow()[0].ends_with("\n> "));
        // A refused answer is noted and asked again; then :quit.
        let frontend = Scripted::new(&[":frobnicate", ":quit"]);
        assert_eq!(
            build(&frontend, &["--schema", "plot-theme", "--output", s(&out)]),
            Exit::Failure
        );
        assert!(frontend.noted("quit: nothing was written"));
        assert_eq!(frontend.prompts.borrow().len(), 2);
        assert!(!out.exists());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    }

    #[test]
    fn a_save_writes_the_draft_only_where_one_was_given() {
        let dir = scratch("save");
        let out = dir.join("request.json");
        let frontend = Scripted::new(&["1", ":save", ":quit"]);
        assert_eq!(
            build(&frontend, &["--schema", "vpc-request", "--output", s(&out)]),
            Exit::Failure
        );
        assert!(frontend.noted("there is nowhere to save: give --draft PATH"));

        let draft = dir.join("request.draft.json");
        let frontend = Scripted::new(&["1", ":save", ":quit"]);
        let args = [
            "--schema",
            "vpc-request",
            "--output",
            s(&out),
            "--draft",
            s(&draft),
        ];
        assert_eq!(build(&frontend, &args), Exit::Failure);
        assert!(frontend.noted("draft saved to"));
        let saved: Value = serde_json::from_slice(&fs::read(&draft).unwrap()).unwrap();
        assert_eq!(saved["key"], "vpc-request");
        assert!(!out.exists());

        // Resumed from the draft, the remaining answers complete it and :done writes it.
        let frontend = Scripted::new(
            &VPC_ANSWERS[1..]
                .iter()
                .copied()
                .chain([":done"])
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            build(&frontend, &["--draft", s(&draft), "--output", s(&out)]),
            Exit::Success
        );
        let report: Value = serde_json::from_str(&frontend.stdout.borrow()[0]).unwrap();
        assert_eq!(report["written"], true);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let expected: Value = serde_json::from_slice(
            &fs::read(root.join("validation/vpc/fixtures/requests/binless_kernel.json")).unwrap(),
        )
        .unwrap();
        let written: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        assert_eq!(written, expected);

        // The output now exists: refused without --force, before any question.
        let frontend = Scripted::new(&[]);
        let error = run_args(
            [
                "mantra",
                "document",
                "build",
                "--interactive",
                "--draft",
                s(&draft),
                "--output",
                s(&out),
            ],
            &frontend,
        )
        .unwrap_err();
        assert!(error.to_string().contains("give --force"), "{error}");
        assert!(frontend.prompts.borrow().is_empty());
    }

    #[test]
    fn done_on_an_incomplete_document_shows_its_check_and_asks_again() {
        let dir = scratch("incomplete");
        let out = dir.join("request.json");
        let frontend = Scripted::new(&[":done", ":quit"]);
        assert_eq!(
            build(&frontend, &["--schema", "vpc-request", "--output", s(&out)]),
            Exit::Failure
        );
        assert!(!out.exists());
        assert!(
            frontend.notes.borrow().len() >= 2,
            "{:?}",
            frontend.notes.borrow()
        );
    }

    #[test]
    fn an_existing_document_is_opened_and_rewritten_with_force() {
        let dir = scratch("file");
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let source = root.join("validation/vpc/fixtures/requests/binless_kernel.json");
        let out = dir.join("request.json");
        fs::write(&out, b"{}").unwrap();
        let frontend = Scripted::new(&[":done"]);
        let args = ["--file", s(&source), "--output", s(&out), "--force"];
        assert_eq!(build(&frontend, &args), Exit::Success);
        let written: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        let expected: Value = serde_json::from_slice(&fs::read(&source).unwrap()).unwrap();
        assert_eq!(written, expected);

        // Neither a schema, a file nor a draft.
        let frontend = Scripted::new(&[]);
        let error = run_args(
            [
                "mantra",
                "document",
                "build",
                "--interactive",
                "--output",
                s(&out),
            ],
            &frontend,
        )
        .unwrap_err();
        assert!(error.to_string().contains("give --schema KEY"), "{error}");
    }
}
