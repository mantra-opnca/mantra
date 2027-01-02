//! Credit for the methods MANTRA implements (issue #427): the bibliography
//! (`docs/references/bibliography.json`, `mantra.bibliography/v1alpha1`) and the map from each
//! method to the commands, flags and request fields that run it and to the works it is credited
//! to (`docs/references/methods.json`, `mantra.method-attribution/v1alpha1`).
//!
//! A credit is shown (in `--help`, `mantra references`, the command catalog and R help) only when
//! its claim was checked in a text that was read, and its reference's metadata against its
//! record: `status: verified` on both. Every other credit is held `pending` with what it waits for,
//! and appears only in `docs/references/README.md`'s pending list. Each credit names its role
//! (the method's origin, the variant MANTRA follows, its introduction to pharmacometrics, a tutorial
//! or a software precedent) and each method states how MANTRA's version departs from the cited
//! one, so no credit claims an equivalence the code does not have.
//!
//! The binary and `run_args` parse through [`cli_command`], which adds each command's credit to
//! its help: a one-line pointer under `-h` and the credit block under `--help`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The bibliography's schema.
pub const BIBLIOGRAPHY_SCHEMA: &str = "mantra.bibliography/v1alpha1";
/// The method map's schema.
pub const METHOD_ATTRIBUTION_SCHEMA: &str = "mantra.method-attribution/v1alpha1";
/// The schema of `mantra references --format json`.
pub const REFERENCES_SCHEMA: &str = "mantra.references/v1alpha1";

const BIBLIOGRAPHY_TEXT: &str = include_str!("../../../docs/references/bibliography.json");
const METHODS_TEXT: &str = include_str!("../../../docs/references/methods.json");

/// The bibliography: every work a method is credited to, verified or pending.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra bibliography")]
pub struct Bibliography {
    /// Always `mantra.bibliography/v1alpha1`.
    pub schema_version: String,
    /// The works, by key.
    pub entries: Vec<Reference>,
}

/// One work.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    /// The first author's family name in ASCII lower case and the year, with a letter on a clash
    /// (`delyon1999`).
    pub key: String,
    /// What kind of work it is.
    #[serde(rename = "type")]
    pub kind: ReferenceKind,
    /// The authors in order; an organization is one author with only a family name.
    pub authors: Vec<Author>,
    /// The title as its record gives it.
    pub title: String,
    /// The journal, proceedings, book or series it appears in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
    /// The year of publication; absent for software documentation with no dated release.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<u32>,
    /// The volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume: Option<String>,
    /// The issue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issue: Option<String>,
    /// The page range or article number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pages: Option<String>,
    /// The publisher (books, reports, software).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub publisher: Option<String>,
    /// The DOI, without a resolver prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doi: Option<String>,
    /// The ISBN of a book.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isbn: Option<String>,
    /// A stable URL where there is no DOI (a PAGE abstract, software documentation, a preprint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// How the metadata and the text were checked.
    pub verification: Verification,
}

/// The kinds of work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    /// A journal article.
    Article,
    /// A book.
    Book,
    /// A chapter of an edited book.
    Chapter,
    /// A paper in conference proceedings.
    Proceedings,
    /// A conference abstract (a PAGE abstract).
    Abstract,
    /// A technical report or working paper.
    Report,
    /// A preprint not otherwise published.
    Preprint,
    /// A thesis.
    Thesis,
    /// Software or its documentation.
    Software,
}

/// One author.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Author {
    /// The family name, or an organization's name.
    pub family: String,
    /// The given names or initials, as the record gives them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub given: Option<String>,
}

/// Verified or pending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Checked against what was read.
    Verified,
    /// Not yet checked; never shown in help.
    Pending,
}

/// How a work was checked.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Verification {
    /// `verified` when the metadata matches its record and some text of the work was read.
    pub status: Status,
    /// Where the metadata came from: `crossref`, `publisher`, `catalogue`, `arxiv` or `software`.
    pub metadata_source: String,
    /// The date of the check (`YYYY-MM-DD`).
    pub checked_on: String,
    /// The text that was read: its kind (`open_access_article`, `preprint`, `abstract`,
    /// `book_pages`, `documentation`, `owner_supplied_pdf`) and where.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_read: Option<TextRead>,
    /// Why a pending work is pending, and what would settle it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_reason: Option<String>,
}

/// A text that was read.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TextRead {
    /// What kind of text.
    pub kind: String,
    /// Where it was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// The map from methods to the surfaces that run them and the works they are credited to.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra method attribution")]
pub struct MethodAttribution {
    /// Always `mantra.method-attribution/v1alpha1`.
    pub schema_version: String,
    /// The flags whose values select a method: every value of each, on every command that takes
    /// it, is a method's surface or an exclusion (a test holds this against the parser).
    pub selectors: Vec<Selector>,
    /// The methods.
    pub methods: Vec<Method>,
    /// Commands, and selector values, that run no credited method, with the reason.
    pub exclusions: Vec<Exclusion>,
}

/// A method-selecting flag.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Selector {
    /// The flag, with its dashes (`--optimizer`).
    pub flag: String,
}

/// One method.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Method {
    /// MANTRA's selector for it, as the CLI spells it (`saem`, `vpc`), or its own key.
    pub method: String,
    /// The objective, estimator or report name MANTRA gives it (`StochasticApproximationEm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// A short plain title (`Stochastic approximation EM`).
    pub title: String,
    /// Where it is run.
    pub surfaces: Vec<Surface>,
    /// The MANTRA document that describes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
    /// What MANTRA implements and how it departs from the cited works.
    pub variant: String,
    /// The works it is credited to; empty for a construction of MANTRA's own.
    pub credits: Vec<Credit>,
    /// Why a method with no credit has none, where it is not MANTRA's own construction (a
    /// classical method whose source was not read).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credit_note: Option<String>,
}

/// One place a method is run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    /// The command as the command catalog names it (`fit`, `postre lasso`), `*` for every
    /// command that takes `flag`, or `mantra` for a global flag, credited in `mantra --help`.
    pub command: String,
    /// The flag that selects it (`--optimizer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    /// A request document's field that selects it (`stages[].optimizer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_field: Option<String>,
    /// The value of the flag or field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

/// One credit.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Credit {
    /// The bibliography key.
    pub key: String,
    /// What the work is credited for.
    pub role: Role,
    /// The claim, as the text read supports it.
    pub claim: String,
    /// Where in the work (section, page, equation, algorithm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<String>,
    /// A short passage of the work that supports the claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,
    /// `verified` only when the claim was checked in the text.
    pub status: Status,
    /// Why a pending credit is pending.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_reason: Option<String>,
}

/// What a work is credited for.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// It originated the general method.
    Origin,
    /// It gives the formulation MANTRA follows.
    VariantImplemented,
    /// It introduced or adapted the method to pharmacometrics.
    PharmacometricIntroduction,
    /// A tutorial or recommendation for its use.
    Advocacy,
    /// A tool's documented procedure that MANTRA mirrors.
    SoftwarePrecedent,
}

impl Role {
    fn label(self) -> &'static str {
        match self {
            Role::Origin => "origin",
            Role::VariantImplemented => "variant implemented",
            Role::PharmacometricIntroduction => "pharmacometric introduction",
            Role::Advocacy => "tutorial or recommendation",
            Role::SoftwarePrecedent => "software precedent",
        }
    }
}

/// A command, or a selector value, that runs no credited method.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Exclusion {
    /// The command as the catalog names it, or `*` with `flag`.
    pub command: String,
    /// The selector flag, when a value is excluded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
    /// The excluded value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Why nothing is credited there.
    pub reason: String,
}

/// The bibliography, parsed once.
pub fn bibliography() -> &'static Bibliography {
    static PARSED: OnceLock<Bibliography> = OnceLock::new();
    PARSED.get_or_init(|| {
        serde_json::from_str(BIBLIOGRAPHY_TEXT)
            .expect("docs/references/bibliography.json parses (held by the attribution tests)")
    })
}

/// The method map, parsed once.
pub fn methods() -> &'static MethodAttribution {
    static PARSED: OnceLock<MethodAttribution> = OnceLock::new();
    PARSED.get_or_init(|| {
        serde_json::from_str(METHODS_TEXT)
            .expect("docs/references/methods.json parses (held by the attribution tests)")
    })
}

fn reference(key: &str) -> Option<&'static Reference> {
    bibliography().entries.iter().find(|entry| entry.key == key)
}

/// A credit that may be shown: the claim checked and the work's metadata checked.
fn shown(credit: &Credit) -> Option<&'static Reference> {
    let reference = reference(&credit.key)?;
    (credit.status == Status::Verified && reference.verification.status == Status::Verified)
        .then_some(reference)
}

fn shown_credits(method: &Method) -> Vec<(&Credit, &'static Reference)> {
    method
        .credits
        .iter()
        .filter_map(|credit| shown(credit).map(|reference| (credit, reference)))
        .collect()
}

/// `Delyon, Lavielle and Moulines (1999)`, `Hansen et al. (2003)`.
pub fn short_citation(reference: &Reference) -> String {
    let names: Vec<&str> = reference
        .authors
        .iter()
        .map(|a| a.family.as_str())
        .collect();
    let authors = match names.as_slice() {
        [] => "Anonymous".to_string(),
        [one] => one.to_string(),
        [one, two] => format!("{one} and {two}"),
        [one, two, three] => format!("{one}, {two} and {three}"),
        [one, ..] => format!("{one} et al."),
    };
    format!("{authors} ({})", year(reference))
}

fn year(reference: &Reference) -> String {
    reference
        .year
        .map_or_else(|| "n.d.".to_string(), |year| year.to_string())
}

/// One full citation line: authors, year, title, where, DOI or URL.
pub fn full_citation(reference: &Reference) -> String {
    let authors = reference
        .authors
        .iter()
        .map(|a| match &a.given {
            Some(given) => format!("{}, {}", a.family, given),
            None => a.family.clone(),
        })
        .collect::<Vec<_>>()
        .join("; ");
    let title = reference.title.trim_end_matches('.');
    let stop = if title.ends_with(['?', '!']) { "" } else { "." };
    let mut line = format!("{authors} ({}). {title}{stop}", year(reference));
    if let Some(container) = &reference.container {
        let _ = write!(line, " {container}");
        if let Some(volume) = &reference.volume {
            let _ = write!(line, " {volume}");
            if let Some(issue) = &reference.issue {
                let _ = write!(line, "({issue})");
            }
        }
        if let Some(pages) = &reference.pages {
            let _ = write!(line, ":{pages}");
        }
        line.push('.');
    }
    // A journal's publisher adds nothing to its citation; a book's or a report's is part of it.
    if let Some(publisher) = reference.publisher.as_ref().filter(|_| {
        !matches!(
            reference.kind,
            ReferenceKind::Article | ReferenceKind::Abstract | ReferenceKind::Preprint
        )
    }) {
        let _ = write!(line, " {publisher}.");
    }
    if let Some(isbn) = &reference.isbn {
        let _ = write!(line, " ISBN {isbn}.");
    }
    if let Some(doi) = &reference.doi {
        let _ = write!(line, " https://doi.org/{doi}");
    } else if let Some(url) = &reference.url {
        let _ = write!(line, " {url}");
    }
    line
}

fn wrap(text: &str, indent: &str, width: usize) -> String {
    hang(text, indent, indent, width)
}

/// Wraps `text` with `first` before its first line and `rest` before every later one.
fn hang(text: &str, first: &str, rest: &str, width: usize) -> String {
    let mut out = String::new();
    let mut line = String::new();
    let mut indent = first;
    for word in text.split_whitespace() {
        if !line.is_empty() && indent.len() + line.len() + 1 + word.len() > width {
            let _ = writeln!(out, "{indent}{line}");
            line.clear();
            indent = rest;
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        let _ = writeln!(out, "{indent}{line}");
    }
    out
}

/// Whether `surface` is on `command`, given the flags `command` takes.
fn surface_on(surface: &Surface, command: &str, flags: &BTreeSet<String>) -> bool {
    if surface.command == "*" {
        surface
            .flag
            .as_ref()
            .is_some_and(|flag| flags.contains(flag))
    } else {
        surface.command == command
    }
}

fn selection(surface: &Surface) -> Option<String> {
    match (&surface.flag, &surface.request_field, &surface.value) {
        (Some(flag), _, Some(value)) => Some(format!("{flag} {value}")),
        (Some(flag), _, None) => Some(flag.clone()),
        // A positional (`KIND`) names its value alone.
        (None, Some(field), Some(value)) if field.chars().all(|c| c.is_ascii_uppercase()) => {
            Some(value.clone())
        }
        (None, Some(field), Some(value)) => Some(format!("request {field}: {value}")),
        (None, Some(field), None) => Some(format!("request {field}")),
        (None, None, _) => None,
    }
}

/// The methods credited on `command` (with the flags it takes), each with how it is selected
/// there, in the map's order.
fn credited_on(command: &str, flags: &BTreeSet<String>) -> Vec<(&'static Method, Vec<String>)> {
    methods()
        .methods
        .iter()
        .filter(|method| !shown_credits(method).is_empty())
        .filter_map(|method| {
            let on: Vec<&Surface> = method
                .surfaces
                .iter()
                .filter(|surface| surface_on(surface, command, flags))
                .collect();
            (!on.is_empty()).then(|| (method, on.iter().filter_map(|s| selection(s)).collect()))
        })
        .collect()
}

/// The `--help` credit block of one command, or `None` where it credits nothing.
fn long_help(command: &str, flags: &BTreeSet<String>) -> Option<String> {
    let credited = credited_on(command, flags);
    if credited.is_empty() {
        return None;
    }
    let mut text = String::from(
        "Credit (each claim checked in the work cited; `mantra references METHOD` gives full \
         citations):\n",
    );
    for (method, selected) in credited {
        let mut head = format!("{}: {}", method.method, method.title);
        if !selected.is_empty() {
            let _ = write!(head, " ({})", selected.join("; "));
        }
        text.push_str(&wrap(&head, "  ", 100));
        for (credit, reference) in shown_credits(method) {
            text.push_str(&wrap(
                &format!(
                    "{} [{}], {}",
                    short_citation(reference),
                    reference.key,
                    credit.role.label()
                ),
                "    ",
                100,
            ));
        }
        text.push_str(&wrap(
            &format!("In MANTRA: {}", first_sentence(&method.variant)),
            "    ",
            100,
        ));
    }
    Some(text)
}

/// The first sentence of a variant note, for help; `mantra references` gives the rest.
fn first_sentence(text: &str) -> &str {
    let bytes = text.as_bytes();
    for (index, window) in bytes.windows(2).enumerate() {
        // A stop followed by a space, outside parentheses and not ending an abbreviation.
        let before = text[..index].rsplit(' ').next().unwrap_or_default();
        let abbreviation = [
            "e.g", "i.e", "al", "vs", "cf", "eq", "Eq", "eqs", "approx", "Fig", "ref",
        ]
        .contains(&before)
            || before.len() == 1;
        if window == b". " && index > 1 && !abbreviation {
            let open = text[..index].matches('(').count();
            let close = text[..index].matches(')').count();
            if open == close {
                return &text[..=index];
            }
        }
    }
    text
}

/// The `-h` pointer of one command.
fn short_help(command: &str, flags: &BTreeSet<String>) -> Option<String> {
    let credited = credited_on(command, flags);
    if credited.is_empty() {
        return None;
    }
    let names: Vec<&str> = credited.iter().map(|(m, _)| m.method.as_str()).collect();
    Some(format!(
        "Credited methods: {}. Their sources: `--help`, or `mantra references METHOD`.",
        names.join(", ")
    ))
}

fn flags_of(command: &clap::Command) -> BTreeSet<String> {
    command
        .get_arguments()
        .filter_map(|arg| arg.get_long().map(|long| format!("--{long}")))
        .collect()
}

fn with_credit(
    mut command: clap::Command,
    name: &str,
    inherited: &BTreeSet<String>,
) -> clap::Command {
    let mut flags = flags_of(&command);
    flags.extend(inherited.iter().cloned());
    if let Some(long) = long_help(name, &flags) {
        command = command.after_long_help(long);
    }
    if let Some(short) = short_help(name, &flags) {
        command = command.after_help(short);
    }
    command
}

/// The parser with each command's credit in its help. The binary and `run_args` answer help with
/// it ([`try_parse_from`]); the command catalog reads the parser without it.
pub fn cli_command() -> clap::Command {
    use clap::CommandFactory;
    let root = crate::Cli::command();
    // Global flags reach every command.
    let global: BTreeSet<String> = root
        .get_arguments()
        .filter(|arg| arg.is_global_set())
        .filter_map(|arg| arg.get_long().map(|long| format!("--{long}")))
        .collect();
    let names: Vec<(String, Vec<String>)> = root
        .get_subcommands()
        .map(|command| {
            (
                command.get_name().to_string(),
                command
                    .get_subcommands()
                    .map(|leaf| leaf.get_name().to_string())
                    .collect(),
            )
        })
        .collect();
    let mut root_help = String::from(
        "Every command's `--help` credits the published methods it runs; `mantra references` \
         lists them all with full citations.",
    );
    // The global flags' methods (the `generic_ode` solvers) are credited here alone.
    if let Some(long) = long_help("mantra", &global) {
        root_help.push_str("\n\n");
        root_help.push_str(&long);
    }
    let mut root = root.after_long_help(root_help);
    for (name, leaves) in names {
        let global = global.clone();
        root = root.mut_subcommand(name.clone(), |command| {
            if leaves.is_empty() {
                with_credit(command, &name, &global)
            } else {
                let mut command = command;
                for leaf in leaves {
                    let full = format!("{name} {leaf}");
                    let global = global.clone();
                    command = command.mut_subcommand(leaf, |c| with_credit(c, &full, &global));
                }
                command
            }
        });
    }
    root
}

/// Parses `args` as the binary does. The credits are only help text (`after_help`,
/// `after_long_help`), so the arguments are parsed by the plain parser and [`cli_command`] is
/// built only when clap answers with help: building it decorates every command and took 12 ms of
/// each invocation's 17 ms of startup (issue #437), more than a fit of a small model spends.
/// `--version --verbose` is answered as `--version` is, with the build's identity (issue #465).
pub fn try_parse_from<I, T>(args: I) -> Result<crate::Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    use clap::{error::ErrorKind, CommandFactory, FromArgMatches};
    let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
    let mut command = crate::Cli::command();
    if crate::build_identity::asks_for_verbose_version(args.get(1..).unwrap_or_default()) {
        // clap takes a static text here; the process prints it and ends.
        let text: &'static str = crate::build_identity::verbose_version().leak();
        command = command.version(text);
        command.try_get_matches_from_mut([args[0].clone(), "--version".into()])?;
    }
    match command.try_get_matches_from_mut(args.clone()) {
        Ok(matches) => {
            crate::Cli::from_arg_matches(&matches).map_err(|error| error.format(&mut command))
        }
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
            ) =>
        {
            let mut command = cli_command();
            let matches = command.try_get_matches_from_mut(args)?;
            crate::Cli::from_arg_matches(&matches).map_err(|error| error.format(&mut command))
        }
        Err(error) => Err(error),
    }
}

/// One command's verified credits, for the command catalog.
pub fn command_credits(command: &str, flags: &BTreeSet<String>) -> Vec<Value> {
    credited_on(command, flags)
        .into_iter()
        .flat_map(|(method, _)| {
            shown_credits(method)
                .into_iter()
                .map(move |(credit, reference)| {
                    serde_json::json!({
                        "method": method.method,
                        "key": reference.key,
                        "role": credit.role,
                        "citation": full_citation(reference),
                    })
                })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Checks (held by `tests/attribution.rs`).

/// Everything wrong with the two files on their own: parse, schema versions, unique keys, every
/// credit's key known, every shown credit with a locator and a quote, every verified work with
/// the text read, DOIs well formed, pending entries with a reason, every work cited.
pub fn consistency_problems() -> Vec<String> {
    problems_of(BIBLIOGRAPHY_TEXT, METHODS_TEXT)
}

fn problems_of(bibliography: &str, methods: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let bibliography: Bibliography = match serde_json::from_str(bibliography) {
        Ok(value) => value,
        Err(error) => return vec![format!("bibliography.json: {error}")],
    };
    let map: MethodAttribution = match serde_json::from_str(methods) {
        Ok(value) => value,
        Err(error) => return vec![format!("methods.json: {error}")],
    };
    if bibliography.schema_version != BIBLIOGRAPHY_SCHEMA {
        problems.push(format!(
            "bibliography.json schema_version {}",
            bibliography.schema_version
        ));
    }
    if map.schema_version != METHOD_ATTRIBUTION_SCHEMA {
        problems.push(format!(
            "methods.json schema_version {}",
            map.schema_version
        ));
    }
    let mut keys = BTreeSet::new();
    for entry in &bibliography.entries {
        if !keys.insert(entry.key.as_str()) {
            problems.push(format!("bibliography key {} twice", entry.key));
        }
        if entry.authors.is_empty() {
            problems.push(format!("{} has no author", entry.key));
        }
        if let Some(doi) = &entry.doi {
            let well_formed =
                doi.starts_with("10.") && doi.contains('/') && !doi.contains(char::is_whitespace);
            if !well_formed {
                problems.push(format!("{}: DOI {doi} is not a bare DOI", entry.key));
            }
        }
        if entry.doi.is_none() && entry.url.is_none() && entry.isbn.is_none() {
            problems.push(format!("{}: no DOI, URL or ISBN", entry.key));
        }
        match entry.verification.status {
            Status::Verified if entry.verification.text_read.is_none() => {
                problems.push(format!("{} is verified with no text read", entry.key));
            }
            Status::Pending if entry.verification.pending_reason.is_none() => {
                problems.push(format!("{} is pending with no reason", entry.key));
            }
            _ => {}
        }
    }
    let mut cited = BTreeSet::new();
    let mut method_keys = BTreeSet::new();
    for method in &map.methods {
        if !method_keys.insert(method.method.as_str()) {
            problems.push(format!("method {} twice", method.method));
        }
        if method.surfaces.is_empty() {
            problems.push(format!("method {} has no surface", method.method));
        }
        for surface in &method.surfaces {
            if surface.command == "*" && surface.flag.is_none() {
                problems.push(format!(
                    "method {}: a `*` surface needs a flag",
                    method.method
                ));
            }
        }
        if let Some(doc) = &method.doc {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(doc.split('#').next().unwrap_or(doc));
            if !path.exists() {
                problems.push(format!(
                    "method {}: doc {doc} does not exist",
                    method.method
                ));
            }
        }
        for credit in &method.credits {
            cited.insert(credit.key.as_str());
            let Some(entry) = bibliography.entries.iter().find(|e| e.key == credit.key) else {
                problems.push(format!(
                    "method {}: unknown key {}",
                    method.method, credit.key
                ));
                continue;
            };
            match credit.status {
                Status::Verified => {
                    if credit.locator.as_deref().is_none_or(str::is_empty)
                        || credit.quote.as_deref().is_none_or(str::is_empty)
                    {
                        problems.push(format!(
                            "method {}: verified credit {} lacks a locator or a quote",
                            method.method, credit.key
                        ));
                    }
                    if entry.verification.status != Status::Verified {
                        problems.push(format!(
                            "method {}: verified credit {} on a pending work",
                            method.method, credit.key
                        ));
                    }
                }
                Status::Pending if credit.pending_reason.is_none() => problems.push(format!(
                    "method {}: pending credit {} has no reason",
                    method.method, credit.key
                )),
                Status::Pending => {}
            }
        }
    }
    for entry in &bibliography.entries {
        if !cited.contains(entry.key.as_str()) {
            problems.push(format!("{} is cited by no method", entry.key));
        }
    }
    problems
}

/// The flags one catalog command takes (its own and the global ones), by `--long`, each with its
/// listed values.
fn spec_flags(arguments: &[&Value]) -> BTreeMap<String, Vec<String>> {
    arguments
        .iter()
        .filter_map(|argument| {
            let long = argument["long"].as_str()?;
            let values = argument["possible_values"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            Some((format!("--{long}"), values))
        })
        .collect()
}

/// What the command catalog `spec` has that the map does not cover: a command that is neither a
/// method's surface nor excluded, a selector value neither a surface nor excluded, and a surface
/// or exclusion naming a command, flag or value the parser does not have.
pub fn coverage_problems(spec: &Value) -> Vec<String> {
    let map = methods();
    let mut problems = Vec::new();
    let global: Vec<&Value> = spec["global"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let mut commands: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for command in spec["commands"].as_array().into_iter().flatten() {
        let mut arguments: Vec<&Value> = command["arguments"]
            .as_array()
            .map(|a| a.iter().collect())
            .unwrap_or_default();
        arguments.extend(global.iter().copied());
        commands.insert(
            command["name"].as_str().unwrap_or_default().to_string(),
            spec_flags(&arguments),
        );
    }
    let applies = |command: &str,
                   flags: &BTreeMap<String, Vec<String>>,
                   entry_command: &str,
                   flag: Option<&String>| {
        if entry_command == "*" {
            flag.is_some_and(|flag| flags.contains_key(flag))
        } else {
            entry_command == command
        }
    };
    let surfaces: Vec<&Surface> = map.methods.iter().flat_map(|m| &m.surfaces).collect();
    let global_flags = spec_flags(&global);
    for (name, flags) in &commands {
        let surfaced = surfaces.iter().any(|s| s.command == *name);
        let excluded = map
            .exclusions
            .iter()
            .any(|e| e.command == *name && e.flag.is_none());
        if !surfaced && !excluded {
            problems.push(format!(
                "command `{name}` is neither a method's surface nor excluded"
            ));
        }
        if surfaced && excluded {
            problems.push(format!("command `{name}` is both a surface and excluded"));
        }
        for selector in &map.selectors {
            let Some(values) = flags.get(&selector.flag) else {
                continue;
            };
            if values.is_empty() {
                problems.push(format!(
                    "`{name} {}` lists no values for its selector to cover",
                    selector.flag
                ));
            }
            for value in values {
                let mapped = surfaces.iter().any(|s| {
                    applies(name, flags, &s.command, s.flag.as_ref())
                        && s.flag.as_deref() == Some(selector.flag.as_str())
                        && s.value.as_deref() == Some(value.as_str())
                }) || map.exclusions.iter().any(|e| {
                    applies(name, flags, &e.command, e.flag.as_ref())
                        && e.flag.as_deref() == Some(selector.flag.as_str())
                        && e.value.as_deref() == Some(value.as_str())
                });
                if !mapped {
                    problems.push(format!(
                        "`{name} {} {value}` is neither a method's surface nor excluded",
                        selector.flag
                    ));
                }
            }
        }
    }
    let known = |command: &str, flag: Option<&String>, value: Option<&String>| -> bool {
        let matching: Vec<&BTreeMap<String, Vec<String>>> = if command == "*" {
            commands.values().collect()
        } else if command == "mantra" {
            vec![&global_flags]
        } else {
            commands.get(command).into_iter().collect()
        };
        let Some(flag) = flag else {
            return !matching.is_empty();
        };
        matching.iter().any(|flags| match flags.get(flag) {
            None => false,
            // A free-valued flag (`--kind`) lists no values to check against.
            Some(values) => value.is_none_or(|v| values.is_empty() || values.contains(v)),
        })
    };
    for method in &map.methods {
        for s in &method.surfaces {
            if !known(&s.command, s.flag.as_ref(), s.value.as_ref()) {
                problems.push(format!(
                    "method {}: surface {s:?} is not in the parser",
                    method.method
                ));
            }
        }
    }
    for e in &map.exclusions {
        if !known(&e.command, e.flag.as_ref(), e.value.as_ref()) {
            problems.push(format!("exclusion {e:?} is not in the parser"));
        }
    }
    problems
}

// ---------------------------------------------------------------------------------------------
// `mantra references`.

type Selection = (Vec<&'static Method>, Vec<&'static Reference>);

/// What `mantra references` was asked for: every credited method, one method, or one work.
fn query(name: Option<&str>) -> anyhow::Result<Selection> {
    let map = methods();
    let Some(name) = name else {
        let methods: Vec<&Method> = map
            .methods
            .iter()
            .filter(|m| !shown_credits(m).is_empty())
            .collect();
        let mut keys = BTreeSet::new();
        let references = methods
            .iter()
            .flat_map(|m| shown_credits(m))
            .filter(|(_, r)| keys.insert(r.key.as_str()))
            .map(|(_, r)| r)
            .collect();
        return Ok((methods, sorted(references)));
    };
    if let Some(method) = map
        .methods
        .iter()
        .find(|m| m.method == name || m.name.as_deref() == Some(name))
    {
        let references = shown_credits(method).into_iter().map(|(_, r)| r).collect();
        return Ok((vec![method], references));
    }
    if let Some(reference) = reference(name).filter(|r| r.verification.status == Status::Verified) {
        let methods = map
            .methods
            .iter()
            .filter(|m| shown_credits(m).iter().any(|(_, r)| r.key == reference.key))
            .collect();
        return Ok((methods, vec![reference]));
    }
    anyhow::bail!(
        "`{name}` is neither a method nor a verified reference key; `mantra references` lists both"
    )
}

fn sorted(mut references: Vec<&'static Reference>) -> Vec<&'static Reference> {
    references.sort_by(|a, b| a.key.cmp(&b.key));
    references
}

fn places(method: &Method, markdown: bool) -> Vec<String> {
    method
        .surfaces
        .iter()
        .map(|s| match (selection(s), markdown) {
            (Some(selected), false) if s.command == "*" => format!("every command with {selected}"),
            (Some(selected), false) => format!("mantra {} {selected}", s.command),
            (None, false) => format!("mantra {}", s.command),
            (Some(selected), true) if s.command == "*" => format!("`{selected}`"),
            (Some(selected), true) => format!("`{} {selected}`", s.command),
            (None, true) => format!("`{}`", s.command),
        })
        .collect()
}

/// `mantra references` as text.
pub fn references_text(name: Option<&str>) -> anyhow::Result<String> {
    let (methods, references) = query(name)?;
    let mut text = String::new();
    for method in &methods {
        let _ = writeln!(text, "{}: {}", method.method, method.title);
        if let Some(name) = &method.name {
            let _ = writeln!(text, "  Name: {name}");
        }
        text.push_str(&wrap(
            &format!("Run by: {}", places(method, false).join("; ")),
            "  ",
            100,
        ));
        if let Some(doc) = &method.doc {
            let _ = writeln!(text, "  Doc: {doc}");
        }
        text.push_str(&wrap(&format!("In MANTRA: {}", method.variant), "  ", 100));
        for (credit, reference) in shown_credits(method) {
            text.push_str(&hang(
                &format!(
                    "{}, {}: {}{}",
                    short_citation(reference),
                    credit.role.label(),
                    credit.claim,
                    credit
                        .locator
                        .as_deref()
                        .map(|l| format!(" [{l}]"))
                        .unwrap_or_default()
                ),
                "  - ",
                "    ",
                100,
            ));
        }
        text.push('\n');
    }
    let _ = writeln!(text, "References:");
    for reference in references {
        text.push_str(&wrap(
            &format!("[{}] {}", reference.key, full_citation(reference)),
            "  ",
            100,
        ));
    }
    Ok(text)
}

/// The typed form of `mantra references --format json`, for its schema.
#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra references")]
pub struct ReferencesReport {
    /// Always `mantra.references/v1alpha1`.
    pub schema_version: String,
    /// The method or key asked for, or null for every one.
    pub query: Option<String>,
    /// The methods, each with its verified credits only.
    pub methods: Vec<Method>,
    /// The verified works those credits cite.
    pub references: Vec<Reference>,
}

/// `mantra references --format json`.
pub fn references_json(name: Option<&str>) -> anyhow::Result<ReferencesReport> {
    let (methods, references) = query(name)?;
    Ok(ReferencesReport {
        schema_version: REFERENCES_SCHEMA.into(),
        query: name.map(String::from),
        methods: methods
            .iter()
            .map(|method| Method {
                credits: shown_credits(method)
                    .into_iter()
                    .map(|(c, _)| c.clone())
                    .collect(),
                ..(*method).clone()
            })
            .collect(),
        references: references.into_iter().cloned().collect(),
    })
}

fn bibtex_escape(text: &str) -> String {
    text.replace('&', "\\&")
        .replace('%', "\\%")
        .replace('_', "\\_")
        .replace('#', "\\#")
}

/// `mantra references --format bibtex`.
pub fn references_bibtex(name: Option<&str>) -> anyhow::Result<String> {
    let (_, references) = query(name)?;
    let mut text = String::new();
    for reference in references {
        let (kind, container_field) = match reference.kind {
            ReferenceKind::Article => ("article", "journal"),
            ReferenceKind::Book => ("book", "series"),
            ReferenceKind::Chapter => ("incollection", "booktitle"),
            ReferenceKind::Proceedings | ReferenceKind::Abstract => ("inproceedings", "booktitle"),
            ReferenceKind::Report => ("techreport", "institution"),
            ReferenceKind::Thesis => ("phdthesis", "school"),
            ReferenceKind::Preprint | ReferenceKind::Software => ("misc", "howpublished"),
        };
        let authors = reference
            .authors
            .iter()
            .map(|a| match &a.given {
                Some(given) => format!("{}, {}", a.family, given),
                None => format!("{{{}}}", a.family),
            })
            .collect::<Vec<_>>()
            .join(" and ");
        let _ = writeln!(text, "@{kind}{{{},", reference.key);
        let mut field = |name: &str, value: Option<&str>| {
            if let Some(value) = value {
                let _ = writeln!(text, "  {name} = {{{}}},", bibtex_escape(value));
            }
        };
        field("author", Some(&authors));
        field("title", Some(&format!("{{{}}}", reference.title)));
        field(container_field, reference.container.as_deref());
        field("year", reference.year.map(|y| y.to_string()).as_deref());
        field("volume", reference.volume.as_deref());
        field("number", reference.issue.as_deref());
        field(
            "pages",
            reference
                .pages
                .as_deref()
                .map(|p| p.replace('-', "--"))
                .as_deref(),
        );
        field("publisher", reference.publisher.as_deref());
        field("isbn", reference.isbn.as_deref());
        field("doi", reference.doi.as_deref());
        if reference.doi.is_none() {
            field("url", reference.url.as_deref());
        }
        text.push_str("}\n\n");
    }
    Ok(text)
}

fn markdown_cell(text: &str) -> String {
    text.replace('|', "/").replace('\n', " ")
}

/// `docs/references/README.md`: every method with its credits, the bibliography, the pending
/// list with what each waits for, and what credits nothing with the reason.
pub fn references_markdown() -> String {
    let map = methods();
    let bibliography = bibliography();
    let mut md = String::from(
        "# Method credits\n\n\
         <!-- Rendered by `mantra references --format markdown` from `bibliography.json` and \
         `methods.json` (`just render`); a test holds it. Do not edit by hand. -->\n\n\
         MANTRA credits each published method it implements where a user meets it: in each \
         command's `--help`, in `mantra references`, in the command catalog (`mantra commands`) \
         and in the R help (issue #427). A credit is shown only when its claim was checked in a \
         text that was read and its reference's metadata against its record; the others are \
         listed under [Pending](#pending) with what each waits for. Each method states how \
         MANTRA's version departs from the works it credits: a credit is never a claim of \
         equivalence with another tool.\n\n\
         Roles: *origin* (the general method), *variant implemented* (the formulation MANTRA \
         follows), *pharmacometric introduction*, *tutorial or recommendation*, *software \
         precedent* (a tool's documented procedure MANTRA mirrors).\n\n\
         A new or changed method updates `methods.json` (and `bibliography.json`) in the same \
         commit; `crates/mantra-cli/tests/attribution.rs` fails on a command or a value of a \
         method-selecting flag that is neither credited nor excluded.\n\n## Methods\n\n\
         | Method | Run by | Credited (verified) | In MANTRA |\n| --- | --- | --- | --- |\n",
    );
    for method in &map.methods {
        let credits: Vec<String> = shown_credits(method)
            .iter()
            .map(|(c, r)| format!("{} [{}], {}", short_citation(r), r.key, c.role.label()))
            .collect();
        let credits = match (credits.is_empty(), method.credits.is_empty()) {
            (true, true) => method
                .credit_note
                .clone()
                .unwrap_or_else(|| "none: MANTRA's own construction".to_string()),
            (true, false) => "pending".to_string(),
            (false, _) => credits.join("; "),
        };
        let _ = writeln!(
            md,
            "| `{}`{} | {} | {} | {} |",
            method.method,
            method
                .name
                .as_deref()
                .map(|n| format!(" ({n})"))
                .unwrap_or_default(),
            markdown_cell(&places(method, true).join(", ")),
            markdown_cell(&credits),
            markdown_cell(&method.variant)
        );
    }
    md.push_str("\n## Bibliography\n\nVerified works, with the text that was read.\n\n");
    let mut entries: Vec<&Reference> = bibliography.entries.iter().collect();
    entries.sort_by(|a, b| a.key.cmp(&b.key));
    for entry in entries
        .iter()
        .filter(|e| e.verification.status == Status::Verified)
    {
        let read = entry
            .verification
            .text_read
            .as_ref()
            .map(|t| match &t.url {
                Some(url) => format!(" Read: {} (<{url}>).", t.kind),
                None => format!(" Read: {}.", t.kind),
            })
            .unwrap_or_default();
        let _ = writeln!(md, "- **{}**: {}{}", entry.key, full_citation(entry), read);
    }
    md.push_str(
        "\n## Pending\n\nCredits held back until their claim is checked in the text. Where the \
         work cannot be read openly, supplying it settles every claim that cites it.\n\n\
         | Method | Work | Role | Claim | Waits for |\n| --- | --- | --- | --- | --- |\n",
    );
    for method in &map.methods {
        for credit in &method.credits {
            let entry = bibliography.entries.iter().find(|e| e.key == credit.key);
            let entry_pending = entry.is_none_or(|e| e.verification.status == Status::Pending);
            if credit.status == Status::Verified && !entry_pending {
                continue;
            }
            let reason = credit
                .pending_reason
                .clone()
                .or_else(|| entry.and_then(|e| e.verification.pending_reason.clone()))
                .unwrap_or_default();
            let work = entry
                .map(|e| match &e.doi {
                    Some(doi) => format!("{} [{}], doi:{doi}", short_citation(e), e.key),
                    None => format!("{} [{}]", short_citation(e), e.key),
                })
                .unwrap_or_else(|| credit.key.clone());
            let _ = writeln!(
                md,
                "| `{}` | {} | {} | {} | {} |",
                method.method,
                markdown_cell(&work),
                credit.role.label(),
                markdown_cell(&credit.claim),
                markdown_cell(&reason)
            );
        }
    }
    md.push_str(
        "\n## Not credited\n\nCommands, and values of method-selecting flags, that run no \
         published method of their own, with the reason.\n\n\
         | Command | Value | Why |\n| --- | --- | --- |\n",
    );
    for exclusion in &map.exclusions {
        let value = match (&exclusion.flag, &exclusion.value) {
            (Some(flag), Some(value)) => format!("`{flag} {value}`"),
            (Some(flag), None) => format!("`{flag}`"),
            _ => String::new(),
        };
        let _ = writeln!(
            md,
            "| `{}` | {} | {} |",
            exclusion.command,
            value,
            markdown_cell(&exclusion.reason)
        );
    }
    let selectors: Vec<String> = map
        .selectors
        .iter()
        .map(|s| format!("`{}`", s.flag))
        .collect();
    let _ = writeln!(
        md,
        "\nMethod-selecting flags, every value of which is credited or excluded on every command \
         that takes it: {}.",
        selectors.join(", ")
    );
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Each thing a record may have wrong is named, so a clean report says that none has it.
    #[test]
    fn the_check_names_each_thing_that_is_wrong_with_a_record() {
        let bibliography: Value = serde_json::from_str(BIBLIOGRAPHY_TEXT).unwrap();
        let methods: Value = serde_json::from_str(METHODS_TEXT).unwrap();
        let entries = bibliography["entries"].as_array().unwrap();
        let of = |status: &str| {
            let mut all = entries.iter();
            all.position(|e| e["verification"]["status"] == status)
                .unwrap()
        };
        let (verified, pending) = (of("verified"), of("pending"));
        let all = methods["methods"].as_array().unwrap();
        // The first credit with a status, by its method and its place there.
        let credit = |status: &str| {
            all.iter().enumerate().find_map(|(m, method)| {
                let credits = method["credits"].as_array()?;
                let c = credits.iter().position(|c| c["status"] == status)?;
                Some(format!("/methods/{m}/credits/{c}"))
            })
        };
        let shown = credit("verified").expect("a credit is shown");
        let waits = credit("pending").expect("a credit waits");
        let at = |i: usize, field: &str| format!("/entries/{i}{field}");
        let (one, two) = (all[0]["method"].clone(), all[1]["method"].clone());
        assert_ne!(one, two);
        type Change = (bool, String, Value, &'static str);
        let cases: Vec<Change> = vec![
            (
                true,
                "/schema_version".into(),
                json!("v0"),
                "schema_version v0",
            ),
            (true, at(1, "/key"), entries[0]["key"].clone(), "twice"),
            (true, at(0, "/authors"), json!([]), "has no author"),
            (true, at(0, "/doi"), json!("doi:10.1/x"), "not a bare DOI"),
            (true, at(0, "/url"), Value::Null, "no DOI, URL or ISBN"),
            (
                true,
                at(verified, "/verification/text_read"),
                Value::Null,
                "verified with no text read",
            ),
            (
                true,
                at(pending, "/verification/pending_reason"),
                Value::Null,
                "pending with no reason",
            ),
            (
                true,
                at(0, "/key"),
                json!("nobody1900"),
                "cited by no method",
            ),
            (
                false,
                "/schema_version".into(),
                json!("v0"),
                "schema_version v0",
            ),
            (false, "/methods/1/method".into(), one, "twice"),
            (false, "/methods/0/surfaces".into(), json!([]), "no surface"),
            (
                false,
                "/methods/0/surfaces".into(),
                json!([{"command": "*"}]),
                "needs a flag",
            ),
            (
                false,
                "/methods/0/doc".into(),
                json!("docs/none.md"),
                "does not exist",
            ),
            (
                false,
                format!("{shown}/key"),
                json!("nobody1900"),
                "unknown key",
            ),
            (
                false,
                format!("{shown}/quote"),
                json!(""),
                "a locator or a quote",
            ),
            (
                false,
                format!("{shown}/key"),
                entries[pending]["key"].clone(),
                "on a pending work",
            ),
            (
                false,
                format!("{waits}/pending_reason"),
                Value::Null,
                "has no reason",
            ),
        ];
        assert_eq!(consistency_problems(), Vec::<String>::new());
        for (in_bibliography, place, value, says) in cases {
            let (mut b, mut m) = (bibliography.clone(), methods.clone());
            let changed = if in_bibliography { &mut b } else { &mut m };
            let (parent, key) = place.rsplit_once('/').unwrap();
            let parent = match parent {
                "" => changed,
                _ => changed.pointer_mut(parent).unwrap(),
            };
            parent[key] = value;
            let found = problems_of(&b.to_string(), &m.to_string());
            assert!(found.iter().any(|p| p.contains(says)), "{place}: {found:?}");
        }
        let unread = problems_of("{", METHODS_TEXT);
        assert!(unread[0].starts_with("bibliography.json: "), "{unread:?}");
        let unread = problems_of(BIBLIOGRAPHY_TEXT, "{");
        assert!(unread[0].starts_with("methods.json: "), "{unread:?}");
    }

    /// A command, a method's choice or a whole surface that the map does not follow is named.
    #[test]
    fn the_check_names_what_the_map_and_the_parser_do_not_share() {
        let spec = crate::command_spec();
        assert_eq!(coverage_problems(&spec), Vec::<String>::new());
        let has = |spec: &Value, says: &str| {
            let found = coverage_problems(spec);
            assert!(found.iter().any(|p| p.contains(says)), "{says}: {found:?}");
        };
        let mut more = spec.clone();
        let commands = more["commands"].as_array_mut().unwrap();
        commands.push(json!({
            "name": "divine",
            "arguments": [{"long": "optimizer", "possible_values": ["tea-leaves"]}]
        }));
        has(&more, "command `divine` is neither");
        has(&more, "`divine --optimizer tea-leaves` is neither");
        let commands = more["commands"].as_array_mut().unwrap();
        commands.last_mut().unwrap()["arguments"][0]["possible_values"] = json!([]);
        has(&more, "`divine --optimizer` lists no values");
        let mut fewer = spec.clone();
        let commands = fewer["commands"].as_array_mut().unwrap();
        commands.retain(|c| c["name"] != "fit" && c["name"] != "bind-data");
        has(&fewer, "surface");
        has(&fewer, "exclusion");
    }
}
