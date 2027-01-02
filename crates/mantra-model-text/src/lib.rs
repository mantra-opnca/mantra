//! `.mantra` documents (issue #503): one readable file that says a whole model, translated to and
//! from an ordinary `mantra.model-package/v1alpha5`. `docs/model-text.md` is the language, for a
//! person who writes one.
//!
//! The document is a source, never a second model object. A package built from it is the ordinary
//! typed graph, compiled by the production compiler, and nothing in it says it came from text.
//!
//! - [`analyze`] is the one entry point over a text that may be unfinished: tree, declarations,
//!   diagnostics with ranges and, where the text is complete, the compiled result.
//! - [`analyze_in`] is the same with a [`Host`] that reads files, which a `Composition` needs: its
//!   models are other files, and what is checked is the one model they make.
//! - [`Analysis::build`] makes one of the document's builds: the model with the requests and
//!   recipes a `Build` names, or as written. A [`Host`] runs what this crate does not own.
//! - [`CheckReport`] is what an analysis says, for a person and as JSON.
//! - [`export`] writes a package as a document, and refuses rather than lose a field.
//! - [`format()`] lays a document out again; it never goes through the package.
//! - [`analyze_plot`] reads a document that is a figure and no model (issue #516), which
//!   [`syntax::is_plot`] tells apart; its files and fits are read by a [`PlotHost`].
//! - [`reference()`] is every readable row and diagnostic code as a page, `docs/model-text-reference.md`.
//!
//! # From a line to the model, and back
//!
//! `Clearance = CL_i` under `Component PK` is followed through the crate like this:
//!
//! 1. [`syntax`] finds the lines: headings, rows and comments, each with its bytes in the file. A
//!    lost bracket costs its own row and no more. The headings are in [`vocabulary`].
//! 2. `assemble` collects every name in a first pass, and in a second reads each section into the
//!    package's JSON, noting where each path of it was written.
//! 3. A row is read by one of two routes. `spellings` is a table whose lines put a row's text
//!    beside the fragment of the package it means; `forms` fits a row to a line and `kinds` reads
//!    the values in it. A row the table does not have is a field of the grammar's schema by its
//!    name in words, read by `mantra-authoring`'s `grammar_text` (`rows`). `Clearance` is one of
//!    those: the schema has the field `clearance`. `Transfer = A -> B at K` is one of the table's.
//!    Every expression is read by `mantra-authoring`'s `expression_text`.
//! 4. `analysis` checks the names against what each field may hold, runs the compiler, and places
//!    what it refuses at the row that gave it.
//!
//! `export` goes the other way over the same table, so a spelling is written once and cannot be
//! read as something else. It reads its own text back before returning it.
//!
//! # Changing the language
//!
//! A new field of the grammar needs nothing here: it is written and read in the systematic form
//! at once. To give it a readable row, add a line to `spellings`; the tests there hold every line
//! to the schema and to its own reading. A new section needs a line in
//! [`vocabulary::DECLARATIONS`], and the exporter refuses a package with one it does not know.

mod accessory_rows;
mod after_fit;
mod analysis;
mod assemble;
mod builds;
mod check;
mod composition;
mod diagnostic;
mod export;
mod extension;
mod format;
mod forms;
mod kinds;
mod plot;
mod reference;
mod rows;
mod settings;
mod spellings;
pub mod syntax;
pub mod vocabulary;

pub use after_fit::{AfterFit, Argument, FigureFrom, Named, OfFit};
pub use analysis::{analyze, analyze_in, Analysis, Compiled};
pub use assemble::Declared;
pub use builds::{
    BuildRefusal, BuildRequest, Built, ChosenBy, Construction, Created, EventsFrom, Expansion,
    Host, Listed, Report, SetChosenBy, Settings, Step, BASE,
};
pub use check::{CheckReport, CheckStatus, FigureSummary, CHECK_REPORT_SCHEMA};
pub use composition::{Child, Composed, ComposedChild};
pub use diagnostic::{Diagnostic, Position, Range, Related, Severity, Suggestion, CODES};
pub use export::{
    difference, export, export_analysis, export_composition, export_in, ExportError, FitInputs,
};
pub use extension::{
    CallReport, Extension, Field, FieldKind, Origin, Registration, Table, Written, WrittenKind,
};
pub use format::{format, format_in, Formatted};
pub use plot::{
    analyze_plot, BoundInput, CellKind, Cells, PlotAnalysis, PlotHost, ReportRows, ReportTable,
    REPORTS,
};
pub use reference::{extension_reference, reference};

/// The words of every heading, a figure's after a model's, as the formatter writes them.
pub fn headings() -> Vec<&'static str> {
    let figure = vocabulary::PlotHeading::ALL.map(vocabulary::Heading::Plot);
    vocabulary::Heading::all()
        .into_iter()
        .chain(figure)
        .map(vocabulary::Heading::words)
        .collect()
}

pub use settings::{
    Effective, Override, Part, Setting, Source, Takes, DEFAULT_SET, NOT_SETTINGS, SETTINGS,
};

/// The version of the language this crate reads and writes. A document may state it
/// (`Language = 1`, under its `Model` heading); one that does not is read as this version.
pub const LANGUAGE_VERSION: &str = "1";
