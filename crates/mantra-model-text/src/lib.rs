//! `.mantra` documents (issue #503): one readable file that says a whole model, translated to and
//! from an ordinary `mantra.model-package/v1alpha5`. `docs/model-text.md` is the language.
//!
//! The document is a source, never a second model object. A package built from it is the ordinary
//! typed graph, compiled by the production compiler, and nothing in it says it came from text.
//! Mathematics and every nested declaration are read and printed by `mantra-authoring`
//! (`expression_text`, `grammar_text`), whose forms follow the grammar's schema: this crate owns
//! the lines, headings and rows around them, the source ranges, and the checks that need a file.
//!
//! - [`analyze`] is the one entry point over a text that may be unfinished: tree, declarations,
//!   diagnostics with ranges and, where the text is complete, the compiled result.
//! - [`export`] writes a package as a document, and refuses rather than lose a field.
//! - [`format`] lays a document out again; it never goes through the package.

mod analysis;
mod assemble;
mod diagnostic;
mod export;
mod format;
mod forms;
mod kinds;
mod rows;
mod spellings;
pub mod syntax;
pub mod vocabulary;

pub use analysis::{analyze, Analysis, Compiled};
pub use assemble::Declared;
pub use diagnostic::{Diagnostic, Position, Range, Related, Severity, Suggestion};
pub use export::{export, export_in, ExportError};
pub use format::{format, Formatted};

/// The version of the language this crate reads and writes. A document may state it
/// (`Language = 1`, under its `Model` heading); one that does not is read as this version.
pub const LANGUAGE_VERSION: &str = "1";
