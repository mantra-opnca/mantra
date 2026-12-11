//! The generic document service (issue #384, `docs/document-authoring.md`).
//!
//! One catalog of MANTRA's registered JSON contracts powers discovery, field explanation, typed
//! drafts, guided entry, inspection and layered checks, from the CLI and from R. The service reads
//! each registered Draft 2020-12 schema as it was generated, calls each document's owner for every
//! rule beyond shape (through the adapters `mantra-cli` registers), and writes ordinary JSON that
//! the existing commands consume. It is no second scientific language: it never inserts a default,
//! decides a union by order, or runs a consumer.

// A refusal (`Diagnostic`) is returned whole to the caller that prints or reports it, on the cold
// path of an operation that changed nothing; boxing it would buy nothing measurable.
#![allow(clippy::result_large_err)]

pub mod catalog;
pub mod check;
pub mod diagnostic;
pub mod draft;
pub mod guided;
pub mod hints;
pub mod lossless;
pub mod pointer;
pub mod schema;
pub mod status;
pub mod view;

pub use diagnostic::{Diagnostic, Layer, Refusal, Severity};
