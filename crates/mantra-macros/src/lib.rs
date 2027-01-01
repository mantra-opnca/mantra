//! Model-structure macros (issue #19, `docs/model-macros.md`): a source document names a base
//! model and calls of Lua modules, and `mantra model expand` writes the ordinary model package
//! they make, with a report of what each call did.
//!
//! A module composes the grammar and cannot leave it: its `expand(context, arguments)` returns
//! the typed operations `mantra model apply` takes (`mantra_authoring::TransformOperation`), which
//! are applied and compiled by the ordinary path. The Lua state is gone before the package is
//! written, and nothing that reads a package knows it was expanded. The package holds no script
//! and its semantic hash is that of the same model written by hand.
//!
//! What keeps an expansion honest:
//!
//! - every file is named with its SHA-256, and a module also by its id and version; a changed byte
//!   is refused before anything runs;
//! - a script runs in `mantra-lua`'s sandbox (no file, clock, environment, network or chance) and
//!   twice, in fresh states: two answers that differ are refused;
//! - every declaration a call adds carries the call's `namespace`, and a call changes an existing
//!   declaration only where the source lists it under the call's `changes`;
//! - calls run in the source's order, and a module cannot call another.

mod expand;
mod module;
mod source;

pub use expand::{
    expand, CallExpansion, ExpandedModel, Expansion, ExpansionReport, ModuleUsed,
    MODEL_EXPANSION_SCHEMA,
};
pub use module::{declaration, ArgumentKind, ArgumentSpec, ModuleDeclaration, MACRO_API_VERSION};
pub use source::{
    AuthoredFile, LoadedSource, ModelSource, ModuleCall, ModuleRef, PinnedFile, MODEL_SOURCE_SCHEMA,
};
