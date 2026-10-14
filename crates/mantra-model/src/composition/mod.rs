//! Model composition (issue #34): combining model packages by compile-time graph construction.
//! A composition is flattened into one ordinary `generic_ode` package, so every algorithm that
//! runs on a package runs on a composite unchanged. See `docs/model-composition.md`.

pub mod document;
pub mod flatten;
pub mod lower;
pub(crate) mod rename;
