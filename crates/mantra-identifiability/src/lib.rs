//! Identifiability assessment (issue #61): what a declared, *named* local information operator can
//! say about a model and event design, before fitting (primary) and at a fitted point.
//!
//! This crate classifies and attributes; it does not own an information algorithm. The operators
//! come from `mantra-information`, the eigendecomposition from `mantra-geometry`, and every
//! evaluation goes through a compiled `ExecutableModelPlan`.

mod assess;
mod classify;
mod linalg;
mod report;
mod request;

pub use assess::assess;
pub use classify::{
    analyze_matrix, classify_eigenvalue, eigenvalue_standard_errors, resolve_thresholds,
    MatrixAnalysis, StochasticInput,
};
pub use linalg::{projected_trace, reduced_row_echelon};
pub use report::*;
pub use request::*;
