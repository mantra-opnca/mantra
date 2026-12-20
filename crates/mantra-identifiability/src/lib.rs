//! Identifiability assessment (issue #61): what a declared, *named* local information operator can
//! say about a model and event design, before fitting (primary) and at a fitted point.
//!
//! This crate classifies and attributes; it does not own an information algorithm. The operators
//! come from `mantra-information`, the eigendecomposition from `mantra-geometry`, and every
//! evaluation goes through a compiled `ExecutableModelPlan`. `structural` (issue #329, slice 5) is
//! the one exception: Sedoglavic's exact rank test over a prime field, which asks the noise-free
//! question of a `generic_ode`'s dynamics and owns its algorithm.

mod assess;
mod classify;
pub mod geometry_probes;
mod linalg;
mod post_fit;
mod probe;
mod report;
mod request;
pub mod structural;
mod structure;
mod subspace;

pub use assess::assess;
pub use classify::{
    analyze_matrix, classify_eigenvalue, eigenvalue_standard_errors, resolve_thresholds,
    MatrixAnalysis, StochasticInput, StochasticScores,
};
pub use linalg::{projected_trace, reduced_row_echelon};
pub use post_fit::assess_post_fit;
pub use probe::run_probe;
pub use report::*;
pub use request::*;
pub use structural::{
    assess_structural, StructuralIdentifiabilityReport, StructuralIdentifiabilityRequest,
    StructuralInput, StructuralStatus, StructuralUnknown, StructuralUnknownKind,
    STRUCTURAL_IDENTIFIABILITY_REPORT_SCHEMA, STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA,
};
pub use subspace::principal_angles;
