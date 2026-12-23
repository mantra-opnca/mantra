//! `mantra propose-effect` (issue #227, research): SINDy-style sparse symbolic regression of a
//! typed empirical effect function.
//!
//! A flexible fitted function (the teacher) is sampled into typed rows, a sparse search over a
//! declared library of terms proposes compact expressions, and each retained proposal is lowered
//! into a model package through the authoring operations and refitted under the population
//! objective. The proposal step minimizes a least-squares distillation loss
//! ([`SURROGATE_NAME`]), never a population objective; only a refit makes a population claim.
//! `docs/effect-discovery.md` is the decision record.
//!
//! [`replay`] scores a scripted list of programmed networks (issue #447) through the same
//! operations, fit and held-out density.
//!
//! This is not SINDy: no state derivative is regressed and no dynamical right-hand side is
//! identified.

pub mod library;
pub mod lower;
pub mod proposal;
pub mod refit;
pub mod replay;
pub mod request;
pub mod sample;
pub mod samples;
pub mod select;
pub mod solve;

pub use lower::*;
pub use proposal::*;
pub use refit::*;
pub use replay::*;
pub use request::*;
pub use sample::*;
pub use samples::*;

/// What the method is called in every report.
pub const METHOD_NAME: &str = "SINDy-style sparse symbolic regression";
/// The surrogate the proposal step minimizes.
pub const SURROGATE_NAME: &str = "SparseLibraryLeastSquares";
/// The crate's maturity, carried by every report.
pub const MATURITY: &str = "research";
