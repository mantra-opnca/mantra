//! Aggregate contributions derived from an individual model (issue #207, research,
//! `docs/aggregate-integration.md`): an arm's reported means scored by a central-limit Gaussian
//! law whose moments are the individual model's, integrated over a declared population law of
//! covariates and the plan's subject-level effects, with the plan's group-level effects
//! integrated outside everything that shares them.
//!
//! Nothing here is promoted. `validation/aggregate_integration/` holds the study.

// Index loops mirror the formulas they implement.
#![allow(clippy::needless_range_loop)]

pub mod analytical;
pub mod coordinates;
pub mod fit;
pub mod individual;
pub mod moments;
pub mod objective;
pub mod particles;
pub mod population;
pub mod report;
pub mod request;
pub mod simulate;

/// The objective's name, in every report (`docs/aggregate-integration.md`, section 5).
pub const OBJECTIVE_NAME: &str = "AggregateMomentGaussianNestedQuadrature";
