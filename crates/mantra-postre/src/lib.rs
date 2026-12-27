//! Likelihood-surface covariate identification (issue #318, `docs/postre.md`; maturity:
//! research).
//!
//! A **bank** records each subject's Laplace term `D_i(z) = 2 NLL_i(z; Omega_0, Sigma_0)` at
//! design points `z` of the population locations a base fit's plan proves are mu-referenced,
//! with Omega, Sigma and every other parameter held at the base fit. Surfaces fitted to the bank
//! give the recycled objective [`SURFACE_RECYCLED_OBJECTIVE`], which is never
//! `LaplaceContinuous`: interpolation and frozen nuisance parameters change the target. The
//! request, the bank and every report are separate artifacts from the model package, the data
//! binding and the runtime policy.

pub mod aalasso;
pub mod augment;
pub mod bank;
mod base_fit;
pub mod candidates;
pub mod decide;
pub mod exact;
pub mod export;
pub mod follow;
pub mod frem_bank;
pub mod full_model;
pub mod individual;
pub mod library_search;
pub mod methods;
pub mod missing;
pub mod objective;
pub mod projection;
pub mod projpred;
pub mod reference;
pub mod refit;
pub mod request;
pub mod select;
pub mod surface;

pub use bank::*;
pub use base_fit::BaseFit;
pub use request::*;

/// The recycled objective: half the sum of each subject's fitted surface at its mapped location.
pub const SURFACE_RECYCLED_OBJECTIVE: &str = "SurfaceRecycledLaplaceContinuous";

/// The objective on a draw bank (`individual.rs`): minus the sum of each subject's importance
/// estimate of its exact marginal likelihood, the bank's draws reweighted at any locations,
/// Omega and covariate map. Never `LaplaceContinuous`.
pub const DRAW_RECYCLED_OBJECTIVE: &str = "ImportanceRecycledMarginalContinuous";

/// The same sum evaluated exactly, each subject at its own mapped location, through the
/// production evaluator with Omega and Sigma held at the base fit.
pub const FROZEN_NUISANCE_OBJECTIVE: &str = "FrozenNuisanceLaplaceContinuous";

/// The maturity every artifact of this crate declares.
pub const MATURITY: &str = "research";

/// The objective a FREM refit of a structure reading a marginalized covariate reports: the FREM
/// package's `LaplaceContinuous`, the joint likelihood of the outcomes and the observed
/// covariates, never compared with a candidate package's objective.
pub const FREM_JOINT_OBJECTIVE: &str =
    "LaplaceContinuous(frem_joint_outcomes_and_observed_covariates)";
