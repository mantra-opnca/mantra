//! `mantra causal-er` (issue #281): the average causal exposure-response curve by the discrete-time
//! parametric g-formula, from a fitted popPK model and role-bound nuisance models.
//!
//! The analysis is a request/report pair beside the model package, its fit, the event document
//! and the runtime policy; no causal semantics enter the model package. The report names the
//! identifying functional, its Monte Carlo approximation and the statistical uncertainty apart,
//! and is identified only under the declared assumptions, which are provenance and never verified.
//! Discrete time on the declared grids under the parametric g-formula; the joint-model route
//! (issue #338) integrates the fitted joint model's hazard along the solve and states its
//! continuous-time assumptions.
//!
//! Issue #338 adds, each declared in the request and named in the report: dynamic regimes (an
//! exposure or dose rule on a declared mediator), a competing event by cause-specific hazards,
//! informative censoring by inverse-probability-of-censoring weights with a tipping-point
//! sensitivity, the doubly robust `LongitudinalAipw` and `LongitudinalTmle` estimators of regular
//! regimes, and the joint-model route. A reader that was not taught a kind refuses it by name.

pub mod censoring;
pub mod doubly_robust;
pub mod dynamic;
pub mod exposure;
pub mod gcomp;
pub mod joint;
pub mod nuisance;
pub mod positivity;
pub mod report;
pub mod request;
pub mod run;
pub mod table;

pub use report::*;
pub use request::*;
pub use run::{run, Inputs};
