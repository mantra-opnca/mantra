//! `mantra causal-er` (issue #281): the average causal exposure-response curve by the discrete-time
//! parametric g-formula, from a fitted popPK model and role-bound nuisance models.
//!
//! The analysis is a request/report pair beside the model package, its fit, the event document
//! and the runtime policy; no causal semantics enter the model package. The report names the
//! identifying functional, its Monte Carlo approximation and the statistical uncertainty apart,
//! and is identified only under the declared assumptions, which are provenance and never verified.
//! Discrete time only: no continuous-time causal validity is claimed.

pub mod exposure;
pub mod gcomp;
pub mod nuisance;
pub mod positivity;
pub mod report;
pub mod request;
pub mod run;
pub mod table;

pub use report::*;
pub use request::*;
pub use run::{run, Inputs};
