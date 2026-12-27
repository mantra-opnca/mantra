//! Model averaging over a frozen set of fitted models (issue #322, `docs/model-averaging.md`):
//! declared weights, AIC-relative weights or bootstrap selection, one target every model answers
//! through its own plan, a mixture of the answers, and a decision read from the mixture.
//!
//! Three procedures with three meanings. AIC weights are never posterior model probabilities, a
//! selection frequency is neither, and no parameter, interval or decision is averaged.

pub mod combine;
pub mod decision;
pub mod report;
pub mod request;
pub mod run;
pub mod target;

pub use report::{ModelAveragingReport, MODEL_AVERAGING_REPORT_SCHEMA};
pub use request::{ModelAveragingRequest, MODEL_AVERAGING_REQUEST_SCHEMA};
pub use run::{average_models, inspect, Candidate, Inputs, Resolved};
