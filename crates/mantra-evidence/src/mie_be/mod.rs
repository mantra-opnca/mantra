//! Model-integrated-evidence bioequivalence (issue #237, `docs/mie-bioequivalence.md`).

pub mod counterfactual;
pub mod decision;
pub mod kernel;
pub mod report;
pub mod request;
pub mod roles;
pub mod run;

pub use counterfactual::{counterfactuals, Counterfactuals};
pub use decision::{MetricDecision, OverallDecision, Verdict};
pub use kernel::{run_kernel, DrawResult, MetricDraw, STREAM_RUN};
pub use report::{MieBeReport, MIE_BE_REPORT_SCHEMA};
pub use request::{MieBeRequest, MIE_BE_REQUEST_SCHEMA};
pub use run::{analyse, MieBeInputs};
