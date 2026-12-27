//! Deterministic mechanistic calibration across a protocol's experiments (issue #329,
//! `docs/qsp.md`): a model package with no random effect, a protocol of experiments under named
//! conditions, the measurements taken in them and a calibration request, each a separate
//! artifact.
//!
//! The compile path turns them into one ordinary event document, with one subject per
//! experiment and replicate and conditions as declared covariates. The existing machinery then
//! evaluates, fits, searches and profiles it unchanged. `DeterministicMechanisticLikelihood` is
//! the engine's record likelihood of that compiled pair, under its own name.
//! `WeightedResidualCost` is the one objective this crate computes itself.

pub mod abc;
pub mod cohort;
pub mod compile;
pub mod equilibrium;
pub mod fit;
pub mod measurements;
pub mod pareto;
mod points;
pub mod posterior;
pub mod profile;
pub mod protocol;
pub mod reduction;
pub mod request;
pub mod sensitivity;
pub mod surrogate;
pub mod trajectories;
pub mod view;
pub mod vp;
pub mod vpop;
pub mod vpop_simulation;
pub mod wrc;

pub use compile::{compile, CompilationReport, Compiled};
pub use fit::{Outcome, QspFitResult};
pub use measurements::{QspMeasurements, MEASUREMENTS_SCHEMA};
pub use protocol::{QspProtocol, PROTOCOL_SCHEMA};
pub use request::{QspCalibrationRequest, CALIBRATION_REQUEST_SCHEMA};
pub use trajectories::{Trajectories, TRAJECTORIES_SCHEMA};
