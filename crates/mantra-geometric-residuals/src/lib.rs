//! Shortest-distance residuals of a continuous endpoint and the curve fitted by them (issue #501,
//! research, `docs/geometric-residuals.md`): how far each observed point lies from its subject's
//! predicted curve in declared units of time and response, where on the curve its nearest point is,
//! what the normalized distance law says of it, and, opt in, the curve that makes the sum of the
//! squared distances least.
//!
//! Two targets with two names. [`fit::MINIMUM_DISTANCE_OBJECTIVE`] is a loss over deterministic
//! curves: it has no normalization, no likelihood ratio, information criterion or uncertainty is
//! read from it, and every reader of a marginal fit refuses its report. The normalized law is a
//! likelihood of the grammar (`geometric_distance`), fitted by `mantra fit`; here it only
//! describes records. A foot is a place on the curve and never a corrected observation time.

pub mod fit;
pub mod report;
pub mod request;
pub mod residuals;

pub use report::{GeometricResidualReport, GEOMETRIC_RESIDUAL_REPORT_SCHEMA};
pub use request::{GeometricResidualRequest, GEOMETRIC_RESIDUAL_REQUEST_SCHEMA};
pub use residuals::{geometric_residuals, Inputs};
