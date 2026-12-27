//! Model reduction by manifold boundaries (issue #445, `docs/model-reduction.md`): the weakest
//! direction of a deterministic model's prediction manifold traced along the geodesic of the
//! pullback metric to a candidate boundary (`trace`), and a declared limit compiled into a smaller
//! package, calibrated to the parent's anchor predictions and gated on held-out experiments
//! (`limit`). Transtrum and Qiu's manifold boundary approximation method; the request, the trace
//! and the report are this crate's contracts. `population` (issue #446, research) runs the same
//! tracer on the first-order Gaussian law of a mixed-effects model's records.

pub mod limit;
pub mod population;
mod qoi;
pub mod request;
pub mod trace;

pub use limit::{
    apply_limit, LimitDeclaration, ReductionReport, REDUCTION_LIMIT_SCHEMA, REDUCTION_REPORT_SCHEMA,
};
pub use request::{ReductionRequest, REDUCTION_REQUEST_SCHEMA};
pub use trace::{trace, ReductionInputs, ReductionTrace, REDUCTION_TRACE_SCHEMA};
