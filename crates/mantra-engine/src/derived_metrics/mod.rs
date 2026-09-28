//! The derived-metrics analysis layer (issue #64): a detachable request/report pair that applies
//! typed trajectory-summary definitions (AUC, Cmax, Tmax, threshold crossings/durations, ...) to
//! any compiled endpoint, without changing the scientific model's hash and without a second
//! scientific evaluator. See `crate::derived_metrics::request`/`crate::derived_metrics::report`
//! for the wire contract and this module's own doc comments (as they land, stage by stage) for
//! the `TrajectoryEvaluator` this contract runs on.

mod compute;
pub(crate) mod primitives;
pub(crate) mod probe;
pub mod report;
pub mod request;
mod trajectory;

pub use compute::compute_derived_metrics;

pub use report::{
    DerivedMetricFailure, DerivedMetricProvenance, DerivedMetricReport, MetricCertificate,
    MetricResult, MetricStatus, PopulationSummary, RealisationResult, SteadyStateEvidence,
    DERIVED_METRIC_REPORT_SCHEMA,
};
pub use request::{
    BoundaryConvention, BurnInPolicy, CrossingDirection, DerivedMetricRequest, EndpointTarget,
    EventSide, IndividualEffectSource, MetricKind, MetricSpec, NumericsPolicy, PeriodicRegimen,
    PopulationSpec, RegimenAction, SampleInterpolation, Scale, TiePolicy, TrajectorySpec, Window,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
