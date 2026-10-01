//! The derived-metrics analysis layer (issue #64): a detachable request/report pair that applies
//! typed trajectory-summary definitions (AUC, Cmax, Tmax, threshold crossings/durations, ...) to
//! any compiled endpoint, without changing the scientific model's hash and without a second
//! scientific evaluator. See `crate::derived_metrics::request`/`crate::derived_metrics::report`
//! for the wire contract and this module's own doc comments (as they land, stage by stage) for
//! the `TrajectoryEvaluator` this contract runs on.

mod compute;
pub(crate) use compute::endpoint_window_integral;
mod periodic;
pub(crate) mod primitives;
pub(crate) mod probe;
pub mod report;
pub mod request;
mod sensitivity;
mod trajectory;

pub use compute::{
    compute_derived_metrics, compute_derived_metrics_with_parameter_draws, ParameterDraw,
    ParameterDraws,
};

pub use report::{
    ConvergenceCriterion, DerivedMetricFailure, DerivedMetricProvenance, DerivedMetricReport,
    MetricCertificate, MetricResult, MetricSensitivity, MetricStatus,
    ParameterUncertaintyProvenance, PopulationSummary, RealisationResult, RngProvenance,
    SensitivityStatus, SteadyStateEvidence, DERIVED_METRIC_REPORT_SCHEMA,
};
pub use request::{
    BoundaryConvention, BurnInPolicy, CensoringPolicy, CrossingDirection, DerivedMetricRequest,
    EndpointTarget, EventSide, IndividualEffectSource, IntegrationMethod, MetricKind, MetricSpec,
    NumericsPolicy, ObservationCensoring, PeriodicRegimen, PopulationSpec, RegimenAction,
    SampleInterpolation, Scale, TiePolicy, TrajectorySpec, Window, DERIVED_METRIC_REQUEST_SCHEMA,
};
