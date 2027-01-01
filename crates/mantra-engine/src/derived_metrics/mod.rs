//! The derived-metrics analysis layer (issue #64): a detachable request/report pair that applies
//! typed trajectory-summary definitions (AUC, Cmax, Tmax, threshold crossings/durations, ...) to
//! any compiled endpoint, without changing the scientific model's hash and without a second
//! scientific evaluator. See `crate::derived_metrics::request`/`crate::derived_metrics::report`
//! for the wire contract and this module's own doc comments (as they land, stage by stage) for
//! the `TrajectoryEvaluator` this contract runs on.

mod composite;
mod compute;
pub use compute::endpoint_window_integral;
pub(crate) use compute::endpoint_window_integral_at;
mod events;
mod extended;
pub mod individual;
mod periodic;
pub(crate) mod primitives;
mod probability;
pub(crate) mod probe;
pub mod report;
pub mod request;
pub mod sampled_profile;
mod sensitivity;
mod series;
mod summaries;
mod tail;
pub use summaries::{
    beta_quantile, binomial_cdf, binomial_region, order_statistic_bounds, rate_interval,
};
pub(crate) mod trajectory;

pub use compute::{
    compute_derived_metrics, compute_derived_metrics_with_individual_effects,
    compute_derived_metrics_with_parameter_draws, evaluate_subject_metrics, ParameterDraw,
    ParameterDraws, SubjectLatent,
};
pub use individual::{
    individual_effects_from_diagnostics, individual_effects_from_evaluation,
    individual_effects_from_level_evaluation, IndividualEffects,
};

pub use report::{
    AssessmentCounts, Bounds, ConvergenceCriterion, CountSummary, DerivedMetricFailure,
    DerivedMetricProvenance, DerivedMetricReport, DetectionCertificate, Episode, EventProbability,
    EventTimeObservation, EventTimeSummary, FremRealisation, FremRealisationCovariate,
    IndicatorState, IndicatorSummary, IndividualEffectProvenance, MetricCertificate, MetricOutput,
    MetricProvenance, MetricResult, MetricSensitivity, MetricStatus,
    ParameterUncertaintyProvenance, PopulationSummary, RateInterval, RealisationResult,
    RngProvenance, SensitivityStatus, SeriesPoint, SeriesPointSummary, SeriesProvenance,
    SteadyStateEvidence, DERIVED_METRIC_REPORT_SCHEMA,
};
pub use request::{
    BoundaryConvention, BurnInPolicy, CensoringPolicy, ChangeDirection, Comparison,
    CompositeTarget, ConditionSpec, CrossingDirection, DerivedMetricRequest, Detection,
    EndpointTarget, EventDefinition, EventSide, IncompleteWindowPolicy, IndividualEffectSource,
    IntegrationMethod, IntervalMethod, IntervalSpec, MetricKind, MetricSpec, MetricTarget,
    NumericsPolicy, ObservationCensoring, OutputKind, PeriodicRegimen, PopulationSpec,
    PrevalentConvention, ReferenceSpec, Refractory, RefractoryAnchor, RegimenAction,
    SampleInterpolation, Scale, ScoreMonteCarlo, SeriesSpec, SeriesTransform, SummarySpec,
    TiePolicy, TrajectorySpec, Window, WindowAlignment, DERIVED_METRIC_REQUEST_SCHEMA,
    DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1, DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3,
};
