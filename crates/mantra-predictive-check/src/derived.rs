//! Derived-metric VPCs (issue #87, slice 3; `docs/vpc.md`, "Derived-metric checks"): series and
//! metrics declared in the derived-metric vocabulary (`docs/derived-metrics.md`) are computed on
//! each observed subject's recorded visits and on the same visits in every replicate, by the
//! derived-metric engine's own sampled reduction
//! (`mantra_engine::derived_metrics::sampled_profile::metrics_on_visits`), then compared view by
//! view:
//!
//! * `series`: a declared series (change from baseline, percent change, a moving average) at each
//!   visit, as an ordinary VPC of its quantiles (the continuous check's binning, binless smoothing
//!   and strata);
//! * `incidence`: event times (first attainment, sustained attainment, time to condition, the
//!   first counted episode under hysteresis and a minimum dwell), a model's own time-to-event
//!   endpoint, or the first of several, as cumulative incidence: Kaplan–Meier for one cause,
//!   Aalen–Johansen for competing causes (`incidence.rs`);
//! * `proportion`: an indicator (a responder: a condition at, at any or at all assessments), the
//!   share of subjects meeting it;
//! * `distribution`: a scalar, time, fraction or count per subject (Cmax, AUC, time above a
//!   threshold, episode count), its quantiles over subjects;
//! * `comparison` (issue #486): the same numbers, each subject's among its own simulations and
//!   each population statistic among the replicates' (`comparison.rs`, which the NCA check shares).
//!
//! A visit is a record observed or censored at a limit (missing and excluded records are not
//! visits on either side); a censored visit is known to lie beyond its limit. A time-to-event
//! endpoint named in `follow_up_ends_at` (death, dropout) ends a subject's follow-up at its event:
//! no visit after it is read, observed or simulated, and an event a metric could no longer see is
//! censored there. The simulation is of the observed design, so a simulated subject has the
//! observed subject's visits and no others.

use crate::comparison::{ComparisonRules, KeyedReadings, Reading, Statistic, UnitKey};
use crate::incidence::{
    aalen_johansen, at_risk_pairs, earliest, incidence_at, Estimator, EventPoint, EventStratum,
    IncidencePoint, Outcome, OutcomeCounts, PrevalentShare, RuleOutcome,
};
use crate::records::{simulated_value, CheckRecord, EventTime, RecordKey, SimulatedValue};
use crate::vpc::{
    digest, quantile_of, sorted, Binning, Correction, FailurePolicy, Stratify, VpcRequest,
    VpcSummary, XVariable, VPC_REQUEST_SCHEMA,
};
use mantra_data::SubjectEvents;
use mantra_engine::derived_metrics::request::OutputKind;
use mantra_engine::derived_metrics::sampled_profile::{
    self as sampled, EventTimeObservation, IndicatorState, MetricKind, MetricOutput, MetricResult,
    MetricSpec, NumericsPolicy, SampleInterpolation, SeriesSpec, VisitValue,
};
use mantra_engine::{PredictionRecordState, SimulatedRecord, SimulationReport};
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DERIVED_METRIC_VPC_REQUEST_SCHEMA: &str = "mantra.derived-metric-vpc-request/v1alpha1";
/// The issue #422 version: `v1alpha1` plus composite scores (`scores`). Only a request that
/// declares one needs it, so every other request keeps its version.
pub const DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2: &str =
    "mantra.derived-metric-vpc-request/v1alpha2";
/// The issue #486 version: `v1alpha2` plus the `comparison` view. Only a request with one needs it.
pub const DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3: &str =
    "mantra.derived-metric-vpc-request/v1alpha3";
pub const DERIVED_METRIC_VPC_SUMMARY_SCHEMA: &str = "mantra.derived-metric-vpc-summary/v1alpha1";
/// The version of a summary with a `comparison` view (issue #486); any other keeps `v1alpha1`.
pub const DERIVED_METRIC_VPC_SUMMARY_SCHEMA_V1ALPHA2: &str =
    "mantra.derived-metric-vpc-summary/v1alpha2";

/// Whether `schema` is a version of the derived-metric VPC summary this crate reads.
pub fn is_summary_schema(schema: &str) -> bool {
    [
        DERIVED_METRIC_VPC_SUMMARY_SCHEMA,
        DERIVED_METRIC_VPC_SUMMARY_SCHEMA_V1ALPHA2,
    ]
    .contains(&schema)
}

/// The series and metrics derived from one endpoint's visits, in the derived-metric vocabulary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointMetrics {
    /// The endpoint whose visits the series and metrics are computed on, each endpoint once;
    /// continuous or discrete, a time-to-event endpoint refused.
    pub endpoint: String,
    /// Declared series (`docs/derived-metrics.md`); a reference is an `observed_schedule_value`, a
    /// declared covariate or a declared series, never a `trajectory_value`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesSpec>,
    /// Metric ids are unique over the whole request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<MetricSpec>,
    /// How an integral, crossing or duration is read between visits.
    pub interpolation: SampleInterpolation,
    /// A limit simulated values below are censored at, as the observed records' are (a planned
    /// design's records carry no limits of their own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_lloq: Option<f64>,
}

/// Where an incidence view's event comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventSource {
    /// A derived event-time metric (`first_attainment`, `first_sustained_attainment`,
    /// `time_to_condition`), or the start of the first counted episode of an `episodes` metric.
    Metric {
        /// The id of a declared `first_attainment`, `first_sustained_attainment`,
        /// `time_to_condition` or `episodes` metric; interval detection is refused.
        metric: String,
    },
    /// A time-to-event endpoint of the model, one record per subject: its value is the event
    /// time, and a record censored above its limit is right-censored there.
    EndpointEventTime {
        /// The model's time-to-event endpoint, one record per subject.
        endpoint: String,
    },
    /// The earliest of several events (a composite): the earliest event time, right-censored at
    /// the earliest censoring where that comes first.
    FirstOf {
        /// The events composed, at least two.
        sources: Vec<EventSource>,
    },
}

/// An event and the name its incidence is reported under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedEvent {
    /// The name the cause's incidence is reported under, unique within its view.
    pub name: String,
    pub source: EventSource,
}

/// How a derived quantity is compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum View {
    /// A declared series of `endpoint` (the endpoint's own values where absent) at every visit, as
    /// a VPC of its quantiles over x.
    Series {
        /// The view's name, unique over the request: the summary's `endpoint`, and what
        /// `plot vpc --view` selects.
        name: String,
        /// One of the `derived` endpoints.
        endpoint: String,
        /// A series declared for `endpoint`; absent, the endpoint's own values, which keep their
        /// censoring at the endpoint group's `simulated_lloq`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        series: Option<String>,
        /// The x axis: `time`, or `time_after_dose` (a record with no dose at or before it is
        /// excluded by name).
        x: XVariable,
        binning: Binning,
        /// The percentiles compared, in (0, 1).
        quantiles: Vec<f64>,
        /// Fewer records in a bin leave its percentiles undefined; at least one.
        minimum_records: usize,
    },
    /// The cumulative incidence of `event`, against `competing` events where declared, read at
    /// `times`.
    Incidence {
        /// The view's name, unique over the request; what `plot vpc --view` selects.
        name: String,
        event: NamedEvent,
        /// Competing events, each its own cause by Aalen-Johansen, never `1 - KM` with the others
        /// censored; absent, the event's incidence is Kaplan-Meier, `1 - S`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        competing: Vec<NamedEvent>,
        /// The times the incidence is read at, one or more, finite and strictly increasing.
        times: Vec<f64>,
        /// Outcomes beyond it are censored at it, observed and simulated alike.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administrative_censoring: Option<f64>,
    },
    /// The share of subjects whose indicator `metric` holds, of those it is decided for.
    Proportion {
        /// The view's name, unique over the request; what `plot vpc --view` selects.
        name: String,
        /// The id of a declared indicator metric (`condition_at_time`, `any_condition`,
        /// `all_condition`); undecided and failed subjects are counted.
        metric: String,
    },
    /// The quantiles over subjects of a scalar, time, fraction or count `metric`.
    Distribution {
        /// The view's name, unique over the request; what `plot vpc --view` selects.
        name: String,
        /// The id of a declared scalar, time, fraction or count metric; subjects without a
        /// value are counted.
        metric: String,
        /// The quantiles over subjects compared, in (0, 1).
        quantiles: Vec<f64>,
    },
    /// Where each subject's `metric` falls among its own simulated values, and where each
    /// statistic over subjects falls among the replicates' (`v1alpha3`, issue #486).
    Comparison {
        /// The view's name, unique over the request; what `plot vpc --view` selects.
        name: String,
        /// The id of a declared scalar, time, fraction or count metric.
        metric: String,
        /// The statistics over subjects compared, each once. A geometric mean is refused for a
        /// time, and undefined where a value is not positive.
        statistics: Vec<Statistic>,
        /// Fewer subjects with a value leave a side's statistic undefined; at least one.
        minimum_subjects: usize,
    },
}

impl View {
    pub fn name(&self) -> &str {
        match self {
            Self::Series { name, .. }
            | Self::Incidence { name, .. }
            | Self::Proportion { name, .. }
            | Self::Distribution { name, .. }
            | Self::Comparison { name, .. } => name,
        }
    }
}

/// `mantra.derived-metric-vpc-request/v1alpha3` and the versions it extends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra derived-metric VPC request")]
pub struct DerivedMetricVpcRequest {
    /// `mantra.derived-metric-vpc-request/v1alpha3`, `v1alpha2` with no `comparison` view, or
    /// `v1alpha1` with no `scores` either.
    pub schema_version: String,
    /// Composite item scores (`v1alpha2`, issue #422): each one's id may be named as a
    /// `derived` endpoint, whose visits are then its assessments, observed and in each replicate,
    /// scored from the items' own records (a non-evaluable assessment is a missing visit, counted
    /// as one).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scores: Vec<mantra_model::score_definition::ScoreDefinition>,
    /// What is derived from each endpoint's visits.
    pub derived: Vec<EndpointMetrics>,
    /// The comparisons made, one or more, each named once: a series VPC, a cumulative
    /// incidence, a proportion of subjects or a distribution over subjects.
    pub views: Vec<View>,
    /// Time-to-event endpoints whose event ends a subject's follow-up (death, dropout).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub follow_up_ends_at: Vec<String>,
    pub quantile_type: QuantileType,
    /// The level of each replicate interval.
    pub interval: f64,
    /// Strata by a subject's baseline covariate, reported in the declaration's order; absent,
    /// every subject is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// The subjects compared, by baseline covariate conditions alone: the metrics are read from
    /// the record times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<crate::selection::RecordSelection>,
    /// The derived-metric numerical policy; its default where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerics: Option<NumericsPolicy>,
    /// What the simulations assume of visits, follow-up and dropout, printed on the figure.
    /// Required.
    pub design_assumptions: String,
    /// What an absent simulated subject-replicate does: `keep_in_denominator` counts it,
    /// `refuse` refuses the check.
    pub failure_policy: FailurePolicy,
}

/// What a metric's output kind is, where the request declares it.
fn metric_kind<'a>(request: &'a DerivedMetricVpcRequest, id: &str) -> Option<&'a MetricKind> {
    request
        .derived
        .iter()
        .flat_map(|g| &g.metrics)
        .find(|m| m.id == id)
        .map(|m| &m.kind)
}

fn source_problems(
    request: &DerivedMetricVpcRequest,
    source: &EventSource,
    at: &str,
    out: &mut Vec<String>,
) {
    match source {
        EventSource::Metric { metric } => match metric_kind(request, metric) {
            None => out.push(format!("{at}: no metric `{metric}` is declared")),
            Some(
                MetricKind::FirstAttainment { detection, .. }
                | MetricKind::FirstSustainedAttainment { detection, .. }
                | MetricKind::TimeToCondition { detection, .. }
                | MetricKind::Episodes { detection, .. },
            ) => {
                if *detection == Some(sampled::Detection::Interval) {
                    out.push(format!(
                        "{at}: `{metric}` declares interval detection, which makes every event time \
                         interval-censored; its incidence needs a Turnbull estimator this check does not \
                         compute (declare visit_time or linear_interpolation)"
                    ));
                }
            }
            Some(_) => out.push(format!(
                "{at}: `{metric}` is not an event: an incidence reads first_attainment, \
                 first_sustained_attainment, time_to_condition or episodes"
            )),
        },
        EventSource::EndpointEventTime { endpoint } => {
            if endpoint.trim().is_empty() {
                out.push(format!("{at}.endpoint: name an endpoint"));
            }
        }
        EventSource::FirstOf { sources } => {
            if sources.len() < 2 {
                out.push(format!(
                    "{at}.sources: a first-of composite of at least two"
                ));
            }
            for (i, s) in sources.iter().enumerate() {
                source_problems(request, s, &format!("{at}.sources[{i}]"), out);
            }
        }
    }
}

fn increasing(times: &[f64]) -> bool {
    !times.is_empty()
        && times.iter().all(|t| t.is_finite())
        && times
            .windows(2)
            .all(|w| w[1].partial_cmp(&w[0]) == Some(std::cmp::Ordering::Greater))
}

impl DerivedMetricVpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let version = self.schema_version.as_str();
        if ![
            DERIVED_METRIC_VPC_REQUEST_SCHEMA,
            DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2,
            DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3,
        ]
        .contains(&version)
        {
            out.push(format!(
                "schema_version: expected {DERIVED_METRIC_VPC_REQUEST_SCHEMA}, \
                 {DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2} or \
                 {DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3}, found {version}"
            ));
        }
        if !self.scores.is_empty() && version == DERIVED_METRIC_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "scores: composite scores are a {DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2} field"
            ));
        }
        let mut score_ids = BTreeSet::new();
        for (i, score) in self.scores.iter().enumerate() {
            if !score_ids.insert(score.id.0.as_str()) {
                out.push(format!(
                    "scores[{i}].id: `{}` is declared twice",
                    score.id.0
                ));
            }
        }
        if self.derived.is_empty() {
            out.push("derived: declare what is derived from at least one endpoint".into());
        }
        let mut endpoints = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for (i, group) in self.derived.iter().enumerate() {
            if !endpoints.insert(group.endpoint.as_str()) {
                out.push(format!(
                    "derived[{i}].endpoint: `{}` is declared twice",
                    group.endpoint
                ));
            }
            for m in &group.metrics {
                if !ids.insert(m.id.as_str()) {
                    out.push(format!("derived[{i}]: metric `{}` is declared twice", m.id));
                }
            }
            if let Err(e) = sampled::resolve_on_visits(&group.series, &group.metrics) {
                out.push(format!("derived[{i}] (`{}`): {e}", group.endpoint));
            }
        }
        if self.views.is_empty() {
            out.push("views: at least one".into());
        }
        let mut names = BTreeSet::new();
        for (i, view) in self.views.iter().enumerate() {
            let at = format!("views[{i}]");
            if view.name().trim().is_empty() {
                out.push(format!("{at}.name: name the view"));
            } else if !names.insert(view.name()) {
                out.push(format!("{at}.name: `{}` is named twice", view.name()));
            }
            match view {
                View::Series {
                    endpoint, series, ..
                } => match self.derived.iter().find(|g| g.endpoint == *endpoint) {
                    None => out.push(format!(
                        "{at}.endpoint: `{endpoint}` is not one of the derived endpoints"
                    )),
                    Some(group) => {
                        if let Some(s) = series {
                            if !group.series.iter().any(|d| d.id == *s) {
                                out.push(format!(
                                    "{at}.series: `{s}` is not declared for `{endpoint}`"
                                ));
                            }
                        }
                        let request = self.series_request(view).expect("a series view");
                        out.extend(
                            request
                                .problems()
                                .into_iter()
                                .filter(|p| !p.starts_with("schema_version"))
                                .map(|p| format!("{at}: {p}")),
                        );
                    }
                },
                View::Incidence {
                    event,
                    competing,
                    times,
                    administrative_censoring,
                    ..
                } => {
                    let mut causes = BTreeSet::new();
                    for (j, named) in std::iter::once(event).chain(competing).enumerate() {
                        let where_ = if j == 0 {
                            format!("{at}.event")
                        } else {
                            format!("{at}.competing[{}]", j - 1)
                        };
                        if named.name.trim().is_empty() {
                            out.push(format!("{where_}.name: name the event"));
                        } else if !causes.insert(named.name.as_str()) {
                            out.push(format!("{where_}.name: `{}` is named twice", named.name));
                        }
                        source_problems(self, &named.source, &format!("{where_}.source"), &mut out);
                    }
                    if !increasing(times) {
                        out.push(format!(
                            "{at}.times: one or more strictly increasing finite times"
                        ));
                    }
                    if administrative_censoring.is_some_and(|c| !c.is_finite()) {
                        out.push(format!("{at}.administrative_censoring: not a finite time"));
                    }
                }
                View::Proportion { metric, .. } => match metric_kind(self, metric) {
                    None => out.push(format!("{at}.metric: no metric `{metric}` is declared")),
                    Some(kind) if kind.output_kind() != OutputKind::Indicator => out.push(format!(
                        "{at}.metric: `{metric}` is not an indicator (a proportion reads \
                         condition_at_time, any_condition or all_condition)"
                    )),
                    Some(_) => {}
                },
                View::Distribution {
                    metric, quantiles, ..
                } => {
                    match metric_kind(self, metric) {
                        None => out.push(format!("{at}.metric: no metric `{metric}` is declared")),
                        Some(kind)
                            if !matches!(
                                kind.output_kind(),
                                OutputKind::Scalar
                                    | OutputKind::Time
                                    | OutputKind::Fraction
                                    | OutputKind::Count
                            ) =>
                        {
                            out.push(format!(
                                "{at}.metric: `{metric}` is not a scalar, time, fraction or count \
                                 (an event time is an incidence, an indicator a proportion, a \
                                 series a series view)"
                            ))
                        }
                        Some(_) => {}
                    }
                    if quantiles.is_empty() || quantiles.iter().any(|p| !(*p > 0.0 && *p < 1.0)) {
                        out.push(format!("{at}.quantiles: one or more in (0, 1)"));
                    }
                }
                View::Comparison {
                    metric,
                    statistics,
                    minimum_subjects,
                    ..
                } => {
                    if version != DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3 {
                        out.push(format!(
                            "{at}: a comparison view is a \
                             {DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3} view"
                        ));
                    }
                    let output = metric_kind(self, metric).map(MetricKind::output_kind);
                    match output {
                        None => out.push(format!("{at}.metric: no metric `{metric}` is declared")),
                        Some(
                            OutputKind::Scalar
                            | OutputKind::Time
                            | OutputKind::Fraction
                            | OutputKind::Count,
                        ) => {}
                        Some(_) => out.push(format!(
                            "{at}.metric: `{metric}` is not a scalar, time, fraction or count (an \
                             event time is an incidence, an indicator a proportion, a series a \
                             series view)"
                        )),
                    }
                    if statistics.is_empty() {
                        out.push(format!("{at}.statistics: at least one"));
                    }
                    for (j, s) in statistics.iter().enumerate() {
                        if statistics[..j].contains(s) {
                            out.push(format!(
                                "{at}.statistics[{j}]: `{}` is named twice",
                                s.label()
                            ));
                        }
                        match s {
                            Statistic::Quantile { probability }
                                if !(*probability > 0.0 && *probability < 1.0) =>
                            {
                                out.push(format!(
                                    "{at}.statistics[{j}].probability: {probability} is not in (0, 1)"
                                ));
                            }
                            Statistic::GeometricMean if output == Some(OutputKind::Time) => {
                                out.push(format!(
                                    "{at}.statistics[{j}]: `{metric}` is a time, whose geometric \
                                     mean is not formed"
                                ));
                            }
                            Statistic::Quantile { .. }
                            | Statistic::Mean
                            | Statistic::GeometricMean => {}
                        }
                    }
                    if *minimum_subjects == 0 {
                        out.push(format!("{at}.minimum_subjects: at least one"));
                    }
                }
            }
        }
        for e in self.read_both_ways() {
            out.push(format!(
                "`{e}` is read both as visits (derived metrics) and as an event time; an endpoint is one \
                 or the other"
            ));
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.design_assumptions.trim().is_empty() {
            out.push(
                "design_assumptions: say what the simulations assume of visits, follow-up and dropout"
                    .into(),
            );
        }
        if let Some(select) = &self.select {
            if select.reads_record_times() {
                out.push(
                    "select: a derived-metric check selects subjects by baseline covariates only; the \
                     metrics are read from the record times, so a time window or dose number would \
                     select on what is compared"
                        .into(),
                );
            }
            out.extend(select.problems("select"));
        }
        out
    }

    /// The continuous VPC request a series view is summarized under.
    pub fn series_request(&self, view: &View) -> Option<VpcRequest> {
        let View::Series {
            name,
            endpoint,
            series,
            x,
            binning,
            quantiles,
            minimum_records,
        } = view
        else {
            return None;
        };
        // A series of the endpoint's own values keeps their censoring, at the limit the endpoint's
        // simulated values are censored at; a derived series is known or unknown, never censored.
        let simulated_lloq = series
            .is_none()
            .then(|| {
                self.derived
                    .iter()
                    .find(|g| g.endpoint == *endpoint)
                    .and_then(|g| g.simulated_lloq)
            })
            .flatten();
        Some(VpcRequest {
            schema_version: VPC_REQUEST_SCHEMA.into(),
            endpoint: Some(name.clone()),
            x: *x,
            binning: binning.clone(),
            quantiles: quantiles.clone(),
            quantile_type: self.quantile_type,
            interval: self.interval,
            stratify: self.stratify.clone(),
            select: None,
            correction: Correction::None,
            reference_prediction: None,
            simulated_lloq,
            minimum_records: *minimum_records,
            design_assumptions: self.design_assumptions.clone(),
            failure_policy: self.failure_policy,
        })
    }

    /// Every endpoint the request reads, with whether as an event time.
    pub fn endpoints(&self) -> Vec<(String, bool)> {
        fn walk(source: &EventSource, out: &mut Vec<(String, bool)>) {
            match source {
                EventSource::EndpointEventTime { endpoint } => out.push((endpoint.clone(), true)),
                EventSource::FirstOf { sources } => sources.iter().for_each(|s| walk(s, out)),
                EventSource::Metric { .. } => {}
            }
        }
        let mut all: Vec<(String, bool)> = self
            .derived
            .iter()
            .map(|g| (g.endpoint.clone(), false))
            .collect();
        for view in &self.views {
            if let View::Incidence {
                event, competing, ..
            } = view
            {
                for named in std::iter::once(event).chain(competing) {
                    walk(&named.source, &mut all);
                }
            }
        }
        all.extend(self.follow_up_ends_at.iter().map(|e| (e.clone(), true)));
        let mut out: Vec<(String, bool)> = Vec::new();
        for e in all {
            if !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }

    /// Endpoints read both as visits (derived metrics) and as an event time.
    fn read_both_ways(&self) -> Vec<String> {
        let all = self.endpoints();
        all.iter()
            .filter(|(e, as_time)| !*as_time && all.contains(&(e.clone(), true)))
            .map(|(e, _)| e.clone())
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// One subject on one side
// ---------------------------------------------------------------------------------------------

/// A metric's result for one subject on one side: the engine's, or why it could not run.
#[derive(Debug, Clone, PartialEq)]
enum Computed {
    Result(Box<MetricResult>),
    Failed(String),
}

impl Computed {
    fn status(&self) -> String {
        match self {
            Self::Failed(_) => "failed".into(),
            Self::Result(r) => serde_json::to_value(r.status)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| format!("{:?}", r.status)),
        }
    }

    fn output(&self) -> Option<&MetricOutput> {
        match self {
            Self::Result(r) => r.output.as_ref(),
            Self::Failed(_) => None,
        }
    }
}

/// A series view's value at a visit. The endpoint's own values keep their censoring, which both
/// sides of the series VPC then treat alike; a derived value is known or not (issue #324: a censored
/// value was read as unknown on the observed side and as a failed simulation on the simulated one).
#[derive(Debug, Clone, Copy, PartialEq)]
enum SeriesValue {
    Known(f64),
    Below(f64),
    Above(f64),
    /// A derived value its visit or reference leaves unknown.
    Unknown,
}

/// Everything the views read of one subject on one side.
#[derive(Debug, Clone, Default)]
struct SubjectSide {
    /// A failed subject simulation left a value the request reads absent.
    absent: bool,
    metrics: BTreeMap<String, Computed>,
    /// Per series view: each visit read (time, source row) with its value.
    series: BTreeMap<String, Vec<(f64, usize, SeriesValue)>>,
    event_times: BTreeMap<String, EventTime>,
    /// Where a terminal event ended follow-up.
    end: Option<f64>,
    /// Whether a visit after `end` went unread.
    cut: bool,
    /// Per endpoint: the visits read.
    visits: BTreeMap<String, Vec<(f64, VisitValue)>>,
}

/// The visits of each endpoint (records observed or censored at a limit, in time order) and the
/// record of each event-time endpoint, of one subject.
struct SubjectDesign<'a> {
    visits: BTreeMap<String, Vec<&'a CheckRecord>>,
    event_times: BTreeMap<String, &'a CheckRecord>,
}

fn where_(r: &CheckRecord) -> String {
    format!("subject {} source row {}", r.subject, r.source_row)
}

fn observed_visit(r: &CheckRecord) -> Result<VisitValue, String> {
    match (r.state, r.value, r.lloq, r.uloq) {
        (PredictionRecordState::Observed, Some(v), _, _) => Ok(VisitValue::Known(v)),
        (PredictionRecordState::Censored, _, Some(l), None) => Ok(VisitValue::Below(l)),
        (PredictionRecordState::Censored, _, None, Some(u)) => Ok(VisitValue::Above(u)),
        _ => Err(format!(
            "{}: a visit censored between two limits (or with no value) has no derived value here",
            where_(r)
        )),
    }
}

fn sim_where(r: &SimulatedRecord) -> String {
    format!(
        "subject {} source row {} in replicate {}",
        r.subject.0, r.source_row, r.replicate
    )
}

/// A simulated visit's value; `None` where it is absent. `lloq` is the endpoint's declared limit.
fn simulated_visit(r: &SimulatedRecord, lloq: Option<f64>) -> Result<Option<VisitValue>, String> {
    Ok(match simulated_value(r) {
        SimulatedValue::Value(v) if lloq.is_some_and(|l| v < l) => {
            Some(VisitValue::Below(lloq.expect("checked")))
        }
        SimulatedValue::Value(v) => Some(VisitValue::Known(v)),
        SimulatedValue::Censored => match r.lloq {
            Some(l) => Some(VisitValue::Below(l)),
            None => {
                return Err(format!(
                    "{}: drawn below a limit the record does not have",
                    sim_where(r)
                ))
            }
        },
        SimulatedValue::CensoredAbove => Some(VisitValue::Above(r.uloq.expect("censored above"))),
        SimulatedValue::CensoredAt(limit) => Some(VisitValue::Above(limit)),
        SimulatedValue::Absent | SimulatedValue::Unfollowed | SimulatedValue::Undefined => None,
    })
}

fn observed_event_time(r: &CheckRecord) -> Result<EventTime, String> {
    crate::records::observed_event_time(r)?
        .ok_or_else(|| format!("{}: a {:?} record holds no event time", where_(r), r.state))
}

fn simulated_event_time(r: &SimulatedRecord) -> Result<EventTime, String> {
    crate::records::simulated_event_time(simulated_value(r), r.uloq)
        .map_err(|e| format!("{}: {e}", sim_where(r)))?
        .ok_or_else(|| {
            format!(
                "the simulated event time of {} is censored below a limit, which has no treatment here",
                sim_where(r)
            )
        })
}

/// What one side of one subject reads: visits per endpoint and event times, before follow-up is
/// applied; `None` visits are absent.
type Raw = (
    BTreeMap<String, Vec<(f64, usize, Option<VisitValue>)>>,
    BTreeMap<String, EventTime>,
);

/// The computation shared by every side: follow-up, then each metric, then each series view.
struct Context<'a> {
    request: &'a DerivedMetricVpcRequest,
    resolved: Vec<Vec<MetricSpec>>,
    numerics: NumericsPolicy,
}

impl Context<'_> {
    fn side(&self, scenario: &SubjectEvents, doses: &[f64], raw: Raw) -> SubjectSide {
        let (visits, event_times) = raw;
        let mut side = SubjectSide {
            event_times,
            ..SubjectSide::default()
        };
        if side.event_times.values().any(|v| *v == EventTime::Absent) {
            side.absent = true;
            return side;
        }
        side.end = self
            .request
            .follow_up_ends_at
            .iter()
            .filter_map(|e| match side.event_times.get(e) {
                Some(EventTime::Event(t)) => Some(*t),
                _ => None,
            })
            .fold(None, |m: Option<f64>, t| Some(m.map_or(t, |m| m.min(t))));
        // No visit after the end is read, so only one before it can be absent.
        if visits
            .values()
            .flatten()
            .any(|(t, _, v)| v.is_none() && side.end.is_none_or(|e| *t <= e))
        {
            side.absent = true;
            return side;
        }
        let mut rows: BTreeMap<String, Vec<(f64, usize, VisitValue)>> = BTreeMap::new();
        for (endpoint, list) in visits {
            let kept: Vec<(f64, usize, VisitValue)> = list
                .into_iter()
                .filter(|(t, _, _)| {
                    let keep = side.end.is_none_or(|e| *t <= e);
                    if !keep {
                        side.cut = true;
                    }
                    keep
                })
                .map(|(t, r, v)| (t, r, v.expect("present")))
                .collect();
            rows.insert(endpoint, kept);
        }
        for (g, group) in self.request.derived.iter().enumerate() {
            let list = rows.get(&group.endpoint).cloned().unwrap_or_default();
            let visits: Vec<(f64, VisitValue)> = list.iter().map(|(t, _, v)| (*t, *v)).collect();
            side.visits.insert(group.endpoint.clone(), visits.clone());
            for metric in &self.resolved[g] {
                let computed = if visits.is_empty() {
                    Computed::Failed(format!("no visit of `{}`", group.endpoint))
                } else {
                    match sampled::metrics_on_visits(
                        scenario,
                        &visits,
                        &group.series,
                        std::slice::from_ref(metric),
                        group.interpolation,
                        &self.numerics,
                        doses,
                    ) {
                        Ok(mut results) => Computed::Result(Box::new(results.remove(0))),
                        Err(e) => Computed::Failed(e.to_string()),
                    }
                };
                side.metrics.insert(metric.id.clone(), computed);
            }
            for view in &self.request.views {
                let View::Series {
                    name,
                    endpoint,
                    series,
                    ..
                } = view
                else {
                    continue;
                };
                if *endpoint != group.endpoint || visits.is_empty() {
                    continue;
                }
                let values: Vec<SeriesValue> = match series {
                    None => visits
                        .iter()
                        .map(|(_, v)| match v {
                            VisitValue::Known(x) => SeriesValue::Known(*x),
                            VisitValue::Below(l) => SeriesValue::Below(*l),
                            VisitValue::Above(u) => SeriesValue::Above(*u),
                        })
                        .collect(),
                    Some(id) => {
                        let spec = MetricSpec {
                            id: format!("{name}:values"),
                            series: Some(id.clone()),
                            kind: MetricKind::SeriesValues {
                                times: visits.iter().map(|(t, _)| *t).collect(),
                                event_side: None,
                            },
                        };
                        match sampled::metrics_on_visits(
                            scenario,
                            &visits,
                            &group.series,
                            &[spec],
                            group.interpolation,
                            &self.numerics,
                            doses,
                        ) {
                            Ok(results) => match &results[0].output {
                                Some(MetricOutput::TimeSeries { points }) => points
                                    .iter()
                                    .map(|p| {
                                        p.value.map_or(SeriesValue::Unknown, SeriesValue::Known)
                                    })
                                    .collect(),
                                _ => vec![SeriesValue::Unknown; visits.len()],
                            },
                            Err(_) => vec![SeriesValue::Unknown; visits.len()],
                        }
                    }
                };
                side.series.insert(
                    name.clone(),
                    list.iter()
                        .zip(values)
                        .map(|((t, r, _), v)| (*t, *r, v))
                        .collect(),
                );
            }
        }
        side
    }
}

/// Whether every visit of a condition on an endpoint's own values settles it (a censored value
/// on the threshold's far side does not); a condition on a derived series counts only known
/// values as settled.
fn settled(kind: &MetricKind, visits: &[(f64, VisitValue)]) -> bool {
    let Some(condition) = kind.condition() else {
        return false;
    };
    if condition.series.is_some() {
        return visits
            .iter()
            .all(|(_, v)| matches!(v, VisitValue::Known(_)));
    }
    let exit = match kind {
        MetricKind::Episodes {
            events: Some(events),
            ..
        } => events.exit_threshold.unwrap_or(condition.threshold),
        _ => condition.threshold,
    };
    visits.iter().all(|(_, v)| {
        v.state(condition.comparison, condition.threshold) != IndicatorState::Unknown
            && v.state(condition.comparison, exit) != IndicatorState::Unknown
    })
}

fn group_of<'a>(request: &'a DerivedMetricVpcRequest, metric: &str) -> &'a EndpointMetrics {
    request
        .derived
        .iter()
        .find(|g| g.metrics.iter().any(|m| m.id == metric))
        .expect("validated")
}

fn event_of(
    request: &DerivedMetricVpcRequest,
    source: &EventSource,
    side: &SubjectSide,
) -> RuleOutcome {
    if side.absent {
        return RuleOutcome::Absent;
    }
    match source {
        EventSource::EndpointEventTime { endpoint } => match side.event_times.get(endpoint) {
            Some(EventTime::Event(t)) => RuleOutcome::Event(*t),
            Some(EventTime::Censored(t)) => RuleOutcome::Censored(*t),
            _ => RuleOutcome::Absent,
        },
        EventSource::FirstOf { sources } => {
            let outcomes: Vec<RuleOutcome> =
                sources.iter().map(|s| event_of(request, s, side)).collect();
            match earliest(&outcomes) {
                Outcome::Event { time, .. } => RuleOutcome::Event(time),
                Outcome::Censored { time } => RuleOutcome::Censored(time),
                Outcome::Prevalent => RuleOutcome::Prevalent,
                Outcome::Indeterminate { reason } => RuleOutcome::Indeterminate(reason),
                Outcome::Absent => RuleOutcome::Absent,
            }
        }
        EventSource::Metric { metric } => {
            let computed = &side.metrics[metric];
            let kind = metric_kind(request, metric).expect("validated");
            let group = group_of(request, metric);
            let visits = &side.visits[&group.endpoint];
            if let (true, Some(end)) = (visits.is_empty(), side.end) {
                // Follow-up ended before the endpoint's first visit: no visit can show the event.
                return RuleOutcome::Censored(end);
            }
            let outcome = match computed.output() {
                Some(MetricOutput::EventTime {
                    observation,
                    origin,
                    ..
                }) => match observation {
                    EventTimeObservation::ExactEvent { time }
                    | EventTimeObservation::DetectedAtVisit { time }
                    | EventTimeObservation::Interpolated { time } => {
                        RuleOutcome::Event(origin + time)
                    }
                    EventTimeObservation::RightCensored { time } => {
                        RuleOutcome::Censored(origin + time)
                    }
                    EventTimeObservation::AlreadyMetAtStart => RuleOutcome::Prevalent,
                    EventTimeObservation::IntervalCensored { .. } => RuleOutcome::Indeterminate(
                        format!("{metric}: interval-censored (a censored visit before the event)"),
                    ),
                    EventTimeObservation::LeftCensored { .. } => {
                        RuleOutcome::Indeterminate(format!(
                            "{metric}: whether the condition held at the first visit is unknown"
                        ))
                    }
                },
                Some(MetricOutput::Episodes { episodes, .. }) => match episodes.first() {
                    None => RuleOutcome::Censored(visits.last().map_or(0.0, |v| v.0)),
                    Some(e) if e.counted => RuleOutcome::Event(e.start),
                    Some(e) if e.prevalent => RuleOutcome::Prevalent,
                    // Still going at the last visit and shorter than the dwell: unconfirmed.
                    Some(e) => RuleOutcome::Censored(e.start),
                },
                _ => RuleOutcome::Indeterminate(format!("{metric}: {}", computed.status())),
            };
            // Follow-up ended by a terminal event: no visit after it can show the event, so where
            // every visit read settles the condition, the event is censored there.
            match (outcome, side.end) {
                (RuleOutcome::Censored(_), Some(end)) if settled(kind, visits) => {
                    RuleOutcome::Censored(end)
                }
                (o, _) => o,
            }
        }
    }
}

fn subject_outcome(
    request: &DerivedMetricVpcRequest,
    causes: &[&NamedEvent],
    administrative: Option<f64>,
    side: &SubjectSide,
) -> Outcome {
    let outcomes: Vec<RuleOutcome> = causes
        .iter()
        .map(|c| event_of(request, &c.source, side))
        .collect();
    match (earliest(&outcomes), administrative) {
        (Outcome::Event { time, .. } | Outcome::Censored { time }, Some(c)) if time > c => {
            Outcome::Censored { time: c }
        }
        (o, _) => o,
    }
}

// ---------------------------------------------------------------------------------------------
// Summaries
// ---------------------------------------------------------------------------------------------

/// A metric's results over subjects, by status (`failed` where it could not run), with the reason
/// a failure gave first.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatusCounts {
    pub observed: BTreeMap<String, usize>,
    /// Over every replicate.
    pub simulated: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricStatuses {
    pub metric: String,
    pub endpoint: String,
    pub statuses: StatusCounts,
}

/// The observed statistic and the replicates' median and interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Compared {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates whose statistic is defined.
    pub defined_replicates: usize,
}

fn compared(
    observed: Option<f64>,
    replicates: Vec<f64>,
    request: &DerivedMetricVpcRequest,
) -> Compared {
    let lower_p = (1.0 - request.interval) / 2.0;
    let reps = sorted(replicates);
    Compared {
        observed,
        median: quantile_of(&reps, 0.5, request.quantile_type),
        lower: quantile_of(&reps, lower_p, request.quantile_type),
        upper: quantile_of(&reps, 1.0 - lower_p, request.quantile_type),
        defined_replicates: reps.len(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProportionStratum {
    pub name: String,
    /// Observed subjects for whom the indicator holds, does not, and is unknown or not computed.
    pub held: usize,
    pub not_held: usize,
    pub undecided: usize,
    /// The share holding of those decided.
    pub proportion: Compared,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantilePoint {
    pub p: f64,
    #[serde(flatten)]
    pub value: Compared,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DistributionStratum {
    pub name: String,
    /// Observed subjects with a value, and without one.
    pub values: usize,
    pub without_value: usize,
    pub quantiles: Vec<QuantilePoint>,
}

/// One replicate's statistic, or why it is undefined.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplicateStatistic {
    pub replicate: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undefined: Option<String>,
}

/// An observed number among the replicates that have one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlacedNumber {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    /// Why there is no observed number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_undefined: Option<String>,
    pub defined_replicates: usize,
    /// Defined replicates equal to the observed number.
    pub tied_replicates: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// The midrank: the replicates below the observed number plus half those tied with it, over
    /// those defined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percentile: Option<f64>,
    /// Why there is no percentile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percentile_undefined: Option<String>,
}

impl PlacedNumber {
    fn new(observed: Result<f64, String>, placed: crate::comparison::Placed) -> Self {
        let percentile_undefined = match (&observed, placed.percentile) {
            (_, Some(_)) => None,
            (Err(why), None) => Some(format!("no observed value: {why}")),
            (Ok(_), None) => Some("no replicate has a value".into()),
        };
        Self {
            observed: observed.as_ref().ok().copied(),
            observed_undefined: observed.err(),
            defined_replicates: placed.defined,
            tied_replicates: placed.tied,
            median: placed.median,
            lower: placed.lower,
            upper: placed.upper,
            percentile: placed.percentile,
            percentile_undefined,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedStatistic {
    pub statistic: Statistic,
    /// Every replicate's own statistic, in replicate order.
    pub replicates: Vec<ReplicateStatistic>,
    /// The observed number and its place among the replicates'.
    pub placed: PlacedNumber,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedSubject {
    pub subject: String,
    /// The observed number and its place among the replicates'.
    pub placed: PlacedNumber,
}

/// One stratum of a `comparison` view. A subject-replicate a failed simulation left absent is
/// counted under `simulation_absent`; every other reason is the metric's own status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonStratum {
    pub name: String,
    pub observed_attempted: usize,
    pub observed_defined: usize,
    pub observed_undefined: BTreeMap<String, usize>,
    /// Subject-replicates.
    pub simulated_attempted: usize,
    pub simulated_defined: usize,
    pub simulated_undefined: BTreeMap<String, usize>,
    /// The fewest and most subjects with a value in a replicate.
    pub simulated_defined_range: [usize; 2],
    pub statistics: Vec<ComparedStatistic>,
    pub subjects: Vec<ComparedSubject>,
}

/// The reason a subject-replicate has no value where its simulation failed.
pub const SIMULATION_ABSENT: &str = "simulation_absent";

/// One view's comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewSummary {
    /// The continuous VPC of the derived series (its `endpoint` is the view's name).
    Series {
        name: String,
        /// Visits whose derived value is unknown (a censored reference or visit), observed;
        /// they are not compared.
        unknown_values: usize,
        summary: Box<VpcSummary>,
    },
    Incidence {
        name: String,
        estimator: Estimator,
        causes: Vec<String>,
        strata: Vec<EventStratum>,
    },
    Proportion {
        name: String,
        metric: String,
        strata: Vec<ProportionStratum>,
    },
    Distribution {
        name: String,
        metric: String,
        strata: Vec<DistributionStratum>,
    },
    Comparison {
        name: String,
        metric: String,
        strata: Vec<ComparisonStratum>,
    },
}

impl ViewSummary {
    pub fn name(&self) -> &str {
        match self {
            Self::Series { name, .. }
            | Self::Incidence { name, .. }
            | Self::Proportion { name, .. }
            | Self::Distribution { name, .. }
            | Self::Comparison { name, .. } => name,
        }
    }
}

/// `mantra.derived-metric-vpc-summary/v1alpha1`, or `v1alpha2` with a `comparison` view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra derived-metric VPC summary")]
pub struct DerivedMetricVpcSummary {
    pub schema_version: String,
    pub request: DerivedMetricVpcRequest,
    pub request_digest: String,
    /// The metrics as computed, every convention a default fills written out.
    pub resolved_metrics: Vec<MetricSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub views: Vec<ViewSummary>,
    /// Every metric's results by status: the denominators.
    pub metrics: Vec<MetricStatuses>,
    /// Subjects compared, and simulated subject-replicates a failed simulation left absent.
    pub subjects: usize,
    pub simulated_absent: usize,
    /// Subjects (subject-replicates on the simulated side) whose follow-up a terminal event ended
    /// before a later visit.
    pub follow_up_ended: FollowUpEnded,
    /// The visit records of the compared subjects: observed, and in the first replicate (more
    /// where the replicates are simulated on a planned design).
    pub visits: VisitCounts,
    /// Records of the endpoints read that are not visits (missing, excluded, aggregate), by state.
    pub other_states: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::selection::SelectionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    /// A FREM model's experiment and, in the joint experiment, its drawn covariates checked as
    /// their own variables (issue #405).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<crate::frem::FremCheck>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VisitCounts {
    pub observed: usize,
    pub simulated_first_replicate: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FollowUpEnded {
    pub observed: usize,
    pub simulated: usize,
}

pub struct DerivedInputs<'a> {
    pub records: &'a [CheckRecord],
    pub population: &'a mantra_data::SegmentedPopulation,
    /// Each subject's stratum, where the check is stratified.
    pub strata: &'a BTreeMap<String, String>,
    /// The replicates, on the observed design or a planned one: each simulated subject's own
    /// records are its visits.
    pub simulation: &'a SimulationReport,
    /// The endpoint a single-endpoint simulation's records name implicitly.
    pub first_endpoint: &'a str,
}

/// The subjects in order, each one's design, and the records that are not visits by state.
type Designs<'a> = (
    Vec<String>,
    BTreeMap<String, SubjectDesign<'a>>,
    BTreeMap<String, usize>,
);

fn design<'a>(
    records: &'a [CheckRecord],
    endpoints: &[(String, bool)],
) -> Result<Designs<'a>, String> {
    let mut subjects: Vec<String> = Vec::new();
    let mut designs: BTreeMap<String, SubjectDesign> = BTreeMap::new();
    let mut other = BTreeMap::new();
    for r in records {
        let Some((_, as_time)) = endpoints.iter().find(|(e, _)| *e == r.endpoint) else {
            continue;
        };
        if !subjects.contains(&r.subject) {
            subjects.push(r.subject.clone());
        }
        let d = designs
            .entry(r.subject.clone())
            .or_insert_with(|| SubjectDesign {
                visits: BTreeMap::new(),
                event_times: BTreeMap::new(),
            });
        if !matches!(
            r.state,
            PredictionRecordState::Observed | PredictionRecordState::Censored
        ) {
            *other
                .entry(format!("{:?}", r.state).to_lowercase())
                .or_default() += 1;
            continue;
        }
        if *as_time {
            if d.event_times.insert(r.endpoint.clone(), r).is_some() {
                return Err(format!(
                    "subject {} has more than one record of the event-time endpoint `{}`: one per \
                     subject is read",
                    r.subject, r.endpoint
                ));
            }
        } else {
            d.visits.entry(r.endpoint.clone()).or_default().push(r);
        }
    }
    for d in designs.values_mut() {
        for list in d.visits.values_mut() {
            list.sort_by(|a, b| a.time.partial_cmp(&b.time).expect("finite record times"));
        }
    }
    for s in &subjects {
        for (endpoint, as_time) in endpoints {
            if *as_time && !designs[s].event_times.contains_key(endpoint) {
                return Err(format!(
                    "subject {s} has no observed or right-censored record of the event-time endpoint \
                     `{endpoint}`: every subject compared needs one (right-censored at its follow-up \
                     where no event was seen)"
                ));
            }
        }
    }
    Ok((subjects, designs, other))
}

/// One replicate's (or the observed side's) per-view statistics for one stratum.
fn proportion_of(sides: &[&SubjectSide], metric: &str) -> (usize, usize, usize) {
    let (mut held, mut not_held, mut undecided) = (0, 0, 0);
    for side in sides.iter().filter(|s| !s.absent) {
        match side.metrics[metric].output() {
            Some(MetricOutput::Indicator {
                state: IndicatorState::True,
                ..
            }) => held += 1,
            Some(MetricOutput::Indicator {
                state: IndicatorState::False,
                ..
            }) => not_held += 1,
            _ => undecided += 1,
        }
    }
    (held, not_held, undecided)
}

/// A scalar, time, fraction or count metric's number, where its status is `ok`: the typed
/// output's, or a v1 metric's `value` (its `time` for a time output).
fn number_of(computed: &Computed, kind: &MetricKind) -> Option<f64> {
    let Computed::Result(r) = computed else {
        return None;
    };
    if r.status != sampled::MetricStatus::Ok {
        return None;
    }
    match &r.output {
        Some(MetricOutput::Count { count, .. }) => Some(*count as f64),
        Some(o) => o.real(),
        None if kind.output_kind() == OutputKind::Time => r.time,
        None => r.value,
    }
    .filter(|v| v.is_finite())
}

/// A subject's number for a `comparison` view, or why it has none.
fn reading_of(side: &SubjectSide, metric: &str, kind: &MetricKind) -> Reading {
    if side.absent {
        return Reading {
            value: None,
            reason: SIMULATION_ABSENT.into(),
        };
    }
    let computed = &side.metrics[metric];
    let status = computed.status();
    Reading {
        value: number_of(computed, kind),
        reason: if status == "ok" {
            "not_finite".into()
        } else {
            status
        },
    }
}

fn values_of(sides: &[&SubjectSide], metric: &str, kind: &MetricKind) -> (Vec<f64>, usize) {
    let mut values = Vec::new();
    let mut without = 0;
    for side in sides.iter().filter(|s| !s.absent) {
        match number_of(&side.metrics[metric], kind) {
            Some(v) => values.push(v),
            None => without += 1,
        }
    }
    (sorted(values), without)
}

/// The derived-metric check.
pub fn summarize(
    request: &DerivedMetricVpcRequest,
    inputs: &DerivedInputs,
) -> Result<DerivedMetricVpcSummary, String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the derived-metric VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let resolved: Vec<Vec<MetricSpec>> = request
        .derived
        .iter()
        .map(|g| sampled::resolve_on_visits(&g.series, &g.metrics).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let context = Context {
        request,
        resolved: resolved.clone(),
        numerics: request.numerics.unwrap_or_default(),
    };
    let endpoints = request.endpoints();
    let (subjects, designs, other_states) = design(inputs.records, &endpoints)?;
    if subjects.is_empty() {
        return Err("no subject has a record of the endpoints the request reads".into());
    }
    let scenarios: BTreeMap<&str, &SubjectEvents> = inputs
        .population
        .subjects
        .iter()
        .map(|s| (s.subject.0.as_str(), s))
        .collect();
    let doses: BTreeMap<&str, Vec<f64>> = scenarios
        .iter()
        .map(|(id, s)| (*id, crate::records::dose_times(s)))
        .collect();
    let raw_observed = |s: &str| -> Result<Raw, String> {
        let d = &designs[s];
        let mut visits = BTreeMap::new();
        for (e, list) in &d.visits {
            let mut out = Vec::with_capacity(list.len());
            for r in list {
                out.push((r.time, r.source_row, Some(observed_visit(r)?)));
            }
            visits.insert(e.clone(), out);
        }
        let mut times = BTreeMap::new();
        for (e, r) in &d.event_times {
            times.insert(e.clone(), observed_event_time(r)?);
        }
        Ok((visits, times))
    };
    // Each simulated subject's records of the endpoints read, by replicate.
    let replicates = inputs.simulation.provenance.replicates;
    let known: BTreeSet<&str> = inputs
        .population
        .subjects
        .iter()
        .map(|s| s.subject.0.as_str())
        .collect();
    let endpoint_of = |r: &SimulatedRecord| {
        r.endpoint
            .as_ref()
            .map_or_else(|| inputs.first_endpoint.to_string(), |e| e.0.clone())
    };
    let mut simulated: BTreeMap<(&str, usize), Vec<(&SimulatedRecord, String)>> = BTreeMap::new();
    for r in &inputs.simulation.records {
        if r.grid {
            continue;
        }
        if !known.contains(r.subject.0.as_str()) {
            return Err(format!(
                "the simulation has subject {} the observed events do not: it is not a simulation of \
                 these subjects",
                r.subject.0
            ));
        }
        if r.replicate >= replicates {
            return Err(format!(
                "the simulation has a record of replicate {} but declares {replicates} replicates",
                r.replicate
            ));
        }
        let endpoint = endpoint_of(r);
        if endpoints.iter().any(|(e, _)| *e == endpoint) {
            simulated
                .entry((r.subject.0.as_str(), r.replicate))
                .or_default()
                .push((r, endpoint));
        }
    }
    // A simulation may have ended its subjects' follow-up itself (`simulate --follow-up-ends-at`,
    // issue #401): the visits it excluded after the event are the ones this check would not read.
    let ended_by = inputs
        .simulation
        .provenance
        .event_processes
        .as_ref()
        .and_then(|p| p.follow_up_ends_at.as_ref());
    if let Some(e) = ended_by.filter(|e| !request.follow_up_ends_at.contains(&e.0)) {
        return Err(format!(
            "the simulation ended each subject's follow-up at its event of `{}` and the request \
             does not: declare it in `follow_up_ends_at`, so both sides are read alike",
            e.0
        ));
    }
    let excluded_by_design: BTreeSet<(&str, usize, &str)> = inputs
        .records
        .iter()
        .filter(|r| r.state == PredictionRecordState::Excluded)
        .map(|r| (r.subject.as_str(), r.source_row, r.endpoint.as_str()))
        .collect();
    let after_its_event = |r: &SimulatedRecord, endpoint: &str| {
        ended_by.is_some()
            && r.record_state == PredictionRecordState::Excluded
            && !excluded_by_design.contains(&(r.subject.0.as_str(), r.source_row, endpoint))
    };
    let lloq_of: BTreeMap<&str, Option<f64>> = request
        .derived
        .iter()
        .map(|g| (g.endpoint.as_str(), g.simulated_lloq))
        .collect();
    let raw_simulated = |s: &str, rep: usize| -> Result<Raw, String> {
        let mut visits: BTreeMap<String, Vec<(f64, usize, Option<VisitValue>)>> = BTreeMap::new();
        let mut times = BTreeMap::new();
        let Some(records) = simulated.get(&(s, rep)) else {
            // A failed subject simulation: nothing of the subject in this replicate. Each visit
            // its design has is absent, as each event time is, so the subject-replicate is absent
            // and never read as one with no visit (issue #324: only an event time marked it).
            for (e, as_time) in &endpoints {
                if *as_time {
                    times.insert(e.clone(), EventTime::Absent);
                } else if let Some(design) = designs.get(s).and_then(|d| d.visits.get(e)) {
                    visits.insert(
                        e.clone(),
                        design
                            .iter()
                            .map(|r| (r.time, r.source_row, None))
                            .collect(),
                    );
                }
            }
            return Ok((visits, times));
        };
        for (r, e) in records {
            if after_its_event(r, e) {
                visits
                    .entry(e.clone())
                    .or_default()
                    .push((r.time, r.source_row, None));
                continue;
            }
            if !matches!(
                r.record_state,
                PredictionRecordState::Observed | PredictionRecordState::Censored
            ) {
                continue;
            }
            let as_time = endpoints.contains(&(e.clone(), true));
            if as_time {
                if times.insert(e.clone(), simulated_event_time(r)?).is_some() {
                    return Err(format!(
                        "{}: a second record of the event-time endpoint `{e}`",
                        sim_where(r)
                    ));
                }
            } else {
                let lloq = lloq_of.get(e.as_str()).copied().flatten();
                visits.entry(e.clone()).or_default().push((
                    r.time,
                    r.source_row,
                    simulated_visit(r, lloq)?,
                ));
            }
        }
        for (e, as_time) in &endpoints {
            if *as_time && !times.contains_key(e) {
                return Err(format!(
                    "the simulation has no record of the event-time endpoint `{e}` for subject {s} in \
                     replicate {rep}"
                ));
            }
        }
        for list in visits.values_mut() {
            list.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .expect("finite record times")
                    .then(a.1.cmp(&b.1))
            });
        }
        Ok((visits, times))
    };
    let stratum = |s: &str| {
        inputs
            .strata
            .get(s)
            .cloned()
            .unwrap_or_else(|| "all".into())
    };
    let mut names: Vec<String> = Vec::new();
    for s in &subjects {
        let n = stratum(s);
        if !names.contains(&n) {
            names.push(n);
        }
    }
    let names = crate::vpc::order_strata(request.stratify.as_ref(), names);
    let side_of = |s: &str, raw: Raw| context.side(scenarios[s], &doses[s], raw);
    // The observed side.
    let observed: Vec<SubjectSide> = subjects
        .iter()
        .map(|s| Ok(side_of(s, raw_observed(s)?)))
        .collect::<Result<_, String>>()?;
    let all_ids: Vec<(String, String)> = request
        .derived
        .iter()
        .flat_map(|g| g.metrics.iter().map(|m| (m.id.clone(), g.endpoint.clone())))
        .collect();
    let mut statuses: BTreeMap<String, StatusCounts> = BTreeMap::new();
    let tally =
        |side: &SubjectSide, observed_side: bool, statuses: &mut BTreeMap<String, StatusCounts>| {
            if side.absent {
                return;
            }
            for (id, _) in &all_ids {
                let c = &side.metrics[id];
                let entry = statuses.entry(id.clone()).or_default();
                let map = if observed_side {
                    &mut entry.observed
                } else {
                    &mut entry.simulated
                };
                *map.entry(c.status()).or_default() += 1;
                if let (Computed::Failed(reason), None) = (c, &entry.first_failure) {
                    entry.first_failure = Some(reason.clone());
                }
            }
        };
    for side in &observed {
        tally(side, true, &mut statuses);
    }
    let mut follow_up = FollowUpEnded {
        observed: observed.iter().filter(|s| s.cut).count(),
        simulated: 0,
    };
    // Per view and stratum accumulators over replicates.
    let in_stratum = |name: &str| -> Vec<usize> {
        subjects
            .iter()
            .enumerate()
            .filter(|(_, s)| stratum(s) == name)
            .map(|(i, _)| i)
            .collect()
    };
    let members: Vec<Vec<usize>> = names.iter().map(|n| in_stratum(n)).collect();
    let views = &request.views;
    // incidence: [view][stratum] -> (counts, per_time[cause] values, prevalent shares)
    type IncidenceAcc = (OutcomeCounts, Vec<Vec<Vec<f64>>>, Vec<f64>);
    let mut incidence: BTreeMap<usize, Vec<IncidenceAcc>> = BTreeMap::new();
    let mut proportion: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
    let mut distribution: BTreeMap<usize, Vec<Vec<Vec<f64>>>> = BTreeMap::new();
    let mut comparison: BTreeMap<usize, Vec<KeyedReadings>> = BTreeMap::new();
    let unit = |stratum: usize, metric: &str, subject: usize| UnitKey {
        stratum: names[stratum].clone(),
        metric: metric.into(),
        subject: subjects[subject].clone(),
        profile: None,
    };
    let mut series_sim: BTreeMap<RecordKey, Vec<SimulatedValue>> = BTreeMap::new();
    for (v, view) in views.iter().enumerate() {
        match view {
            View::Incidence {
                competing, times, ..
            } => {
                let k = 1 + competing.len();
                incidence.insert(
                    v,
                    members
                        .iter()
                        .map(|_| {
                            (
                                OutcomeCounts::new(k),
                                vec![vec![Vec::new(); k]; times.len()],
                                Vec::new(),
                            )
                        })
                        .collect(),
                );
            }
            View::Proportion { .. } => {
                proportion.insert(v, vec![Vec::new(); members.len()]);
            }
            View::Distribution { quantiles, .. } => {
                distribution.insert(v, vec![vec![Vec::new(); quantiles.len()]; members.len()]);
            }
            View::Comparison { metric, .. } => {
                let kind = metric_kind(request, metric).expect("validated");
                let mut strata = Vec::with_capacity(members.len());
                for (m, idx) in members.iter().enumerate() {
                    let keys = idx.iter().map(|i| unit(m, metric, *i)).collect();
                    let mut readings = KeyedReadings::new(keys, replicates)?;
                    for i in idx {
                        readings.observe(
                            &unit(m, metric, *i),
                            reading_of(&observed[*i], metric, kind),
                        )?;
                    }
                    strata.push(readings);
                }
                comparison.insert(v, strata);
            }
            View::Series { .. } => {}
        }
    }
    // The design's series-view keys, every replicate absent until drawn.
    for (i, s) in subjects.iter().enumerate() {
        for (name, points) in &observed[i].series {
            for (_, row, _) in points {
                series_sim.insert(
                    (s.clone(), *row, name.clone()),
                    vec![SimulatedValue::Absent; replicates],
                );
            }
        }
        // A subject observed with fewer visits than its design (none here: the observed side
        // reads every visit of the design) still has every visit's key.
        let d = &designs[s.as_str()];
        for view in views {
            if let View::Series { name, endpoint, .. } = view {
                for r in d.visits.get(endpoint).into_iter().flatten() {
                    series_sim
                        .entry((s.clone(), r.source_row, name.clone()))
                        .or_insert_with(|| vec![SimulatedValue::Absent; replicates]);
                }
            }
        }
    }
    let mut absent_total = 0usize;
    for rep in 0..replicates {
        let sides: Vec<SubjectSide> = subjects
            .iter()
            .map(|s| Ok(side_of(s, raw_simulated(s, rep)?)))
            .collect::<Result<_, String>>()?;
        for side in &sides {
            tally(side, false, &mut statuses);
        }
        absent_total += sides.iter().filter(|s| s.absent).count();
        follow_up.simulated += sides.iter().filter(|s| s.cut).count();
        // A series view's simulated value at each observed record: the value, or the record follows
        // the simulated subject's end of follow-up, or it is absent.
        for (i, s) in subjects.iter().enumerate() {
            let side = &sides[i];
            for (name, points) in &observed[i].series {
                for (t, row, _) in points {
                    let Some(slot) = series_sim.get_mut(&(s.clone(), *row, name.clone())) else {
                        continue;
                    };
                    let drawn = side
                        .series
                        .get(name)
                        .and_then(|p| p.iter().find(|(_, r, _)| r == row))
                        .map(|(_, _, v)| *v);
                    slot[rep] = match drawn {
                        Some(SeriesValue::Known(v)) => SimulatedValue::Value(v),
                        Some(SeriesValue::Below(_)) => SimulatedValue::Censored,
                        Some(SeriesValue::Above(_)) => SimulatedValue::CensoredAbove,
                        Some(SeriesValue::Unknown) => SimulatedValue::Undefined,
                        None if !side.absent && side.end.is_some_and(|e| *t > e) => {
                            SimulatedValue::Unfollowed
                        }
                        None => SimulatedValue::Absent,
                    };
                }
            }
        }
        for (v, view) in views.iter().enumerate() {
            for (m, idx) in members.iter().enumerate() {
                let group: Vec<&SubjectSide> = idx.iter().map(|i| &sides[*i]).collect();
                match view {
                    View::Incidence {
                        event,
                        competing,
                        times,
                        administrative_censoring,
                        ..
                    } => {
                        let causes: Vec<&NamedEvent> =
                            std::iter::once(event).chain(competing).collect();
                        let k = causes.len();
                        let acc = &mut incidence.get_mut(&v).expect("allocated")[m];
                        let outcomes: Vec<Outcome> = group
                            .iter()
                            .map(|side| {
                                let o = subject_outcome(
                                    request,
                                    &causes,
                                    *administrative_censoring,
                                    side,
                                );
                                acc.0.count(&o, side.cut);
                                o
                            })
                            .collect();
                        let present = outcomes.iter().filter(|o| **o != Outcome::Absent).count();
                        if present > 0 {
                            acc.2.push(
                                outcomes
                                    .iter()
                                    .filter(|o| **o == Outcome::Prevalent)
                                    .count() as f64
                                    / present as f64,
                            );
                        }
                        let pairs = at_risk_pairs(&outcomes);
                        if pairs.is_empty() {
                            continue;
                        }
                        let (steps, last) = aalen_johansen(&pairs, k);
                        for (i, t) in times.iter().enumerate() {
                            if let Some(f) = incidence_at(&steps, last, k, *t) {
                                for (values, v) in acc.1[i].iter_mut().zip(f) {
                                    values.push(v);
                                }
                            }
                        }
                    }
                    View::Proportion { metric, .. } => {
                        let (held, not_held, _) = proportion_of(&group, metric);
                        if held + not_held > 0 {
                            proportion.get_mut(&v).expect("allocated")[m]
                                .push(held as f64 / (held + not_held) as f64);
                        }
                    }
                    View::Distribution {
                        metric, quantiles, ..
                    } => {
                        let (values, _) = values_of(
                            &group,
                            metric,
                            metric_kind(request, metric).expect("validated"),
                        );
                        let acc = &mut distribution.get_mut(&v).expect("allocated")[m];
                        for (q, p) in quantiles.iter().enumerate() {
                            if let Some(x) = quantile_of(&values, *p, request.quantile_type) {
                                acc[q].push(x);
                            }
                        }
                    }
                    View::Comparison { metric, .. } => {
                        let kind = metric_kind(request, metric).expect("validated");
                        let readings = &mut comparison.get_mut(&v).expect("allocated")[m];
                        for i in idx {
                            readings.simulate(
                                rep,
                                &unit(m, metric, *i),
                                reading_of(&sides[*i], metric, kind),
                            )?;
                        }
                    }
                    View::Series { .. } => {}
                }
            }
        }
    }
    if absent_total > 0 && request.failure_policy == FailurePolicy::Refuse {
        return Err(format!(
            "{absent_total} simulated subject-replicates are absent and the failure policy refuses the check"
        ));
    }
    // Assemble every view.
    let mut out_views = Vec::with_capacity(views.len());
    for (v, view) in views.iter().enumerate() {
        out_views.push(match view {
            View::Series { name, x, .. } => {
                let vpc_request = request.series_request(view).expect("a series view");
                let mut records = Vec::new();
                let mut xs = BTreeMap::new();
                let mut strata = BTreeMap::new();
                let mut unknown = 0usize;
                for (i, s) in subjects.iter().enumerate() {
                    let d = &doses[s.as_str()];
                    for (t, row, value) in observed[i].series.get(name).into_iter().flatten() {
                        let (state, value, lloq, uloq) = match *value {
                            SeriesValue::Known(v) => {
                                (PredictionRecordState::Observed, Some(v), None, None)
                            }
                            SeriesValue::Below(l) => {
                                (PredictionRecordState::Censored, None, Some(l), None)
                            }
                            SeriesValue::Above(u) => {
                                (PredictionRecordState::Censored, None, None, Some(u))
                            }
                            SeriesValue::Unknown => {
                                unknown += 1;
                                (PredictionRecordState::Missing, None, None, None)
                            }
                        };
                        let record = CheckRecord {
                            subject: s.clone(),
                            source_row: *row,
                            endpoint: name.clone(),
                            time: *t,
                            pred: None,
                            state,
                            value,
                            lloq,
                            uloq,
                        };
                        let xv = match x {
                            XVariable::Time => Some(*t),
                            XVariable::TimeAfterDose => {
                                d.iter().rev().find(|dt| **dt <= *t).map(|dt| t - dt)
                            }
                        };
                        if let Some(xv) = xv {
                            xs.insert(record.key(), xv);
                        }
                        if let Some(st) = inputs.strata.get(s) {
                            strata.insert(record.key(), st.clone());
                        }
                        records.push(record);
                    }
                }
                let summary = crate::vpc::summarize(
                    &vpc_request,
                    name,
                    &crate::vpc::VpcInputs {
                        records: &records,
                        x: &xs,
                        strata: &strata,
                        simulated: &series_sim,
                        replicates,
                        reference_pred: None,
                        reference_simulated: None,
                        atoms: &[],
                    },
                )
                .map_err(|e| format!("view `{name}`: {e}"))?;
                ViewSummary::Series {
                    name: name.clone(),
                    unknown_values: unknown,
                    summary: Box::new(summary),
                }
            }
            View::Incidence {
                name,
                event,
                competing,
                times,
                administrative_censoring,
            } => {
                let causes: Vec<&NamedEvent> = std::iter::once(event).chain(competing).collect();
                let k = causes.len();
                let accs = incidence.remove(&v).expect("allocated");
                let mut strata = Vec::new();
                for ((m, idx), (simulated, per_time, shares)) in
                    members.iter().enumerate().zip(accs)
                {
                    let mut counts = OutcomeCounts::new(k);
                    let outcomes: Vec<Outcome> = idx
                        .iter()
                        .map(|i| {
                            let o = subject_outcome(
                                request,
                                &causes,
                                *administrative_censoring,
                                &observed[*i],
                            );
                            counts.count(&o, observed[*i].cut);
                            o
                        })
                        .collect();
                    let pairs = at_risk_pairs(&outcomes);
                    let (curve, last) = aalen_johansen(&pairs, k);
                    let points = times
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let f = (!pairs.is_empty())
                                .then(|| incidence_at(&curve, last, k, *t))
                                .flatten();
                            EventPoint {
                                time: *t,
                                at_risk: pairs.iter().filter(|(o, _)| *o >= *t).count(),
                                causes: (0..k)
                                    .map(|c| {
                                        let cmp = compared(
                                            f.as_ref().map(|f| f[c]),
                                            per_time[i][c].clone(),
                                            request,
                                        );
                                        IncidencePoint {
                                            cause: causes[c].name.clone(),
                                            observed: cmp.observed,
                                            median: cmp.median,
                                            lower: cmp.lower,
                                            upper: cmp.upper,
                                            defined_replicates: cmp.defined_replicates,
                                        }
                                    })
                                    .collect(),
                            }
                        })
                        .collect();
                    let prevalent = (counts.prevalent + simulated.prevalent > 0).then(|| {
                        let c = compared(None, shares, request);
                        PrevalentShare {
                            observed: counts.prevalent as f64
                                / (counts.subjects - counts.absent).max(1) as f64,
                            median: c.median,
                            lower: c.lower,
                            upper: c.upper,
                        }
                    });
                    strata.push(EventStratum {
                        name: names[m].clone(),
                        observed: counts,
                        simulated,
                        observed_curve: curve,
                        observed_last: last,
                        points,
                        prevalent,
                    });
                }
                ViewSummary::Incidence {
                    name: name.clone(),
                    estimator: if k > 1 {
                        Estimator::AalenJohansen
                    } else {
                        Estimator::KaplanMeier
                    },
                    causes: causes.iter().map(|c| c.name.clone()).collect(),
                    strata,
                }
            }
            View::Proportion { name, metric } => {
                let accs = proportion.remove(&v).expect("allocated");
                let strata = members
                    .iter()
                    .zip(accs)
                    .enumerate()
                    .map(|(m, (idx, reps))| {
                        let group: Vec<&SubjectSide> = idx.iter().map(|i| &observed[*i]).collect();
                        let (held, not_held, undecided) = proportion_of(&group, metric);
                        let observed =
                            (held + not_held > 0).then(|| held as f64 / (held + not_held) as f64);
                        ProportionStratum {
                            name: names[m].clone(),
                            held,
                            not_held,
                            undecided,
                            proportion: compared(observed, reps, request),
                        }
                    })
                    .collect();
                ViewSummary::Proportion {
                    name: name.clone(),
                    metric: metric.clone(),
                    strata,
                }
            }
            View::Distribution {
                name,
                metric,
                quantiles,
            } => {
                let accs = distribution.remove(&v).expect("allocated");
                let strata = members
                    .iter()
                    .zip(accs)
                    .enumerate()
                    .map(|(m, (idx, reps))| {
                        let group: Vec<&SubjectSide> = idx.iter().map(|i| &observed[*i]).collect();
                        let (values, without) = values_of(
                            &group,
                            metric,
                            metric_kind(request, metric).expect("validated"),
                        );
                        DistributionStratum {
                            name: names[m].clone(),
                            values: values.len(),
                            without_value: without,
                            quantiles: quantiles
                                .iter()
                                .zip(reps)
                                .map(|(p, r)| QuantilePoint {
                                    p: *p,
                                    value: compared(
                                        quantile_of(&values, *p, request.quantile_type),
                                        r,
                                        request,
                                    ),
                                })
                                .collect(),
                        }
                    })
                    .collect();
                ViewSummary::Distribution {
                    name: name.clone(),
                    metric: metric.clone(),
                    strata,
                }
            }
            View::Comparison {
                name,
                metric,
                statistics,
                minimum_subjects,
            } => {
                let readings = comparison.remove(&v).expect("allocated");
                let mut strata = Vec::with_capacity(readings.len());
                for (m, readings) in readings.into_iter().enumerate() {
                    let compared = readings.compare(&ComparisonRules {
                        statistics,
                        quantile_type: request.quantile_type,
                        interval: request.interval,
                        minimum: *minimum_subjects,
                        units: "subjects",
                        refused: &|_| None,
                    })?;
                    let attempted = members[m].len();
                    let undefined: usize = compared.simulated_undefined.values().sum();
                    strata.push(ComparisonStratum {
                        name: names[m].clone(),
                        observed_attempted: attempted,
                        observed_defined: compared.observed_defined,
                        observed_undefined: compared.observed_undefined,
                        simulated_attempted: attempted * replicates,
                        simulated_defined: attempted * replicates - undefined,
                        simulated_undefined: compared.simulated_undefined,
                        simulated_defined_range: compared.simulated_defined_range,
                        statistics: compared
                            .statistics
                            .into_iter()
                            .map(|s| ComparedStatistic {
                                statistic: s.statistic,
                                replicates: s
                                    .replicates
                                    .into_iter()
                                    .enumerate()
                                    .map(|(replicate, value)| ReplicateStatistic {
                                        replicate,
                                        value: value.as_ref().ok().copied(),
                                        undefined: value.err(),
                                    })
                                    .collect(),
                                placed: PlacedNumber::new(s.observed, s.placed),
                            })
                            .collect(),
                        subjects: compared
                            .units
                            .into_iter()
                            .map(|u| ComparedSubject {
                                subject: u.key.subject,
                                placed: PlacedNumber::new(
                                    u.observed.value.ok_or(u.observed.reason),
                                    u.placed,
                                ),
                            })
                            .collect(),
                    });
                }
                ViewSummary::Comparison {
                    name: name.clone(),
                    metric: metric.clone(),
                    strata,
                }
            }
        });
    }
    let visits = VisitCounts {
        observed: subjects
            .iter()
            .map(|s| {
                designs[s.as_str()]
                    .visits
                    .values()
                    .map(Vec::len)
                    .sum::<usize>()
            })
            .sum(),
        simulated_first_replicate: subjects
            .iter()
            .filter_map(|s| simulated.get(&(s.as_str(), 0)))
            .flatten()
            .filter(|(r, e)| {
                !endpoints.contains(&(e.clone(), true))
                    && (after_its_event(r, e)
                        || matches!(
                            r.record_state,
                            PredictionRecordState::Observed | PredictionRecordState::Censored
                        ))
            })
            .count(),
    };
    let mut notes = Vec::new();
    if visits.simulated_first_replicate != visits.observed {
        notes.push(format!(
            "the replicates are simulated on a design of {} visits (the first replicate) where the observed \
             data hold {}: subject-level metrics read each simulated subject's own visits, a series view \
             the observed records",
            visits.simulated_first_replicate, visits.observed
        ));
    } else if !request.follow_up_ends_at.is_empty() {
        notes.push(
            "the replicates are simulated on the observed design: where dropout depends on what is \
             compared, the observed visits carry it into every replicate (simulate the planned design, \
             `docs/vpc.md`)"
                .into(),
        );
    }
    if !request.follow_up_ends_at.is_empty() {
        notes.push(format!(
            "follow-up ends at an event of {}: no visit after it is read, observed or simulated \
             ({} observed subjects, {} simulated subject-replicates had a later visit)",
            request
                .follow_up_ends_at
                .iter()
                .map(|e| format!("`{e}`"))
                .collect::<Vec<_>>()
                .join(", "),
            follow_up.observed,
            follow_up.simulated
        ));
    }
    if absent_total > 0 {
        notes.push(format!(
            "{absent_total} simulated subject-replicates absent (failed subject simulations), left out of their replicate and counted"
        ));
    }
    let metrics = all_ids
        .iter()
        .map(|(id, endpoint)| MetricStatuses {
            metric: id.clone(),
            endpoint: endpoint.clone(),
            statuses: statuses.remove(id).unwrap_or_default(),
        })
        .collect();
    Ok(DerivedMetricVpcSummary {
        schema_version: if views.iter().any(|v| matches!(v, View::Comparison { .. })) {
            DERIVED_METRIC_VPC_SUMMARY_SCHEMA_V1ALPHA2
        } else {
            DERIVED_METRIC_VPC_SUMMARY_SCHEMA
        }
        .into(),
        request: request.clone(),
        request_digest: digest(request),
        resolved_metrics: resolved.into_iter().flatten().collect(),
        time_unit: None,
        replicates,
        views: out_views,
        metrics,
        subjects: subjects.len(),
        simulated_absent: absent_total,
        follow_up_ended: follow_up,
        visits,
        other_states,
        selection: None,
        notes,
        sources: BTreeMap::new(),
        frem: None,
    })
}
