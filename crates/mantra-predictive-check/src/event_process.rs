//! Predictive checks of event processes (issue #401; `docs/vpc.md`, "Event processes"): what a
//! `time_to_event` endpoint's observed histories estimate, against the same estimate in each
//! simulated replicate.
//!
//! The endpoint decides the quantity, which the summary names. A subject counts at risk only where
//! it was seen at risk: after its entry, outside its gaps, up to the end of its follow-up.
//!
//! - One event, seen exactly: the probability of no event, Kaplan and Meier's product limit.
//! - One event with competing causes: each cause's cumulative incidence, Aalen and Johansen's,
//!   never one minus a cause's own Kaplan-Meier curve.
//! - A recurrent event: the mean cumulative count, each time's events over the number at risk.
//! - One event known to an assessment interval: Turnbull's estimate, which leaves the curve
//!   undetermined inside each of its innermost intervals. Both bounds are reported; no event time is
//!   imputed.

use crate::vpc::{digest, quantile_of, sorted, FailurePolicy, Stratify};
use mantra_engine::time_to_event::EventHistory;
use mantra_model::time_to_event::CompiledTimeToEvent;
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const EVENT_PROCESS_VPC_REQUEST_SCHEMA: &str = "mantra.event-process-vpc-request/v1alpha1";
pub const EVENT_PROCESS_VPC_SUMMARY_SCHEMA: &str = "mantra.event-process-vpc-summary/v1alpha1";

/// `mantra.event-process-vpc-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra event-process VPC request")]
pub struct EventProcessVpcRequest {
    /// Always `mantra.event-process-vpc-request/v1alpha1`.
    pub schema_version: String,
    /// The `time_to_event` endpoint checked; required where the model has more than one endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The times the curves are read at, ascending, in the events' time unit.
    pub times: Vec<f64>,
    pub quantile_type: QuantileType,
    /// The level of the interval of the replicates' values at each time, in (0, 1).
    pub interval: f64,
    /// Strata by a subject's baseline covariate; absent, every subject is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// The subjects compared, by baseline covariate conditions alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<crate::selection::RecordSelection>,
    /// What the simulations assume of entry, follow-up and dropout, printed on the figure.
    /// Required.
    pub design_assumptions: String,
    /// What a subject a replicate failed to simulate does: `keep_in_denominator` counts it,
    /// `refuse` refuses the check.
    pub failure_policy: FailurePolicy,
}

impl EventProcessVpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != EVENT_PROCESS_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {EVENT_PROCESS_VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if self.times.is_empty()
            || self.times.iter().any(|t| !t.is_finite())
            || self
                .times
                .windows(2)
                .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
        {
            out.push("times: one or more strictly increasing finite times".into());
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.design_assumptions.trim().is_empty() {
            out.push(
                "design_assumptions: say what the simulations assume of entry, follow-up and dropout"
                    .into(),
            );
        }
        if let Some(select) = &self.select {
            if select.reads_record_times() {
                out.push(
                    "select: an event-process check selects subjects by baseline covariates only; \
                     an event record's time is its outcome"
                        .into(),
                );
            }
            out.extend(select.problems("select"));
        }
        out
    }
}

/// What an endpoint's histories estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EventQuantity {
    /// The probability of no event by a time, given event-free at the first time at risk.
    EventFree,
    /// The probability of an event of the cause by a time, the other causes competing.
    CumulativeIncidence,
    /// The expected number of events by a time.
    MeanCumulativeCount,
    /// The probability of no event by a time, from events known only to an assessment interval.
    EventFreeByAssessment,
}

impl EventQuantity {
    /// The quantity of an endpoint; the combination no estimator here covers is refused by name.
    pub fn of(compiled: &CompiledTimeToEvent) -> Result<Self, String> {
        if compiled.assessments.is_some() {
            if compiled.entry.is_some() || compiled.risk_gaps.is_some() {
                return Err(
                    "an assessed event of subjects with a delayed entry or a risk gap has no \
                     estimator here: Turnbull's estimate is formed for subjects at risk from the \
                     state start (issue #401)"
                        .into(),
                );
            }
            return Ok(Self::EventFreeByAssessment);
        }
        Ok(if compiled.is_recurrent() {
            Self::MeanCumulativeCount
        } else if compiled.causes.is_some() {
            Self::CumulativeIncidence
        } else {
            Self::EventFree
        })
    }

    pub fn estimator(self) -> &'static str {
        match self {
            Self::EventFree => "kaplan_meier",
            Self::CumulativeIncidence => "aalen_johansen",
            Self::MeanCumulativeCount => "mean_cumulative_count",
            Self::EventFreeByAssessment => "turnbull",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::EventFree | Self::EventFreeByAssessment => "Probability of no event",
            Self::CumulativeIncidence => "Cumulative incidence",
            Self::MeanCumulativeCount => "Mean cumulative count",
        }
    }

    /// The value before the first event.
    pub fn start(self) -> f64 {
        match self {
            Self::EventFree | Self::EventFreeByAssessment => 1.0,
            Self::CumulativeIncidence | Self::MeanCumulativeCount => 0.0,
        }
    }
}

/// One step of a curve: a distinct event time, the number at risk just before it, the curve's own
/// events there and its value after it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventCurveStep {
    pub time: f64,
    pub at_risk: usize,
    pub events: usize,
    pub value: f64,
}

/// Turnbull's mass on one innermost interval `(after, by]`; `by` absent where it is unbounded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TurnbullInterval {
    pub after: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<f64>,
    pub mass: f64,
}

/// One curve estimated from a set of histories.
#[derive(Debug, Clone, PartialEq)]
pub enum EventCurve {
    /// A step function, read no later than `last` unless it is settled there.
    Steps {
        start: f64,
        steps: Vec<EventCurveStep>,
        last: f64,
        settled: bool,
    },
    Turnbull(Vec<TurnbullInterval>),
}

impl EventCurve {
    /// The bounds of the curve at `t`, equal where it is determined; `None` where it is undefined.
    pub fn at(&self, t: f64) -> Option<(f64, f64)> {
        match self {
            Self::Steps {
                start,
                steps,
                last,
                settled,
            } => {
                if t > *last && !settled {
                    return None;
                }
                let value = steps
                    .iter()
                    .take_while(|s| s.time <= t)
                    .last()
                    .map_or(*start, |s| s.value);
                Some((value, value))
            }
            Self::Turnbull(intervals) => {
                let surely: f64 = intervals
                    .iter()
                    .filter(|i| i.by.is_some_and(|by| by <= t))
                    .map(|i| i.mass)
                    .sum();
                let possibly: f64 = intervals
                    .iter()
                    .filter(|i| i.after < t)
                    .map(|i| i.mass)
                    .sum();
                Some(((1.0 - possibly).max(0.0), (1.0 - surely).max(0.0)))
            }
        }
    }
}

/// The subjects of `histories` seen at risk just before `t`.
fn at_risk(histories: &[&EventHistory], t: f64) -> usize {
    histories
        .iter()
        .filter(|h| h.at_risk.iter().any(|&(start, end)| start < t && t <= end))
        .count()
}

/// The curves of `quantity` from `histories`: one for each of `causes`, else one.
pub fn estimate(
    quantity: EventQuantity,
    causes: &[String],
    histories: &[&EventHistory],
) -> Result<Vec<EventCurve>, String> {
    let last = histories.iter().map(|h| h.last).fold(0.0, f64::max);
    if quantity == EventQuantity::EventFreeByAssessment {
        let sets: Vec<(f64, f64)> = histories
            .iter()
            .map(|h| h.assessed.unwrap_or((h.last, f64::INFINITY)))
            .collect();
        return Ok(vec![EventCurve::Turnbull(turnbull(&sets)?)]);
    }
    let curves = if quantity == EventQuantity::CumulativeIncidence {
        causes.len()
    } else {
        1
    };
    let mut events: Vec<(f64, usize)> = Vec::new();
    for (time, cause) in histories.iter().flat_map(|h| &h.events) {
        let curve = match (quantity, cause) {
            (EventQuantity::CumulativeIncidence, Some(cause)) => causes
                .iter()
                .position(|c| *c == cause.0)
                .ok_or_else(|| format!("an event of the undeclared cause `{}`", cause.0))?,
            (EventQuantity::CumulativeIncidence, None) => {
                return Err(format!("the event at {time} names no cause"))
            }
            _ => 0,
        };
        events.push((*time, curve));
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let start = quantity.start();
    let mut values = vec![start; curves];
    let mut steps: Vec<Vec<EventCurveStep>> = vec![Vec::new(); curves];
    let mut event_free = 1.0;
    for group in events.chunk_by(|a, b| a.0 == b.0) {
        let time = group[0].0;
        let risk = at_risk(histories, time);
        if risk == 0 {
            return Err(format!("an event at {time} with no subject at risk"));
        }
        let n = risk as f64;
        for (curve, value) in values.iter_mut().enumerate() {
            let count = group.iter().filter(|e| e.1 == curve).count();
            match quantity {
                EventQuantity::EventFree => *value *= 1.0 - count as f64 / n,
                EventQuantity::CumulativeIncidence => *value += event_free * count as f64 / n,
                EventQuantity::MeanCumulativeCount => *value += count as f64 / n,
                EventQuantity::EventFreeByAssessment => unreachable!("estimated above"),
            }
            if count > 0 {
                steps[curve].push(EventCurveStep {
                    time,
                    at_risk: risk,
                    events: count,
                    value: *value,
                });
            }
        }
        event_free *= 1.0 - group.len() as f64 / n;
    }
    // Once no one is left event-free, a curve of one event cannot move again.
    let settled = quantity != EventQuantity::MeanCumulativeCount && event_free == 0.0;
    Ok(steps
        .into_iter()
        .map(|steps| EventCurve::Steps {
            start,
            steps,
            last,
            settled,
        })
        .collect())
}

/// The largest directional gain of the log-likelihood, per subject, Turnbull's estimate is stopped
/// at: it bounds how far the log-likelihood is from its maximum.
const TURNBULL_GAIN: f64 = 1e-7;
const TURNBULL_ITERATIONS: usize = 200_000;

/// Turnbull's (1976) estimate from the sets `(lower, upper]` each event fell in: the innermost
/// intervals, a left end followed by a right end with neither between, and the self-consistent
/// masses on them.
pub fn turnbull(sets: &[(f64, f64)]) -> Result<Vec<TurnbullInterval>, String> {
    if let Some((lower, upper)) = sets.iter().find(|(lower, upper)| lower >= upper) {
        return Err(format!("the interval ({lower}, {upper}] is empty"));
    }
    // A set open on the left at `t` starts after one closed on the right at `t` ends.
    let mut ends: Vec<(f64, bool)> = sets
        .iter()
        .flat_map(|&(lower, upper)| [(lower, true), (upper, false)])
        .collect();
    ends.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let cells: Vec<(f64, f64)> = ends
        .windows(2)
        .filter(|w| w[0].1 && !w[1].1)
        .map(|w| (w[0].0, w[1].0))
        .collect();
    let members: Vec<Vec<usize>> = sets
        .iter()
        .map(|&(lower, upper)| {
            (0..cells.len())
                .filter(|&j| lower <= cells[j].0 && cells[j].1 <= upper)
                .collect()
        })
        .collect();
    let n = sets.len() as f64;
    let mut mass = vec![1.0 / cells.len().max(1) as f64; cells.len()];
    for _ in 0..TURNBULL_ITERATIONS {
        let mut gain = vec![0.0; cells.len()];
        for cells in &members {
            let total: f64 = cells.iter().map(|&j| mass[j]).sum();
            for &j in cells {
                gain[j] += 1.0 / (total * n);
            }
        }
        if gain.iter().all(|g| *g <= 1.0 + TURNBULL_GAIN) {
            return Ok(cells
                .iter()
                .zip(&mass)
                .map(|(&(after, by), &mass)| TurnbullInterval {
                    after,
                    by: by.is_finite().then_some(by),
                    mass,
                })
                .collect());
        }
        for (m, g) in mass.iter_mut().zip(&gain) {
            *m *= g;
        }
    }
    Err(format!(
        "Turnbull's estimate did not converge in {TURNBULL_ITERATIONS} self-consistency steps"
    ))
}

/// One time of one curve: the observed value and the replicates' median and interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventProcessPoint {
    pub time: f64,
    /// The observed value, where the records determine it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    /// The observed curve's lower and upper bound, where assessments leave it between them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_bounds: Option<[f64; 2]>,
    /// Observed subjects seen at risk just before the time.
    pub at_risk: usize,
    /// Absent where assessments leave the replicates' curves between bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    /// The interval's ends: of the replicates' values, or of their lower and upper bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates whose curve is defined at the time.
    pub defined_replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventProcessCurve {
    /// The competing cause, for a cumulative incidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    /// The observed curve's steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed_steps: Vec<EventCurveStep>,
    /// The observed masses of Turnbull's estimate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed_intervals: Vec<TurnbullInterval>,
    pub points: Vec<EventProcessPoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventProcessStratum {
    pub name: String,
    pub subjects: usize,
    /// Observed events, exact and assessed.
    pub events: usize,
    /// Observed subjects whose follow-up ended with no event.
    pub event_free_subjects: usize,
    /// The end of the longest observed follow-up.
    pub observed_last: f64,
    pub curves: Vec<EventProcessCurve>,
    /// Subject simulations absent over every replicate (failed ones), left out and counted.
    pub simulated_absent: usize,
}

/// `mantra.event-process-vpc-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra event-process VPC summary")]
pub struct EventProcessVpcSummary {
    pub schema_version: String,
    pub request: EventProcessVpcRequest,
    pub request_digest: String,
    pub endpoint: String,
    pub quantity: EventQuantity,
    pub estimator: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    /// The declarations the simulation was made under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulated_under: Option<mantra_engine::simulate::EventProcessProvenance>,
    pub strata: Vec<EventProcessStratum>,
    /// Subjects with no scored record of the endpoint, left out on both sides.
    #[serde(default)]
    pub unscored_subjects: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<crate::selection::SelectionRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
}

/// One compared subject.
pub struct ComparedSubject {
    pub stratum: String,
    pub observed: EventHistory,
    /// One entry per replicate; `None` where the subject's simulation failed.
    pub simulated: Vec<Option<EventHistory>>,
}

/// The check of `subjects`' histories under `request`.
pub fn summarize(
    request: &EventProcessVpcRequest,
    endpoint: &str,
    quantity: EventQuantity,
    causes: &[String],
    subjects: &[ComparedSubject],
    replicates: usize,
) -> Result<EventProcessVpcSummary, String> {
    if subjects.is_empty() {
        return Err(format!(
            "the endpoint `{endpoint}` has no subject with a scored record to check"
        ));
    }
    let mut names: Vec<String> = Vec::new();
    for subject in subjects {
        if !names.contains(&subject.stratum) {
            names.push(subject.stratum.clone());
        }
    }
    let lower_p = (1.0 - request.interval) / 2.0;
    let mut strata = Vec::new();
    for name in crate::vpc::order_strata(request.stratify.as_ref(), names) {
        let members: Vec<&ComparedSubject> =
            subjects.iter().filter(|s| s.stratum == name).collect();
        let observed: Vec<&EventHistory> = members.iter().map(|s| &s.observed).collect();
        let observed_curves = estimate(quantity, causes, &observed)
            .map_err(|e| format!("the observed histories: {e}"))?;
        // The replicates' bounds of each curve at each time.
        let mut read: Vec<Vec<Vec<(f64, f64)>>> =
            vec![vec![Vec::new(); request.times.len()]; observed_curves.len()];
        let mut absent = 0usize;
        for replicate in 0..replicates {
            let histories: Vec<&EventHistory> = members
                .iter()
                .filter_map(|s| s.simulated[replicate].as_ref())
                .collect();
            absent += members.len() - histories.len();
            if histories.is_empty() {
                continue;
            }
            let curves = estimate(quantity, causes, &histories)
                .map_err(|e| format!("replicate {replicate}: {e}"))?;
            for (curve, read) in curves.iter().zip(&mut read) {
                for (t, values) in request.times.iter().zip(read) {
                    values.extend(curve.at(*t));
                }
            }
        }
        if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
            return Err(format!(
                "{absent} subject simulations are absent and the failure policy refuses the check"
            ));
        }
        let assessed = quantity == EventQuantity::EventFreeByAssessment;
        let curves = observed_curves
            .iter()
            .zip(&read)
            .enumerate()
            .map(|(index, (curve, read))| {
                let points = request
                    .times
                    .iter()
                    .zip(read)
                    .map(|(&time, values)| {
                        let lowers = sorted(values.iter().map(|v| v.0).collect());
                        let uppers = sorted(values.iter().map(|v| v.1).collect());
                        let bounds = curve.at(time);
                        EventProcessPoint {
                            time,
                            observed: bounds.filter(|b| b.0 == b.1).map(|b| b.0),
                            observed_bounds: bounds.filter(|b| b.0 != b.1).map(|b| [b.0, b.1]),
                            at_risk: at_risk(&observed, time),
                            median: if assessed {
                                None
                            } else {
                                quantile_of(&lowers, 0.5, request.quantile_type)
                            },
                            lower: quantile_of(&lowers, lower_p, request.quantile_type),
                            upper: quantile_of(&uppers, 1.0 - lower_p, request.quantile_type),
                            defined_replicates: values.len(),
                        }
                    })
                    .collect();
                let (observed_steps, observed_intervals) = match curve {
                    EventCurve::Steps { steps, .. } => (steps.clone(), Vec::new()),
                    EventCurve::Turnbull(intervals) => (Vec::new(), intervals.clone()),
                };
                EventProcessCurve {
                    cause: (quantity == EventQuantity::CumulativeIncidence)
                        .then(|| causes[index].clone()),
                    observed_steps,
                    observed_intervals,
                    points,
                }
            })
            .collect();
        let events_of = |h: &EventHistory| h.events.len() + usize::from(h.assessed.is_some());
        strata.push(EventProcessStratum {
            name,
            subjects: observed.len(),
            events: observed.iter().map(|h| events_of(h)).sum(),
            event_free_subjects: observed.iter().filter(|h| events_of(h) == 0).count(),
            observed_last: observed.iter().map(|h| h.last).fold(0.0, f64::max),
            curves,
            simulated_absent: absent,
        });
    }
    let absent: usize = strata.iter().map(|s| s.simulated_absent).sum();
    let mut notes = Vec::new();
    if absent > 0 {
        notes.push(format!(
            "{absent} subject simulations absent (failed), left out of their replicate's curve and \
             counted"
        ));
    }
    if quantity == EventQuantity::EventFreeByAssessment {
        notes.push(
            "assessments leave the curve undetermined between them: the bounds of Turnbull's \
             estimate are compared, and no event time is imputed"
                .into(),
        );
    }
    Ok(EventProcessVpcSummary {
        schema_version: EVENT_PROCESS_VPC_SUMMARY_SCHEMA.into(),
        request: request.clone(),
        request_digest: digest(request),
        endpoint: endpoint.into(),
        quantity,
        estimator: quantity.estimator().into(),
        time_unit: None,
        replicates,
        simulated_under: None,
        strata,
        unscored_subjects: 0,
        selection: None,
        notes,
        sources: BTreeMap::new(),
    })
}
