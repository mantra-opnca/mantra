//! Kaplan–Meier VPCs (issue #87, slice 3; `docs/vpc.md`, "Time-to-event endpoints"): for an
//! event-time endpoint, the observed Kaplan–Meier survival curve against each replicate's, read at
//! declared times and summarized across replicates.
//!
//! A record's value is its event time; a record censored above its limit (`uloq` only) is
//! right-censored there. A declared administrative censoring time censors both sides alike: the
//! simulator draws an event time at an observed event record with no follow-up limit, so without
//! it the simulated curves would follow every subject for ever while the observed ones do not.
//! Left- and interval-censored records are refused by name. At one time events are counted before
//! censorings (a subject censored at `t` is at risk at `t`). A curve is read at a time no later
//! than its largest time and is undefined beyond it, unless it reached zero (the last subject had
//! the event).

use crate::records::{
    observed_event_time, simulated_event_time, CheckRecord, EventTime, RecordKey, SimulatedValue,
};
use crate::vpc::{digest, quantile_of, sorted, ExcludedRecord, FailurePolicy, Stratify};
use mantra_types::quantile::QuantileType;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SURVIVAL_VPC_REQUEST_SCHEMA: &str = "mantra.survival-vpc-request/v1alpha1";
pub const SURVIVAL_VPC_SUMMARY_SCHEMA: &str = "mantra.survival-vpc-summary/v1alpha1";

/// `mantra.survival-vpc-request/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra Kaplan-Meier VPC request")]
pub struct SurvivalVpcRequest {
    /// Always `mantra.survival-vpc-request/v1alpha1`.
    pub schema_version: String,
    /// The event-time endpoint checked; required where the model has more than one, absent the
    /// model's only endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The times the curves are read at, ascending, in the event times' unit.
    pub times: Vec<f64>,
    /// Event times beyond it are censored at it, observed and simulated alike.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub administrative_censoring: Option<f64>,
    pub quantile_type: QuantileType,
    /// The level of the interval of the replicates' survival at each time, in (0, 1).
    pub interval: f64,
    /// Strata by a subject's baseline covariate, reported in the declaration's order; absent,
    /// every subject is in one stratum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stratify: Option<Stratify>,
    /// The subjects compared, by baseline covariate conditions alone (`docs/vpc.md`, "Selecting
    /// records"): an event record's time is its outcome, so a time window or dose number is
    /// refused; follow-up is bounded by `times` and `administrative_censoring`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<crate::selection::RecordSelection>,
    /// What the simulations assume of follow-up and dropout, printed on the figure. Required.
    pub design_assumptions: String,
    /// What an absent simulated event time does: `keep_in_denominator` counts it, `refuse`
    /// refuses the check.
    pub failure_policy: FailurePolicy,
}

impl SurvivalVpcRequest {
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != SURVIVAL_VPC_REQUEST_SCHEMA {
            out.push(format!(
                "schema_version: expected {SURVIVAL_VPC_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if self.times.is_empty()
            || self.times.iter().any(|t| !(t.is_finite() && *t >= 0.0))
            || self
                .times
                .windows(2)
                .any(|w| w[1].partial_cmp(&w[0]) != Some(std::cmp::Ordering::Greater))
        {
            out.push("times: one or more strictly increasing nonnegative times".into());
        }
        if let Some(c) = self.administrative_censoring {
            if !(c.is_finite() && c > 0.0) {
                out.push(format!(
                    "administrative_censoring: {c} is not a positive time"
                ));
            }
        }
        if !(self.interval > 0.0 && self.interval < 1.0) {
            out.push(format!("interval: {} is not in (0, 1)", self.interval));
        }
        if self.design_assumptions.trim().is_empty() {
            out.push(
                "design_assumptions: say what the simulations assume of follow-up and dropout"
                    .into(),
            );
        }
        if let Some(select) = &self.select {
            if select.reads_record_times() {
                out.push(
                    "select: a Kaplan-Meier check selects subjects by baseline covariates only; an event \
                     record's time is its outcome, so a time window or dose number would select on the \
                     outcome (bound follow-up with `times` and `administrative_censoring`)"
                        .into(),
                );
            }
            out.extend(select.problems("select"));
        }
        out
    }
}

/// One subject's time and whether it ends in the event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    pub time: f64,
    pub event: bool,
}

/// The Kaplan–Meier estimate: each distinct event time with the number at risk, the events and the
/// survival after it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KaplanMeierStep {
    pub time: f64,
    pub at_risk: usize,
    pub events: usize,
    pub survival: f64,
}

/// The Kaplan–Meier steps of `observations`, and their largest time: the Aalen–Johansen estimate
/// of one cause (`crate::incidence::aalen_johansen`), its event-free curve.
pub fn kaplan_meier(observations: &[Observation]) -> (Vec<KaplanMeierStep>, f64) {
    let pairs: Vec<(f64, Option<usize>)> = observations
        .iter()
        .map(|o| (o.time, o.event.then_some(0)))
        .collect();
    let (steps, last) = crate::incidence::aalen_johansen(&pairs, 1);
    (
        steps
            .into_iter()
            .map(|s| KaplanMeierStep {
                time: s.time,
                at_risk: s.at_risk,
                events: s.events[0],
                survival: s.event_free,
            })
            .collect(),
        last,
    )
}

/// The curve read at `t`: `None` beyond its largest time, unless it reached zero there (the
/// last subject had the event, so the curve cannot move again).
pub fn survival_at(steps: &[KaplanMeierStep], last: f64, t: f64) -> Option<f64> {
    if t > last && steps.last().is_none_or(|s| s.survival != 0.0) {
        return None;
    }
    Some(
        steps
            .iter()
            .take_while(|s| s.time <= t)
            .last()
            .map_or(1.0, |s| s.survival),
    )
}

/// The number at risk just before `t`.
fn at_risk(observations: &[Observation], t: f64) -> usize {
    observations.iter().filter(|o| o.time >= t).count()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurvivalPoint {
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
    /// Observed subjects at risk at the time.
    pub at_risk: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    /// Replicates whose curve reaches the time.
    pub defined_replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurvivalStratum {
    pub name: String,
    pub subjects: usize,
    pub events: usize,
    pub censored: usize,
    /// The observed curve's steps.
    pub observed_curve: Vec<KaplanMeierStep>,
    /// The observed curve's largest time.
    pub observed_last: f64,
    pub points: Vec<SurvivalPoint>,
    /// Simulated event times absent over every replicate (failed subject simulations).
    pub simulated_absent: usize,
}

/// `mantra.survival-vpc-summary/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra Kaplan-Meier VPC summary")]
pub struct SurvivalVpcSummary {
    pub schema_version: String,
    pub request: SurvivalVpcRequest,
    pub request_digest: String,
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_unit: Option<String>,
    pub replicates: usize,
    pub strata: Vec<SurvivalStratum>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedRecord>,
    pub other_states: BTreeMap<String, usize>,
    /// What the declared selection kept and left out, by reason.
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

pub struct SurvivalInputs<'a> {
    pub records: &'a [CheckRecord],
    pub strata: &'a BTreeMap<RecordKey, String>,
    pub simulated: &'a BTreeMap<RecordKey, Vec<SimulatedValue>>,
    pub replicates: usize,
}

fn administratively(o: Observation, limit: Option<f64>) -> Observation {
    match limit {
        Some(c) if o.time > c => Observation {
            time: c,
            event: false,
        },
        _ => o,
    }
}

/// The Kaplan–Meier check of `endpoint`'s event-time records.
pub fn summarize(
    request: &SurvivalVpcRequest,
    endpoint: &str,
    inputs: &SurvivalInputs,
) -> Result<SurvivalVpcSummary, String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the Kaplan-Meier VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let limit = request.administrative_censoring;
    let mut other_states: BTreeMap<String, usize> = BTreeMap::new();
    let mut compared: Vec<(&CheckRecord, Observation)> = Vec::new();
    for r in inputs.records.iter().filter(|r| r.endpoint == endpoint) {
        let observation = match observed_event_time(r)? {
            Some(EventTime::Event(t)) => Observation {
                time: t,
                event: true,
            },
            Some(EventTime::Censored(u)) => Observation {
                time: u,
                event: false,
            },
            Some(EventTime::Absent) | None => {
                *other_states
                    .entry(format!("{:?}", r.state).to_lowercase())
                    .or_default() += 1;
                continue;
            }
        };
        if !(observation.time.is_finite() && observation.time >= 0.0) {
            return Err(format!(
                "subject {} source row {}: the event time {} is not a nonnegative time",
                r.subject, r.source_row, observation.time
            ));
        }
        compared.push((r, administratively(observation, limit)));
    }
    if compared.is_empty() {
        return Err(format!(
            "the endpoint `{endpoint}` has no event or right-censored record to check"
        ));
    }
    let lower_p = (1.0 - request.interval) / 2.0;
    let mut names: Vec<String> = Vec::new();
    for (r, _) in &compared {
        let s = inputs
            .strata
            .get(&r.key())
            .cloned()
            .unwrap_or_else(|| "all".into());
        if !names.contains(&s) {
            names.push(s);
        }
    }
    let names = crate::vpc::order_strata(request.stratify.as_ref(), names);
    let mut strata = Vec::new();
    let mut absent_total = 0usize;
    for name in &names {
        let members: Vec<&(&CheckRecord, Observation)> = compared
            .iter()
            .filter(|(r, _)| {
                inputs
                    .strata
                    .get(&r.key())
                    .map(String::as_str)
                    .unwrap_or("all")
                    == name
            })
            .collect();
        let observed: Vec<Observation> = members.iter().map(|(_, o)| *o).collect();
        let (observed_curve, observed_last) = kaplan_meier(&observed);
        let mut per_time: Vec<Vec<f64>> = vec![Vec::new(); request.times.len()];
        let mut absent = 0usize;
        for rep in 0..inputs.replicates {
            let mut sims = Vec::with_capacity(members.len());
            for (r, _) in &members {
                // A Kaplan-Meier check reads no terminal event: `Unfollowed` is never drawn here.
                let o = match simulated_event_time(inputs.simulated[&r.key()][rep], r.uloq)
                    .map_err(|e| {
                        format!(
                            "subject {} source row {} in replicate {rep}: {e}",
                            r.subject, r.source_row
                        )
                    })? {
                    Some(EventTime::Event(t)) => Observation {
                        time: t,
                        event: true,
                    },
                    Some(EventTime::Censored(u)) => Observation {
                        time: u,
                        event: false,
                    },
                    Some(EventTime::Absent) => {
                        absent += 1;
                        continue;
                    }
                    None => {
                        return Err(format!(
                            "the simulated event time of subject {} source row {} in replicate {rep} is censored \
                             below a limit, which a Kaplan-Meier check has no treatment for",
                            r.subject, r.source_row
                        ))
                    }
                };
                sims.push(administratively(o, limit));
            }
            let (steps, last) = kaplan_meier(&sims);
            for (i, t) in request.times.iter().enumerate() {
                if let Some(s) = survival_at(&steps, last, *t) {
                    per_time[i].push(s);
                }
            }
        }
        if absent > 0 && request.failure_policy == FailurePolicy::Refuse {
            return Err(format!(
                "{absent} simulated event times are absent and the failure policy refuses the check"
            ));
        }
        absent_total += absent;
        let points = request
            .times
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let reps = sorted(per_time[i].clone());
                SurvivalPoint {
                    time: *t,
                    observed: survival_at(&observed_curve, observed_last, *t),
                    at_risk: at_risk(&observed, *t),
                    median: quantile_of(&reps, 0.5, request.quantile_type),
                    lower: quantile_of(&reps, lower_p, request.quantile_type),
                    upper: quantile_of(&reps, 1.0 - lower_p, request.quantile_type),
                    defined_replicates: reps.len(),
                }
            })
            .collect();
        strata.push(SurvivalStratum {
            name: name.clone(),
            subjects: observed.len(),
            events: observed.iter().filter(|o| o.event).count(),
            censored: observed.iter().filter(|o| !o.event).count(),
            observed_curve,
            observed_last,
            points,
            simulated_absent: absent,
        });
    }
    let mut notes = Vec::new();
    if absent_total > 0 {
        notes.push(format!(
            "{absent_total} simulated event times absent (failed subject simulations), left out of their replicate's curve and counted"
        ));
    }
    if let Some(c) = limit {
        notes.push(format!(
            "event times beyond {c} censored at {c}, observed and simulated alike"
        ));
    }
    Ok(SurvivalVpcSummary {
        schema_version: SURVIVAL_VPC_SUMMARY_SCHEMA.into(),
        request: request.clone(),
        request_digest: digest(request),
        endpoint: endpoint.into(),
        time_unit: None,
        replicates: inputs.replicates,
        strata,
        excluded: Vec::new(),
        other_states,
        selection: None,
        notes,
        sources: BTreeMap::new(),
        frem: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kaplan_meier_counts_events_before_censorings_at_one_time() {
        let o = |time, event| Observation { time, event };
        let (steps, last) = kaplan_meier(&[
            o(1.0, true),
            o(2.0, true),
            o(2.0, false),
            o(3.0, true),
            o(4.0, false),
        ]);
        assert_eq!(last, 4.0);
        assert_eq!(steps.len(), 3);
        // 5 at risk at 1, 4 at 2 (the censoring at 2 still at risk), 2 at 3.
        assert_eq!(
            (steps[0].at_risk, steps[1].at_risk, steps[2].at_risk),
            (5, 4, 2)
        );
        let s = 0.8 * 0.75 * 0.5;
        assert!((steps[2].survival - s).abs() < 1e-15);
        assert_eq!(survival_at(&steps, last, 0.5), Some(1.0));
        assert_eq!(survival_at(&steps, last, 2.5), Some(0.8 * 0.75));
        assert_eq!(survival_at(&steps, last, 4.0), Some(s));
        assert_eq!(survival_at(&steps, last, 4.5), None);
        // A curve that reaches zero stays there.
        let (steps, last) = kaplan_meier(&[o(1.0, true), o(2.0, true)]);
        assert_eq!(survival_at(&steps, last, 9.0), Some(0.0));
    }
}
