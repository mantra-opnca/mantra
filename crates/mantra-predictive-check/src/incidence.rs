//! Cumulative incidence for predictive checks of event times (issue #87, `docs/vpc.md`,
//! "Derived-metric checks"): each subject's outcome is the earliest event among its causes,
//! right-censored at the earliest censoring where that comes first; the curves are Kaplan–Meier
//! (as `1 - S`) for one cause and Aalen–Johansen for competing causes, never `1 - KM` of a cause
//! with the others censored.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A subject's outcome under the request's rules.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// The earliest event, of cause `cause` (an index of the view's causes).
    Event {
        time: f64,
        cause: usize,
    },
    Censored {
        time: f64,
    },
    /// A condition already met at the first visit (`prevalent: already_met`): not at risk.
    Prevalent,
    /// The outcome is not determined by the records (`reason`).
    Indeterminate {
        reason: String,
    },
    /// A failed subject simulation left a value the rules read absent.
    Absent,
}

/// One rule's outcome before the causes are combined.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RuleOutcome {
    Event(f64),
    Censored(f64),
    Prevalent,
    Indeterminate(String),
    Absent,
}

/// The earliest of `outcomes`, `cause` its index: an absent value makes it absent, a prevalent
/// condition prevalent and an undetermined one indeterminate; then the earliest event where no
/// censoring precedes it (an event at a censoring time comes first), else the earliest censoring.
pub(crate) fn earliest(outcomes: &[RuleOutcome]) -> Outcome {
    if outcomes.contains(&RuleOutcome::Absent) {
        return Outcome::Absent;
    }
    if outcomes.contains(&RuleOutcome::Prevalent) {
        return Outcome::Prevalent;
    }
    if let Some(reason) = outcomes.iter().find_map(|o| match o {
        RuleOutcome::Indeterminate(r) => Some(r.clone()),
        _ => None,
    }) {
        return Outcome::Indeterminate { reason };
    }
    let mut event: Option<(f64, usize)> = None;
    let mut censored: Option<f64> = None;
    for (i, o) in outcomes.iter().enumerate() {
        match o {
            RuleOutcome::Event(t) if event.is_none_or(|(e, _)| *t < e) => event = Some((*t, i)),
            RuleOutcome::Censored(t) if censored.is_none_or(|c| *t < c) => censored = Some(*t),
            _ => {}
        }
    }
    match (event, censored) {
        (Some((time, cause)), c) if c.is_none_or(|c| time <= c) => Outcome::Event { time, cause },
        (_, Some(time)) => Outcome::Censored { time },
        _ => unreachable!("every rule has an outcome"),
    }
}

/// One step of the cumulative incidence: a distinct event time with the number at risk, the
/// events of each cause, each cause's cumulative incidence after it and the probability of no
/// event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IncidenceStep {
    pub time: f64,
    pub at_risk: usize,
    pub events: Vec<usize>,
    pub incidence: Vec<f64>,
    pub event_free: f64,
}

/// The Aalen–Johansen estimate of each cause's cumulative incidence from `(time, cause)` pairs
/// (`None` a right-censoring), and the largest time. At one time events come before censorings;
/// `F_k(t_j) = F_k(t_{j-1}) + S(t_{j-1}) d_kj / n_j` and `S(t_j) = S(t_{j-1}) (1 - d_j / n_j)`.
/// With one cause it is `1 - S`, Kaplan–Meier's complement.
pub fn aalen_johansen(
    observations: &[(f64, Option<usize>)],
    causes: usize,
) -> (Vec<IncidenceStep>, f64) {
    let mut sorted_obs = observations.to_vec();
    sorted_obs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite times"));
    let mut steps = Vec::new();
    let mut at_risk = sorted_obs.len();
    let mut survival = 1.0;
    let mut incidence = vec![0.0; causes];
    let mut i = 0;
    while i < sorted_obs.len() {
        let t = sorted_obs[i].0;
        let mut j = i;
        let mut events = vec![0usize; causes];
        while j < sorted_obs.len() && sorted_obs[j].0 == t {
            if let Some(c) = sorted_obs[j].1 {
                events[c] += 1;
            }
            j += 1;
        }
        let d: usize = events.iter().sum();
        if d > 0 {
            let n = at_risk as f64;
            for (f, e) in incidence.iter_mut().zip(&events) {
                *f += survival * *e as f64 / n;
            }
            survival *= 1.0 - d as f64 / n;
            steps.push(IncidenceStep {
                time: t,
                at_risk,
                events,
                incidence: incidence.clone(),
                event_free: survival,
            });
        }
        at_risk -= j - i;
        i = j;
    }
    (steps, sorted_obs.last().map_or(0.0, |o| o.0))
}

/// Each cause's cumulative incidence read at `t`: `None` beyond the largest time, unless every
/// subject had an event by then (no one is left event-free, so the curve cannot move again).
pub fn incidence_at(steps: &[IncidenceStep], last: f64, causes: usize, t: f64) -> Option<Vec<f64>> {
    let settled = steps.last().is_some_and(|s| s.event_free == 0.0);
    if t > last && !settled {
        return None;
    }
    Some(
        steps
            .iter()
            .take_while(|s| s.time <= t)
            .last()
            .map_or_else(|| vec![0.0; causes], |s| s.incidence.clone()),
    )
}

/// One cause at one time: the observed cumulative incidence and the replicates' median and
/// interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IncidencePoint {
    pub cause: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<f64>,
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
pub struct EventPoint {
    pub time: f64,
    /// Observed subjects at risk just before the time.
    pub at_risk: usize,
    pub causes: Vec<IncidencePoint>,
}

/// Outcomes on one side, by kind.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutcomeCounts {
    /// Subjects (subject-replicates on the simulated side) the counts are of.
    pub subjects: usize,
    /// Events of each cause, in `causes` order.
    pub events: Vec<usize>,
    pub censored: usize,
    /// Already met at the first visit: out of the risk set.
    pub prevalent: usize,
    /// Out of the curves because the records do not determine the outcome, by reason.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub indeterminate: BTreeMap<String, usize>,
    /// A failed subject simulation left a value absent.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub absent: usize,
    /// A terminal event ended follow-up before a later visit.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub follow_up_ended: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl OutcomeCounts {
    pub(crate) fn new(causes: usize) -> Self {
        Self {
            events: vec![0; causes],
            ..Self::default()
        }
    }

    pub(crate) fn count(&mut self, outcome: &Outcome, cut: bool) {
        self.subjects += 1;
        match outcome {
            Outcome::Event { cause, .. } => self.events[*cause] += 1,
            Outcome::Censored { .. } => self.censored += 1,
            Outcome::Prevalent => self.prevalent += 1,
            Outcome::Indeterminate { reason } => {
                *self.indeterminate.entry(reason.clone()).or_default() += 1
            }
            Outcome::Absent => self.absent += 1,
        }
        if cut {
            self.follow_up_ended += 1;
        }
    }
}

/// The share of a stratum's subjects already meeting the event's condition at their first visit,
/// observed against the replicates'.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrevalentShare {
    pub observed: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventStratum {
    pub name: String,
    pub observed: OutcomeCounts,
    /// Over every replicate.
    pub simulated: OutcomeCounts,
    /// The observed curve's steps.
    pub observed_curve: Vec<IncidenceStep>,
    /// The observed curve's largest time.
    pub observed_last: f64,
    pub points: Vec<EventPoint>,
    /// Where any subject, observed or simulated, is prevalent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prevalent: Option<PrevalentShare>,
}

/// `kaplan_meier` (one event, reported as `1 - S`) or `aalen_johansen` (competing events).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Estimator {
    KaplanMeier,
    AalenJohansen,
}

/// The `(time, cause)` pairs a curve is formed from: events and censorings; prevalent,
/// indeterminate and absent subjects are not at risk.
pub(crate) fn at_risk_pairs(outcomes: &[Outcome]) -> Vec<(f64, Option<usize>)> {
    outcomes
        .iter()
        .filter_map(|o| match o {
            Outcome::Event { time, cause } => Some((*time, Some(*cause))),
            Outcome::Censored { time } => Some((*time, None)),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aalen_johansen_splits_the_events_by_cause_and_reduces_to_kaplan_meier() {
        let pairs = [
            (1.0, Some(0)),
            (2.0, Some(1)),
            (2.0, None),
            (3.0, Some(0)),
            (4.0, None),
        ];
        let (steps, last) = aalen_johansen(&pairs, 2);
        assert_eq!(last, 4.0);
        assert_eq!(steps.len(), 3);
        // 5 at risk at 1, 4 at 2, 2 at 3.
        let f0 = 1.0 / 5.0 + 0.8 * 0.75 * 0.5;
        let f1 = 0.8 / 4.0;
        let s = steps.last().unwrap();
        assert!((s.incidence[0] - f0).abs() < 1e-15);
        assert!((s.incidence[1] - f1).abs() < 1e-15);
        assert!((s.event_free + f0 + f1 - 1.0).abs() < 1e-15);
        assert_eq!(incidence_at(&steps, last, 2, 0.5), Some(vec![0.0, 0.0]));
        assert_eq!(incidence_at(&steps, last, 2, 4.5), None);
        // Every subject had an event: the curve is settled beyond its last time.
        let (steps, last) = aalen_johansen(&[(1.0, Some(0)), (2.0, Some(1))], 2);
        assert_eq!(incidence_at(&steps, last, 2, 9.0), Some(vec![0.5, 0.5]));
        // One cause: the complement of Kaplan-Meier.
        let one: Vec<(f64, Option<usize>)> =
            pairs.iter().map(|(t, c)| (*t, c.map(|_| 0))).collect();
        let (steps, _) = aalen_johansen(&one, 1);
        let (km, _) = crate::survival::kaplan_meier(
            &one.iter()
                .map(|(t, c)| crate::survival::Observation {
                    time: *t,
                    event: c.is_some(),
                })
                .collect::<Vec<_>>(),
        );
        for (a, b) in steps.iter().zip(&km) {
            assert!((a.incidence[0] - (1.0 - b.survival)).abs() < 1e-15);
        }
    }

    #[test]
    fn the_earliest_event_wins_unless_a_censoring_comes_first() {
        use RuleOutcome as R;
        assert_eq!(
            earliest(&[R::Censored(5.0), R::Event(3.0)]),
            Outcome::Event {
                time: 3.0,
                cause: 1
            }
        );
        assert_eq!(
            earliest(&[R::Censored(2.0), R::Event(3.0)]),
            Outcome::Censored { time: 2.0 }
        );
        // An event at a censoring time comes first.
        assert_eq!(
            earliest(&[R::Event(2.0), R::Censored(2.0)]),
            Outcome::Event {
                time: 2.0,
                cause: 0
            }
        );
        assert_eq!(earliest(&[R::Event(2.0), R::Prevalent]), Outcome::Prevalent);
        assert_eq!(
            earliest(&[R::Event(2.0), R::Indeterminate("x".into())]),
            Outcome::Indeterminate { reason: "x".into() }
        );
        assert_eq!(earliest(&[R::Absent, R::Prevalent]), Outcome::Absent);
    }
}
