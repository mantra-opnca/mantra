//! The selection rule applied to a sweep's ledger: a pure function of the candidates' evidence in
//! canonical order, so neither the order trials completed in nor the number in flight can move
//! it. Gates first (each recorded as the value it read), then whether the objectives the rule
//! ranks may be ranked together, then the declared constraints, then the lexicographic order
//! with its tie rule. A candidate with no score is never ranked and never wins.

use crate::request::{Direction, Metric, OrderKey, SelectionRule, StoppingRule};
use mantra_project::tuning::{CandidateStatus, GateCheck, IndeterminateReason};
use std::collections::BTreeMap;

/// What a candidate's full-data fit showed, as the gates read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateFacts {
    pub converged: bool,
    /// The result's status is `success`, not `partial`.
    pub completed: bool,
    /// The fit has an uncertainty report and it is qualified.
    pub uncertainty_qualified: bool,
    pub audit_clear: bool,
    /// The objective by its declared name.
    pub objective_declaration: String,
}

/// Where a candidate's trials left it before the rule reads it.
#[derive(Debug, Clone, PartialEq)]
pub enum EntryState {
    /// Every trial the protocol needs ended and the candidate was scored.
    Scored {
        facts: GateFacts,
        /// By metric: a value, or why the candidate has none (an information criterion of a
        /// posterior mode).
        metrics: BTreeMap<Metric, Result<f64, String>>,
    },
    /// A trial failed or the candidate could not be scored.
    Failed(String),
    /// A trial was cancelled.
    Cancelled(String),
    NotRunStopped,
    NotRunBudget,
    PastStopPoint,
}

/// One candidate of the ledger, in canonical order.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerEntry {
    pub key: String,
    pub label: String,
    pub state: EntryState,
    /// The value of every numerical-accuracy axis, by axis id.
    pub accuracy_values: BTreeMap<String, String>,
}

/// What the rule decided.
#[derive(Debug, Clone, PartialEq)]
pub enum Decided {
    Selected(usize),
    Indeterminate(IndeterminateReason, String),
}

/// The rule's verdict on every candidate and on the sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// Per entry, in canonical order.
    pub statuses: Vec<(CandidateStatus, Option<String>)>,
    pub eligibility: Vec<Vec<GateCheck>>,
    pub decided: Decided,
    /// The rule, in words, and what it found.
    pub rationale: String,
    /// Whether the candidates differ on a numerical-accuracy axis.
    pub accuracy_study: bool,
}

fn better(direction: Direction, a: f64, b: f64) -> bool {
    match direction {
        Direction::Minimize => a < b,
        Direction::Maximize => a > b,
    }
}

/// The gates a scored candidate passes or fails, each as the value it read.
pub fn gate_checks(rule: &SelectionRule, needed: &[Metric], entry: &EntryState) -> Vec<GateCheck> {
    let EntryState::Scored { facts, metrics } = entry else {
        return Vec::new();
    };
    let gates = &rule.gates;
    let mut checks = Vec::new();
    let mut check = |gate: &str, holds: bool, value: String| {
        checks.push(GateCheck {
            gate: gate.into(),
            holds,
            value,
        })
    };
    if gates.converged {
        check("converged", facts.converged, facts.converged.to_string());
    }
    if gates.completed {
        check(
            "completed",
            facts.completed,
            if facts.completed {
                "success"
            } else {
                "partial"
            }
            .into(),
        );
    }
    if gates.uncertainty_qualified {
        check(
            "uncertainty_qualified",
            facts.uncertainty_qualified,
            facts.uncertainty_qualified.to_string(),
        );
    }
    if gates.conditional_hessian_audit_clear {
        check(
            "conditional_hessian_audit_clear",
            facts.audit_clear,
            facts.audit_clear.to_string(),
        );
    }
    if let Some(class) = &gates.objective_class {
        check(
            "objective_class",
            &facts.objective_declaration == class,
            facts.objective_declaration.clone(),
        );
    }
    for metric in needed {
        match metrics.get(metric) {
            Some(Ok(value)) if value.is_finite() => {}
            Some(Ok(value)) => check(
                &format!("metric {}", metric.word()),
                false,
                format!("not finite: {value}"),
            ),
            Some(Err(why)) => check(&format!("metric {}", metric.word()), false, why.clone()),
            None => check(
                &format!("metric {}", metric.word()),
                false,
                "not computed".into(),
            ),
        }
    }
    checks
}

fn metric_of(entry: &LedgerEntry, metric: Metric) -> f64 {
    match &entry.state {
        EntryState::Scored { metrics, .. } => match metrics.get(&metric) {
            Some(Ok(value)) => *value,
            _ => f64::NAN,
        },
        _ => f64::NAN,
    }
}

fn render_rule(rule: &SelectionRule) -> String {
    let gates = &rule.gates;
    let mut declared = Vec::new();
    for (on, name) in [
        (gates.converged, "converged"),
        (gates.completed, "completed"),
        (gates.uncertainty_qualified, "uncertainty qualified"),
        (
            gates.conditional_hessian_audit_clear,
            "conditional-Hessian audit clear",
        ),
    ] {
        if on {
            declared.push(name.to_string());
        }
    }
    if let Some(class) = &gates.objective_class {
        declared.push(format!("objective {class}"));
    }
    let constraints: Vec<String> = rule
        .constraints
        .iter()
        .map(|c| {
            format!(
                "{} within {} of the best eligible",
                c.metric.word(),
                c.within
            )
        })
        .collect();
    let order: Vec<String> = rule
        .order
        .iter()
        .map(|k| {
            format!(
                "{} ({})",
                k.metric.word(),
                match k.direction {
                    Direction::Minimize => "minimize",
                    Direction::Maximize => "maximize",
                }
            )
        })
        .collect();
    format!(
        "gates [{}]; constraints [{}]; order [{}]; ties {}",
        declared.join(", "),
        constraints.join(", "),
        order.join(", then "),
        match rule.ties.rule {
            crate::request::TieBreak::CanonicalOrder => "to the first in canonical order",
            crate::request::TieBreak::Indeterminate => "select nothing",
        }
    )
}

/// The rule's criteria as a decision records them.
pub fn criteria(rule: &SelectionRule) -> Vec<String> {
    vec![render_rule(rule)]
}

/// Applies `rule` to `entries` (in canonical order). `incompatible(i, j)` names the ranking checks
/// that fail between two scored candidates' objectives (empty where they may be ranked
/// together): the project comparison's own rule (`comparison::commensurability`).
pub fn select(
    entries: &[LedgerEntry],
    rule: &SelectionRule,
    incompatible: &dyn Fn(usize, usize) -> Vec<String>,
) -> Selection {
    let mut needed: Vec<Metric> = rule.order.iter().map(|k| k.metric).collect();
    needed.extend(rule.constraints.iter().map(|c| c.metric));
    needed.sort();
    needed.dedup();
    let mut statuses: Vec<(CandidateStatus, Option<String>)> = Vec::new();
    let mut eligibility = Vec::new();
    let mut eligible = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let checks = gate_checks(rule, &needed, &entry.state);
        let status = match &entry.state {
            EntryState::Scored { .. } => {
                let failing: Vec<String> = checks
                    .iter()
                    .filter(|c| !c.holds)
                    .map(|c| format!("{} ({})", c.gate, c.value))
                    .collect();
                if failing.is_empty() {
                    eligible.push(index);
                    (CandidateStatus::EligibleNotSelected, None)
                } else {
                    (
                        CandidateStatus::Ineligible,
                        Some(format!("failed {}", failing.join(", "))),
                    )
                }
            }
            EntryState::Failed(why) => (CandidateStatus::Failed, Some(why.clone())),
            EntryState::Cancelled(why) => (CandidateStatus::Cancelled, Some(why.clone())),
            EntryState::NotRunStopped => (
                CandidateStatus::NotRunStopped,
                Some("the stopping rule stopped the sweep before it".into()),
            ),
            EntryState::NotRunBudget => (
                CandidateStatus::NotRunBudget,
                Some("the budget was spent before it".into()),
            ),
            EntryState::PastStopPoint => (
                CandidateStatus::PastStopPoint,
                Some("launched past the stop point before the rule fired; never compared".into()),
            ),
        };
        statuses.push(status);
        eligibility.push(checks);
    }
    let considered = entries
        .iter()
        .filter(|e| {
            !matches!(
                e.state,
                EntryState::NotRunStopped | EntryState::NotRunBudget | EntryState::PastStopPoint
            )
        })
        .count();
    let accuracy_study = eligible
        .windows(2)
        .any(|w| entries[w[0]].accuracy_values != entries[w[1]].accuracy_values);
    let rule_text = render_rule(rule);
    let eligible_count = eligible.len();
    let finish = |statuses: Vec<(CandidateStatus, Option<String>)>,
                  eligibility: Vec<Vec<GateCheck>>,
                  decided: Decided,
                  found: String| Selection {
        statuses,
        eligibility,
        rationale: format!(
            "{rule_text}. {considered} candidates considered, {eligible_count} eligible after \
             the gates: {found}"
        ),
        decided,
        accuracy_study,
    };
    if eligible.is_empty() {
        return finish(
            statuses,
            eligibility,
            Decided::Indeterminate(
                IndeterminateReason::NoEligibleCandidate,
                "no candidate passed every gate".into(),
            ),
            "no candidate passed every gate, so nothing is selected.".into(),
        );
    }
    // Objectives are ranked or bounded only where they may be ranked together; in an
    // accuracy/cost study they are never ordered against each other.
    let orders_objective = rule.order.iter().any(|k| k.metric.reads_fit_objective());
    let reads_objective = orders_objective
        || rule
            .constraints
            .iter()
            .any(|c| c.metric.reads_fit_objective());
    if orders_objective && accuracy_study {
        let detail = "the eligible candidates differ on a numerical-accuracy axis: an \
                      accuracy/cost study never orders their objectives, whose shifts are no \
                      evidence for a model"
            .to_string();
        return finish(
            statuses,
            eligibility,
            Decided::Indeterminate(IndeterminateReason::IncompatibleObjectives, detail.clone()),
            detail,
        );
    }
    if reads_objective {
        let mut pairs = Vec::new();
        for (a, &i) in eligible.iter().enumerate() {
            for &j in &eligible[a + 1..] {
                let reasons = incompatible(i, j);
                if !reasons.is_empty() {
                    pairs.push(format!(
                        "{} and {}: {}",
                        entries[i].label,
                        entries[j].label,
                        reasons.join("; ")
                    ));
                }
            }
        }
        if !pairs.is_empty() {
            let detail = format!(
                "the rule ranks the fit objective, and these eligible candidates' objectives may \
                 not be ranked together: {}",
                pairs.join(" | ")
            );
            return finish(
                statuses,
                eligibility,
                Decided::Indeterminate(IndeterminateReason::IncompatibleObjectives, detail.clone()),
                detail,
            );
        }
    }
    // Constraints, each against the best eligible value of its metric.
    for constraint in &rule.constraints {
        let best = eligible
            .iter()
            .map(|&i| metric_of(&entries[i], constraint.metric))
            .fold(f64::INFINITY, f64::min);
        let mut kept = Vec::new();
        for &i in &eligible {
            let value = metric_of(&entries[i], constraint.metric);
            let holds = value - best <= constraint.within;
            eligibility[i].push(GateCheck {
                gate: format!(
                    "{} within {} of the best eligible",
                    constraint.metric.word(),
                    constraint.within
                ),
                holds,
                value: format!("{value} against {best}"),
            });
            if holds {
                kept.push(i);
            } else {
                statuses[i] = (
                    CandidateStatus::Ineligible,
                    Some(format!(
                        "{} {value} is more than {} above the best eligible {best}",
                        constraint.metric.word(),
                        constraint.within
                    )),
                );
            }
        }
        eligible = kept;
    }
    // The lexicographic order with its tie tolerances.
    let mut remaining = eligible.clone();
    let mut steps = Vec::new();
    for OrderKey { metric, direction } in &rule.order {
        let tolerance = rule.ties.tolerance.get(metric).copied().unwrap_or(0.0);
        let best = remaining
            .iter()
            .map(|&i| metric_of(&entries[i], *metric))
            .fold(None, |acc: Option<f64>, v| match acc {
                Some(b) if !better(*direction, v, b) => Some(b),
                _ => Some(v),
            })
            .expect("at least one eligible candidate");
        remaining.retain(|&i| (metric_of(&entries[i], *metric) - best).abs() <= tolerance);
        steps.push(format!(
            "{} best {best} ({} within {tolerance})",
            metric.word(),
            remaining.len()
        ));
        if remaining.len() == 1 {
            break;
        }
    }
    let labels = |set: &[usize]| {
        set.iter()
            .map(|&i| entries[i].label.clone())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (decided, found) = match remaining.as_slice() {
        [single] => (
            Decided::Selected(*single),
            format!("{} selects {}", steps.join("; "), entries[*single].label),
        ),
        tied => match rule.ties.rule {
            crate::request::TieBreak::CanonicalOrder => (
                Decided::Selected(tied[0]),
                format!(
                    "{}; {} tie and the first in canonical order, {}, is selected",
                    steps.join("; "),
                    labels(tied),
                    entries[tied[0]].label
                ),
            ),
            crate::request::TieBreak::Indeterminate => {
                let detail = format!(
                    "{}; {} tie and the tie rule selects none",
                    steps.join("; "),
                    labels(tied)
                );
                (
                    Decided::Indeterminate(IndeterminateReason::Tie, detail.clone()),
                    detail,
                )
            }
        },
    };
    if let Decided::Selected(index) = decided {
        statuses[index] = (CandidateStatus::Selected, None);
    }
    finish(statuses, eligibility, decided, found)
}

/// The stopping rule over a completed prefix in canonical order: the number of candidates whose
/// evidence the sweep reads, where the rule has fired. Every candidate that ended without
/// improving the best eligible value counts toward the patience, a failed one included.
pub fn stop_after(
    prefix: &[LedgerEntry],
    stopping: &StoppingRule,
    rule: &SelectionRule,
) -> Option<usize> {
    let StoppingRule::NoImprovement { metric, patience } = *stopping;
    let direction = rule
        .order
        .iter()
        .find(|k| k.metric == metric)
        .map(|k| k.direction)?;
    let mut best: Option<f64> = None;
    let mut since = 0u32;
    for (index, entry) in prefix.iter().enumerate() {
        let passes = gate_checks(rule, &[metric], &entry.state)
            .iter()
            .all(|c| c.holds)
            && matches!(entry.state, EntryState::Scored { .. });
        let value = metric_of(entry, metric);
        if passes && best.is_none_or(|b| better(direction, value, b)) {
            best = Some(value);
            since = 0;
        } else if best.is_some() {
            since += 1;
            if since >= patience {
                return Some(index + 1);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::{Gates, MetricConstraint, TieBreak, TieRule};

    fn facts(converged: bool, declaration: &str) -> GateFacts {
        GateFacts {
            converged,
            completed: true,
            uncertainty_qualified: true,
            audit_clear: true,
            objective_declaration: declaration.into(),
        }
    }

    fn scored(label: &str, converged: bool, objective: f64) -> LedgerEntry {
        LedgerEntry {
            key: format!("afp1:{label}"),
            label: label.into(),
            state: EntryState::Scored {
                facts: facts(converged, "LaplaceContinuous"),
                metrics: BTreeMap::from([
                    (Metric::Objective, Ok(objective)),
                    (Metric::Iterations, Ok(10.0)),
                ]),
            },
            accuracy_values: BTreeMap::new(),
        }
    }

    fn rule(tie: TieBreak) -> SelectionRule {
        SelectionRule {
            gates: Gates {
                converged: true,
                completed: false,
                uncertainty_qualified: false,
                conditional_hessian_audit_clear: false,
                objective_class: None,
            },
            constraints: Vec::new(),
            order: vec![OrderKey {
                metric: Metric::Objective,
                direction: Direction::Minimize,
            }],
            ties: TieRule {
                tolerance: BTreeMap::from([(Metric::Objective, 1e-6)]),
                rule: tie,
            },
        }
    }

    fn compatible(_: usize, _: usize) -> Vec<String> {
        Vec::new()
    }

    #[test]
    fn a_lower_objective_from_a_failed_or_unconverged_fit_never_wins() {
        let entries = vec![
            scored("c1", true, 10.0),
            scored("c2", false, 5.0),
            LedgerEntry {
                state: EntryState::Failed("trial failed".into()),
                ..scored("c3", true, 1.0)
            },
        ];
        let selection = select(&entries, &rule(TieBreak::CanonicalOrder), &compatible);
        assert_eq!(selection.decided, Decided::Selected(0));
        assert_eq!(selection.statuses[1].0, CandidateStatus::Ineligible);
        assert!(selection.statuses[1]
            .1
            .as_ref()
            .unwrap()
            .contains("converged"));
        assert_eq!(selection.statuses[2].0, CandidateStatus::Failed);
    }

    #[test]
    fn ties_are_resolved_by_the_declared_rule_and_nothing_eligible_is_indeterminate() {
        let entries = vec![scored("c1", true, 10.0), scored("c2", true, 10.0 + 1e-9)];
        let first = select(&entries, &rule(TieBreak::CanonicalOrder), &compatible);
        assert_eq!(first.decided, Decided::Selected(0));
        assert!(first.rationale.contains("first in canonical order"));
        let none = select(&entries, &rule(TieBreak::Indeterminate), &compatible);
        assert!(matches!(
            none.decided,
            Decided::Indeterminate(IndeterminateReason::Tie, _)
        ));
        assert!(none
            .statuses
            .iter()
            .all(|(s, _)| *s == CandidateStatus::EligibleNotSelected));
        let unconverged = vec![scored("c1", false, 1.0), scored("c2", false, 2.0)];
        let selection = select(&unconverged, &rule(TieBreak::CanonicalOrder), &compatible);
        assert!(matches!(
            selection.decided,
            Decided::Indeterminate(IndeterminateReason::NoEligibleCandidate, _)
        ));
    }

    #[test]
    fn incompatible_objectives_and_accuracy_studies_are_never_ranked() {
        let entries = vec![scored("c1", true, 10.0), scored("c2", true, 9.0)];
        let selection = select(&entries, &rule(TieBreak::CanonicalOrder), &|_, _| {
            vec!["objective declaration: LaplaceContinuous / AdaptiveGaussHermiteContinuous".into()]
        });
        assert!(matches!(
            selection.decided,
            Decided::Indeterminate(IndeterminateReason::IncompatibleObjectives, _)
        ));
        let mut loose = scored("c2", true, 9.0);
        loose.accuracy_values = BTreeMap::from([("tolerance".into(), "loose".into())]);
        let mut tight = scored("c1", true, 10.0);
        tight.accuracy_values = BTreeMap::from([("tolerance".into(), "tight".into())]);
        let study = select(
            &[tight.clone(), loose.clone()],
            &rule(TieBreak::CanonicalOrder),
            &compatible,
        );
        assert!(study.accuracy_study);
        assert!(matches!(
            study.decided,
            Decided::Indeterminate(IndeterminateReason::IncompatibleObjectives, _)
        ));
        // An accuracy/cost study selects by cost among the settings that agree.
        let mut cost = rule(TieBreak::CanonicalOrder);
        cost.constraints = vec![MetricConstraint {
            metric: Metric::Objective,
            within: 2.0,
        }];
        cost.order = vec![OrderKey {
            metric: Metric::Iterations,
            direction: Direction::Minimize,
        }];
        let EntryState::Scored { metrics, .. } = &mut loose.state else {
            unreachable!()
        };
        metrics.insert(Metric::Iterations, Ok(4.0));
        let study = select(&[tight, loose], &cost, &compatible);
        assert_eq!(study.decided, Decided::Selected(1));
    }

    #[test]
    fn the_stopping_rule_counts_candidates_that_do_not_improve_in_canonical_order() {
        let entries = vec![
            scored("c1", true, 10.0),
            scored("c2", true, 9.0),
            scored("c3", true, 9.5),
            LedgerEntry {
                state: EntryState::Failed("x".into()),
                ..scored("c4", true, 0.0)
            },
            scored("c5", true, 1.0),
        ];
        let stopping = StoppingRule::NoImprovement {
            metric: Metric::Objective,
            patience: 2,
        };
        let rule = rule(TieBreak::CanonicalOrder);
        assert_eq!(stop_after(&entries, &stopping, &rule), Some(4));
        assert_eq!(stop_after(&entries[..3], &stopping, &rule), None);
    }

    #[test]
    fn every_declared_gate_records_the_value_it_read_and_maximize_orders_up() {
        let mut rule = rule(TieBreak::CanonicalOrder);
        rule.gates = Gates {
            converged: true,
            completed: true,
            uncertainty_qualified: true,
            conditional_hessian_audit_clear: true,
            objective_class: Some("LaplaceContinuous".into()),
        };
        rule.order = vec![OrderKey {
            metric: Metric::Iterations,
            direction: Direction::Maximize,
        }];
        rule.constraints = vec![MetricConstraint {
            metric: Metric::Objective,
            within: 100.0,
        }];
        let mut entries = vec![scored("c1", true, 10.0), scored("c2", true, 11.0)];
        if let EntryState::Scored { metrics, .. } = &mut entries[1].state {
            metrics.insert(Metric::Iterations, Ok(30.0));
        }
        let selection = select(&entries, &rule, &compatible);
        assert_eq!(selection.decided, Decided::Selected(1));
        assert_eq!(
            selection.eligibility[0]
                .iter()
                .map(|g| g.gate.as_str())
                .collect::<Vec<_>>(),
            [
                "converged",
                "completed",
                "uncertainty_qualified",
                "conditional_hessian_audit_clear",
                "objective_class",
                "objective within 100 of the best eligible"
            ]
        );
        assert!(criteria(&rule)[0].contains("objective LaplaceContinuous"));
        // A metric that is missing, refused or not finite fails its gate by name.
        let mut entries = vec![scored("c1", true, 10.0), scored("c2", true, 10.0)];
        if let EntryState::Scored { metrics, facts } = &mut entries[0].state {
            metrics.insert(Metric::Iterations, Err("refused".into()));
            facts.completed = false;
        }
        if let EntryState::Scored { metrics, .. } = &mut entries[1].state {
            metrics.insert(Metric::Iterations, Ok(f64::NAN));
        }
        let selection = select(&entries, &rule, &compatible);
        assert!(matches!(
            selection.decided,
            Decided::Indeterminate(IndeterminateReason::NoEligibleCandidate, _)
        ));
        let reasons: Vec<String> = selection
            .statuses
            .iter()
            .filter_map(|s| s.1.clone())
            .collect();
        assert!(reasons[0].contains("refused") && reasons[1].contains("not finite"));
        let other = LedgerEntry {
            state: EntryState::Cancelled("x".into()),
            ..scored("c3", true, 1.0)
        };
        let budget = LedgerEntry {
            state: EntryState::NotRunBudget,
            ..scored("c4", true, 1.0)
        };
        let past = LedgerEntry {
            state: EntryState::PastStopPoint,
            ..scored("c5", true, 1.0)
        };
        let statuses = select(&[other, budget, past], &rule, &compatible).statuses;
        assert_eq!(
            statuses.iter().map(|s| s.0).collect::<Vec<_>>(),
            [
                CandidateStatus::Cancelled,
                CandidateStatus::NotRunBudget,
                CandidateStatus::PastStopPoint
            ]
        );
    }
}
