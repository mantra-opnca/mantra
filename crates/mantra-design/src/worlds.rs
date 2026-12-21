//! Aggregation of a criterion over epistemic worlds (issue #66 stage 5).
//!
//! Each world (a parameter draw or a structural scenario) is evaluated over the same declared
//! subjects and the same keyed variability draws, the criterion is reduced *within* the world, and
//! the per-world values are aggregated here: a weighted mean (expected), the worst world (minimax) or
//! the mean of the worst tail (CVaR). "Worse" is defined by the criterion: a higher cost for a
//! minimised objective, a lower value for a maximised one, a violation of the declared relation for a
//! constraint. A world that failed (a draw the provider could not evaluate, a scenario that would not
//! run) stays in the denominator and makes the criterion not evaluable — it is never dropped.

use crate::evaluate::{Aggregation, CCriterion, Context, GroupOutput, RawCriterion};
use crate::report::{
    CriterionResult, Denominators, NotOkRealisation, WorldValue, NOT_OK_REALISATIONS_NAMED,
};
use crate::request::{Criterion, Direction, Relation, Role};

/// The aggregate of per-world values and which worlds it drew on.
pub(crate) struct Aggregate {
    pub value: f64,
    /// Indices (into the *evaluated* world list) that entered the aggregate.
    pub members: Vec<usize>,
    /// Weights of `members`, normalised to sum to one.
    pub weights: Vec<f64>,
    /// A tie at the aggregate's selection boundary: the gradient of the aggregate is not defined.
    pub tie: bool,
    pub name: String,
}

/// `Some(true)` when a larger value of the criterion is worse, `Some(false)` when a smaller one
/// is; `None` for a report criterion, which has no direction.
pub(crate) fn higher_is_worse(spec: &Criterion) -> Option<bool> {
    match spec.role {
        Role::Objective => Some(!matches!(
            spec.direction.unwrap_or(Direction::Minimize),
            Direction::Maximize
        )),
        Role::HardConstraint | Role::SoftConstraint => {
            spec.relation.map(|r| matches!(r, Relation::LessEqual))
        }
        Role::Report => None,
    }
}

pub(crate) fn aggregate(
    aggregation: Aggregation,
    spec: &Criterion,
    values: &[(f64, f64)],
) -> Aggregate {
    let n = values.len();
    let mean_of = |members: &[usize], name: String, tie: bool| {
        let total: f64 = members.iter().map(|i| values[*i].0).sum();
        let weights: Vec<f64> = members.iter().map(|i| values[*i].0 / total).collect();
        let value = members
            .iter()
            .zip(&weights)
            .map(|(i, w)| w * values[*i].1)
            .sum();
        Aggregate {
            value,
            members: members.to_vec(),
            weights,
            tie,
            name,
        }
    };
    let all: Vec<usize> = (0..n).collect();
    let effective = match (aggregation, higher_is_worse(spec)) {
        (Aggregation::WeightedMean, _) => Aggregation::WeightedMean,
        (other, Some(_)) => other,
        // A report criterion has no notion of worse: it is always the weighted mean.
        (_, None) => Aggregation::WeightedMean,
    };
    match effective {
        Aggregation::WeightedMean => {
            let name = if aggregation == Aggregation::WeightedMean {
                "weighted_mean".to_string()
            } else {
                "weighted_mean (report criterion: no direction)".to_string()
            };
            mean_of(&all, name, false)
        }
        Aggregation::Worst | Aggregation::Cvar(_) => {
            let higher = higher_is_worse(spec).expect("checked above");
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| {
                let (x, y) = (values[*a].1, values[*b].1);
                if higher {
                    y.total_cmp(&x)
                } else {
                    x.total_cmp(&y)
                }
            });
            let k = match effective {
                Aggregation::Worst => 1,
                Aggregation::Cvar(f) => ((f * n as f64).ceil() as usize).clamp(1, n),
                Aggregation::WeightedMean => unreachable!(),
            };
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()));
            let tie = k < n && close(values[order[k - 1]].1, values[order[k]].1);
            mean_of(&order[..k], effective.name(), tie)
        }
    }
}

impl Context<'_> {
    /// The criterion aggregated over worlds. One world is exactly the single-world evaluation.
    pub(crate) fn evaluate_criterion_worlds(
        &self,
        criterion: &CCriterion,
        worlds: &[std::result::Result<Vec<GroupOutput>, String>],
    ) -> CriterionResult {
        if worlds.len() == 1 {
            return match &worlds[0] {
                Ok(outputs) => self.evaluate_criterion(criterion, outputs),
                Err(message) => self.finalize_criterion(
                    criterion,
                    RawCriterion {
                        value: None,
                        denominators: Denominators {
                            requested: 0,
                            evaluated: 0,
                            failed: 0,
                            not_ok: 0,
                            summarised: 0,
                            weights: None,
                        },
                        not_ok_realisations: Vec::new(),
                        not_evaluable: Some(message.clone()),
                    },
                ),
            };
        }
        let mut per_world = Vec::new();
        let mut failures = Vec::new();
        let mut totals = Denominators {
            requested: 0,
            evaluated: 0,
            failed: 0,
            not_ok: 0,
            summarised: 0,
            weights: None,
        };
        let mut by_world = Vec::new();
        let mut not_ok_realisations = Vec::new();
        for (world, outputs) in self.worlds.iter().zip(worlds) {
            let raw = match outputs {
                Ok(outputs) => Ok(self.raw_criterion(criterion, outputs)),
                Err(message) => Err(message.clone()),
            };
            match raw {
                Ok(raw) => {
                    totals.requested += raw.denominators.requested;
                    totals.evaluated += raw.denominators.evaluated;
                    totals.failed += raw.denominators.failed;
                    totals.not_ok += raw.denominators.not_ok;
                    totals.summarised += raw.denominators.summarised;
                    let room = NOT_OK_REALISATIONS_NAMED.saturating_sub(not_ok_realisations.len());
                    not_ok_realisations.extend(raw.not_ok_realisations.into_iter().take(room).map(
                        |realisation| NotOkRealisation {
                            world: Some(world.id.clone()),
                            ..realisation
                        },
                    ));
                    match (raw.value, raw.not_evaluable) {
                        (Some(value), None) => {
                            per_world.push((per_world.len(), world.weight, value));
                            by_world.push(WorldValue {
                                world: world.id.clone(),
                                weight: world.weight,
                                value: Some(value),
                                failure: None,
                                in_aggregate: false,
                            });
                        }
                        (_, reason) => {
                            let reason = reason.unwrap_or_else(|| "no value".into());
                            failures.push(format!("{}: {reason}", world.id));
                            by_world.push(WorldValue {
                                world: world.id.clone(),
                                weight: world.weight,
                                value: None,
                                failure: Some(reason),
                                in_aggregate: false,
                            });
                        }
                    }
                }
                Err(message) => {
                    failures.push(format!("{}: {message}", world.id));
                    by_world.push(WorldValue {
                        world: world.id.clone(),
                        weight: world.weight,
                        value: None,
                        failure: Some(message),
                        in_aggregate: false,
                    });
                }
            }
        }
        if !failures.is_empty() {
            let mut result = self.finalize_criterion(
                criterion,
                RawCriterion {
                    value: None,
                    denominators: totals,
                    not_ok_realisations,
                    not_evaluable: Some(format!(
                        "{} of {} worlds not evaluable (a failed world stays in the denominator, \
never dropped): {}",
                        failures.len(),
                        self.worlds.len(),
                        failures.join("; ")
                    )),
                },
            );
            result.by_world = by_world;
            return result;
        }
        let values: Vec<(f64, f64)> = per_world.iter().map(|(_, w, v)| (*w, *v)).collect();
        let aggregate = aggregate(self.aggregation, &criterion.spec, &values);
        for member in &aggregate.members {
            by_world[*member].in_aggregate = true;
        }
        let mut result = self.finalize_criterion(
            criterion,
            RawCriterion {
                value: Some(aggregate.value),
                denominators: totals,
                not_ok_realisations,
                not_evaluable: None,
            },
        );
        result.by_world = by_world;
        result.aggregation = Some(aggregate.name);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn criterion(role: &str, extra: serde_json::Value) -> Criterion {
        let mut value = json!({
            "id": "c", "role": role,
            "statistic": {"kind": "metric_summary", "summary": "mean",
                           "metric": {"target": {"endpoint": "DV"},
                                       "trajectory": {"kind": "continuous_prediction",
                                                       "window": {"start": 0.0, "end": 1.0},
                                                       "event_side": "after"},
                                       "metric": {"kind": "integral"}}}});
        for (key, field) in extra.as_object().unwrap() {
            value[key] = field.clone();
        }
        serde_json::from_value(value).unwrap()
    }

    fn minimise() -> Criterion {
        criterion("objective", json!({"direction": "minimize"}))
    }

    /// (weight, value) pairs.
    const WORLDS: [(f64, f64); 5] = [(1.0, 4.0), (1.0, 9.0), (2.0, 1.0), (1.0, 9.0), (1.0, 2.0)];

    #[test]
    fn the_weighted_mean_normalises_the_weights_and_uses_every_world() {
        let aggregate = aggregate(Aggregation::WeightedMean, &minimise(), &WORLDS);
        // (4 + 9 + 2 * 1 + 9 + 2) / 6
        assert!((aggregate.value - 26.0 / 6.0).abs() < 1e-15);
        assert_eq!(aggregate.members, vec![0, 1, 2, 3, 4]);
        assert!((aggregate.weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((aggregate.weights[2] - 2.0 / 6.0).abs() < 1e-15);
        assert!(!aggregate.tie);
        assert_eq!(aggregate.name, "weighted_mean");
    }

    #[test]
    fn worst_is_the_largest_value_for_a_minimised_objective_and_the_smallest_for_a_maximised_one() {
        let worst = aggregate(Aggregation::Worst, &minimise(), &WORLDS[..3]);
        assert_eq!((worst.value, worst.members.clone()), (9.0, vec![1]));
        assert_eq!(worst.name, "worst_case");
        let maximise = criterion("objective", json!({"direction": "maximize"}));
        let worst = aggregate(Aggregation::Worst, &maximise, &WORLDS[..3]);
        assert_eq!((worst.value, worst.members.clone()), (1.0, vec![2]));
    }

    #[test]
    fn worse_for_a_constraint_follows_its_relation() {
        let upper = criterion("hard_constraint", json!({"relation": "<=", "bound": 5.0}));
        let lower = criterion("hard_constraint", json!({"relation": ">=", "bound": 5.0}));
        let soft_lower = criterion(
            "soft_constraint",
            json!({"relation": ">=", "bound": 5.0, "weight": 1.0, "scale": 1.0}),
        );
        assert_eq!(higher_is_worse(&upper), Some(true));
        assert_eq!(higher_is_worse(&lower), Some(false));
        assert_eq!(higher_is_worse(&soft_lower), Some(false));
        assert_eq!(higher_is_worse(&criterion("report", json!({}))), None);
        assert_eq!(higher_is_worse(&minimise()), Some(true));
        // An objective with no direction is minimised.
        assert_eq!(
            higher_is_worse(&criterion("objective", json!({}))),
            Some(true)
        );
        let worst = aggregate(Aggregation::Worst, &lower, &WORLDS[..3]);
        assert_eq!((worst.value, worst.members), (1.0, vec![2]));
    }

    #[test]
    fn cvar_averages_the_worst_ceil_f_n_worlds_by_their_weights() {
        // f = 0.4 of five worlds: the worst two are the 9s (indices 1 and 3).
        let tail = aggregate(Aggregation::Cvar(0.4), &minimise(), &WORLDS);
        let mut members = tail.members.clone();
        members.sort_unstable();
        assert_eq!(members, vec![1, 3]);
        assert_eq!(tail.value, 9.0);
        // f = 0.5 of five is 2.5, rounded up to three worlds: 9, 9 and the 4.
        let tail = aggregate(Aggregation::Cvar(0.5), &minimise(), &WORLDS);
        assert_eq!(tail.members.len(), 3);
        assert!((tail.value - (9.0 + 9.0 + 4.0) / 3.0).abs() < 1e-15);
        assert_eq!(tail.name, "cvar_0.5");
        // A weight enters the tail mean: worlds (w=3, 10) and (w=1, 2), f = 1 averages both.
        let weighted = aggregate(
            Aggregation::Cvar(1.0),
            &minimise(),
            &[(3.0, 10.0), (1.0, 2.0)],
        );
        assert!((weighted.value - (0.75 * 10.0 + 0.25 * 2.0)).abs() < 1e-15);
        // A vanishing fraction still takes one world.
        let one = aggregate(Aggregation::Cvar(1e-9), &minimise(), &WORLDS);
        assert_eq!(one.members.len(), 1);
    }

    #[test]
    fn a_tie_at_the_selection_boundary_is_reported() {
        // Worst of (9, 9): the boundary between the chosen world and the next is a tie.
        let tied = aggregate(
            Aggregation::Worst,
            &minimise(),
            &[(1.0, 9.0), (1.0, 9.0), (1.0, 1.0)],
        );
        assert!(tied.tie);
        // CVaR over the worst two of (9, 9, 9): tie with the third; over all three: no boundary.
        let all_equal = [(1.0, 9.0), (1.0, 9.0), (1.0, 9.0)];
        assert!(aggregate(Aggregation::Cvar(0.6), &minimise(), &all_equal).tie);
        assert!(!aggregate(Aggregation::Cvar(1.0), &minimise(), &all_equal).tie);
        // Distinct values are no tie, however close in absolute terms.
        assert!(
            !aggregate(
                Aggregation::Worst,
                &minimise(),
                &[(1.0, 9.0), (1.0, 9.0 - 1e-9)]
            )
            .tie
        );
        // The tolerance is relative: two huge values one part in 1e-13 apart tie.
        assert!(
            aggregate(
                Aggregation::Worst,
                &minimise(),
                &[(1.0, 1e12), (1.0, 1e12 - 0.1)]
            )
            .tie
        );
    }

    #[test]
    fn a_report_criterion_has_no_worse_so_it_is_always_the_weighted_mean() {
        let report = criterion("report", json!({}));
        for aggregation in [Aggregation::Worst, Aggregation::Cvar(0.2)] {
            let aggregate = aggregate(aggregation, &report, &WORLDS);
            assert!((aggregate.value - 26.0 / 6.0).abs() < 1e-15);
            assert_eq!(aggregate.members.len(), 5);
            assert_eq!(
                aggregate.name,
                "weighted_mean (report criterion: no direction)"
            );
        }
        // Under the weighted mean itself the plain name is kept.
        assert_eq!(
            aggregate(Aggregation::WeightedMean, &report, &WORLDS).name,
            "weighted_mean"
        );
    }
}
