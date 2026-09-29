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
use crate::report::{CriterionResult, Denominators, WorldValue};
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
                        },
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
        };
        let mut by_world = Vec::new();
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
                not_evaluable: None,
            },
        );
        result.by_world = by_world;
        result.aggregation = Some(aggregate.name);
        result
    }
}
