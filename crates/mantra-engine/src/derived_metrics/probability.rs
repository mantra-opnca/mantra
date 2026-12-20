//! `probability_of_condition` (issue #255): `P[Y <comparison> c | prediction]` from the target
//! endpoint's own compiled observation distribution, exactly — never a Monte Carlo frequency.
//!
//! * Gaussian error kinds: `Phi((c - pred) / sd(pred))` from the kind's own variance; equality has
//!   no mass, so `>` and `>=` agree.
//! * Log-normal: `Phi((ln c - ln pred) / sigma_log)` for `c > 0`, zero mass at or below zero.
//! * A discrete compiled law (library counts, `binomial`, `beta_binomial`, a discrete mixture):
//!   the exact tail mass of its enumerated mass function, with the comparison's own inclusive or
//!   exclusive boundary (`P[Y >= k]` includes `k`, `P[Y > k]` does not).
//! * A continuous compiled law: its own left-censoring CDF, `P[Y < c] = exp(-censored_nll(lloq =
//!   c))`, the contribution a below-limit record is scored with.
//!
//! Anything else (a continuous law without a CDF, a hidden-Markov or aggregate endpoint, a density
//! that reads the record's clock) is refused by name.

use std::collections::BTreeMap;

use crate::derived_metrics::request::Comparison;
use crate::observation_law::{ObservationLaw, Support};
use mantra_model::{
    evaluate_likelihood_expression_for_record, LikelihoodFamily, LikelihoodRecord, ResidualError,
};
use mantra_types::{math, CensoringLimits, MantraError, Result};

/// What a realisation's `probability_of_condition` is evaluated from.
pub(crate) struct ProbabilityContext {
    /// The endpoint's residual law resolved at the realisation's effects.
    pub residual: ResidualError,
    /// The request's scale factor: thresholds and predictions are scaled, the law is not.
    pub factor: f64,
}

/// What a `probability_of_condition` reads: one endpoint's law, or a composite score's.
pub(crate) enum TailSource {
    Law(ProbabilityContext),
    Composite(CompositeTails),
}

/// A composite score's law at each schedule time of one realisation (issue #422), and the
/// declared changes a responder condition may name.
pub(crate) struct CompositeTails {
    /// `(time, law of T(time) given the realisation's effects)`, schedule order.
    pub laws: Vec<(f64, crate::composite_score::ScoreLaw)>,
    /// A series id naming `T(t) - T(t0)` (`increase`) or `T(t0) - T(t)` (`decrease`): its
    /// reference time `t0` and direction.
    pub changes: BTreeMap<String, (f64, mantra_model::metric_contract::ChangeDirection)>,
    /// Whether every law is exact (no Monte Carlo estimate among them).
    pub exact: bool,
}

/// The basis recorded with a composite tail estimated from a declared Monte Carlo score law.
pub(crate) const MONTE_CARLO_SCORE_BASIS: &str = "monte_carlo_score_law";

impl CompositeTails {
    fn law_at(&self, time: f64) -> Result<&crate::composite_score::ScoreLaw> {
        self.laws
            .iter()
            .find(|(t, _)| *t == time)
            .map(|(_, law)| law)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "probability_of_condition: a composite score's law is read at a schedule \
                     time, and {time} is not one"
                ))
            })
    }

    /// `P[T <comparison> threshold]`, or of the named change; with its basis.
    pub(crate) fn probability(
        &self,
        time: f64,
        series: Option<&str>,
        comparison: Comparison,
        threshold: f64,
    ) -> Result<(f64, &'static str)> {
        let at = self.law_at(time)?;
        let value = match series {
            None => at.tail(comparison, threshold),
            Some(id) => {
                let (reference, direction) = self.changes.get(id).ok_or_else(|| {
                    MantraError::Unsupported(format!(
                        "probability_of_condition on a composite score names the series `{id}`, \
                         which is not an absolute change from a trajectory_value reference: \
                         only the realised change has an exact law here"
                    ))
                })?;
                let base = self.law_at(*reference)?;
                let change = match direction {
                    mantra_model::metric_contract::ChangeDirection::Increase => at.minus(base),
                    mantra_model::metric_contract::ChangeDirection::Decrease => base.minus(at),
                };
                change.tail(comparison, threshold)
            }
        };
        Ok((
            value,
            if self.exact {
                EXACT_BASIS
            } else {
                MONTE_CARLO_SCORE_BASIS
            },
        ))
    }
}

/// The basis recorded with an exact tail probability.
pub(crate) const EXACT_BASIS: &str = "exact_conditional_tail";

fn phi(z: f64) -> f64 {
    math::exp(mantra_model::special::ln_ndtr(z))
}

/// `P[Y < c]` (or `<=` for a continuous law, which carries no mass at a point).
fn below(
    context: &ProbabilityContext,
    prediction: f64,
    c: f64,
    comparison: Comparison,
) -> Result<f64> {
    let refuse = |why: &str| {
        Err(MantraError::Unsupported(format!(
            "probability_of_condition: {why}"
        )))
    };
    match &context.residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return refuse("a log-normal law needs a positive prediction");
            }
            Ok(if c <= 0.0 {
                0.0
            } else {
                phi((math::ln(c) - math::ln(prediction)) / sigma_log)
            })
        }
        ResidualError::Custom(custom) => {
            if matches!(
                custom.family,
                LikelihoodFamily::HiddenMarkovLikelihood | LikelihoodFamily::HiddenMarkovMember
            ) || custom.aggregate.is_some()
            {
                return refuse(
                    "a hidden-Markov or aggregate endpoint has no per-record observation law",
                );
            }
            if custom.density_reads_clocks() {
                return refuse(
                    "the density reads the record's clock, which a metric time does not carry",
                );
            }
            let law = ObservationLaw::new(&context.residual, prediction, None);
            match law.support().map_err(MantraError::Unsupported)? {
                Support::Discrete => {
                    let table = law.pmf_table().map_err(MantraError::Unsupported)?;
                    // P[Y < c] over the integers: up to ceil(c) - 1; P[Y <= c]: up to floor(c).
                    Ok(match comparison {
                        Comparison::LessThan | Comparison::GreaterThanOrEqual => {
                            table.cdf(c.ceil() as i64 - 1)
                        }
                        Comparison::LessThanOrEqual | Comparison::GreaterThan => {
                            table.cdf(c.floor() as i64)
                        }
                    })
                }
                Support::Continuous => {
                    let atoms = custom.mixed.as_ref().is_some_and(|mixed| {
                        mixed.components.iter().any(|component| {
                            matches!(
                                component.source,
                                mantra_model::CompiledMixedSource::PointMass(_)
                            )
                        })
                    });
                    if atoms {
                        return refuse(
                            "a continuous mixture with a point mass has an atom its left CDF \
                             does not assign to an inclusive or exclusive boundary",
                        );
                    }
                    let Some(slot) = &custom.censored_nll else {
                        return refuse(
                            "this continuous likelihood declares no cumulative distribution \
                             function (no left-censored contribution)",
                        );
                    };
                    let params: BTreeMap<_, _> = custom
                        .parameter_ids
                        .iter()
                        .cloned()
                        .zip(custom.parameter_values.iter().copied())
                        .collect();
                    let record = LikelihoodRecord::new(None, CensoringLimits::new(Some(c), None));
                    let nll = evaluate_likelihood_expression_for_record(
                        slot,
                        &BTreeMap::new(),
                        &params,
                        prediction,
                        &record,
                    )?;
                    Ok(math::exp(-nll).clamp(0.0, 1.0))
                }
            }
        }
        gaussian => {
            let variance = gaussian
                .scorable_variance(prediction, None)
                .ok_or_else(|| {
                    MantraError::Unsupported(
                        "probability_of_condition: the residual variance is zero at this \
                         prediction, so the law has no density"
                            .into(),
                    )
                })?;
            Ok(phi((c - prediction) / variance.sqrt()))
        }
    }
}

/// `P[Y <comparison> threshold]` at a scaled `prediction`, for a scaled `threshold`.
pub(crate) fn condition_probability(
    context: &ProbabilityContext,
    scaled_prediction: f64,
    comparison: Comparison,
    scaled_threshold: f64,
) -> Result<f64> {
    let prediction = scaled_prediction / context.factor;
    let c = scaled_threshold / context.factor;
    let lower = below(context, prediction, c, comparison)?;
    Ok(match comparison {
        Comparison::LessThan | Comparison::LessThanOrEqual => lower,
        Comparison::GreaterThan | Comparison::GreaterThanOrEqual => 1.0 - lower,
    })
}

/// `d P[Y <comparison> threshold] / d scaled_prediction` for a law whose tail is smooth in its
/// prediction in closed form (the Gaussian kinds and the log-normal); `None` for every other law
/// (a discrete tail or a numerically integrated one has no derivative here).
pub(crate) fn condition_probability_slope(
    context: &ProbabilityContext,
    scaled_prediction: f64,
    comparison: Comparison,
    scaled_threshold: f64,
) -> Option<f64> {
    let prediction = scaled_prediction / context.factor;
    let c = scaled_threshold / context.factor;
    let sign = |x: f64| if x >= 0.0 { 1.0 } else { -1.0 };
    // (z, dz / d prediction) of P[Y < c] = Phi(z).
    let (z, dz) = match &context.residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 || c <= 0.0 {
                return None;
            }
            (
                (math::ln(c) - math::ln(prediction)) / sigma_log,
                -1.0 / (prediction * sigma_log),
            )
        }
        ResidualError::Custom(_) => return None,
        gaussian => {
            let sd = gaussian.scorable_variance(prediction, None)?.sqrt();
            let dsd = match gaussian {
                ResidualError::Additive { .. } => 0.0,
                ResidualError::Proportional { sigma_prop } => sigma_prop * sign(prediction),
                ResidualError::Combined { sigma_prop, .. } => {
                    sigma_prop * sigma_prop * prediction / sd
                }
                ResidualError::Power { sigma_prop, power } => {
                    sigma_prop
                        * power
                        * math::powf(prediction.abs(), power - 1.0)
                        * sign(prediction)
                }
                ResidualError::CombinedSd { sigma_prop, .. } => sigma_prop * sign(prediction),
                _ => return None,
            };
            (
                (c - prediction) / sd,
                (-sd - (c - prediction) * dsd) / (sd * sd),
            )
        }
    };
    let density = math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
    let below = density * dz / context.factor;
    Some(match comparison {
        Comparison::LessThan | Comparison::LessThanOrEqual => below,
        Comparison::GreaterThan | Comparison::GreaterThanOrEqual => -below,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite_score::ScoreLaw;
    use mantra_model::metric_contract::ChangeDirection;

    fn tails(exact: bool) -> CompositeTails {
        CompositeTails {
            laws: vec![
                (
                    0.0,
                    ScoreLaw {
                        values: vec![2.0, 3.0],
                        probs: vec![0.5, 0.5],
                    },
                ),
                (1.0, ScoreLaw::point(1.0)),
            ],
            changes: BTreeMap::from([("drop".to_string(), (0.0, ChangeDirection::Decrease))]),
            exact,
        }
    }

    #[test]
    fn a_composite_tail_reads_only_schedule_times_and_declared_changes() {
        let exact = tails(true);
        // 2 - 1 and 3 - 1: the drop is at least 2 with probability one half.
        assert_eq!(
            exact
                .probability(1.0, Some("drop"), Comparison::GreaterThanOrEqual, 2.0)
                .unwrap(),
            (0.5, EXACT_BASIS)
        );
        assert_eq!(
            tails(false)
                .probability(1.0, None, Comparison::LessThanOrEqual, 1.0)
                .unwrap(),
            (1.0, MONTE_CARLO_SCORE_BASIS)
        );
        assert_eq!(
            exact
                .probability(0.5, None, Comparison::LessThan, 1.0)
                .unwrap_err()
                .to_string(),
            MantraError::Validation(
                "probability_of_condition: a composite score's law is read at a schedule time, \
                 and 0.5 is not one"
                    .into()
            )
            .to_string()
        );
        assert_eq!(
            exact
                .probability(1.0, Some("relative"), Comparison::LessThan, 1.0)
                .unwrap_err()
                .to_string(),
            MantraError::Unsupported(
                "probability_of_condition on a composite score names the series `relative`, \
                 which is not an absolute change from a trajectory_value reference: only the \
                 realised change has an exact law here"
                    .into()
            )
            .to_string()
        );
    }
}
