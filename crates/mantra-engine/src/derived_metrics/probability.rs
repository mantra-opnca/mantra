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
