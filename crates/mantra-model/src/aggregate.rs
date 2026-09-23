//! The `aggregate_likelihood` endpoint kind (issue #206): a likelihood over the several quantities
//! one aggregate (MBMA) record reports.
//!
//! An aggregate record does not carry one observation; it carries a reported summary — a mean or a
//! median — alongside declared summary statistics about the sample it summarizes: the sample size
//! `n`, a reported SD or SE, a count of observations below a reporting threshold, that threshold.
//! Scoring such a record means scoring all of those *jointly*.
//!
//! The grammar for that is a list of **terms**. Each term is an ordinary likelihood — any kind the
//! library already has — scored with its `observation` leaf rebound to one of the record's reported
//! quantities, and the record's contribution is the sum of the terms' negative log-likelihoods.
//!
//! **Summing is not an independence assumption.** Every term's expressions may read every statistic
//! the record reports, through the `summary`/`has_summary` leaves, so a term list states a declared
//! chain-rule factorization rather than a product of marginals:
//!
//! ```text
//! P(m | n, θ) · P(ȳ, s | m, n, θ)     ==     term("censored_count") + term("mean") + term("sd")
//! ```
//!
//! which is exactly the shape of the MBMA truncated-normal/censored likelihood, where the mean
//! term's own parameters depend on the truncation the count term scores. What a term list buys over
//! one hand-written density is that each factor may be a library `distribution`, a
//! `mixed_likelihood`, a built-in normal-family kind or a `custom` expression; and a single
//! `custom` term *is* the general one-expression form, which is a supported idiom, not a
//! degenerate case to be avoided.
//!
//! Compilation rewrites the whole thing into one `custom` likelihood before any other
//! likelihood-kind dispatch runs — the `transform_both_sides`/`sample_size_scaled` precedent — so
//! the derivative contract is the existing `custom` AD tape and no new derivative code exists.

use std::collections::BTreeMap;

use mantra_types::{MantraError, Result, SemanticId};

use crate::{
    distributions, expression_reads_only_data, AggregateObservationSource, AggregateTerm,
    ExpectedInformationSupport, Expression, ObservationLikelihood, SelectComparison,
};

/// Wraps `expression` so it contributes only where `guard` is positive, and exactly zero elsewhere.
///
/// `select` evaluates only the branch it takes, so a guarded term's expressions never run on a
/// record that does not carry the statistics they read — which is what makes a term reading
/// `summary("q1")` safe on a record that reported a mean instead. The guard is required to read
/// only data, so the branch a record takes cannot move as the optimizer moves.
fn select_on(guard: &Expression, then: Expression, otherwise: Expression) -> Expression {
    Expression::Select {
        cmp: SelectComparison::Gt,
        lhs: Box::new(guard.clone()),
        rhs: Box::new(Expression::Constant { value: 0.0 }),
        then: Box::new(then),
        otherwise: Box::new(otherwise),
    }
}

fn guarded(guard: &Expression, expression: Expression) -> Expression {
    select_on(guard, expression, Expression::Constant { value: 0.0 })
}

/// When *every* term is guarded, a record matching no guard would be scored as exactly zero — a
/// log-likelihood of zero is a probability of one, so an author whose guards miss a reporting style
/// would get a silently flattering fit rather than an error.
///
/// This wraps the combined contribution so such a record is `-ln 0` instead: `select` takes only
/// the branch it needs, so the coverage count is paid nowhere else, and the branch is a real
/// expression rather than a folded constant. A record every guard misses then fails loudly wherever
/// a non-finite contribution is caught.
fn require_covered(guards: &[Expression], expression: Expression) -> Expression {
    let coverage = Expression::Add {
        args: guards.to_vec(),
    };
    Expression::Select {
        cmp: SelectComparison::Gt,
        lhs: Box::new(coverage.clone()),
        rhs: Box::new(Expression::Constant { value: 0.0 }),
        then: Box::new(expression),
        otherwise: Box::new(Expression::Negate {
            arg: Box::new(Expression::Log {
                arg: Box::new(coverage),
            }),
        }),
    }
}

/// A likelihood reduced to the expression slots a `custom` likelihood declares. Every kind that may
/// appear as an aggregate term can be put in this form at compile time, before parameter values are
/// known, which is what lets the terms be summed as expressions rather than as numbers.
pub(crate) struct LikelihoodParts {
    pub parameters: Vec<SemanticId>,
    pub observed_nll: Expression,
    pub censored_nll: Option<Expression>,
    pub right_censored_nll: Option<Expression>,
    pub interval_censored_nll: Option<Expression>,
    /// `None` means "this kind declares no closed-form weight", which propagates to the sum.
    pub fisher_weight: Option<Expression>,
    pub expected_observation: Option<Expression>,
    pub expected_information: ExpectedInformationSupport,
}

/// `0.5 * (ln(2*pi*V) + (y - mu)^2 / V)`, the Gaussian negative log-density shared by every
/// normal-family term, built from `variance` and `mean` as expressions so the residual parameters
/// stay symbolic.
fn gaussian_nll(observation: Expression, mean: Expression, variance: Expression) -> Expression {
    let residual = Expression::Subtract {
        left: Box::new(observation),
        right: Box::new(mean),
    };
    Expression::Multiply {
        args: vec![
            Expression::Constant { value: 0.5 },
            Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Constant {
                                    value: 2.0 * std::f64::consts::PI,
                                },
                                variance.clone(),
                            ],
                        }),
                    },
                    Expression::Divide {
                        numerator: Box::new(Expression::Multiply {
                            args: vec![residual.clone(), residual],
                        }),
                        denominator: Box::new(variance),
                    },
                ],
            },
        ],
    }
}

/// `-ln Phi((lloq - mu) / sqrt(V))`, the left-censored (BLQ) contribution of a Gaussian term.
fn gaussian_left_censored_nll(mean: Expression, variance: Expression) -> Expression {
    Expression::Multiply {
        args: vec![
            Expression::Constant { value: -1.0 },
            Expression::LogNdtr {
                arg: Box::new(Expression::Divide {
                    numerator: Box::new(Expression::Subtract {
                        left: Box::new(Expression::Lloq),
                        right: Box::new(mean),
                    }),
                    denominator: Box::new(Expression::Sqrt {
                        arg: Box::new(variance),
                    }),
                }),
            },
        ],
    }
}

/// The five built-in normal-family kinds as a [`crate::TbsErrorModel`], which owns their variance
/// and Fisher-weight expression builders. Shared with `transform_both_sides`/`sample_size_scaled`
/// so the formulas can never drift between where they are declared and where they are composed.
fn normal_family_error(likelihood: &ObservationLikelihood) -> Option<crate::TbsErrorModel> {
    use crate::TbsErrorModel as T;
    Some(match likelihood {
        ObservationLikelihood::AdditiveNormal { sigma_add } => T::AdditiveNormal {
            sigma_add: sigma_add.clone(),
        },
        ObservationLikelihood::ProportionalNormal { sigma_prop } => T::ProportionalNormal {
            sigma_prop: sigma_prop.clone(),
        },
        ObservationLikelihood::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => T::CombinedNormal {
            sigma_add: sigma_add.clone(),
            sigma_prop: sigma_prop.clone(),
        },
        ObservationLikelihood::PowerNormal { sigma_prop, power } => T::PowerNormal {
            sigma_prop: sigma_prop.clone(),
            power: power.clone(),
        },
        ObservationLikelihood::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => T::CombinedSdNormal {
            sigma_add: sigma_add.clone(),
            sigma_prop: sigma_prop.clone(),
        },
        _ => return None,
    })
}

/// Whether `expression` reads the `prediction` leaf anywhere.
///
/// A term that does not is not a function of the prediction, so its expected information *about
/// the prediction* is exactly zero — a closed form, not a missing one. Getting this wrong would
/// drop an otherwise fully closed-form aggregate to the Monte Carlo path over a term (a reported
/// SD scored by a fixed-shape gamma, say) that contributes no information either way.
fn reads_prediction(expression: &Expression) -> bool {
    fn walk(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                map.get("op").and_then(serde_json::Value::as_str) == Some("prediction")
                    || map.values().any(walk)
            }
            serde_json::Value::Array(items) => items.iter().any(walk),
            _ => false,
        }
    }
    serde_json::to_value(expression)
        .map(|tree| walk(&tree))
        .unwrap_or(true)
}

/// The Fisher weight of a term that does not depend on the prediction: exactly zero.
fn zero_weight() -> Option<Expression> {
    Some(Expression::Constant { value: 0.0 })
}

/// Reduces one aggregate term's likelihood to its expression slots.
///
/// A kind that cannot appear as a term is rejected here by name rather than silently producing
/// something else. The two structural exclusions are permanent rather than unimplemented: a
/// `hidden_markov_likelihood` is scored at subject level by a forward algorithm, so it is not a
/// per-record term at all, and a nested `aggregate_likelihood` would be a term list inside a term
/// list, which is just the outer list with more entries.
pub(crate) fn likelihood_parts(likelihood: &ObservationLikelihood) -> Result<LikelihoodParts> {
    if let Some(error) = normal_family_error(likelihood) {
        let variance = crate::tbs_error_variance_expr(&error, Expression::Prediction);
        return Ok(LikelihoodParts {
            parameters: crate::tbs_error_parameter_ids(&error),
            observed_nll: gaussian_nll(
                Expression::Observation,
                Expression::Prediction,
                variance.clone(),
            ),
            censored_nll: Some(gaussian_left_censored_nll(Expression::Prediction, variance)),
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: Some(crate::tbs_error_fisher_weight_expr(
                &error,
                Expression::Prediction,
            )),
            expected_observation: Some(Expression::Prediction),
            expected_information: ExpectedInformationSupport::ClosedForm,
        });
    }
    match likelihood {
        ObservationLikelihood::Custom {
            parameters,
            observed_nll,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            fisher_weight,
            expected_observation,
        } => Ok(LikelihoodParts {
            parameters: parameters.clone(),
            observed_nll: observed_nll.clone(),
            censored_nll: censored_nll.clone(),
            right_censored_nll: right_censored_nll.as_deref().cloned(),
            interval_censored_nll: interval_censored_nll.as_deref().cloned(),
            fisher_weight: fisher_weight.clone(),
            expected_observation: expected_observation.clone(),
            expected_information: if fisher_weight.is_some() || !reads_prediction(observed_nll) {
                ExpectedInformationSupport::ClosedForm
            } else {
                ExpectedInformationSupport::UnitWeightDefault
            },
        })
        .map(|mut parts: LikelihoodParts| {
            if parts.fisher_weight.is_none() && !reads_prediction(&parts.observed_nll) {
                parts.fisher_weight = zero_weight();
            }
            parts
        }),
        ObservationLikelihood::Distribution { family, parameters } => {
            let built = distributions::build(*family, parameters)?;
            let (fisher_weight, expected_information) = if built.uses_prediction {
                (built.fisher_weight.clone().ok(), built.expected_information())
            } else {
                (zero_weight(), ExpectedInformationSupport::ClosedForm)
            };
            Ok(LikelihoodParts {
                parameters: built.residual_ids,
                observed_nll: built.observed_nll,
                censored_nll: built.censored_nll,
                right_censored_nll: built.right_censored_nll,
                interval_censored_nll: built.interval_censored_nll,
                fisher_weight,
                expected_observation: built.expected_observation,
                expected_information,
            })
        }
        ObservationLikelihood::MixedLikelihood { components } => {
            let built = distributions::mixed::build(components)?;
            // A mixture's weight is not closed-form; it is evaluated exactly at run time, which a
            // summed expression cannot express, so a mixture term makes the whole aggregate's
            // expected information Monte Carlo (see `combine`).
            let (fisher_weight, expected_information) = if built.built.uses_prediction {
                (None, built.expected_information())
            } else {
                (zero_weight(), ExpectedInformationSupport::ClosedForm)
            };
            Ok(LikelihoodParts {
                parameters: built.built.residual_ids,
                observed_nll: built.built.observed_nll,
                censored_nll: built.built.censored_nll,
                right_censored_nll: built.built.right_censored_nll,
                interval_censored_nll: built.built.interval_censored_nll,
                fisher_weight,
                expected_observation: built.built.expected_observation,
                expected_information,
            })
        }
        ObservationLikelihood::HiddenMarkovLikelihood { .. } => Err(MantraError::Unsupported(
            "a hidden_markov_likelihood cannot be an aggregate term: it is scored at subject level \
by the forward algorithm over a latent path, not as one record's contribution"
                .into(),
        )),
        ObservationLikelihood::AggregateLikelihood { .. } => Err(MantraError::Unsupported(
            "an aggregate_likelihood cannot be an aggregate term: a term list inside a term list \
is the outer list with more entries, so write it that way"
                .into(),
        )),
        other => Err(MantraError::Unsupported(format!(
            "likelihood kind '{}' is not supported as an aggregate term; use one of the built-in \
normal-family kinds, `distribution`, `mixed_likelihood` or `custom`",
            crate::likelihood_kind_name(other)
        ))),
    }
}

/// Rewrites every `observation` leaf in `expression` to the quantity `source` names.
///
/// This rebinding is what makes a term "the likelihood of *this* reported quantity": a `gamma`
/// term scoring a reported SD is the ordinary gamma likelihood with its observation leaf pointing
/// at the `sd` statistic. Every other leaf — `prediction`, the censoring limits, the lag, and every
/// `summary` leaf — is left alone, which is what lets a later term read the statistics an earlier
/// one scored.
fn rebind_observation(expression: &Expression, source: &AggregateObservationSource) -> Expression {
    let replacement = match source {
        AggregateObservationSource::Value => Expression::Observation,
        AggregateObservationSource::Summary { statistic } => Expression::Summary {
            id: statistic.clone(),
        },
    };
    // Walked as a serialized tree rather than as ~60 match arms, the same technique this crate
    // already uses to find lag and summary leaves: a new expression variant is covered without
    // being enumerated here, and a variant this pass forgot could otherwise hide an unrebound
    // `observation` leaf that would silently score the wrong quantity.
    fn walk(value: &mut serde_json::Value, replacement: &serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                if map.get("op").and_then(serde_json::Value::as_str) == Some("observation") {
                    *value = replacement.clone();
                    return;
                }
                for nested in map.values_mut() {
                    walk(nested, replacement);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(item, replacement);
                }
            }
            _ => {}
        }
    }
    if matches!(source, AggregateObservationSource::Value) {
        return expression.clone();
    }
    let replacement = serde_json::to_value(&replacement).expect("a summary leaf serializes");
    let mut tree = serde_json::to_value(expression).expect("an expression serializes");
    walk(&mut tree, &replacement);
    serde_json::from_value(tree).expect("rebinding a leaf preserves the expression grammar")
}

/// Sums two optional contributions, keeping `None` only when neither side has one.
fn add_optional(left: Option<Expression>, right: Option<Expression>) -> Option<Expression> {
    match (left, right) {
        (None, None) => None,
        (Some(only), None) | (None, Some(only)) => Some(only),
        (Some(left), Some(right)) => Some(Expression::Add {
            args: vec![left, right],
        }),
    }
}

/// The expected-information support of a sum of terms.
///
/// The weights add only when every term declares a closed form. `UnitWeightDefault` is deliberately
/// *not* propagated as though it were a weight of 1: a term with no declared weight in a sum with
/// terms that have one would make the total a mix of an information and a placeholder, which is not
/// an expected information at all. The whole aggregate then falls back to the Monte Carlo score
/// outer product, the same answer `hidden_markov_likelihood` gives, so the default `Rtr` still
/// fits it.
fn combine_expected_information(
    terms: &[ExpectedInformationSupport],
) -> ExpectedInformationSupport {
    if terms
        .iter()
        .all(|term| *term == ExpectedInformationSupport::ClosedForm)
    {
        ExpectedInformationSupport::ClosedForm
    } else {
        ExpectedInformationSupport::MonteCarloScore
    }
}

/// The combined slots of an `aggregate_likelihood`'s terms.
pub(crate) fn combine(terms: &[AggregateTerm]) -> Result<LikelihoodParts> {
    if terms.is_empty() {
        return Err(MantraError::Validation(
            "an aggregate_likelihood declares no terms, so it scores nothing".into(),
        ));
    }
    let mut seen = BTreeMap::new();
    for term in terms {
        if term.id.0.trim().is_empty() {
            return Err(MantraError::Validation(
                "an aggregate_likelihood term id cannot be empty".into(),
            ));
        }
        if seen.insert(term.id.0.clone(), ()).is_some() {
            return Err(MantraError::Validation(format!(
                "aggregate_likelihood declares term '{}' more than once",
                term.id.0
            )));
        }
        if let Some(guard) = &term.when {
            if !expression_reads_only_data(guard) {
                return Err(MantraError::Validation(format!(
                    "aggregate_likelihood term '{}' has a `when` guard reading a parameter, a \
random effect or the prediction; a guard decides which records a term applies to, so it must \
read only the record's own data (typically has_summary)",
                    term.id.0
                )));
            }
        }
    }

    let mut parameters: Vec<SemanticId> = Vec::new();
    let mut observed_nll: Option<Expression> = None;
    let mut censored_nll: Option<Expression> = None;
    let mut right_censored_nll: Option<Expression> = None;
    let mut interval_censored_nll: Option<Expression> = None;
    let mut fisher_weight: Option<Expression> = None;
    let mut every_weight = true;
    let mut supports = Vec::with_capacity(terms.len());
    let mut value_expected_observation = None;

    for term in terms {
        let parts = likelihood_parts(&term.likelihood).map_err(|error| {
            MantraError::Unsupported(format!("aggregate term '{}': {error}", term.id.0))
        })?;
        supports.push(parts.expected_information);
        for id in parts.parameters {
            if !parameters.contains(&id) {
                parameters.push(id);
            }
        }
        let rebind = |expression: &Expression| {
            let rebound = rebind_observation(expression, &term.observation);
            match &term.when {
                Some(guard) => guarded(guard, rebound),
                None => rebound,
            }
        };

        observed_nll = add_optional(observed_nll, Some(rebind(&parts.observed_nll)));
        // A censoring branch is the record's *own* value being unobserved, which only ever changes
        // the term that scores that value; a term scoring a statistic contributes its ordinary
        // observed density to every branch.
        let branch = |slot: &Option<Expression>| -> Option<Expression> {
            match (&term.observation, slot) {
                (AggregateObservationSource::Value, slot) => slot.as_ref().map(&rebind),
                (AggregateObservationSource::Summary { .. }, _) => {
                    Some(rebind(&parts.observed_nll))
                }
            }
        };
        censored_nll = add_optional(censored_nll, branch(&parts.censored_nll));
        right_censored_nll = add_optional(right_censored_nll, branch(&parts.right_censored_nll));
        interval_censored_nll =
            add_optional(interval_censored_nll, branch(&parts.interval_censored_nll));

        match parts.fisher_weight {
            // Every term's weight is with respect to the same prediction, so the weights add — a
            // guarded term contributing its weight only where it contributes its density.
            Some(weight) => {
                let weight = match &term.when {
                    Some(guard) => guarded(guard, weight),
                    None => weight,
                };
                fisher_weight = add_optional(fisher_weight, Some(weight));
            }
            None => every_weight = false,
        }
        if matches!(term.observation, AggregateObservationSource::Value) {
            if let Some(expected) = parts.expected_observation {
                // Several guarded value terms each describe a different reporting style, so `E[Y]`
                // is selected the same way the density is. A record no guard matches falls through
                // to the earliest term's value; its *contribution* already fails loudly below, so
                // this only decides which diagnostic number a broken guard set reports.
                value_expected_observation =
                    Some(match (&term.when, value_expected_observation.take()) {
                        (None, _) | (Some(_), None) => expected,
                        (Some(guard), Some(previous)) => select_on(guard, expected, previous),
                    });
            }
        }
    }

    // Guards are how one endpoint scores a meta-analysis whose trials reported different summaries.
    // Nothing statically proves the guards cover the data, so coverage is enforced where it can be:
    // in the record's own contribution.
    let guards: Vec<Expression> = terms.iter().filter_map(|term| term.when.clone()).collect();
    let cover = |slot: Expression| -> Expression {
        if guards.len() == terms.len() {
            require_covered(&guards, slot)
        } else {
            slot
        }
    };

    let expected_information = combine_expected_information(&supports);
    Ok(LikelihoodParts {
        parameters,
        observed_nll: cover(
            observed_nll.expect("a non-empty term list contributes an observed branch"),
        ),
        censored_nll: censored_nll.map(&cover),
        right_censored_nll: right_censored_nll.map(&cover),
        interval_censored_nll: interval_censored_nll.map(&cover),
        fisher_weight: every_weight.then_some(fisher_weight).flatten(),
        // Diagnostics read `E[Y]` of the record's own reported value, so only a `value` term can
        // supply it.
        expected_observation: value_expected_observation,
        expected_information,
    })
}

/// The declared summary statistics an aggregate likelihood's terms score or read.
pub(crate) fn statistic_ids(terms: &[AggregateTerm]) -> Vec<SemanticId> {
    let mut ids: Vec<SemanticId> = Vec::new();
    for term in terms {
        if let AggregateObservationSource::Summary { statistic } = &term.observation {
            if !ids.contains(statistic) {
                ids.push(statistic.clone());
            }
        }
    }
    ids
}

/// The term that scores the record's own reported value, if any.
pub(crate) fn value_term(terms: &[AggregateTerm]) -> Option<&AggregateTerm> {
    terms
        .iter()
        .find(|term| matches!(term.observation, AggregateObservationSource::Value))
}
