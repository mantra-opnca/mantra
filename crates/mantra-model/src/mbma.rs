//! The MBMA truncated-normal/censored summary likelihood (issue #206).
//!
//! A meta-analysis record reports the mean of a sample of `n` observations. When some of those
//! observations fell below a reporting threshold, two things happen at once: the *count* below the
//! threshold is itself informative, and the reported mean is the mean of the **retained**
//! observations, which is a truncated-normal mean, not `mu`. Scoring the mean as though it were
//! `N(mu, sigma^2/n)` under censoring is wrong in both the location and the spread.
//!
//! With prediction `mu`, per-observation SD `sigma`, threshold `c`, `m` of `n` censored and
//! `k = n - m` retained, writing `alpha = (c - mu)/sigma` and the inverse Mills ratio
//! `lambda = phi(alpha)/(1 - Phi(alpha))`:
//!
//! ```text
//! P(m | n)  = C(n, m) Phi(alpha)^m (1 - Phi(alpha))^k
//! mu_T      = mu + sigma*lambda
//! sigma_T^2 = sigma^2 * g(alpha),   g(alpha) = 1 + alpha*lambda - lambda^2
//! Ybar | m  ~ N(mu_T, sigma_T^2 / k)          (approximately; see below)
//! ```
//!
//! This is sugar: it desugars into an ordinary [`crate::ObservationLikelihood::AggregateLikelihood`]
//! term list — a count term over the censored count and a mean term over the reported value — so it
//! inherits that kind's composition, derivative and simulation contracts rather than adding new
//! ones, and a user who wants a variant can write the same terms by hand.
//!
//! **What is exact and what is not.** The count factor and the truncated moments are exact. The
//! *normal* shape of `Ybar | m` is a central-limit approximation, exact only as `k` grows; the
//! reported SD, were it also scored, would additionally need `Cov(Ybar, S^2) = mu_3T/k`, which
//! truncation makes non-zero — that is why this kind scores the mean and the count, and leaves a
//! reported dispersion to be written as a further term by hand until that bivariate form is
//! derived and bounded.
//!
//! **The Fisher weight is closed-form**, because of an identity worth stating: with
//! `dlambda/dalpha = lambda^2 - alpha*lambda` and `dalpha/dmu = -1/sigma`,
//!
//! ```text
//! dmu_T/dmu = 1 + sigma*(lambda^2 - alpha*lambda)*(-1/sigma) = 1 + alpha*lambda - lambda^2 = g
//! ```
//!
//! so the reported mean's sensitivity to the prediction is exactly `g`, and its weight is
//! `k*g/sigma^2 + g'^2/(2*sigma^2*g^2)` with `g' = lambda + lambda*(alpha - 2*lambda)*(lambda -
//! alpha)`. The count term's weight is the ordinary binomial information carried through
//! `dp/dmu = -phi(alpha)/sigma`. Both reduce to the uncensored answers (`n/sigma^2` and `0`) when
//! no threshold is declared.
//!
//! `sigma` is required to be constant in the prediction (`additive_normal`). A prediction-dependent
//! `sigma` makes `alpha` depend on `mu` through `sigma` as well as directly, and the truncated
//! moments' derivatives pick up `sigma'(pred)` terms that have not been derived here; the other
//! four normal-family kinds are therefore rejected by name rather than scored with a weight that
//! quietly omits them.

use mantra_types::{MantraError, Result, SemanticId};

use crate::{
    AggregateObservationSource, AggregateTerm, Expression, ObservationLikelihood, TbsErrorModel,
};

/// How an MBMA record's underlying sample was censored. Omitting it is the uncensored case, which
/// reduces exactly to `N(mu, sigma^2/n)` plus a vanishing count term.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MbmaCensoring {
    /// The declared summary statistic holding the count of underlying observations below the
    /// threshold.
    pub count: SemanticId,
    /// The declared summary statistic holding the reporting threshold itself. It is data, not a
    /// model constant: reporting limits differ between the studies a meta-analysis pools.
    pub threshold: SemanticId,
}

fn c(value: f64) -> Expression {
    Expression::Constant { value }
}
fn fixed(id: &SemanticId) -> Expression {
    Expression::Fixed { id: id.clone() }
}
fn summary(id: &SemanticId) -> Expression {
    Expression::Summary { id: id.clone() }
}
fn add(args: Vec<Expression>) -> Expression {
    Expression::Add { args }
}
fn mul(args: Vec<Expression>) -> Expression {
    Expression::Multiply { args }
}
fn sub(left: Expression, right: Expression) -> Expression {
    Expression::Subtract {
        left: Box::new(left),
        right: Box::new(right),
    }
}
fn div(numerator: Expression, denominator: Expression) -> Expression {
    Expression::Divide {
        numerator: Box::new(numerator),
        denominator: Box::new(denominator),
    }
}
fn sq(value: Expression) -> Expression {
    mul(vec![value.clone(), value])
}
fn neg(arg: Expression) -> Expression {
    Expression::Negate { arg: Box::new(arg) }
}
fn exp(arg: Expression) -> Expression {
    Expression::Exp { arg: Box::new(arg) }
}
fn log_ndtr(arg: Expression) -> Expression {
    Expression::LogNdtr { arg: Box::new(arg) }
}
fn lgamma(arg: Expression) -> Expression {
    Expression::Lgamma { arg: Box::new(arg) }
}

/// `contribution` when at least one observation was retained, else exactly zero.
///
/// A study that reports its whole sample below the limit (`m = n`, so `k = 0`) has no retained
/// observations to summarize: there is no reported mean, and the count factor alone — `P(m = n |
/// n) = Phi(alpha)^n` — is the whole likelihood. `select` evaluates only the taken branch, so the
/// `sigma_T^2 / k` division never runs for such a record rather than producing a non-finite value
/// that some later step would have to notice.
fn when_any_retained(
    sample_size: &SemanticId,
    censoring: &MbmaCensoring,
    contribution: Expression,
) -> Expression {
    Expression::Select {
        cmp: crate::SelectComparison::Gt,
        lhs: Box::new(summary(sample_size)),
        rhs: Box::new(summary(&censoring.count)),
        then: Box::new(contribution),
        otherwise: Box::new(c(0.0)),
    }
}

/// The pieces of the truncated-normal algebra every term needs, built once.
struct Truncation {
    /// `sigma`, the per-observation SD — constant in the prediction by construction.
    sigma: Expression,
    /// `alpha = (c - mu)/sigma`.
    alpha: Expression,
    /// The inverse Mills ratio `lambda = phi(alpha)/(1 - Phi(alpha))`, built in log space so
    /// neither factor underflows in the tail where a study reports almost everything censored.
    lambda: Expression,
    /// `k = n - m`, the number of retained observations.
    retained: Expression,
}

impl Truncation {
    fn new(sigma: Expression, sample_size: &SemanticId, censoring: &MbmaCensoring) -> Self {
        let alpha = div(
            sub(summary(&censoring.threshold), Expression::Prediction),
            sigma.clone(),
        );
        // ln phi(alpha) = -alpha^2/2 - ln(2*pi)/2, and ln(1 - Phi(alpha)) = ln Phi(-alpha), which
        // `log_ndtr` evaluates stably in both tails.
        let ln_phi = sub(
            neg(div(sq(alpha.clone()), c(2.0))),
            c(0.5 * (2.0 * std::f64::consts::PI).ln()),
        );
        let lambda = exp(sub(ln_phi, log_ndtr(neg(alpha.clone()))));
        Self {
            sigma,
            alpha,
            lambda,
            retained: sub(summary(sample_size), summary(&censoring.count)),
        }
    }

    /// `g(alpha) = 1 + alpha*lambda - lambda^2`, which is both `sigma_T^2/sigma^2` and
    /// `dmu_T/dmu` — see this module's header.
    fn g(&self) -> Expression {
        sub(
            add(vec![
                c(1.0),
                mul(vec![self.alpha.clone(), self.lambda.clone()]),
            ]),
            sq(self.lambda.clone()),
        )
    }

    /// `g'(alpha) = lambda + lambda*(alpha - 2*lambda)*(lambda - alpha)`.
    fn g_prime(&self) -> Expression {
        add(vec![
            self.lambda.clone(),
            mul(vec![
                self.lambda.clone(),
                sub(self.alpha.clone(), mul(vec![c(2.0), self.lambda.clone()])),
                sub(self.lambda.clone(), self.alpha.clone()),
            ]),
        ])
    }

    /// `mu_T = mu + sigma*lambda`, the mean of the retained observations.
    fn truncated_mean(&self) -> Expression {
        add(vec![
            Expression::Prediction,
            mul(vec![self.sigma.clone(), self.lambda.clone()]),
        ])
    }

    /// `sigma_T^2 / k`, the variance of the reported mean of the retained observations.
    fn reported_mean_variance(&self) -> Expression {
        div(
            mul(vec![sq(self.sigma.clone()), self.g()]),
            self.retained.clone(),
        )
    }
}

/// The count term: `-ln [ C(n, m) Phi(alpha)^m (1 - Phi(alpha))^k ]`, with the ordinary binomial
/// information about `mu` carried through `dp/dmu = -phi(alpha)/sigma`.
fn count_term(
    id: &SemanticId,
    sample_size: &SemanticId,
    censoring: &MbmaCensoring,
    truncation: &Truncation,
    parameters: Vec<SemanticId>,
) -> AggregateTerm {
    let n = summary(sample_size);
    let m = summary(&censoring.count);
    let k = truncation.retained.clone();
    let ln_choose = sub(
        sub(
            lgamma(add(vec![n, c(1.0)])),
            lgamma(add(vec![m.clone(), c(1.0)])),
        ),
        lgamma(add(vec![k.clone(), c(1.0)])),
    );
    let observed_nll = neg(add(vec![
        ln_choose,
        mul(vec![m, log_ndtr(truncation.alpha.clone())]),
        mul(vec![k, log_ndtr(neg(truncation.alpha.clone()))]),
    ]));
    // I = n * (dp/dmu)^2 / (p (1 - p)) with dp/dmu = -phi(alpha)/sigma, built in log space:
    //   ln I = ln n + 2*ln phi(alpha) - 2*ln sigma - ln Phi(alpha) - ln Phi(-alpha).
    let ln_phi = sub(
        neg(div(sq(truncation.alpha.clone()), c(2.0))),
        c(0.5 * (2.0 * std::f64::consts::PI).ln()),
    );
    let fisher_weight = exp(sub(
        add(vec![
            Expression::Log {
                arg: Box::new(summary(sample_size)),
            },
            mul(vec![c(2.0), ln_phi]),
        ]),
        add(vec![
            mul(vec![
                c(2.0),
                Expression::Log {
                    arg: Box::new(truncation.sigma.clone()),
                },
            ]),
            log_ndtr(truncation.alpha.clone()),
            log_ndtr(neg(truncation.alpha.clone())),
        ]),
    ));
    AggregateTerm {
        id: id.clone(),
        observation: AggregateObservationSource::Summary {
            statistic: censoring.count.clone(),
        },
        likelihood: Box::new(ObservationLikelihood::Custom {
            parameters,
            observed_nll,
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: Some(fisher_weight),
            expected_observation: None,
        }),
    }
}

/// The mean term: `N(mu_T, sigma_T^2/k)` for the reported mean of the retained observations, with
/// the left-censored branch for a reported mean that is itself below a reporting limit. Both
/// branches, and the weight, vanish when nothing was retained — see [`when_any_retained`].
fn mean_term(
    id: &SemanticId,
    sample_size: &SemanticId,
    censoring: &MbmaCensoring,
    truncation: &Truncation,
    parameters: Vec<SemanticId>,
) -> AggregateTerm {
    let mean = truncation.truncated_mean();
    let variance = truncation.reported_mean_variance();
    let residual = sub(Expression::Observation, mean.clone());
    let observed_nll = mul(vec![
        c(0.5),
        add(vec![
            Expression::Log {
                arg: Box::new(mul(vec![c(2.0 * std::f64::consts::PI), variance.clone()])),
            },
            div(sq(residual), variance.clone()),
        ]),
    ]);
    let censored_nll = neg(log_ndtr(div(
        sub(Expression::Lloq, mean.clone()),
        Expression::Sqrt {
            arg: Box::new(variance),
        },
    )));
    // I = k*g/sigma^2 + g'^2 / (2*sigma^2*g^2) -- see this module's header for the identity that
    // makes the first term `(dmu_T/dmu)^2 / (sigma_T^2/k)` collapse to `k*g/sigma^2`.
    let g = truncation.g();
    let sigma_squared = sq(truncation.sigma.clone());
    let fisher_weight = add(vec![
        div(
            mul(vec![truncation.retained.clone(), g.clone()]),
            sigma_squared.clone(),
        ),
        div(
            sq(truncation.g_prime()),
            mul(vec![c(2.0), sigma_squared, sq(g)]),
        ),
    ]);
    AggregateTerm {
        id: id.clone(),
        observation: AggregateObservationSource::Value,
        likelihood: Box::new(ObservationLikelihood::Custom {
            parameters,
            observed_nll: when_any_retained(sample_size, censoring, observed_nll),
            censored_nll: Some(when_any_retained(sample_size, censoring, censored_nll)),
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: Some(when_any_retained(sample_size, censoring, fisher_weight)),
            // `E[Ybar] = mu_T`, not the prediction: a diagnostic residual for a truncated summary
            // is measured against the mean of the *retained* observations. `mu_T` involves no
            // division by `k`, so unlike the branches above it needs no retained-sample guard.
            expected_observation: Some(mean),
        }),
    }
}

/// The uncensored case: no threshold is declared, so nothing is truncated and the reported mean is
/// `N(mu, sigma^2/n)` — exactly `sample_size_scaled` with an `additive_normal` error.
fn uncensored_terms(
    id: &SemanticId,
    sigma: Expression,
    sample_size: &SemanticId,
    parameters: Vec<SemanticId>,
) -> Vec<AggregateTerm> {
    let variance = div(sq(sigma.clone()), summary(sample_size));
    let residual = sub(Expression::Observation, Expression::Prediction);
    vec![AggregateTerm {
        id: id.clone(),
        observation: AggregateObservationSource::Value,
        likelihood: Box::new(ObservationLikelihood::Custom {
            parameters,
            observed_nll: mul(vec![
                c(0.5),
                add(vec![
                    Expression::Log {
                        arg: Box::new(mul(vec![c(2.0 * std::f64::consts::PI), variance.clone()])),
                    },
                    div(sq(residual), variance.clone()),
                ]),
            ]),
            censored_nll: Some(neg(log_ndtr(div(
                sub(Expression::Lloq, Expression::Prediction),
                Expression::Sqrt {
                    arg: Box::new(variance.clone()),
                },
            )))),
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: Some(div(c(1.0), variance)),
            expected_observation: Some(Expression::Prediction),
        }),
    }]
}

/// Desugars an `mbma_truncated_summary` likelihood into the equivalent aggregate term list.
pub(crate) fn truncated_summary_terms(
    endpoint: &SemanticId,
    error: &TbsErrorModel,
    sample_size: &SemanticId,
    censoring: Option<&MbmaCensoring>,
) -> Result<Vec<AggregateTerm>> {
    let TbsErrorModel::AdditiveNormal { sigma_add } = error else {
        return Err(MantraError::Unsupported(format!(
            "endpoint {}: mbma_truncated_summary requires an additive_normal error model. A \
prediction-dependent sigma makes the truncation point alpha = (c - pred)/sigma(pred) depend on the \
prediction through sigma as well as directly, and the truncated moments' derivatives then pick up \
sigma'(pred) terms that have not been derived; scoring it with a weight that omits them would be \
silently wrong, so it is rejected instead. Write the terms by hand with an `aggregate_likelihood` \
if you need one",
            endpoint.0
        )));
    };
    let sigma = fixed(sigma_add);
    let parameters = vec![sigma_add.clone()];
    let Some(censoring) = censoring else {
        return Ok(uncensored_terms(
            &SemanticId("mean".into()),
            sigma,
            sample_size,
            parameters,
        ));
    };
    if censoring.count == censoring.threshold {
        return Err(MantraError::Validation(format!(
            "endpoint {}: mbma_truncated_summary's censored count and threshold name the same \
summary statistic '{}'",
            endpoint.0, censoring.count.0
        )));
    }
    let truncation = Truncation::new(sigma, sample_size, censoring);
    Ok(vec![
        count_term(
            &SemanticId("censored_count".into()),
            sample_size,
            censoring,
            &truncation,
            Vec::new(),
        ),
        mean_term(
            &SemanticId("mean".into()),
            sample_size,
            censoring,
            &truncation,
            parameters,
        ),
    ])
}
