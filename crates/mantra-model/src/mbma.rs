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
//!
//! # The order-statistic summary (`mbma_order_statistic_summary`)
//!
//! Many meta-analysis sources report a **median and interquartile range** instead of a mean and SD.
//! Standard practice converts those to a mean and SD by the Wan/Luo/Hozo moment formulas and then
//! scores them as if they had been reported that way. That is an approximation on top of an
//! approximation, and it throws away what the reported numbers actually are: *order statistics* of
//! the underlying sample, whose joint density is available in closed form.
//!
//! For reported quantiles at probabilities `p_1 < ... < p_k`, with ranks `r_i = p_i (n + 1)`,
//! `F_i = Phi((x_i - pred)/sigma)`, spacings `s_1 = F_1`, `s_i = F_i - F_{i-1}`,
//! `s_{k+1} = 1 - F_k`, and Dirichlet parameters `a_1 = r_1`, `a_i = r_i - r_{i-1}`,
//! `a_{k+1} = n - r_k + 1`:
//!
//! ```text
//! nll = -[ lnGamma(n+1) - sum_j lnGamma(a_j) + sum_j (a_j - 1) ln s_j + sum_i ln f(x_i) ]
//! ```
//!
//! **Continuous ranks keep this a proper density.** `r_i = p_i(n+1)` is not an integer in general,
//! so this is an interpolation of the discrete order-statistic density — but a principled one: the
//! `a_j` sum to exactly `n + 1` for any `n`, so the expression above is the exact
//! `Dirichlet(a_1, ..., a_{k+1})` density of the spacings pushed through `F`, and it integrates to
//! one. (For quartiles every `a_j` is `(n+1)/4`.) At an `n` where the ranks happen to be integers
//! it *is* the discrete joint order-statistic density, not an approximation of it. This is why the
//! convention was chosen over declaring the ranks or adding a rounding primitive.
//!
//! The two tail spacings use `log_ndtr` directly, so neither underflows; the interior differences
//! `F_i - F_{i-1}` are formed from `erf` and are `O(1/k)` apart for realistic quantiles, where a
//! plain subtraction loses nothing. Quantiles reported out of order make a spacing non-positive,
//! which `log` rejects — the record is wrong, and saying so beats scoring it.
//!
//! Unlike the truncated composite this accepts **any** of the five normal-family error models: a
//! prediction-dependent `sigma` enters only through `F_i` and `f(x_i)`, both of which the
//! expression grammar differentiates exactly, and there is no closed-form Fisher weight whose
//! derivation could omit a term. There is no closed form because the score involves
//! `phi(Phi^-1(U))/spacing` terms whose Dirichlet expectation is not analytic, so the kind declares
//! `MonteCarloScore` — the same contract `hidden_markov_likelihood` has, which the default `Rtr`
//! fits. A censored record (the reported median itself below a reporting limit) is an explicit
//! error: the other quantiles below it would be censored too, so the joint density is not the
//! marginal, and that has not been derived.

use mantra_types::math;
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
        smoothing: None,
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
            c(0.5 * math::ln(2.0 * std::f64::consts::PI)),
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
        c(0.5 * math::ln(2.0 * std::f64::consts::PI)),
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
        when: None,
        observation: AggregateObservationSource::Summary {
            statistic: censoring.count.clone(),
        },
        likelihood: Box::new(ObservationLikelihood::Custom {
            support: Default::default(),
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
        when: None,
        observation: AggregateObservationSource::Value,
        likelihood: Box::new(ObservationLikelihood::Custom {
            support: Default::default(),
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
        when: None,
        observation: AggregateObservationSource::Value,
        likelihood: Box::new(ObservationLikelihood::Custom {
            support: Default::default(),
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

/// The moments of the reported summary a `mbma_truncated_summary` endpoint scores: `(mu_T,
/// sigma_T^2/k)` under censoring, `(pred, sigma^2/n)` without it. Simulation draws from these, so it
/// draws from what it fits — the per-observation residual model would be centred on `pred` rather
/// than on the mean of the *retained* observations, and wrong by a factor of the sample size.
pub(crate) fn truncated_summary_moments(
    error: &TbsErrorModel,
    sample_size: &SemanticId,
    censoring: Option<&MbmaCensoring>,
) -> Option<(Expression, Expression)> {
    let TbsErrorModel::AdditiveNormal { sigma_add } = error else {
        return None;
    };
    let sigma = fixed(sigma_add);
    let Some(censoring) = censoring else {
        return Some((Expression::Prediction, div(sq(sigma), summary(sample_size))));
    };
    let truncation = Truncation::new(sigma, sample_size, censoring);
    Some((
        truncation.truncated_mean(),
        truncation.reported_mean_variance(),
    ))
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

/// One reported quantile of an MBMA order-statistic summary.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MbmaQuantile {
    /// Where in the ordered sample it sits, in `(0, 1)`: `0.5` for a median, `0.25`/`0.75` for the
    /// interquartile bounds. The rank is `probability * (n + 1)` — see this module's header for why
    /// that continuous convention keeps the density proper.
    pub probability: f64,
    /// The declared summary statistic reporting this quantile's value. Exactly one quantile omits
    /// it and is bound to the record's own reported value, so the record has a DV that diagnostics
    /// and reports can read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statistic: Option<SemanticId>,
}

/// `ln phi(z) - ln sigma`, the log-density of an observation at standardized position `z`.
fn ln_normal_density(z: &Expression, sigma: &Expression) -> Expression {
    sub(
        sub(
            neg(div(sq(z.clone()), c(2.0))),
            c(0.5 * math::ln(2.0 * std::f64::consts::PI)),
        ),
        Expression::Log {
            arg: Box::new(sigma.clone()),
        },
    )
}

/// `Phi(z) = (1 + erf(z/sqrt(2)))/2`. Used only for the *interior* spacings, whose differences are
/// `O(1/k)` for realistic quantiles; the two tails go through `log_ndtr` instead, which does not
/// underflow.
fn normal_cdf(z: &Expression) -> Expression {
    div(
        add(vec![
            c(1.0),
            Expression::Erf {
                arg: Box::new(div(z.clone(), c(std::f64::consts::SQRT_2))),
            },
        ]),
        c(2.0),
    )
}

/// Validates the declared quantile list and returns it with the value-bound entry identified.
fn checked_quantiles<'a>(
    endpoint: &SemanticId,
    quantiles: &'a [MbmaQuantile],
) -> Result<&'a [MbmaQuantile]> {
    if quantiles.is_empty() {
        return Err(MantraError::Validation(format!(
            "endpoint {}: mbma_order_statistic_summary declares no quantiles, so it scores nothing",
            endpoint.0
        )));
    }
    let mut previous = 0.0;
    for quantile in quantiles {
        if !(quantile.probability > 0.0 && quantile.probability < 1.0) {
            return Err(MantraError::Validation(format!(
                "endpoint {}: mbma_order_statistic_summary quantile probability {} must lie in \
(0, 1)",
                endpoint.0, quantile.probability
            )));
        }
        if quantile.probability <= previous {
            return Err(MantraError::Validation(format!(
                "endpoint {}: mbma_order_statistic_summary quantile probabilities must be strictly \
increasing, but {} follows {previous}",
                endpoint.0, quantile.probability
            )));
        }
        previous = quantile.probability;
    }
    let value_bound = quantiles
        .iter()
        .filter(|quantile| quantile.statistic.is_none())
        .count();
    if value_bound != 1 {
        return Err(MantraError::Validation(format!(
            "endpoint {}: exactly one mbma_order_statistic_summary quantile must omit `statistic` \
and so be bound to the record's own reported value, but {value_bound} do",
            endpoint.0
        )));
    }
    let mut seen = Vec::new();
    for statistic in quantiles.iter().filter_map(|q| q.statistic.as_ref()) {
        if seen.contains(&statistic) {
            return Err(MantraError::Validation(format!(
                "endpoint {}: mbma_order_statistic_summary names summary statistic '{}' for two \
quantiles",
                endpoint.0, statistic.0
            )));
        }
        seen.push(statistic);
    }
    Ok(quantiles)
}

/// Desugars an `mbma_order_statistic_summary` likelihood into the equivalent aggregate term list: a
/// single `custom` term over the record's value, reading the other reported quantiles as summary
/// statistics. The density is joint over the quantiles, so it is one term rather than several —
/// exactly the "one `custom` term is the general one-expression form" idiom.
pub(crate) fn order_statistic_summary_terms(
    endpoint: &SemanticId,
    error: &TbsErrorModel,
    sample_size: &SemanticId,
    quantiles: &[MbmaQuantile],
) -> Result<Vec<AggregateTerm>> {
    let quantiles = checked_quantiles(endpoint, quantiles)?;
    let n = summary(sample_size);
    let sigma = Expression::Sqrt {
        arg: Box::new(crate::tbs_error_variance_expr(
            error,
            Expression::Prediction,
        )),
    };

    // Each quantile's standardized position, its log-density, and its CDF.
    let positions: Vec<Expression> = quantiles
        .iter()
        .map(|quantile| {
            let x = match &quantile.statistic {
                Some(statistic) => summary(statistic),
                None => Expression::Observation,
            };
            div(sub(x, Expression::Prediction), sigma.clone())
        })
        .collect();

    // `r_i = p_i (n + 1)`; the Dirichlet parameters are the rank gaps, and they sum to `n + 1`.
    let rank = |probability: f64| mul(vec![c(probability), add(vec![n.clone(), c(1.0)])]);
    let mut parameters = Vec::with_capacity(quantiles.len() + 1);
    parameters.push(rank(quantiles[0].probability));
    for pair in quantiles.windows(2) {
        parameters.push(rank(pair[1].probability - pair[0].probability));
    }
    parameters.push(add(vec![
        sub(n.clone(), rank(quantiles[quantiles.len() - 1].probability)),
        c(1.0),
    ]));

    // The spacings: the two tails through `log_ndtr`, the interior as `erf` differences.
    let mut log_spacings = Vec::with_capacity(parameters.len());
    log_spacings.push(log_ndtr(positions[0].clone()));
    for pair in positions.windows(2) {
        log_spacings.push(Expression::Log {
            arg: Box::new(sub(normal_cdf(&pair[1]), normal_cdf(&pair[0]))),
        });
    }
    log_spacings.push(log_ndtr(neg(positions[positions.len() - 1].clone())));

    let mut terms = vec![lgamma(add(vec![n.clone(), c(1.0)]))];
    for (parameter, log_spacing) in parameters.iter().zip(&log_spacings) {
        terms.push(neg(lgamma(parameter.clone())));
        terms.push(mul(vec![
            sub(parameter.clone(), c(1.0)),
            log_spacing.clone(),
        ]));
    }
    for position in &positions {
        terms.push(ln_normal_density(position, &sigma));
    }

    Ok(vec![AggregateTerm {
        id: SemanticId("order_statistics".into()),
        when: None,
        observation: AggregateObservationSource::Value,
        likelihood: Box::new(ObservationLikelihood::Custom {
            support: Default::default(),
            parameters: crate::tbs_error_parameter_ids(error),
            observed_nll: neg(add(terms)),
            // A censored reported quantile would censor every quantile below it too, so the joint
            // density is not the marginal; the missing slot is an explicit error by name.
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            // No closed form: the score involves `phi(Phi^-1(U))/spacing` terms whose Dirichlet
            // expectation is not analytic. Omitting it makes the aggregate declare
            // `MonteCarloScore`, which the default `Rtr` fits.
            fisher_weight: None,
            // `E[X_(s)]` has no elementary closed form either, so diagnostics fall back to the
            // prediction, the same convention every other family without one uses.
            expected_observation: None,
        }),
    }])
}
