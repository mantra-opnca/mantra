//! Per-row negative log-likelihood of a nuisance model, with its exact gradient and observed
//! Hessian in the parameters and the row's expected (Fisher) information.
//!
//! No density is written here. The Bernoulli-logit law is the distribution library's `bernoulli`
//! with its probability bound to the predictor through the logit link
//! (`mantra_model::distributions::build`); a normal law is the declared normal-family error kind's
//! own variance and Gaussian density (`TbsErrorModel`). Both are expressions in the `prediction`
//! and `observation` leaves, evaluated by the model crate's forward evaluator on second-order duals
//! with the predictor as the prediction. The expected information of a Gaussian law with mean
//! `mu(theta)` and variance `V(theta)` is `dmu dmu' / V + dV dV' / (2 V^2)`; of the Bernoulli law,
//! the library's Fisher weight times `deta deta'`.

use super::expression::Predictor;
use crate::request::NuisanceFamily;
use mantra_model::distributions::{build, DistributionFamily, ParameterBinding, ParameterLink};
use mantra_model::{
    evaluate_likelihood_expression_for_record, evaluate_likelihood_expression_forward_for_record,
    CensoringLimits, Expression, FlatSquare, LikelihoodRecord, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};
use std::collections::BTreeMap;

/// One row's contribution: value, gradient, observed Hessian, expected information.
#[derive(Debug, Clone)]
pub struct RowTerm {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub fisher: Vec<Vec<f64>>,
}

/// A family's law as expressions in `prediction` (the predictor), `observation` and its own
/// parameters' `fixed` leaves.
#[derive(Debug, Clone)]
pub struct Family {
    pub family: NuisanceFamily,
    nll: Expression,
    /// Normal: `V(prediction)`.
    variance: Option<Expression>,
    /// Bernoulli: the Fisher weight on the logit scale, and `E[y] = expit(prediction)`.
    fisher_weight: Option<Expression>,
    mean: Option<Expression>,
}

impl Family {
    pub fn new(family: &NuisanceFamily) -> Result<Self> {
        match family {
            NuisanceFamily::BernoulliLogit => {
                let bindings = BTreeMap::from([(
                    "theta".to_string(),
                    ParameterBinding::Prediction {
                        link: ParameterLink::Logit,
                    },
                )]);
                let built = build(DistributionFamily::Bernoulli, &bindings)?;
                let fisher_weight = built.fisher_weight.map_err(|reason| {
                    MantraError::Unsupported(format!("bernoulli Fisher weight: {reason}"))
                })?;
                Ok(Self {
                    family: family.clone(),
                    nll: built.observed_nll,
                    variance: None,
                    fisher_weight: Some(fisher_weight),
                    mean: built.expected_observation,
                })
            }
            NuisanceFamily::Normal { error } => Ok(Self {
                family: family.clone(),
                nll: error.negative_log_density_expression(
                    Expression::Observation,
                    Expression::Prediction,
                ),
                variance: Some(error.variance_expression(Expression::Prediction)),
                fisher_weight: None,
                mean: None,
            }),
            // Issue #338: the quasi-binomial logit regresses a probability in [0, 1] (an iterated
            // outcome regression's response is itself a fitted probability). Its quasi-likelihood
            // is the Bernoulli log-likelihood's expression written for a fractional response,
            // `softplus(eta) - y eta`, whose score is `(expit(eta) - y) d eta` and whose
            // information weight is `expit(eta) (1 - expit(eta))`; the distribution library's
            // Bernoulli law is not reused because its support condition refuses a non-integer `y`.
            NuisanceFamily::QuasiBinomialLogit => {
                let eta = || Box::new(Expression::Prediction);
                let expit = || Expression::Expit { arg: eta() };
                Ok(Self {
                    family: family.clone(),
                    nll: Expression::Subtract {
                        left: Box::new(Expression::Softplus { arg: eta() }),
                        right: Box::new(Expression::Multiply {
                            args: vec![Expression::Observation, Expression::Prediction],
                        }),
                    },
                    variance: None,
                    fisher_weight: Some(Expression::Multiply {
                        args: vec![
                            expit(),
                            Expression::Subtract {
                                left: Box::new(Expression::Constant { value: 1.0 }),
                                right: Box::new(expit()),
                            },
                        ],
                    }),
                    mean: Some(expit()),
                })
            }
        }
    }

    /// The variance at a predictor value (normal families).
    pub fn variance(
        &self,
        parameters: &BTreeMap<SemanticId, f64>,
        location: f64,
    ) -> Result<Option<f64>> {
        self.variance
            .as_ref()
            .map(|v| evaluate_f64(v, parameters, location))
            .transpose()
    }

    /// `E[y]` at a predictor value (the event probability of the Bernoulli law).
    pub fn mean(&self, parameters: &BTreeMap<SemanticId, f64>, location: f64) -> Result<f64> {
        match &self.mean {
            Some(m) => evaluate_f64(m, parameters, location),
            None => Ok(location),
        }
    }
}

fn evaluate_f64(
    expression: &Expression,
    parameters: &BTreeMap<SemanticId, f64>,
    prediction: f64,
) -> Result<f64> {
    evaluate_likelihood_expression_for_record(
        expression,
        &BTreeMap::new(),
        parameters,
        prediction,
        &LikelihoodRecord::new(None, CensoringLimits::NONE),
    )
}

fn seeded(theta: &[f64], ids: &[String]) -> BTreeMap<SemanticId, SecondOrderDual> {
    let n = theta.len();
    ids.iter()
        .zip(theta)
        .enumerate()
        .map(|(i, (id, value))| {
            let mut gradient = vec![0.0; n];
            gradient[i] = 1.0;
            (
                SemanticId(id.clone()),
                SecondOrderDual {
                    value: *value,
                    gradient,
                    hessian: FlatSquare::zeros(n),
                },
            )
        })
        .collect()
}

fn outer(a: &[f64], scale: f64, into: &mut [Vec<f64>]) {
    for (i, ai) in a.iter().enumerate() {
        for (j, aj) in a.iter().enumerate() {
            into[i][j] += scale * ai * aj;
        }
    }
}

/// The negative log-likelihood of `response` on one row at `theta`, with its derivatives.
pub fn row_term(
    predictor: &Predictor,
    family: &Family,
    theta: &[f64],
    row: &BTreeMap<String, f64>,
    response: f64,
) -> Result<RowTerm> {
    let n = theta.len();
    let location = predictor.second_order(theta, row)?;
    if !location.value.is_finite() {
        return Err(MantraError::Numerical(format!(
            "the predictor is not finite ({})",
            location.value
        )));
    }
    let parameters = seeded(theta, &predictor.parameters);
    let record = LikelihoodRecord::new(Some(response), CensoringLimits::NONE);
    let nll = evaluate_likelihood_expression_forward_for_record(
        &family.nll,
        &BTreeMap::new(),
        &parameters,
        &location,
        &record,
    )?;
    if !nll.value.is_finite() {
        return Err(MantraError::Numerical(format!(
            "the row's negative log-likelihood is not finite ({})",
            nll.value
        )));
    }
    let mut fisher = vec![vec![0.0; n]; n];
    match (&family.variance, &family.fisher_weight) {
        (Some(variance), _) => {
            let v = evaluate_likelihood_expression_forward_for_record(
                variance,
                &BTreeMap::new(),
                &parameters,
                &location,
                &record,
            )?;
            if !(v.value.is_finite() && v.value > 0.0) {
                return Err(MantraError::Numerical(format!(
                    "the variance is not positive ({})",
                    v.value
                )));
            }
            outer(&location.gradient, 1.0 / v.value, &mut fisher);
            outer(&v.gradient, 0.5 / (v.value * v.value), &mut fisher);
        }
        (None, Some(weight)) => {
            let values: BTreeMap<SemanticId, f64> = parameters
                .iter()
                .map(|(k, d)| (k.clone(), d.value))
                .collect();
            let w = evaluate_f64(weight, &values, location.value)?;
            outer(&location.gradient, w, &mut fisher);
        }
        (None, None) => unreachable!("every family carries a variance or a Fisher weight"),
    }
    Ok(RowTerm {
        value: nll.value,
        gradient: nll.gradient.clone(),
        hessian: (0..n).map(|i| nll.hessian[i].to_vec()).collect(),
        fisher,
    })
}
