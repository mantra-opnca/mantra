//! Exact forward-mode AD evaluation and derivatives for custom and convenience observation likelihoods.
//!
//! Evaluates per-record negative log-likelihood contributions and their exact 1st, 2nd, 3rd, and 4th
//! order derivatives via dual numbers (`SecondOrderDual`, `HigherOrderDual`), ensuring zero finite
//! differencing anywhere in the gradient, Hessian, and Laplace log-determinant tensor chains.

use std::collections::BTreeMap;

use mantra_model::{
    evaluate_likelihood_expression_forward_with_lag, evaluate_likelihood_expression_with_lag,
    CensoringLimits, CompiledCustomLikelihood, DualNumber, Expression, HigherOrderDual,
    SecondOrderDual,
};
use mantra_types::{MantraError, ObservedLag, Result};

use crate::Prediction;

fn second_order_variable(value: f64, index: usize, dimension: usize) -> SecondOrderDual {
    let mut dual = SecondOrderDual::constant(value, dimension);
    dual.gradient[index] = 1.0;
    dual
}

/// The expression that scores a record, its observation leaf, its censoring limits and its lag: the
/// observed contribution for an observed record, otherwise the branch of the record's censoring
/// direction. A record with neither is an error, never a silent zero.
fn record_branch<'a>(
    prediction: &Prediction,
    custom: &'a CompiledCustomLikelihood,
) -> Result<(
    &'a Expression,
    Option<f64>,
    CensoringLimits,
    Option<ObservedLag>,
)> {
    let limits = prediction.censoring();
    if let Some(observation) = prediction.observation {
        return Ok((
            &custom.observed_nll,
            Some(observation),
            limits,
            prediction.lag,
        ));
    }
    let direction = limits.direction().ok_or_else(|| {
        MantraError::Validation("record has neither observation nor a censoring limit".into())
    })?;
    Ok((
        custom.censored_slot(direction)?,
        None,
        limits,
        prediction.lag,
    ))
}

/// Evaluates the scalar NLL contribution of a single record under a compiled custom likelihood.
pub fn evaluate_custom_nll(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
) -> Result<f64> {
    let mut params = BTreeMap::new();
    for (id, &val) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
        params.insert(id.clone(), val);
    }
    let defs = BTreeMap::new();
    let (expression, observation, limits, lag) = record_branch(prediction, custom)?;
    evaluate_likelihood_expression_with_lag(
        expression,
        &defs,
        &params,
        prediction.prediction,
        observation,
        limits,
        lag,
    )
}

/// Evaluates `(nll, d1, d2)` with respect to `prediction.prediction` for a single record.
///
/// Uses 1-dimensional `SecondOrderDual` forward-mode AD:
/// - `d1 = d(nll)/d(pred)`
/// - `d2 = d²(nll)/d(pred)²`
pub fn evaluate_custom_nll_derivatives(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
) -> Result<(f64, f64, f64)> {
    let pred_dual = second_order_variable(prediction.prediction, 0, 1);
    let mut params = BTreeMap::new();
    for (id, &val) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
        params.insert(id.clone(), SecondOrderDual::constant(val, 1));
    }
    let defs = BTreeMap::new();
    let (expression, observation, limits, lag) = record_branch(prediction, custom)?;
    let res = evaluate_likelihood_expression_forward_with_lag(
        expression,
        &defs,
        &params,
        &pred_dual,
        observation,
        limits,
        lag,
    )?;
    Ok((res.value, res.gradient[0], res.hessian[0][0]))
}

/// Evaluates `(nll, gradient, hessian)` with respect to the joint local coordinate `[pred, sigma_1, .., sigma_r]`.
///
/// Dimension is `1 + r`, where index 0 is `pred` and index `1 + k` is `custom.parameter_ids[k]`.
/// Uses `(1 + r)`-dimensional `SecondOrderDual` forward-mode AD.
pub fn evaluate_custom_nll_joint_derivatives(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let r = custom.parameter_ids.len();
    let dim = 1 + r;
    let pred_dual = second_order_variable(prediction.prediction, 0, dim);
    let mut params = BTreeMap::new();
    for (k, (id, &val)) in custom
        .parameter_ids
        .iter()
        .zip(&custom.parameter_values)
        .enumerate()
    {
        params.insert(id.clone(), second_order_variable(val, 1 + k, dim));
    }
    let defs = BTreeMap::new();
    let (expression, observation, limits, lag) = record_branch(prediction, custom)?;
    let res = evaluate_likelihood_expression_forward_with_lag(
        expression,
        &defs,
        &params,
        &pred_dual,
        observation,
        limits,
        lag,
    )?;
    Ok((res.value, res.gradient, res.hessian))
}

/// Evaluates per-record `nll` as a full `HigherOrderDual` over the joint `[fixed_log; residual_log; eta]` coordinate.
///
/// Propagates exact 1st, 2nd, 3rd, and 4th order derivative tensors through the user expression.
pub fn evaluate_custom_nll_dual(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    pred: &HigherOrderDual,
    sigma_duals: &[HigherOrderDual],
) -> Result<HigherOrderDual> {
    if sigma_duals.len() != custom.parameter_ids.len() {
        return Err(MantraError::Validation(format!(
            "custom likelihood expected {} residual duals, got {}",
            custom.parameter_ids.len(),
            sigma_duals.len()
        )));
    }
    let mut params = BTreeMap::new();
    for (id, dual) in custom.parameter_ids.iter().zip(sigma_duals) {
        params.insert(id.clone(), dual.clone());
    }
    let defs = BTreeMap::new();
    let (expression, observation, limits, lag) = record_branch(prediction, custom)?;
    evaluate_likelihood_expression_forward_with_lag(
        expression,
        &defs,
        &params,
        pred,
        observation,
        limits,
        lag,
    )
}
