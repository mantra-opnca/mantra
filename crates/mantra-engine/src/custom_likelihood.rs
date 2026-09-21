//! Exact forward-mode AD evaluation and derivatives for custom and convenience observation likelihoods.
//!
//! Evaluates per-record negative log-likelihood contributions and their exact 1st, 2nd, 3rd, and 4th
//! order derivatives via dual numbers (`SecondOrderDual`, `HigherOrderDual`), ensuring zero finite
//! differencing anywhere in the gradient, Hessian, and Laplace log-determinant tensor chains.

use std::collections::BTreeMap;

use mantra_model::{
    evaluate_likelihood_expression, evaluate_likelihood_expression_forward,
    CompiledCustomLikelihood, DualNumber, HigherOrderDual, SecondOrderDual,
};
use mantra_types::{MantraError, Result};

use crate::Prediction;

fn second_order_variable(value: f64, index: usize, dimension: usize) -> SecondOrderDual {
    let mut dual = SecondOrderDual::constant(value, dimension);
    dual.gradient[index] = 1.0;
    dual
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
    if let Some(obs) = prediction.observation {
        evaluate_likelihood_expression(
            &custom.observed_nll,
            &defs,
            &params,
            prediction.prediction,
            Some(obs),
            prediction.lloq,
        )
    } else if let Some(lloq) = prediction.lloq {
        let censored_expr = custom.censored_nll.as_ref().ok_or_else(|| {
            MantraError::Unsupported(format!(
                "custom likelihood '{}' does not define a censored (BLQ) branch",
                custom.family.name()
            ))
        })?;
        evaluate_likelihood_expression(
            censored_expr,
            &defs,
            &params,
            prediction.prediction,
            None,
            Some(lloq),
        )
    } else {
        Err(MantraError::Validation(
            "record has neither observation nor lloq".into(),
        ))
    }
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
    let res = if let Some(obs) = prediction.observation {
        evaluate_likelihood_expression_forward(
            &custom.observed_nll,
            &defs,
            &params,
            &pred_dual,
            Some(obs),
            prediction.lloq,
        )?
    } else if let Some(lloq) = prediction.lloq {
        let censored_expr = custom.censored_nll.as_ref().ok_or_else(|| {
            MantraError::Unsupported(format!(
                "custom likelihood '{}' does not define a censored (BLQ) branch",
                custom.family.name()
            ))
        })?;
        evaluate_likelihood_expression_forward(
            censored_expr,
            &defs,
            &params,
            &pred_dual,
            None,
            Some(lloq),
        )?
    } else {
        return Err(MantraError::Validation(
            "record has neither observation nor lloq".into(),
        ));
    };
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
    let res = if let Some(obs) = prediction.observation {
        evaluate_likelihood_expression_forward(
            &custom.observed_nll,
            &defs,
            &params,
            &pred_dual,
            Some(obs),
            prediction.lloq,
        )?
    } else if let Some(lloq) = prediction.lloq {
        let censored_expr = custom.censored_nll.as_ref().ok_or_else(|| {
            MantraError::Unsupported(format!(
                "custom likelihood '{}' does not define a censored (BLQ) branch",
                custom.family.name()
            ))
        })?;
        evaluate_likelihood_expression_forward(
            censored_expr,
            &defs,
            &params,
            &pred_dual,
            None,
            Some(lloq),
        )?
    } else {
        return Err(MantraError::Validation(
            "record has neither observation nor lloq".into(),
        ));
    };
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
    if let Some(obs) = prediction.observation {
        evaluate_likelihood_expression_forward(
            &custom.observed_nll,
            &defs,
            &params,
            pred,
            Some(obs),
            prediction.lloq,
        )
    } else if let Some(lloq) = prediction.lloq {
        let censored_expr = custom.censored_nll.as_ref().ok_or_else(|| {
            MantraError::Unsupported(format!(
                "custom likelihood '{}' does not define a censored (BLQ) branch",
                custom.family.name()
            ))
        })?;
        evaluate_likelihood_expression_forward(
            censored_expr,
            &defs,
            &params,
            pred,
            None,
            Some(lloq),
        )
    } else {
        Err(MantraError::Validation(
            "record has neither observation nor lloq".into(),
        ))
    }
}
