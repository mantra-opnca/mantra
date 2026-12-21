//! Exact forward-mode AD evaluation and derivatives for custom and convenience observation likelihoods.
//!
//! Evaluates per-record negative log-likelihood contributions and their exact 1st, 2nd, 3rd, and 4th
//! order derivatives via dual numbers (`SecondOrderDual`, `HigherOrderDual`), ensuring zero finite
//! differencing anywhere in the gradient, Hessian, and Laplace log-determinant tensor chains.

use std::collections::BTreeMap;

use mantra_model::scaled::Scaled;
use mantra_model::{
    evaluate_likelihood_expression_for_record, evaluate_likelihood_expression_forward_for_record,
    CompiledCustomLikelihood, DualNumber, Expression, ForwardValue, LikelihoodRecord,
    SecondOrderDual,
};
use mantra_types::{MantraError, Result};

use crate::Prediction;

fn second_order_variable(value: f64, index: usize, dimension: usize) -> SecondOrderDual {
    let mut dual = SecondOrderDual::constant(value, dimension);
    dual.gradient[index] = 1.0;
    dual
}

/// The expression that scores a record, paired with the record's own data (its observation leaf,
/// censoring limits, observed lag and declared summary statistics): the observed contribution for
/// an observed record, otherwise the branch of the record's censoring direction. A record with
/// neither is an error, never a silent zero.
pub(crate) fn record_branch<'a>(
    prediction: &'a Prediction,
    custom: &'a CompiledCustomLikelihood,
) -> Result<(&'a Expression, LikelihoodRecord<'a>)> {
    let limits = prediction.censoring();
    let data = |observation: Option<f64>| {
        LikelihoodRecord::new(observation, limits)
            .with_lag(prediction.lag)
            .with_summary(prediction.summary.as_ref())
            .with_time(Some(prediction.time))
            .with_clocks(prediction.clocks.as_ref())
            .with_state(prediction.state.as_ref().map(|state| &state.values))
            .with_record_values(prediction.record_values.as_ref())
    };
    if let Some(observation) = prediction.observation {
        return Ok((&custom.observed_nll, data(Some(observation))));
    }
    let direction = limits.direction().ok_or_else(|| {
        MantraError::Validation("record has neither observation nor a censoring limit".into())
    })?;
    Ok((custom.censored_slot(direction)?, data(None)))
}

/// A derivative of a record's NLL in the prediction (and residual parameters) alone is wrong for a
/// likelihood that reads the state (issue #197): its state carries derivatives of its own. Such a
/// record is refused by name here; the paths that carry the state differentiate it themselves.
fn refuse_uncarried_state(prediction: &Prediction) -> Result<()> {
    if prediction.state.is_some() {
        return Err(MantraError::Unsupported(
            "this derivative path differentiates a record's likelihood in its prediction alone, \
and this likelihood also reads the state at the record (issue #197), whose derivatives it does not \
carry"
                .into(),
        ));
    }
    Ok(())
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
    let (expression, record) = record_branch(prediction, custom)?;
    evaluate_likelihood_expression_for_record(
        expression,
        &defs,
        &params,
        prediction.prediction,
        &record,
    )
}

/// Evaluates `(nll, d1, d2)` with respect to `prediction.prediction` for a single record.
///
/// Uses 1-dimensional `SecondOrderDual` forward-mode AD:
/// - `d1 = d(nll)/d(pred)`
/// - `d2 = d²(nll)/d(pred)²`
///
/// These are derivatives in the prediction itself, which overflow where the prediction is tiny
/// (a Poisson record's `y / lambda^2`) although the value is finite; a caller that composes them
/// with the prediction's sensitivities takes [`evaluate_custom_nll_derivatives_in_units`].
pub fn evaluate_custom_nll_derivatives(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
) -> Result<(f64, f64, f64)> {
    evaluate_custom_nll_derivatives_in_units(prediction, custom, 1.0)
}

/// [`evaluate_custom_nll_derivatives`] with respect to `u = prediction / scale` (issue #356):
/// `d1 = scale d(nll)/d(pred)`, `d2 = scale^2 d²(nll)/d(pred)²`, for `scale` a power of two
/// ([`mantra_model::binary_scale::binary_scale`] of the prediction). A caller composes them with
/// the prediction's sensitivities divided by `scale`. In units of one this is the derivative in the
/// prediction, bit for bit; in the prediction's own binary units it is finite wherever the
/// prediction's scale cancels, as it does in `y / lambda^2` composed with `d lambda`.
pub fn evaluate_custom_nll_derivatives_in_units(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    scale: f64,
) -> Result<(f64, f64, f64)> {
    refuse_uncarried_state(prediction)?;
    let mut pred_dual = second_order_variable(prediction.prediction, 0, 1);
    pred_dual.gradient[0] = scale;
    let mut params = BTreeMap::new();
    for (id, &val) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
        params.insert(id.clone(), SecondOrderDual::constant(val, 1));
    }
    let defs = BTreeMap::new();
    let (expression, record) = record_branch(prediction, custom)?;
    let res = evaluate_likelihood_expression_forward_for_record(
        expression, &defs, &params, &pred_dual, &record,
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
    evaluate_custom_nll_joint_derivatives_in_units(prediction, custom, 1.0)
}

/// [`evaluate_custom_nll_joint_derivatives`] with index 0 the coordinate `u = prediction / scale`
/// (issue #356), as [`evaluate_custom_nll_derivatives_in_units`]; the residual coordinates are
/// unchanged.
pub fn evaluate_custom_nll_joint_derivatives_in_units(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    scale: f64,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    refuse_uncarried_state(prediction)?;
    let r = custom.parameter_ids.len();
    let dim = 1 + r;
    let mut pred_dual = second_order_variable(prediction.prediction, 0, dim);
    pred_dual.gradient[0] = scale;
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
    let (expression, record) = record_branch(prediction, custom)?;
    let res = evaluate_likelihood_expression_forward_for_record(
        expression, &defs, &params, &pred_dual, &record,
    )?;
    Ok((res.value, res.gradient, res.hessian.to_rows()))
}

/// [`evaluate_custom_nll`] of a record whose prediction is `2^exponent * unit` (issue #357):
/// the expression evaluated over the log-space carrier, so a `log(prediction)` below `f64`'s range
/// is exact and every other term is a correctly rounded number.
pub fn evaluate_custom_nll_in_binary_units(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    (exponent, unit): (i64, f64),
) -> Result<f64> {
    refuse_uncarried_state(prediction)?;
    let pred = Scaled::new(exponent, ForwardValue::constant(unit, 0));
    let mut params = BTreeMap::new();
    for (id, &val) in custom.parameter_ids.iter().zip(&custom.parameter_values) {
        params.insert(id.clone(), Scaled::<ForwardValue>::constant(val, 0));
    }
    let defs = BTreeMap::new();
    let (expression, record) = record_branch(prediction, custom)?;
    let nll = evaluate_likelihood_expression_forward_for_record(
        expression, &defs, &params, &pred, &record,
    )?;
    Ok(nll.value())
}

/// [`evaluate_custom_nll_joint_derivatives_in_units`] of a record whose prediction is
/// `2^exponent * unit` (issue #357): index 0 is the coordinate `prediction / 2^exponent`, whose
/// value is `unit`, and the derivatives are read out of the log-space carrier as numbers.
pub fn evaluate_custom_nll_joint_derivatives_in_binary_units(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    (exponent, unit): (i64, f64),
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    refuse_uncarried_state(prediction)?;
    let r = custom.parameter_ids.len();
    let dim = 1 + r;
    let pred = Scaled::new(exponent, second_order_variable(unit, 0, dim));
    let mut params = BTreeMap::new();
    for (k, (id, &val)) in custom
        .parameter_ids
        .iter()
        .zip(&custom.parameter_values)
        .enumerate()
    {
        params.insert(
            id.clone(),
            Scaled::from_plain(second_order_variable(val, 1 + k, dim)),
        );
    }
    let defs = BTreeMap::new();
    let (expression, record) = record_branch(prediction, custom)?;
    let res = evaluate_likelihood_expression_forward_for_record(
        expression, &defs, &params, &pred, &record,
    )?
    .to_plain();
    Ok((res.value, res.gradient, res.hessian.to_rows()))
}

/// Evaluates per-record `nll` as a full `HigherOrderDual` over the joint `[fixed_log; residual_log; eta]` coordinate.
///
/// Propagates exact 1st, 2nd, 3rd, and 4th order derivative tensors through the user expression.
///
/// Generic over the carrier: the log-space rerun of the fourth-order pass (issue #357) evaluates
/// it over `Scaled<HigherOrderDual>`, so a `log(prediction)` below `f64`'s range is exact.
pub fn evaluate_custom_nll_dual<T: DualNumber>(
    prediction: &Prediction,
    custom: &CompiledCustomLikelihood,
    pred: &T,
    sigma_duals: &[T],
) -> Result<T> {
    refuse_uncarried_state(prediction)?;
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
    let (expression, record) = record_branch(prediction, custom)?;
    evaluate_likelihood_expression_forward_for_record(expression, &defs, &params, pred, &record)
}
