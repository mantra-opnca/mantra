//! A record whose likelihood reads the state (issue #197).
//!
//! A custom likelihood may read a compartment's amount at the record through a `state` leaf. Its
//! derivatives then run through the state as well as through the prediction, so a derivative site
//! evaluates such a record's NLL in its own derivative algebra: the prediction's dual, the
//! residual parameters' duals on their charts, and the state's duals as the pass carried them
//! ([`crate::CarriedState`]), all in the site's coordinates. Nothing is chained by hand, and a
//! pass that carries no derivative of the state is refused by name.

use std::collections::BTreeMap;

use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, HigherOrderDual, ResidualError, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::{CarriedState, Prediction, PredictionRecordState};

/// Whether `prediction`'s likelihood reads the state.
pub(crate) fn reads_state(prediction: &Prediction) -> bool {
    prediction.state.is_some()
}

fn not_carried(what: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "this derivative path does not carry the {what} derivatives of the state a likelihood \
reads at a record (issue #197)"
    ))
}

/// The state a record's likelihood reads, as a first-order pass carried it.
pub(crate) fn carried_first(prediction: &Prediction) -> Result<&[ForwardValue]> {
    match prediction.state.as_ref().map(|state| &state.carried) {
        Some(CarriedState::First(values)) => Ok(values),
        _ => Err(not_carried("first-order")),
    }
}

/// The state a record's likelihood reads, as a second-order pass carried it.
pub(crate) fn carried_second(prediction: &Prediction) -> Result<&[SecondOrderDual]> {
    match prediction.state.as_ref().map(|state| &state.carried) {
        Some(CarriedState::Second(values)) => Ok(values),
        _ => Err(not_carried("second-order")),
    }
}

/// The state a record's likelihood reads, as a higher-order pass carried it.
pub(crate) fn carried_higher(prediction: &Prediction) -> Result<&[HigherOrderDual]> {
    match prediction.state.as_ref().map(|state| &state.carried) {
        Some(CarriedState::Higher(values)) => Ok(values),
        _ => Err(not_carried("higher-order")),
    }
}

/// The record's NLL as a dual of `T`: `pred` the prediction, `sigma` the endpoint's residual
/// parameters in declared order, `state` the amounts its likelihood reads, in the endpoint's
/// `state_reads` order, all in one coordinate. `None` for a record that contributes nothing
/// (excluded, missing).
pub(crate) fn record_nll<T: DualNumber>(
    model: &ExecutableModelPlan,
    prediction: &Prediction,
    residual: &ResidualError,
    pred: &T,
    sigma: &[T],
    state: &[T],
) -> Result<Option<T>> {
    if matches!(
        prediction.record_state,
        PredictionRecordState::Excluded | PredictionRecordState::Missing
    ) {
        return Ok(None);
    }
    crate::require_scorable_record(prediction, residual)?;
    let ResidualError::Custom(custom) = residual else {
        return Err(MantraError::Validation(
            "a record that reads the state is scored by a custom likelihood".into(),
        ));
    };
    if sigma.len() != custom.parameter_ids.len() {
        return Err(MantraError::Validation(format!(
            "a custom likelihood expected {} residual duals, got {}",
            custom.parameter_ids.len(),
            sigma.len()
        )));
    }
    let ode = crate::ode::generic_ode_kernel(model)?;
    let reads = &model.endpoints[prediction.endpoint].state_reads;
    if reads.len() != state.len() {
        return Err(MantraError::Validation(format!(
            "a record's likelihood reads {} compartments and the pass carried {}",
            reads.len(),
            state.len()
        )));
    }
    let state: BTreeMap<SemanticId, T> = reads
        .iter()
        .map(|&index| ode.compartments[index].clone())
        .zip(state.iter().cloned())
        .collect();
    let parameters: BTreeMap<SemanticId, T> = custom
        .parameter_ids
        .iter()
        .cloned()
        .zip(sigma.iter().cloned())
        .collect();
    let (expression, record) = crate::custom_likelihood::record_branch(prediction, custom)?;
    Ok(Some(
        mantra_model::evaluate_likelihood_expression_forward_with_state(
            expression,
            &BTreeMap::new(),
            &parameters,
            pred,
            &state,
            &record,
        )?,
    ))
}

/// The custom likelihood's residual parameters at their natural values.
fn residual_values(residual: &ResidualError) -> Result<&[f64]> {
    match residual {
        ResidualError::Custom(custom) => Ok(&custom.parameter_values),
        _ => Err(MantraError::Validation(
            "a record that reads the state is scored by a custom likelihood".into(),
        )),
    }
}

/// The record's NLL as a second-order dual over a mixed coordinate: the pass's own `s`
/// coordinates (those `pred` and the carried state are in), then, where `charts` is given, the
/// endpoint's residual coordinates on their charts (`charts[la] = (d sigma/dx, d^2 sigma/dx^2)`);
/// without it the residual parameters are constants. A site maps the result's slots back onto its
/// own. `None` as for [`record_nll`].
pub(crate) fn record_nll_mixed_second_order(
    model: &ExecutableModelPlan,
    prediction: &Prediction,
    residual: &ResidualError,
    pred: &SecondOrderDual,
    charts: Option<&[(f64, f64)]>,
) -> Result<Option<SecondOrderDual>> {
    let values = residual_values(residual)?;
    let s = pred.gradient.len();
    let width = s + charts.map_or(0, <[(f64, f64)]>::len);
    let structural: Vec<usize> = (0..s).collect();
    let state = carried_second(prediction)?;
    if let Some(other) = state.iter().find(|dual| dual.gradient.len() != s) {
        return Err(MantraError::Validation(format!(
            "the carried state has width {} where the prediction has {s}",
            other.gradient.len()
        )));
    }
    let state: Vec<SecondOrderDual> = state
        .iter()
        .map(|dual| dual.embed(&structural, width))
        .collect();
    let sigma: Vec<SecondOrderDual> = values
        .iter()
        .enumerate()
        .map(|(la, value)| {
            let mut dual = SecondOrderDual::constant(*value, width);
            if let Some((d1, d2)) = charts.map(|charts| charts[la]) {
                dual.gradient[s + la] = d1;
                dual.hessian[s + la][s + la] = d2;
            }
            dual
        })
        .collect();
    record_nll(
        model,
        prediction,
        residual,
        &pred.embed(&structural, width),
        &sigma,
        &state,
    )
}

/// The record's NLL as a first-order dual over the same mixed coordinate as
/// [`record_nll_mixed_second_order`]. The carried state may be wider than the site's coordinate
/// (a joint pass read by an eta-only site): its last `state_tail` slots are the site's.
pub(crate) fn record_nll_mixed_first_order(
    model: &ExecutableModelPlan,
    prediction: &Prediction,
    residual: &ResidualError,
    pred: &ForwardValue,
    state_tail: usize,
    charts: Option<&[f64]>,
) -> Result<Option<ForwardValue>> {
    let values = residual_values(residual)?;
    let s = pred.derivatives.len();
    let width = s + charts.map_or(0, <[f64]>::len);
    let widen = |derivatives: &[f64]| {
        let mut out = derivatives.to_vec();
        out.resize(width, 0.0);
        out
    };
    let state: Vec<ForwardValue> = carried_first(prediction)?
        .iter()
        .map(|dual| {
            let tail = &dual.derivatives[dual.derivatives.len() - state_tail..];
            ForwardValue {
                value: dual.value,
                derivatives: widen(tail),
            }
        })
        .collect();
    let sigma: Vec<ForwardValue> = values
        .iter()
        .enumerate()
        .map(|(la, value)| {
            let mut derivatives = vec![0.0; width];
            if let Some(d1) = charts.map(|charts| charts[la]) {
                derivatives[s + la] = d1;
            }
            ForwardValue {
                value: *value,
                derivatives,
            }
        })
        .collect();
    record_nll(
        model,
        prediction,
        residual,
        &ForwardValue {
            value: pred.value,
            derivatives: widen(&pred.derivatives),
        },
        &sigma,
        &state,
    )
}

/// A record's place in a joint `[fixed_log; residual; eta]` site (issue #197): where the pass's
/// structural slots go (`coords`), where the residual block starts (`p`), the endpoint's residual
/// coordinates (`residual_start..residual_start + r_local`) and every residual coordinate's chart
/// (`charts[a] = (d sigma/dx, d^2 sigma/dx^2, ..)`).
pub(crate) struct JointPlacement<'a> {
    pub coords: &'a [usize],
    pub p: usize,
    pub residual_start: usize,
    pub r_local: usize,
    pub charts: &'a [(f64, f64, f64, f64)],
}

impl JointPlacement<'_> {
    fn local_charts(&self) -> Vec<(f64, f64)> {
        (0..self.r_local)
            .map(|la| {
                let chart = self.charts[self.residual_start + la];
                (chart.0, chart.1)
            })
            .collect()
    }

    /// The global slot of mixed slot `k` (structural first, then the endpoint's residuals).
    fn global(&self, k: usize) -> usize {
        let s = self.coords.len();
        if k < s {
            self.coords[k]
        } else {
            self.p + self.residual_start + (k - s)
        }
    }

    /// The record's NLL, gradient and Hessian, added at their global slots.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_second_order(
        &self,
        model: &ExecutableModelPlan,
        prediction: &Prediction,
        residual: &ResidualError,
        structural_gradient: &[f64],
        structural_hessian: &[Vec<f64>],
        gradient: &mut [f64],
        hessian: &mut [Vec<f64>],
    ) -> Result<Option<f64>> {
        let pred = SecondOrderDual {
            value: prediction.prediction,
            gradient: structural_gradient.to_vec(),
            hessian: mantra_model::FlatSquare::from_rows(structural_hessian),
        };
        let charts = self.local_charts();
        let Some(nll) =
            record_nll_mixed_second_order(model, prediction, residual, &pred, Some(&charts))?
        else {
            return Ok(None);
        };
        let width = nll.gradient.len();
        for k in 0..width {
            gradient[self.global(k)] += nll.gradient[k];
            for l in 0..width {
                hessian[self.global(k)][self.global(l)] += nll.hessian[k][l];
            }
        }
        Ok(Some(nll.value))
    }

    /// The record's NLL and gradient, added at their global slots.
    pub(crate) fn add_first_order(
        &self,
        model: &ExecutableModelPlan,
        prediction: &Prediction,
        residual: &ResidualError,
        structural_gradient: &[f64],
        gradient: &mut [f64],
    ) -> Result<Option<f64>> {
        let pred = ForwardValue {
            value: prediction.prediction,
            derivatives: structural_gradient.to_vec(),
        };
        let charts: Vec<f64> = self.local_charts().iter().map(|(d1, _)| *d1).collect();
        let Some(nll) = record_nll_mixed_first_order(
            model,
            prediction,
            residual,
            &pred,
            structural_gradient.len(),
            Some(&charts),
        )?
        else {
            return Ok(None);
        };
        for (k, d) in nll.derivatives.iter().enumerate() {
            gradient[self.global(k)] += d;
        }
        Ok(Some(nll.value))
    }
}

/// The record's NLL gradient in its local coordinates `[prediction; residual parameters; amounts
/// read]`, at the values the record carries (the adjoint's seed, issue #197), and how many amounts
/// it reads. `None` as for [`record_nll`].
pub(crate) fn record_local_gradient(
    model: &ExecutableModelPlan,
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<(Option<Vec<f64>>, usize)> {
    let values = residual_values(residual)?;
    let ode = crate::ode::generic_ode_kernel(model)?;
    let reads = &model.endpoints[prediction.endpoint].state_reads;
    let record_state = prediction
        .state
        .as_ref()
        .ok_or_else(|| not_carried("record"))?;
    let r = values.len();
    let width = 1 + r + reads.len();
    let unit = |value: f64, slot: usize| {
        let mut derivatives = vec![0.0; width];
        derivatives[slot] = 1.0;
        ForwardValue { value, derivatives }
    };
    let sigma: Vec<ForwardValue> = values
        .iter()
        .enumerate()
        .map(|(la, value)| unit(*value, 1 + la))
        .collect();
    let state = reads
        .iter()
        .enumerate()
        .map(|(j, &index)| {
            let id = &ode.compartments[index];
            record_state
                .values
                .get(id)
                .map(|value| unit(*value, 1 + r + j))
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the record carries no amount of compartment {}",
                        id.0
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let nll = record_nll(
        model,
        prediction,
        residual,
        &unit(prediction.prediction, 0),
        &sigma,
        &state,
    )?;
    Ok((nll.map(|nll| nll.derivatives), reads.len()))
}
