//! One subject's observation term as a function of the residual parameters alone, its predictions
//! held (issue #448).
//!
//! Where a residual parameter moves and nothing else does, the predictions do not: the kernel
//! solve is the same at every value of it. An M-step over draws whose only moving coordinates are
//! residual therefore needs each draw's predictions once, and no sensitivity of them. The term is
//! the residual block of [`crate::observation_nll_joint_gradient_hessian`], from the same record
//! derivatives composed by the same chain ([`add_residual_curvature`]).

use crate::state_likelihood::reads_state;
use crate::{
    hidden_markov, record_nll_joint_derivatives, sde_kalman, simulate_subject_predictions,
    Prediction, SecondOrderJoint, SubjectEvents,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result};

/// Adds one record's residual-by-residual second derivatives to `hessian`, whose residual block
/// starts at `p`. `mult` chains a bound scale's resolved value back to its base coordinate, and
/// `chart` the natural-scale derivative to the residual chart's.
pub(crate) fn add_residual_curvature(
    hessian: &mut [Vec<f64>],
    p: usize,
    residual_start: usize,
    local_gradient: &[f64],
    local_hessian: &[Vec<f64>],
    mult: &[f64],
    chart: &[(f64, f64, f64, f64)],
) {
    for la in 0..mult.len() {
        let a = residual_start + la;
        for lb in 0..mult.len() {
            let b = residual_start + lb;
            let value = if la == lb {
                local_hessian[1 + la][1 + la] * mult[la] * mult[la] * chart[a].0 * chart[a].0
                    + local_gradient[1 + la] * mult[la] * chart[a].1
            } else {
                local_hessian[1 + la][1 + lb] * mult[la] * mult[lb] * chart[a].0 * chart[b].0
            };
            hessian[p + a][p + b] += value;
        }
    }
}

/// A subject's scored rows, whose predictions are replaced draw by draw.
#[derive(Debug, Clone)]
pub struct ResidualTerm {
    rows: Vec<Prediction>,
}

impl ResidualTerm {
    /// Whether the observation term of `model` depends on the random effects and the structural
    /// parameters through each record's prediction alone. A likelihood that reads the state, a
    /// clock or a hidden chain, process noise, a residual scale with its own random effect, and a
    /// residual parameter the structural model reads each have another path.
    fn reads_predictions_alone(model: &ExecutableModelPlan) -> bool {
        model.residual_effect_bindings.is_empty()
            && model.iov_lumped.is_empty()
            && model.clocks.is_empty()
            && !sde_kalman::applies(model)
            && !hidden_markov::has_units(model)
            && SecondOrderJoint::for_passes(model)
                .is_ok_and(|joint| std::ptr::eq(joint.structural_model(), model))
    }

    /// The rows of `subject` under `model`, the plan bound to it, or none where the observation
    /// term needs more than the predictions, or where they cannot be computed at `eta`.
    pub fn of_bound_plan(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
    ) -> Option<Self> {
        if !Self::reads_predictions_alone(model) {
            return None;
        }
        let rows = simulate_subject_predictions(model, subject, eta, solver).ok()?;
        (!rows.iter().any(reads_state)).then_some(Self { rows })
    }

    /// Every record's prediction at `eta`, as [`Self::evaluate`] reads them.
    pub fn predictions_at(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
    ) -> Result<Vec<f64>> {
        let rows = simulate_subject_predictions(model, subject, eta, solver)?;
        Ok(rows.iter().map(|row| row.prediction).collect())
    }

    /// The observation term at `predictions` with its gradient and Hessian over the residual
    /// chart coordinates, at `model`'s residual parameters.
    #[allow(clippy::type_complexity)]
    pub fn evaluate(
        &mut self,
        model: &ExecutableModelPlan,
        predictions: &[f64],
    ) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        if predictions.len() != self.rows.len() {
            return Err(MantraError::Validation(format!(
                "residual term: {} predictions for {} records",
                predictions.len(),
                self.rows.len()
            )));
        }
        let r = model.residual_parameter_count();
        let chart = model.residual_chart_derivatives();
        let (mut value, mut gradient, mut hessian) = (0.0, vec![0.0; r], vec![vec![0.0; r]; r]);
        for (row, prediction) in self.rows.iter_mut().zip(predictions) {
            row.prediction = *prediction;
            let Some((nll, local_gradient, local_hessian, _)) =
                record_nll_joint_derivatives(row, model.endpoint_residual(row.endpoint))?
            else {
                continue;
            };
            value += nll;
            let range = model.endpoints[row.endpoint].residual_range.clone();
            let mult = vec![1.0; range.len()];
            for (la, &m) in mult.iter().enumerate() {
                let a = range.start + la;
                gradient[a] += local_gradient[1 + la] * m * chart[a].0;
            }
            add_residual_curvature(
                &mut hessian,
                0,
                range.start,
                &local_gradient,
                &local_hessian,
                &mult,
                &chart,
            );
        }
        Ok((value, gradient, hessian))
    }
}
