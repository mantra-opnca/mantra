//! The curve of least summed squared distance: a trust region in the plan's chart coordinates.
//!
//! At a held curve each record's foot is found again, so by the envelope identity the gradient of
//! `d^2` is `-2 (y - f(u*)) / S^2` times that of the curve at the foot, whichever way the foot
//! moves. The curvature model is Gauss-Newton of the distance itself: with the foot eliminated, a
//! change of the curve moves the distance by its component along the normal.

use mantra_data::SegmentedPopulation;
use mantra_engine::geometric::{is_knot, refuse_unresolved, Curve};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};

use crate::report::{MinimumDistanceEstimate, MinimumDistanceResult};
use crate::request::MinimumDistanceFit;
use crate::residuals::Resolved;

/// The loss's name. It is no likelihood and no marginal objective.
pub const MINIMUM_DISTANCE_OBJECTIVE: &str = "MinimumDistanceLoss";

pub const NOT_A_LIKELIHOOD: &str =
    "a sum of squared distances has no normalization: it is not compared by likelihood ratio, AIC \
     or BIC, gives no standard error or posterior, and is not an objective of `mantra fit`";

struct Terms {
    loss: f64,
    gradient: Vec<f64>,
    curvature: Vec<Vec<f64>>,
}

/// The loss over a population whose subjects carry the curve's knots.
pub(crate) struct MinimumDistance<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub population: &'a SegmentedPopulation,
    pub geometry: &'a Resolved,
    pub policy: &'a RuntimePolicy,
    /// The plan's fixed coordinates that move.
    pub free: Vec<usize>,
    /// Every fixed coordinate at the package's values.
    pub base: Vec<f64>,
}

impl MinimumDistance<'_> {
    pub(crate) fn plan_at(&self, z: &[f64]) -> Result<ExecutableModelPlan> {
        let mut coordinates = self.base.clone();
        for (&at, value) in self.free.iter().zip(z) {
            coordinates[at] = *value;
        }
        self.plan.with_fixed_log_coordinates(&coordinates)
    }

    fn subject(&self, plan: &ExecutableModelPlan, k: usize) -> Result<Terms> {
        let subject = &self.population.subjects[k];
        let n = self.free.len();
        let mut terms = Terms {
            loss: 0.0,
            gradient: vec![0.0; n],
            curvature: vec![vec![0.0; n]; n],
        };
        if !self.geometry.has_knots(subject) {
            return Ok(terms);
        }
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
        let plan = bound.as_ref().unwrap_or(plan);
        let zero = vec![0.0; plan.eta_ids.len()];
        let rows = mantra_engine::kernel_program::simulate_subject_with_sensitivities(
            plan,
            subject,
            &zero,
            self.policy.generic_ode_solver,
        )?;
        let of_endpoint = |row: &&mantra_engine::PredictionSensitivity| {
            row.prediction.endpoint == self.geometry.endpoint
        };
        let knots: Vec<_> = rows
            .iter()
            .filter(of_endpoint)
            .filter(|row| is_knot(row.prediction.source_row))
            .collect();
        let curve = Curve::new(
            self.geometry.start,
            self.geometry.end,
            knots.iter().map(|row| row.prediction.prediction).collect(),
        )?;
        refuse_unresolved(&curve, self.geometry.scales, 1.0)?;
        let (time, response) = (self.geometry.scales.time, self.geometry.scales.response);
        for row in rows.iter().filter(of_endpoint) {
            let Some(y) = row.prediction.observation else {
                continue;
            };
            if row.prediction.record_state != mantra_engine::PredictionRecordState::Observed {
                continue;
            }
            let projection = curve.project(self.geometry.scales, row.prediction.time, y);
            projection.require_distance(row.prediction.time, y)?;
            if projection.is_tie() {
                return Err(MantraError::Numerical(format!(
                    "source row {} is equally near {} points of the curve, where its squared \
                     distance has no gradient",
                    row.prediction.source_row,
                    projection.feet.len()
                )));
            }
            let foot = projection.foot();
            terms.loss += foot.squared_distance;
            let mut at_foot = vec![0.0; n];
            for (knot, weight) in curve.weights_at(foot.time) {
                for (out, &c) in at_foot.iter_mut().zip(&self.free) {
                    *out += weight * knots[knot].fixed_log_derivatives[c];
                }
            }
            let slope = curve.at(foot.time).1 * time / response;
            let normal = if foot.at_end {
                1.0
            } else {
                1.0 / (1.0 + slope * slope)
            };
            for i in 0..n {
                terms.gradient[i] -= 2.0 * (y - foot.ordinate) / (response * response) * at_foot[i];
                for j in 0..n {
                    terms.curvature[i][j] +=
                        2.0 * normal * at_foot[i] * at_foot[j] / (response * response);
                }
            }
        }
        Ok(terms)
    }

    fn at(&self, z: &[f64]) -> Result<Terms> {
        let plan = self.plan_at(z)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let subjects = mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::try_map(Axis::Subject, &indices, |&k| {
                self.subject(&plan, k).map_err(|error| {
                    MantraError::Numerical(format!(
                        "subject {}: {error}",
                        self.population.subjects[k].subject.0
                    ))
                })
            })
        })??;
        let (order, n) = (self.policy.execution.reduction(), z.len());
        let mut loss = Accumulator::scalar(order);
        let mut gradient = Accumulator::vector(order, n);
        let mut curvature = Accumulator::matrix(order, n, n);
        for subject in &subjects {
            loss.add(&subject.loss);
            gradient.add_slice(&subject.gradient);
            curvature.add_rows(&subject.curvature);
        }
        Ok(Terms {
            loss: loss.finish(),
            gradient: gradient.finish(),
            curvature: curvature.finish(),
        })
    }
}

impl ManifoldObjective for MinimumDistance<'_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.at(natural) {
            Ok(at) => ObjectiveEvaluation {
                value: Some(at.loss),
                feasible: true,
                gradient: at.gradient,
                hessian: Some(at.curvature.clone()),
                metric: Some(at.curvature),
                note: None,
            },
            Err(error) => ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(error.to_string()),
            },
        })
    }
}

/// Fits `request`'s parameters, and the plan at the point the search ended on.
pub(crate) fn minimize(
    mut objective: MinimumDistance<'_>,
    request: &MinimumDistanceFit,
) -> Result<(MinimumDistanceResult, ExecutableModelPlan)> {
    let start: Vec<f64> = objective.free.iter().map(|&c| objective.base[c]).collect();
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let config = RtrCoreConfig {
        max_iterations: request.max_iterations,
        gradient_tolerance: request.gradient_tolerance,
        ..RtrCoreConfig::default()
    };
    let start_loss = objective.at(&start).map(|at| at.loss).ok();
    let result = minimize_on_manifold(
        &manifold,
        &mut objective,
        &ProductPoint::from_coordinates(&manifold, &start)?,
        &config,
    )?;
    let fitted = objective.plan_at(&result.natural)?;
    let estimates = request
        .estimate
        .iter()
        .map(|id| {
            Ok(MinimumDistanceEstimate {
                parameter: id.clone(),
                start: value_of(objective.plan, id)?,
                estimate: value_of(&fitted, id)?,
            })
        })
        .collect::<Result<_>>()?;
    Ok((
        MinimumDistanceResult {
            objective: MINIMUM_DISTANCE_OBJECTIVE.into(),
            optimizer: "rtr".into(),
            converged: result.converged,
            reason: result.reason,
            detail: result.detail,
            start_loss,
            loss: Some(result.value).filter(|value| value.is_finite()),
            estimates,
            uncertainty: "not given: the loss has no observation law to read one from; resample \
                          the subjects, or fit the `geometric_distance` likelihood"
                .into(),
            iterations: result.iterations,
        },
        fitted,
    ))
}

fn value_of(plan: &ExecutableModelPlan, id: &SemanticId) -> Result<f64> {
    plan.fixed_parameter_values()
        .into_iter()
        .find(|(name, _)| *name == id.0)
        .map(|(_, value)| value)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "minimum_distance_fit: {} is not a structural parameter the curves read",
                id.0
            ))
        })
}
