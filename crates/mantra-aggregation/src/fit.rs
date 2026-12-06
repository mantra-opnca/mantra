//! The fit of `AggregateMomentGaussianNestedQuadrature`: a trust-region minimization of the
//! objective with every rule over shared and individual effects re-centred at each point.
//!
//! The gradient holds each rule at the centre and scale found at the point. An integral does not
//! depend on where its rule is centred, so that is the integral's gradient up to the derivative
//! of the rule's own error, which the fit measures at its estimate and reports
//! (`gradient_consistency`). The Hessian model is the gradient's central difference.
//!
//! A method with no exact gradient (the Taylor baselines and the control variate, whose exact
//! gradients would need the model's third derivatives) has its gradient differenced from the
//! value, and the report says so.

use crate::objective::{Centres, Evaluation, Problem};
use crate::report::{CoordinateEstimate, FitReport, GradientKind, FIT_REPORT_SCHEMA};
use crate::OBJECTIVE_NAME;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::Result;

const EXACT_STEP: f64 = 1e-5;
const DIFFERENCED_STEP: f64 = 1e-4;

fn differenced(problem: &Problem<'_>, phi: &[f64], step: f64) -> Result<Vec<f64>> {
    (0..phi.len())
        .map(|d| {
            let mut up = phi.to_vec();
            up[d] += step;
            let mut down = phi.to_vec();
            down[d] -= step;
            Ok((problem.refresh(&up)?.0.value - problem.refresh(&down)?.0.value) / (2.0 * step))
        })
        .collect()
}

/// The gradient at `phi`: the method's own with each rule held where it was centred, or
/// central differences of the value.
pub fn gradient(problem: &Problem<'_>, phi: &[f64]) -> Result<Vec<f64>> {
    if problem.has_exact_gradient() {
        return Ok(problem.refresh(phi)?.0.gradient);
    }
    differenced(problem, phi, DIFFERENCED_STEP)
}

/// The Hessian at `phi`: central differences of [`gradient`], made symmetric.
pub fn hessian(problem: &Problem<'_>, phi: &[f64]) -> Result<Vec<Vec<f64>>> {
    let dimension = phi.len();
    let step = if problem.has_exact_gradient() {
        EXACT_STEP
    } else {
        10.0 * DIFFERENCED_STEP
    };
    let mut matrix = vec![vec![0.0; dimension]; dimension];
    for d in 0..dimension {
        let mut up = phi.to_vec();
        up[d] += step;
        let mut down = phi.to_vec();
        down[d] -= step;
        let (g_up, g_down) = (gradient(problem, &up)?, gradient(problem, &down)?);
        for row in 0..dimension {
            matrix[row][d] = (g_up[row] - g_down[row]) / (2.0 * step);
        }
    }
    for a in 0..dimension {
        for b in 0..a {
            let mean = 0.5 * (matrix[a][b] + matrix[b][a]);
            matrix[a][b] = mean;
            matrix[b][a] = mean;
        }
    }
    Ok(matrix)
}

struct Adaptive<'a, 'b> {
    problem: &'a Problem<'b>,
}

impl ManifoldObjective for Adaptive<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        let attempt = self.problem.refresh(natural).and_then(|(evaluation, _)| {
            let gradient = if self.problem.has_exact_gradient() {
                evaluation.gradient
            } else {
                differenced(self.problem, natural, DIFFERENCED_STEP)?
            };
            Ok((evaluation.value, gradient))
        });
        Ok(match attempt {
            Ok((value, gradient)) => ObjectiveEvaluation {
                value: Some(value),
                feasible: true,
                gradient,
                hessian: None,
                metric: None,
                note: None,
            },
            // A trial the objective cannot be evaluated at is refused, with its reason.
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

    fn chart_hessian(
        &mut self,
        _manifold: &ProductManifold,
        point: &ProductPoint,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        Ok(Some(hessian(self.problem, &point.coordinates()?)?))
    }
}

/// What a fit ends with: the report, the estimate and the rules it was last evaluated at.
pub struct Fit {
    pub report: FitReport,
    pub phi: Vec<f64>,
    pub centres: Centres,
    pub evaluation: Evaluation,
}

/// Fits from `start`.
pub fn fit(problem: &Problem<'_>, start: &[f64]) -> Result<Fit> {
    let settings = &problem.request.fit;
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let config = RtrCoreConfig {
        max_iterations: settings.max_iterations,
        gradient_tolerance: settings.gradient_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let start_value = problem.refresh(start)?.0.value;
    let mut objective = Adaptive { problem };
    let point = ProductPoint::from_coordinates(&manifold, start)?;
    let result = minimize_on_manifold(&manifold, &mut objective, &point, &config)?;
    let phi = result.natural.clone();
    let (evaluation, centres) = problem.refresh(&phi)?;
    let has_rules = centres.roots.iter().any(|root| !root.is_empty());
    // What holding the rules costs the gradient, at the estimate.
    let gradient_consistency = if has_rules && problem.has_exact_gradient() {
        let by_differences = differenced(problem, &phi, EXACT_STEP)?;
        Some(
            by_differences
                .iter()
                .zip(&evaluation.gradient)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max),
        )
    } else {
        None
    };
    let final_gradient = gradient(problem, &phi)?;
    let observed = hessian(problem, &phi)?;
    let (covariance, covariance_note) = match mantra_model::cholesky(&observed) {
        Ok(factor) => {
            let dimension = factor.len();
            let mut inverse_factor = vec![vec![0.0; dimension]; dimension];
            for column in 0..dimension {
                for row in column..dimension {
                    let mut value = if row == column { 1.0 } else { 0.0 };
                    for k in column..row {
                        value -= factor[row][k] * inverse_factor[k][column];
                    }
                    inverse_factor[row][column] = value / factor[row][row];
                }
            }
            let covariance: Vec<Vec<f64>> = (0..dimension)
                .map(|a| {
                    (0..dimension)
                        .map(|b| {
                            (0..dimension)
                                .map(|k| inverse_factor[k][a] * inverse_factor[k][b])
                                .sum()
                        })
                        .collect()
                })
                .collect();
            (Some(covariance), None)
        }
        Err(error) => (
            None,
            Some(format!(
                "the observed Hessian at the estimate is not positive definite ({error}); no \
                 covariance is reported"
            )),
        ),
    };
    // Half the gradient's squared length in the inverse Hessian: what a Newton step would
    // still gain, in the objective's own units and whatever the coordinates' units.
    let newton_decrement = covariance.as_ref().map(|covariance| {
        let mut total = 0.0;
        for a in 0..phi.len() {
            for b in 0..phi.len() {
                total += final_gradient[a] * covariance[a][b] * final_gradient[b];
            }
        }
        0.5 * total
    });
    let converged = result.converged
        || newton_decrement.is_some_and(|decrement| decrement <= settings.decrement_tolerance);
    let coordinates = problem
        .layout
        .names
        .iter()
        .enumerate()
        .map(|(index, name)| CoordinateEstimate {
            name: name.clone(),
            start: start[index],
            estimate: phi[index],
            gradient: final_gradient[index],
            standard_error: covariance
                .as_ref()
                .map(|covariance| mantra_types::math::powf(covariance[index][index], 0.5)),
        })
        .collect();
    let point = problem.layout.at(problem.plan, &phi)?;
    let report = FitReport {
        schema_version: FIT_REPORT_SCHEMA.into(),
        objective: OBJECTIVE_NAME.into(),
        method: problem.request.method.name().into(),
        gradient: if problem.has_exact_gradient() {
            GradientKind::Exact
        } else {
            GradientKind::CentralDifferences
        },
        converged,
        stop: format!("{:?}", result.reason),
        iterations: result.iterations.len(),
        evaluations: result.evaluations,
        gradient_norm: result.gradient_norm,
        newton_decrement,
        gradient_consistency,
        start_value,
        value: evaluation.value,
        coordinates,
        estimates: crate::report::natural_estimates(problem, &point),
        covariance,
        covariance_kind: "inverse observed Hessian of the objective, in the objective's own \
                          coordinates"
            .into(),
        covariance_note,
        arms: problem.data.arms.len(),
        individuals: problem.data.individuals.len(),
        particles_per_evaluation: evaluation.particles,
    };
    Ok(Fit {
        report,
        phi,
        centres,
        evaluation,
    })
}
