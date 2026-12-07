//! The fit of `AggregateMomentGaussianNestedQuadrature`: a trust-region minimization of the
//! objective with every rule over shared and individual effects re-centred at each point.
//!
//! The gradient holds each rule at the centre and scale found at the point. An integral does not
//! depend on where its rule is centred, so that is the integral's gradient up to the derivative
//! of the rule's own error, which the fit measures at its estimate and reports
//! (`gradient_consistency`). The Hessian model is the gradient's central difference at the
//! start, updated by symmetric rank-one steps from the accepted points; the reported covariance is the inverse of
//! the central difference at the estimate.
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
use mantra_types::{MantraError, Result};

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

/// The Hessian at `phi` over the coordinates `free`: central differences of [`gradient`], made
/// symmetric.
pub fn hessian(problem: &Problem<'_>, phi: &[f64], free: &[usize]) -> Result<Vec<Vec<f64>>> {
    let dimension = free.len();
    let step = if problem.has_exact_gradient() {
        EXACT_STEP
    } else {
        10.0 * DIFFERENCED_STEP
    };
    let mut matrix = vec![vec![0.0; dimension]; dimension];
    for d in 0..dimension {
        let mut up = phi.to_vec();
        up[free[d]] += step;
        let mut down = phi.to_vec();
        down[free[d]] -= step;
        let (g_up, g_down) = (gradient(problem, &up)?, gradient(problem, &down)?);
        for row in 0..dimension {
            matrix[row][d] = (g_up[free[row]] - g_down[free[row]]) / (2.0 * step);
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

/// Rank-one updates a differenced Hessian model takes before it is differenced again: the
/// updates alone took over two hundred iterations where a differenced model takes about ten.
const REDIFFERENCE_AFTER: usize = 4;

type Model = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);

struct Adaptive<'a, 'b> {
    problem: &'a Problem<'b>,
    /// Every coordinate, the held ones at their values.
    base: Vec<f64>,
    free: &'a [usize],
    /// The gradients of the points evaluated since the last accepted one.
    evaluated: Vec<(Vec<f64>, Vec<f64>)>,
    /// The Hessian model, and the point and gradient it was last updated at.
    model: Option<Model>,
    /// Rank-one updates since the model was last differenced.
    updates: usize,
}

impl Adaptive<'_, '_> {
    fn expand(&self, free: &[f64]) -> Vec<f64> {
        let mut phi = self.base.clone();
        for (index, value) in self.free.iter().zip(free) {
            phi[*index] = *value;
        }
        phi
    }
}

impl ManifoldObjective for Adaptive<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        let phi = self.expand(natural);
        let attempt = self.problem.refresh(&phi).and_then(|(evaluation, _)| {
            let gradient = if self.problem.has_exact_gradient() {
                evaluation.gradient
            } else {
                differenced(self.problem, &phi, DIFFERENCED_STEP)?
            };
            Ok((
                evaluation.value,
                self.free
                    .iter()
                    .map(|index| gradient[*index])
                    .collect::<Vec<f64>>(),
            ))
        });
        if let Ok((_, gradient)) = &attempt {
            self.evaluated.push((natural.to_vec(), gradient.clone()));
        }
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

    /// The gradient's central difference at the first point and after every
    /// `REDIFFERENCE_AFTER` accepted points, with symmetric rank-one updates from the accepted
    /// points' gradients between: a differenced Hessian costs two gradients a coordinate, and
    /// a gradient here is every integral of the objective.
    fn chart_hessian(
        &mut self,
        _manifold: &ProductManifold,
        point: &ProductPoint,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        let z = point.coordinates()?;
        let found = self
            .evaluated
            .iter()
            .find(|(at, _)| at == &z)
            .map(|(_, gradient)| gradient.clone());
        self.evaluated.clear();
        let redifference = self.updates >= REDIFFERENCE_AFTER && found.is_some();
        let Some((mut model, last_z, last_gradient)) = self.model.take().filter(|_| !redifference)
        else {
            self.updates = 0;
            let model = hessian(self.problem, &self.expand(&z), self.free)?;
            let gradient = match found {
                Some(gradient) => gradient,
                None => {
                    let all = gradient(self.problem, &self.expand(&z))?;
                    self.free.iter().map(|index| all[*index]).collect()
                }
            };
            self.model = Some((model.clone(), z, gradient));
            return Ok(Some(model));
        };
        let Some(gradient) = found else {
            self.model = Some((model.clone(), last_z, last_gradient));
            return Ok(Some(model));
        };
        self.updates += 1;
        let n = z.len();
        let step: Vec<f64> = (0..n).map(|a| z[a] - last_z[a]).collect();
        let change: Vec<f64> = (0..n).map(|a| gradient[a] - last_gradient[a]).collect();
        // Symmetric rank one: it follows an indefinite Hessian, which the objective has away
        // from its optimum, where BFGS would have to skip the pair.
        let rest: Vec<f64> = (0..n)
            .map(|a| change[a] - (0..n).map(|b| model[a][b] * step[b]).sum::<f64>())
            .collect();
        let along: f64 = rest.iter().zip(&step).map(|(r, s)| r * s).sum();
        let lengths = step.iter().map(|s| s * s).sum::<f64>().sqrt()
            * rest.iter().map(|r| r * r).sum::<f64>().sqrt();
        if along.abs() > 1e-8 * lengths {
            for a in 0..n {
                for b in 0..n {
                    model[a][b] += rest[a] * rest[b] / along;
                }
            }
        }
        self.model = Some((model.clone(), z, gradient));
        Ok(Some(model))
    }
}

/// Trust-region iterations between two readings of the Newton decrement.
const ROUND: usize = 6;

/// The inverse of a positive definite matrix, or why there is none.
fn inverse_of(observed: &[Vec<f64>]) -> (Option<Vec<Vec<f64>>>, Option<String>) {
    match mantra_model::cholesky(observed) {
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
            let covariance = (0..dimension)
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
    if let Some(unknown) = settings
        .held
        .iter()
        .find(|name| !problem.layout.names.contains(name))
    {
        return Err(MantraError::Validation(format!(
            "fit.held names '{unknown}', which is not a coordinate of this fit ({})",
            problem.layout.names.join(", ")
        )));
    }
    let free: Vec<usize> = (0..start.len())
        .filter(|index| !settings.held.contains(&problem.layout.names[*index]))
        .collect();
    if free.is_empty() {
        return Err(MantraError::Validation(
            "fit.held holds every coordinate; that is `mantra aggregate evaluate`".into(),
        ));
    }
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: free.len(),
    }]);
    let start_value = problem.refresh(start)?.0.value;
    let mut objective = Adaptive {
        problem,
        base: start.to_vec(),
        free: &free,
        evaluated: Vec::new(),
        model: None,
        updates: 0,
    };
    // The trust region runs in rounds, and between rounds the Newton decrement is read from
    // the gradient's central difference: a fit creeping along a direction the data do not
    // inform (a variance collapsing to zero) never meets a gradient test in the chart's units,
    // and is stopped where a Newton step would gain less than the declared tolerance.
    let mut free_point: Vec<f64> = free.iter().map(|index| start[*index]).collect();
    let (mut iterations, mut evaluations) = (0, 0);
    let (mut rtr_converged, mut stop, mut gradient_norm);
    let (phi, final_gradient, covariance, covariance_note, newton_decrement) = loop {
        let config = RtrCoreConfig {
            max_iterations: ROUND.min(settings.max_iterations - iterations),
            gradient_tolerance: settings.gradient_tolerance,
            metric_frame: MetricFrame::Chart,
            ..RtrCoreConfig::default()
        };
        let point = ProductPoint::from_coordinates(&manifold, &free_point)?;
        let result = minimize_on_manifold(&manifold, &mut objective, &point, &config)?;
        iterations += result.iterations.len();
        evaluations += result.evaluations;
        rtr_converged = result.converged;
        stop = format!("{:?}", result.reason);
        gradient_norm = result.gradient_norm;
        free_point.clone_from(&result.natural);
        let phi = objective.expand(&result.natural);
        let final_gradient = gradient(problem, &phi)?;
        let observed = hessian(problem, &phi, &free)?;
        let (covariance, covariance_note) = inverse_of(&observed);
        // Half the gradient's squared length in the inverse Hessian: what a Newton step would
        // still gain, in the objective's own units and whatever the coordinates' units.
        let newton_decrement = covariance.as_ref().map(|covariance| {
            let mut total = 0.0;
            for a in 0..free.len() {
                for b in 0..free.len() {
                    total += final_gradient[free[a]] * covariance[a][b] * final_gradient[free[b]];
                }
            }
            0.5 * total
        });
        let met = newton_decrement.is_some_and(|d| d <= settings.decrement_tolerance);
        if met && !rtr_converged {
            stop = "NewtonDecrement".into();
        }
        let ended = !stop.starts_with("MaxIterations") || iterations >= settings.max_iterations;
        if met || rtr_converged || ended {
            break (
                phi,
                final_gradient,
                covariance,
                covariance_note,
                newton_decrement,
            );
        }
        objective.model = Some((
            observed,
            result.natural.clone(),
            free.iter().map(|index| final_gradient[*index]).collect(),
        ));
        objective.updates = 0;
        objective.evaluated.clear();
    };
    let (evaluation, centres) = problem.refresh(&phi)?;
    let has_rules = centres.roots.iter().any(|root| !root.is_empty());
    // What holding the rules costs the gradient, at the estimate.
    let gradient_consistency = if has_rules && problem.has_exact_gradient() {
        let by_differences = differenced(problem, &phi, EXACT_STEP)?;
        Some(
            by_differences
                .iter()
                .zip(&evaluation.gradient)
                .enumerate()
                .filter(|(index, _)| free.contains(index))
                .map(|(_, (a, b))| (a - b).abs())
                .fold(0.0, f64::max),
        )
    } else {
        None
    };
    let converged = rtr_converged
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
            standard_error: covariance.as_ref().and_then(|covariance| {
                free.iter()
                    .position(|own| *own == index)
                    .map(|own| mantra_types::math::powf(covariance[own][own], 0.5))
            }),
            held: !free.contains(&index),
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
        stop,
        iterations,
        evaluations,
        gradient_norm,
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
