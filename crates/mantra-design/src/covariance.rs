//! Implicit-function (delta) covariance of the selected decision (issue #66).
//!
//! The uncertainty of the *optimizer* has two honest statements. For every decision kind, the
//! empirical spread of the per-world optima (`reoptimize.rs`). For an **isolated interior
//! continuous optimum** only, a local one: with `g(z, theta) = grad_z cost`, the optimum solves
//! `g(z*, theta) = 0`, so `dz*/dtheta = -H^-1 dg/dtheta` with `H = d g / d z` and, for parameters
//! with covariance `Sigma_theta`, `Sigma_z = J Sigma_theta J^T`.
//!
//! Everything here is the optimizer's own arithmetic: `g` is the natural-coordinate combined-cost
//! gradient of `DesignObjective` (the stage-3 forward-mode decision gradient), `H` its central
//! difference in `z`, and `dg/dtheta` its central difference under a perturbed fixed-effect
//! coordinate. The formula is valid only where a local expansion is: the covariance is *refused*,
//! with the reasons, for a tablet grid or any discrete decision, a lexicographic or Pareto search,
//! fitted cutpoints, a bound or constraint that is active at the optimum, tied optima among the
//! starts, a decision Hessian that is not positive definite (or is ill-conditioned), an optimum
//! where some criterion is not differentiable, or draws that failed. A failed draw stays a reason,
//! never a dropped row.

use crate::evaluate::{Context, World};
use crate::report::{Assignment, DecisionCovariance, DeltaCovariance};
use crate::request::{Combination, ParameterTreatment, Strategy};
use nalgebra::{DMatrix, DVector};

/// Central-difference step in each fixed-effect coordinate (a coordinate is the log of a positive
/// parameter, so this is a relative step of 0.1%): truncation `O(h^2)` against the quadrature noise
/// of the gradient divided by `h`.
const PARAMETER_STEP: f64 = 1e-3;
/// A decision Hessian more ill-conditioned than this is not "nonsingular" for a covariance.
const MAXIMUM_CONDITION: f64 = 1e10;

fn refused(reasons: Vec<String>) -> DecisionCovariance {
    DecisionCovariance {
        status: "refused".into(),
        reasons,
        result: None,
        note: "No covariance is reported: a delta/implicit covariance is valid only for an \
isolated interior continuous optimum with a positive-definite decision Hessian, a stable active \
set and parameter draws that all evaluated. The empirical distribution of `reoptimize_per_world` \
is the uncertainty of the optimizer there."
            .into(),
    }
}

impl Context<'_> {
    /// The delta covariance of the fitted-point optimum, or the reasons it is refused.
    pub(crate) fn decision_covariance(&self) -> DecisionCovariance {
        match self.try_decision_covariance() {
            Ok(result) => DecisionCovariance {
                status: "computed".into(),
                reasons: Vec::new(),
                result: Some(result),
                note: "Sigma_z = J Sigma_theta J^T with J = -H^-1 dg/dtheta at the fitted-point \
optimum (not at the aggregated selection). Sigma_theta is the covariance of the draws' fixed-effect \
coordinates about their weighted mean; omega and residual scales are held at the fitted point, so \
the covariance is that of the decision's dependence on the fixed effects. A local linearisation: \
it is not a statement about a tablet grid, a moving active bound or tied optima."
                    .into(),
            },
            Err(reasons) => refused(reasons),
        }
    }

    fn try_decision_covariance(&self) -> std::result::Result<DeltaCovariance, Vec<String>> {
        // Structural preconditions, all reported together.
        let mut reasons = Vec::new();
        let spec = match &self.request.strategy {
            Strategy::Optimize(spec) => Some(spec.clone()),
            other => {
                reasons.push(format!(
                    "the strategy is `{}`, not `optimize`: a delta covariance is defined for a \
continuous optimum, not for a search over a finite set or a scan",
                    match other {
                        Strategy::Enumerate { .. } => "enumerate",
                        Strategy::OrderedBandDp(_) => "ordered_band_dp",
                        Strategy::Scan(_) => "scan",
                        Strategy::ParetoOptimize(_) => "pareto_optimize",
                        Strategy::Optimize(_) => unreachable!(),
                    }
                ));
                None
            }
        };
        if matches!(
            self.request.combination,
            Combination::Lexicographic | Combination::Pareto
        ) {
            reasons.push(
                "a lexicographic or Pareto combination has no single smooth cost whose \
stationarity defines the optimum"
                    .into(),
            );
        }
        if !matches!(
            self.request.parameter_treatment,
            ParameterTreatment::ExpectedOverParameterDraws | ParameterTreatment::WorstCaseOverDraws
        ) {
            reasons.push(
                "parameter covariance comes from parameter draws: use an expected or worst-case \
treatment and supply a parameter-uncertainty report"
                    .into(),
            );
        }
        if self
            .binding
            .decisions
            .iter()
            .any(|d| d.continuous.is_none())
        {
            reasons.push(
                "a discrete decision (a tablet grid) has no derivative: its uncertainty is the \
selection frequency of `reoptimize_per_world`"
                    .into(),
            );
        }
        if spec.as_ref().is_some_and(|s| s.fit_cutpoints.is_some()) {
            reasons.push(
                "fitted band assignments are discrete: their uncertainty is the selection \
frequency of `reoptimize_per_world`"
                    .into(),
            );
        }
        // Parameter draws: every one must have evaluated, and share the fitted parameter layout.
        let fitted_coordinates = self.plan.fixed_coordinates();
        let mut draws: Vec<(f64, Vec<f64>)> = Vec::new();
        for world in &self.worlds {
            match &world.plan {
                Ok(plan) => {
                    let coordinates = plan.fixed_coordinates();
                    if coordinates.len() != fitted_coordinates.len() {
                        reasons.push(format!(
                            "{} has {} fixed-effect coordinates, the fitted point {}",
                            world.id,
                            coordinates.len(),
                            fitted_coordinates.len()
                        ));
                    } else {
                        draws.push((world.weight, coordinates));
                    }
                }
                Err(message) => reasons.push(format!(
                    "{} failed ({message}): a failed draw stays in the denominator, so no \
covariance is estimated from the rest",
                    world.id
                )),
            }
        }
        if draws.len() < 2 && reasons.is_empty() {
            reasons.push("a covariance needs at least two parameter draws".into());
        }
        let Some(spec) = spec else {
            return Err(reasons);
        };
        if !reasons.is_empty() {
            return Err(reasons);
        }
        let mut spec = spec;
        spec.verify_scan = None;

        // The fitted-point optimum.
        let fitted = self.in_world(World {
            id: "fitted_point".into(),
            weight: 1.0,
            plan: Ok(self.plan.clone()),
        });
        let (candidates, selection, optimization) = fitted
            .optimize(&spec)
            .map_err(|error| vec![format!("the fitted-point optimization failed: {error}")])?;
        let Some(selected) = selection.selected else {
            return Err(vec![
                "the fitted-point optimization selected no feasible decision".into(),
            ]);
        };
        let optimum: Assignment = candidates[selected].assignment.clone();
        let cost = candidates[selected].cost.unwrap_or(f64::NAN);
        let best = optimization
            .best_start
            .and_then(|index| optimization.starts.get(index))
            .ok_or_else(|| vec!["the optimizer reported no best start".to_string()])?;
        let mut stable = Vec::new();
        if !best.converged {
            stable.push(format!(
                "the best start did not converge ({:?}): the optimum is not located",
                best.reason
            ));
        }
        if !best.active_bounds.is_empty() {
            stable.push(format!(
                "{} decision bound(s) are active at the optimum: the active set changes the \
derivative (a constrained optimum's sensitivity is a KKT problem, not this formula)",
                best.active_bounds.len()
            ));
        }
        if !best.active_constraints.is_empty() || best.constraint_limited {
            stable.push(format!(
                "constraint(s) {:?} are active at the optimum",
                best.active_constraints
            ));
        }
        // Tied optima: another converged start at (nearly) the same cost but elsewhere.
        for other in &optimization.starts {
            if other.index == best.index || !other.converged {
                continue;
            }
            let (Some(a), Some(b)) = (best.cost, other.cost) else {
                continue;
            };
            let same_cost = (a - b).abs() <= 1e-8 * (1.0 + a.abs());
            let apart = best.final_point.iter().any(|(decision, values)| {
                other.final_point.get(decision).is_some_and(|others| {
                    values
                        .iter()
                        .zip(others)
                        .any(|(x, y)| (x - y).abs() > 1e-6 * (1.0 + x.abs()))
                })
            });
            if same_cost && apart {
                stable.push(format!(
                    "start {} reaches the same cost at a different point: tied optima",
                    other.index
                ));
            }
        }
        if !stable.is_empty() {
            return Err(stable);
        }

        // Derivatives at the optimum: gradient and Hessian in the fitted world.
        let at_optimum = fitted
            .cost_derivatives(&spec, &optimum, true)
            .map_err(|error| vec![format!("cost derivatives at the optimum: {error}")])?;
        let Some(gradient) = at_optimum.gradient.clone() else {
            return Err(vec![
                "some criterion is not differentiable at the optimum, so the gradient (and the \
implicit function) is not defined there"
                    .into(),
            ]);
        };
        let Some(hessian) = at_optimum.hessian.clone() else {
            return Err(vec![
                "the decision Hessian could not be formed (a bound within one step, or a \
gradient that is not differentiable nearby)"
                    .into(),
            ]);
        };
        let free = at_optimum.free.clone();
        let n = free.len();
        let h = DMatrix::from_fn(n, n, |i, j| hessian[i][j]);
        let eigenvalues = mantra_engine::dense::eigenvalues(&h).map_err(|e| vec![e.to_string()])?;
        let (lowest, highest) = eigenvalues
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(*x), hi.max(*x))
            });
        if lowest.is_nan() || lowest <= 0.0 {
            return Err(vec![format!(
                "the decision Hessian is not positive definite (smallest eigenvalue {lowest:.3e}): \
the stationary point is not an isolated strict minimum"
            )]);
        }
        let condition = highest / lowest;
        if condition > MAXIMUM_CONDITION {
            return Err(vec![format!(
                "the decision Hessian is numerically singular (condition {condition:.3e} > \
{MAXIMUM_CONDITION:.0e}): the optimum is not isolated at working precision"
            )]);
        }
        let cholesky = mantra_engine::dense::Factor::of(&h)
            .ok_or_else(|| vec!["the decision Hessian is not positive definite".to_string()])?;

        // dg/dtheta by central differences of the natural gradient under perturbed fixed effects.
        let p = fitted_coordinates.len();
        let mut mixed = DMatrix::<f64>::zeros(n, p);
        for k in 0..p {
            let mut gradients = Vec::new();
            for sign in [1.0, -1.0] {
                let mut moved = fitted_coordinates.clone();
                moved[k] += sign * PARAMETER_STEP;
                let plan = self.plan.with_fixed_coordinates(&moved).map_err(|error| {
                    vec![format!(
                        "a perturbed fixed-effect plan could not be built: {error}"
                    )]
                })?;
                let context = self.in_world(World {
                    id: "perturbed".into(),
                    weight: 1.0,
                    plan: Ok(plan),
                });
                let derivatives = context
                    .cost_derivatives(&spec, &optimum, false)
                    .map_err(|error| vec![format!("perturbed cost gradient: {error}")])?;
                let Some(gradient) = derivatives.gradient else {
                    return Err(vec![format!(
                        "some criterion is not differentiable under the perturbed parameter {k}"
                    )]);
                };
                gradients.push(gradient);
            }
            for (row, index) in free.iter().enumerate() {
                mixed[(row, k)] =
                    (gradients[0][*index] - gradients[1][*index]) / (2.0 * PARAMETER_STEP);
            }
        }
        let jacobian = -cholesky.solve(&mixed);

        // Sigma_theta: the draws' fixed-effect coordinates about their weighted mean.
        let total: f64 = draws.iter().map(|(w, _)| w).sum();
        let mean = DVector::from_fn(p, |k, _| {
            draws.iter().map(|(w, c)| w * c[k]).sum::<f64>() / total
        });
        let mut sigma = DMatrix::<f64>::zeros(p, p);
        for (weight, coordinates) in &draws {
            let deviation = DVector::from_fn(p, |k, _| coordinates[k]) - &mean;
            sigma += (weight / total) * &deviation * deviation.transpose();
        }
        let covariance = &jacobian * &sigma * jacobian.transpose();

        let matrix = |m: &DMatrix<f64>| -> Vec<Vec<f64>> {
            (0..m.nrows())
                .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
                .collect()
        };
        let all_coordinates = self.coordinates();
        Ok(DeltaCovariance {
            optimum,
            cost,
            coordinates: free
                .iter()
                .map(|index| all_coordinates[*index].clone())
                .collect(),
            standard_deviation: (0..n).map(|i| covariance[(i, i)].max(0.0).sqrt()).collect(),
            covariance: matrix(&covariance),
            jacobian: matrix(&jacobian),
            hessian,
            hessian_condition: condition,
            gradient_max_abs: gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs())),
            parameter_coordinates: self.plan.fixed_coordinate_labels(),
            parameter_covariance: matrix(&sigma),
            parameter_step: PARAMETER_STEP,
            draws: draws.len(),
            held_fixed: vec!["omega".into(), "residual error scales".into()],
            uncertainty_source: self.uncertainty_source.clone(),
        })
    }
}
