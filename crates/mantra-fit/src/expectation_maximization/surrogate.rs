//! The declared surrogate of the EM M-step's numeric part (issue #307,
//! `docs/iterative-two-stage.md`): `ConditionalGaussianMomentSurrogate`,
//!
//! ```text
//! Q(psi) = sum_i sum_s w_is [ nll_obs,i(eta_is; psi) + 1/2 tr(C_is A_i(eta_is; psi)) ]
//! ```
//!
//! over the fixed effects the closed form does not move and the residual parameters, with the
//! latent points held where the E-step (shifted by the closed form's mean move) left them. A
//! point with no covariance (a draw) contributes its observation term alone. The value, its exact
//! gradient and its exact Hessian come from one Hessian-graded fourth-order joint pass per point
//! (`conditional_nll_joint_higher_order_derivatives`): no derivative is written here. `Q` is a
//! surrogate, never a marginal likelihood, and is never traced in one sequence with one.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_nll_joint_higher_order_derivatives;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy, SemanticId};
use mantra_types::{math, MantraError, Result};

use crate::rtr_core::{ManifoldObjective, ObjectiveEvaluation};

/// The surrogate's name, as a trace or result reports it.
pub const CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE: &str = "ConditionalGaussianMomentSurrogate";

/// One latent point in latent units, as the surrogate holds it.
#[derive(Debug, Clone)]
pub struct SurrogatePoint {
    pub eta: Vec<f64>,
    pub weight: f64,
    /// `C` in latent units, or none for a draw.
    pub covariance: Option<Vec<Vec<f64>>>,
}

/// A coordinate the surrogate moves: a free fixed effect on its domain chart or a free residual
/// parameter on its log chart, by its position in the joint derivative's `[fixed; residual]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SurrogateCoordinate {
    pub id: SemanticId,
    pub residual: bool,
    /// Index into the free fixed (or free residual) coordinate vector.
    pub free_position: usize,
    /// Index into the joint derivative's theta.
    pub joint: usize,
}

/// The surrogate at one base plan (the closed form's population values, the E-step's Omega).
pub struct ConditionalSurrogate<'a> {
    base: ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    /// Per subject, in the population's order.
    points: Vec<Vec<SurrogatePoint>>,
    coordinates: Vec<SurrogateCoordinate>,
    pub evaluations: usize,
    /// A fit's population prior (issue #202), in the chart order of the plan: `Q` gains its value,
    /// gradient and Hessian over the surrogate's coordinates, every other coordinate held.
    prior: Option<crate::population_prior::BoundPopulationPrior>,
}

/// What one surrogate evaluation found.
#[derive(Debug, Clone)]
pub struct SurrogateValue {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

impl<'a> ConditionalSurrogate<'a> {
    /// The surrogate over `coordinates` (every free coordinate the closed form does not move) at
    /// `base`, with `points` in the population's subject order.
    pub fn new(
        base: ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        points: Vec<Vec<SurrogatePoint>>,
        coordinates: Vec<SurrogateCoordinate>,
    ) -> Result<Self> {
        if points.len() != population.subjects.len() {
            return Err(MantraError::Validation(
                "surrogate points for another population".into(),
            ));
        }
        Ok(Self {
            base,
            population,
            policy,
            points,
            coordinates,
            evaluations: 0,
            prior: None,
        })
    }

    /// This surrogate with a fit's population prior added to `Q` (issue #202).
    pub(crate) fn with_population_prior(
        mut self,
        prior: Option<&crate::population_prior::BoundPopulationPrior>,
    ) -> Self {
        self.prior = prior.cloned();
        self
    }

    pub fn coordinates(&self) -> &[SurrogateCoordinate] {
        &self.coordinates
    }

    /// The surrogate's coordinates at its base plan.
    pub fn start(&self) -> Vec<f64> {
        let fixed = self.base.free_fixed_coordinates();
        let residual = self.base.free_residual_log_coordinates();
        self.coordinates
            .iter()
            .map(|c| {
                if c.residual {
                    residual[c.free_position]
                } else {
                    fixed[c.free_position]
                }
            })
            .collect()
    }

    /// The base plan with the surrogate's coordinates at `x`.
    pub fn plan_at(&self, x: &[f64]) -> Result<ExecutableModelPlan> {
        let mut fixed = self.base.free_fixed_coordinates();
        let mut residual = self.base.free_residual_log_coordinates();
        let mut fixed_moved = false;
        let mut residual_moved = false;
        for (c, value) in self.coordinates.iter().zip(x) {
            if c.residual {
                residual[c.free_position] = *value;
                residual_moved = true;
            } else {
                fixed[c.free_position] = *value;
                fixed_moved = true;
            }
        }
        let mut plan = self.base.clone();
        if fixed_moved {
            plan = plan.with_free_fixed_coordinates(&fixed)?;
        }
        if residual_moved {
            plan = plan.with_free_residual_log_coordinates(&residual)?;
        }
        Ok(plan)
    }

    /// `Q` at `x`, with its exact gradient and Hessian over the surrogate's coordinates.
    pub fn evaluate_at(&mut self, x: &[f64]) -> Result<SurrogateValue> {
        self.evaluations += 1;
        let plan = self.plan_at(x)?;
        let lower = plan.omega_lower()?.to_vec();
        let q = lower.len();
        let log_det_omega: f64 = 2.0 * (0..q).map(|i| math::ln(lower[i][i])).sum::<f64>();
        let constant = 0.5 * log_det_omega + 0.5 * q as f64 * math::ln(2.0 * std::f64::consts::PI);
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_ids().len();
        let joint: Vec<usize> = self.coordinates.iter().map(|c| c.joint).collect();
        let k = joint.len();
        let solver = self.policy.generic_ode_solver;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let terms =
            mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<SurrogateValue> {
                let subject = &self.population.subjects[i];
                // The plan bound to this subject's covariates, as every per-subject evaluation
                // is.
                let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)?;
                let plan = bound.as_ref().unwrap_or(&plan);
                let mut value = 0.0;
                let mut gradient = vec![0.0; k];
                let mut hessian = vec![vec![0.0; k]; k];
                for point in &self.points[i] {
                    let dual = conditional_nll_joint_higher_order_derivatives(
                        plan,
                        subject,
                        &point.eta,
                        GradingPolicy::Hessian,
                        solver,
                    )?;
                    let eta_at = |j: usize| p + r + j;
                    // The observation term: the conditional value less the prior, `0.5 |L^-1 eta|^2`
                    // and its constant.
                    let z = mantra_engine::solve_cholesky_forward_substitution(&lower, &point.eta)?;
                    let prior = 0.5 * z.iter().map(|v| v * v).sum::<f64>() + constant;
                    let mut term = dual.value - prior;
                    let mut term_gradient: Vec<f64> = joint.iter().map(|&a| dual.d1[a]).collect();
                    let mut term_hessian: Vec<Vec<f64>> = joint
                        .iter()
                        .map(|&a| joint.iter().map(|&b| dual.d2[a][b]).collect())
                        .collect();
                    if let Some(c) = &point.covariance {
                        // 1/2 tr(C A): the conditional Hessian's eta block is A + Omega^-1, and
                        // tr(C Omega^-1) = |L^-1 C L^-T| traced, which carries no psi.
                        let mut spread = 0.0;
                        for j in 0..q {
                            for l in 0..q {
                                spread += c[j][l] * dual.d2[eta_at(j)][eta_at(l)];
                            }
                        }
                        let mut prior_trace = 0.0;
                        for l in 0..q {
                            let column: Vec<f64> = (0..q).map(|j| c[j][l]).collect();
                            let solved = mantra_engine::solve_cholesky(&lower, &column)?;
                            prior_trace += solved[l];
                        }
                        term += 0.5 * (spread - prior_trace);
                        for (ai, &a) in joint.iter().enumerate() {
                            let mut g = 0.0;
                            for j in 0..q {
                                for l in 0..q {
                                    g += c[j][l] * dual.d3[[eta_at(j), eta_at(l), a]];
                                }
                            }
                            term_gradient[ai] += 0.5 * g;
                            for (bi, &b) in joint.iter().enumerate() {
                                let mut h = 0.0;
                                for j in 0..q {
                                    for l in 0..q {
                                        h += c[j][l] * dual.d4[[eta_at(j), eta_at(l), a, b]];
                                    }
                                }
                                term_hessian[ai][bi] += 0.5 * h;
                            }
                        }
                    }
                    value += point.weight * term;
                    for a in 0..k {
                        gradient[a] += point.weight * term_gradient[a];
                        for b in 0..k {
                            hessian[a][b] += point.weight * term_hessian[a][b];
                        }
                    }
                }
                Ok(SurrogateValue {
                    value,
                    gradient,
                    hessian,
                })
            })?;
        let order = self.policy.execution.reduction();
        let mut value = Accumulator::scalar(order);
        let mut gradient = Accumulator::vector(order, k);
        let mut hessian = Accumulator::matrix(order, k, k);
        for term in &terms {
            value.add(&term.value);
            gradient.add(&term.gradient);
            hessian.add(&term.hessian);
        }
        let mut hessian = hessian.finish();
        for a in 0..k {
            for b in 0..a {
                let mean = 0.5 * (hessian[a][b] + hessian[b][a]);
                hessian[a][b] = mean;
                hessian[b][a] = mean;
            }
        }
        let mut value = value.finish();
        let mut gradient = gradient.finish();
        if let Some(prior) = &self.prior {
            let point = crate::read_coordinates(&plan)?;
            let layout = point.layout();
            let index: Vec<usize> = self
                .coordinates
                .iter()
                .map(|c| {
                    let block = if c.residual {
                        crate::ParameterBlockKind::Residual
                    } else {
                        crate::ParameterBlockKind::Fixed
                    };
                    layout.range(block).start + c.free_position
                })
                .collect();
            let term = prior.term(&point.to_vec())?;
            value += term.value;
            for a in 0..k {
                gradient[a] += term.gradient[index[a]];
                for b in 0..k {
                    hessian[a][b] += term.hessian[index[a]][index[b]];
                }
            }
        }
        Ok(SurrogateValue {
            value,
            gradient,
            hessian,
        })
    }
}

impl ManifoldObjective for ConditionalSurrogate<'_> {
    /// The surrogate's chart coordinates are the manifold's real coordinates, so natural and
    /// chart coincide. The metric is the exact Hessian where it is positive definite (the step is
    /// then a Newton step in a trust region of its own norm), the identity otherwise.
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        match self.evaluate_at(natural) {
            Ok(found) if found.value.is_finite() => {
                let metric = mantra_model::cholesky(&found.hessian)
                    .is_ok()
                    .then(|| found.hessian.clone());
                Ok(ObjectiveEvaluation {
                    value: Some(found.value),
                    feasible: true,
                    gradient: found.gradient,
                    hessian: Some(found.hessian),
                    metric,
                    note: None,
                })
            }
            Ok(_) => Ok(ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some("the surrogate is not finite here".into()),
            }),
            Err(err) => Ok(ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(err.to_string()),
            }),
        }
    }
}
