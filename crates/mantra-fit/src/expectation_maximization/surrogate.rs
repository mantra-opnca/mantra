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
//!
//! Where every coordinate the surrogate moves is a residual parameter, a draw's predictions do
//! not move: they are taken once, by the value pass, and each evaluation differentiates the
//! records alone ([`mantra_engine::residual_term`], issue #448). It is the residual block of the
//! joint pass, which costs a second-order solve over every fixed and random effect.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_nll_joint_higher_order_derivatives;
use mantra_engine::moved_pass::{observation_nll_over, ObservationTerm};
use mantra_engine::ode_batch::{self, OdeBatchOrder};
use mantra_engine::residual_term::ResidualTerm;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_manifolds::CovarianceChart;
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy, SemanticId};
use mantra_types::{MantraError, Result};
use std::collections::HashMap;
use std::sync::Arc;

use super::omega_read::{OmegaMoments, OmegaRead};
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
    /// The mixture class the point is of, by its position among the classes; none without a
    /// population mixture (issue #308).
    pub class: Option<usize>,
    /// Every record's prediction at the individual parameters of a draw, where its maker has
    /// them already. The surrogate reads them only where no coordinate it moves changes them.
    pub predictions: Option<Arc<[f64]>>,
}

/// The chart block a surrogate coordinate is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurrogateBlock {
    /// A free fixed effect, on its domain chart.
    Fixed,
    /// A free residual parameter, on its log chart.
    Residual,
    /// A free coordinate of Omega's log-Cholesky chart, moved here only where the records read
    /// Omega ([`super::omega_read`]).
    Omega,
}

/// Whether every coordinate the surrogate moves is a residual parameter.
pub(crate) fn moves_residuals_alone(coordinates: &[SurrogateCoordinate]) -> bool {
    !coordinates.is_empty()
        && coordinates
            .iter()
            .all(|c| c.block == SurrogateBlock::Residual)
}

/// A coordinate the surrogate moves, by its position among its block's free coordinates and in the
/// joint derivative's `[fixed; residual]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SurrogateCoordinate {
    pub id: SemanticId,
    pub block: SurrogateBlock,
    /// Index into the block's free coordinate vector.
    pub free_position: usize,
    /// Index into the joint derivative's theta; none for an Omega coordinate, which the records
    /// are not differentiated in directly.
    pub joint: Option<usize>,
}

/// The surrogate at one base plan (the closed form's population values, the E-step's Omega).
pub struct ConditionalSurrogate<'a> {
    base: ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    /// Per subject, in the population's order.
    points: Vec<Vec<SurrogatePoint>>,
    coordinates: Vec<SurrogateCoordinate>,
    /// Per subject, its rows where the surrogate moves residual parameters alone and the
    /// observation term reads nothing else but the predictions; such a subject's draws carry
    /// theirs.
    residual_terms: Vec<Option<ResidualTerm>>,
    pub evaluations: usize,
    /// A fit's population prior (issue #202), in the chart order of the plan: `Q` gains its value,
    /// gradient and Hessian over the surrogate's coordinates, every other coordinate held.
    prior: Option<crate::population_prior::BoundPopulationPrior>,
    /// The effects' second moments, where the surrogate moves Omega.
    omega: Option<OmegaMoments>,
    /// The last point evaluated and what was found there: the maximization starts where
    /// [`Self::leave_zero`] ended.
    last: Option<(Vec<f64>, SurrogateValue)>,
}

/// Second-order passes over the surrogate's coordinates, by subject and draw.
type JointPasses = HashMap<(usize, usize), Result<ObservationTerm>>;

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
        mut points: Vec<Vec<SurrogatePoint>>,
        coordinates: Vec<SurrogateCoordinate>,
    ) -> Result<Self> {
        if points.len() != population.subjects.len() {
            return Err(MantraError::Validation(
                "surrogate points for another population".into(),
            ));
        }
        let mut residual_terms = vec![None; points.len()];
        if moves_residuals_alone(&coordinates) {
            let indices: Vec<usize> = (0..points.len()).collect();
            let prepared = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
                Self::prepare_subject(&base, population, policy, i, &points[i])
            })?;
            for (i, found) in prepared.into_iter().enumerate() {
                let Some((term, predictions)) = found else {
                    continue;
                };
                residual_terms[i] = Some(term);
                for (point, predictions) in points[i].iter_mut().zip(predictions) {
                    point.predictions = predictions;
                }
            }
        }
        Ok(Self {
            base,
            population,
            policy,
            points,
            coordinates,
            residual_terms,
            evaluations: 0,
            prior: None,
            omega: None,
            last: None,
        })
    }

    /// A subject's rows and each of its draws' predictions, computed where the draw came without
    /// them. A draw whose value pass fails keeps none, and the joint pass names the failure.
    #[allow(clippy::type_complexity)]
    fn prepare_subject(
        base: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        index: usize,
        points: &[SurrogatePoint],
    ) -> Result<Option<(ResidualTerm, Vec<Option<Arc<[f64]>>>)>> {
        // A mixture's points are of several plans, one per class.
        if base.population_mixture.is_some() {
            return Ok(None);
        }
        let Some(first) = points.iter().find(|point| point.covariance.is_none()) else {
            return Ok(None);
        };
        let subject = &population.subjects[index];
        let bound = mantra_engine::covariates::bind_subject_covariates(base, subject)?;
        let plan = bound.as_ref().unwrap_or(base);
        let solver = policy.generic_ode_solver;
        let Some(term) = ResidualTerm::of_bound_plan(plan, subject, &first.eta, solver) else {
            return Ok(None);
        };
        let predictions = points
            .iter()
            .map(|point| {
                if point.covariance.is_some() {
                    return None;
                }
                point.predictions.clone().or_else(|| {
                    ResidualTerm::predictions_at(plan, subject, &point.eta, solver)
                        .ok()
                        .map(Arc::from)
                })
            })
            .collect();
        Ok(Some((term, predictions)))
    }

    /// This surrogate with a fit's population prior added to `Q` (issue #202).
    pub(crate) fn with_population_prior(
        mut self,
        prior: Option<&crate::population_prior::BoundPopulationPrior>,
    ) -> Self {
        self.prior = prior.cloned();
        self
    }

    /// This surrogate over every free coordinate, Omega's among them, with the effects' own term
    /// (issue #494): for a plan whose records read a free Omega cell.
    pub fn over_omega(mut self, moments: OmegaMoments) -> Self {
        self.coordinates = coordinates_after(&self.base, &[]);
        self.coordinates
            .extend(super::omega_read::coordinates(&self.base));
        self.residual_terms = vec![None; self.points.len()];
        self.omega = Some(moments);
        self
    }

    pub fn coordinates(&self) -> &[SurrogateCoordinate] {
        &self.coordinates
    }

    /// The surrogate's coordinates at its base plan.
    pub fn start(&self) -> Result<Vec<f64>> {
        let fixed = self.base.free_fixed_coordinates();
        let residual = self.base.free_residual_log_coordinates();
        let omega = match self.omega {
            Some(_) => crate::read_coordinates(&self.base)?.omega().to_vec(),
            None => Vec::new(),
        };
        Ok(self
            .coordinates
            .iter()
            .map(|c| match c.block {
                SurrogateBlock::Fixed => fixed[c.free_position],
                SurrogateBlock::Residual => residual[c.free_position],
                SurrogateBlock::Omega => omega[c.free_position],
            })
            .collect())
    }

    /// The base plan with the surrogate's coordinates at `x`.
    pub fn plan_at(&self, x: &[f64]) -> Result<ExecutableModelPlan> {
        let mut fixed = self.base.free_fixed_coordinates();
        let mut residual = self.base.free_residual_log_coordinates();
        let mut fixed_moved = false;
        let mut residual_moved = false;
        // Omega's coordinates are moved all together, in the chart's order.
        let mut omega = Vec::new();
        for (c, value) in self.coordinates.iter().zip(x) {
            match c.block {
                SurrogateBlock::Residual => {
                    residual[c.free_position] = *value;
                    residual_moved = true;
                }
                SurrogateBlock::Fixed => {
                    fixed[c.free_position] = *value;
                    fixed_moved = true;
                }
                SurrogateBlock::Omega => omega.push(*value),
            }
        }
        let mut plan = self.base.clone();
        if fixed_moved {
            plan = plan.with_free_fixed_coordinates(&fixed)?;
        }
        if residual_moved {
            plan = plan.with_free_residual_log_coordinates(&residual)?;
        }
        if !omega.is_empty() {
            plan = plan.with_free_omega_coordinates(&omega)?;
        }
        Ok(plan)
    }

    /// The population prior's term at `plan` and each surrogate coordinate's index in it.
    pub(crate) fn prior_term(
        &self,
        plan: &ExecutableModelPlan,
    ) -> Result<
        Option<(
            crate::population_prior::bound::PopulationPriorTerm,
            Vec<usize>,
        )>,
    > {
        let Some(prior) = &self.prior else {
            return Ok(None);
        };
        let point = crate::read_coordinates(plan)?;
        let layout = point.layout();
        let index = self
            .coordinates
            .iter()
            .map(|c| {
                let block = match c.block {
                    SurrogateBlock::Residual => crate::ParameterBlockKind::Residual,
                    SurrogateBlock::Fixed => crate::ParameterBlockKind::Fixed,
                    SurrogateBlock::Omega => crate::ParameterBlockKind::Omega,
                };
                layout.range(block).start + c.free_position
            })
            .collect();
        Ok(Some((prior.term(&point.to_vec())?, index)))
    }

    /// `Q` at `x`, with its exact gradient and Hessian over the surrogate's coordinates.
    pub fn evaluate_at(&mut self, x: &[f64]) -> Result<SurrogateValue> {
        if let Some((at, found)) = &self.last {
            if at == x {
                return Ok(found.clone());
            }
        }
        let found = self.evaluate_new(x)?;
        self.last = Some((x.to_vec(), found.clone()));
        Ok(found)
    }

    /// `x` with every residual scale that is caught near zero moved out of it (issue #448).
    ///
    /// Where a scale `s` is one part of a record's variance (the proportional part of a combined
    /// error), `Q` near `s = 0` is `Q_0 + k s^2`, so its derivatives in the chart's `ln s` are
    /// `2 k s^2` and `4 k s^2`: they vanish with `s` whatever the sign of `k`, a gradient test
    /// passes there, and a scale that one iteration's draws sent to zero stayed for good. With
    /// `k < 0` both are negative, zero is no minimizer, and this climbs until `Q` curves upward,
    /// never past the minimizer. The test has no threshold and reads no unit, and it never holds at a
    /// minimizer or for a scale that is merely too small for its records (`Q` curves upward
    /// there), so any other start is returned as it is.
    fn leave_zero(&mut self, x: Vec<f64>) -> Vec<f64> {
        const MOST_TRIALS: usize = 64;
        let caught = |found: &SurrogateValue, k: usize| {
            found.value.is_finite() && found.gradient[k] < 0.0 && found.hessian[k][k] < 0.0
        };
        let Ok(start) = self.evaluate_at(&x) else {
            return x;
        };
        let mut at = x.clone();
        let mut here = start.clone();
        for k in 0..self.coordinates.len() {
            if self.coordinates[k].block != SurrogateBlock::Residual {
                continue;
            }
            let mut step = std::f64::consts::LN_2;
            for _ in 0..MOST_TRIALS {
                if !caught(&here, k) || step < std::f64::consts::LN_2 / 8.0 {
                    break;
                }
                let mut trial = at.clone();
                trial[k] += step;
                match self.evaluate_at(&trial) {
                    // Past the minimizer (`Q` rises there) is no place to start from, however much
                    // lower `Q` is than near zero.
                    Ok(found) if found.value <= here.value && found.gradient[k] <= 0.0 => {
                        (at, here) = (trial, found);
                        step *= 2.0;
                    }
                    _ => step /= 2.0,
                }
            }
        }
        at
    }

    /// The second-order passes of [`Self::evaluate_new`]'s draws at `plan`, by subject and draw,
    /// where the run has a back end with a form of them (issue #480); none otherwise. A draw whose
    /// predictions answer for it needs no pass.
    fn batched_joint_passes(
        &self,
        plan: &ExecutableModelPlan,
        joint: &[usize],
    ) -> Result<JointPasses> {
        let solver = self.policy.generic_ode_solver;
        let order = OdeBatchOrder::over(plan, &solver, joint);
        if plan.population_mixture.is_some() || !ode_batch::takes(plan, &solver, order) {
            return Ok(JointPasses::new());
        }
        let subjects = &self.population.subjects;
        let bound = mantra_exec::try_map(Axis::Subject, subjects, |subject| {
            mantra_engine::covariates::bind_subject_covariates(plan, subject)
        });
        // The passes' own loop names the subject that cannot be bound.
        let Ok(bound) = bound else {
            return Ok(JointPasses::new());
        };
        let plans: Vec<_> = bound
            .iter()
            .zip(subjects)
            .map(|(bound, subject)| (bound.as_ref().unwrap_or(plan), subject))
            .collect();
        let draws: Vec<(usize, usize)> = (0..subjects.len())
            .flat_map(|i| (0..self.points[i].len()).map(move |at| (i, at)))
            .filter(|&(i, at)| {
                let point = &self.points[i][at];
                let answered = self.residual_terms[i].is_some() && point.predictions.is_some();
                point.covariance.is_none() && !answered
            })
            .collect();
        let items: Vec<usize> = draws.iter().map(|(i, _)| *i).collect();
        let passes =
            ode_batch::batched_of_order(Axis::Point, &solver, order, &plans, &items, |item| {
                let (i, at) = draws[item];
                observation_nll_over(
                    plans[i].0,
                    plans[i].1,
                    &self.points[i][at].eta,
                    solver,
                    joint,
                )
            })?;
        Ok(draws.into_iter().zip(passes).collect())
    }

    fn evaluate_new(&mut self, x: &[f64]) -> Result<SurrogateValue> {
        self.evaluations += 1;
        let at = self.plan_at(x)?;
        let omega = (self.omega.as_ref())
            .map(|moments| OmegaRead::at(&at, moments))
            .transpose()?;
        // The plan the records are differentiated on, and the joint positions `Q` moves there.
        let (plan, joint) = match &omega {
            Some(read) => (read.fold.plan.clone(), read.joint(&at)),
            None => (
                at.clone(),
                self.coordinates.iter().filter_map(|c| c.joint).collect(),
            ),
        };
        let q = plan.omega_lower()?.len();
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let k = joint.len();
        let solver = self.policy.generic_ode_solver;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let batched = self.batched_joint_passes(&plan, &joint)?;
        let class_plans = super::classes::class_plans(&plan)?;
        let terms =
            mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<SurrogateValue> {
                let subject = &self.population.subjects[i];
                // The plan bound to this subject's covariates, as every per-subject evaluation
                // is.
                let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)?;
                let plan = bound.as_ref().unwrap_or(&plan);
                let of_class = class_plans
                    .iter()
                    .map(|plan| {
                        let bound =
                            mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
                        Ok(bound.unwrap_or_else(|| plan.clone()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut value = 0.0;
                let mut gradient = vec![0.0; k];
                let mut hessian = vec![vec![0.0; k]; k];
                let mut residual_term = self.residual_terms[i].clone();
                for (at, point) in self.points[i].iter().enumerate() {
                    let plan = point.class.map_or(plan, |class| &of_class[class]);
                    if let (Some(term), Some(predictions)) =
                        (&mut residual_term, &point.predictions)
                    {
                        // A record its double-precision derivatives cannot score is taken by the
                        // joint pass below, whose log-space rerun can.
                        if let Ok((found, by_residual, curvature)) =
                            term.evaluate(plan, predictions)
                        {
                            value += point.weight * found;
                            for (ai, &a) in joint.iter().enumerate() {
                                gradient[ai] += point.weight * by_residual[a - p];
                                for (bi, &b) in joint.iter().enumerate() {
                                    hessian[ai][bi] += point.weight * curvature[a - p][b - p];
                                }
                            }
                            continue;
                        }
                    }
                    let eta_at = |j: usize| p + r + j;
                    let Some(c) = &point.covariance else {
                        // A draw: the observation term's value, gradient and Hessian are all of
                        // `Q` here, and the second-order pass is the whole cost: it carries the
                        // coordinates `Q` moves alone, where the plan admits that (issue #480).
                        let own;
                        let pass = match batched.get(&(i, at)) {
                            Some(pass) => pass,
                            None => {
                                own =
                                    observation_nll_over(plan, subject, &point.eta, solver, &joint);
                                &own
                            }
                        };
                        let (term, by_moved, curvature) = pass.as_ref().map_err(Clone::clone)?;
                        value += point.weight * term;
                        for ai in 0..k {
                            gradient[ai] += point.weight * by_moved[ai];
                            for bi in 0..k {
                                hessian[ai][bi] += point.weight * curvature[ai][bi];
                            }
                        }
                        continue;
                    };
                    let dual = conditional_nll_joint_higher_order_derivatives(
                        plan,
                        subject,
                        &point.eta,
                        GradingPolicy::Hessian,
                        solver,
                    )?;
                    // The observation term: the higher-order pass returns the data term alone
                    // (it adds no eta prior), which is all of `Q` that depends on the
                    // surrogate's coordinates.
                    let mut term = dual.value;
                    let mut term_gradient: Vec<f64> = joint.iter().map(|&a| dual.d1[a]).collect();
                    let mut term_hessian: Vec<Vec<f64>> = joint
                        .iter()
                        .map(|&a| joint.iter().map(|&b| dual.d2[a][b]).collect())
                        .collect();
                    {
                        // 1/2 tr(C A), with A the data term's own eta block.
                        let mut spread = 0.0;
                        for j in 0..q {
                            for l in 0..q {
                                spread += c[j][l] * dual.d2[eta_at(j)][eta_at(l)];
                            }
                        }
                        term += 0.5 * spread;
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
        let mut found = SurrogateValue {
            value: value.finish(),
            gradient: gradient.finish(),
            hessian: hessian.finish(),
        };
        if let Some(read) = &omega {
            found = read.finish(found)?;
        }
        let k = found.gradient.len();
        for a in 0..k {
            for b in 0..a {
                let mean = 0.5 * (found.hessian[a][b] + found.hessian[b][a]);
                found.hessian[a][b] = mean;
                found.hessian[b][a] = mean;
            }
        }
        if let Some((term, index)) = self.prior_term(&at)? {
            found.value += term.value;
            for a in 0..k {
                found.gradient[a] += term.gradient[index[a]];
                for b in 0..k {
                    found.hessian[a][b] += term.hessian[index[a]][index[b]];
                }
            }
        }
        Ok(found)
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

/// The surrogate's coordinates after a closed-form update that moved `moved`: every free fixed
/// effect the closed form did not move, every free residual parameter.
pub(crate) fn coordinates_after(
    plan: &ExecutableModelPlan,
    moved: &[(SemanticId, f64)],
) -> Vec<SurrogateCoordinate> {
    let p = plan.fixed_parameter_ids.len();
    let mut coordinates = Vec::new();
    for (position, id) in plan.free_fixed_parameter_ids().into_iter().enumerate() {
        if moved.iter().any(|(m, _)| *m == id) {
            continue;
        }
        let joint = plan
            .fixed_parameter_ids
            .iter()
            .position(|f| *f == id)
            .expect("a free fixed effect is a fixed effect");
        coordinates.push(SurrogateCoordinate {
            id,
            block: SurrogateBlock::Fixed,
            free_position: position,
            joint: Some(joint),
        });
    }
    let residual_ids = plan.residual_parameter_ids();
    for (position, index) in plan.free_residual_indices().into_iter().enumerate() {
        coordinates.push(SurrogateCoordinate {
            id: residual_ids[index].clone(),
            block: SurrogateBlock::Residual,
            free_position: position,
            joint: Some(p + index),
        });
    }
    coordinates
}

/// What a conditional maximization of the surrogate found.
#[derive(Debug, Clone)]
pub(crate) struct ConditionalMaximization {
    /// The base plan with the surrogate's coordinates where the trust region left them.
    pub plan: ExecutableModelPlan,
    /// `Q` at the base plan and where the maximization ended; none where the surrogate has no
    /// coordinate to move.
    pub before: Option<f64>,
    pub after: Option<f64>,
    pub iterations: usize,
    pub stop: Option<String>,
    pub evaluations: usize,
}

/// The conditional-maximization step every EM driver takes (issue #307; SAEM, issue #54, calls it
/// unchanged): at most `steps` trust-region iterations of the surrogate over `points` from
/// `base`, in the surrogate's exact Hessian. With `omega`, the closed form's moments on a plan whose
/// records read Omega, it moves every free coordinate, those of `moved` too: a mean moved with
/// Omega keeps the individual parameters where a mean the read shifts would not, and an EM that
/// held the one while moving the other would take many more steps to the same point. The inner
/// `Err` is a refusal of the M-step, in the words a trace records.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conditional_maximization(
    base: ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    points: Vec<Vec<SurrogatePoint>>,
    moved: &[(SemanticId, f64)],
    omega: Option<&OmegaMoments>,
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
    steps: usize,
    gradient_tolerance: f64,
) -> Result<std::result::Result<ConditionalMaximization, String>> {
    use crate::rtr_core::{minimize_on_manifold, RtrCoreConfig, RtrCoreReason};
    use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};

    let coordinates = coordinates_after(&base, moved);
    if coordinates.is_empty() && omega.is_none() {
        return Ok(Ok(ConditionalMaximization {
            plan: base,
            before: None,
            after: None,
            iterations: 0,
            stop: None,
            evaluations: 0,
        }));
    }
    let mut surrogate = ConditionalSurrogate::new(base, population, policy, points, coordinates)?
        .with_population_prior(prior);
    if let Some(moments) = omega {
        surrogate = surrogate.over_omega(moments.clone());
    }
    let declared = surrogate.start()?;
    let start = surrogate.leave_zero(declared.clone());
    // `Q` where the step began, where a scale was moved out of zero first.
    let before = if start == declared {
        None
    } else {
        surrogate
            .evaluate_at(&declared)
            .ok()
            .map(|found| found.value)
    };
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let point = ProductPoint::from_coordinates(&manifold, &start)?;
    let core = RtrCoreConfig {
        max_iterations: steps,
        gradient_tolerance,
        ..RtrCoreConfig::default()
    };
    let outcome = minimize_on_manifold(&manifold, &mut surrogate, &point, &core)?;
    if outcome.reason == RtrCoreReason::InfeasibleStart {
        return Ok(Err(outcome.detail.clone().unwrap_or_else(|| {
            "the surrogate is infeasible at its start".into()
        })));
    }
    let plan = match surrogate.plan_at(&outcome.natural) {
        Ok(plan) => plan,
        Err(error) => return Ok(Err(crate::result::rejection_detail(&error))),
    };
    Ok(Ok(ConditionalMaximization {
        plan,
        before: before.or(Some(
            outcome
                .iterations
                .first()
                .map_or(outcome.value, |first| first.value),
        )),
        after: Some(outcome.value),
        iterations: outcome.iterations.len(),
        stop: Some(format!("{:?}", outcome.reason)),
        evaluations: surrogate.evaluations,
    }))
}
