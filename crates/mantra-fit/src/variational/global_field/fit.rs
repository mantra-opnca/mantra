//! The search: the posterior at fixed conventional parameters, those parameters by the bound's
//! envelope, and the closing estimates.
//!
//! Every search runs on one declared set of draws, so it minimizes one deterministic function and
//! its stop is that function's stationarity. The reported bound is read on fresh draws.

use super::geometry::log_mean_exp;
use super::objective::{times, transpose_times, unit_images, FieldBound, FieldDraw, FAMILY};
use super::{
    FieldObjective, FieldPosterior, FieldUpdate, GlobalFieldRequest, SubjectFieldPosterior,
    DYNAMICS, FIELD_IMPORTANCE_EVIDENCE, MEAN_FIELD_GAUSSIAN_VI, STRUCTURED_GAUSSIAN_VI,
};
use crate::objective_line_search::minimize_by_line_search;
use crate::rtr_core::{ManifoldObjective, ObjectiveEvaluation};
use crate::variational::posterior_search::{slack, ARMIJO};
use crate::{FitConfig, OptimizerKind};
use mantra_data::SegmentedPopulation;
use mantra_engine::KeyedRng;
use mantra_information::MovingBasis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{math, MantraError, Result};
use serde::{Deserialize, Serialize};

const OPTIMIZATION_RUN: &str = "global_field/v1";
const EVALUATION_RUN: &str = "global_field/evaluation/v1";
const EVIDENCE_RUN: &str = "global_field/evidence/v1";
/// Halvings of a natural step before a search gives up.
const HALVINGS: usize = 30;

/// Where a search of the posterior ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldStop {
    /// The natural gradient's Fisher norm is under the tolerance.
    Stationary,
    /// No step decreases the bound by more than its rounding.
    NoStep,
    Budget,
}

/// One accepted step of the reported posterior search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldStep {
    pub bound: f64,
    /// The natural gradient's Fisher norm.
    pub natural_norm: f64,
    /// Evaluations of the bound so far.
    pub evaluations: usize,
}

/// A bound on fresh draws, or how many of its solves failed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FreshBound {
    pub draws: usize,
    /// `None` where any draw of any subject failed: none is left out.
    pub value: Option<f64>,
    pub standard_error: Option<f64>,
    pub failed_draws: usize,
    pub first_failure: Option<String>,
}

/// The nested importance estimate of `-ln p(y)` under the finite-feature model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldEvidence {
    pub estimator: String,
    pub negative_log_evidence: Option<f64>,
    pub standard_error: Option<f64>,
    pub draws: usize,
    pub effect_draws: usize,
    pub effective_sample_size: f64,
    pub largest_weight_share: f64,
    /// Solves that failed. Each is an unknown weight counted as zero in its average.
    pub failed_solves: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldFit {
    pub objective: String,
    pub estimator: String,
    pub dynamics: String,
    /// The bound at the search's own draws, by part.
    pub bound: f64,
    pub observation: f64,
    pub field_divergence: f64,
    pub effects_divergence: f64,
    pub fresh: FreshBound,
    pub evidence: Option<FieldEvidence>,
    pub posterior: FieldPosterior,
    /// The package's model at the posterior mean of the field and the conventional parameters'
    /// estimates. As a model of its own it is a plug-in that discards the field's uncertainty.
    pub model: ScientificModel,
    pub conventional: Vec<(String, f64)>,
    pub population_gradient_norm: f64,
    /// Whether the conventional parameters' search met its tolerance; `true` where they are held.
    pub population_converged: bool,
    pub stop: FieldStop,
    pub converged: bool,
    /// The last posterior search's steps.
    pub steps: Vec<FieldStep>,
    /// Evaluations of the bound with its gradient, over the whole fit.
    pub evaluations: usize,
    /// Trials refused because a draw could not be evaluated.
    pub failed_trials: usize,
}

struct Search<'o, 'a> {
    objective: &'o FieldObjective<'a>,
    request: &'o GlobalFieldRequest,
    evaluations: usize,
    failed_trials: usize,
}

struct SearchPoint {
    state: FieldPosterior,
    bound: FieldBound,
    stop: FieldStop,
    steps: Vec<FieldStep>,
}

/// The natural gradient of one bound, by block.
struct Natural {
    /// The field's mean gradient along the path the effects follow: `g_m + sum_i C_i' g_b`.
    global: Vec<f64>,
    /// `C_i - ... `: `g_C S^-1`.
    coupling: Vec<Vec<Vec<f64>>>,
    /// Squared Fisher norm over every block.
    norm: f64,
}

/// `T` after a step `size` of the Gaussian block with parameters `p` in its natural parameters:
/// `T_new^-1 = T^-1 + 2 size dF/dT`, positive definite or refused.
fn stepped_covariance(k: usize, p: &[f64], gradient: &[f64], size: f64) -> Option<Vec<Vec<f64>>> {
    let (direction, _) = FAMILY.natural_direction(k, p, gradient);
    // `2 L' (dF/dT) L`, read from the direction in the family's moving chart.
    let entry = |i: usize, j: usize| {
        let (i, j) = (i.max(j), i.min(j));
        let along = direction[k + i * (i + 1) / 2 + j];
        if i == j {
            -2.0 * along
        } else {
            -along
        }
    };
    let precision: Vec<Vec<f64>> = (0..k)
        .map(|i| {
            (0..k)
                .map(|j| f64::from(i == j) + size * entry(i, j))
                .collect()
        })
        .collect();
    let factor = mantra_model::cholesky(&precision).ok()?;
    let columns = unit_images(k, p);
    // `T_new = L P^-1 L'`: the rows of `L` solved against `P`'s factor.
    let rows: Option<Vec<Vec<f64>>> = (0..k)
        .map(|i| {
            let row: Vec<f64> = columns.iter().map(|c| c[i]).collect();
            mantra_engine::solve_cholesky_forward_substitution(&factor, &row).ok()
        })
        .collect();
    let rows = rows?;
    Some(
        rows.iter()
            .map(|a| rows.iter().map(|b| crate::bfgs::dot(a, b)).collect())
            .collect(),
    )
}

impl Search<'_, '_> {
    fn evaluate(&mut self, psi: &[f64], state: &FieldPosterior) -> Result<FieldBound> {
        self.evaluations += 1;
        self.objective.evaluate(psi, state)
    }

    fn natural(&self, state: &FieldPosterior, bound: &FieldBound) -> Result<Natural> {
        let (m, q) = (
            self.objective.field_dimension(),
            self.objective.effects_dimension(),
        );
        let columns = unit_images(m, &state.global);
        let lower: Vec<Vec<f64>> = (0..m)
            .map(|i| columns.iter().map(|c| c[i]).collect())
            .collect();
        let mut global = bound.gradient.global.clone();
        let mut coupling = Vec::with_capacity(state.subjects.len());
        let mut norm = 0.0;
        for (own, g) in state.subjects.iter().zip(&bound.gradient.subjects) {
            for (sum, v) in global
                .iter_mut()
                .zip(transpose_times(&own.coupling, &g.local[..q], m))
            {
                *sum += v;
            }
            norm += FAMILY.natural_direction(q, &own.local, &g.local).1;
            if !self.request.structured {
                coupling.push(vec![vec![0.0; m]; q]);
                continue;
            }
            // `g_C S^-1`, a row at a time, and `|L_T' g_C L_S^-T|^2`.
            let half: Vec<Vec<f64>> = (g.coupling.iter())
                .map(|row| mantra_engine::solve_cholesky_forward_substitution(&lower, row))
                .collect::<Result<_>>()?;
            for column in unit_images(q, &own.local) {
                norm += transpose_times(&half, &column, m)
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>();
            }
            coupling.push(
                (g.coupling.iter())
                    .map(|row| mantra_engine::solve_cholesky(&lower, row))
                    .collect::<Result<_>>()?,
            );
        }
        norm += FAMILY.natural_direction(m, &state.global, &global).1;
        Ok(Natural {
            global,
            coupling,
            norm,
        })
    }

    /// The state a step `size` along the natural gradient, or `None` where a covariance would not
    /// be one. The covariances and the couplings step in the blocks' natural parameters, where a
    /// quadratic observation term's optimum is a few whole steps away; when the field's mean
    /// moves, every subject's mean follows by its coupling.
    fn step(
        &self,
        state: &FieldPosterior,
        bound: &FieldBound,
        natural: &Natural,
        size: f64,
    ) -> Option<FieldPosterior> {
        let (m, q) = (
            self.objective.field_dimension(),
            self.objective.effects_dimension(),
        );
        let covariance = stepped_covariance(m, &state.global, &natural.global, size)?;
        let moved: Vec<f64> = times(&covariance, &natural.global[..m])
            .iter()
            .map(|v| -size * v)
            .collect();
        let mean: Vec<f64> = state
            .global
            .iter()
            .zip(&moved)
            .map(|(a, b)| a + b)
            .collect();
        let global = FAMILY.from_gaussian(&mean, &covariance).ok()?;
        let subjects = (state.subjects.iter())
            .zip(&bound.gradient.subjects)
            .zip(&natural.coupling)
            .map(|((own, g), along)| {
                let covariance = stepped_covariance(q, &own.local, &g.local, size)?;
                let step = times(&covariance, &g.local[..q]);
                let follow = times(&own.coupling, &moved);
                let mean: Vec<f64> = (0..q)
                    .map(|a| own.local[a] - size * step[a] + follow[a])
                    .collect();
                let coupling = (own.coupling.iter().enumerate())
                    .map(|(a, row)| {
                        (row.iter().enumerate())
                            .map(|(l, c)| {
                                let by: f64 = (0..q).map(|b| covariance[a][b] * along[b][l]).sum();
                                c - size * by
                            })
                            .collect()
                    })
                    .collect();
                Some(SubjectFieldPosterior {
                    local: FAMILY.from_gaussian(&mean, &covariance).ok()?,
                    coupling,
                })
            })
            .collect::<Option<_>>()?;
        Some(FieldPosterior { global, subjects })
    }

    fn by_natural_steps(&mut self, psi: &[f64], start: FieldPosterior) -> Result<SearchPoint> {
        let mut bound = self.evaluate(psi, &start)?;
        let mut state = start;
        let mut steps = Vec::new();
        let mut stop = FieldStop::Budget;
        for iteration in 0..=self.request.posterior_iterations {
            let natural = self.natural(&state, &bound)?;
            steps.push(FieldStep {
                bound: bound.value(),
                natural_norm: natural.norm.sqrt(),
                evaluations: self.evaluations,
            });
            if natural.norm.sqrt() <= self.request.posterior_tolerance {
                stop = FieldStop::Stationary;
                break;
            }
            if iteration == self.request.posterior_iterations {
                break;
            }
            let mut size = 1.0;
            let mut accepted = None;
            for _ in 0..HALVINGS {
                if let Some(trial) = self.step(&state, &bound, &natural, size) {
                    match self.evaluate(psi, &trial) {
                        Ok(at)
                            if at.value()
                                <= bound.value() - ARMIJO * size * natural.norm
                                    + slack(bound.value()) =>
                        {
                            accepted = Some((trial, at));
                            break;
                        }
                        Ok(_) => {}
                        Err(_) => self.failed_trials += 1,
                    }
                }
                size *= 0.5;
            }
            let Some((next, at)) = accepted else {
                stop = FieldStop::NoStep;
                break;
            };
            state = next;
            bound = at;
        }
        Ok(SearchPoint {
            state,
            bound,
            stop,
            steps,
        })
    }

    fn by_ordinary_steps(&mut self, psi: &[f64], start: FieldPosterior) -> Result<SearchPoint> {
        let structured = self.request.structured;
        let point = pack(&start, structured);
        let config = FitConfig {
            max_iterations: self.request.posterior_iterations,
            gradient_tolerance: self.request.posterior_tolerance,
            ..FitConfig::default()
        };
        let mut objective = Packed {
            search: self,
            psi,
            shape: start,
            steps: Vec::new(),
        };
        let found =
            minimize_by_line_search(&mut objective, &point, OptimizerKind::Lbfgs, &config, None)?;
        let steps = std::mem::take(&mut objective.steps);
        let state = unpack(&found.natural, &objective.shape, structured);
        let bound = self.evaluate(psi, &state)?;
        let stop = match found.converged {
            true => FieldStop::Stationary,
            false if found.iterations.len() >= config.max_iterations => FieldStop::Budget,
            false => FieldStop::NoStep,
        };
        Ok(SearchPoint {
            state,
            bound,
            stop,
            steps,
        })
    }

    fn posterior(&mut self, psi: &[f64], start: FieldPosterior) -> Result<SearchPoint> {
        match self.request.update {
            FieldUpdate::Natural => self.by_natural_steps(psi, start),
            FieldUpdate::Ordinary => self.by_ordinary_steps(psi, start),
        }
    }
}

/// The state as one vector, its couplings left out where they are held at zero.
fn pack(state: &FieldPosterior, structured: bool) -> Vec<f64> {
    let mut out = state.global.clone();
    for s in &state.subjects {
        out.extend_from_slice(&s.local);
        if structured {
            out.extend(s.coupling.iter().flatten());
        }
    }
    out
}

fn unpack(v: &[f64], shape: &FieldPosterior, structured: bool) -> FieldPosterior {
    let mut rest = v.iter().copied();
    let mut take = |n: usize| -> Vec<f64> { rest.by_ref().take(n).collect() };
    let mut out = shape.clone();
    out.global = take(shape.global.len());
    for s in &mut out.subjects {
        s.local = take(s.local.len());
        if structured {
            for row in &mut s.coupling {
                *row = take(row.len());
            }
        }
    }
    out
}

/// The bound over the packed state, for the line-search core.
struct Packed<'s, 'o, 'a, 'p> {
    search: &'s mut Search<'o, 'a>,
    psi: &'p [f64],
    shape: FieldPosterior,
    steps: Vec<FieldStep>,
}

fn evaluation(value: f64, gradient: Vec<f64>) -> ObjectiveEvaluation {
    ObjectiveEvaluation {
        value: Some(value),
        feasible: true,
        gradient,
        hessian: None,
        metric: None,
        note: None,
    }
}

impl ManifoldObjective for Packed<'_, '_, '_, '_> {
    fn evaluate(&mut self, point: &[f64]) -> Result<ObjectiveEvaluation> {
        let structured = self.search.request.structured;
        let state = unpack(point, &self.shape, structured);
        let bound = match self.search.evaluate(self.psi, &state) {
            Ok(bound) => bound,
            Err(e) => {
                self.search.failed_trials += 1;
                return Err(e);
            }
        };
        let best = self.steps.last().map_or(f64::INFINITY, |s| s.bound);
        if bound.value() < best {
            let natural = self.search.natural(&state, &bound)?;
            self.steps.push(FieldStep {
                bound: bound.value(),
                natural_norm: natural.norm.sqrt(),
                evaluations: self.search.evaluations,
            });
        }
        Ok(evaluation(bound.value(), pack(&bound.gradient, structured)))
    }
}

/// `min_q F(psi, q)` over the conventional parameters: its gradient is the bound's at the
/// minimizing posterior. Each search of the posterior starts from the last one that ended.
struct Envelope<'s, 'o, 'a> {
    search: &'s mut Search<'o, 'a>,
    last: Option<SearchPoint>,
    start: FieldPosterior,
}

impl ManifoldObjective for Envelope<'_, '_, '_> {
    fn evaluate(&mut self, psi: &[f64]) -> Result<ObjectiveEvaluation> {
        let from = self.last.as_ref().map_or(&self.start, |p| &p.state).clone();
        let found = self.search.posterior(psi, from)?;
        let at = evaluation(found.bound.value(), found.bound.population_gradient.clone());
        self.last = Some(found);
        Ok(at)
    }
}

/// Fits the field's posterior, and the conventional parameters where the request asks for them.
pub fn fit_global_field(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GlobalFieldRequest,
) -> Result<FieldFit> {
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(initial, population, policy, request)
    })?
}

fn fit_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GlobalFieldRequest,
) -> Result<FieldFit> {
    const WHAT: &str = "the global field's variational fit (issue #337)";
    let positive = [
        ("posterior_iterations", request.posterior_iterations),
        ("evaluation_draws", request.evaluation_draws),
        (
            "population_iterations",
            request
                .population_iterations
                .max(usize::from(!request.estimate_population)),
        ),
    ];
    for (name, value) in positive {
        if value == 0 {
            return Err(MantraError::Validation(format!("{name} must be positive")));
        }
    }
    policy.generic_ode_solver.tolerances.validate()?;
    if !initial.model_events.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a jump that moves with the field leaves a term out of the pathwise gradient"
        )));
    }
    let bound_plan = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound_plan.as_ref();
    crate::catalog::validate_plan_structure(initial, "fit_global_field")?;
    crate::expectation_maximization::refuse_unsupported_for(
        initial,
        population,
        WHAT,
        crate::expectation_maximization::Consumer::Variational,
    )?;
    let basis = MovingBasis::for_omega(initial)?;
    if basis.has_replicas() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a covariance block shared by `same` is not derived for it"
        )));
    }
    let mut objective = FieldObjective::new(
        initial,
        population,
        policy,
        &request.coefficients,
        request.prior.mapped()?,
        basis.latent_dimension(),
    )?;
    objective.draw_noise(request.seed, OPTIMIZATION_RUN, request.draws)?;
    let objective = objective;
    let mut start = FieldPosterior::prior(
        objective.field_dimension(),
        objective.effects_dimension(),
        population.subjects.len(),
    );
    if let Some(mean) = &request.field_start {
        if mean.len() != objective.field_dimension() || mean.iter().any(|v| !v.is_finite()) {
            return Err(MantraError::Validation(format!(
                "field_start must be {} finite numbers",
                objective.field_dimension()
            )));
        }
        start.global[..mean.len()].copy_from_slice(mean);
    }
    let mut psi = objective.conventional_start();
    let mut search = Search {
        objective: &objective,
        request,
        evaluations: 0,
        failed_trials: 0,
    };
    let mut population_converged = true;
    let from = if request.estimate_population {
        let config = FitConfig {
            max_iterations: request.population_iterations,
            gradient_tolerance: request.population_tolerance,
            ..FitConfig::default()
        };
        let mut envelope = Envelope {
            search: &mut search,
            last: None,
            start,
        };
        let found =
            minimize_by_line_search(&mut envelope, &psi, OptimizerKind::Bfgs, &config, None)?;
        psi = found.natural;
        population_converged = found.converged;
        envelope.last.map_or(envelope.start, |p| p.state)
    } else {
        start
    };
    let last = search.posterior(&psi, from)?;
    let (evaluations, failed_trials) = (search.evaluations, search.failed_trials);
    let bound = &last.bound;
    let divergence = bound.field_divergence + bound.effects_divergence;
    let fresh = fresh_bound(&objective, &psi, &last.state, request, divergence)?;
    let evidence = (request.evidence_draws > 0)
        .then(|| evidence(&objective, &psi, &last.state, request))
        .transpose()?;
    let names = crate::geometric_uncertainty::coordinate_labels_of(initial)?;
    let mean = &last.state.global[..objective.field_dimension()];
    Ok(FieldFit {
        objective: request.prior.objective().into(),
        estimator: match request.structured {
            true => STRUCTURED_GAUSSIAN_VI,
            false => MEAN_FIELD_GAUSSIAN_VI,
        }
        .into(),
        dynamics: DYNAMICS.into(),
        bound: bound.value(),
        observation: bound.observation,
        field_divergence: bound.field_divergence,
        effects_divergence: bound.effects_divergence,
        fresh,
        evidence,
        model: objective.plan_at(&psi, mean)?.model.clone(),
        conventional: (objective.conventional_coordinates().iter())
            .zip(&psi)
            .map(|(&c, v)| (names[c].clone(), *v))
            .collect(),
        population_gradient_norm: crate::bfgs::l2_norm(&bound.population_gradient),
        population_converged,
        stop: last.stop,
        converged: population_converged && last.stop == FieldStop::Stationary,
        steps: last.steps,
        evaluations,
        failed_trials,
        posterior: last.state,
    })
}

/// The bound on draws no step has read, with its standard error over them.
fn fresh_bound(
    objective: &FieldObjective<'_>,
    psi: &[f64],
    state: &FieldPosterior,
    request: &GlobalFieldRequest,
    divergence: f64,
) -> Result<FreshBound> {
    let ids: Vec<&str> = (objective.population.subjects.iter())
        .map(|s| s.subject.0.as_str())
        .collect();
    let draws: Vec<FieldDraw> = (0..request.evaluation_draws)
        .map(|k| state.draw(&ids, request.seed, EVALUATION_RUN, k))
        .collect();
    let values = objective.observation_values(psi, &draws)?;
    let mut failed = values.iter().flatten().filter_map(|v| v.as_ref().err());
    let first_failure = failed.next().cloned();
    let failed_draws = usize::from(first_failure.is_some()) + failed.count();
    let totals: Vec<f64> = (values.iter())
        .map(|of| of.iter().flatten().sum::<f64>())
        .collect();
    let n = totals.len() as f64;
    let mean = totals.iter().sum::<f64>() / n;
    let spread = totals.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    let whole = first_failure.is_none();
    Ok(FreshBound {
        draws: totals.len(),
        value: whole.then_some(mean + divergence),
        standard_error: (whole && n > 1.0).then(|| (spread / (n - 1.0) / n).sqrt()),
        failed_draws,
        first_failure,
    })
}

/// `-ln p(y)` by importance sampling: each field draw's likelihood is a product over the subjects
/// of an inner importance average over their own effects, which is unbiased, so the outer average
/// is an unbiased estimate of the evidence. Its logarithm is biased up by about half its variance.
fn evidence(
    objective: &FieldObjective<'_>,
    psi: &[f64],
    state: &FieldPosterior,
    request: &GlobalFieldRequest,
) -> Result<FieldEvidence> {
    let (m, q) = (objective.field_dimension(), objective.effects_dimension());
    let inner = request.evidence_effect_draws.max(1);
    let subjects = &objective.population.subjects;
    let half_log_two_pi_free = |v: &[f64]| 0.5 * v.iter().map(|x| x * x).sum::<f64>();
    let log_diagonal =
        |k: usize, p: &[f64]| -> f64 { (0..k).map(|i| p[k + i * (i + 1) / 2 + i]).sum() };
    let field_scale = log_diagonal(m, &state.global);
    let mut log_weights = Vec::with_capacity(request.evidence_draws);
    let mut failed_solves = 0;
    for outer in 0..request.evidence_draws {
        let stream = |id: &str, d: usize| {
            KeyedRng::new(request.seed, Some(EVIDENCE_RUN), outer, id, "importance")
                .sample_standard_normal_vector(d)
        };
        let e = stream("global_field:w", m);
        let w = FAMILY.draw(m, &state.global, &e);
        let shift: Vec<f64> = w.iter().zip(&state.global).map(|(w, m)| w - m).collect();
        // Each inner draw is one field with every subject's effects; the field is the same.
        let mut log_ratio = vec![Vec::with_capacity(inner); subjects.len()];
        let mut draws = vec![
            FieldDraw {
                w: w.clone(),
                effects: Vec::with_capacity(subjects.len()),
            };
            inner
        ];
        for (i, subject) in subjects.iter().enumerate() {
            let own = &state.subjects[i];
            let noise = stream(&subject.subject.0, q * inner);
            let scale = log_diagonal(q, &own.local);
            for (draw, e) in draws.iter_mut().zip(noise.chunks(q)) {
                let mut xi = FAMILY.draw(q, &own.local, e);
                for (x, by) in xi.iter_mut().zip(times(&own.coupling, &shift)) {
                    *x += by;
                }
                log_ratio[i].push(half_log_two_pi_free(e) + scale - half_log_two_pi_free(&xi));
                draw.effects.push(xi);
            }
        }
        let values = objective.observation_values(psi, &draws)?;
        let mut total = half_log_two_pi_free(&e) + field_scale - half_log_two_pi_free(&w);
        for (i, ratios) in log_ratio.iter().enumerate() {
            let terms: Vec<f64> = (ratios.iter().zip(&values))
                .map(|(r, of)| match &of[i] {
                    Ok(v) => r - v,
                    Err(_) => {
                        failed_solves += 1;
                        f64::NEG_INFINITY
                    }
                })
                .collect();
            total += log_mean_exp(&terms);
        }
        log_weights.push(total);
    }
    let n = log_weights.len() as f64;
    let log_mean = log_mean_exp(&log_weights);
    let shares: Vec<f64> = (log_weights.iter())
        .map(|w| math::exp(w - log_mean) / n)
        .collect();
    let effective = 1.0 / shares.iter().map(|s| s * s).sum::<f64>();
    let defined = log_mean.is_finite();
    Ok(FieldEvidence {
        estimator: FIELD_IMPORTANCE_EVIDENCE.into(),
        negative_log_evidence: defined.then_some(-log_mean),
        standard_error: defined.then(|| (1.0 / effective - 1.0 / n).max(0.0).sqrt()),
        draws: log_weights.len(),
        effect_draws: inner,
        effective_sample_size: if defined { effective } else { 0.0 },
        largest_weight_share: shares.iter().copied().fold(0.0, f64::max),
        failed_solves,
    })
}
