//! Quasi-Newton optimizers (dense BFGS and limited-memory L-BFGS with Powell damping)
//! on the unconstrained product-manifold coordinates.

#![allow(clippy::needless_range_loop)]

use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::line_search::{armijo_backtrack, LineSearchPolicy};
use crate::run_context::FitRunContext;
use crate::{read_coordinates, validate_eta_predictor_backend, FitConfig, FitIteration, FitResult};
use crate::{OptimizerFamily, OptimizerKind, PlateauObjective};
use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

/// Whether `entry_point`, a fitter's name as `FitConfig::validate_for` is given it, is one of the
/// two quasi-Newton fitters: the ones that read a block schedule (issue #177).
pub(crate) fn is_quasi_newton(entry_point: &str) -> bool {
    [OptimizerKind::Bfgs, OptimizerKind::Lbfgs]
        .iter()
        .any(|kind| kind.spec().entry_point == entry_point)
        || QUASI_NEWTON_METHODS.contains(&entry_point)
}

const QUASI_NEWTON_METHODS: [&str; 2] = [
    "damped_bfgs_product_manifold",
    "damped_lbfgs_product_manifold",
];

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub fn mat_vec(mat: &[Vec<f64>], vec: &[f64]) -> Vec<f64> {
    mat.iter().map(|row| dot(row, vec)).collect()
}

pub fn eye(dim: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; dim]; dim];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub fn axpy_add(x: &[f64], p: &[f64], alpha: f64) -> Vec<f64> {
    x.iter().zip(p).map(|(xi, pi)| xi + alpha * pi).collect()
}

pub fn update_b(b: &[Vec<f64>], bs: &[f64], s_bs: f64, r: &[f64], s_r: f64) -> Vec<Vec<f64>> {
    let dim = b.len();
    let mut next = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            let term1 = (bs[i] * bs[j]) / s_bs;
            let term2 = (r[i] * r[j]) / s_r;
            next[i][j] = b[i][j] - term1 + term2;
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let avg = 0.5 * (next[i][j] + next[j][i]);
            next[i][j] = avg;
            next[j][i] = avg;
        }
    }
    next
}

pub fn update_h(h: &[Vec<f64>], s: &[f64], r: &[f64], rho: f64) -> Vec<Vec<f64>> {
    let dim = h.len();
    let hr = mat_vec(h, r);
    let mut w = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            w[i][j] = h[i][j] - rho * hr[i] * s[j];
        }
    }
    let mut rt_w = vec![0.0; dim];
    for j in 0..dim {
        for k in 0..dim {
            rt_w[j] += r[k] * w[k][j];
        }
    }
    let mut next = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            next[i][j] = w[i][j] - rho * s[i] * rt_w[j] + rho * s[i] * s[j];
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let avg = 0.5 * (next[i][j] + next[j][i]);
            next[i][j] = avg;
            next[j][i] = avg;
        }
    }
    next
}

pub fn compute_lbfgs_direction(g: &[f64], history: &[(Vec<f64>, Vec<f64>, f64)]) -> Vec<f64> {
    if history.is_empty() {
        return g.iter().map(|v| -v).collect();
    }
    let m = history.len();
    let mut q = g.to_vec();
    let mut alphas = vec![0.0; m];

    // First loop: from newest to oldest
    for i in (0..m).rev() {
        let (s, r, rho) = &history[i];
        let alpha = rho * dot(s, &q);
        alphas[i] = alpha;
        for j in 0..q.len() {
            q[j] -= alpha * r[j];
        }
    }

    // Initial scaling: gamma = (s_{k-1}^T r_{k-1}) / (r_{k-1}^T r_{k-1})
    let (s_last, r_last, _) = &history[m - 1];
    let gamma = dot(s_last, r_last) / dot(r_last, r_last).max(1e-12);
    let mut res: Vec<f64> = q.iter().map(|v| gamma * v).collect();

    // Second loop: from oldest to newest
    for i in 0..m {
        let (s, r, rho) = &history[i];
        let beta = rho * dot(r, &res);
        let diff = alphas[i] - beta;
        for j in 0..res.len() {
            res[j] += diff * s[j];
        }
    }

    // res is H_k * g_k, so descent direction is -res
    res.iter().map(|v| -v).collect()
}

/// The curvature state of a Euclidean quasi-Newton optimizer: a dense Powell-damped BFGS pair
/// (inverse Hessian `h`, Hessian `b`) or a limited-memory L-BFGS history. Shared by the
/// single-level loop below and the structured line search (issue #314), so both take the same
/// steps from the same gradients.
///
/// Until the state holds a curvature pair it knows nothing of the objective's scale, so its
/// direction is the gradient scaled to at most unit length in the chart, `-g / max(|g|, 1)`, as the
/// `euclidean` optimizer's is (issue #331): an unscaled `-g` made the first trial as long as the
/// gradient, 376 chart units on a group-level `generic_ode` plan, where one evaluation did not end
/// in 20 minutes. The dense state's first pair then sets the identity's scale, `H0 = (s'y / y'y) I`
/// (Nocedal and Wright, eq. 6.20), which the limited-memory one applies at every direction.
pub(crate) enum QuasiNewton {
    Dense {
        h: Vec<Vec<f64>>,
        b: Vec<Vec<f64>>,
        /// Whether a curvature pair has been taken (and the identity scaled by it).
        curved: bool,
    },
    Limited {
        history: Vec<(Vec<f64>, Vec<f64>, f64)>,
        capacity: usize,
    },
}

impl QuasiNewton {
    /// A fresh state over `dim` coordinates: dense BFGS from the identity, or an empty L-BFGS
    /// history of at most `limited` pairs.
    pub(crate) fn new(dim: usize, limited: Option<usize>) -> Self {
        match limited {
            Some(capacity) => Self::Limited {
                history: Vec::new(),
                capacity,
            },
            None => Self::Dense {
                h: eye(dim),
                b: eye(dim),
                curved: false,
            },
        }
    }

    /// Whether the state holds a curvature pair.
    fn is_curved(&self) -> bool {
        match self {
            Self::Dense { curved, .. } => *curved,
            Self::Limited { history, .. } => !history.is_empty(),
        }
    }

    /// The step direction `p` at gradient `g` and `g . p`: the gradient scaled to at most unit
    /// length before the first curvature pair (see the type's doc), and the steepest-descent
    /// direction where the quasi-Newton one is not a descent direction.
    pub(crate) fn direction(&self, g: &[f64]) -> (Vec<f64>, f64) {
        if !self.is_curved() {
            let scale = l2_norm(g).max(1.0);
            let p: Vec<f64> = g.iter().map(|v| -v / scale).collect();
            let g_dot_p = dot(g, &p);
            return (p, g_dot_p);
        }
        let p: Vec<f64> = match self {
            Self::Limited { history, .. } => compute_lbfgs_direction(g, history),
            Self::Dense { h, .. } => mat_vec(h, g).iter().map(|v| -v).collect(),
        };
        let g_dot_p = dot(g, &p);
        if g_dot_p >= 0.0 {
            let fallback: Vec<f64> = g.iter().map(|v| -v).collect();
            let fallback_dot = dot(g, &fallback);
            (fallback, fallback_dot)
        } else {
            (p, g_dot_p)
        }
    }

    /// The Powell-damped update from the step `s` and the gradient change `y` over it.
    pub(crate) fn update(&mut self, s_k: Vec<f64>, y_k: Vec<f64>) {
        let s_dot_y = dot(&s_k, &y_k);
        let s_norm_sq = dot(&s_k, &s_k);
        if s_norm_sq <= 1e-20 {
            return;
        }
        match self {
            Self::Limited { history, capacity } => {
                let r_k = if s_dot_y > 1e-8 {
                    y_k
                } else {
                    let theta = 0.8 * s_norm_sq / (s_norm_sq - s_dot_y);
                    y_k.iter()
                        .zip(&s_k)
                        .map(|(y, s)| theta * y + (1.0 - theta) * s)
                        .collect()
                };
                let s_dot_r = dot(&s_k, &r_k);
                if s_dot_r > 1e-12 {
                    if history.len() >= *capacity {
                        history.remove(0);
                    }
                    history.push((s_k, r_k, 1.0 / s_dot_r));
                }
            }
            Self::Dense { h, b, curved } => {
                if !*curved {
                    // Nocedal and Wright, eq. 6.20: the identity the first update starts from takes
                    // the scale the first pair measured. A pair without positive curvature measures
                    // no scale, so it is not taken and the next direction is the scaled gradient
                    // again.
                    let y_dot_y = dot(&y_k, &y_k);
                    if s_dot_y <= 0.0 || y_dot_y <= 0.0 {
                        return;
                    }
                    let gamma = s_dot_y / y_dot_y;
                    for (i, (h_row, b_row)) in h.iter_mut().zip(b.iter_mut()).enumerate() {
                        h_row.iter_mut().for_each(|value| *value = 0.0);
                        b_row.iter_mut().for_each(|value| *value = 0.0);
                        h_row[i] = gamma;
                        b_row[i] = 1.0 / gamma;
                    }
                    *curved = true;
                }
                let bs = mat_vec(b, &s_k);
                let s_dot_bs = dot(&s_k, &bs);
                let r_k = if s_dot_y >= 0.2 * s_dot_bs {
                    y_k
                } else {
                    let th = (0.8 * s_dot_bs) / (s_dot_bs - s_dot_y).max(1e-12);
                    y_k.iter()
                        .zip(&bs)
                        .map(|(y, b)| th * y + (1.0 - th) * b)
                        .collect()
                };
                let s_dot_r = dot(&s_k, &r_k);
                if s_dot_r > 1e-12 && s_dot_bs > 1e-12 {
                    *b = update_b(b, &bs, s_dot_bs, &r_k, s_dot_r);
                    let rho = 1.0 / s_dot_r;
                    *h = update_h(h, &s_k, &r_k, rho);
                }
            }
        }
    }
}

/// Runs quasi-Newton optimization (either dense BFGS or limited-memory L-BFGS with Powell damping).
pub(crate) fn run_quasi_newton(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    method: (&str, &str),
    is_limited_memory: bool,
    history_size: usize,
) -> Result<FitResult> {
    validate_eta_predictor_backend(policy)?;
    config.validate_for(OptimizerFamily::LineSearch, method.0)?;
    let line_search = LineSearchPolicy::QUASI_NEWTON.declared(&config.stopping);
    let run = FitRunContext::start(initial, population, policy, config)?;
    let mut driver = crate::episode::LineSearchDriver {
        run,
        episode: |run: &mut FitRunContext<'_>, budget: usize| {
            quasi_newton_episode(run, budget, &line_search, is_limited_memory, history_size)
        },
    };
    let driven = crate::saddle_audit::drive(&mut driver)?;
    crate::saddle_audit::finish(driver.run, method, driven)
}

/// One episode of [`run_quasi_newton`] from the run's current point, with a fresh quasi-Newton
/// state (no curvature pair, so its first step is the gradient scaled to at most unit length).
fn quasi_newton_episode(
    run: &mut FitRunContext<'_>,
    budget: usize,
    line_search: &LineSearchPolicy,
    is_limited_memory: bool,
    history_size: usize,
) -> Result<EpisodeEnd> {
    let config = run.config;
    let coordinates = read_coordinates(&run.model)?;
    let mut x_k = coordinates.to_vec();
    let dim = x_k.len();

    let fresh = || QuasiNewton::new(dim, is_limited_memory.then_some(history_size));
    let mut quasi_newton = fresh();
    // Issue #177: a declared alternating schedule keeps one state per block.
    let mut turns = config
        .block_schedule
        .map(|schedule| crate::block_schedule::Turns::new(schedule, &run.model, dim, fresh))
        .transpose()?;

    // Issue #138: `run.gradient` records this (already-accepted) point's mode sensitivity for the
    // first outer iteration's line-search trials below, as in `run_descent`. At a point the
    // saddle audit accepted (issue #286) a gradient that cannot be computed ends the fit there.
    let mut g_k = match run.gradient(&coordinates) {
        Ok(gradient) => gradient.to_vec(),
        Err(error) if run.is_resumed() => {
            run.stop_at_accepted_point(None, &error);
            return Ok(EpisodeEnd::new(
                false,
                None,
                EpisodeStop::StoppedAtAcceptedPoint,
            ));
        }
        Err(error) => return Err(error),
    };
    let mut norm = l2_norm(&g_k);

    for iteration in 0..budget {
        crate::run_context::attempt_started();
        if norm < config.gradient_tolerance {
            run.push(FitIteration {
                iteration,
                objective: run.objective,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            return Ok(EpisodeEnd::new(true, None, EpisodeStop::Gradient));
        }
        if run.stops_on_a_nearly_singular_block(iteration, norm) {
            return Ok(EpisodeEnd::new(
                false,
                None,
                EpisodeStop::ConditionalHessianStop,
            ));
        }

        // Descent direction p_k such that the candidate is x_k + alpha * p_k
        let (p_k, g_dot_p) = match &turns {
            Some(turns) => turns.direction(&g_k),
            None => quasi_newton.direction(&g_k),
        };

        // Backtracking line search with Armijo condition
        let search = armijo_backtrack(run, line_search, config.initial_step, g_dot_p, |alpha| {
            let mut candidate_x = axpy_add(&x_k, &p_k, alpha);
            crate::canonicalize_fixed_coordinates(&run.model, &mut candidate_x);
            let residual = coordinates
                .layout()
                .range(crate::ParameterBlockKind::Residual);
            crate::chart::canonicalize_residual_coordinates(&run.model, &mut candidate_x[residual]);
            (coordinates.with_vec(&candidate_x), candidate_x)
        });

        run.push(FitIteration {
            iteration,
            objective: run.objective,
            gradient_norm: norm,
            step: search.step(),
            ..Default::default()
        });

        if let Some(step) = search.accepted {
            let (next, next_coords, next_x) = (step.trial, step.coordinates, step.point);
            run.cache.record_from_population(&next.evaluation);
            // Before the plateau exit below, so the accepted evaluation's failed subjects are
            // recorded on every way out of the loop.
            run.record_failures_and_refresh_population(&next.evaluation);
            let (current_common_obj, cand_common_obj) = run.common_subject_objectives(&next);
            let diff = (current_common_obj - cand_common_obj).abs();
            let objective_bound = match config
                .stopping
                .plateau_objective
                .resolve(PlateauObjective::Relative)
            {
                PlateauObjective::Absolute => config.objective_tolerance,
                _ => config.objective_tolerance * (1.0 + current_common_obj.abs()),
            };
            if diff <= objective_bound
                && norm < config.gradient_tolerance * config.plateau_gradient_multiplier
            {
                // The accepted point is the current one, objective and evaluation included (the
                // run's finish re-evaluates the model either way; a saddle audit reads them).
                run.set_point(next);
                return Ok(EpisodeEnd::new(true, None, EpisodeStop::Plateau));
            }

            let s_k: Vec<f64> = next_x.iter().zip(&x_k).map(|(nx, x)| nx - x).collect();
            // Issue #138: `next_coords` is the newly accepted base — its sensitivity is recorded
            // for the *next* outer iteration's line-search trials.
            // Issue #270: a gradient that cannot be computed at the point just accepted ends the
            // fit there, with the step kept and the reason in the report.
            let next_g = match run.gradient_at(&next.model, &next_coords) {
                Ok(gradient) => gradient.to_vec(),
                Err(error) => {
                    run.stop_at_accepted_point(Some(next), &error);
                    return Ok(EpisodeEnd::new(
                        false,
                        None,
                        EpisodeStop::StoppedAtAcceptedPoint,
                    ));
                }
            };
            let y_k: Vec<f64> = next_g.iter().zip(&g_k).map(|(ng, g)| ng - g).collect();
            match &mut turns {
                Some(turns) => turns.accepted(s_k, &y_k),
                None => quasi_newton.update(s_k, y_k),
            }

            run.set_point(next);
            x_k = next_x;
            g_k = next_g;
            norm = l2_norm(&g_k);
        } else {
            if turns.as_mut().is_some_and(|turns| turns.pass_when_stuck()) {
                continue;
            }
            if search.stopped_without_step(config, norm) {
                return Ok(EpisodeEnd::new(
                    true,
                    Some(crate::acceptance::ResolutionStop::LineSearch),
                    EpisodeStop::NoiseFloor,
                ));
            }
            return Ok(EpisodeEnd::new(false, None, EpisodeStop::NoStep));
        }
    }
    Ok(EpisodeEnd::new(false, None, EpisodeStop::Budget))
}

/// Fits a population model using dense Euclidean BFGS with Powell damping
/// on the unconstrained product-manifold coordinates.
pub fn fit_bfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: `run_quasi_newton`/`full_gradient` already carry a Subject-level
    // residual-effect binding's correct gradient (phase 4a's engine work); the BFGS curvature
    // approximation is built entirely from gradient history, not any separate residual-aware
    // machinery of its own.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Bfgs.spec().entry_point)?;
    crate::validate_fixed_effect_metric(OptimizerKind::Bfgs.spec().entry_point, config)?;
    run_quasi_newton(
        initial,
        population,
        policy,
        config,
        (
            QUASI_NEWTON_METHODS[0],
            "Euclidean quasi-Newton (Powell-damped dense BFGS in unconstrained product-manifold coordinates)",
        ),
        false,
        0,
    )
}

/// Fits a population model using limited-memory Euclidean L-BFGS with Powell damping
/// on the unconstrained product-manifold coordinates.
pub fn fit_lbfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: same reasoning as `fit_bfgs` — the limited-memory curvature
    // approximation is built entirely from gradient history.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Lbfgs.spec().entry_point)?;
    crate::validate_fixed_effect_metric(OptimizerKind::Lbfgs.spec().entry_point, config)?;
    run_quasi_newton(
        initial,
        population,
        policy,
        config,
        (
            QUASI_NEWTON_METHODS[1],
            "Euclidean quasi-Newton (Powell-damped limited-memory L-BFGS, m=10, in unconstrained product-manifold coordinates)",
        ),
        true,
        10,
    )
}
