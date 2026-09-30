//! Multi-start Riemannian optimization of the D-criterion over the ordered-simplex chart, the
//! independent grid comparator, and the gradient step study (issue #45).

use std::cell::Cell;

use mantra_engine::rng::KeyedRng;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreReason,
};
use mantra_manifolds::{
    ManifoldFactor, OrderedSimplexPoint, ProductManifold, ProductPoint, ProductPointFactor,
};
use mantra_types::Result;

use super::report::{
    ComparatorSearch, GradientAtStep, GradientStepStudy, OptimizationReport, StartResult,
};
use super::request::{ComparatorSpec, OptimizerSpec};
use super::schedule::{boundary_diagnostics, fd_gradient, fd_hessian, safe_step, Evaluator};

/// `-Phi_D` over schedule times, with a finite-difference gradient and Hessian model. The
/// chart's exact Jacobian and curvature are applied by the trust-region core, not here.
struct Objective<'a, 'b> {
    eval: &'a Evaluator<'b>,
    spec: &'a OptimizerSpec,
    evaluations: Cell<usize>,
    failures: Cell<usize>,
}

impl ManifoldObjective for Objective<'_, '_> {
    fn evaluate(&mut self, times: &[f64]) -> Result<ObjectiveEvaluation> {
        let max_time = self.eval.materializer.max_time();
        let count = |n: usize| self.evaluations.set(self.evaluations.get() + n);
        let k = times.len();
        let center = self.eval.evaluate(times);
        count(1);
        let Some(value) = center.log_det else {
            self.failures.set(self.failures.get() + 1);
            return Ok(ObjectiveEvaluation {
                value: None,
                feasible: true,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: center.message,
            });
        };
        let g_step = safe_step(times, max_time, self.spec.gradient_step);
        let h_step = safe_step(times, max_time, self.spec.hessian_step);
        count(2 * k);
        let gradient = fd_gradient(self.eval, times, g_step);
        count(2 * k * k + 2 * k);
        let hessian = fd_hessian(self.eval, times, h_step, value);
        match (gradient, hessian) {
            (Some(g), Some(h)) => Ok(ObjectiveEvaluation {
                value: Some(-value),
                feasible: true,
                gradient: g.iter().map(|v| -v).collect(),
                hessian: Some(h.iter().map(|r| r.iter().map(|v| -v).collect()).collect()),
                metric: None,
                note: None,
            }),
            _ => Ok(ObjectiveEvaluation {
                value: Some(-value),
                feasible: true,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some("a finite-difference stencil point is not evaluable".into()),
            }),
        }
    }
}

fn manifold(k: usize, max_time: f64) -> ProductManifold {
    ProductManifold::new(vec![ManifoldFactor::OrderedSimplex { max_time, count: k }])
}

fn start_schedules(
    k: usize,
    max_time: f64,
    baseline: &[f64],
    spec: &OptimizerSpec,
) -> Vec<(String, Vec<f64>)> {
    let mut starts = vec![("baseline".to_string(), baseline.to_vec())];
    starts.push((
        "equal_spacing".to_string(),
        (1..=k)
            .map(|j| max_time * j as f64 / (k + 1) as f64)
            .collect(),
    ));
    for i in 2..spec.starts.max(2) {
        let mut rng = KeyedRng::new(spec.seed, None, i, "design", "start");
        let xi: Vec<f64> = (0..k)
            .map(|_| spec.start_spread * rng.sample_standard_normal())
            .collect();
        let times = OrderedSimplexPoint::from_coordinates(k, max_time, &xi)
            .map(|p| p.times)
            .unwrap_or_else(|_| baseline.to_vec());
        starts.push((format!("random_{}", i - 1), times));
    }
    starts.truncate(spec.starts.max(1));
    starts
}

pub fn optimize(
    eval: &Evaluator<'_>,
    baseline: &[f64],
    spec: &OptimizerSpec,
) -> Result<OptimizationReport> {
    let max_time = eval.materializer.max_time();
    let k = eval.materializer.count();
    let manifold = manifold(k, max_time);
    let config = RtrCoreConfig {
        max_iterations: spec.max_iterations,
        gradient_tolerance: spec.gradient_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let mut starts = Vec::new();
    let (mut total, mut failed) = (0, 0);
    for (index, (label, start_times)) in start_schedules(k, max_time, baseline, spec)
        .into_iter()
        .enumerate()
    {
        let start_value = eval.value(&start_times);
        let point = ProductPoint {
            factors: vec![ProductPointFactor::OrderedSimplex(
                OrderedSimplexPoint::new(start_times.clone(), max_time)?,
            )],
        };
        let mut objective = Objective {
            eval,
            spec,
            evaluations: Cell::new(0),
            failures: Cell::new(0),
        };
        let outcome = minimize_on_manifold(&manifold, &mut objective, &point, &config);
        total += objective.evaluations.get();
        failed += objective.failures.get();
        starts.push(match outcome {
            Ok(result) => {
                let final_times = result.natural.clone();
                StartResult {
                    index,
                    label,
                    start_fingerprint: eval.fingerprint(&start_times),
                    start_times,
                    start_log_det: start_value,
                    final_log_det: eval.value(&final_times),
                    final_fingerprint: eval.fingerprint(&final_times),
                    boundary_margin: OrderedSimplexPoint::new(final_times.clone(), max_time)
                        .map(|p| p.boundary_margin())
                        .unwrap_or(f64::NAN),
                    boundary: boundary_diagnostics(
                        eval,
                        &final_times,
                        safe_step(&final_times, max_time, spec.gradient_step),
                    ),
                    final_times,
                    converged: result.converged
                        && matches!(
                            result.reason,
                            RtrCoreReason::GradientTolerance | RtrCoreReason::ObjectivePlateau
                        ),
                    reason: format!("{:?}", result.reason),
                    gradient_norm: result.gradient_norm,
                    optimizer_evaluations: result.evaluations,
                    criterion_evaluations: objective.evaluations.get(),
                    trace: result.iterations,
                    failure: result.detail,
                }
            }
            Err(error) => StartResult {
                index,
                label,
                start_times: start_times.clone(),
                start_log_det: start_value,
                start_fingerprint: eval.fingerprint(&start_times),
                final_fingerprint: eval.fingerprint(&start_times),
                final_times: start_times,
                final_log_det: start_value,
                converged: false,
                reason: "error".into(),
                gradient_norm: f64::NAN,
                optimizer_evaluations: 0,
                criterion_evaluations: objective.evaluations.get(),
                boundary_margin: f64::NAN,
                boundary: None,
                trace: Vec::new(),
                failure: Some(error.to_string()),
            },
        });
    }
    Ok(OptimizationReport {
        starts,
        criterion_evaluations: total,
        not_evaluable_evaluations: failed,
    })
}

/// Exhaustive search over all `K`-subsets of `grid_points` equally spaced interior times.
pub fn grid_comparator(eval: &Evaluator<'_>, spec: &ComparatorSpec) -> ComparatorSearch {
    let max_time = eval.materializer.max_time();
    let k = eval.materializer.count();
    let n = spec.grid_points;
    let axis: Vec<f64> = (1..=n)
        .map(|i| max_time * i as f64 / (n + 1) as f64)
        .collect();
    let (mut evaluations, mut bad) = (0, 0);
    let mut best: (Option<f64>, Vec<f64>) = (None, Vec::new());
    let mut chosen = Vec::with_capacity(k);
    fn walk(
        axis: &[f64],
        start: usize,
        k: usize,
        chosen: &mut Vec<usize>,
        visit: &mut dyn FnMut(&[usize]),
    ) {
        if chosen.len() == k {
            visit(chosen);
            return;
        }
        for i in start..axis.len() {
            chosen.push(i);
            walk(axis, i + 1, k, chosen, visit);
            chosen.pop();
        }
    }
    walk(&axis, 0, k, &mut chosen, &mut |indices| {
        let times: Vec<f64> = indices.iter().map(|&i| axis[i]).collect();
        evaluations += 1;
        match eval.value(&times) {
            Some(v) if best.0.is_none_or(|b| v > b) => best = (Some(v), times),
            Some(_) => {}
            None => bad += 1,
        }
    });
    ComparatorSearch {
        grid_points: n,
        grid_times: axis,
        evaluations,
        not_evaluable: bad,
        best_fingerprint: eval.fingerprint(&best.1),
        best_times: best.1,
        best_log_det: best.0,
        selected_minus_best: None,
    }
}

/// The finite-difference gradient at a schedule over a ladder of step fractions.
pub fn gradient_step_study(eval: &Evaluator<'_>, at: &str, times: &[f64]) -> GradientStepStudy {
    let max_time = eval.materializer.max_time();
    let fractions = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];
    let steps: Vec<GradientAtStep> = fractions
        .iter()
        .map(|&fraction| {
            let step_used = safe_step(times, max_time, fraction);
            GradientAtStep {
                fraction,
                step_used,
                gradient: fd_gradient(eval, times, step_used),
            }
        })
        .collect();
    let plateau: Vec<&Vec<f64>> = steps
        .iter()
        .filter(|s| s.fraction <= 1e-3)
        .filter_map(|s| s.gradient.as_ref())
        .collect();
    let plateau_max_difference = (plateau.len() > 1).then(|| {
        plateau
            .windows(2)
            .flat_map(|w| w[0].iter().zip(w[1].iter()).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max)
    });
    GradientStepStudy {
        at: at.to_string(),
        times: times.to_vec(),
        steps,
        plateau_max_difference,
    }
}
