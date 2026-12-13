//! The catalog's line-search optimizers on a caller's own objective (issue #329,
//! `objective_line_search.rs`): what they reach, which evaluation decides a trial, the declared
//! stop test, and every refusal and stop by name.

use mantra_fit::objective_line_search::{minimize_by_line_search, ObjectiveLineSearchStop};
use mantra_fit::rtr_core::{ManifoldObjective, ObjectiveEvaluation};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_types::{MantraError, Result};

/// `0.5 x'Ax - b'x` with `A` ill-conditioned, its metric `A` when `with_metric`; counts full and
/// value-only evaluations. A full evaluation fails at every point with `x[0]` below
/// `full_fails_below`, a value-only one never does.
struct Quadratic {
    a: [[f64; 2]; 2],
    b: [f64; 2],
    with_metric: bool,
    value_only: bool,
    full_fails_below: f64,
    full: usize,
    trials: usize,
}

impl Quadratic {
    fn new(with_metric: bool, value_only: bool) -> Self {
        Self {
            a: [[100.0, 9.0], [9.0, 1.0]],
            b: [1.0, -2.0],
            with_metric,
            value_only,
            full_fails_below: f64::NEG_INFINITY,
            full: 0,
            trials: 0,
        }
    }
    fn value(&self, x: &[f64]) -> f64 {
        let ax = [
            self.a[0][0] * x[0] + self.a[0][1] * x[1],
            self.a[1][0] * x[0] + self.a[1][1] * x[1],
        ];
        0.5 * (x[0] * ax[0] + x[1] * ax[1]) - self.b[0] * x[0] - self.b[1] * x[1]
    }
    /// `A^-1 b`.
    fn minimizer(&self) -> [f64; 2] {
        let det = self.a[0][0] * self.a[1][1] - self.a[0][1] * self.a[1][0];
        [
            (self.a[1][1] * self.b[0] - self.a[0][1] * self.b[1]) / det,
            (self.a[0][0] * self.b[1] - self.a[1][0] * self.b[0]) / det,
        ]
    }
}

impl ManifoldObjective for Quadratic {
    fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
        self.full += 1;
        if x[0] < self.full_fails_below {
            return Err(MantraError::Numerical("the full evaluation failed".into()));
        }
        let gradient = vec![
            self.a[0][0] * x[0] + self.a[0][1] * x[1] - self.b[0],
            self.a[1][0] * x[0] + self.a[1][1] * x[1] - self.b[1],
        ];
        let a: Vec<Vec<f64>> = self.a.iter().map(|row| row.to_vec()).collect();
        Ok(ObjectiveEvaluation {
            value: Some(self.value(x)),
            feasible: true,
            gradient,
            hessian: Some(a.clone()),
            metric: self.with_metric.then_some(a),
            note: None,
        })
    }
    fn trial_value(&mut self, x: &[f64]) -> Option<Result<f64>> {
        self.value_only.then(|| {
            self.trials += 1;
            Ok(self.value(x))
        })
    }
}

fn config(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        gradient_tolerance: 1e-10,
        ..FitConfig::default()
    }
}

/// Each line-search optimizer reaches the quadratic's minimizer, `fisher` in one step: its
/// direction `-A^-1 g` is the Newton step under the objective's own metric.
#[test]
fn each_line_search_optimizer_reaches_the_minimizer() {
    for optimizer in [
        OptimizerKind::Fisher,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Rbfgs,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Euclidean,
    ] {
        let mut objective = Quadratic::new(true, false);
        let target = objective.minimizer();
        let result =
            minimize_by_line_search(&mut objective, &[3.0, 4.0], optimizer, &config(5000), None)
                .unwrap();
        // Steepest descent zigzags across the ill-conditioned valley until its decrease is
        // below rounding, and then stops by name with no step.
        let (stops, within) = if optimizer == OptimizerKind::Euclidean {
            (
                [
                    ObjectiveLineSearchStop::NoStep,
                    ObjectiveLineSearchStop::GradientTolerance,
                ]
                .contains(&result.stop),
                1e-5,
            )
        } else {
            (result.converged, 1e-6)
        };
        assert!(stops, "{optimizer:?}: {:?}", result.stop);
        for (x, t) in result.natural.iter().zip(target) {
            assert!(
                (x - t).abs() < within,
                "{optimizer:?}: {:?}",
                result.natural
            );
        }
        if optimizer == OptimizerKind::Fisher {
            let steps = result.iterations.iter().filter(|i| i.step > 0.0).count();
            assert_eq!(steps, 1, "{:?}", result.iterations);
        }
    }
}

/// A trial is decided on the value-only evaluation where the objective has one, and only the start
/// and each accepted point are evaluated in full; without one every trial is evaluated in full.
#[test]
fn trials_are_decided_on_the_value_only_evaluation() {
    let mut objective = Quadratic::new(true, true);
    let result = minimize_by_line_search(
        &mut objective,
        &[3.0, 4.0],
        OptimizerKind::Bfgs,
        &config(200),
        None,
    )
    .unwrap();
    assert!(result.converged);
    let accepted = result.iterations.iter().filter(|i| i.step > 0.0).count();
    assert_eq!(objective.full, 1 + accepted);
    assert!(objective.trials > accepted, "{}", objective.trials);

    let mut full_only = Quadratic::new(true, false);
    minimize_by_line_search(
        &mut full_only,
        &[3.0, 4.0],
        OptimizerKind::Bfgs,
        &config(200),
        None,
    )
    .unwrap();
    assert_eq!(full_only.trials, 0);
    assert!(full_only.full > 1 + accepted);
}

/// The declared predicted-decrease test reads `g' G^-1 g / 2` under the objective's metric,
/// whatever norm the optimizer steps in: above it at the start, `lbfgs` stops before any step.
#[test]
fn the_declared_stop_reads_the_metric_gradient_norm() {
    let start = [3.0, 4.0];
    let mut objective = Quadratic::new(true, false);
    let natural_gradient_norm_squared = {
        // g' A^-1 g = (x - x*)' A (x - x*), twice the value above the minimum.
        let at = objective.value(&start);
        let min = objective.value(&objective.minimizer());
        2.0 * (at - min)
    };
    let half = 0.5 * natural_gradient_norm_squared;
    let stopped = minimize_by_line_search(
        &mut objective,
        &start,
        OptimizerKind::Lbfgs,
        &config(200),
        Some(1.01 * half),
    )
    .unwrap();
    assert!(stopped.converged);
    assert_eq!(stopped.stop, ObjectiveLineSearchStop::GradientTolerance);
    assert_eq!(stopped.iterations.len(), 1);
    assert_eq!(stopped.natural, start);
    let norm = stopped.metric_gradient_norm;
    assert!((norm * norm / natural_gradient_norm_squared - 1.0).abs() < 1e-12);

    let stepped = minimize_by_line_search(
        &mut Quadratic::new(true, false),
        &start,
        OptimizerKind::Lbfgs,
        &config(200),
        Some(0.99 * half),
    )
    .unwrap();
    assert!(stepped.iterations[0].step > 0.0);
    assert!(0.5 * stepped.metric_gradient_norm.powi(2) < 0.99 * half);
}

/// The budget ends a fit unconverged by name.
#[test]
fn the_budget_ends_a_fit_unconverged() {
    let result = minimize_by_line_search(
        &mut Quadratic::new(true, false),
        &[3.0, 4.0],
        OptimizerKind::Euclidean,
        &config(2),
        None,
    )
    .unwrap();
    assert!(!result.converged);
    assert_eq!(result.stop, ObjectiveLineSearchStop::MaxIterations);
    assert_eq!(result.iterations.len(), 2);
}

/// A point accepted on its value whose full evaluation fails ends the fit at the point before it,
/// named, never adopted without its derivatives.
#[test]
fn an_accepted_point_without_derivatives_ends_the_fit_where_it_was() {
    let mut objective = Quadratic::new(true, true);
    objective.full_fails_below = 2.5;
    let start = [3.0, 4.0];
    let result = minimize_by_line_search(
        &mut objective,
        &start,
        OptimizerKind::Fisher,
        &config(50),
        None,
    )
    .unwrap();
    assert!(!result.converged);
    assert_eq!(result.stop, ObjectiveLineSearchStop::StoppedAtAcceptedPoint);
    assert_eq!(result.natural, start);
    assert_eq!(result.value, objective.value(&start));
    assert!(result.iterations[0]
        .rejection_detail
        .as_deref()
        .is_some_and(|d| d.contains("full evaluation failed")));
}

/// `rtr` and any optimizer that is not a line search are refused by name; an optimizer that reads
/// the metric refuses an objective that supplies none; a start with no derivatives is an error.
#[test]
fn refusals_are_named() {
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::JointSimultaneous] {
        let error = minimize_by_line_search(
            &mut Quadratic::new(true, false),
            &[3.0, 4.0],
            optimizer,
            &config(10),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(optimizer.name()), "{error}");
    }
    for optimizer in [
        OptimizerKind::Fisher,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Rbfgs,
    ] {
        let error = minimize_by_line_search(
            &mut Quadratic::new(false, false),
            &[3.0, 4.0],
            optimizer,
            &config(10),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("supplies none"), "{optimizer:?}: {error}");
    }
    // Without a metric, `bfgs` reads none and runs.
    assert!(
        minimize_by_line_search(
            &mut Quadratic::new(false, false),
            &[3.0, 4.0],
            OptimizerKind::Bfgs,
            &config(200),
            None,
        )
        .unwrap()
        .converged
    );
    let mut failing = Quadratic::new(true, false);
    failing.full_fails_below = 10.0;
    assert!(minimize_by_line_search(
        &mut failing,
        &[3.0, 4.0],
        OptimizerKind::Bfgs,
        &config(10),
        None
    )
    .is_err());
}
