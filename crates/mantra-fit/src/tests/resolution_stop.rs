//! Issue #34: the trust region's stop at the objective's resolution. A base evaluated at
//! warm-started conditional modes can sit below a fresh evaluation of the same point by more than
//! the decrease the model predicts near an optimum; every trial was then refused until the
//! iteration cap. These hold each rule of `run_trust_region` against a toy whose evaluations are
//! offset the way a mode tolerance offsets them.

use crate::rtr::DenseHessianAction;
use crate::trust_region::{run_trust_region, TrustRegionProblem};
use crate::*;
use mantra_manifolds::MatrixFreeOperator;
use mantra_types::Result;

/// `f(x) = x^2 / 2` under the identity metric with the exact Hessian. A trial is evaluated
/// without offset. The base starts `warm_bias` below its value, as a warm-started evaluation can;
/// a fresh evaluation of it (when `can_reevaluate`) sits `fresh_bias` below.
struct Offset {
    point: Vec<f64>,
    gradient: Vec<f64>,
    base_objective: f64,
    fresh_bias: f64,
    can_reevaluate: bool,
    reevaluations: usize,
    one: Vec<Vec<f64>>,
    trace: Vec<FitIteration>,
}

impl Offset {
    fn new(start: f64, warm_bias: f64, fresh_bias: f64, can_reevaluate: bool) -> Self {
        Self {
            point: vec![start],
            gradient: vec![start],
            base_objective: 0.5 * start * start - warm_bias,
            fresh_bias,
            can_reevaluate,
            reevaluations: 0,
            one: vec![vec![1.0]],
            trace: Vec::new(),
        }
    }
}

impl TrustRegionProblem for Offset {
    type Candidate = Vec<f64>;

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.base_objective
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.one
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.one
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(DenseHessianAction { h_euc: &self.one })
    }
    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Vec<f64>> {
        Ok(candidate_point)
    }
    fn actual_reduction(&self, candidate: &Vec<f64>) -> Option<f64> {
        Some(self.base_objective - 0.5 * candidate[0] * candidate[0])
    }
    fn commit(&mut self, candidate: Vec<f64>, _iteration: usize) -> Result<()> {
        self.base_objective = 0.5 * candidate[0] * candidate[0];
        self.gradient = candidate.clone();
        self.point = candidate;
        Ok(())
    }
    fn record(&mut self, entry: FitIteration) {
        self.trace.push(entry);
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        Vec::new()
    }
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        if !self.can_reevaluate {
            return Ok(None);
        }
        self.reevaluations += 1;
        self.base_objective = 0.5 * self.point[0] * self.point[0] - self.fresh_bias;
        Ok(Some(self.base_objective))
    }
}

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 500,
        ..FitConfig::default()
    }
}

/// The gradient `1e-4` is inside the plateau bound (`1e-5 x 100`); the Newton step would gain
/// `5e-9`, and the warm base sits `3e-7` low, so the first trial is refused. Evaluated afresh, the
/// base is exact and the next trial is the step to the optimum.
#[test]
fn a_base_evaluated_afresh_takes_the_step_a_warm_start_refused() {
    let mut problem = Offset::new(1e-4, 3e-7, 0.0, true);
    let outcome = run_trust_region(&mut problem, &config()).unwrap();
    assert!(outcome.converged && !outcome.stopped_at_noise_floor);
    assert_eq!(problem.reevaluations, 1);
    assert_eq!(problem.point, vec![0.0]);
    let detail = problem.trace[0].rejection_detail.as_deref().unwrap();
    assert!(detail.contains("evaluated again"), "{detail}");
    assert!(problem.trace.len() <= 3, "{:?}", problem.trace);
}

/// Evaluated afresh, the base still sits `2e-7` low (`1e-7` from its warm value): no trial can
/// be told from that, and the next refusal ends the fit at the objective's resolution instead of
/// at the iteration cap.
#[test]
fn a_refusal_below_what_the_objective_resolves_ends_the_fit() {
    let mut problem = Offset::new(1e-4, 3e-7, 2e-7, true);
    let outcome = run_trust_region(&mut problem, &config()).unwrap();
    assert!(outcome.converged && outcome.stopped_at_noise_floor);
    assert_eq!(problem.reevaluations, 1);
    assert_eq!(problem.trace.len(), 2, "{:?}", problem.trace);
    let detail = problem.trace[1].rejection_detail.as_deref().unwrap();
    assert!(
        detail.contains("below what the objective resolves"),
        "{detail}"
    );
}

/// A problem that cannot evaluate its point afresh is stopped when its radius collapses after
/// trials that all evaluated, inside the plateau bound.
#[test]
fn a_collapsed_radius_inside_the_plateau_bound_is_the_objective_s_resolution() {
    let mut problem = Offset::new(1e-4, 3e-7, 0.0, false);
    let outcome = run_trust_region(&mut problem, &config()).unwrap();
    assert!(outcome.converged && outcome.stopped_at_noise_floor);
    assert!(problem.trace.len() < 500);
}

/// Issue #178: outside the plateau bound a collapsed radius is not convergence, whatever blocked
/// the trials.
#[test]
fn a_collapsed_radius_outside_the_plateau_bound_stays_unconverged() {
    let mut problem = Offset::new(1e-2, 1e-3, 1e-3, true);
    let outcome = run_trust_region(&mut problem, &config()).unwrap();
    assert!(!outcome.converged && !outcome.stopped_at_noise_floor);
    assert_eq!(problem.reevaluations, 0);
}
