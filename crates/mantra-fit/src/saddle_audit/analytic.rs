//! The saddle-audit controller over an analytic objective (issue #286): the production
//! controller (`controller.rs`), a closed-form function with its exact gradient and Hessian, and
//! a small reference minimizer of its own (an eigenvalue-modified Newton step with backtracking),
//! never the population optimizers. The validation study and the tests drive it.

use super::controller::{run_controller, AnchorCurvature, FrozenMetric, SaddleProblem};
use super::{
    MetricProvenance, ObjectiveAllowance, SaddleAuditReport, SaddleAuditRequest, SaddleMetric,
};
use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::FitConfig;

pub type Function = fn(&[f64]) -> f64;
pub type Gradient = fn(&[f64]) -> Vec<f64>;
pub type Hessian = fn(&[f64]) -> Vec<Vec<f64>>;

/// An analytic objective with its exact gradient and Hessian, a declared metric, and a reference
/// minimizer of its own.
pub struct Analytic {
    pub point: Vec<f64>,
    pub f: Function,
    pub gradient: Gradient,
    pub hessian: Hessian,
    /// The metric `G`, dense.
    pub metric: Vec<Vec<f64>>,
    /// A replacement for the observed Hessian: the wrong implementation a test must reject.
    pub hessian_replacement: Option<Vec<Vec<f64>>>,
    pub iterations: usize,
    pub trials: usize,
}

impl Analytic {
    pub fn new(point: &[f64], f: Function, gradient: Gradient, hessian: Hessian) -> Self {
        let n = point.len();
        Self {
            point: point.to_vec(),
            f,
            gradient,
            hessian,
            metric: identity(n),
            hessian_replacement: None,
            iterations: 0,
            trials: 0,
        }
    }
}

pub(crate) fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// The reference minimizer's tolerance on the gradient norm.
const REFERENCE_TOLERANCE: f64 = 1e-10;

impl SaddleProblem for Analytic {
    type Candidate = Vec<f64>;

    fn labels(&self) -> Vec<String> {
        (0..self.point.len()).map(|i| format!("x{i}")).collect()
    }
    fn objective(&self) -> f64 {
        (self.f)(&self.point)
    }
    fn iterations_recorded(&self) -> usize {
        self.iterations
    }
    fn anchor(&mut self) -> mantra_types::Result<AnchorCurvature> {
        let f = self.objective();
        let rounding = 8.0 * f64::EPSILON * f.abs().max(1.0);
        Ok(AnchorCurvature {
            gradient: (self.gradient)(&self.point),
            hessian: self
                .hessian_replacement
                .clone()
                .unwrap_or_else(|| (self.hessian)(&self.point)),
            reference_hessian: None,
            reference: None,
            objective_allowance: ObjectiveAllowance {
                solver: 0.0,
                mode_tolerance: 0.0,
                rounding,
                total: rounding,
            },
            unreliable: Vec::new(),
        })
    }
    fn metric(&mut self, declared: &SaddleMetric) -> mantra_types::Result<FrozenMetric> {
        Ok(FrozenMetric {
            lower: Some(mantra_model::cholesky(&self.metric)?),
            provenance: MetricProvenance {
                kind: declared.label().into(),
                description: "test metric".into(),
                coordinates: Vec::new(),
                spectrum: None,
                assembly: Vec::new(),
                usable: true,
            },
            unusable: None,
        })
    }
    fn try_step(&mut self, step: &[f64]) -> std::result::Result<(Vec<f64>, f64, f64), String> {
        self.trials += 1;
        let candidate: Vec<f64> = self.point.iter().zip(step).map(|(x, s)| x + s).collect();
        let value = (self.f)(&candidate);
        Ok((candidate, self.objective() - value, value))
    }
    fn accept(&mut self, candidate: Vec<f64>) -> mantra_types::Result<()> {
        self.point = candidate;
        Ok(())
    }
    /// Eigenvalue-modified Newton (`|Lambda|`, floored) with Armijo backtracking: it keeps every
    /// coordinate whose gradient is exactly zero at zero, so a symmetric start stays on its
    /// symmetry, as a population optimizer does.
    fn resume(&mut self, budget: usize) -> mantra_types::Result<EpisodeEnd> {
        for _ in 0..budget {
            self.iterations += 1;
            let g = (self.gradient)(&self.point);
            if g.iter().map(|v| v * v).sum::<f64>().sqrt() < REFERENCE_TOLERANCE {
                return Ok(EpisodeEnd::new(true, None, EpisodeStop::Gradient));
            }
            let h = (self.hessian)(&self.point);
            let system = mantra_manifolds::symmetric_eigen(&h)?;
            let n = g.len();
            let mut step = vec![0.0; n];
            for (value, vector) in system.values.iter().zip(&system.vectors) {
                let coefficient =
                    -vector.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>() / value.abs().max(1e-3);
                for (s, e) in step.iter_mut().zip(vector) {
                    *s += coefficient * e;
                }
            }
            let slope: f64 = step.iter().zip(&g).map(|(a, b)| a * b).sum();
            let f0 = self.objective();
            let mut alpha = 1.0;
            loop {
                let candidate: Vec<f64> = self
                    .point
                    .iter()
                    .zip(&step)
                    .map(|(x, s)| x + alpha * s)
                    .collect();
                if (self.f)(&candidate) <= f0 + 1e-4 * alpha * slope || alpha < 1e-12 {
                    self.point = candidate;
                    break;
                }
                alpha *= 0.5;
            }
        }
        Ok(EpisodeEnd::new(false, None, EpisodeStop::Budget))
    }
    fn take_work(&mut self) -> mantra_engine::eval_counts::EvalCounts {
        Default::default()
    }
}

/// What an audit of an analytic objective did.
#[derive(Debug, Clone)]
pub struct AnalyticAudit {
    pub converged: bool,
    pub final_stop: EpisodeStop,
    pub report: SaddleAuditReport,
}

impl Analytic {
    /// The objective at the current point.
    pub fn value(&self) -> f64 {
        (self.f)(&self.point)
    }

    /// Runs the reference minimizer from the current point for at most `max_iterations`, then
    /// the controller under `request` on every converged exit.
    pub fn audit(
        &mut self,
        request: &SaddleAuditRequest,
        max_iterations: usize,
    ) -> mantra_types::Result<AnalyticAudit> {
        request.validate()?;
        let config = FitConfig {
            max_iterations,
            ..FitConfig::default()
        };
        let first = self.resume(max_iterations)?;
        self.finish(request, &config, first)
    }

    /// The controller under `request`, from an exit `stop` the caller declares converged at the
    /// current point (a first episode the reference minimizer did not run).
    pub fn audit_exit(
        &mut self,
        request: &SaddleAuditRequest,
        max_iterations: usize,
        stop: EpisodeStop,
    ) -> mantra_types::Result<AnalyticAudit> {
        request.validate()?;
        let config = FitConfig {
            max_iterations,
            ..FitConfig::default()
        };
        self.finish(request, &config, EpisodeEnd::new(true, None, stop))
    }

    fn finish(
        &mut self,
        request: &SaddleAuditRequest,
        config: &FitConfig,
        first: EpisodeEnd,
    ) -> mantra_types::Result<AnalyticAudit> {
        let (end, report) = run_controller(self, request, config, first)?;
        Ok(AnalyticAudit {
            converged: end.converged,
            final_stop: end.stop,
            report,
        })
    }
}
