//! The conventional (Coleman-Li) trust region's trace on analytic box-constrained problems (issue
//! #413), for `validation/conventional_trust_region/oracle.py` to replay: an independent NumPy
//! implementation recomputes every step from the trace's iterate and radius and compares the
//! trial point, the agreement ratio, the decision and the next radius.
//!
//! Writes one JSON document to the path given as the first argument, or to stdout.

use mantra_fit::rtr_core::{
    minimize_on_manifold_with, CoreStep, ManifoldObjective, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_fit::StepGeometry;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::Result;
use serde_json::json;

/// Rosenbrock's function in a box whose upper side on `x` cuts off the unconstrained optimum
/// `(1, 1)`: the constrained optimum is `(0.8, 0.64)`, on that side.
struct Rosenbrock;

impl ManifoldObjective for Rosenbrock {
    fn evaluate(&mut self, z: &[f64]) -> Result<ObjectiveEvaluation> {
        let (x, y) = (z[0], z[1]);
        let r = y - x * x;
        Ok(ObjectiveEvaluation {
            value: Some((1.0 - x).powi(2) + 100.0 * r * r),
            feasible: true,
            gradient: vec![-2.0 * (1.0 - x) - 400.0 * x * r, 200.0 * r],
            hessian: Some(vec![
                vec![2.0 - 400.0 * r + 800.0 * x * x, -400.0 * x],
                vec![-400.0 * x, 200.0],
            ]),
            metric: None,
            note: None,
        })
    }
}

/// `|A x - b|^2 / 2` with its Gauss-Newton Hessian and metric `A'A`, in a box that holds the
/// unconstrained least-squares point outside it.
struct LeastSquares {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl ManifoldObjective for LeastSquares {
    fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
        let n = x.len();
        let r: Vec<f64> = self
            .a
            .iter()
            .zip(&self.b)
            .map(|(row, b)| row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>() - b)
            .collect();
        let gradient: Vec<f64> = (0..n)
            .map(|j| self.a.iter().zip(&r).map(|(row, r)| row[j] * r).sum())
            .collect();
        let ata: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| self.a.iter().map(|row| row[i] * row[j]).sum())
                    .collect()
            })
            .collect();
        Ok(ObjectiveEvaluation {
            value: Some(0.5 * r.iter().map(|r| r * r).sum::<f64>()),
            feasible: true,
            gradient,
            hessian: Some(ata.clone()),
            metric: Some(ata),
            note: None,
        })
    }
}

/// A problem, its box and units, and where it starts.
struct Problem<'a> {
    name: &'a str,
    start: &'a [f64],
    unit: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

fn trace(
    problem: Problem<'_>,
    objective: &mut dyn ManifoldObjective,
    config: &RtrCoreConfig,
) -> Result<serde_json::Value> {
    let Problem {
        name,
        start,
        unit,
        lower,
        upper,
    } = problem;
    let geometry = StepGeometry::new(unit.clone(), lower.clone(), upper.clone())?;
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let point = ProductPoint::from_coordinates(&manifold, start)?;
    let result = minimize_on_manifold_with(
        &manifold,
        objective,
        &point,
        config,
        CoreStep::Conventional(&geometry),
    )?;
    let side = |v: &[f64]| -> Vec<serde_json::Value> {
        v.iter()
            .map(|x| if x.is_finite() { json!(x) } else { json!(null) })
            .collect()
    };
    Ok(json!({
        "problem": name,
        "start": start,
        "unit": unit,
        "lower": side(&lower),
        "upper": side(&upper),
        "result": {
            "natural": result.natural,
            "value": result.value,
            "gradient_norm": result.gradient_norm,
            "converged": result.converged,
            "reason": result.reason,
            "evaluations": result.evaluations,
            "detail": result.detail,
            "iterations": result.iterations,
        },
    }))
}

fn main() -> Result<()> {
    let config = RtrCoreConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-10,
        ..RtrCoreConfig::default()
    };
    let inf = f64::INFINITY;
    let rosenbrock = trace(
        Problem {
            name: "rosenbrock_box",
            start: &[-1.2, 1.0],
            unit: vec![1.0, 1.0],
            lower: vec![-1.5, -0.5],
            upper: vec![0.8, 2.0],
        },
        &mut Rosenbrock,
        &config,
    )?;
    // Nonnegative least squares, the third coordinate also bounded above, the units unequal.
    let least_squares = trace(
        Problem {
            name: "nonnegative_least_squares",
            start: &[1.0, 1.0, 1.0],
            unit: vec![1.0, 2.0, 0.5],
            lower: vec![0.0, 0.0, 0.0],
            upper: vec![inf, inf, 4.0],
        },
        &mut LeastSquares {
            a: vec![
                vec![1.0, 2.0, 0.0],
                vec![0.0, 1.0, 1.0],
                vec![1.0, 0.0, 1.0],
                vec![2.0, 1.0, 1.0],
            ],
            b: vec![1.0, -2.0, 3.0, -1.0],
        },
        &config,
    )?;
    let document = json!({
        "schema": "mantra.conventional-trust-region-trace/v1alpha1",
        "config": config,
        "traces": [rosenbrock, least_squares],
    });
    let text = serde_json::to_string_pretty(&document).expect("a trace serializes") + "\n";
    match std::env::args().nth(1).filter(|a| !a.starts_with('-')) {
        Some(path) => std::fs::write(&path, text)
            .map_err(|error| mantra_types::MantraError::Io(format!("{path}: {error}")))?,
        None => print!("{text}"),
    }
    Ok(())
}
