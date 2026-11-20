//! A small deterministic quasi-Newton minimizer used only for nuisance profiling.
//!
//! It is generic over the objective closure so the analytical fixtures exercise exactly the code
//! the population profile runs. Gradients are central finite differences in chart coordinates (an
//! `implicit-adjoint` chart gradient is a stage 3 refinement). An objective error inside a line
//! search is treated as an infinitely bad step and the step backtracks; an error at the start
//! point is reported, never replaced.

/// Why a minimization stopped without meeting its gradient criterion (issue #61): a stalled
/// start is reported with its reason instead of being a bare "did not converge".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StallReason {
    /// The iteration budget ran out while the gradient was still above tolerance.
    MaxIterations,
    /// No step along the quasi-Newton direction decreased the objective (40 halvings).
    LineSearchFailed,
    /// No Levenberg-Marquardt damping up to the ceiling produced a decrease.
    DampingExhausted,
}

impl StallReason {
    pub fn label(self) -> &'static str {
        match self {
            StallReason::MaxIterations => "max_iterations",
            StallReason::LineSearchFailed => "line_search_failed",
            StallReason::DampingExhausted => "damping_exhausted",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MinimizeResult {
    pub x: Vec<f64>,
    pub value: f64,
    pub gradient_max_norm: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
    /// Converged with a free coordinate active at a bound (gradient pushing outward).
    pub at_bound: bool,
    /// Set exactly when `converged` is false.
    pub stall: Option<StallReason>,
}

pub struct MinimizeSettings {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub finite_difference_step: f64,
}

/// Minimize `f` over the coordinates where `free[i]` is true; the others stay at `x0`.
pub fn minimize(
    f: &dyn Fn(&[f64]) -> Result<f64, String>,
    x0: &[f64],
    free: &[bool],
    bounds: &[(f64, f64)],
    settings: &MinimizeSettings,
) -> Result<MinimizeResult, String> {
    let idx: Vec<usize> = (0..x0.len()).filter(|&i| free[i]).collect();
    let n = idx.len();
    let mut evaluations = 0usize;
    let mut x = x0.to_vec();
    for &i in &idx {
        x[i] = x[i].clamp(bounds[i].0, bounds[i].1);
    }
    let mut fx = f(&x)?;
    evaluations += 1;
    if n == 0 {
        return Ok(MinimizeResult {
            x,
            value: fx,
            gradient_max_norm: 0.0,
            iterations: 0,
            evaluations,
            converged: true,
            at_bound: false,
            stall: None,
        });
    }
    let h = settings.finite_difference_step;
    let grad = |x: &[f64], evals: &mut usize| -> Result<Vec<f64>, String> {
        let mut g = vec![0.0; n];
        let mut probe = x.to_vec();
        for (k, &i) in idx.iter().enumerate() {
            let step = h * x[i].abs().max(1.0);
            probe[i] = x[i] + step;
            let plus = f(&probe)?;
            probe[i] = x[i] - step;
            let minus = f(&probe)?;
            probe[i] = x[i];
            *evals += 2;
            g[k] = (plus - minus) / (2.0 * step);
        }
        Ok(g)
    };
    let mut g = grad(&x, &mut evaluations)?;
    // Inverse-Hessian approximation, dense (n is the number of free chart coordinates).
    let mut hinv = vec![vec![0.0; n]; n];
    for (i, row) in hinv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let norm = |g: &[f64]| g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // A coordinate is active when it sits on a bound and the descent direction points out of it.
    let active = |x: &[f64], g: &[f64]| -> Vec<bool> {
        idx.iter()
            .enumerate()
            .map(|(k, &i)| {
                (x[i] <= bounds[i].0 && g[k] > 0.0) || (x[i] >= bounds[i].1 && g[k] < 0.0)
            })
            .collect()
    };
    let project = |x: &[f64], g: &[f64]| -> Vec<f64> {
        let act = active(x, g);
        g.iter()
            .zip(&act)
            .map(|(v, &a)| if a { 0.0 } else { *v })
            .collect()
    };
    let mut iterations = 0;
    let mut converged = norm(&project(&x, &g)) <= settings.gradient_tolerance;
    let mut line_search_failed = false;
    while !converged && iterations < settings.max_iterations {
        iterations += 1;
        let pg = project(&x, &g);
        let mut d: Vec<f64> = (0..n)
            .map(|r| -(0..n).map(|c| hinv[r][c] * pg[c]).sum::<f64>())
            .collect();
        let slope: f64 = d.iter().zip(&pg).map(|(a, b)| a * b).sum();
        if slope >= 0.0 {
            for (k, row) in hinv.iter_mut().enumerate() {
                row.iter_mut().for_each(|v| *v = 0.0);
                row[k] = 1.0;
            }
            d = pg.iter().map(|v| -v).collect();
        }
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let mut trial = x.clone();
            for (k, &i) in idx.iter().enumerate() {
                trial[i] = (trial[i] + t * d[k]).clamp(bounds[i].0, bounds[i].1);
            }
            let decrease: f64 = idx
                .iter()
                .enumerate()
                .map(|(k, &i)| g[k] * (trial[i] - x[i]))
                .sum();
            evaluations += 1;
            if let Ok(value) = f(&trial) {
                if value.is_finite() && decrease < 0.0 && value <= fx + 1e-4 * decrease {
                    accepted = Some((trial, value));
                    break;
                }
            }
            t *= 0.5;
        }
        let Some((trial, value)) = accepted else {
            line_search_failed = true;
            break;
        };
        let g_new = grad(&trial, &mut evaluations)?;
        let s: Vec<f64> = idx.iter().map(|&i| trial[i] - x[i]).collect();
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > 1e-12 {
            let hy: Vec<f64> = (0..n)
                .map(|r| (0..n).map(|c| hinv[r][c] * y[c]).sum())
                .collect();
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for r in 0..n {
                for c in 0..n {
                    hinv[r][c] +=
                        (1.0 + yhy / sy) * s[r] * s[c] / sy - (hy[r] * s[c] + s[r] * hy[c]) / sy;
                }
            }
        }
        x = trial;
        fx = value;
        g = g_new;
        converged = norm(&project(&x, &g)) <= settings.gradient_tolerance;
    }
    let gradient_max_norm = norm(&project(&x, &g));
    let at_bound = converged && active(&x, &g).iter().any(|&a| a);
    let stall = if converged {
        None
    } else if line_search_failed {
        Some(StallReason::LineSearchFailed)
    } else {
        Some(StallReason::MaxIterations)
    };
    Ok(MinimizeResult {
        x,
        value: fx,
        gradient_max_norm,
        iterations,
        evaluations,
        converged,
        at_bound,
        stall,
    })
}

/// A residual vector of the objective `sum_r residuals(x)_r^2`; an error is an infeasible point.
pub type ResidualFn<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + 'a;

/// Largest Levenberg-Marquardt damping tried before a step is declared exhausted.
const MAX_DAMPING: f64 = 1e12;
/// A residual sum of squares at or below this is a zero-residual solution: the gradient there is
/// below any resolvable tolerance, and the criterion the caller is looking for has been met.
const ZERO_RESIDUAL: f64 = 1e-26;

/// Minimize `sum_r residuals(x)_r^2` over the box `bounds` by Levenberg-Marquardt, with a forward
/// finite-difference Jacobian in chart coordinates. The returned `value` is the sum of squares and
/// `gradient_max_norm` the max-norm of its (half) gradient `J^T r`, projected off active bounds.
///
/// It exists for objectives that are a sum of many squared standardized discrepancies (issue #61's
/// observable-map probe): on those the Gauss-Newton curvature `J^T J` is the right model near a
/// zero-residual solution, and the damped step does not stall on the narrow curved valleys a
/// quasi-Newton line search does. As in [`minimize`], an objective error at a trial point is an
/// infinitely bad step, and an error at the start point is returned.
pub fn least_squares(
    residuals: &ResidualFn<'_>,
    x0: &[f64],
    bounds: &[(f64, f64)],
    settings: &MinimizeSettings,
) -> Result<MinimizeResult, String> {
    use nalgebra::{DMatrix, DVector};

    let n = x0.len();
    let sum_squares = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut evaluations = 0usize;
    let mut x: Vec<f64> = x0
        .iter()
        .zip(bounds)
        .map(|(v, (lo, hi))| v.clamp(*lo, *hi))
        .collect();
    let mut r = residuals(&x)?;
    evaluations += 1;
    let mut cost = sum_squares(&r);
    let h = settings.finite_difference_step;
    let jacobian = |x: &[f64], r0: &[f64], evals: &mut usize| -> Result<DMatrix<f64>, String> {
        let mut jac = DMatrix::zeros(r0.len(), n);
        let mut probe = x.to_vec();
        for j in 0..n {
            let step = h * x[j].abs().max(1.0);
            // step inward at an upper bound so the probe stays in the box
            let signed = if x[j] + step > bounds[j].1 {
                -step
            } else {
                step
            };
            probe[j] = x[j] + signed;
            let shifted = residuals(&probe)?;
            probe[j] = x[j];
            *evals += 1;
            for (i, (a, b)) in shifted.iter().zip(r0).enumerate() {
                jac[(i, j)] = (a - b) / signed;
            }
        }
        Ok(jac)
    };
    // `J^T r` with coordinates that sit on a bound and are pushed outward set to zero.
    let projected_gradient = |x: &[f64], g: &DVector<f64>| -> Vec<f64> {
        (0..n)
            .map(|j| {
                let outward =
                    (x[j] <= bounds[j].0 && g[j] > 0.0) || (x[j] >= bounds[j].1 && g[j] < 0.0);
                if outward {
                    0.0
                } else {
                    g[j]
                }
            })
            .collect()
    };
    let norm = |g: &[f64]| g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

    let mut jac = jacobian(&x, &r, &mut evaluations)?;
    let mut g = jac.transpose() * DVector::from_vec(r.clone());
    let mut lambda = 1e-3;
    let mut iterations = 0;
    let mut converged =
        cost <= ZERO_RESIDUAL || norm(&projected_gradient(&x, &g)) <= settings.gradient_tolerance;
    let mut exhausted = false;
    while !converged && iterations < settings.max_iterations {
        iterations += 1;
        let jtj = jac.transpose() * &jac;
        let mut accepted = None;
        while lambda <= MAX_DAMPING {
            let mut damped = jtj.clone();
            for j in 0..n {
                damped[(j, j)] += lambda * jtj[(j, j)].max(1e-12);
            }
            let step = mantra_engine::dense::Factor::of(&damped)
                .map(|c| c.solve(&DMatrix::from_column_slice(n, 1, (-&g).as_slice())));
            let Some(step) = step else {
                lambda *= 4.0;
                continue;
            };
            let trial: Vec<f64> = (0..n)
                .map(|j| (x[j] + step[j]).clamp(bounds[j].0, bounds[j].1))
                .collect();
            evaluations += 1;
            if let Ok(trial_r) = residuals(&trial) {
                let trial_cost = sum_squares(&trial_r);
                if trial_cost.is_finite() && trial_cost < cost {
                    accepted = Some((trial, trial_r, trial_cost));
                    break;
                }
            }
            lambda *= 4.0;
        }
        let Some((trial, trial_r, trial_cost)) = accepted else {
            exhausted = true;
            break;
        };
        lambda = (lambda / 3.0).max(1e-12);
        x = trial;
        r = trial_r;
        cost = trial_cost;
        jac = jacobian(&x, &r, &mut evaluations)?;
        g = jac.transpose() * DVector::from_vec(r.clone());
        converged = cost <= ZERO_RESIDUAL
            || norm(&projected_gradient(&x, &g)) <= settings.gradient_tolerance;
    }
    let gradient_max_norm = norm(&projected_gradient(&x, &g));
    let at_bound = converged
        && (0..n)
            .any(|j| (x[j] <= bounds[j].0 && g[j] > 0.0) || (x[j] >= bounds[j].1 && g[j] < 0.0));
    let stall = if converged {
        None
    } else if exhausted {
        Some(StallReason::DampingExhausted)
    } else {
        Some(StallReason::MaxIterations)
    };
    Ok(MinimizeResult {
        x,
        value: cost,
        gradient_max_norm,
        iterations,
        evaluations,
        converged,
        at_bound,
        stall,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::math;

    fn settings(max_iterations: usize) -> MinimizeSettings {
        MinimizeSettings {
            max_iterations,
            gradient_tolerance: 1e-10,
            finite_difference_step: 1e-7,
        }
    }

    fn rosenbrock_residuals(x: &[f64]) -> Result<Vec<f64>, String> {
        Ok(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])
    }

    #[test]
    fn levenberg_marquardt_solves_the_rosenbrock_residuals_from_the_classic_start() {
        let bounds = [(-5.0, 5.0), (-5.0, 5.0)];
        let result =
            least_squares(&rosenbrock_residuals, &[-1.2, 1.0], &bounds, &settings(200)).unwrap();
        assert!(result.converged, "{result:?}");
        assert!(result.stall.is_none());
        assert!((result.x[0] - 1.0).abs() < 1e-6 && (result.x[1] - 1.0).abs() < 1e-6);
        assert!(result.value < 1e-12);
    }

    #[test]
    fn a_zero_iteration_budget_is_a_max_iterations_stall_not_a_convergence() {
        let bounds = [(-5.0, 5.0), (-5.0, 5.0)];
        let lm = least_squares(&rosenbrock_residuals, &[-1.2, 1.0], &bounds, &settings(0)).unwrap();
        assert!(!lm.converged);
        assert_eq!(lm.stall, Some(StallReason::MaxIterations));
        let f = |x: &[f64]| -> Result<f64, String> {
            let r = rosenbrock_residuals(x)?;
            Ok(r.iter().map(|v| v * v).sum())
        };
        let bfgs = minimize(&f, &[-1.2, 1.0], &[true, true], &bounds, &settings(1)).unwrap();
        assert!(!bfgs.converged);
        assert!(bfgs.stall.is_some());
    }

    #[test]
    fn a_minimum_on_a_bound_is_reported_at_the_bound() {
        // minimize (x - 3)^2 + (y - 0.5)^2 with x <= 1: the optimum is the bound x = 1
        let r = |x: &[f64]| -> Result<Vec<f64>, String> { Ok(vec![x[0] - 3.0, x[1] - 0.5]) };
        let bounds = [(-1.0, 1.0), (-1.0, 1.0)];
        let result = least_squares(&r, &[0.0, 0.0], &bounds, &settings(100)).unwrap();
        assert!(result.converged && result.at_bound, "{result:?}");
        assert!((result.x[0] - 1.0).abs() < 1e-12 && (result.x[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn an_objective_error_at_the_start_is_returned_and_inside_a_step_backtracks() {
        let bad = |_: &[f64]| -> Result<Vec<f64>, String> { Err("no".into()) };
        assert!(least_squares(&bad, &[0.0], &[(-1.0, 1.0)], &settings(5)).is_err());
        // the first Gauss-Newton step from x = -3 overshoots into x > 3, where the objective
        // errors; the damped retry backs off and the solve reaches the minimum at x = 1
        let r = |x: &[f64]| -> Result<Vec<f64>, String> {
            if x[0] > 3.0 {
                Err("outside the domain".into())
            } else {
                Ok(vec![math::exp(x[0]) - math::exp(1.0_f64)])
            }
        };
        let result = least_squares(&r, &[-3.0], &[(-5.0, 5.0)], &settings(200)).unwrap();
        assert!(
            result.converged && (result.x[0] - 1.0).abs() < 1e-6,
            "{result:?}"
        );
    }
}
