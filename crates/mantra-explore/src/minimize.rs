//! A small deterministic quasi-Newton minimizer used only for nuisance profiling.
//!
//! It is generic over the objective closure so the analytical fixtures exercise exactly the code
//! the population profile runs. Gradients are central finite differences in chart coordinates (an
//! `implicit-adjoint` chart gradient is a stage 3 refinement). An objective error inside a line
//! search is treated as an infinitely bad step and the step backtracks; an error at the start
//! point is reported, never replaced.

#[derive(Debug, Clone)]
pub struct MinimizeResult {
    pub x: Vec<f64>,
    pub value: f64,
    pub gradient_max_norm: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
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
    settings: &MinimizeSettings,
) -> Result<MinimizeResult, String> {
    let idx: Vec<usize> = (0..x0.len()).filter(|&i| free[i]).collect();
    let n = idx.len();
    let mut evaluations = 0usize;
    let mut x = x0.to_vec();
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
    let mut iterations = 0;
    let mut converged = norm(&g) <= settings.gradient_tolerance;
    while !converged && iterations < settings.max_iterations {
        iterations += 1;
        let mut d: Vec<f64> = (0..n)
            .map(|r| -(0..n).map(|c| hinv[r][c] * g[c]).sum::<f64>())
            .collect();
        let mut slope: f64 = d.iter().zip(&g).map(|(a, b)| a * b).sum();
        if slope >= 0.0 {
            for (k, row) in hinv.iter_mut().enumerate() {
                row.iter_mut().for_each(|v| *v = 0.0);
                row[k] = 1.0;
            }
            d = g.iter().map(|v| -v).collect();
            slope = -g.iter().map(|v| v * v).sum::<f64>();
        }
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let mut trial = x.clone();
            for (k, &i) in idx.iter().enumerate() {
                trial[i] += t * d[k];
            }
            evaluations += 1;
            if let Ok(value) = f(&trial) {
                if value.is_finite() && value <= fx + 1e-4 * t * slope {
                    accepted = Some((trial, value));
                    break;
                }
            }
            t *= 0.5;
        }
        let Some((trial, value)) = accepted else {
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
        converged = norm(&g) <= settings.gradient_tolerance;
    }
    Ok(MinimizeResult {
        x,
        value: fx,
        gradient_max_norm: norm(&g),
        iterations,
        evaluations,
        converged,
    })
}
