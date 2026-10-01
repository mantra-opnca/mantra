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
    /// Converged with a free coordinate active at a bound (gradient pushing outward).
    pub at_bound: bool,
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
    Ok(MinimizeResult {
        x,
        value: fx,
        gradient_max_norm,
        iterations,
        evaluations,
        converged,
        at_bound,
    })
}
