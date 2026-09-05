//! Clean-room independent likelihood reference functions and oracles.
//!
//! Evaluates continuous and censored (BLQ) observation likelihoods, multivariate Gaussian
//! eta priors, and their derivatives using algorithms strictly independent of `mantra-engine`
//! (e.g. adaptive numerical quadrature for normal CDF, matrix inversion via Gauss-Jordan
//! elimination, and central differences for derivatives).

use std::f64::consts::PI;

use mantra_model::ResidualError;

/// Evaluates the standard normal probability density function:
/// phi(t) = (1 / sqrt(2 * pi)) * exp(-0.5 * t^2)
pub fn reference_standard_normal_pdf(t: f64) -> f64 {
    (-0.5 * t * t).exp() / (2.0 * PI).sqrt()
}

/// Adaptive Simpson's rule numerical integration over [a, b].
fn simpson_quadrature<F>(f: &F, a: f64, b: f64, eps: f64, depth: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    let c = 0.5 * (a + b);
    let h = b - a;
    let fa = f(a);
    let fb = f(b);
    let fc = f(c);
    let whole = (h / 6.0) * (fa + 4.0 * fc + fb);
    simpson_step(f, a, b, eps, whole, fa, fb, fc, depth)
}

#[allow(clippy::too_many_arguments)]
fn simpson_step<F>(
    f: &F,
    a: f64,
    b: f64,
    eps: f64,
    whole: f64,
    fa: f64,
    fb: f64,
    fc: f64,
    depth: usize,
) -> f64
where
    F: Fn(f64) -> f64,
{
    let c = 0.5 * (a + b);
    let d = 0.5 * (a + c);
    let e = 0.5 * (c + b);
    let fd = f(d);
    let fe = f(e);
    let left = (c - a) / 6.0 * (fa + 4.0 * fd + fc);
    let right = (b - c) / 6.0 * (fc + 4.0 * fe + fb);
    let delta = left + right - whole;
    if depth == 0 || delta.abs() <= 15.0 * eps {
        left + right + delta / 15.0
    } else {
        simpson_step(f, a, c, 0.5 * eps, left, fa, fc, fd, depth - 1)
            + simpson_step(f, c, b, 0.5 * eps, right, fc, fb, fe, depth - 1)
    }
}

/// Upper tail of standard normal distribution via Laplace continued fraction:
/// Q(x) = integral_x^inf phi(t) dt.
fn normal_tail_continued_fraction(x: f64) -> f64 {
    let mut f = 0.0;
    for k in (1..=50).rev() {
        f = (k as f64) / (x + f);
    }
    reference_standard_normal_pdf(x) / (x + f)
}

/// Independent numerical quadrature evaluation of the standard normal CDF:
/// Phi(z) = 0.5 + integral_0^z phi(t) dt.
///
/// Uses adaptive Simpson numerical quadrature for central values and Laplace continued fraction
/// for extreme tails, providing an algorithmically independent and numerically stable oracle.
pub fn reference_normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z >= 37.0 {
        return 1.0;
    }
    if z <= -37.0 {
        return 0.0;
    }
    if z.abs() > 5.0 {
        let tail = normal_tail_continued_fraction(z.abs());
        if z > 0.0 {
            1.0 - tail
        } else {
            tail
        }
    } else if z == 0.0 {
        0.5
    } else {
        let integral = simpson_quadrature(&reference_standard_normal_pdf, 0.0, z.abs(), 1e-12, 20);
        if z > 0.0 {
            0.5 + integral
        } else {
            0.5 - integral
        }
    }
}

/// Computes the negative log-likelihood of a single observation record under the declared
/// `ResidualError` model.
///
/// If `observation` is `Some(y)`, computes continuous Gaussian observation NLL.
/// If `lloq` is `Some(l)`, computes left-censored (BLQ) M3 tail NLL: -ln(Phi(z)).
pub fn reference_record_nll(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    lloq: Option<f64>,
) -> std::result::Result<f64, String> {
    if let Some(y) = observation {
        match residual {
            ResidualError::LogNormal { sigma_log } => {
                if y <= 0.0 || prediction <= 0.0 {
                    return Err("lognormal observation and prediction must be positive".into());
                }
                let variance = sigma_log.powi(2);
                let diff = y.ln() - prediction.ln();
                Ok(0.5 * ((2.0 * PI * variance).ln() + diff.powi(2) / variance) + y.ln())
            }
            _ => {
                let variance = residual.variance(prediction).max(1e-24);
                let diff = y - prediction;
                Ok(0.5 * ((2.0 * PI * variance).ln() + diff.powi(2) / variance))
            }
        }
    } else if let Some(l) = lloq {
        let z = match residual {
            ResidualError::LogNormal { sigma_log } => {
                if prediction <= 0.0 || l <= 0.0 {
                    return Err("lognormal prediction and LLOQ must be positive".into());
                }
                (l.ln() - prediction.ln()) / sigma_log
            }
            _ => {
                let sd = residual.variance(prediction).sqrt();
                if sd <= 0.0 {
                    return Err("residual standard deviation must be positive".into());
                }
                (l - prediction) / sd
            }
        };
        let cdf = reference_normal_cdf(z).max(1e-300);
        Ok(-cdf.ln())
    } else {
        Ok(0.0)
    }
}

/// Independent central-difference derivatives of a record's NLL with respect to `prediction`:
/// returns `(d(nll)/d(pred), d²(nll)/d(pred)²)`.
pub fn reference_record_nll_derivatives(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    lloq: Option<f64>,
    step: f64,
) -> std::result::Result<(f64, f64), String> {
    let h = step * prediction.abs().max(1.0);
    let center = reference_record_nll(residual, prediction, observation, lloq)?;
    let plus = reference_record_nll(residual, prediction + h, observation, lloq)?;
    let minus = reference_record_nll(residual, prediction - h, observation, lloq)?;
    let d1 = (plus - minus) / (2.0 * h);
    let d2 = (plus - 2.0 * center + minus) / (h * h);
    Ok((d1, d2))
}

/// Inverts a small square matrix using Gauss-Jordan elimination with partial pivoting.
/// Completely independent of Cholesky factorization.
#[allow(clippy::needless_range_loop)]
pub fn reference_matrix_inverse(matrix: &[Vec<f64>]) -> std::result::Result<Vec<Vec<f64>>, String> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|r| r.len() != n) {
        return Err("matrix must be non-empty and square".into());
    }
    let mut augmented = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = matrix[i][j];
        }
        augmented[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = augmented[col][col].abs();
        for row in (col + 1)..n {
            if augmented[row][col].abs() > max_val {
                max_val = augmented[row][col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-15 {
            return Err("matrix is singular or near-singular".into());
        }
        augmented.swap(col, pivot_row);
        let pivot = augmented[col][col];
        for j in 0..(2 * n) {
            augmented[col][j] /= pivot;
        }
        for row in 0..n {
            if row != col {
                let factor = augmented[row][col];
                for j in 0..(2 * n) {
                    augmented[row][j] -= factor * augmented[col][j];
                }
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = augmented[i][n + j];
        }
    }
    Ok(inv)
}

/// Independent determinant calculation via LU-decomposition with partial pivoting.
#[allow(clippy::needless_range_loop)]
pub fn reference_determinant(matrix: &[Vec<f64>]) -> std::result::Result<f64, String> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|r| r.len() != n) {
        return Err("matrix must be non-empty and square".into());
    }
    let mut a = matrix.to_vec();
    let mut det = 1.0;
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..n {
            if a[row][col].abs() > max_val {
                max_val = a[row][col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-15 {
            return Ok(0.0);
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            det = -det;
        }
        let pivot = a[col][col];
        det *= pivot;
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            for j in col..n {
                a[row][j] -= factor * a[col][j];
            }
        }
    }
    Ok(det)
}

/// Independent evaluation of the multivariate normal random-effect prior NLL:
/// eta_prior_nll = 0.5 * (eta^T * Omega^-1 * eta + ln|2 * pi * Omega|)
pub fn reference_eta_prior_nll(
    eta: &[f64],
    omega: &[Vec<f64>],
) -> std::result::Result<f64, String> {
    let q = eta.len();
    if q != omega.len() || omega.iter().any(|r| r.len() != q) {
        return Err("eta and omega dimension mismatch".into());
    }
    let inv = reference_matrix_inverse(omega)?;
    let det = reference_determinant(omega)?;
    if det <= 0.0 {
        return Err("omega determinant must be strictly positive".into());
    }
    let mut quad = 0.0;
    for i in 0..q {
        for j in 0..q {
            quad += eta[i] * inv[i][j] * eta[j];
        }
    }
    let log_det_2pi = det.ln() + (q as f64) * (2.0 * PI).ln();
    Ok(0.5 * (quad + log_det_2pi))
}

/// Independent central-difference Hessian-vector product oracle:
/// H * v approx (grad(x + h * v) - grad(x - h * v)) / (2 * h)
pub fn reference_finite_difference_hvp<F>(
    x: &[f64],
    v: &[f64],
    step: f64,
    grad_fn: &F,
) -> std::result::Result<Vec<f64>, String>
where
    F: Fn(&[f64]) -> std::result::Result<Vec<f64>, String>,
{
    let n = x.len();
    if v.len() != n {
        return Err("dimension mismatch between point and vector".into());
    }
    let h = step.max(1e-8);
    let mut plus = x.to_vec();
    let mut minus = x.to_vec();
    for i in 0..n {
        plus[i] += h * v[i];
        minus[i] -= h * v[i];
    }
    let g_plus = grad_fn(&plus)?;
    let g_minus = grad_fn(&minus)?;
    if g_plus.len() != n || g_minus.len() != n {
        return Err("gradient output dimension mismatch".into());
    }
    let mut hvp = vec![0.0; n];
    for i in 0..n {
        hvp[i] = (g_plus[i] - g_minus[i]) / (2.0 * h);
    }
    Ok(hvp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_normal_cdf_matches_known_values() {
        // Standard normal quantiles: Phi(0) = 0.5, Phi(1.95996) approx 0.975
        assert!((reference_normal_cdf(0.0) - 0.5).abs() < 1e-12);
        assert!((reference_normal_cdf(1.959963984540054) - 0.975).abs() < 1e-7);
        assert!((reference_normal_cdf(-1.959963984540054) - 0.025).abs() < 1e-7);
        assert!((reference_normal_cdf(3.0) - 0.9986501019683699).abs() < 1e-8);
        assert!((reference_normal_cdf(-3.0) - 0.0013498980316300946).abs() < 1e-8);
    }

    #[test]
    fn reference_matrix_inverse_and_determinant_match_identity() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let inv = reference_matrix_inverse(&mat).unwrap();
        let det = reference_determinant(&mat).unwrap();
        assert!((det - 5.0).abs() < 1e-12);
        // inv = [[0.6, -0.2], [-0.2, 0.4]]
        assert!((inv[0][0] - 0.6).abs() < 1e-12);
        assert!((inv[0][1] - (-0.2)).abs() < 1e-12);
        assert!((inv[1][0] - (-0.2)).abs() < 1e-12);
        assert!((inv[1][1] - 0.4).abs() < 1e-12);
    }

    #[test]
    fn reference_eta_prior_nll_matches_independent_formula() {
        let eta = [0.2, -0.1];
        let omega = vec![vec![0.04, 0.0], vec![0.0, 0.09]];
        let nll = reference_eta_prior_nll(&eta, &omega).unwrap();
        // quad = (0.2^2 / 0.04 + 0.1^2 / 0.09) = 1.0 + 1/9 = 10/9
        // det = 0.0036, ln(det * (2*pi)^2) = ln(0.0036 * 39.4784176) = ln(0.1421223)
        let expected = 0.5 * (10.0 / 9.0 + (0.0036_f64 * 4.0 * PI * PI).ln());
        assert!((nll - expected).abs() < 1e-10);
    }

    #[test]
    fn reference_record_derivatives_match_central_differences() {
        let residual = ResidualError::Combined {
            sigma_add: 0.1,
            sigma_prop: 0.2,
        };
        let pred = 2.5;
        let obs = Some(2.7);
        let (d1, d2) = reference_record_nll_derivatives(&residual, pred, obs, None, 1e-5).unwrap();
        assert!(d1.is_finite() && d2.is_finite() && d2 > 0.0);
    }
}
