//! Independent oracle for PostRe's subject surfaces (issue #318). The production surface solves the
//! smoothing radial interpolant by a Cholesky factorization of the kernel matrix and a Schur
//! complement on the trend; this oracle solves the whole saddle-point system
//!
//! ```text
//! [ K + lambda I   T ] [w]   [y]
//! [ T'             0 ] [c] = [0]
//! ```
//!
//! at once by Gaussian elimination with partial pivoting, and differentiates the result by its own
//! loops. Coordinates are already whitened. The trend is `1, x_a, x_a x_b (a <= b)`.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;

fn trend(x: &[f64]) -> Vec<f64> {
    let mut t = vec![1.0];
    t.extend_from_slice(x);
    for a in 0..x.len() {
        for b in a..x.len() {
            t.push(x[a] * x[b]);
        }
    }
    t
}

/// Solves `M v = r` by Gaussian elimination with partial pivoting; `None` if singular.
fn solve(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Option<Vec<f64>> {
    let n = r.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col] == 0.0 {
            return None;
        }
        m.swap(col, pivot);
        r.swap(col, pivot);
        for row in col + 1..n {
            let factor = m[row][col] / m[col][col];
            if factor != 0.0 {
                for k in col..n {
                    m[row][k] -= factor * m[col][k];
                }
                r[row] -= factor * r[col];
            }
        }
    }
    let mut v = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| m[row][k] * v[k]).sum();
        v[row] = (r[row] - tail) / m[row][row];
    }
    Some(v)
}

/// A fitted radial surface: kernel weights and trend coefficients.
pub struct RadialSurface {
    pub centres: Vec<Vec<f64>>,
    pub width: f64,
    pub weights: Vec<f64>,
    pub trend: Vec<f64>,
}

/// Fits the smoothing radial interpolant to `values` at `centres`.
pub fn fit_radial(
    centres: &[Vec<f64>],
    values: &[f64],
    width: f64,
    ridge: f64,
) -> Option<RadialSurface> {
    let n = centres.len();
    let p = trend(&centres[0]).len();
    let mut m = vec![vec![0.0; n + p]; n + p];
    for i in 0..n {
        for j in 0..n {
            let r2: f64 = centres[i]
                .iter()
                .zip(&centres[j])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            m[i][j] = math::exp(-r2 / (2.0 * width * width));
        }
        m[i][i] += ridge;
        let t = trend(&centres[i]);
        for k in 0..p {
            m[i][n + k] = t[k];
            m[n + k][i] = t[k];
        }
    }
    let mut r = values.to_vec();
    r.extend(std::iter::repeat_n(0.0, p));
    let v = solve(m, r)?;
    Some(RadialSurface {
        centres: centres.to_vec(),
        width,
        weights: v[..n].to_vec(),
        trend: v[n..].to_vec(),
    })
}

impl RadialSurface {
    /// Value, gradient and Hessian at whitened `x`.
    pub fn jet(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let d = x.len();
        let mut value = 0.0;
        let mut gradient = vec![0.0; d];
        let mut hessian = vec![vec![0.0; d]; d];
        // Trend, term by term.
        value += self.trend[0];
        for a in 0..d {
            value += self.trend[1 + a] * x[a];
            gradient[a] += self.trend[1 + a];
        }
        let mut k = 1 + d;
        for a in 0..d {
            for b in a..d {
                let c = self.trend[k];
                value += c * x[a] * x[b];
                if a == b {
                    gradient[a] += 2.0 * c * x[a];
                    hessian[a][a] += 2.0 * c;
                } else {
                    gradient[a] += c * x[b];
                    gradient[b] += c * x[a];
                    hessian[a][b] += c;
                    hessian[b][a] += c;
                }
                k += 1;
            }
        }
        // Kernels: phi = exp(-s / 2h^2), s = |x - c|^2; d phi / dx_a = -phi (x_a - c_a) / h^2.
        let h2 = self.width * self.width;
        for (centre, w) in self.centres.iter().zip(&self.weights) {
            let s: f64 = x.iter().zip(centre).map(|(a, b)| (a - b) * (a - b)).sum();
            let phi = math::exp(-s / (2.0 * h2));
            value += w * phi;
            for a in 0..d {
                let da = x[a] - centre[a];
                gradient[a] += -w * phi * da / h2;
                for b in 0..d {
                    let db = x[b] - centre[b];
                    let second = phi * da * db / (h2 * h2) - if a == b { phi / h2 } else { 0.0 };
                    hessian[a][b] += w * second;
                }
            }
        }
        (value, gradient, hessian)
    }
}
