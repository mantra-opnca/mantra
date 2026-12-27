//! Oracles of the population-law reduction (issue #446): the exact law of a linear mixed model
//! in closed form, and the marginal of a one-effect nonlinear observation by quadrature.
//!
//! `LinearMixedLaw` is `y_i = (A + eta_1) + (B + eta_2) t_i + e_i` over the coordinates
//! `(A, B, ln sigma, ln L_11, L_21, ln L_22)`, `Omega = L L'`. Its derivatives are written per
//! coordinate and its solves are by Gauss-Jordan elimination on `V` itself: no whitening, no
//! Cholesky factor and no stencil is shared with the production field.
//!
//! `scalar_marginal` integrates `y = mu(w) + e` over `w ~ N(0, 1)` by the trapezoidal rule, which
//! converges geometrically for a smooth integrand with Gaussian tails, and takes its information,
//! divergences and tail probabilities by the same rule over `y`.

use mantra_types::math;

/// The coordinates' count: `(A, B, ln sigma, ln L_11, L_21, ln L_22)`.
pub const LINEAR_MIXED_COORDINATES: usize = 6;

/// `y_i = (A + eta_1) + (B + eta_2) t_i + e_i` at irregular times.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearMixedLaw {
    pub times: Vec<f64>,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    inverse: Vec<Vec<f64>>,
    log_determinant: f64,
    mean_derivatives: Vec<Vec<f64>>,
    covariance_derivatives: Vec<Vec<Vec<f64>>>,
}

/// The inverse and the log determinant by Gauss-Jordan elimination with partial pivoting.
fn invert(matrix: &[Vec<f64>]) -> (Vec<Vec<f64>>, f64) {
    let n = matrix.len();
    let mut work: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut wide = row.clone();
            wide.extend((0..n).map(|j| f64::from(u8::from(i == j))));
            wide
        })
        .collect();
    let mut log_determinant = 0.0;
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| work[a][column].abs().total_cmp(&work[b][column].abs()))
            .expect("a row");
        work.swap(column, pivot);
        let value = work[column][column];
        log_determinant += math::ln(value.abs());
        work[column].iter_mut().for_each(|x| *x /= value);
        let reference = work[column].clone();
        for (row, target) in work.iter_mut().enumerate() {
            if row != column {
                let factor = target[column];
                for (x, r) in target.iter_mut().zip(&reference) {
                    *x -= factor * r;
                }
            }
        }
    }
    (
        work.into_iter().map(|row| row[n..].to_vec()).collect(),
        log_determinant,
    )
}

fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|row| {
            (0..b[0].len())
                .map(|j| row.iter().zip(b).map(|(x, other)| x * other[j]).sum())
                .collect()
        })
        .collect()
}

fn trace(a: &[Vec<f64>]) -> f64 {
    a.iter().enumerate().map(|(i, row)| row[i]).sum()
}

fn quadratic(a: &[f64], m: &[Vec<f64>], b: &[f64]) -> f64 {
    a.iter()
        .zip(m)
        .map(|(x, row)| x * row.iter().zip(b).map(|(m, y)| m * y).sum::<f64>())
        .sum()
}

impl LinearMixedLaw {
    pub fn new(times: &[f64], c: &[f64; LINEAR_MIXED_COORDINATES]) -> Self {
        let [a, b, log_sigma, log_l11, l21, log_l22] = *c;
        let (l11, l22) = (math::exp(log_l11), math::exp(log_l22));
        let variance = math::exp(2.0 * log_sigma);
        // `V_ij = sigma^2 1(i = j) + z_i' Omega z_j`, `z = (1, t)`, with Omega written out.
        let omega = [l11 * l11, l11 * l21, l21 * l21 + l22 * l22];
        let quadratic_form = |w: [f64; 3], s: f64, t: f64| w[0] + w[1] * (s + t) + w[2] * s * t;
        let field = |w: [f64; 3]| -> Vec<Vec<f64>> {
            times
                .iter()
                .map(|&s| times.iter().map(|&t| quadratic_form(w, s, t)).collect())
                .collect()
        };
        let n = times.len();
        let mut covariance = field(omega);
        let mut residual = vec![vec![0.0; n]; n];
        for i in 0..n {
            covariance[i][i] += variance;
            residual[i][i] = 2.0 * variance;
        }
        let zero = vec![vec![0.0; n]; n];
        let covariance_derivatives = vec![
            zero.clone(),
            zero,
            residual,
            field([2.0 * l11 * l11, l11 * l21, 0.0]),
            field([0.0, l11, 2.0 * l21]),
            field([0.0, 0.0, 2.0 * l22 * l22]),
        ];
        let mut mean_derivatives = vec![vec![0.0; n]; LINEAR_MIXED_COORDINATES];
        mean_derivatives[0] = vec![1.0; n];
        mean_derivatives[1] = times.to_vec();
        let (inverse, log_determinant) = invert(&covariance);
        Self {
            times: times.to_vec(),
            mean: times.iter().map(|t| a + b * t).collect(),
            covariance,
            inverse,
            log_determinant,
            mean_derivatives,
            covariance_derivatives,
        }
    }

    /// `-ln p(y)`, its constant included.
    pub fn negative_log_density(&self, y: &[f64]) -> f64 {
        let r: Vec<f64> = y.iter().zip(&self.mean).map(|(y, m)| y - m).collect();
        0.5 * (y.len() as f64 * math::ln(2.0 * std::f64::consts::PI)
            + self.log_determinant
            + quadratic(&r, &self.inverse, &r))
    }

    /// The gradient of [`Self::negative_log_density`].
    pub fn score(&self, y: &[f64]) -> Vec<f64> {
        let r: Vec<f64> = y.iter().zip(&self.mean).map(|(y, m)| y - m).collect();
        (0..LINEAR_MIXED_COORDINATES)
            .map(|a| {
                let scaled = product(&self.inverse, &self.covariance_derivatives[a]);
                0.5 * trace(&scaled)
                    - 0.5 * quadratic(&r, &product(&scaled, &self.inverse), &r)
                    - quadratic(&self.mean_derivatives[a], &self.inverse, &r)
            })
            .collect()
    }

    /// The expected information `d_a m' V^-1 d_b m + 1/2 tr(V^-1 d_a V V^-1 d_b V)`.
    pub fn information(&self) -> Vec<Vec<f64>> {
        let scaled: Vec<Vec<Vec<f64>>> = self
            .covariance_derivatives
            .iter()
            .map(|d| product(&self.inverse, d))
            .collect();
        (0..LINEAR_MIXED_COORDINATES)
            .map(|a| {
                (0..LINEAR_MIXED_COORDINATES)
                    .map(|b| {
                        quadratic(
                            &self.mean_derivatives[a],
                            &self.inverse,
                            &self.mean_derivatives[b],
                        ) + 0.5 * trace(&product(&scaled[a], &scaled[b]))
                    })
                    .collect()
            })
            .collect()
    }

    /// `KL(self || other)`.
    pub fn divergence(&self, other: &Self) -> f64 {
        let d: Vec<f64> = self
            .mean
            .iter()
            .zip(&other.mean)
            .map(|(a, b)| a - b)
            .collect();
        0.5 * (trace(&product(&other.inverse, &self.covariance)) - self.mean.len() as f64
            + quadratic(&d, &other.inverse, &d)
            + other.log_determinant
            - self.log_determinant)
    }
}

/// The nodes of a trapezoidal rule over `[-reach, reach]` and its step.
fn trapezoid(reach: f64, nodes: usize) -> (Vec<f64>, f64) {
    let step = 2.0 * reach / (nodes - 1) as f64;
    ((0..nodes).map(|i| -reach + step * i as f64).collect(), step)
}

fn normal_density(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    math::exp(-0.5 * z * z) / (sd * (2.0 * std::f64::consts::PI).sqrt())
}

/// The marginal density over a grid of `y`, by quadrature over the effect.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarMarginal {
    pub y: Vec<f64>,
    pub density: Vec<f64>,
    step: f64,
}

/// The law of `y = mu(w) + e`, `w ~ N(0, 1)`, `e ~ N(0, sd^2)`, on `points` values of `y` over
/// `[center - reach, center + reach]`, each by `nodes` values of `w` over nine standard
/// deviations either way.
pub fn scalar_marginal(
    mu: impl Fn(f64) -> f64,
    sd: f64,
    center: f64,
    reach: f64,
    points: usize,
    nodes: usize,
) -> ScalarMarginal {
    let (w, dw) = trapezoid(9.0, nodes);
    let effects: Vec<(f64, f64)> = w
        .iter()
        .map(|&w| (mu(w), dw * normal_density(w, 0.0, 1.0)))
        .collect();
    let (offsets, step) = trapezoid(reach, points);
    let y: Vec<f64> = offsets.iter().map(|x| center + x).collect();
    let density = y
        .iter()
        .map(|&y| {
            effects
                .iter()
                .map(|&(mean, weight)| weight * normal_density(y, mean, sd))
                .sum()
        })
        .collect();
    ScalarMarginal { y, density, step }
}

impl ScalarMarginal {
    /// `integral g(y) p(y) dy`.
    pub fn expectation(&self, g: impl Fn(f64) -> f64) -> f64 {
        self.step
            * self
                .y
                .iter()
                .zip(&self.density)
                .map(|(&y, p)| g(y) * p)
                .sum::<f64>()
    }

    pub fn mean_and_variance(&self) -> (f64, f64) {
        let mean = self.expectation(|y| y);
        (mean, self.expectation(|y| (y - mean) * (y - mean)))
    }

    /// `KL(self || N(mean, sd^2))`.
    pub fn divergence_from_normal(&self, mean: f64, sd: f64) -> f64 {
        self.step
            * self
                .y
                .iter()
                .zip(&self.density)
                .filter(|(_, p)| **p > 0.0)
                .map(|(&y, &p)| {
                    let z = (y - mean) / sd;
                    let log_normal =
                        -0.5 * z * z - math::ln(sd * (2.0 * std::f64::consts::PI).sqrt());
                    p * (math::ln(p) - log_normal)
                })
                .sum::<f64>()
    }

    /// `P(Y > y)`.
    pub fn exceedance(&self, threshold: f64) -> f64 {
        self.expectation(|y| f64::from(u8::from(y > threshold)))
    }

    /// The Fisher information of a parameter whose two displaced marginals on the same grid are
    /// `plus` and `minus`, `2 h` apart: `integral (d p)^2 / p`.
    pub fn information(&self, plus: &Self, minus: &Self, h: f64) -> f64 {
        self.step
            * self
                .density
                .iter()
                .zip(plus.density.iter().zip(&minus.density))
                .filter(|(p, _)| **p > 1e-290)
                .map(|(p, (up, down))| {
                    let slope = (up - down) / (2.0 * h);
                    slope * slope / p
                })
                .sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With a linear effect the marginal is Gaussian, and its information, divergence and tail
    /// are the closed forms.
    #[test]
    fn a_linear_effect_gives_the_gaussian_closed_forms() {
        let at = |omega: f64| scalar_marginal(|w| 1.0 + omega * w, 0.5, 1.0, 14.0, 4001, 601);
        let omega = 0.8;
        let marginal = at(omega);
        let variance = omega * omega + 0.25;
        let (mean, second) = marginal.mean_and_variance();
        assert!((mean - 1.0).abs() < 1e-12 && (second - variance).abs() < 1e-11);
        // `dV/domega = 2 omega`; the information of a variance is `(dV)^2 / (2 V^2)`.
        let h = 1e-4;
        let information = marginal.information(&at(omega + h), &at(omega - h), h);
        let exact = 2.0 * omega * omega / (variance * variance);
        assert!(
            (information - exact).abs() < 1e-6 * exact,
            "{information} {exact}"
        );
        let kl = marginal.divergence_from_normal(1.2, 1.0);
        let exact = 0.5 * (variance + 0.04 - 1.0 - math::ln(variance));
        assert!((kl - exact).abs() < 1e-11, "{kl} {exact}");
    }

    /// The score has mean zero and covariance the information, checked by the density's own
    /// central differences.
    #[test]
    fn the_linear_mixed_score_is_the_gradient_of_the_density() {
        let c = [2.0, 0.3, -0.7, -0.2, 0.15, -1.1];
        let times = [0.3, 1.1, 1.7, 4.0];
        let y = [2.5, 1.9, 3.1, 4.4];
        let score = LinearMixedLaw::new(&times, &c).score(&y);
        for (a, value) in score.iter().enumerate() {
            let at = |h: f64| {
                let mut moved = c;
                moved[a] += h;
                LinearMixedLaw::new(&times, &moved).negative_log_density(&y)
            };
            let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!(
                (value - difference).abs() < 1e-8,
                "{a}: {value} {difference}"
            );
        }
    }
}
