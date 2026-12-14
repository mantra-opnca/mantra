//! Independent reference for the adaptive Gauss-Hermite subject marginal (issue #252).
//!
//! This module shares **no scientific algorithm** with production's `AdaptiveGaussHermiteContinuous`
//! (`mantra-engine::agq`, `mantra-information::agq_closure`). It takes the normalized conditional
//! objective `Q(eta)` as a plain closure and rebuilds everything from it:
//!
//! - the conditional mode by damped Newton on central finite differences of `Q` (production uses
//!   the exact derivative jets and its own trust-region/Newton search),
//! - the Hessian by central second differences (production reads it from the exact jet),
//! - the Hermite rule by Newton iteration on the physicists' recurrence with the closed-form
//!   weights `w_i = 2^(n-1) n! sqrt(pi) / (n H_(n-1)(x_i))^2` (production uses Golub-Welsch),
//! - the inverse and the lower Cholesky factor of `H^-1` by Gauss-Jordan and the textbook recurrence,
//! - the node sum by a plain two-pass log-sum-exp over every node.
//!
//! Differentiating the objective is left to the caller: a finite difference of
//! [`reference_agq_nll`] over the population parameters, re-solving the mode each time, is the
//! reference gradient and Hessian ("reoptimizes the mode and finite-differences its own AGQ
//! objective").
//!
//! The deliberately wrong [`Variant`]s are the plausible implementation errors the issue names; a
//! production implementation that agrees with `Variant::Correct` and disagrees with each of them
//! by more than the agreement tolerance is evidence the tests can tell them apart.

use mantra_types::math;
use std::f64::consts::PI;

/// The correct rule or one plausible wrong implementation of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Variant {
    Correct,
    /// Omits the `exp(|x|^2)` correction that undoes the Gauss-Hermite weight.
    OmitGaussianCorrection,
    /// Scales the grid by `H` instead of `H^-1` (a factor with `L L^T = H`).
    ScaleByHessian,
    /// The *correct* integral on the other orientation of the grid: `A = L_H^-T` with `H = L_H
    /// L_H^T` (upper triangular, the convention of FeRx's `ferx-core`), instead of the lower
    /// Cholesky factor of `H^-1`. It is not a mutant: both factors satisfy `A A^T = H^-1` and both
    /// converge to the true integral; at a finite `n` they differ.
    InverseTransposeCholesky,
    /// Drops the `(q/2) ln(2 pi)` normalization constant.
    DropNormalization,
    /// Skips nodes whose raw one-dimensional Hermite weight is below the threshold (pruning by
    /// raw weight, not by posterior weight).
    PruneByRawWeight(f64),
}

/// A subject's reference marginal.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceAgq {
    /// `1/2 ln|H| - q/2 ln(2 pi) - ln sum_k exp(g_k)`.
    pub nll: f64,
    pub mode: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// The one-node Laplace term `Q(mode) + 1/2 ln|H| - q/2 ln(2 pi)`.
    pub laplace_nll: f64,
    pub nodes_evaluated: usize,
}

/// Physicists' Hermite nodes and probability weights `w_i / sqrt(pi)` (summing to one), by Newton
/// iteration on `H_n` (`H_n' = 2 n H_(n-1)`) from asymptotic starting values, positive roots
/// first (largest to smallest), then mirrored.
///
/// `H_n` is carried unnormalized and overflows near `n = 180`; a rule whose weights do not sum to
/// one is refused here, never returned.
pub fn hermite_rule(n: usize) -> Vec<(f64, f64)> {
    assert!(n >= 1);
    if n == 1 {
        return vec![(0.0, 1.0)];
    }
    // H_n(x) and H_(n-1)(x) by the recurrence H_(k+1) = 2x H_k - 2k H_(k-1).
    let eval = |x: f64| -> (f64, f64) {
        let (mut previous, mut current) = (1.0_f64, 2.0 * x);
        for k in 1..n {
            let next = 2.0 * x * current - 2.0 * k as f64 * previous;
            previous = current;
            current = next;
        }
        (current, previous)
    };
    let count = n.div_ceil(2);
    let nf = n as f64;
    let mut positive: Vec<f64> = Vec::with_capacity(count);
    let mut z = 0.0_f64;
    for i in 0..count {
        z = match i {
            0 => (2.0 * nf + 1.0).sqrt() - 1.85575 * math::powf(2.0 * nf + 1.0, -1.0 / 6.0),
            1 => z - 1.14 * math::powf(nf, 0.426) / z,
            2 => 1.86 * z - 0.86 * positive[0],
            3 => 1.91 * z - 0.91 * positive[1],
            _ => 2.0 * z - positive[i - 2],
        };
        for _ in 0..100 {
            let (h, h_previous) = eval(z);
            let step = h / (2.0 * nf * h_previous);
            z -= step;
            if step.abs() < 1e-14 * z.abs().max(1e-3) {
                break;
            }
        }
        positive.push(z);
    }
    let mut roots: Vec<f64> = Vec::with_capacity(n);
    for &r in &positive {
        // For odd n the smallest "positive" root is zero: keep it once, with no mirror.
        if r.abs() < 1e-10 {
            roots.push(0.0);
        } else {
            roots.push(r);
            roots.push(-r);
        }
    }
    roots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(
        roots.len(),
        n,
        "Hermite root finding lost a root at n = {n}"
    );
    // w_i = 2^(n-1) n! sqrt(pi) / (n H_(n-1)(x_i))^2 ; divide by sqrt(pi) for the probability weight.
    let log_factor =
        ((n - 1) as f64) * math::ln(2.0_f64) + (1..=n).map(|k| math::ln(k as f64)).sum::<f64>();
    let rule: Vec<(f64, f64)> = roots
        .iter()
        .map(|&x| {
            let (_, h_previous) = eval(x);
            let weight = math::exp(log_factor - 2.0 * math::ln(nf * h_previous.abs()));
            (x, weight)
        })
        .collect();
    let total: f64 = rule.iter().map(|r| r.1).sum();
    assert!(
        (total - 1.0).abs() < 1e-8,
        "the reference Hermite rule of {n} nodes lost its weights: they sum to {total}"
    );
    rule
}

pub(crate) fn gauss_jordan_inverse(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut m: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| m[x][col].abs().partial_cmp(&m[y][col].abs()).unwrap())
            .unwrap();
        m.swap(col, pivot);
        let diagonal = m[col][col];
        for value in &mut m[col] {
            *value /= diagonal;
        }
        for row in 0..n {
            if row != col {
                let factor = m[row][col];
                if factor != 0.0 {
                    let pivot_row = m[col].clone();
                    for (target, source) in m[row].iter_mut().zip(&pivot_row) {
                        *target -= factor * source;
                    }
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

pub(crate) fn cholesky_lower(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let pivot = a[i][i] - sum;
                if pivot.is_nan() || pivot <= 0.0 {
                    return None;
                }
                l[i][j] = pivot.sqrt();
            } else {
                l[i][j] = (a[i][j] - sum) / l[j][j];
            }
        }
    }
    Some(l)
}

fn log_det_from_cholesky(l: &[Vec<f64>]) -> f64 {
    2.0 * l
        .iter()
        .enumerate()
        .map(|(i, row)| math::ln(row[i]))
        .sum::<f64>()
}

/// Central-difference gradient and Hessian of `q` at `x` with a per-coordinate step.
pub fn fd_gradient_hessian<F: Fn(&[f64]) -> f64>(
    q: &F,
    x: &[f64],
    step: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = x.len();
    let at = |di: &[(usize, f64)]| -> f64 {
        let mut p = x.to_vec();
        for &(i, d) in di {
            p[i] += d;
        }
        q(&p)
    };
    let centre = q(x);
    let h: Vec<f64> = x.iter().map(|v| step * v.abs().max(1.0)).collect();
    let gradient: Vec<f64> = (0..n)
        .map(|i| (at(&[(i, h[i])]) - at(&[(i, -h[i])])) / (2.0 * h[i]))
        .collect();
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        hessian[i][i] = (at(&[(i, h[i])]) - 2.0 * centre + at(&[(i, -h[i])])) / (h[i] * h[i]);
        for j in 0..i {
            let value = (at(&[(i, h[i]), (j, h[j])])
                - at(&[(i, h[i]), (j, -h[j])])
                - at(&[(i, -h[i]), (j, h[j])])
                + at(&[(i, -h[i]), (j, -h[j])]))
                / (4.0 * h[i] * h[j]);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    (gradient, hessian)
}

/// Damped Newton on finite differences of `q` from `start`; returns the mode, or `None` if it does
/// not reach one. A central difference of `Q` cannot resolve a gradient below roughly
/// `eps * |Q| / h`, so the search stops on a vanishing step as well as on a small gradient, and the
/// final point is accepted only if its gradient is small in absolute terms.
pub fn fd_newton_mode<F: Fn(&[f64]) -> f64>(q: &F, start: &[f64]) -> Option<Vec<f64>> {
    let mut x = start.to_vec();
    let mut last_norm = f64::INFINITY;
    for _ in 0..500 {
        let (gradient, hessian) = fd_gradient_hessian(q, &x, 1e-4);
        last_norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if last_norm < 1e-8 {
            return Some(x);
        }
        // Shift the Hessian until it is positive definite (textbook Levenberg damping).
        let mut damping = 0.0;
        let step = loop {
            let mut shifted = hessian.clone();
            for (i, row) in shifted.iter_mut().enumerate() {
                row[i] += damping;
            }
            if cholesky_lower(&shifted).is_some() {
                let inverse = gauss_jordan_inverse(&shifted);
                break inverse
                    .iter()
                    .map(|row| -row.iter().zip(&gradient).map(|(a, b)| a * b).sum::<f64>())
                    .collect::<Vec<f64>>();
            }
            damping = if damping == 0.0 { 1e-6 } else { damping * 10.0 };
            if damping > 1e12 {
                return None;
            }
        };
        let value = q(&x);
        let mut length = 1.0;
        let accepted = loop {
            let trial: Vec<f64> = x.iter().zip(&step).map(|(a, s)| a + length * s).collect();
            if q(&trial) <= value {
                break Some(trial);
            }
            length *= 0.5;
            if length < 1e-14 {
                break None;
            }
        };
        match accepted {
            Some(trial) => {
                let moved: f64 = trial
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                x = trial;
                if moved < 1e-12 {
                    break;
                }
            }
            // No descent step exists at the resolution of the objective: this is as good as a
            // finite-difference search gets.
            None => break,
        }
    }
    (last_norm < 1e-4).then_some(x)
}

/// The reference subject marginal under `variant`, with `nodes` nodes per dimension, started from
/// `start`. `q` must be the fully normalized conditional objective (prior included).
pub fn reference_agq_nll<F: Fn(&[f64]) -> f64>(
    q: &F,
    start: &[f64],
    nodes: usize,
    variant: Variant,
) -> Option<ReferenceAgq> {
    let dimension = start.len();
    let mode = fd_newton_mode(q, start)?;
    // A tighter step for the Hessian than for the Newton search: the node placement depends on it.
    let (_, hessian) = fd_gradient_hessian(q, &mode, 2e-4);
    let l_h = cholesky_lower(&hessian)?;
    let half_log_det = 0.5 * log_det_from_cholesky(&l_h);
    let q_mode = q(&mode);
    let normalization = match variant {
        Variant::DropNormalization => 0.0,
        _ => 0.5 * dimension as f64 * math::ln(2.0 * PI),
    };
    let laplace_nll = q_mode + half_log_det - 0.5 * dimension as f64 * math::ln(2.0 * PI);
    // The scale factor: `L L^T = H^-1` (correct) or `L L^T = H` (the wrong variant).
    let scale = match variant {
        Variant::ScaleByHessian => l_h.clone(),
        Variant::InverseTransposeCholesky => transpose_of(&gauss_jordan_inverse(&l_h)),
        _ => cholesky_lower(&gauss_jordan_inverse(&hessian))?,
    };
    let rule = hermite_rule(nodes);
    let min_raw_weight = match variant {
        Variant::PruneByRawWeight(threshold) => Some(threshold),
        _ => None,
    };
    let mut terms: Vec<f64> = Vec::new();
    let mut index = vec![0usize; dimension];
    loop {
        let weight: f64 = index.iter().map(|&i| rule[i].1).product();
        let skip = min_raw_weight.is_some_and(|t| index.iter().any(|&i| rule[i].1 < t));
        if !skip {
            // eta = mode + sqrt(2) L x
            let x: Vec<f64> = index.iter().map(|&i| rule[i].0).collect();
            let eta: Vec<f64> = (0..dimension)
                .map(|a| {
                    mode[a]
                        + std::f64::consts::SQRT_2
                            * (0..dimension).map(|b| scale[a][b] * x[b]).sum::<f64>()
                })
                .collect();
            let correction = match variant {
                Variant::OmitGaussianCorrection => 0.0,
                _ => x.iter().map(|v| v * v).sum::<f64>(),
            };
            terms.push(math::ln(weight) + correction - q(&eta));
        }
        let mut axis = dimension;
        loop {
            if axis == 0 {
                let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let log_sum = max + math::ln(terms.iter().map(|t| math::exp(t - max)).sum::<f64>());
                return Some(ReferenceAgq {
                    nll: half_log_det - normalization - log_sum,
                    mode,
                    hessian,
                    laplace_nll,
                    nodes_evaluated: terms.len(),
                });
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < rule.len() {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// A grid fixed at one parameter point: the nodes `eta_k`, `ln p_k + |x_k|^2`, and `1/2 ln|H|`.
/// Evaluating a *different* `Q` on it ([`frozen_grid_nll`]) is the "freeze the adaptive nodes"
/// mistake: a finite difference of that function ignores how the nodes move with the parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceGrid {
    pub etas: Vec<Vec<f64>>,
    pub log_weights: Vec<f64>,
    pub half_log_det: f64,
    pub dimension: usize,
}

fn transpose_of(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    (0..n)
        .map(|i| (0..n).map(|j| matrix[j][i]).collect())
        .collect()
}

/// The correct reference grid at `q`'s own mode.
pub fn reference_agq_grid<F: Fn(&[f64]) -> f64>(
    q: &F,
    start: &[f64],
    nodes: usize,
) -> Option<ReferenceGrid> {
    reference_agq_grid_with(q, start, nodes, Variant::Correct)
}

/// The reference grid under `variant`'s orientation: `Variant::InverseTransposeCholesky` is the
/// other (correct) factor, every other variant is the default one.
pub fn reference_agq_grid_with<F: Fn(&[f64]) -> f64>(
    q: &F,
    start: &[f64],
    nodes: usize,
    variant: Variant,
) -> Option<ReferenceGrid> {
    let dimension = start.len();
    let mode = fd_newton_mode(q, start)?;
    let (_, hessian) = fd_gradient_hessian(q, &mode, 2e-4);
    let l_h = cholesky_lower(&hessian)?;
    let scale = match variant {
        Variant::InverseTransposeCholesky => transpose_of(&gauss_jordan_inverse(&l_h)),
        _ => cholesky_lower(&gauss_jordan_inverse(&hessian))?,
    };
    let rule = hermite_rule(nodes);
    let mut etas = Vec::new();
    let mut log_weights = Vec::new();
    let mut index = vec![0usize; dimension];
    loop {
        let x: Vec<f64> = index.iter().map(|&i| rule[i].0).collect();
        let weight: f64 = index.iter().map(|&i| rule[i].1).product();
        etas.push(
            (0..dimension)
                .map(|a| {
                    mode[a]
                        + std::f64::consts::SQRT_2
                            * (0..dimension).map(|b| scale[a][b] * x[b]).sum::<f64>()
                })
                .collect(),
        );
        log_weights.push(math::ln(weight) + x.iter().map(|v| v * v).sum::<f64>());
        let mut axis = dimension;
        loop {
            if axis == 0 {
                return Some(ReferenceGrid {
                    etas,
                    log_weights,
                    half_log_det: 0.5 * log_det_from_cholesky(&l_h),
                    dimension,
                });
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < rule.len() {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// `1/2 ln|H| - q/2 ln(2 pi) - ln sum_k exp(log_weight_k - Q(eta_k))` on a frozen grid.
pub fn frozen_grid_nll<F: Fn(&[f64]) -> f64>(grid: &ReferenceGrid, q: &F) -> f64 {
    let terms: Vec<f64> = grid
        .etas
        .iter()
        .zip(&grid.log_weights)
        .map(|(eta, log_weight)| log_weight - q(eta))
        .collect();
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let log_sum = max + math::ln(terms.iter().map(|t| math::exp(t - max)).sum::<f64>());
    grid.half_log_det - 0.5 * grid.dimension as f64 * math::ln(2.0 * PI) - log_sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "lost its weights")]
    fn a_hermite_rule_whose_polynomial_overflows_is_refused() {
        hermite_rule(200);
    }

    #[test]
    fn hermite_rule_matches_known_values_and_integrates_moments() {
        let two = hermite_rule(2);
        assert!((two[0].0 + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!((two[0].1 - 0.5).abs() < 1e-12);
        let three = hermite_rule(3);
        assert!((three[0].0 + 1.224_744_871_391_589).abs() < 1e-12);
        assert!((three[1].1 - 2.0 / 3.0).abs() < 1e-12);
        for n in 1..=15 {
            let rule = hermite_rule(n);
            let total: f64 = rule.iter().map(|r| r.1).sum();
            assert!((total - 1.0).abs() < 1e-10, "n={n}: {total}");
            // E[x^2] under the physicists' weight exp(-x^2)/sqrt(pi) is 1/2.
            if n >= 2 {
                let second: f64 = rule.iter().map(|r| r.1 * r.0 * r.0).sum();
                assert!((second - 0.5).abs() < 1e-10, "n={n}: {second}");
            }
        }
    }

    /// A Gaussian `Q` is integrated exactly by every rule, so every node count and every
    /// non-pruning variant that keeps the correction, the scale and the constants must agree with
    /// the closed form `1/2 ln|H|`-corrected value; each wrong variant must not.
    #[test]
    fn variants_are_distinguishable_on_a_non_gaussian_objective() {
        // A skewed 2-D objective: exponential-linked data term plus a Gaussian prior.
        let q = |e: &[f64]| -> f64 {
            let r = 2.0 - math::exp(-0.5 + e[0]) * math::exp(0.8 + 0.3 * e[1]);
            0.5 * r * r / 0.5 + 0.5 * (e[0] * e[0] / 0.6 + e[1] * e[1] / 0.9)
        };
        let correct = reference_agq_nll(&q, &[0.0, 0.0], 7, Variant::Correct).unwrap();
        for wrong in [
            Variant::OmitGaussianCorrection,
            Variant::ScaleByHessian,
            Variant::DropNormalization,
            Variant::PruneByRawWeight(0.05),
        ] {
            let other = reference_agq_nll(&q, &[0.0, 0.0], 7, wrong).unwrap();
            assert!(
                (other.nll - correct.nll).abs() > 1e-3,
                "{wrong:?} is indistinguishable from the correct rule"
            );
        }
        // The converged ladder: more nodes move toward a fixed limit.
        let more = reference_agq_nll(&q, &[0.0, 0.0], 15, Variant::Correct).unwrap();
        let most = reference_agq_nll(&q, &[0.0, 0.0], 21, Variant::Correct).unwrap();
        assert!((more.nll - most.nll).abs() < (correct.nll - most.nll).abs());
    }

    #[test]
    fn one_node_is_the_laplace_term() {
        let q = |e: &[f64]| 0.5 * e[0] * e[0] + 0.1 * e[0].powi(4) + 0.2 * e[0];
        let one = reference_agq_nll(&q, &[0.0], 1, Variant::Correct).unwrap();
        assert!((one.nll - one.laplace_nll).abs() < 1e-12);
    }
}
