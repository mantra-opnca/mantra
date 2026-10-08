//! Generic-over-`DualNumber` small matrix exponential for continuous-time hidden-Markov transitions
//! (issue #82, stage 8f).
//!
//! `matrix_exponential.rs` (issue #37) already has a production matrix exponential, but it is plain
//! `f64` with only a first-order directional-sensitivity variant (`matrix_exp_sens`); every other
//! derivative in this codebase is generic over `DualNumber`, giving exact derivatives through
//! whatever order the concrete carrier supports (used, for example, by
//! `mantra_model`'s regularized incomplete gamma/beta, `LgammaP`/`LgammaQ`/`LgammaIx`). This module
//! is that same technique applied to a matrix exponential: `matrix_exp_dual` mirrors
//! `matrix_exponential::matrix_exp`'s Higham-style Padé [6/6] scaling-and-squaring algorithm
//! formula-for-formula, but every arithmetic operation goes through `DualNumber`'s generic
//! `add`/`subtract`/`multiply`/`divide`/`scale` instead of `f64`/`nalgebra`, so the exact derivative
//! of the converged numerical approximation falls out of the same multivariate chain/product rule
//! every other primitive in this crate already carries.
//!
//! A matrix here is a plain `Vec<Vec<T>>` (row-major, square) rather than a `nalgebra::DMatrix<T>`:
//! `DualNumber` implementors carry no `nalgebra::Scalar`/`num_traits` bounds, and hidden-Markov
//! chains are small (every worked example has 2-4 states), so a hand-rolled dense representation
//! costs nothing that matters and avoids a much larger integration surface.

use mantra_model::DualNumber;
use mantra_types::{MantraError, Result};

pub(crate) type Mat<T> = Vec<Vec<T>>;

fn zeros<T: DualNumber>(n: usize, dimension: usize) -> Mat<T> {
    vec![vec![T::constant(0.0, dimension); n]; n]
}

fn identity<T: DualNumber>(n: usize, dimension: usize) -> Mat<T> {
    let mut m = zeros::<T>(n, dimension);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = T::constant(1.0, dimension);
    }
    m
}

fn mat_add<T: DualNumber>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x.add(y)).collect())
        .collect()
}

fn mat_sub<T: DualNumber>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x.subtract(y)).collect())
        .collect()
}

fn mat_scale<T: DualNumber>(a: &Mat<T>, factor: f64) -> Mat<T> {
    a.iter()
        .map(|row| row.iter().map(|x| x.scale(factor)).collect())
        .collect()
}

#[allow(clippy::needless_range_loop)]
fn mat_mul<T: DualNumber>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    let mut out = zeros::<T>(n, dimension);
    for i in 0..n {
        for j in 0..n {
            let mut sum = T::constant(0.0, dimension);
            for k in 0..n {
                sum = sum.add(&a[i][k].multiply(&b[k][j]));
            }
            out[i][j] = sum;
        }
    }
    out
}

/// The 1-norm (max absolute column sum), read from primal values only -- the scaling exponent `m`
/// it decides is a plain-value branch, the same convention `Expression::Select` documents: the
/// branch a floating-point matrix falls into cannot change under an infinitesimal parameter
/// perturbation, so this is exact, not a subgradient choice. Mirrors
/// `matrix_exponential::matrix_exp`'s own norm exactly.
fn norm1<T: DualNumber>(a: &Mat<T>) -> f64 {
    let n = a.len();
    let mut norm = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for row in a.iter().take(n) {
            col_sum += row[j].value().abs();
        }
        if col_sum > norm {
            norm = col_sum;
        }
    }
    norm
}

/// Solves `q * r = p` for `r` by Gaussian elimination with partial pivoting on an augmented
/// `[q | p]` matrix, generic over `T`. Partial pivoting picks the row of largest `|value()|` in the
/// current column -- again a plain-value branch, not a subgradient choice (which row is numerically
/// best-conditioned does not change under an infinitesimal perturbation of a well-posed system).
/// Every elimination step touches every entry of the row it updates: unlike a plain-`f64` solver,
/// this cannot skip an entry whose *value* happens to be zero, because a zero-valued `T` can still
/// carry a nonzero derivative (this is the standard mistake such a generic solver must not make).
#[allow(clippy::needless_range_loop)]
fn lu_solve<T: DualNumber>(q: &Mat<T>, p: &Mat<T>) -> Result<Mat<T>> {
    let n = q.len();
    let width = n + p[0].len();
    let mut aug: Vec<Vec<T>> = (0..n)
        .map(|i| {
            let mut row = q[i].clone();
            row.extend(p[i].iter().cloned());
            row
        })
        .collect();
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_magnitude = aug[col][col].value().abs();
        for row in aug.iter().enumerate().skip(col + 1) {
            let magnitude = row.1[col].value().abs();
            if magnitude > pivot_magnitude {
                pivot_magnitude = magnitude;
                pivot_row = row.0;
            }
        }
        if pivot_magnitude < 1e-300 {
            return Err(MantraError::Numerical(
                "hidden-Markov continuous-time transition: the generator matrix's exp(Q dt) solve \
hit a numerically singular system"
                    .into(),
            ));
        }
        aug.swap(col, pivot_row);
        let pivot = aug[col][col].clone();
        for entry in aug[col].iter_mut().take(width) {
            *entry = entry.divide(&pivot);
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col].clone();
            for c in 0..width {
                let subtrahend = factor.multiply(&aug[col][c]);
                aug[row][c] = aug[row][c].subtract(&subtrahend);
            }
        }
    }
    Ok(aug.into_iter().map(|row| row[n..width].to_vec()).collect())
}

/// Padé [6/6] coefficients, identical to `matrix_exponential::matrix_exp`'s (issue #37) -- the
/// same numerical algorithm, generic over `T` instead of `f64`. The scaling power is asked of
/// the one function every copy asks (`kernel_steps::matrix_exponential::scaling_depth`).
const PADE_C0: f64 = 1.0;
const PADE_C1: f64 = 0.5;
const PADE_C2: f64 = 5.0 / 44.0;
const PADE_C3: f64 = 1.0 / 66.0;
const PADE_C4: f64 = 1.0 / 792.0;
const PADE_C5: f64 = 1.0 / 15840.0;
const PADE_C6: f64 = 1.0 / 665280.0;

/// `exp(a)` for a square matrix `a`, with exact derivatives through whatever order `T` supports.
/// Mirrors `matrix_exponential::matrix_exp`'s Higham-style Padé [6/6] scaling-and-squaring
/// (Higham 2005 / Al-Mohy & Higham 2009) term-for-term, replacing its `nalgebra` arithmetic and LU
/// solve with the generic `mat_*`/`lu_solve` above.
pub(crate) fn matrix_exp_dual<T: DualNumber>(a: &Mat<T>) -> Result<Mat<T>> {
    let n = a.len();
    let dimension = a[0][0].dimension();

    // The scaling power is the kernel approximant's, which is an error and not an endless
    // halving for a generator whose norm is infinite (issue #269).
    let m = crate::kernel_steps::matrix_exponential::scaling_depth(norm1(a))
        .ok_or_else(crate::kernel_steps::matrix_exponential::unbounded_generator)?;
    let scale_factor = 0.5_f64.powi(m);
    let x = mat_scale(a, scale_factor);

    let id = identity::<T>(n, dimension);
    let x2 = mat_mul(&x, &x);
    let x4 = mat_mul(&x2, &x2);
    let x6 = mat_mul(&x4, &x2);

    // Odd terms: U = X * (c1*I + c3*X^2 + c5*X^4).
    let w = mat_add(
        &mat_add(&mat_scale(&id, PADE_C1), &mat_scale(&x2, PADE_C3)),
        &mat_scale(&x4, PADE_C5),
    );
    let u = mat_mul(&x, &w);

    // Even terms: V = c0*I + c2*X^2 + c4*X^4 + c6*X^6.
    let v = mat_add(
        &mat_add(
            &mat_add(&mat_scale(&id, PADE_C0), &mat_scale(&x2, PADE_C2)),
            &mat_scale(&x4, PADE_C4),
        ),
        &mat_scale(&x6, PADE_C6),
    );

    let p = mat_add(&v, &u);
    let q = mat_sub(&v, &u);

    let mut r = lu_solve(&q, &p)?;
    for _ in 0..m {
        r = mat_mul(&r, &r);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{ForwardValue, SecondOrderDual};

    fn from_f64(values: &[Vec<f64>]) -> Mat<f64> {
        values.to_vec()
    }

    /// Runs `matrix_exp_dual` at plain `f64` "duals" (dimension 0) via `ForwardValue`, so the value
    /// alone can be checked against `mantra_reference::ode::expm` -- a structurally independent
    /// oracle (a 30-term Taylor series with scaling and squaring, not this Padé rational
    /// approximant) that already backs `matrix_exponential.rs`'s own tests.
    fn value_only(a: &Mat<f64>) -> Mat<f64> {
        let n = a.len();
        let duals: Mat<ForwardValue> = a
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| ForwardValue {
                        value: v,
                        derivatives: vec![],
                    })
                    .collect()
            })
            .collect();
        let result = matrix_exp_dual(&duals).unwrap();
        (0..n)
            .map(|i| (0..n).map(|j| result[i][j].value).collect())
            .collect()
    }

    #[test]
    fn value_matches_the_independent_taylor_series_oracle() {
        // A 2-state generator: Q = [[-0.5, 0.5], [0.3, -0.3]], at dt = 1.5.
        let q = from_f64(&[vec![-0.5, 0.5], vec![0.3, -0.3]]);
        let dt = 1.5;
        let qt: Mat<f64> = q
            .iter()
            .map(|row| row.iter().map(|v| v * dt).collect())
            .collect();
        let production = value_only(&qt);
        let oracle = mantra_reference::ode::expm(&q, dt);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (production[i][j] - oracle[i][j]).abs() < 1e-11,
                    "[{i}][{j}]: production {} vs oracle {}",
                    production[i][j],
                    oracle[i][j]
                );
            }
        }
        // A valid CTMC transition matrix: nonnegative entries, each row sums to 1.
        for row in &production {
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "row does not sum to 1: {row:?}");
            assert!(
                row.iter().all(|&v| v >= -1e-12),
                "negative transition probability: {row:?}"
            );
        }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        // Q(theta) = [[-theta, theta], [0.4, -0.4]]; differentiate exp(Q*dt) with respect to theta
        // at theta = 0.6, dt = 2.0.
        let dt = 2.0;
        let build = |theta: f64| -> Mat<f64> {
            vec![vec![-theta * dt, theta * dt], vec![0.4 * dt, -0.4 * dt]]
        };
        let h = 1e-6;
        let plus = value_only(&build(0.6 + h));
        let minus = value_only(&build(0.6 - h));
        let fd: Mat<f64> = (0..2)
            .map(|i| {
                (0..2)
                    .map(|j| (plus[i][j] - minus[i][j]) / (2.0 * h))
                    .collect()
            })
            .collect();

        let theta = SecondOrderDual {
            value: 0.6,
            gradient: vec![1.0],
            hessian: mantra_model::FlatSquare::from_flat(1, vec![0.0]),
        };
        let dt_dual = SecondOrderDual::constant(dt, 1);
        let neg_theta_dt = theta.scale(-1.0).multiply(&dt_dual);
        let theta_dt = theta.multiply(&dt_dual);
        let c04dt = SecondOrderDual::constant(0.4 * dt, 1);
        let cneg04dt = SecondOrderDual::constant(-0.4 * dt, 1);
        let q: Mat<SecondOrderDual> = vec![vec![neg_theta_dt, theta_dt], vec![c04dt, cneg04dt]];
        let production = matrix_exp_dual(&q).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (production[i][j].gradient[0] - fd[i][j]).abs() < 1e-5 * (1.0 + fd[i][j].abs()),
                    "[{i}][{j}]: ad {} vs fd {}",
                    production[i][j].gradient[0],
                    fd[i][j]
                );
            }
        }
    }
}
