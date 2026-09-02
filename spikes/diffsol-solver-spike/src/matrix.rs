//! Small dense matrix helpers and a deterministic matrix exponential.
//!
//! `expm` is the spike's independent oracle primitive: it evaluates the
//! well-defined analytic function `exp(A*t)` via scaling-and-squaring plus a
//! fixed-order Taylor sum (never an adaptive/error-controlled ODE step), so
//! it shares no algorithm with either candidate's stepper. It's generic over
//! [`Real`] so calling it with [`crate::real::Dual`]-valued matrix entries
//! yields exact parameter derivatives of the closed-form solution for free.

use crate::real::Real;

pub type Mat<T> = Vec<Vec<T>>;

pub fn zeros<T: Real>(n: usize) -> Mat<T> {
    (0..n)
        .map(|_| (0..n).map(|_| T::zero()).collect())
        .collect()
}

pub fn identity<T: Real>(n: usize) -> Mat<T> {
    let mut m = zeros::<T>(n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = T::one();
    }
    m
}

pub fn add<T: Real>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    let n = a.len();
    (0..n)
        .map(|i| (0..n).map(|j| a[i][j].clone() + b[i][j].clone()).collect())
        .collect()
}

pub fn scale<T: Real>(a: &Mat<T>, s: f64) -> Mat<T> {
    a.iter()
        .map(|row| row.iter().map(|x| x.clone().scale(s)).collect())
        .collect()
}

pub fn matmul<T: Real>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    let n = a.len();
    let mut out = zeros::<T>(n);
    for i in 0..n {
        for k in 0..n {
            let a_ik = a[i][k].clone();
            for j in 0..n {
                out[i][j] = out[i][j].clone() + a_ik.clone() * b[k][j].clone();
            }
        }
    }
    out
}

pub fn matvec<T: Real>(a: &Mat<T>, x: &[T]) -> Vec<T> {
    let n = a.len();
    (0..n)
        .map(|i| {
            let mut acc = T::zero();
            for j in 0..n {
                acc = acc + a[i][j].clone() * x[j].clone();
            }
            acc
        })
        .collect()
}

pub fn transpose<T: Real>(a: &Mat<T>) -> Mat<T> {
    let n = a.len();
    (0..n)
        .map(|i| (0..n).map(|j| a[j][i].clone()).collect())
        .collect()
}

/// `exp(A * t)` via scaling-and-squaring with a fixed-order Taylor sum.
///
/// The number of Taylor terms is fixed (not adaptively chosen from an error
/// estimate) — only the scaling exponent is picked, from the matrix's
/// nominal magnitude — so the same deterministic evaluation always runs for
/// a given `(a, t)` regardless of any solver's tolerance settings.
pub fn expm<T: Real>(a: &Mat<T>, t: T) -> Mat<T> {
    let n = a.len();
    let at = scale(a, t.value());
    // Re-scale by the *value* magnitude only (fine for both f64 and Dual —
    // the derivative channel just rides along through the fixed squaring
    // count chosen from the nominal/value-only norm).
    let norm: f64 = at
        .iter()
        .flat_map(|row| row.iter())
        .map(|x| x.clone().value().abs())
        .fold(0.0, f64::max)
        .max(1e-300);
    let squarings = (norm / 0.25).log2().ceil().max(0.0) as u32;
    let scale_factor = 1.0 / 2f64.powi(squarings as i32);
    let scaled = scale(&at, scale_factor);

    const TERMS: usize = 30;
    let mut sum = identity::<T>(n);
    let mut term = identity::<T>(n);
    for k in 1..=TERMS {
        term = matmul(&term, &scaled);
        term = scale(&term, 1.0 / k as f64);
        sum = add(&sum, &term);
    }

    let mut result = sum;
    for _ in 0..squarings {
        result = matmul(&result, &result);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Dual;

    #[test]
    fn expm_scalar_matches_exp_decay() {
        // 1x1 case: exp(-k*t).
        let k = 0.37_f64;
        let t = 2.5_f64;
        let a: Mat<f64> = vec![vec![-k]];
        let m = expm(&a, t);
        let expected = (-k * t).exp();
        assert!(
            (m[0][0] - expected).abs() < 1e-12,
            "{} vs {}",
            m[0][0],
            expected
        );
    }

    #[test]
    fn expm_dual_matches_hand_derivative() {
        // d/dk [exp(-k*t)] = -t*exp(-k*t).
        let t = 2.5_f64;
        let k = Dual::variable(0.37, vec![1.0]);
        let a: Mat<Dual> = vec![vec![-k]];
        let m = expm(&a, Dual::constant(t));
        let expected_value = (-0.37_f64 * t).exp();
        let expected_grad = -t * expected_value;
        assert!((m[0][0].value - expected_value).abs() < 1e-10);
        assert!((m[0][0].grad[0] - expected_grad).abs() < 1e-8);
    }

    #[test]
    fn expm_two_state_conserves_mass_when_no_elimination() {
        // dA1/dt = -k12*A1 + k21*A2 ; dA2/dt = k12*A1 - k21*A2 (no elimination).
        let k12 = 0.1_f64;
        let k21 = 0.04_f64;
        let a: Mat<f64> = vec![vec![-k12, k21], vec![k12, -k21]];
        let x0 = [500.0_f64, 0.0];
        for &t in &[0.5, 1.0, 5.0, 50.0] {
            let m = expm(&a, t);
            let x = matvec(&m, &x0);
            let total = x[0] + x[1];
            assert!((total - 500.0).abs() < 1e-6, "t={t}: total={total}");
        }
    }
}
