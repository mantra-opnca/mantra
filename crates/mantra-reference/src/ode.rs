//! Independent closed-form oracle for linear `GenericOde` fixtures — algorithmically unrelated to
//! both diffsol's adaptive BDF stepper (`mantra_engine::ode`) and to `mantra-model`'s own
//! forward-mode `Expression`/`DualNumber` evaluator, per AGENTS.md's "the production and
//! reference paths may share types, but not scientific algorithms." Ports the deterministic
//! matrix-exponential approach validated in `validation/solver-spike/README.md`
//! (`spikes/diffsol-solver-spike/src/matrix.rs`, scaling-and-squaring plus a fixed-order Taylor
//! sum — never an adaptive/error-controlled step) as a permanent, checked-in reference, rather
//! than reused from that throwaway spike crate.
//!
//! Callers hand-write the linear system's matrix `A(p)` and its parameter derivatives `dA/dp_k`
//! directly from a fixture's own known structure (see
//! `crates/mantra-engine/examples/ode_independent_oracle_validation.rs`) — never derived from the
//! model's own compiled `Expression` tree, which would defeat the independence this oracle is for.

pub type Mat = Vec<Vec<f64>>;

fn zeros(n: usize) -> Mat {
    vec![vec![0.0; n]; n]
}

fn identity(n: usize) -> Mat {
    let mut m = zeros(n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let k = b.len();
    let m = b.first().map_or(0, |row| row.len());
    let mut out = zeros_rect(n, m);
    for i in 0..n {
        for l in 0..k {
            let a_il = a[i][l];
            if a_il == 0.0 {
                continue;
            }
            for j in 0..m {
                out[i][j] += a_il * b[l][j];
            }
        }
    }
    out
}

fn zeros_rect(rows: usize, cols: usize) -> Mat {
    vec![vec![0.0; cols]; rows]
}

fn matvec(a: &Mat, x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(v, xi)| v * xi).sum())
        .collect()
}

/// `exp(a * t)` via scaling-and-squaring with a fixed-order (30-term) Taylor sum: a deterministic
/// evaluation of a well-defined analytic function, never an adaptive/error-controlled ODE step.
pub fn expm(a: &Mat, t: f64) -> Mat {
    let n = a.len();
    let at: Mat = a
        .iter()
        .map(|row| row.iter().map(|x| x * t).collect())
        .collect();
    let norm = at
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    let squarings = (norm / 0.25).log2().ceil().max(0.0) as u32;
    let scale = 1.0 / 2f64.powi(squarings as i32);
    let scaled: Mat = at
        .iter()
        .map(|row| row.iter().map(|x| x * scale).collect())
        .collect();

    const TERMS: usize = 30;
    let mut sum = identity(n);
    let mut term = identity(n);
    for k in 1..=TERMS {
        term = matmul(&term, &scaled);
        for row in term.iter_mut() {
            for value in row.iter_mut() {
                *value /= k as f64;
            }
        }
        for (sum_row, term_row) in sum.iter_mut().zip(&term) {
            for (s, t) in sum_row.iter_mut().zip(term_row) {
                *s += t;
            }
        }
    }
    let mut result = sum;
    for _ in 0..squarings {
        result = matmul(&result, &result);
    }
    result
}

/// Solves the linear ODE `dy/dt = a * y`, `y(0) = y0`, together with its exact parameter
/// sensitivities `dy/dp_k` for each `da[k] = dA/dp_k` (`dy0/dp_k = 0` throughout — appropriate for
/// a bolus-only initial condition, since a dose amount is data, not a model parameter, and
/// carries no derivative). Builds the block-lower-triangular augmented system
/// `dz/dt = b * z`, `z(0) = [y0; 0; ...; 0]`, where block `0` is `y` and block `k+1` is
/// `dy/dp_k`: `b`'s diagonal blocks are all `a` (`dy/dt = a*y`, `d(dy/dp_k)/dt = a*(dy/dp_k) + ...`)
/// and block `k+1`'s off-diagonal coupling into the `y` columns is `da[k]`. This is an exact
/// closed-form evaluation, `z(t) = expm(b, t) * z(0)` — not a finite-difference or
/// numerically-solved sensitivity equation.
pub fn linear_ode_state_and_sensitivity(
    a: &Mat,
    da: &[Mat],
    y0: &[f64],
    t: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let k = da.len();
    let dim = n * (k + 1);
    let mut b = zeros(dim);
    for block in 0..=k {
        let row = block * n;
        for i in 0..n {
            for j in 0..n {
                b[row + i][row + j] = a[i][j];
            }
        }
        if block > 0 {
            for i in 0..n {
                for j in 0..n {
                    b[row + i][j] = da[block - 1][i][j];
                }
            }
        }
    }
    let mut z0 = vec![0.0; dim];
    z0[..n].copy_from_slice(y0);
    let expb = expm(&b, t);
    let z = matvec(&expb, &z0);
    let y = z[..n].to_vec();
    let sensitivities = (0..k)
        .map(|block| z[(block + 1) * n..(block + 2) * n].to_vec())
        .collect();
    (y, sensitivities)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expm_scalar_matches_exp_decay() {
        let k = 0.37_f64;
        let t = 2.5_f64;
        let a: Mat = vec![vec![-k]];
        let m = expm(&a, t);
        let expected = (-k * t).exp();
        assert!((m[0][0] - expected).abs() < 1e-12);
    }

    #[test]
    fn linear_ode_matches_scalar_closed_form_and_sensitivity() {
        // dy/dt = -k*y, y(0) = dose; dy/dk = -t*dose*exp(-k*t).
        let k = 0.2_f64;
        let dose = 100.0;
        let t = 3.0_f64;
        let a: Mat = vec![vec![-k]];
        let da: Mat = vec![vec![-1.0]];
        let (y, sensitivity) = linear_ode_state_and_sensitivity(&a, &[da], &[dose], t);
        let expected_y = dose * (-k * t).exp();
        let expected_dy_dk = -t * dose * (-k * t).exp();
        assert!((y[0] - expected_y).abs() / expected_y.abs() < 1e-10);
        assert!((sensitivity[0][0] - expected_dy_dk).abs() / expected_dy_dk.abs() < 1e-8);
    }

    #[test]
    fn two_state_mass_conservation_holds_without_elimination() {
        // dA1/dt = -k12*A1 + k21*A2 ; dA2/dt = k12*A1 - k21*A2 (no elimination): total mass is
        // conserved exactly, an algebraic identity independent of any numerical solve.
        let k12 = 0.1_f64;
        let k21 = 0.04_f64;
        let a: Mat = vec![vec![-k12, k21], vec![k12, -k21]];
        for &t in &[0.5, 1.0, 5.0, 50.0] {
            let m = expm(&a, t);
            let x = matvec(&m, &[500.0, 0.0]);
            assert!(
                (x[0] + x[1] - 500.0).abs() < 1e-6,
                "t={t}: total={}",
                x[0] + x[1]
            );
        }
    }
}
