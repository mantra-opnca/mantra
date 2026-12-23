//! The implicit-adjoint `LaplaceContinuous` gradient under the contracted adjoint (issue #455).
//!
//! With `eta = B(c) w`, `Q = g + w'w / 2` and `H = Q_ww` at the mode, the gradient over
//! `x = [theta; c]` is the partial derivative of `Q + 1/2 log det H - lambda' Q_w`, with
//! `H lambda = d_w (1/2 log det H)`, holding `w`, `lambda` and `H^-1`. The engine's pass
//! ([`mantra_engine::contracted_adjoint`]) gives every derivative of `g` this reads from one
//! forward solve and one backward sweep, along the directions `D = B V` with `V V' = H^-1`
//! (`V = L^-T`, `H = L L'`):
//!
//! - `stop = d (g + 1/2 sum_j d^2 g[D_j, D_j])`, whose second part is `1/2 tr(H^-1 dH)`;
//! - `direct = dg`, so that `phi = B' (stop_eta - direct_eta)` is `d_w (1/2 log det H)`;
//! - `mixed_j = D_j (dg)`. As `B lambda = D c` with `c = L^-1 phi`, the mode's correction
//!   `-lambda' Q_wx` is `-sum_j c_j mixed_j`, and no second sweep is needed for it.
//!
//! A chart coordinate moves `B`, so it is read through `<N, dB/dc>`: `N = stop_eta w' + (G D) V'`
//! with the mode held, and `-((G D c) w' + direct_eta lambda')` for its correction.

use mantra_engine::contracted_adjoint::ContractedAdjoint;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use mantra_data::SubjectEvents;

use crate::moving_basis::MovingBasis;

pub use mantra_engine::contracted_adjoint::{refusal, ContractedWork};

/// One subject's gradient over `[free theta; chart]`, split as the adjoint gradient is, with the
/// first part split again.
pub(crate) struct ContractedGradient {
    /// `Q_x`: the direct term.
    pub direct: Vec<f64>,
    /// `Q_x + 1/2 tr(H^-1 dH/dx)`: the mode held fixed.
    pub stop: Vec<f64>,
    /// `-lambda' Q_wx`: the mode's own correction.
    pub correction: Vec<f64>,
    /// `B lambda`.
    pub mu: Vec<f64>,
    pub adjoint_solve_relative_residual: f64,
    pub eta_hessian_damping: f64,
    pub work: ContractedWork,
}

/// `L' v = e_j` for each `j`: the columns of `L^-T`, by row and column.
#[allow(clippy::needless_range_loop)]
fn inverse_transpose(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = lower.len();
    let mut v = vec![vec![0.0; k]; k];
    for j in 0..k {
        for i in (0..=j).rev() {
            let known: f64 = (i + 1..=j).map(|m| lower[m][i] * v[m][j]).sum();
            v[i][j] = (if i == j { 1.0 } else { 0.0 } - known) / lower[i][i];
        }
    }
    v
}

fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let columns = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| row.iter().zip(b).map(|(a, b)| a * b[j]).sum())
                .collect()
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The gradient of `subject` (whose covariates `model` holds bound) at the mode `eta`, `w` in
/// `basis`'s latent coordinates. `free_positions` are positions in `[fixed; residual]`, of
/// `theta_count` coordinates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contracted_gradient(
    prepared: &ContractedAdjoint,
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    w: &[f64],
    theta_count: usize,
    free_positions: &[usize],
    basis: &MovingBasis,
    policy: &RuntimePolicy,
) -> Result<ContractedGradient> {
    let b = basis.factor();
    let k = basis.latent_dimension();
    if b.len() != eta.len() || w.len() != k {
        return Err(MantraError::Validation(
            "the moving basis does not match the contracted adjoint's random effects".into(),
        ));
    }
    let mut eta_hessian_damping = 0.0_f64;
    let mut factored = None;
    let pass = prepared.pass(
        model,
        subject,
        eta,
        policy.generic_ode_solver,
        &mut |g: &[Vec<f64>]| {
            // `H = B' G B + I`.
            let g_b = product(g, b);
            let mut h: Vec<Vec<f64>> = (0..k)
                .map(|row| {
                    (0..k)
                        .map(|col| (0..b.len()).map(|a| b[a][row] * g_b[a][col]).sum())
                        .collect()
                })
                .collect();
            for (i, row) in h.iter_mut().enumerate() {
                row[i] += 1.0;
            }
            let lower = mantra_model::cholesky_with_damping_floor(&h, &mut eta_hessian_damping)?;
            let v = inverse_transpose(&lower);
            let directions = product(b, &v);
            factored = Some((h, lower, v));
            Ok(directions)
        },
    )?;
    let (h, lower, v) = factored
        .ok_or_else(|| MantraError::Numerical("the contracted adjoint took no Hessian".into()))?;
    let eta_at = |a: usize| theta_count + a;

    // `phi = B' (1/2 S_eta)`, `c = L^-1 phi`, `lambda = V c`.
    let half_s: Vec<f64> = (0..b.len())
        .map(|a| pass.stop[eta_at(a)] - pass.direct[eta_at(a)])
        .collect();
    let phi: Vec<f64> = (0..k)
        .map(|col| (0..b.len()).map(|a| b[a][col] * half_s[a]).sum())
        .collect();
    let c: Vec<f64> = (0..k)
        .map(|j| (0..=j).map(|i| v[i][j] * phi[i]).sum())
        .collect();
    let lambda: Vec<f64> = v.iter().map(|row| dot(row, &c)).collect();
    debug_assert_eq!(lower.len(), k);
    let mut residual_sq = 0.0;
    for (row, phi) in h.iter().zip(&phi) {
        residual_sq += (dot(row, &lambda) - phi).powi(2);
    }
    let adjoint_solve_relative_residual = residual_sq.sqrt() / dot(&phi, &phi).sqrt().max(1.0);

    let along = |position: usize| dot(&pass.mixed[position][..k], &c);
    let mut direct: Vec<f64> = free_positions.iter().map(|&z| pass.direct[z]).collect();
    let mut stop: Vec<f64> = free_positions.iter().map(|&z| pass.stop[z]).collect();
    let mut correction: Vec<f64> = free_positions.iter().map(|&z| -along(z)).collect();
    let chart = |entry: &dyn Fn(usize, usize) -> f64| -> Result<Vec<f64>> {
        let n: Vec<Vec<f64>> = (0..b.len())
            .map(|a| (0..k).map(|col| entry(a, col)).collect())
            .collect();
        basis.contract_chart_derivative(&n)
    };
    direct.extend(chart(&|a, col| pass.direct[eta_at(a)] * w[col])?);
    stop.extend(chart(&|a, col| {
        pass.stop[eta_at(a)] * w[col] + dot(&pass.mixed[eta_at(a)][..k], &v[col])
    })?);
    correction.extend(chart(&|a, col| {
        -along(eta_at(a)) * w[col] - pass.direct[eta_at(a)] * lambda[col]
    })?);
    Ok(ContractedGradient {
        direct,
        stop,
        correction,
        mu: basis.eta(&lambda),
        adjoint_solve_relative_residual,
        eta_hessian_damping,
        work: pass.work,
    })
}
