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

use mantra_engine::contracted_adjoint::{ContractedAdjoint, ContractedAdjointPass, Directions};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, SweepScalar};
use mantra_types::{MantraError, Result};

use mantra_data::SubjectEvents;

use crate::moving_basis::MovingBasis;

pub use mantra_engine::contracted_adjoint::{refusal, ContractedWork};

/// One subject's gradient over `[free theta; chart]`, split as the adjoint gradient is, with the
/// first part split again.
pub(crate) struct ContractedGradient<T = f64> {
    /// `Q_x`: the direct term.
    pub direct: Vec<T>,
    /// `Q_x + 1/2 tr(H^-1 dH/dx)`: the mode held fixed.
    pub stop: Vec<T>,
    /// `-lambda' Q_wx`: the mode's own correction.
    pub correction: Vec<T>,
    pub lambda: Vec<T>,
    pub adjoint_solve_relative_residual: f64,
    pub eta_hessian_damping: f64,
    pub work: ContractedWork,
    /// `V' Q_wx` by coordinate of `[free theta; chart]` and direction, and `V`: the mode moves
    /// along `x'` by `-V (V' Q_wx x')`. Filled where the caller asks for it.
    pub mode: Option<ModeTangent>,
}

/// What a subject's mode does as the population coordinates move.
pub(crate) struct ModeTangent {
    along: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl ModeTangent {
    /// `dw/dx x'`.
    pub fn along(&self, direction: &[f64]) -> Vec<f64> {
        let k = self.v.len();
        let mut inner = vec![0.0; k];
        for (row, x) in self.along.iter().zip(direction) {
            for (inner, entry) in inner.iter_mut().zip(row) {
                *inner += entry * x;
            }
        }
        self.v.iter().map(|row| -dot(row, &inner)).collect()
    }
}

/// `L' v = e_j` for each `j`: the columns of `L^-T`, by row and column.
#[allow(clippy::needless_range_loop)]
fn inverse_transpose<T: SweepScalar>(lower: &[Vec<T>]) -> Vec<Vec<T>> {
    let k = lower.len();
    let mut v = vec![vec![T::constant(0.0); k]; k];
    for j in 0..k {
        for i in (0..=j).rev() {
            let known = T::sum((i + 1..=j).map(|m| lower[m][i] * v[m][j]));
            v[i][j] = (T::constant(if i == j { 1.0 } else { 0.0 }) - known) / lower[i][i];
        }
    }
    v
}

fn product<T: SweepScalar>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>> {
    let columns = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| T::sum(row.iter().zip(b).map(|(a, b)| *a * b[j])))
                .collect()
        })
        .collect()
}

fn dot<T: SweepScalar>(a: &[T], b: &[T]) -> T {
    T::sum(a.iter().zip(b).map(|(a, b)| *a * *b))
}

fn values<T: SweepScalar>(rows: &[Vec<T>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|entry| entry.value()).collect())
        .collect()
}

/// The factor of `h` the gradient takes, its tangents by the same recurrence: a damped factor's
/// are those of the damped matrix, whose shift does not move.
#[allow(clippy::needless_range_loop)]
fn factor<T: SweepScalar>(h: &[Vec<T>], damping: &mut f64) -> Result<Vec<Vec<T>>> {
    let lower = mantra_model::cholesky_with_damping_floor(&values(h), damping)?;
    let mut out: Vec<Vec<T>> = lower
        .iter()
        .map(|row| row.iter().map(|&entry| T::constant(entry)).collect())
        .collect();
    if T::MOVES {
        for j in 0..h.len() {
            let left = h[j][j] - T::sum((0..j).map(|m| out[j][m] * out[j][m]));
            out[j][j] = T::moving(lower[j][j], &[(0.5 / lower[j][j], left)]);
            for i in j + 1..h.len() {
                let left = h[i][j] - T::sum((0..j).map(|m| out[i][m] * out[j][m]));
                let moved = left / out[j][j];
                out[i][j] = T::from_tangents(lower[i][j], |lane| moved.tangent(lane));
            }
        }
    }
    Ok(out)
}

/// `<N, dB/dc_a>` for each chart coordinate, `N` and the chart moving: `chart` holds each lane's
/// direction over the chart.
fn chart_contraction<T: SweepScalar>(
    basis: &MovingBasis,
    n: &[Vec<T>],
    chart: &[Vec<f64>],
) -> Result<Vec<T>> {
    let at = values(n);
    let value = basis.contract_chart_derivative(&at)?;
    let lanes: Vec<Vec<f64>> = chart
        .iter()
        .enumerate()
        .map(|(lane, direction)| {
            let moved: Vec<Vec<f64>> = n
                .iter()
                .map(|row| row.iter().map(|entry| entry.tangent(lane)).collect())
                .collect();
            let mut out = basis.contract_chart_derivative(&moved)?;
            basis.add_chart_second_derivative(&at, direction, &mut out);
            Ok(out)
        })
        .collect::<Result<_>>()?;
    Ok(value
        .into_iter()
        .enumerate()
        .map(|(a, value)| T::from_tangents(value, |lane| lanes[lane][a]))
        .collect())
}

/// Where a subject's gradient is assembled: the basis `b` at the point, the latent mode `w`, each
/// moving with the point, and each lane's direction over the chart.
pub(crate) struct Assembly<'a, T> {
    pub basis: &'a MovingBasis,
    pub b: &'a [Vec<T>],
    pub w: &'a [T],
    pub chart: &'a [Vec<f64>],
    pub theta_count: usize,
    pub free_positions: &'a [usize],
    /// Leaves out the tangent of the contraction's weight, for the test that shows it is needed.
    pub hold_weight: bool,
    pub mode: bool,
}

/// `H = B' G B + I` and `V = L^-T` of its factor.
pub type Factored<T> = (Vec<Vec<T>>, Vec<Vec<T>>);

impl<T: SweepScalar> Assembly<'_, T> {
    /// The gradient from the pass `run` makes with the directions it is handed.
    pub fn gradient(
        &self,
        run: impl FnOnce(&mut Directions<'_, T>) -> Result<ContractedAdjointPass<T>>,
    ) -> Result<ContractedGradient<T>> {
        let mut eta_hessian_damping = 0.0_f64;
        let mut factored = None;
        let pass = run(&mut |g: &[Vec<T>]| {
            let (directions, kept) = self.directions(g, &mut eta_hessian_damping)?;
            factored = Some(kept);
            Ok(directions)
        })?;
        let factored = factored.ok_or_else(|| {
            MantraError::Numerical("the contracted adjoint took no Hessian".into())
        })?;
        self.finish(pass, factored, eta_hessian_damping)
    }

    /// The directions a pass is handed from the random effects' Hessian `g` of its observation
    /// term, with `H = B' G B + I` and `V = L^-T` of its factor, which [`Self::finish`] takes.
    pub fn directions(
        &self,
        g: &[Vec<T>],
        eta_hessian_damping: &mut f64,
    ) -> Result<(Vec<Vec<T>>, Factored<T>)> {
        let b = self.b;
        let k = self.basis.latent_dimension();
        // `H = B' G B + I`.
        let g_b = product(g, b);
        let mut h: Vec<Vec<T>> = (0..k)
            .map(|row| {
                (0..k)
                    .map(|col| T::sum((0..b.len()).map(|a| b[a][row] * g_b[a][col])))
                    .collect()
            })
            .collect();
        for (i, row) in h.iter_mut().enumerate() {
            row[i] += T::constant(1.0);
        }
        let lower = factor(&h, eta_hessian_damping)?;
        let v = inverse_transpose(&lower);
        let mut directions = product(b, &v);
        if self.hold_weight {
            for entry in directions.iter_mut().flatten() {
                *entry = T::constant(entry.value());
            }
        }
        Ok((directions, (h, v)))
    }

    /// The gradient from a pass made with [`Self::directions`]' directions.
    pub fn finish(
        &self,
        pass: ContractedAdjointPass<T>,
        (h, v): Factored<T>,
        eta_hessian_damping: f64,
    ) -> Result<ContractedGradient<T>> {
        let (b, w) = (self.b, self.w);
        let k = self.basis.latent_dimension();
        let eta_at = |a: usize| self.theta_count + a;

        // `phi = B' (1/2 S_eta)`, `c = L^-1 phi`, `lambda = V c`.
        let half_s: Vec<T> = (0..b.len())
            .map(|a| pass.stop[eta_at(a)] - pass.direct[eta_at(a)])
            .collect();
        let phi: Vec<T> = (0..k)
            .map(|col| T::sum((0..b.len()).map(|a| b[a][col] * half_s[a])))
            .collect();
        let c: Vec<T> = (0..k)
            .map(|j| T::sum((0..=j).map(|i| v[i][j] * phi[i])))
            .collect();
        let lambda: Vec<T> = v.iter().map(|row| dot(row, &c)).collect();
        let mut residual_sq = 0.0;
        for (row, phi) in h.iter().zip(&phi) {
            residual_sq += (dot(row, &lambda) - *phi).value().powi(2);
        }
        let adjoint_solve_relative_residual =
            residual_sq.sqrt() / dot(&phi, &phi).value().sqrt().max(1.0);

        let along = |position: usize| dot(&pass.mixed[position][..k], &c);
        let free = self.free_positions;
        let mut direct: Vec<T> = free.iter().map(|&z| pass.direct[z]).collect();
        let mut stop: Vec<T> = free.iter().map(|&z| pass.stop[z]).collect();
        let mut correction: Vec<T> = free.iter().map(|&z| -along(z)).collect();
        let chart = |entry: &dyn Fn(usize, usize) -> T| -> Result<Vec<T>> {
            let n: Vec<Vec<T>> = (0..b.len())
                .map(|a| (0..k).map(|col| entry(a, col)).collect())
                .collect();
            chart_contraction(self.basis, &n, self.chart)
        };
        direct.extend(chart(&|a, col| pass.direct[eta_at(a)] * w[col])?);
        stop.extend(chart(&|a, col| {
            pass.stop[eta_at(a)] * w[col] + dot(&pass.mixed[eta_at(a)][..k], &v[col])
        })?);
        correction.extend(chart(&|a, col| {
            -along(eta_at(a)) * w[col] - pass.direct[eta_at(a)] * lambda[col]
        })?);
        let mode = if self.mode {
            // `V' Q_wx` of a chart coordinate, `Q_w = B' g_eta + w`: `V' (dB' g_eta + B' G dB w)`.
            let mut rows: Vec<Vec<f64>> = free
                .iter()
                .map(|&z| pass.mixed[z][..k].iter().map(|m| m.value()).collect())
                .collect();
            let by_direction: Vec<Vec<T>> = (0..k)
                .map(|j| {
                    chart(&|a, col| {
                        pass.direct[eta_at(a)] * v[col][j] + pass.mixed[eta_at(a)][j] * w[col]
                    })
                })
                .collect::<Result<_>>()?;
            rows.extend(
                (0..self.basis.coordinates())
                    .map(|c| by_direction.iter().map(|row| row[c].value()).collect()),
            );
            Some(ModeTangent {
                along: rows,
                v: values(&v),
            })
        } else {
            None
        };
        Ok(ContractedGradient {
            direct,
            stop,
            correction,
            lambda,
            adjoint_solve_relative_residual,
            eta_hessian_damping,
            work: pass.work,
            mode,
        })
    }
}

/// The gradient of `subject` (whose covariates `model` holds bound) at the mode `eta`, `w` in
/// `basis`'s latent coordinates. `free_positions` are positions in `[fixed; residual]`, of
/// `theta_count` coordinates. `mode` asks for the mode's own derivatives as well.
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
    mode: bool,
) -> Result<ContractedGradient> {
    let b = basis.factor();
    if b.len() != eta.len() || w.len() != basis.latent_dimension() {
        return Err(MantraError::Validation(
            "the moving basis does not match the contracted adjoint's random effects".into(),
        ));
    }
    Assembly {
        basis,
        b,
        w,
        chart: &[],
        theta_count,
        free_positions,
        hold_weight: false,
        mode,
    }
    .gradient(|directions| {
        prepared.pass(model, subject, eta, policy.generic_ode_solver, directions)
    })
}
