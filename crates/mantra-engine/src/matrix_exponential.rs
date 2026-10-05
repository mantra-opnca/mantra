//! Production matrix exponential solver and transfer matrix geometry for linear compartmental systems (issue #37).
//!
//! # Method & Algorithm Independence
//!
//! Per AGENTS.md ("The production and reference paths may share types, but not scientific algorithms"):
//! - `mantra-reference::ode::expm` implements a 30-term Taylor series with scaling and squaring.
//! - This module implements **Higham-style Padé [6/6] scaling and squaring with LU decomposition**
//!   (Higham 2005 / Al-Mohy & Higham 2009). The rational Padé approximant $R_{6,6}(X) = [Q_6(X)]^{-1} P_6(X)$
//!   is evaluated via Paterson-Stockmeyer polynomial evaluation and solved via Gaussian elimination with
//!   partial pivoting, followed by $m$ successive matrix squarings.
//!
//! # Transfer Matrix Geometry
//!
//! A compartmental transfer matrix $K \in \mathbb{R}^{n \times n}$ has:
//! - Off-diagonal entries: $K_{ij} = k_{ji} \ge 0$ ($i \neq j$)
//! - Diagonal entries: $K_{jj} = -\sum_{i \neq j} k_{ij} - \sum_{\mathrm{elim}} k_{0j} \le 0$
//!
//! In MANTRA's geometric framework:
//! 1. $K$ is guaranteed to be a **Metzler matrix** with non-positive column sums $\sum_i K_{ij} \le 0$.
//! 2. The transition matrix $\Phi(t) = \exp(K t)$ is entrywise non-negative and **sub-stochastic** ($\sum_i \Phi(t)_{ij} \le 1$).
//! 3. Initial positive amounts $x(0) \ge 0$ strictly remain positive: $x(t) = \Phi(t) x(0) \ge 0$ unconditionally.
//! 4. If eliminations are zero ($k_{0} = 0$), column sums are exactly 0, and total mass $\sum_i x_i(t) \equiv \sum_i x_i(0)$
//!    is conserved to machine precision.
//!
//! # Affine Inflow via Augmented State
//!
//! Exogenous constant infusions with rate vector $u \in \mathbb{R}^n$ satisfy $\dot{x} = K x + u$.
//! Rather than inverting $K$ (which fails when $K$ has zero elimination), we integrate the $(n+1) \times (n+1)$
//! augmented system:
//!
//! $$\begin{pmatrix} \dot{x} \\ 0 \end{pmatrix} = \begin{pmatrix} K & u \\ 0 & 0 \end{pmatrix} \begin{pmatrix} x \\ 1 \end{pmatrix} \implies \begin{pmatrix} x(t + \Delta t) \\ 1 \end{pmatrix} = \exp\left(\begin{pmatrix} K & u \\ 0 & 0 \end{pmatrix} \Delta t\right) \begin{pmatrix} x(t) \\ 1 \end{pmatrix}$$
//!
//! which evaluates the convolution $\int_0^{\Delta t} e^{K(\Delta t - \tau)} u \, d\tau$ exactly and unconditionally.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use nalgebra::DMatrix;

use mantra_data::DoseAdministration;
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{DoseShape, DualNumber, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

use crate::{Prediction, PredictionRecordState};

/// Padé [6/6] coefficients: $c_k = \frac{(12 - k)! 6!}{(12)! k! (6 - k)!}$
const PADE_C0: f64 = 1.0;
const PADE_C1: f64 = 0.5;
const PADE_C2: f64 = 5.0 / 44.0;
const PADE_C3: f64 = 1.0 / 66.0;
const PADE_C4: f64 = 1.0 / 792.0;
const PADE_C5: f64 = 1.0 / 15840.0;
const PADE_C6: f64 = 1.0 / 665280.0;

/// Padé [6/6] threshold $\theta_6 \approx 1.87$.
const PADE_THETA: f64 = 1.87;

/// Production matrix exponential for double-precision matrices using Higham Padé [6/6] scaling and squaring.
pub fn matrix_exp(a: &DMatrix<f64>) -> DMatrix<f64> {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "matrix must be square");

    // 1-norm: max absolute column sum
    let mut norm = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a[(i, j)].abs();
        }
        if col_sum > norm {
            norm = col_sum;
        }
    }

    // Determine scaling power m such that 2^-m * norm <= PADE_THETA
    let mut m = 0;
    let mut scaled_norm = norm;
    while scaled_norm > PADE_THETA {
        scaled_norm *= 0.5;
        m += 1;
    }

    let scale = 0.5_f64.powi(m);
    let x = a * scale;

    // Polynomial powers via Paterson-Stockmeyer
    let id = DMatrix::<f64>::identity(n, n);
    let x2 = &x * &x;
    let x4 = &x2 * &x2;
    let x6 = &x4 * &x2;

    // Odd terms: U = X * (c1*I + c3*X^2 + c5*X^4)
    let w = &id * PADE_C1 + &x2 * PADE_C3 + &x4 * PADE_C5;
    let u = &x * &w;

    // Even terms: V = c0*I + c2*X^2 + c4*X^4 + c6*X^6
    let v = &id * PADE_C0 + &x2 * PADE_C2 + &x4 * PADE_C4 + &x6 * PADE_C6;

    let p = &v + &u;
    let q = &v - &u;

    // Solve Q * R = P for R = Q^-1 * P using LU decomposition
    let lu = q.lu();
    let mut r = lu.solve(&p).expect("Padé denominator Q must be invertible");

    // Squaring: R <- R^(2^m)
    for _ in 0..m {
        r = &r * &r;
    }

    r
}

/// Computes matrix exponential and exact directional parameter sensitivities via the block matrix exponential:
///
/// $$\exp \begin{pmatrix} A & \frac{\partial A}{\partial p_k} \\ 0 & A \end{pmatrix} = \begin{pmatrix} e^A & \frac{\partial e^A}{\partial p_k} \\ 0 & e^A \end{pmatrix}$$
pub fn matrix_exp_sens(a: &DMatrix<f64>, da: &[DMatrix<f64>]) -> (DMatrix<f64>, Vec<DMatrix<f64>>) {
    let n = a.nrows();
    let exp_a = matrix_exp(a);
    let mut d_exp_a = Vec::with_capacity(da.len());

    for da_k in da {
        let mut block = DMatrix::<f64>::zeros(2 * n, 2 * n);
        // Top-left: A
        block.view_mut((0, 0), (n, n)).copy_from(a);
        // Top-right: dA/dp_k
        block.view_mut((0, n), (n, n)).copy_from(da_k);
        // Bottom-right: A
        block.view_mut((n, n), (n, n)).copy_from(a);

        let exp_block = matrix_exp(&block);
        let sens_k = exp_block.view((0, n), (n, n)).into_owned();
        d_exp_a.push(sens_k);
    }

    (exp_a, d_exp_a)
}

/// Whether a carrier is exactly zero *including* its first-order gradient. A zero value can still
/// carry a nonzero derivative (a decision-moved dose at exactly the read time has an elapsed time
/// of value 0 and derivative `-t'`, issue #66 stage 3), so a sparsity skip must not drop it.
/// Carriers without a first-order gradient report an empty one and keep the value-only test.
fn is_exact_zero<T: DualNumber>(value: &T) -> bool {
    value.value() == 0.0 && value.gradient_vector().iter().all(|g| *g == 0.0)
}

/// Generic matrix-matrix multiplication for 2D vectors over any `T: DualNumber`.
fn matmul_generic<T: DualNumber>(a: &[Vec<T>], b: &[Vec<T>], dim: usize) -> Vec<Vec<T>> {
    let n = a.len();
    let k_len = b.len();
    let m = b[0].len();
    let mut c = vec![vec![T::constant(0.0, dim); m]; n];

    for i in 0..n {
        for l in 0..k_len {
            let a_il = &a[i][l];
            if is_exact_zero(a_il) {
                continue;
            }
            for j in 0..m {
                let term = a_il.multiply(&b[l][j]);
                c[i][j] = c[i][j].add(&term);
            }
        }
    }
    c
}

/// Generic identity matrix of size $n$ over `T: DualNumber`.
fn identity_generic<T: DualNumber>(n: usize, dim: usize) -> Vec<Vec<T>> {
    let mut id = vec![vec![T::constant(0.0, dim); n]; n];
    for i in 0..n {
        id[i][i] = T::constant(1.0, dim);
    }
    id
}

/// Evaluates the matrix exponential $\exp(A \cdot t)$ for an $n \times n$ matrix over any `T: DualNumber`
/// using Higham Padé [6/6] scaling and squaring with LU/Gauss-Jordan decomposition.
///
/// Because every arithmetic operation is performed over `T: DualNumber`, exact forward sensitivities
/// of any order (`ForwardValue`, `SecondOrderDual`, `HigherOrderDual`) are evaluated automatically
/// with machine-precision derivative closure and zero finite-difference error.
pub fn expm_generic<T: DualNumber>(a: &[Vec<T>], t: f64) -> Result<Vec<Vec<T>>> {
    let n = a.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let dim = a[0][0].dimension();

    // Compute 1-norm of the real value part: ||A * t||_1
    let mut norm = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a[i][j].value().abs() * t.abs();
        }
        if col_sum > norm {
            norm = col_sum;
        }
    }

    // Determine scaling power m such that 2^-m * norm <= PADE_THETA
    let mut m = 0;
    let mut scaled_norm = norm;
    while scaled_norm > PADE_THETA {
        scaled_norm *= 0.5;
        m += 1;
    }

    let scale = 0.5_f64.powi(m) * t;
    let mut x = vec![vec![T::constant(0.0, dim); n]; n];
    for i in 0..n {
        for j in 0..n {
            x[i][j] = a[i][j].scale(scale);
        }
    }

    let id = identity_generic::<T>(n, dim);
    let x2 = matmul_generic(&x, &x, dim);
    let x4 = matmul_generic(&x2, &x2, dim);
    let x6 = matmul_generic(&x4, &x2, dim);

    // Odd terms: U = X * (c1*I + c3*X^2 + c5*X^4)
    let mut w = vec![vec![T::constant(0.0, dim); n]; n];
    for i in 0..n {
        for j in 0..n {
            let term = id[i][j]
                .scale(PADE_C1)
                .add(&x2[i][j].scale(PADE_C3))
                .add(&x4[i][j].scale(PADE_C5));
            w[i][j] = term;
        }
    }
    let u = matmul_generic(&x, &w, dim);

    // Even terms: V = c0*I + c2*X^2 + c4*X^4 + c6*X^6
    let mut v = vec![vec![T::constant(0.0, dim); n]; n];
    for i in 0..n {
        for j in 0..n {
            let term = id[i][j]
                .scale(PADE_C0)
                .add(&x2[i][j].scale(PADE_C2))
                .add(&x4[i][j].scale(PADE_C4))
                .add(&x6[i][j].scale(PADE_C6));
            v[i][j] = term;
        }
    }

    let mut p = vec![vec![T::constant(0.0, dim); n]; n];
    let mut q = vec![vec![T::constant(0.0, dim); n]; n];
    for i in 0..n {
        for j in 0..n {
            p[i][j] = v[i][j].add(&u[i][j]);
            q[i][j] = v[i][j].subtract(&u[i][j]);
        }
    }

    // Solve Q * R = P in place via Gauss-Jordan elimination with partial pivoting on [Q | P]
    for k in 0..n {
        let mut max_val = q[k][k].value().abs();
        let mut pivot_row = k;
        for r in (k + 1)..n {
            let val = q[r][k].value().abs();
            if val > max_val {
                max_val = val;
                pivot_row = r;
            }
        }
        if max_val < 1e-15 {
            return Err(MantraError::Numerical(
                "singular matrix encountered in Padé linear solve".into(),
            ));
        }
        if pivot_row != k {
            q.swap(k, pivot_row);
            p.swap(k, pivot_row);
        }

        let pivot = q[k][k].clone();
        for j in 0..n {
            q[k][j] = q[k][j].divide(&pivot);
            p[k][j] = p[k][j].divide(&pivot);
        }

        for i in 0..n {
            if i != k {
                let factor = q[i][k].clone();
                // A zero *value* can still carry a nonzero derivative (a decision-moved dose at
                // exactly the read time has an elapsed time of value 0 and derivative -t'), so
                // the elimination is skipped only for a derivative-free carrier (issue #66).
                if !is_exact_zero(&factor) {
                    for j in 0..n {
                        let q_sub = factor.multiply(&q[k][j]);
                        q[i][j] = q[i][j].subtract(&q_sub);
                        let p_sub = factor.multiply(&p[k][j]);
                        p[i][j] = p[i][j].subtract(&p_sub);
                    }
                }
            }
        }
    }

    // p is now R = Q^-1 * P
    let mut r = p;

    // Squaring: R <- R^(2^m)
    for _ in 0..m {
        r = matmul_generic(&r, &r, dim);
    }

    Ok(r)
}

/// Geometric representation of a compartmental transfer matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferMatrix {
    pub compartment_names: Vec<String>,
    pub matrix: DMatrix<f64>,
}

impl TransferMatrix {
    /// Constructs a transfer matrix from directed transfers and eliminations.
    pub fn new(
        compartments: Vec<String>,
        transfers: Vec<(usize, usize, f64)>,
        eliminations: Vec<(usize, f64)>,
    ) -> Result<Self> {
        let n = compartments.len();
        if n == 0 {
            return Err(MantraError::Validation(
                "transfer matrix requires at least one compartment".into(),
            ));
        }

        let mut k = DMatrix::<f64>::zeros(n, n);

        for (from, to, rate) in transfers {
            if from >= n || to >= n {
                return Err(MantraError::Validation(
                    "transfer index exceeds compartment count".into(),
                ));
            }
            if from == to {
                return Err(MantraError::Validation(
                    "self-transfer is not allowed".into(),
                ));
            }
            if rate < 0.0 || !rate.is_finite() {
                return Err(MantraError::Numerical(
                    "transfer rate must be non-negative and finite".into(),
                ));
            }
            // Flow from `from` into `to` adds to row `to`, col `from`
            k[(to, from)] += rate;
            // Outflow from `from` subtracts from row `from`, col `from`
            k[(from, from)] -= rate;
        }

        for (comp, rate) in eliminations {
            if comp >= n {
                return Err(MantraError::Validation(
                    "elimination index exceeds compartment count".into(),
                ));
            }
            if rate < 0.0 || !rate.is_finite() {
                return Err(MantraError::Numerical(
                    "elimination rate must be non-negative and finite".into(),
                ));
            }
            // Elimination subtracts from row `comp`, col `comp`
            k[(comp, comp)] -= rate;
        }

        Ok(Self {
            compartment_names: compartments,
            matrix: k,
        })
    }

    /// Verifies that the matrix is a Metzler matrix (off-diagonal entries are non-negative).
    pub fn is_metzler(&self) -> bool {
        let n = self.matrix.nrows();
        for i in 0..n {
            for j in 0..n {
                if i != j && self.matrix[(i, j)] < -1e-15 {
                    return false;
                }
            }
        }
        true
    }

    /// Checks if the system strictly conserves mass (all column sums are zero to numerical tolerance).
    pub fn conserves_mass(&self) -> bool {
        let n = self.matrix.nrows();
        for j in 0..n {
            let mut col_sum = 0.0;
            for i in 0..n {
                col_sum += self.matrix[(i, j)];
            }
            if col_sum.abs() > 1e-12 {
                return false;
            }
        }
        true
    }

    /// Checks if the transition matrix $\Phi(\Delta t) = \exp(K \Delta t)$ is sub-stochastic (all entries non-negative, column sums $\le 1$).
    pub fn is_sub_stochastic(&self, dt: f64) -> bool {
        let exp_k = matrix_exp(&(&self.matrix * dt));
        let n = exp_k.nrows();
        for j in 0..n {
            let mut col_sum = 0.0;
            for i in 0..n {
                let v = exp_k[(i, j)];
                if v < -1e-14 {
                    return false;
                }
                col_sum += v;
            }
            if col_sum > 1.0 + 1e-12 {
                return false;
            }
        }
        true
    }
}

/// A linear compartmental system with input/output event handling.
#[derive(Debug, Clone)]
pub struct LinearCompartmentalSystem {
    pub transfer_matrix: TransferMatrix,
    pub dose_compartment: usize,
}

impl LinearCompartmentalSystem {
    pub fn new(transfer_matrix: TransferMatrix, dose_compartment: usize) -> Result<Self> {
        if dose_compartment >= transfer_matrix.matrix.nrows() {
            return Err(MantraError::Validation(
                "dose compartment index exceeds compartment count".into(),
            ));
        }
        Ok(Self {
            transfer_matrix,
            dose_compartment,
        })
    }

    /// Advance state from $t$ to $t + \Delta t$ under constant infusion $u$ via augmented state matrix exponential:
    ///
    /// $$\exp\left(\begin{pmatrix} K & u \\ 0 & 0 \end{pmatrix} \Delta t\right) \begin{pmatrix} x \\ 1 \end{pmatrix} = \begin{pmatrix} x(t + \Delta t) \\ 1 \end{pmatrix}$$
    pub fn propagate_state(&self, x: &[f64], u: &[f64], dt: f64) -> Result<Vec<f64>> {
        let n = self.transfer_matrix.matrix.nrows();
        if dt <= 0.0 {
            return Ok(x.to_vec());
        }

        let mut aug = DMatrix::<f64>::zeros(n + 1, n + 1);
        aug.view_mut((0, 0), (n, n))
            .copy_from(&self.transfer_matrix.matrix);
        for i in 0..n {
            aug[(i, n)] = u[i];
        }

        let exp_aug = matrix_exp(&(&aug * dt));

        let mut next_x = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += exp_aug[(i, j)] * x[j];
            }
            sum += exp_aug[(i, n)] * 1.0;
            next_x[i] = sum;
        }

        Ok(next_x)
    }

    /// Computes the state transition matrix $\Phi(\Delta t) = \exp(K \Delta t)$, which can be cached for uniform sampling grids.
    pub fn transition_matrix(&self, dt: f64) -> DMatrix<f64> {
        matrix_exp(&(&self.transfer_matrix.matrix * dt))
    }
}

/// The fixed and random maps a `matrix_exponential` kernel is evaluated against.
pub(crate) type SeedMaps<T> = (BTreeMap<SemanticId, T>, BTreeMap<SemanticId, T>);

/// Generic forward simulation for a compiled `MatrixExponential` model across all sensitivity orders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    // Issue #64 stage 1: see `crate::simulate_subject_forward`'s own doc comment on this
    // parameter (one-compartment-linear's sibling of this function).
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_forward_with_occasion(
        model,
        subject,
        fixed,
        random,
        dose_context,
        probes,
        None,
    )
}

/// [`simulate_subject_forward`] that can also run under occasion and period draws (issue #100):
/// with `occasion` set, the seeded maps are the drive's own for the (occasion group, period group)
/// in force, reseeded — rate matrix and baseline included — at every boundary after the outgoing
/// interval has been integrated under the outgoing parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward_with_occasion<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, SeedMaps<T>>>,
) -> Result<Vec<(Prediction, T)>> {
    let table = model.kernel.route_table();
    let kernel = model.matrix_exponential_kernel()?;
    let n = kernel.compartments.len();
    let dim = fixed.values().next().map(|v| v.dimension()).unwrap_or(0);
    let mut fixed = fixed.clone();
    let mut random = random.clone();

    // The rate matrix K (n x n) of one seeding.
    let rate_matrix = |fixed: &BTreeMap<SemanticId, T>,
                       random: &BTreeMap<SemanticId, T>|
     -> Result<Vec<Vec<T>>> {
        let values = model.matrix_exponential_values_forward(fixed, random)?;
        let mut k_mat = vec![vec![T::constant(0.0, dim); n]; n];
        for &(from, to, ref rate) in &values.transfers {
            k_mat[to][from] = k_mat[to][from].add(rate);
            k_mat[from][from] = k_mat[from][from].subtract(rate);
        }
        for &(comp, ref rate) in &values.eliminations {
            k_mat[comp][comp] = k_mat[comp][comp].subtract(rate);
        }
        Ok(k_mat)
    };

    // The compartment each route's doses land in: intravenous doses (and every dose of the
    // single-route form) in the dose compartment, extravascular doses of a route set in their own.
    let index_of = |id: &mantra_model::SemanticId| -> Result<usize> {
        kernel
            .compartments
            .iter()
            .position(|c| c == id)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "dose compartment {} not found in compartments",
                    id.0
                ))
            })
    };
    let dose_idx = index_of(&kernel.dose_compartment)?;
    let extravascular_idx = match &kernel.extravascular_compartment {
        Some(id) => index_of(id)?,
        None => dose_idx,
    };
    let target_of = |administration: DoseAdministration| match administration {
        DoseAdministration::Iv => dose_idx,
        DoseAdministration::Extravascular => extravascular_idx,
    };

    // Observed compartment of every endpoint (issue #46); each observation record reads the
    // compartment of the endpoint it names.
    let endpoint_compartments = model
        .endpoints
        .iter()
        .map(|endpoint| {
            endpoint.compartment_index.ok_or_else(|| {
                MantraError::Validation(
                    "matrix_exponential models require endpoint prediction: compartment { id }"
                        .into(),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;

    // Declared baseline (issue #105), one slot per compartment in declared order; the same values
    // reseed a reset event, so a parameter-valued baseline is evaluated once at this seeding.
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let mut source = crate::occasions::KernelEvents::new(
        model,
        &events,
        subject,
        dose_context,
        occasion.as_deref(),
    )?;
    let mut active = source.first_keys()?;
    if let Some(drive) = occasion.as_mut() {
        (fixed, random) = (drive.params)(active.0, active.1, &Default::default())?;
    }
    let mut k_mat = rate_matrix(&fixed, &random)?;
    let mut initial = model.initial_state_forward(&fixed, &random, dim)?;
    let mut amounts: Vec<T> = (0..n)
        .map(|index| crate::initial_state::amount_or_zero(&initial, index, dim))
        .collect();
    let mut infusion_rates = vec![T::constant(0.0, dim); n];
    let mut current_time = crate::dose_events::EventTime::<T>::fixed(0.0);
    let mut predictions = Vec::new();

    // A model with `dose_values` resolves each dose against the pre-dose amounts (issue #99).
    while let Some((step, group, period)) = source.pop()? {
        let elapsed = current_time.until(&step.time)?;
        if !elapsed.is_exactly_zero() {
            // Build augmented (n + 1) x (n + 1) matrix
            let mut aug = vec![vec![T::constant(0.0, dim); n + 1]; n + 1];
            for i in 0..n {
                for j in 0..n {
                    aug[i][j] = k_mat[i][j].clone();
                }
                aug[i][n] = infusion_rates[i].clone();
            }

            let exp_aug = match &elapsed {
                crate::dose_events::Elapsed::Fixed(dt) => expm_generic(&aug, *dt)?,
                // A parameter-dependent elapsed time scales the generator itself.
                crate::dose_events::Elapsed::Dual(_) => {
                    let scaled: Vec<Vec<T>> = aug
                        .iter()
                        .map(|row| row.iter().map(|entry| elapsed.times(entry)).collect())
                        .collect();
                    expm_generic(&scaled, 1.0)?
                }
            };

            let mut next_amounts = vec![T::constant(0.0, dim); n];
            for i in 0..n {
                let mut sum = T::constant(0.0, dim);
                for j in 0..n {
                    let term = exp_aug[i][j].multiply(&amounts[j]);
                    sum = sum.add(&term);
                }
                // Plus inflow integral: exp_aug[i][n] * 1.0
                sum = sum.add(&exp_aug[i][n]);
                next_amounts[i] = sum;
            }
            amounts = next_amounts;
            current_time = step.time.clone();
        }
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; reseed
            // the rate matrix and baseline for the incoming one.
            active = (group, period);
            if let Some(drive) = occasion.as_mut() {
                (fixed, random) = (drive.params)(group, period, &Default::default())?;
                k_mat = rate_matrix(&fixed, &random)?;
                initial = model.initial_state_forward(&fixed, &random, dim)?;
            }
        }
        let contexts: &[Option<crate::dose_events::DoseContext<T>>] =
            occasion.as_ref().map_or(&[], |drive| &drive.contexts[..]);
        let Some(slot) = source.settle(group, contexts, step.slot, &step.time, &mut || {
            kernel
                .compartments
                .iter()
                .cloned()
                .zip(amounts.iter().cloned())
                .collect()
        })?
        else {
            continue;
        };
        let record = match slot {
            crate::dose_events::Slot::Action(action) => {
                crate::dose_route::admit_action(&table, &action)?;
                match action {
                    crate::dose_events::Action::Bolus { amount } => {
                        amounts[dose_idx] = amounts[dose_idx].add(&amount);
                    }
                    crate::dose_events::Action::Extravascular { amount, .. } => {
                        amounts[extravascular_idx] = amounts[extravascular_idx].add(&amount);
                    }
                    crate::dose_events::Action::InfusionStart {
                        rate,
                        administration,
                        ..
                    } => {
                        let target = target_of(administration);
                        infusion_rates[target] = infusion_rates[target].add(&rate);
                    }
                    crate::dose_events::Action::InfusionStop {
                        rate,
                        administration,
                        ..
                    } => {
                        let target = target_of(administration);
                        infusion_rates[target] = infusion_rates[target].subtract(&rate);
                    }
                }
                continue;
            }
            crate::dose_events::Slot::Record(record) => record,
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are settled before the record match")
            }
        };
        match &record.event {
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below.
            EventKind::AnalysisProbe { side } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let value = amounts[endpoint_compartments[endpoint]].value();
                if let Some(sink) = probes.as_mut() {
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: None,
                        endpoint,
                        value,
                        gradient: amounts[endpoint_compartments[endpoint]].gradient_vector(),
                        side: *side,
                        state: Some(amounts.iter().map(|amount| amount.value()).collect()),
                    });
                }
            }
            EventKind::Reset { compartments } => {
                for index in crate::initial_state::reset_indices(model, compartments)? {
                    amounts[index] = crate::initial_state::amount_or_zero(&initial, index, dim);
                }
            }
            EventKind::BolusDose { amount } => {
                table.admit(DoseShape::IvBolus)?;
                let dose_const = T::constant(*amount, dim);
                amounts[dose_idx] = amounts[dose_idx].add(&dose_const);
            }
            EventKind::InfusionStart {
                rate,
                administration,
            } => {
                crate::dose_route::admit_event(&table, &record.event)?;
                let target = target_of(*administration);
                let rate_const = T::constant(*rate, dim);
                infusion_rates[target] = infusion_rates[target].add(&rate_const);
            }
            EventKind::InfusionStop {
                rate,
                administration,
            } => {
                let target = target_of(*administration);
                let current = infusion_rates[target].value();
                let next = (current - rate).max(0.0);
                infusion_rates[target] = T::constant(next, dim);
            }
            EventKind::Observation { value } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = amounts[endpoint_compartments[endpoint]].clone();
                let pred_val = pred_dual.value();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint,
                        prediction: pred_val,
                        record_state: PredictionRecordState::Observed,
                        observation: Some(*value),
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    pred_dual,
                ));
            }
            EventKind::CensoredObservation { lloq, uloq, .. } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = amounts[endpoint_compartments[endpoint]].clone();
                let pred_val = pred_dual.value();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint,
                        prediction: pred_val,
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: *lloq,
                        uloq: *uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    pred_dual,
                ));
            }
            EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = amounts[endpoint_compartments[endpoint]].clone();
                let pred_val = pred_dual.value();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint,
                        prediction: pred_val,
                        record_state: PredictionRecordState::Aggregate,
                        observation: *value,
                        lloq: *lloq,
                        uloq: *uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    pred_dual,
                ));
            }
            EventKind::MissingObservation => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = amounts[endpoint_compartments[endpoint]].clone();
                let pred_val = pred_dual.value();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint,
                        prediction: pred_val,
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    pred_dual,
                ));
            }
            EventKind::ExcludedObservation { value, reason } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = amounts[endpoint_compartments[endpoint]].clone();
                let pred_val = pred_dual.value();
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint,
                        prediction: pred_val,
                        record_state: PredictionRecordState::Excluded,
                        observation: *value,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: Some(reason.clone()),
                        lag: None,
                        summary: None,
                    },
                    pred_dual,
                ));
            }
            EventKind::ExtravascularDose { amount } => {
                table.admit(DoseShape::ExtravascularInstantaneous)?;
                let dose_const = T::constant(*amount, dim);
                amounts[extravascular_idx] = amounts[extravascular_idx].add(&dose_const);
            }
        }
    }

    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// Batched trajectory-probe evaluation for `matrix_exponential` (issue #64 stage 1): the
/// value-only analogue of `MatrixExponentialDispatch::simulate_subject`, returning every
/// `AnalysisProbe` in `subject`'s event stream instead of predictions. Shares the exact same
/// `simulate_subject_forward` call, so a probe's readout can never drift from a prediction's.
pub(crate) fn evaluate_probes(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::derived_metrics::probe::TrajectoryPoint>> {
    // A decision-seeded plan (issue #66 stage 3) reads its trajectory in the decision block's
    // coordinates: every model parameter is a zero-gradient constant of that width.
    let (fixed, random) = if model.decision_seeds.is_some() {
        model.seed_value(eta, None, None, None, &[])
    } else {
        crate::ode::seed_fixed_and_random(model, eta)
    };
    let mut probes = Vec::new();
    simulate_subject_forward(
        model,
        subject,
        &fixed,
        &random,
        crate::dose_events::styles::seeded(model, &fixed, &random).as_ref(),
        Some(&mut probes),
    )?;
    Ok(probes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #64 stage 1: an `AnalysisProbe` reads the same compartment amount an `Observation`
    /// does, and matches the closed-form biexponential solution of the two-compartment IV bolus
    /// in `fixtures/two_compartment_matrix_exponential.*` (`CL=4, V1=20, Q=8, V2=40`, 100 mg at
    /// `t=0`), computed here from the eigenvalues directly — not through any production formula.
    #[test]
    fn analysis_probe_matches_the_closed_form_biexponential_solution() {
        let model = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/two_compartment_matrix_exponential.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/two_compartment_matrix_exponential.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let subject = &population.subjects[0];
        let endpoint = model.endpoints[0].id.clone();

        let times = [0.1, 0.5, 1.0, 3.0, 12.0];
        let with_probes = crate::derived_metrics::probe::lower_probes_for_execution(
            subject,
            &endpoint,
            &times
                .iter()
                .map(|&time| {
                    (
                        time,
                        crate::derived_metrics::probe::AnalysisProbeSide::After,
                    )
                })
                .collect::<Vec<_>>(),
        );
        let probes = evaluate_probes(&model, &with_probes, &[0.0]).unwrap();
        assert_eq!(probes.len(), times.len());

        let (dose, k10, k12, k21) = (100.0_f64, 4.0_f64 / 20.0, 8.0_f64 / 20.0, 8.0_f64 / 40.0);
        let sum = k10 + k12 + k21;
        let disc = (sum * sum - 4.0 * k10 * k21).sqrt();
        let (l1, l2) = ((-sum + disc) / 2.0, (-sum - disc) / 2.0);
        for point in &probes {
            let expected = dose / (l1 - l2)
                * ((l1 + k21) * (l1 * point.time).exp() - (l2 + k21) * (l2 * point.time).exp());
            assert!(
                (point.value - expected).abs() < 1e-8,
                "time {}: probe {} vs closed-form {}",
                point.time,
                point.value,
                expected
            );
            assert_eq!(point.endpoint, 0);
        }
    }

    #[test]
    fn expm_scalar_matches_exp_decay() {
        let k = 0.5;
        let t = 2.0;
        let mut a = DMatrix::<f64>::zeros(1, 1);
        a[(0, 0)] = -k;

        let exp_a = matrix_exp(&(&a * t));
        let expected = (-k * t).exp();
        assert!(
            (exp_a[(0, 0)] - expected).abs() < 1e-13,
            "expected {expected}, got {}",
            exp_a[(0, 0)]
        );
    }

    #[test]
    fn expm_two_state_mass_conservation_when_no_elimination() {
        let k12 = 0.3;
        let k21 = 0.7;
        let tm = TransferMatrix::new(
            vec!["C1".into(), "C2".into()],
            vec![(0, 1, k12), (1, 0, k21)],
            vec![],
        )
        .unwrap();

        assert!(tm.is_metzler());
        assert!(tm.conserves_mass());

        for t in [0.1, 1.0, 5.0, 20.0] {
            assert!(tm.is_sub_stochastic(t));
            let exp_k = matrix_exp(&(&tm.matrix * t));
            let col0_sum = exp_k[(0, 0)] + exp_k[(1, 0)];
            let col1_sum = exp_k[(0, 1)] + exp_k[(1, 1)];
            assert!((col0_sum - 1.0).abs() < 1e-14);
            assert!((col1_sum - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn matrix_exp_sens_matches_analytical_two_compartment() {
        // dx1/dt = -k10 x1 - k12 x1 + k21 x2
        // dx2/dt = k12 x1 - k21 x2
        let k10 = 0.2;
        let k12 = 0.4;
        let k21 = 0.1;
        let mut a = DMatrix::<f64>::zeros(2, 2);
        a[(0, 0)] = -(k10 + k12);
        a[(0, 1)] = k21;
        a[(1, 0)] = k12;
        a[(1, 1)] = -k21;

        let mut da_dk10 = DMatrix::<f64>::zeros(2, 2);
        da_dk10[(0, 0)] = -1.0;

        let (exp_a, d_exp_a) = matrix_exp_sens(&a, &[da_dk10]);
        assert_eq!(d_exp_a.len(), 1);
        assert!((exp_a - matrix_exp(&a)).norm() < 1e-14);

        // Finite difference check on d(exp(A))/d(k10)
        let h = 1e-6;
        let mut a_plus = a.clone();
        a_plus[(0, 0)] -= h;
        let mut a_minus = a.clone();
        a_minus[(0, 0)] += h;
        let fd = (matrix_exp(&a_plus) - matrix_exp(&a_minus)) / (2.0 * h);

        for i in 0..2 {
            for j in 0..2 {
                let err = (d_exp_a[0][(i, j)] - fd[(i, j)]).abs();
                assert!(err < 1e-8, "mismatch at ({i}, {j}): err = {err}");
            }
        }
    }

    #[test]
    fn augmented_state_infusion_matches_analytical_solution() {
        // 1-compartment constant infusion: dA/dt = -k A + R, A(0) = 0
        // Analytical: A(t) = (R / k) * (1 - exp(-k * t))
        let k = 0.25;
        let r_inf = 50.0;
        let tm = TransferMatrix::new(vec!["Central".into()], vec![], vec![(0, k)]).unwrap();
        let sys = LinearCompartmentalSystem::new(tm, 0).unwrap();

        for t in [0.5, 2.0, 10.0] {
            let state = sys.propagate_state(&[0.0], &[r_inf], t).unwrap();
            let expected = (r_inf / k) * (1.0 - (-k * t).exp());
            assert!(
                (state[0] - expected).abs() < 1e-12,
                "t={t}: expected {expected}, got {}",
                state[0]
            );
        }
    }
}
