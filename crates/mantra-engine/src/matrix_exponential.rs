//! Production matrix exponential solver and transfer matrix geometry for linear compartmental systems (issue #37).
//!
//! # Method & Algorithm Independence
//!
//! Per AGENTS.md ("The production and reference paths may share types, but not scientific algorithms"):
//! - `mantra-reference::ode::expm` implements a 30-term Taylor series with scaling and squaring.
//! - This module implements **Padé [6/6] scaling and squaring with LU decomposition**, with the
//!   scaling threshold `θ_6` of Higham (2005, Table 2.1); it is neither Higham's degree-13
//!   algorithm nor Al-Mohy and Higham's (2009). The rational Padé approximant
//!   $R_{6,6}(X) = [Q_6(X)]^{-1} P_6(X)$ is evaluated by the odd/even split `U`, `V` and solved by
//!   Gaussian elimination with partial pivoting, followed by $m$ successive matrix squarings.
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
use mantra_model::clocks::ClockInstant;
use mantra_model::{DoseShape, DualNumber, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

use crate::Prediction;

use crate::kernel_steps::matrix_exponential::{scaling_depth, unbounded_generator, PADE};

/// Production matrix exponential for double-precision matrices using Higham Padé [6/6] scaling and squaring.
/// A matrix whose norm is infinite is an error: no power of two scales it into the approximant's
/// range (issue #269).
pub fn matrix_exp(a: &DMatrix<f64>) -> Result<DMatrix<f64>> {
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

    // The scaling power m such that 2^-m * norm <= PADE_THETA
    let m = scaling_depth(norm).ok_or_else(unbounded_generator)?;

    let scale = 0.5_f64.powi(m);
    let x = a * scale;

    // The even powers the odd/even split needs
    let id = DMatrix::<f64>::identity(n, n);
    let x2 = &x * &x;
    let x4 = &x2 * &x2;
    let x6 = &x4 * &x2;

    // Odd terms: U = X * (c1*I + c3*X^2 + c5*X^4)
    let w = &id * PADE[1] + &x2 * PADE[3] + &x4 * PADE[5];
    let u = &x * &w;

    // Even terms: V = c0*I + c2*X^2 + c4*X^4 + c6*X^6
    let v = &id * PADE[0] + &x2 * PADE[2] + &x4 * PADE[4] + &x6 * PADE[6];

    let p = &v + &u;
    let q = &v - &u;

    // Solve Q * R = P for R = Q^-1 * P using LU decomposition
    let lu = q.lu();
    let mut r = lu.solve(&p).expect("Padé denominator Q must be invertible");

    // Squaring: R <- R^(2^m)
    for _ in 0..m {
        r = &r * &r;
    }

    Ok(r)
}

/// Computes matrix exponential and exact directional parameter sensitivities via the block matrix exponential:
///
/// $$\exp \begin{pmatrix} A & \frac{\partial A}{\partial p_k} \\ 0 & A \end{pmatrix} = \begin{pmatrix} e^A & \frac{\partial e^A}{\partial p_k} \\ 0 & e^A \end{pmatrix}$$
pub fn matrix_exp_sens(
    a: &DMatrix<f64>,
    da: &[DMatrix<f64>],
) -> Result<(DMatrix<f64>, Vec<DMatrix<f64>>)> {
    let n = a.nrows();
    let exp_a = matrix_exp(a)?;
    let mut d_exp_a = Vec::with_capacity(da.len());

    for da_k in da {
        let mut block = DMatrix::<f64>::zeros(2 * n, 2 * n);
        // Top-left: A
        block.view_mut((0, 0), (n, n)).copy_from(a);
        // Top-right: dA/dp_k
        block.view_mut((0, n), (n, n)).copy_from(da_k);
        // Bottom-right: A
        block.view_mut((n, n), (n, n)).copy_from(a);

        let exp_block = matrix_exp(&block)?;
        let sens_k = exp_block.view((0, n), (n, n)).into_owned();
        d_exp_a.push(sens_k);
    }

    Ok((exp_a, d_exp_a))
}

/// Evaluates the matrix exponential $\exp(A \cdot t)$ for an $n \times n$ matrix over any `T: DualNumber`
/// using Higham Padé [6/6] scaling and squaring with LU/Gauss-Jordan decomposition.
///
/// Because every arithmetic operation is performed over `T: DualNumber`, exact forward sensitivities
/// of any order (`ForwardValue`, `SecondOrderDual`, `HigherOrderDual`) are evaluated automatically
/// with machine-precision derivative closure and zero finite-difference error.
///
/// The algorithm is `kernel_steps::matrix_exponential::expm`, written once for one evaluation and
/// for several in lanes (issue #17). A generator whose norm is infinite is an error: no power of
/// two scales it into the approximant's range.
pub fn expm_generic<T: DualNumber>(a: &[Vec<T>], t: f64) -> Result<Vec<Vec<T>>> {
    let (exponential, refused) = crate::kernel_steps::matrix_exponential::expm(a, t);
    refused.into_result()?;
    Ok(exponential)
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
    pub fn is_sub_stochastic(&self, dt: f64) -> Result<bool> {
        let exp_k = matrix_exp(&(&self.matrix * dt))?;
        let n = exp_k.nrows();
        for j in 0..n {
            let mut col_sum = 0.0;
            for i in 0..n {
                let v = exp_k[(i, j)];
                if v < -1e-14 {
                    return Ok(false);
                }
                col_sum += v;
            }
            if col_sum > 1.0 + 1e-12 {
                return Ok(false);
            }
        }
        Ok(true)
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

        let exp_aug = matrix_exp(&(&aug * dt))?;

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
    pub fn transition_matrix(&self, dt: f64) -> Result<DMatrix<f64>> {
        matrix_exp(&(&self.transfer_matrix.matrix * dt))
    }
}

/// The fixed and random maps a `matrix_exponential` kernel is evaluated against.
pub(crate) type SeedMaps<T> = (BTreeMap<SemanticId, T>, BTreeMap<SemanticId, T>);

/// What an occasion drive seeds this kernel's loop with: the maps, and the plan they are evaluated
/// against where it is not the model itself (a lumped effect's transform is zero in the occasions
/// that are not its own).
pub(crate) type DrivenSeeds<T> = (SeedMaps<T>, Option<ExecutableModelPlan>);

/// The width of a pass seeded with `fixed`.
fn width<T: DualNumber>(fixed: &BTreeMap<SemanticId, T>) -> usize {
    fixed.values().next().map(|v| v.dimension()).unwrap_or(0)
}

/// The rate matrix `K` of one seeding, indexed `[to][from]`.
pub(crate) fn rate_matrix<T: DualNumber>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
) -> Result<Vec<Vec<T>>> {
    let n = model.matrix_exponential_kernel()?.compartments.len();
    let dim = width(fixed);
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
}

/// The compartment each route's doses land in: intravenous doses (and every dose of the
/// single-route form) in the dose compartment, extravascular doses of a route set in their own.
pub(crate) fn dose_targets(model: &ExecutableModelPlan) -> Result<(usize, usize)> {
    let kernel = model.matrix_exponential_kernel()?;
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
    let intravenous = index_of(&kernel.dose_compartment)?;
    let extravascular = match &kernel.extravascular_compartment {
        Some(id) => index_of(id)?,
        None => intravenous,
    };
    Ok((intravenous, extravascular))
}

/// The observed compartment of every endpoint (issue #46); each observation record reads the
/// compartment of the endpoint it names.
fn endpoint_compartments(model: &ExecutableModelPlan) -> Result<Vec<usize>> {
    model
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
        .collect()
}

/// What a lane pass seeds one subject's lane with: the rate matrix, amounts and dose targets the
/// kernel loop holds before the subject's first record, and the compartment a record reads for
/// each endpoint of `endpoints` (the population's, as `StreamColumns::endpoints` lists them; the
/// first entry is for a record that names none). `None` where the loop reports an error.
pub(crate) fn lane_seed<T: DualNumber>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    endpoints: &[SemanticId],
) -> Option<crate::kernel_steps::matrix_exponential::MatrixExponentialLanes<T>> {
    let n = model.matrix_exponential_kernel().ok()?.compartments.len();
    let dim = width(fixed);
    let (intravenous, extravascular) = dose_targets(model).ok()?;
    let observed = endpoint_compartments(model).ok()?;
    // A lane holds a subject that declares no state start, so its state begins at time zero.
    let initial = model.initial_state_forward(fixed, random, dim, 0.0).ok()?;
    let read = |named: Option<&SemanticId>| {
        model
            .endpoint_index(named)
            .ok()
            .map(|endpoint| observed[endpoint])
    };
    Some(
        crate::kernel_steps::matrix_exponential::MatrixExponentialLanes {
            rates: rate_matrix(model, fixed, random).ok()?,
            amounts: (0..n)
                .map(|index| crate::initial_state::amount_or_zero(&initial, index, dim))
                .collect(),
            inflows: vec![T::constant(0.0, dim); n],
            intravenous,
            extravascular,
            read: vec![std::iter::once(read(None))
                .chain(endpoints.iter().map(|id| read(Some(id))))
                .collect()],
        },
    )
}

/// Generic forward simulation for a compiled `MatrixExponential` model across all sensitivity orders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber + 'static>(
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
pub(crate) fn simulate_subject_forward_with_occasion<T: DualNumber + 'static>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, DrivenSeeds<T>>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_linear_system(
        model,
        &AuthoredRates::new(model)?,
        subject,
        fixed,
        random,
        dose_context,
        probes,
        occasion,
        Vec::new(),
        None,
    )
}

/// The generator of one seeding of a [`LinearSystem`]: `y' = rates y + constant`, plus whatever
/// finite-duration doses are running.
pub(crate) struct Generator<T> {
    /// Indexed `[to][from]`.
    pub rates: Vec<Vec<T>>,
    /// `None` for a system with no constant term.
    pub constant: Option<Vec<T>>,
}

/// A linear system [`simulate_linear_system`] propagates between events by the matrix exponential
/// of its generator: the authored `matrix_exponential` component, and a `generic_ode` component
/// compilation proved affine in its state (issue #139). Each keeps its own dose landings,
/// infusion-stop rule and read-out; the event loop and the step are shared.
pub(crate) trait LinearSystem {
    fn compartments<'a>(&self, model: &'a ExecutableModelPlan) -> Result<&'a [SemanticId]>;

    /// The generator of one seeding.
    fn generator<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<Generator<T>>;

    /// The compartment an instantaneous dose of `shape` (an intravenous bolus or an
    /// extravascular dose) lands in, once the route table has admitted it.
    fn instantaneous_target(&self, model: &ExecutableModelPlan, shape: DoseShape) -> Result<usize>;

    /// The compartment a finite-duration dose of `administration` flows into.
    fn finite_target(
        &self,
        model: &ExecutableModelPlan,
        administration: DoseAdministration,
    ) -> Result<usize>;

    /// The rate in force after a recorded infusion stop of `rate` where `active` was running.
    fn stopped_rate(&self, active: f64, rate: f64) -> Result<f64>;

    /// What endpoint `endpoint` observes at these amounts, at `record` (its event time; the
    /// sensor it selects on a spatial field, issue #22) and with the record's own clock values
    /// `clocks` (issue #303: an output that reads `time` or a clock reads the record's own).
    #[allow(clippy::too_many_arguments)]
    fn read<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        endpoint: usize,
        amounts: &[T],
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        record: &mantra_data::EventRecord,
        clocks: &BTreeMap<SemanticId, f64>,
    ) -> Result<T>;
}

/// The authored `matrix_exponential` component: transfer and elimination rates, no constant term.
struct AuthoredRates {
    intravenous: usize,
    extravascular: usize,
    observed: Vec<usize>,
}

impl AuthoredRates {
    fn new(model: &ExecutableModelPlan) -> Result<Self> {
        let (intravenous, extravascular) = dose_targets(model)?;
        Ok(Self {
            intravenous,
            extravascular,
            observed: endpoint_compartments(model)?,
        })
    }
}

/// Where an instantaneous dose of `shape` the route table admits lands in an authored
/// `matrix_exponential` component.
pub(crate) fn instantaneous_landing(
    model: &ExecutableModelPlan,
    shape: DoseShape,
) -> Result<usize> {
    AuthoredRates::new(model)?.instantaneous_target(model, shape)
}

impl LinearSystem for AuthoredRates {
    fn compartments<'a>(&self, model: &'a ExecutableModelPlan) -> Result<&'a [SemanticId]> {
        Ok(&model.matrix_exponential_kernel()?.compartments)
    }

    fn generator<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<Generator<T>> {
        Ok(Generator {
            rates: rate_matrix(model, fixed, random)?,
            constant: None,
        })
    }

    fn instantaneous_target(
        &self,
        _model: &ExecutableModelPlan,
        shape: DoseShape,
    ) -> Result<usize> {
        Ok(match shape {
            DoseShape::ExtravascularInstantaneous | DoseShape::ExtravascularFinite => {
                self.extravascular
            }
            DoseShape::IvBolus | DoseShape::IvInfusion => self.intravenous,
        })
    }

    fn finite_target(
        &self,
        _model: &ExecutableModelPlan,
        administration: DoseAdministration,
    ) -> Result<usize> {
        Ok(match administration {
            DoseAdministration::Iv => self.intravenous,
            DoseAdministration::Extravascular => self.extravascular,
        })
    }

    fn stopped_rate(&self, active: f64, rate: f64) -> Result<f64> {
        Ok((active - rate).max(0.0))
    }

    fn read<T: DualNumber>(
        &self,
        _model: &ExecutableModelPlan,
        endpoint: usize,
        amounts: &[T],
        _fixed: &BTreeMap<SemanticId, T>,
        _random: &BTreeMap<SemanticId, T>,
        _record: &mantra_data::EventRecord,
        _clocks: &BTreeMap<SemanticId, f64>,
    ) -> Result<T> {
        Ok(amounts[self.observed[endpoint]].clone())
    }
}

/// The integral of one compartment's amount over a window (issue #64), on a loop whose window
/// edges are records: `compartment` is the observed one, and every interval inside the window adds
/// its exact integral to `window`.
pub(crate) struct CompartmentIntegral<'a> {
    pub compartment: usize,
    pub window: &'a mut crate::ode::WindowIntegral,
}

/// Advances `amounts` across the interval `[from, to]` (of length `elapsed`) under `generator`
/// and the running doses. Inside an integral's window the system is augmented by `z' = x_c`, so
/// the same exponential carries the exact integral of the observed compartment over the interval.
#[allow(clippy::too_many_arguments)]
fn propagate<T: DualNumber>(
    generator: &Generator<T>,
    infusion_rates: &[T],
    amounts: &mut Vec<T>,
    elapsed: &crate::dose_events::Elapsed<T>,
    from: f64,
    to: f64,
    integral: Option<&mut CompartmentIntegral<'_>>,
    memo: &mut crate::kernel_steps::matrix_exponential::ExponentialMemo<T>,
) -> Result<()> {
    let inflow = inflows(generator.constant.as_deref(), infusion_rates);
    require_one_sign(&generator.rates, &inflow, amounts)?;
    let Some(integral) = integral.filter(|integral| {
        // Wholly outside: an interval that only touches an edge has no interior overlap.
        to > integral.window.start && from < integral.window.end
    }) else {
        return crate::kernel_steps::matrix_exponential::advance_remembering(
            &generator.rates,
            &inflow,
            amounts,
            elapsed,
            memo,
        )
        .into_result();
    };
    let window = &mut *integral.window;
    if from < window.start || to > window.end {
        return Err(MantraError::Numerical(format!(
            "output-integral window [{}, {}] has an edge inside the interval [{from}, {to}]; \
             window edges must be event records",
            window.start, window.end
        )));
    }
    let n = amounts.len();
    let dim = amounts.first().map_or(0, DualNumber::dimension);
    let zero = T::constant(0.0, dim);
    let mut rates: Vec<Vec<T>> = generator
        .rates
        .iter()
        .map(|row| row.iter().cloned().chain([zero.clone()]).collect())
        .collect();
    let mut reading = vec![zero.clone(); n + 1];
    reading[integral.compartment] = T::constant(1.0, dim);
    rates.push(reading);
    let inflow: Vec<T> = inflow.into_iter().chain([zero.clone()]).collect();
    let mut augmented: Vec<T> = amounts.iter().cloned().chain([zero]).collect();
    crate::kernel_steps::matrix_exponential::advance(&rates, &inflow, &mut augmented, elapsed)
        .into_result()?;
    window.value += augmented[n].value();
    window.segments += 1;
    augmented.truncate(n);
    *amounts = augmented;
    Ok(())
}

/// On the log-space carrier (issues #357, #454), refuses a system with a negative transfer rate,
/// inflow or amount; a carrier in `f64`'s range is not asked.
///
/// With none, the scaled generator's off-diagonal entries are non-negative and so is its
/// exponential: every squaring, and the product with the amounts, adds terms of one sign, so an
/// entry far below `f64`'s range keeps the relative accuracy of its factors. A term of the other
/// sign would let two large terms cancel, and what is left would be their rounding, which this
/// carrier would report as a number.
fn require_one_sign<T: DualNumber>(rates: &[Vec<T>], inflow: &[T], amounts: &[T]) -> Result<()> {
    if !amounts
        .first()
        .is_some_and(DualNumber::holds_an_unbounded_exponent)
    {
        return Ok(());
    }
    let transfers = rates.iter().enumerate().flat_map(|(to, row)| {
        row.iter()
            .enumerate()
            .filter(move |(from, _)| *from != to)
            .map(|(_, rate)| rate)
    });
    if transfers
        .chain(inflow)
        .chain(amounts)
        .any(|value| value.value_for_sign() < 0.0)
    {
        return Err(MantraError::Numerical(
            "a prediction below f64's normal range, read by a logarithm, cannot be taken again in \
             binary units (issue #357's log-space rerun): the linear system has a negative \
             transfer rate, inflow or amount, so its matrix exponential loses such a value to \
             cancellation"
                .into(),
        ));
    }
    Ok(())
}

/// The inflow in force: the system's constant term plus the running finite-duration doses.
fn inflows<T: DualNumber>(constant: Option<&[T]>, infusion_rates: &[T]) -> Vec<T> {
    match constant {
        None => infusion_rates.to_vec(),
        Some(constant) => constant
            .iter()
            .zip(infusion_rates)
            .map(|(constant, rate)| constant.add(rate))
            .collect(),
    }
}

/// The event loop of a [`LinearSystem`] at every derivative order `T` carries: the state is
/// advanced across each inter-event interval by the exponential of the augmented generator
/// (`kernel_steps::matrix_exponential::advance`), doses and resets act at their records, and an
/// observation reads `system.read`. `breakpoints` are series-covariate changes (issue #60): at
/// each, the state is advanced to it, the covariate's new value enters `fixed` and the generator
/// is evaluated again, so a step-imputed covariate is constant over every interval it spans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_linear_system<T: DualNumber + 'static, S: LinearSystem>(
    model: &ExecutableModelPlan,
    system: &S,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, DrivenSeeds<T>>>,
    mut breakpoints: Vec<crate::covariates::SeriesCovariateBreakpoint>,
    mut integral: Option<CompartmentIntegral<'_>>,
) -> Result<Vec<(Prediction, T)>> {
    let table = model.kernel.route_table();
    let compartments = system.compartments(model)?;
    let n = compartments.len();
    let dim = width(fixed);
    let mut fixed = fixed.clone();
    let mut random = random.clone();
    // Issue #303: a record reads each clock at its own instant and side of an anchor.
    let record_clocks = if model.clocks.is_empty() {
        None
    } else {
        Some(crate::clocks::SubjectClocks::resolve(model, subject)?)
    };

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
    let mut in_force: Option<ExecutableModelPlan> = None;
    if let Some(drive) = occasion.as_mut() {
        ((fixed, random), in_force) = (drive.params)(active.0, active.1, &Default::default())?;
    }
    // Every series-covariate value entered so far, kept so an occasion reseed (which rebuilds
    // `fixed` from the seeds) carries the values in force across the switch, as the integrator's
    // occasion loop does by reseeding only the random effects.
    let mut entered: BTreeMap<SemanticId, T> = BTreeMap::new();
    let start = subject.state_start();
    crate::covariates::enter_due_series_breakpoints(
        &mut breakpoints,
        &mut fixed,
        Some(&mut entered),
        start,
        dim,
    );
    let mut generator = system.generator(in_force.as_ref().unwrap_or(model), &fixed, &random)?;
    // The exponentials taken under the generator and the infusion rates in force, cleared
    // wherever either changes.
    let mut memo = crate::kernel_steps::matrix_exponential::ExponentialMemo::new();
    let mut initial = in_force
        .as_ref()
        .unwrap_or(model)
        .initial_state_forward(&fixed, &random, dim, start)?;
    // An equilibrated state start (issue #329, slice 3) begins at the equilibrium; a reset still
    // restores the declared state, `initial`.
    let equilibrium = match subject.start_equilibration() {
        Some(equilibrate) => Some(in_force.as_ref().unwrap_or(model).initial_state_forward(
            &fixed,
            &random,
            dim,
            ClockInstant::from(start).with_equilibration(Some(equilibrate)),
        )?),
        None => None,
    };
    let mut amounts: Vec<T> = (0..n)
        .map(|index| {
            crate::initial_state::amount_or_zero(
                equilibrium.as_deref().unwrap_or(&initial),
                index,
                dim,
            )
        })
        .collect();
    let mut infusion_rates = vec![T::constant(0.0, dim); n];
    let mut current_time = crate::dose_events::EventTime::<T>::fixed(start);
    let mut predictions = Vec::new();

    // A model with `dose_values` resolves each dose against the pre-dose amounts (issue #99).
    while let Some((step, group, period)) = source.pop()? {
        // Every breakpoint up to this record's time is crossed first: the interval before it
        // under the outgoing covariate value, the rest under the incoming one.
        while breakpoints
            .first()
            .is_some_and(|breakpoint| breakpoint.time <= step.changes_due_by())
        {
            let at = crate::dose_events::EventTime::<T>::fixed(breakpoints[0].time);
            let elapsed = current_time.until(&at)?;
            if !elapsed.is_exactly_zero() {
                propagate(
                    &generator,
                    &infusion_rates,
                    &mut amounts,
                    &elapsed,
                    current_time.value,
                    at.value,
                    integral.as_mut(),
                    &mut memo,
                )?;
                current_time = at;
            }
            let time = breakpoints[0].time;
            crate::covariates::enter_due_series_breakpoints(
                &mut breakpoints,
                &mut fixed,
                Some(&mut entered),
                time,
                dim,
            );
            generator = system.generator(in_force.as_ref().unwrap_or(model), &fixed, &random)?;
            memo.clear();
        }
        let elapsed = current_time.until(&step.time)?;
        if !elapsed.is_exactly_zero() {
            // The step is written once for this loop and for a lane pass (issue #17).
            propagate(
                &generator,
                &infusion_rates,
                &mut amounts,
                &elapsed,
                current_time.value,
                step.time.value,
                integral.as_mut(),
                &mut memo,
            )?;
            current_time = step.time.clone();
        }
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; reseed
            // the rate matrix and baseline for the incoming one.
            active = (group, period);
            if let Some(drive) = occasion.as_mut() {
                ((fixed, random), in_force) = (drive.params)(group, period, &Default::default())?;
                fixed.extend(
                    entered
                        .iter()
                        .map(|(id, value)| (id.clone(), value.clone())),
                );
                generator =
                    system.generator(in_force.as_ref().unwrap_or(model), &fixed, &random)?;
                memo.clear();
                initial = in_force
                    .as_ref()
                    .unwrap_or(model)
                    .initial_state_forward(&fixed, &random, dim, start)?;
            }
        }
        let contexts = occasion.as_ref().map(|drive| &drive.contexts);
        let Some(slot) = source.settle(
            (group, period),
            contexts,
            step.slot,
            &step.time,
            &mut || {
                compartments
                    .iter()
                    .cloned()
                    .zip(amounts.iter().cloned())
                    .collect()
            },
        )?
        else {
            continue;
        };
        let record = match slot {
            crate::dose_events::Slot::Action(action) => {
                crate::dose_route::admit_action(&table, &action)?;
                match action {
                    crate::dose_events::Action::Bolus { amount } => {
                        let target = system.instantaneous_target(model, DoseShape::IvBolus)?;
                        amounts[target] = amounts[target].add(&amount);
                    }
                    crate::dose_events::Action::Extravascular { amount, .. } => {
                        let target = system
                            .instantaneous_target(model, DoseShape::ExtravascularInstantaneous)?;
                        amounts[target] = amounts[target].add(&amount);
                    }
                    crate::dose_events::Action::InfusionStart {
                        rate,
                        administration,
                        ..
                    } => {
                        let target = system.finite_target(model, administration)?;
                        infusion_rates[target] = infusion_rates[target].add(&rate);
                        memo.clear();
                    }
                    crate::dose_events::Action::InfusionStop {
                        rate,
                        administration,
                        ..
                    } => {
                        let target = system.finite_target(model, administration)?;
                        infusion_rates[target] = infusion_rates[target].subtract(&rate);
                        memo.clear();
                    }
                    crate::dose_events::Action::Reset { to } => {
                        for (index, amount) in to {
                            amounts[index] = amount;
                        }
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
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => {}
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below.
            EventKind::AnalysisProbe { side } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let clocks = record_clocks.as_ref().map_or_else(BTreeMap::new, |clocks| {
                    clocks.at(subject, record.time, Some(record.source_row))
                });
                let observed = system.read(
                    in_force.as_ref().unwrap_or(model),
                    endpoint,
                    &amounts,
                    &fixed,
                    &random,
                    record,
                    &clocks,
                )?;
                if let Some(sink) = probes.as_mut() {
                    // The linear system in force (issue #237): the read-out's coefficients are
                    // its reads of the unit states less its read of the zero state, which is the
                    // offset a read-out not linear in the state shows.
                    let read_at = |values: Vec<T>| -> Result<f64> {
                        Ok(system
                            .read(
                                in_force.as_ref().unwrap_or(model),
                                endpoint,
                                &values,
                                &fixed,
                                &random,
                                record,
                                &clocks,
                            )?
                            .value())
                    };
                    let zero = vec![T::constant(0.0, dim); n];
                    let offset = read_at(zero.clone())?;
                    let mut output = Vec::with_capacity(n);
                    for index in 0..n {
                        let mut unit = zero.clone();
                        unit[index] = T::constant(1.0, dim);
                        output.push(read_at(unit)? - offset);
                    }
                    let mut inflow: Vec<f64> =
                        infusion_rates.iter().map(|rate| rate.value()).collect();
                    if let Some(constant) = &generator.constant {
                        for (total, term) in inflow.iter_mut().zip(constant) {
                            *total += term.value();
                        }
                    }
                    let linear = crate::derived_metrics::probe::LinearGenerator {
                        rates: generator
                            .rates
                            .iter()
                            .map(|row| row.iter().map(|rate| rate.value()).collect())
                            .collect(),
                        inflow,
                        output,
                        offset,
                    };
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: None,
                        endpoint,
                        value: observed.value(),
                        gradient: observed.gradient_vector(),
                        side: *side,
                        state: Some(amounts.iter().map(|amount| amount.value()).collect()),
                        generator: Some(linear),
                    });
                }
            }
            EventKind::Reset {
                compartments,
                assignment,
                steady_state,
            } => {
                // A baseline that reads the event time is the one in force at the reset (#303);
                // a declared state assignment's values are evaluated there (#329).
                let at_reset;
                let baseline = if steady_state.is_some() {
                    let instant = ClockInstant::from(record.time);
                    at_reset = crate::steady_state::linear_baseline(
                        model,
                        &fixed,
                        &random,
                        dim,
                        crate::steady_state::at_record(model, subject, record, instant)?,
                    )?;
                    &at_reset
                } else if model.initial_state_reads_time() || assignment.is_some() {
                    at_reset = in_force.as_ref().unwrap_or(model).initial_state_forward(
                        &fixed,
                        &random,
                        dim,
                        ClockInstant::from(record.time).with_assignment(assignment.as_deref()),
                    )?;
                    &at_reset
                } else {
                    &initial
                };
                for index in
                    crate::initial_state::reset_indices(model, compartments, assignment.as_deref())?
                {
                    amounts[index] = crate::steady_state::after_reset(
                        steady_state.as_deref(),
                        &amounts[index],
                        crate::initial_state::amount_or_zero(baseline, index, dim),
                    );
                }
            }
            EventKind::BolusDose { amount } => {
                table.admit(DoseShape::IvBolus)?;
                let target = system.instantaneous_target(model, DoseShape::IvBolus)?;
                let dose_const = T::constant(*amount, dim);
                amounts[target] = amounts[target].add(&dose_const);
            }
            EventKind::InfusionStart {
                rate,
                administration,
            } => {
                crate::dose_route::admit_event(&table, &record.event)?;
                let target = system.finite_target(model, *administration)?;
                let rate_const = T::constant(*rate, dim);
                infusion_rates[target] = infusion_rates[target].add(&rate_const);
                memo.clear();
            }
            EventKind::InfusionStop {
                rate,
                administration,
            } => {
                let target = system.finite_target(model, *administration)?;
                let next = system.stopped_rate(infusion_rates[target].value(), *rate)?;
                infusion_rates[target] = T::constant(next, dim);
                memo.clear();
            }
            // An observation in any record state reads what its endpoint observes; the row is
            // built where every kernel loop and every lane pass builds it.
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                let pred_dual = system.read(
                    model,
                    endpoint,
                    &amounts,
                    &fixed,
                    &random,
                    record,
                    &record_clocks.as_ref().map_or_else(BTreeMap::new, |clocks| {
                        clocks.at(subject, record.time, Some(record.source_row))
                    }),
                )?;
                let mut prediction =
                    crate::observation_class_prediction(model, subject, record, pred_dual.value())?
                        .expect("an observation-class record");
                // The state a `generic_ode` endpoint's likelihood reads (issue #197).
                if matches!(model.kernel, mantra_model::CompiledComponent::GenericOde(_)) {
                    prediction.state = crate::ode::read_record_state(
                        model,
                        endpoint,
                        &amounts,
                        crate::CarriedState::of,
                    )?;
                }
                predictions.push((prediction, pred_dual));
            }
            EventKind::ExtravascularDose { amount } => {
                table.admit(DoseShape::ExtravascularInstantaneous)?;
                let target =
                    system.instantaneous_target(model, DoseShape::ExtravascularInstantaneous)?;
                let dose_const = T::constant(*amount, dim);
                amounts[target] = amounts[target].add(&dose_const);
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
    use mantra_types::math;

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
                * ((l1 + k21) * math::exp(l1 * point.time)
                    - (l2 + k21) * math::exp(l2 * point.time));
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

        let exp_a = matrix_exp(&(&a * t)).unwrap();
        let expected = math::exp(-k * t);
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
            assert!(tm.is_sub_stochastic(t).unwrap());
            let exp_k = matrix_exp(&(&tm.matrix * t)).unwrap();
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

        let (exp_a, d_exp_a) = matrix_exp_sens(&a, &[da_dk10]).unwrap();
        assert_eq!(d_exp_a.len(), 1);
        assert!((exp_a - matrix_exp(&a).unwrap()).norm() < 1e-14);

        // Finite difference check on d(exp(A))/d(k10)
        let h = 1e-6;
        let mut a_plus = a.clone();
        a_plus[(0, 0)] -= h;
        let mut a_minus = a.clone();
        a_minus[(0, 0)] += h;
        let fd = (matrix_exp(&a_plus).unwrap() - matrix_exp(&a_minus).unwrap()) / (2.0 * h);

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
            let expected = (r_inf / k) * (1.0 - math::exp(-k * t));
            // Relative to the amount: the inflow column gives the augmented generator a norm
            // near `R t`, and each of the squarings that brings it to `PADE_THETA` adds a rounding
            // (two more since issue #284), about `2e-14` of the amount at `t = 2`.
            assert!(
                (state[0] - expected).abs() < 1e-13 * expected.abs(),
                "t={t}: expected {expected}, got {}",
                state[0]
            );
        }
    }
}
