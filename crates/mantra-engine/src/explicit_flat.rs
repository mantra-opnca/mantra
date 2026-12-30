//! The explicit jet steppers' drive over flat entries (issue #437).
//!
//! [`crate::tsit45_jet`] steps a state of jets, one per compartment, and a step is seven
//! right-hand-side evaluations and a few linear combinations of the stages. On the carriers the
//! steppers run on, the combinations are entry by entry: a sum adds each entry to the
//! corresponding entry and a scaling multiplies each entry by the factor
//! (`FirstOrderFixed::jet_add` and `jet_scale`, and `SecondOrderFixed`'s and `HigherOrderDual`'s
//! of one shape). So a state held as the entries of its jets, one flat array of `n * E` numbers,
//! steps to the same bits as the state held as jets, when every operation is the jets' own on each
//! entry, in the same order: a stage point is `y + k_1 (h a_1) + k_2 (h a_2) + ...`, left to
//! right, over the stages whose weight is not zero, each weight formed as `h * a_j`.
//!
//! Held that way, a combination is a loop over contiguous numbers with no copy of a jet, no
//! allocation and no dispatch per stage, and a recorded right-hand-side program reads its state
//! inputs and writes its derivatives as the entries they are, where the carrier drive pushed each
//! jet's entries into the program's inputs and built a jet from its outputs at every evaluation.
//! On `mm_oral_ode`'s factored `lbfgs` fit the combinations, the copies and the conversions were
//! about 40% of the time (`validation/ode_solver_cost/`).
//!
//! The drive is taken where it holds the carrier drive's bits by construction: a recorded program
//! is in force for the right-hand side and no leaf varies in time. A right-hand-side evaluation no
//! program answers is walked on jets read from the entries, and its jets are written back. A
//! derivative of another shape than the state's (a `HigherOrderDual` whose gradings differ, which
//! the carrier drive's sums would merge) cannot be held as the state's entries: the drive then
//! stops, and the solve is the carrier drive's from its start, the same solve. Neither depends on
//! a value.

use mantra_model::{
    DualNumber, ExecutableModelPlan, FirstOrderFixed, FlatCarrier, FlatSquare, ForwardValue,
    HigherOrderDual, HigherOrderShape, SecondOrderDual, SecondOrderFixed,
};
use mantra_types::{math, MantraError, OdeSolverFailureKind, Result, SemanticId};

use crate::rodas4::MIN_RELATIVE_STEP;
use crate::rodas4_jet::{EntriesForward, JetRhsLeaves};
use crate::telemetry;

/// A carrier the drive holds as its entries: their layout and how a carrier crosses into and out
/// of them. Every implementor's `add` and `scale` are entry by entry over one layout, which is
/// what the drive relies on to hold the carrier drive's bits.
pub(crate) trait FlatJet: DualNumber {
    /// The layout of a carrier's entries; two carriers of one shape hold theirs at the same places.
    type Shape: Copy + PartialEq + std::fmt::Debug;
    fn flat_shape(&self) -> Self::Shape;
    fn shape_entries(shape: &Self::Shape) -> usize;
    /// Writes the carrier's entries into `out`, which holds exactly [`Self::shape_entries`].
    fn write_entries(&self, out: &mut [f64], buffer: &mut Vec<f64>);
    /// The carrier of `shape` whose entries are `entries`.
    fn from_flat(shape: &Self::Shape, entries: &[f64]) -> Self;
}

impl<const N: usize> FlatJet for FirstOrderFixed<N> {
    type Shape = ();

    fn flat_shape(&self) -> Self::Shape {}

    fn shape_entries(_: &Self::Shape) -> usize {
        <Self as FlatCarrier<f64>>::ENTRIES
    }

    fn write_entries(&self, out: &mut [f64], _: &mut Vec<f64>) {
        out[0] = self.value;
        out[1..].copy_from_slice(&self.derivatives);
    }

    fn from_flat(_: &Self::Shape, entries: &[f64]) -> Self {
        <Self as FlatCarrier<f64>>::from_entries(entries)
    }
}

impl<const N: usize> FlatJet for SecondOrderFixed<N> {
    type Shape = ();

    fn flat_shape(&self) -> Self::Shape {}

    fn shape_entries(_: &Self::Shape) -> usize {
        <Self as FlatCarrier<f64>>::ENTRIES
    }

    fn write_entries(&self, out: &mut [f64], _: &mut Vec<f64>) {
        out[0] = self.value;
        out[1..=N].copy_from_slice(&self.gradient);
        for (i, row) in self.hessian.iter().enumerate() {
            out[1 + N + i * N..1 + N + (i + 1) * N].copy_from_slice(row);
        }
    }

    fn from_flat(_: &Self::Shape, entries: &[f64]) -> Self {
        <Self as FlatCarrier<f64>>::from_entries(entries)
    }
}

impl FlatJet for ForwardValue {
    /// The number of derivatives.
    type Shape = usize;

    fn flat_shape(&self) -> Self::Shape {
        self.derivatives.len()
    }

    fn shape_entries(shape: &Self::Shape) -> usize {
        1 + shape
    }

    fn write_entries(&self, out: &mut [f64], _: &mut Vec<f64>) {
        out[0] = self.value;
        out[1..].copy_from_slice(&self.derivatives);
    }

    fn from_flat(shape: &Self::Shape, entries: &[f64]) -> Self {
        ForwardValue {
            value: entries[0],
            derivatives: entries[1..=*shape].to_vec(),
        }
    }
}

impl FlatJet for SecondOrderDual {
    /// The number of coordinates.
    type Shape = usize;

    fn flat_shape(&self) -> Self::Shape {
        self.gradient.len()
    }

    fn shape_entries(shape: &Self::Shape) -> usize {
        1 + shape + shape * shape
    }

    fn write_entries(&self, out: &mut [f64], _: &mut Vec<f64>) {
        let n = self.gradient.len();
        out[0] = self.value;
        out[1..=n].copy_from_slice(&self.gradient);
        out[1 + n..].copy_from_slice(self.hessian.as_flat());
    }

    fn from_flat(shape: &Self::Shape, entries: &[f64]) -> Self {
        let n = *shape;
        let mut hessian = FlatSquare::zeros(n);
        hessian
            .as_flat_mut()
            .copy_from_slice(&entries[1 + n..1 + n + n * n]);
        SecondOrderDual {
            value: entries[0],
            gradient: entries[1..=n].to_vec(),
            hessian,
        }
    }
}

impl FlatJet for HigherOrderDual {
    type Shape = HigherOrderShape;

    fn flat_shape(&self) -> Self::Shape {
        self.shape()
    }

    fn shape_entries(shape: &Self::Shape) -> usize {
        shape.entries()
    }

    fn write_entries(&self, out: &mut [f64], buffer: &mut Vec<f64>) {
        buffer.clear();
        self.push_entries(buffer);
        out.copy_from_slice(buffer);
    }

    fn from_flat(shape: &Self::Shape, entries: &[f64]) -> Self {
        HigherOrderDual::from_entries(shape, entries)
    }
}

static FLAT_SOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many solves the drive over entries completed in this process: a count of work for tests,
/// never part of a result.
#[cfg(test)]
pub(crate) fn flat_solves() -> u64 {
    FLAT_SOLVES.load(std::sync::atomic::Ordering::Relaxed)
}

/// An explicit Runge-Kutta pair as the drive steps it.
#[derive(Debug, Clone, PartialEq)]
pub struct ExplicitTableau {
    pub stages: usize,
    pub c: Vec<f64>,
    /// Row `i` weighs the stages before stage `i`.
    pub a: Vec<Vec<f64>>,
    /// The solution's weights. A first-same-as-last pair's are its last row of `a`, the last
    /// stage's point being the step's new state and its derivative the next step's first stage.
    pub b: Vec<f64>,
    pub first_same_as_last: bool,
    /// The weights of the error estimate, `b - b_hat`.
    pub d: Vec<f64>,
    /// `1 / (q + 1)` of the embedded estimate.
    pub error_exponent: f64,
    /// The continuous extension, stage `i`'s weight at `theta` being
    /// `sum_p beta[i][p] theta^(p+1)`; a pair with none lands its steps on every target instead.
    pub beta: Option<Vec<Vec<f64>>>,
    pub name: &'static str,
}

/// Verner's "most efficient" 7(6) pair (J. H. Verner, "Numerically optimal Runge-Kutta pairs with
/// interpolants", *Numer. Algorithms* 53 (2010) 383-396): ten stages, order 7 with an embedded
/// order-6 estimate, not first-same-as-last (issue #437). The digits are those of
/// `OrdinaryDiffEq.jl`'s `Vern7Tableau` (MIT; all 58 nonzero entries compared equal at commit
/// `b0c4b0f0`, `lib/OrdinaryDiffEqVerner/src/verner_tableaus.jl`); the order conditions of both
/// weights are checked by `the_vern7_weights_meet_their_order_conditions`, which builds every
/// rooted tree to order 7 (85 conditions) and 6 (37) and tests each elementary weight against
/// `1 / gamma`. Its own continuous extension needs further stages, so the pair lands a step on every
/// target and keeps none.
pub(crate) static VERN7: std::sync::LazyLock<ExplicitTableau> = std::sync::LazyLock::new(|| {
    let b = vec![
        0.04715561848627222,
        0.0,
        0.0,
        0.25750564298434153,
        0.26216653977412624,
        0.15216092656738558,
        0.4939969170032485,
        -0.29430311714032503,
        0.08131747232495111,
        0.0,
    ];
    let b_tilde = vec![
        0.002547011879931045,
        0.0,
        0.0,
        -0.00965839487279575,
        0.04206470975639691,
        -0.0666822437469301,
        0.2650097464621281,
        -0.29430311714032503,
        0.08131747232495111,
        -0.02029518466335628,
    ];
    ExplicitTableau {
        stages: 10,
        c: vec![
            0.0,
            0.005,
            0.10888888888888888,
            0.16333333333333333,
            0.4555,
            0.6095094489978381,
            0.884,
            0.925,
            1.0,
            1.0,
        ],
        a: vec![
            vec![],
            vec![0.005],
            vec![-1.07679012345679, 1.185679012345679],
            vec![0.04083333333333333, 0.0, 0.1225],
            vec![
                0.6389139236255726,
                0.0,
                -2.455672638223657,
                2.272258714598084,
            ],
            vec![
                -2.6615773750187572,
                0.0,
                10.804513886456137,
                -8.3539146573962,
                0.820487594956657,
            ],
            vec![
                6.067741434696772,
                0.0,
                -24.711273635911088,
                20.427517930788895,
                -1.9061579788166472,
                1.006172249242068,
            ],
            vec![
                12.054670076253203,
                0.0,
                -49.75478495046899,
                41.142888638604674,
                -4.461760149974004,
                2.042334822239175,
                -0.09834843665406107,
            ],
            vec![
                10.138146522881808,
                0.0,
                -42.6411360317175,
                35.76384003992257,
                -4.3480228403929075,
                2.0098622683770357,
                0.3487490460338272,
                -0.27143900510483127,
            ],
            vec![
                -45.030072034298676,
                0.0,
                187.3272437654589,
                -154.02882369350186,
                18.56465306347536,
                -7.141809679295079,
                1.3088085781613787,
                0.0,
                0.0,
            ],
        ],
        d: b_tilde,
        b,
        first_same_as_last: false,
        error_exponent: 1.0 / 7.0,
        beta: None,
        name: "vern7_jet",
    }
});

/// The controller's bounds (Hairer, Norsett and Wanner, *Solving ODEs I*, II.4: `dopri5`'s
/// `facmin`, `facmax` and `safe`), the carrier drive's.
const SHRINK_LIMIT: f64 = 0.2;
const GROWTH_LIMIT: f64 = 10.0;
const SAFETY: f64 = 0.9;

/// `out = y + sum_j (h w_j) k_j` entry by entry over the stages whose weight is not zero, in stage
/// order: the carrier drive's `combine_into` on every entry.
#[inline]
fn combine(out: &mut [f64], y: &[f64], stages: &[Vec<f64>], weights: &[f64], h: f64) {
    out.copy_from_slice(y);
    for (stage, weight) in stages.iter().zip(weights) {
        if *weight != 0.0 {
            let factor = h * weight;
            for (sum, entry) in out.iter_mut().zip(stage.iter()) {
                *sum += entry * factor;
            }
        }
    }
}

/// What [`drive`] ended with.
pub(crate) enum FlatOutcome<T> {
    /// The solve, its states at every target.
    Solved(Result<Vec<Vec<T>>>),
    /// A derivative of another shape than the state's: nothing was solved.
    OtherShape,
}

/// The right-hand side the drive evaluates: the recorded program over entries where `leaves`
/// take them ([`JetRhsLeaves::takes_entries`]), and otherwise the carriers'
/// [`crate::rodas4_jet::evaluate_jet_rhs_into`] on jets read from the entries.
pub(crate) struct FlatRhs<'a, T> {
    pub(crate) plan: &'a ExecutableModelPlan,
    pub(crate) compartments: &'a [SemanticId],
    pub(crate) fixed: &'a std::collections::BTreeMap<SemanticId, T>,
    pub(crate) random: &'a std::collections::BTreeMap<SemanticId, T>,
    pub(crate) continuous:
        &'a std::collections::BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    pub(crate) leaves: Option<&'a JetRhsLeaves<T>>,
    pub(crate) infusion_rates: &'a [f64],
    pub(crate) dimension: usize,
    /// The declared affine split (issue #437): the feed-forward affine block in closed form at
    /// every point the drive forms, the error test over the other compartments alone.
    pub(crate) split: Option<&'a SplitForcing<T>>,
}

/// The feed-forward affine block of a `generic_ode` component (issue #437,
/// `mantra_model::AffineSplit`) over one solve: `u' = A u + c` with `A` and `c` the block's rates
/// and constant term plus the running infusions into it, constant between the events that bound
/// the solve. The block is advanced from a step's start to each point the step forms by the
/// matrix exponential, on the state's own carrier, so its derivatives are exact as its values are.
pub(crate) struct SplitForcing<T> {
    /// The block's compartments, as positions in the state.
    upstream: Vec<usize>,
    /// The others, in order: the compartments the drive integrates and its error test reads.
    rest: Vec<usize>,
    rates: Vec<Vec<T>>,
    inflows: Vec<T>,
    /// `A` diagonal and `c` exactly zero, so each compartment is `u_j(0) exp(a_jj s)`.
    decay_only: bool,
}

impl<T: DualNumber> SplitForcing<T> {
    /// The block of `plan`'s component at the maps' values, with the running `infusion_rates`
    /// (one per compartment); an error where the component has no block.
    pub(crate) fn new(
        plan: &ExecutableModelPlan,
        fixed: &std::collections::BTreeMap<SemanticId, T>,
        random: &std::collections::BTreeMap<SemanticId, T>,
        infusion_rates: &[f64],
        compartments: usize,
        dimension: usize,
    ) -> Result<Self> {
        let refuse = |why: &str| {
            MantraError::Unsupported(format!(
                "the affine_split backend (`--generic-ode-backend affine_split`) is refused: {why}"
            ))
        };
        let split = match plan.generic_ode_affine_split() {
            Some(mantra_model::AffineSplitAnalysis::Split(split)) => split,
            Some(mantra_model::AffineSplitAnalysis::Unavailable(why)) => {
                return Err(refuse(why.message()))
            }
            None => return Err(refuse("the model has no generic_ode component")),
        };
        if !plan.model_events.is_empty() {
            return Err(refuse(
                "the model declares model-triggered events, whose decision solves need the \
integrator's own state",
            ));
        }
        if plan.occasion_block.is_some()
            || plan.period_block.is_some()
            || !plan.iov_lumped.is_empty()
        {
            return Err(refuse(
                "the plan has occasion-, period-level or lumped random effects, whose solves it \
has not been checked on",
            ));
        }
        let (rates, constant) =
            plan.generic_ode_affine_split_forward(fixed, random, &mut Vec::new())?;
        let lift = |jet: T| {
            if jet.dimension() == dimension {
                jet
            } else {
                // A coefficient that reads no coordinate (an empty map) holds no derivative slot.
                T::constant(jet.value(), dimension)
            }
        };
        let rates: Vec<Vec<T>> = rates
            .into_iter()
            .map(|row| row.into_iter().map(lift).collect())
            .collect();
        let mut infused = false;
        let inflows: Vec<T> = constant
            .into_iter()
            .zip(&split.upstream)
            .map(|(constant, &index)| {
                let rate = infusion_rates.get(index).copied().unwrap_or(0.0);
                infused |= rate != 0.0;
                let constant = lift(constant);
                if rate == 0.0 {
                    constant
                } else {
                    constant.add(&T::constant(rate, dimension))
                }
            })
            .collect();
        let form = &split.form;
        let decay_only = !infused
            && form.constant.iter().all(Option::is_none)
            && form.rates.iter().enumerate().all(|(row, entries)| {
                entries
                    .iter()
                    .enumerate()
                    .all(|(column, entry)| row == column || entry.is_none())
            });
        let upstream = split.upstream.clone();
        let rest = (0..compartments)
            .filter(|index| !upstream.contains(index))
            .collect();
        Ok(Self {
            upstream,
            rest,
            rates,
            inflows,
            decay_only,
        })
    }

    /// The block `s` after it held `start`.
    fn advance(&self, start: &[T], s: f64) -> Result<Vec<T>> {
        if s == 0.0 {
            return Ok(start.to_vec());
        }
        if self.decay_only {
            return Ok(start
                .iter()
                .enumerate()
                .map(|(j, amount)| amount.multiply(&self.rates[j][j].scale(s).exp()))
                .collect());
        }
        let mut amounts = start.to_vec();
        crate::kernel_steps::matrix_exponential::advance(
            &self.rates,
            &self.inflows,
            &mut amounts,
            &crate::kernel_steps::Elapsed::Fixed(s),
        )
        .into_result()?;
        Ok(amounts)
    }
}

/// The block's closed form `s` after `start` written over its compartments' entries of `state`;
/// `false` where a jet comes back in a layout of its own that is not a constant's.
#[allow(clippy::too_many_arguments)]
fn force_block<T: FlatJet>(
    forcing: &SplitForcing<T>,
    start: &[T],
    s: f64,
    state: &mut [f64],
    shape: &T::Shape,
    entries: usize,
    buffer: &mut Vec<f64>,
    own: &mut Vec<f64>,
) -> Result<bool> {
    for (jet, &index) in forcing.advance(start, s)?.iter().zip(&forcing.upstream) {
        let jet_entries = &mut state[index * entries..(index + 1) * entries];
        if jet.flat_shape() == *shape {
            jet.write_entries(jet_entries, buffer);
        } else if positive_zero_derivatives(jet, own) {
            jet_entries.fill(0.0);
            jet_entries[0] = jet.value();
        } else {
            return Ok(false);
        }
    }
    Ok(true)
}

/// One lane's right-hand side over entries (issue #437): the recorded program where its leaves
/// take entries, and otherwise the carriers' walk on jets read from the entries, each followed by
/// the running constant inflows. The scalar drive and the lane drive call this one evaluation.
pub(crate) struct FlatEval<'p, 'a, T: FlatJet> {
    problem: &'p FlatRhs<'a, T>,
    shape: T::Shape,
    entries: usize,
    takes_entries: bool,
    permuted: Vec<f64>,
    walk_scratch: Vec<T>,
    walk_out: Vec<T>,
    walk_state: Vec<T>,
    own: Vec<f64>,
    buffer: Vec<f64>,
    pub(crate) evaluations: u64,
}

impl<'p, 'a, T: FlatJet> FlatEval<'p, 'a, T> {
    pub(crate) fn new(problem: &'p FlatRhs<'a, T>, shape: T::Shape, entries: usize) -> Self {
        Self {
            problem,
            shape,
            entries,
            takes_entries: problem.leaves.is_some_and(JetRhsLeaves::takes_entries),
            permuted: Vec::new(),
            walk_scratch: Vec::new(),
            walk_out: Vec::new(),
            walk_state: Vec::new(),
            own: Vec::new(),
            buffer: Vec::new(),
            evaluations: 0,
        }
    }

    /// The right-hand side at `(state, t)` into `out`; `false` where a derivative is of another
    /// shape than the state's.
    pub(crate) fn eval(&mut self, state: &[f64], t: f64, out: &mut [f64]) -> bool {
        let FlatRhs {
            plan,
            compartments,
            fixed,
            random,
            continuous,
            leaves,
            infusion_rates,
            dimension,
            ..
        } = *self.problem;
        let (shape, entries) = (self.shape, self.entries);
        let n = compartments.len();
        self.evaluations += 1;
        let answered = match leaves {
            Some(leaves) if self.takes_entries => {
                leaves.forward_entries(plan, state, t, entries, &shape, &mut self.permuted, out)
            }
            _ => EntriesForward::Walk,
        };
        match answered {
            EntriesForward::Written => {
                if crate::step_trace::is_watching() && state.iter().all(|entry| entry.is_finite()) {
                    crate::step_trace::record_tape_evaluation(
                        (0..n).map(|i| state[i * entries]),
                        false,
                    );
                }
            }
            EntriesForward::OtherShape => return false,
            EntriesForward::Walk => {
                self.walk_state.clear();
                self.walk_state.extend(
                    (0..n).map(|i| T::from_flat(&shape, &state[i * entries..(i + 1) * entries])),
                );
                match leaves {
                    // The program was asked over entries already.
                    Some(leaves) if self.takes_entries => leaves.walk_into(
                        plan,
                        compartments,
                        &mut self.walk_scratch,
                        &[],
                        dimension,
                        &self.walk_state,
                        t,
                        &mut self.walk_out,
                    ),
                    _ => crate::rodas4_jet::evaluate_jet_rhs_into(
                        plan,
                        compartments,
                        fixed,
                        random,
                        continuous,
                        leaves,
                        &mut self.walk_scratch,
                        &[],
                        dimension,
                        &self.walk_state,
                        t,
                        &mut self.walk_out,
                    ),
                }
                for (i, jet) in self.walk_out.iter().enumerate() {
                    let jet_entries = &mut out[i * entries..(i + 1) * entries];
                    if jet.flat_shape() == shape {
                        jet.write_entries(jet_entries, &mut self.buffer);
                    } else if positive_zero_derivatives(jet, &mut self.own) {
                        // A constant (a failed evaluation's NaN) in a layout of its own: the
                        // carrier drive's sums read `+0` at every slot of the state's layout, as
                        // the state's layout with `+0` there does.
                        jet_entries.fill(0.0);
                        jet_entries[0] = jet.value();
                    } else {
                        return false;
                    }
                }
            }
        }
        // The constant inflow into each compartment under an active finite-duration dose: the
        // carrier's sum with a constant, whose derivative entries are zeros.
        for (index, rate) in infusion_rates.iter().enumerate() {
            if *rate != 0.0 {
                let jet = &mut out[index * entries..(index + 1) * entries];
                jet[0] += *rate;
                for entry in &mut jet[1..] {
                    *entry += 0.0;
                }
            }
        }
        true
    }
}

/// The explicit pair `tableau` over the state's entries. Under [`crate::tsit45_jet`]'s pair it is
/// that module's carrier drive (`drive_with_program`), the same decisions on the same values and
/// every step the same bits. A pair with no continuous extension lands a step on every target and
/// shows no dense watcher (its callers refuse one).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive<T: FlatJet>(
    tableau: &ExplicitTableau,
    problem: &FlatRhs<'_, T>,
    y0: &[T],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> FlatOutcome<T> {
    let FlatRhs {
        compartments,
        split,
        ..
    } = *problem;
    let n = compartments.len();
    let Some(shape) = y0.first().map(FlatJet::flat_shape) else {
        return FlatOutcome::OtherShape;
    };
    if y0.len() != n || y0.iter().any(|jet| jet.flat_shape() != shape) {
        return FlatOutcome::OtherShape;
    }
    let watched = match crate::explicit_watch::WatchedDrive::begin(budget) {
        Ok(watched) => watched,
        Err(error) => return FlatOutcome::Solved(Err(error)),
    };
    let entries = T::shape_entries(&shape);
    let width = n * entries;
    let mut buffer = Vec::new();
    let mut y = vec![0.0; width];
    for (i, jet) in y0.iter().enumerate() {
        jet.write_entries(&mut y[i * entries..(i + 1) * entries], &mut buffer);
    }
    // The compartments the error test reads: every one, or under a split those it integrates.
    let all: Vec<usize>;
    let rest: &[usize] = match split {
        Some(forcing) => &forcing.rest,
        None => {
            all = (0..n).collect();
            &all
        }
    };
    let atol_rest: Vec<f64> = rest.iter().map(|&i| atol[i]).collect();
    // The block at the current step's start, on the carrier (a split only).
    let block_at = |state: &[f64]| -> Vec<T> {
        split.map_or_else(Vec::new, |forcing| {
            forcing
                .upstream
                .iter()
                .map(|&i| T::from_flat(&shape, &state[i * entries..(i + 1) * entries]))
                .collect()
        })
    };
    let mut force_buffer = Vec::new();
    let mut force_own = Vec::new();

    // The right-hand side at `state` into `out`: the recorded program, or the walk on jets read
    // from the entries. `false` where a derivative is of another shape than the state's.
    let mut eval = FlatEval::new(problem, shape, entries);
    let mut rhs = |state: &[f64], t: f64, out: &mut [f64]| -> bool { eval.eval(state, t, out) };

    let stages_count = tableau.stages;
    let last = stages_count - 1;
    let t_stop = *targets.last().expect("non-empty targets");
    let mut accepted_steps: u64 = 0;
    let mut rejected_attempts: u64 = 0;
    let mut other_shape = false;
    let values = |state: &[f64]| -> Vec<f64> { (0..n).map(|i| state[i * entries]).collect() };
    let tested = |state: &[f64]| -> Vec<f64> { rest.iter().map(|&i| state[i * entries]).collect() };
    let emit = |state: &[f64]| -> Vec<T> {
        (0..n)
            .map(|i| T::from_flat(&shape, &state[i * entries..(i + 1) * entries]))
            .collect()
    };
    let result = (|| -> Result<Vec<Vec<T>>> {
        let mut results = Vec::with_capacity(targets.len());
        let mut t = base_time;
        let mut next_target = 0usize;
        let mut stages: Vec<Vec<f64>> = (0..stages_count).map(|_| vec![0.0; width]).collect();
        let mut point = vec![0.0; width];
        let mut y_new = vec![0.0; width];
        if !rhs(&y, t, &mut stages[0]) {
            other_shape = true;
            return Ok(Vec::new());
        }
        // Whether `stages[0]` holds the derivative at `(t, y)`.
        let mut first_stage_held = true;
        let mut probe_failed = false;
        let mut block = block_at(&y);
        let mut probe_error = None;
        let mut h = crate::rodas4::starting_step_of_order(
            &tested(&y),
            &tested(&stages[0]),
            |h| {
                let mut y1: Vec<f64> = y.iter().zip(&stages[0]).map(|(a, b)| a + b * h).collect();
                if let Some(forcing) = split {
                    match force_block(
                        forcing,
                        &block,
                        h,
                        &mut y1,
                        &shape,
                        entries,
                        &mut force_buffer,
                        &mut force_own,
                    ) {
                        Ok(true) => {}
                        Ok(false) => probe_failed = true,
                        Err(error) => probe_error = Some(error),
                    }
                }
                let mut f1 = vec![0.0; width];
                if !rhs(&y1, t + h, &mut f1) {
                    probe_failed = true;
                }
                tested(&f1)
            },
            t_stop - base_time,
            rtol,
            &atol_rest,
            tableau.error_exponent,
        );
        if let Some(error) = probe_error {
            return Err(error);
        }
        if probe_failed {
            other_shape = true;
            return Ok(Vec::new());
        }
        // A pair with no continuous extension reports a target the solve starts on as it is.
        if tableau.beta.is_none() {
            while next_target < targets.len() && targets[next_target] <= t {
                let state = emit(&y);
                crate::step_trace::record_output_state(targets[next_target], n, |i| {
                    state[i].value()
                });
                results.push(state);
                next_target += 1;
            }
        }
        let mut covered = crate::step_trace::is_tracing().then(Vec::new);
        let mut weights = vec![0.0; stages_count];
        let mut paced_from = 0.0;

        while t < t_stop {
            accepted_steps += 1;
            if accepted_steps as usize > budget {
                return Err(MantraError::OdeSolverFailure {
                    kind: OdeSolverFailureKind::StepBudgetExceeded,
                    message: format!(
                        "{} solve exceeded the {budget}-step budget without reaching the target \
                         time{}",
                        tableau.name,
                        crate::ode::algebraic_note()
                    ),
                });
            }
            if !first_stage_held {
                if !rhs(&y, t, &mut stages[0]) {
                    other_shape = true;
                    return Ok(Vec::new());
                }
                first_stage_held = true;
            }
            let min_h = (t_stop - t) * MIN_RELATIVE_STEP;
            let mut rejects_left = budget;
            let mut rejected_here = false;
            // Where the step must end: the last target under a continuous extension, the next
            // target without one.
            let landing = if tableau.beta.is_some() {
                t_stop
            } else {
                targets[next_target]
            };
            let proposed = h;
            h = h.min(landing - t);
            let (step_h, next_h) = loop {
                if h < min_h {
                    return Err(MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::MinimumStepSizeReached,
                        message: format!(
                            "{} step size underflowed below {min_h:e} at t={t} without an \
                             acceptable local error{}",
                            tableau.name,
                            crate::ode::algebraic_note()
                        ),
                    });
                }
                for stage in 1..stages_count {
                    let (done, later) = stages.split_at_mut(stage);
                    combine(&mut point, &y, done, &tableau.a[stage], h);
                    if let Some(forcing) = split {
                        if !force_block(
                            forcing,
                            &block,
                            tableau.c[stage] * h,
                            &mut point,
                            &shape,
                            entries,
                            &mut force_buffer,
                            &mut force_own,
                        )? {
                            other_shape = true;
                            return Ok(Vec::new());
                        }
                    }
                    if !rhs(&point, t + tableau.c[stage] * h, &mut later[0]) {
                        other_shape = true;
                        return Ok(Vec::new());
                    }
                }
                if tableau.first_same_as_last {
                    // The last stage's point is the new state.
                    std::mem::swap(&mut y_new, &mut point);
                } else {
                    combine(&mut y_new, &y, &stages, &tableau.b, h);
                    if let Some(forcing) = split {
                        if !force_block(
                            forcing,
                            &block,
                            h,
                            &mut y_new,
                            &shape,
                            entries,
                            &mut force_buffer,
                            &mut force_own,
                        )? {
                            other_shape = true;
                            return Ok(Vec::new());
                        }
                    }
                }
                let norm = crate::step_trace::error_norm(error_norm(
                    &y, &y_new, &stages, &tableau.d, h, rtol, atol, rest, entries,
                ));
                let factor = if !norm.is_finite() {
                    SHRINK_LIMIT
                } else if norm == 0.0 {
                    GROWTH_LIMIT
                } else {
                    (SAFETY * math::powf(norm, -tableau.error_exponent))
                        .clamp(SHRINK_LIMIT, GROWTH_LIMIT)
                };
                if norm <= 1.0 {
                    let factor = if rejected_here {
                        factor.min(1.0)
                    } else {
                        factor
                    };
                    // A step cut short to land on a target keeps the controller's proposal for
                    // the next (a pair with no continuous extension).
                    let next = if tableau.beta.is_none() && !rejected_here && h < proposed {
                        (h * factor).max(proposed)
                    } else {
                        h * factor
                    };
                    break (h, next);
                }
                rejected_attempts += 1;
                rejected_here = true;
                crate::step_trace::record_rejected_trial(n, |i| y_new[i * entries]);
                if rejects_left == 0 {
                    return Err(MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                        message: format!(
                            "{} exceeded its per-solve rejected-step budget at t={t} (last \
                             weighted error norm {norm:e}){}",
                            tableau.name,
                            crate::ode::algebraic_note()
                        ),
                    });
                }
                rejects_left -= 1;
                h *= factor;
            };
            let end = if step_h == landing - t {
                landing
            } else {
                t + step_h
            };
            crate::step_trace::record_accepted_state(end, n, |i| y_new[i * entries]);
            let start = t;
            if let Some(beta) = tableau.beta.as_ref() {
                let interpolate = |at: f64, weights: &mut [f64], out: &mut [f64]| {
                    let theta = (at - start) / step_h;
                    for (weight, row) in weights.iter_mut().zip(beta) {
                        let mut power = theta;
                        let mut sum = 0.0;
                        for coefficient in row {
                            sum += coefficient * power;
                            power *= theta;
                        }
                        *weight = sum;
                    }
                    combine(out, &y, &stages, weights, step_h);
                };
                if let Some(watch) = dense.as_mut() {
                    let mut at_values = vec![0.0; width];
                    let mut held_weights = vec![0.0; stages_count];
                    watch.step(start, end, &mut |at| {
                        interpolate(at, &mut held_weights, &mut at_values);
                        Ok(values(&at_values))
                    })?;
                }
                while next_target < targets.len() && targets[next_target] <= end {
                    let target = targets[next_target];
                    let state = if target == end {
                        emit(&y_new)
                    } else {
                        interpolate(target, &mut weights, &mut point);
                        if let Some(forcing) = split {
                            if !force_block(
                                forcing,
                                &block,
                                target - start,
                                &mut point,
                                &shape,
                                entries,
                                &mut force_buffer,
                                &mut force_own,
                            )? {
                                other_shape = true;
                                return Ok(Vec::new());
                            }
                        }
                        emit(&point)
                    };
                    crate::step_trace::record_output_state(target, n, |i| state[i].value());
                    results.push(state);
                    if let Some(covered) = covered.as_mut() {
                        covered.push(accepted_steps + rejected_attempts);
                    }
                    next_target += 1;
                }
            } else {
                while next_target < targets.len() && targets[next_target] <= end {
                    let state = emit(&y_new);
                    crate::step_trace::record_output_state(targets[next_target], n, |i| {
                        state[i].value()
                    });
                    results.push(state);
                    if let Some(covered) = covered.as_mut() {
                        covered.push(accepted_steps + rejected_attempts);
                    }
                    next_target += 1;
                }
            }
            if tableau.first_same_as_last {
                stages.swap(0, last);
            } else {
                first_stage_held = false;
            }
            std::mem::swap(&mut y, &mut y_new);
            if split.is_some() {
                block = block_at(&y);
            }
            t = end;
            h = next_h;
            watched.look(
                &mut paced_from,
                accepted_steps,
                t - base_time,
                t_stop - base_time,
            )?;
        }

        if let Some(attempts_at_target) = covered {
            crate::step_trace::record(crate::step_trace::RunTrace {
                order: solve_order,
                base_time,
                targets: targets.to_vec(),
                attempts_at_target,
                accepted: accepted_steps,
                rejected: rejected_attempts,
            });
        }
        debug_assert_eq!(next_target, targets.len());
        Ok(results)
    })();
    if other_shape {
        return FlatOutcome::OtherShape;
    }
    watched.end(&result);
    FLAT_SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    telemetry::record_segment_solve(
        solve_order,
        n,
        targets.len(),
        telemetry::SegmentSolveStatistics {
            steps: accepted_steps,
            error_test_failures: rejected_attempts,
            newton_iterations: 0,
            newton_failures: 0,
            linear_solver_setups: 0,
            linear_solver_setups_from_convergence_fail: 0,
            linear_solver_setups_from_error_test_fail: 0,
            rhs_evaluations: eval.evaluations,
            jacobian_evaluations: 0,
            jacobian_products: 0,
            back_solves: 0,
            domain_rollbacks: 0,
            failure: result.as_ref().err().map(crate::ode::failure_kind),
        },
        0,
    );
    FlatOutcome::Solved(result)
}

/// Lane rounds of [`drive_lanes`] and the lane slots that did work in them: their ratio over the
/// lane count is the utilisation `U` of issue #17's gate G5a. Counts of work, never part of a
/// result.
static LANE_ROUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LANE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LANE_BUSY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(rounds, lane slots, busy slots)` of every [`drive_lanes`] so far in this process.
pub fn lane_drive_statistics() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        LANE_ROUNDS.load(Relaxed),
        LANE_SLOTS.load(Relaxed),
        LANE_BUSY.load(Relaxed),
    )
}

/// One lane of [`drive_lanes`]: [`drive`]'s locals for one problem.
struct Lane<'p, 'a, T: FlatJet> {
    eval: FlatEval<'p, 'a, T>,
    y: Vec<f64>,
    y_new: Vec<f64>,
    point: Vec<f64>,
    stages: Vec<Vec<f64>>,
    weights: Vec<f64>,
    t: f64,
    h: f64,
    next_target: usize,
    first_stage_held: bool,
    accepted_steps: u64,
    rejected_attempts: u64,
    /// Inside an accepted-step iteration whose attempts have been rejected so far.
    in_step: bool,
    rejects_left: usize,
    rejected_here: bool,
    landing: f64,
    proposed: f64,
    min_h: f64,
    results: Vec<Vec<T>>,
    /// How the lane ended; `None` while it steps.
    outcome: Option<FlatOutcome<T>>,
}

/// [`drive`] over several problems at once, each lane with its own step size and its own
/// acceptance (issue #437, per-lane step control): the lanes run in rounds, one step attempt of
/// every lane that is still stepping per round, and every right-hand side a round needs (the
/// first stages, the starting steps' probes, each stage of an attempt) is evaluated for all the
/// lanes that need it at one point, [`evaluate_lanes`]: on the CPU each lane's own evaluation,
/// and where a back end evaluates lanes together, its one call. Each lane performs [`drive`]'s
/// operations on its own numbers in [`drive`]'s order, so each lane's outcome is its own
/// [`drive`]'s, bit for bit (`the_lane_drive_is_the_drive_in_every_lane`).
///
/// The lanes share their start, targets and tolerances, as the points of one subject do. No
/// split block and no dense watcher; `None` under a step trace or a shared error norm, which
/// read one solve's steps, or a state watcher (the caller runs each lane through [`drive`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_lanes<T: FlatJet>(
    tableau: &ExplicitTableau,
    problems: &[FlatRhs<'_, T>],
    y0s: &[Vec<T>],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
) -> Option<Vec<FlatOutcome<T>>> {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::step_trace::is_tracing()
        || crate::step_trace::is_watching()
        || crate::step_trace::is_sharing_error()
        || problems.iter().any(|problem| problem.split.is_some())
        || problems.len() != y0s.len()
        || targets.is_empty()
    {
        return None;
    }
    let watched = match crate::explicit_watch::WatchedDrive::begin(budget) {
        Ok(watched) => watched,
        // Each lane through [`drive`], which fails the same way.
        Err(_) => return None,
    };
    let mut paced_from = vec![0.0; problems.len()];
    let stages_count = tableau.stages;
    let last = stages_count - 1;
    let t_stop = *targets.last().expect("non-empty targets");
    let mut lanes: Vec<Lane<'_, '_, T>> = Vec::with_capacity(problems.len());
    let mut shapes = Vec::with_capacity(problems.len());
    for (problem, y0) in problems.iter().zip(y0s) {
        let n = problem.compartments.len();
        let shape = y0.first().map(FlatJet::flat_shape);
        let outcome = match shape {
            Some(shape) if y0.len() == n && y0.iter().all(|jet| jet.flat_shape() == shape) => None,
            _ => Some(FlatOutcome::OtherShape),
        };
        let shape = shape.or_else(|| shapes.first().copied());
        let shape = shape?;
        shapes.push(shape);
        let entries = T::shape_entries(&shape);
        let width = n * entries;
        let mut buffer = Vec::new();
        let mut y = vec![0.0; width];
        if outcome.is_none() {
            for (i, jet) in y0.iter().enumerate() {
                jet.write_entries(&mut y[i * entries..(i + 1) * entries], &mut buffer);
            }
        }
        lanes.push(Lane {
            eval: FlatEval::new(problem, shape, entries),
            y,
            y_new: vec![0.0; width],
            point: vec![0.0; width],
            stages: (0..stages_count).map(|_| vec![0.0; width]).collect(),
            weights: vec![0.0; stages_count],
            t: base_time,
            h: 0.0,
            next_target: 0,
            first_stage_held: true,
            accepted_steps: 0,
            rejected_attempts: 0,
            in_step: false,
            rejects_left: budget,
            rejected_here: false,
            landing: t_stop,
            proposed: 0.0,
            min_h: 0.0,
            results: Vec::with_capacity(targets.len()),
            outcome,
        });
    }
    let entries_of = |lane: &Lane<'_, '_, T>| lane.eval.entries;
    let emit = |lane: &Lane<'_, '_, T>, state: &[f64]| -> Vec<T> {
        let (shape, entries) = (lane.eval.shape, lane.eval.entries);
        (0..lane.eval.problem.compartments.len())
            .map(|i| T::from_flat(&shape, &state[i * entries..(i + 1) * entries]))
            .collect()
    };
    let values = |lane: &Lane<'_, '_, T>, state: &[f64]| -> Vec<f64> {
        let entries = entries_of(lane);
        (0..lane.eval.problem.compartments.len())
            .map(|i| state[i * entries])
            .collect()
    };
    let fail = |lane: &mut Lane<'_, '_, T>, error: MantraError| {
        lane.outcome = Some(FlatOutcome::Solved(Err(error)));
    };

    // The first stage at the start, in every lane.
    let asked: Vec<usize> = (0..lanes.len())
        .filter(|&k| lanes[k].outcome.is_none())
        .collect();
    evaluate_lanes(&mut lanes, &asked, LanePoint::Start);

    // The starting steps: each lane's probe point, the probes at one point, then each step.
    let mut probes: Vec<Option<(f64, Vec<f64>)>> = vec![None; lanes.len()];
    for (k, lane) in lanes.iter_mut().enumerate() {
        if lane.outcome.is_some() {
            continue;
        }
        let tested = values(lane, &lane.y);
        let f0 = values(lane, &lane.stages[0]);
        let mut asked_h = None;
        crate::rodas4::starting_step_of_order(
            &tested,
            &f0,
            |h| {
                asked_h = Some(h);
                f0.clone()
            },
            t_stop - base_time,
            rtol,
            atol,
            tableau.error_exponent,
        );
        if let Some(h) = asked_h {
            let y1: Vec<f64> = lane
                .y
                .iter()
                .zip(&lane.stages[0])
                .map(|(a, b)| a + b * h)
                .collect();
            probes[k] = Some((h, y1));
        }
    }
    let mut probe_outputs: Vec<Vec<f64>> =
        lanes.iter().map(|lane| vec![0.0; lane.y.len()]).collect();
    for (k, lane) in lanes.iter_mut().enumerate() {
        if let Some((h, y1)) = &probes[k] {
            if !lane.eval.eval(y1, lane.t + h, &mut probe_outputs[k]) {
                lane.outcome = Some(FlatOutcome::OtherShape);
            }
        }
    }
    for (k, lane) in lanes.iter_mut().enumerate() {
        if lane.outcome.is_some() {
            continue;
        }
        let tested = values(lane, &lane.y);
        let f0 = values(lane, &lane.stages[0]);
        let f1 = values(lane, &probe_outputs[k]);
        lane.h = crate::rodas4::starting_step_of_order(
            &tested,
            &f0,
            |_| f1.clone(),
            t_stop - base_time,
            rtol,
            atol,
            tableau.error_exponent,
        );
        // A pair with no continuous extension reports a target the solve starts on as it is.
        if tableau.beta.is_none() {
            while lane.next_target < targets.len() && targets[lane.next_target] <= lane.t {
                let state = emit(lane, &lane.y);
                lane.results.push(state);
                lane.next_target += 1;
            }
        }
        if lane.t >= t_stop {
            lane.outcome = Some(FlatOutcome::Solved(Ok(std::mem::take(&mut lane.results))));
        }
    }

    loop {
        let stepping: Vec<usize> = (0..lanes.len())
            .filter(|&k| lanes[k].outcome.is_none())
            .collect();
        if stepping.is_empty() {
            break;
        }
        LANE_ROUNDS.fetch_add(1, Relaxed);
        LANE_SLOTS.fetch_add(lanes.len() as u64, Relaxed);
        LANE_BUSY.fetch_add(stepping.len() as u64, Relaxed);
        // A new accepted-step iteration where a lane's last attempt was accepted.
        let mut first_stages = Vec::new();
        for &k in &stepping {
            let lane = &mut lanes[k];
            if lane.in_step {
                continue;
            }
            lane.accepted_steps += 1;
            if lane.accepted_steps as usize > budget {
                fail(
                    lane,
                    MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::StepBudgetExceeded,
                        message: format!(
                            "{} solve exceeded the {budget}-step budget without reaching the \
                             target time",
                            tableau.name
                        ),
                    },
                );
                continue;
            }
            if !lane.first_stage_held {
                first_stages.push(k);
            }
        }
        evaluate_lanes(&mut lanes, &first_stages, LanePoint::Start);
        let mut attempting = Vec::new();
        for &k in &stepping {
            let lane = &mut lanes[k];
            if lane.outcome.is_some() {
                continue;
            }
            if !lane.in_step {
                lane.first_stage_held = true;
                lane.min_h = (t_stop - lane.t) * MIN_RELATIVE_STEP;
                lane.rejects_left = budget;
                lane.rejected_here = false;
                lane.landing = if tableau.beta.is_some() {
                    t_stop
                } else {
                    targets[lane.next_target]
                };
                lane.proposed = lane.h;
                lane.h = lane.h.min(lane.landing - lane.t);
                lane.in_step = true;
            }
            if lane.h < lane.min_h {
                let (min_h, t) = (lane.min_h, lane.t);
                fail(
                    lane,
                    MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::MinimumStepSizeReached,
                        message: format!(
                            "{} step size underflowed below {min_h:e} at t={t} without an \
                             acceptable local error",
                            tableau.name
                        ),
                    },
                );
                continue;
            }
            attempting.push(k);
        }
        for stage in 1..stages_count {
            for &k in &attempting {
                let lane = &mut lanes[k];
                let (done, _) = lane.stages.split_at(stage);
                combine(&mut lane.point, &lane.y, done, &tableau.a[stage], lane.h);
            }
            evaluate_lanes(
                &mut lanes,
                &attempting,
                LanePoint::Stage(stage, tableau.c[stage]),
            );
        }
        for &k in &attempting {
            let lane = &mut lanes[k];
            if lane.outcome.is_some() {
                continue;
            }
            let n = lane.eval.problem.compartments.len();
            let entries = entries_of(lane);
            let h = lane.h;
            if tableau.first_same_as_last {
                std::mem::swap(&mut lane.y_new, &mut lane.point);
            } else {
                combine(&mut lane.y_new, &lane.y, &lane.stages, &tableau.b, h);
            }
            let tested: Vec<usize> = (0..n).collect();
            let norm = crate::step_trace::error_norm(error_norm(
                &lane.y,
                &lane.y_new,
                &lane.stages,
                &tableau.d,
                h,
                rtol,
                atol,
                &tested,
                entries,
            ));
            let factor = if !norm.is_finite() {
                SHRINK_LIMIT
            } else if norm == 0.0 {
                GROWTH_LIMIT
            } else {
                (SAFETY * math::powf(norm, -tableau.error_exponent))
                    .clamp(SHRINK_LIMIT, GROWTH_LIMIT)
            };
            // The drive's test, under which a NaN norm rejects.
            let accepted = norm <= 1.0;
            if !accepted {
                lane.rejected_attempts += 1;
                lane.rejected_here = true;
                if lane.rejects_left == 0 {
                    let t = lane.t;
                    fail(
                        lane,
                        MantraError::OdeSolverFailure {
                            kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                            message: format!(
                                "{} exceeded its per-solve rejected-step budget at t={t} (last \
                                 weighted error norm {norm:e})",
                                tableau.name
                            ),
                        },
                    );
                    continue;
                }
                lane.rejects_left -= 1;
                lane.h *= factor;
                continue;
            }
            let factor = if lane.rejected_here {
                factor.min(1.0)
            } else {
                factor
            };
            let next_h = if tableau.beta.is_none() && !lane.rejected_here && h < lane.proposed {
                (h * factor).max(lane.proposed)
            } else {
                h * factor
            };
            let step_h = h;
            let end = if step_h == lane.landing - lane.t {
                lane.landing
            } else {
                lane.t + step_h
            };
            let start = lane.t;
            if let Some(beta) = tableau.beta.as_ref() {
                while lane.next_target < targets.len() && targets[lane.next_target] <= end {
                    let target = targets[lane.next_target];
                    let state = if target == end {
                        emit(lane, &lane.y_new)
                    } else {
                        let theta = (target - start) / step_h;
                        for (weight, row) in lane.weights.iter_mut().zip(beta) {
                            let mut power = theta;
                            let mut sum = 0.0;
                            for coefficient in row {
                                sum += coefficient * power;
                                power *= theta;
                            }
                            *weight = sum;
                        }
                        combine(
                            &mut lane.point,
                            &lane.y,
                            &lane.stages,
                            &lane.weights,
                            step_h,
                        );
                        emit(lane, &lane.point)
                    };
                    lane.results.push(state);
                    lane.next_target += 1;
                }
            } else {
                while lane.next_target < targets.len() && targets[lane.next_target] <= end {
                    let state = emit(lane, &lane.y_new);
                    lane.results.push(state);
                    lane.next_target += 1;
                }
            }
            if tableau.first_same_as_last {
                lane.stages.swap(0, last);
            } else {
                lane.first_stage_held = false;
            }
            std::mem::swap(&mut lane.y, &mut lane.y_new);
            lane.t = end;
            lane.h = next_h;
            lane.in_step = false;
            if lane.t >= t_stop {
                lane.outcome = Some(FlatOutcome::Solved(Ok(std::mem::take(&mut lane.results))));
            } else if let Err(error) = watched.look(
                &mut paced_from[k],
                lane.accepted_steps,
                lane.t - base_time,
                t_stop - base_time,
            ) {
                fail(lane, error);
            }
        }
    }

    Some(
        lanes
            .into_iter()
            .map(|lane| {
                let outcome = lane.outcome.expect("every lane ends");
                if let FlatOutcome::Solved(result) = &outcome {
                    watched.end(result);
                    FLAT_SOLVES.fetch_add(1, Relaxed);
                    telemetry::record_segment_solve(
                        solve_order,
                        lane.eval.problem.compartments.len(),
                        targets.len(),
                        telemetry::SegmentSolveStatistics {
                            steps: lane.accepted_steps,
                            error_test_failures: lane.rejected_attempts,
                            newton_iterations: 0,
                            newton_failures: 0,
                            linear_solver_setups: 0,
                            linear_solver_setups_from_convergence_fail: 0,
                            linear_solver_setups_from_error_test_fail: 0,
                            rhs_evaluations: lane.eval.evaluations,
                            jacobian_evaluations: 0,
                            jacobian_products: 0,
                            back_solves: 0,
                            domain_rollbacks: 0,
                            failure: result.as_ref().err().map(crate::ode::failure_kind),
                        },
                        0,
                    );
                }
                outcome
            })
            .collect(),
    )
}

/// Where a lane round evaluates each lane: at its state into its first stage, or at its stage
/// point `(stage, c)` at `t + c h` into that stage.
#[derive(Clone, Copy)]
enum LanePoint {
    Start,
    Stage(usize, f64),
}

/// The right-hand sides a lane round needs, at one point: each lane of `asked` at `at`. On the
/// CPU each lane's own evaluation in turn; a lane whose derivative comes back in another layout
/// than its state's ends there.
fn evaluate_lanes<T: FlatJet>(lanes: &mut [Lane<'_, '_, T>], asked: &[usize], at: LanePoint) {
    for &k in asked {
        let lane = &mut lanes[k];
        if lane.outcome.is_some() {
            continue;
        }
        let answered = match at {
            LanePoint::Start => lane.eval.eval(&lane.y, lane.t, &mut lane.stages[0]),
            LanePoint::Stage(stage, c) => {
                lane.eval
                    .eval(&lane.point, lane.t + c * lane.h, &mut lane.stages[stage])
            }
        };
        if !answered {
            lane.outcome = Some(FlatOutcome::OtherShape);
        }
    }
}

/// Whether every derivative entry of `jet` is `+0` (written into `own`, a buffer).
fn positive_zero_derivatives<T: FlatJet>(jet: &T, own: &mut Vec<f64>) -> bool {
    let mut buffer = Vec::new();
    own.clear();
    own.resize(T::shape_entries(&jet.flat_shape()), 0.0);
    jet.write_entries(own, &mut buffer);
    own[1..].iter().all(|entry| entry.to_bits() == 0)
}

/// The weighted root-mean-square norm of the step's error estimate from the values alone: the
/// carrier drive's, each value the first entry of its compartment.
#[allow(clippy::too_many_arguments)]
fn error_norm(
    y: &[f64],
    y_new: &[f64],
    stages: &[Vec<f64>],
    d: &[f64],
    h: f64,
    rtol: f64,
    atol: &[f64],
    tested: &[usize],
    entries: usize,
) -> f64 {
    let n = tested.len();
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0;
    for &i in tested {
        let atol = &atol[i];
        let at = i * entries;
        let mut estimate = 0.0;
        for (stage, weight) in stages.iter().zip(d) {
            estimate += h * weight * stage[at];
        }
        let scale = atol + rtol * y[at].abs().max(y_new[at].abs());
        let e = estimate / scale;
        sum_sq += e * e;
    }
    (sum_sq / n as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rooted trees of `order` vertices, each a sorted list of its subtrees.
    fn trees(order: usize) -> Vec<Vec<Tree>> {
        let mut by_order: Vec<Vec<Tree>> = vec![Vec::new(), vec![Tree(Vec::new())]];
        for n in 2..=order {
            let mut found = std::collections::BTreeSet::new();
            fn forests(
                remaining: usize,
                bound: Option<&(usize, Tree)>,
                by_order: &[Vec<Tree>],
                acc: &mut Vec<(usize, Tree)>,
                out: &mut std::collections::BTreeSet<Vec<(usize, Tree)>>,
            ) {
                if remaining == 0 {
                    out.insert(acc.clone());
                    return;
                }
                for size in 1..=remaining {
                    for tree in &by_order[size] {
                        let key = (size, tree.clone());
                        if bound.is_some_and(|bound| key > *bound) {
                            continue;
                        }
                        acc.push(key.clone());
                        forests(remaining - size, Some(&key), by_order, acc, out);
                        acc.pop();
                    }
                }
            }
            forests(n - 1, None, &by_order, &mut Vec::new(), &mut found);
            by_order.push(
                found
                    .into_iter()
                    .map(|forest| Tree(forest.into_iter().map(|(_, tree)| tree).collect()))
                    .collect(),
            );
        }
        by_order
    }

    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct Tree(Vec<Tree>);

    impl Tree {
        fn size(&self) -> usize {
            1 + self.0.iter().map(Tree::size).sum::<usize>()
        }

        fn density(&self) -> f64 {
            self.0.iter().fold(self.size() as f64, |product, child| {
                product * child.density()
            })
        }

        /// Each stage's product over the subtrees of `sum_j a_ij phi_j(subtree)`.
        fn stage_weights(&self, a: &[Vec<f64>]) -> Vec<f64> {
            let stages = a.len();
            let mut weights = vec![1.0; stages];
            for child in &self.0 {
                let inner = child.stage_weights(a);
                for (i, weight) in weights.iter_mut().enumerate() {
                    *weight *= a[i].iter().zip(&inner).map(|(x, y)| x * y).sum::<f64>();
                }
            }
            weights
        }
    }

    /// The largest `|b' phi(t) - 1 / gamma(t)|` over the trees of every order to `order`, and the
    /// number of trees.
    fn worst_residual(a: &[Vec<f64>], b: &[f64], order: usize) -> (f64, usize) {
        let by_order = trees(order);
        let mut worst = 0.0_f64;
        let mut count = 0;
        for trees in &by_order[1..=order] {
            for tree in trees {
                let weight: f64 = tree
                    .stage_weights(a)
                    .iter()
                    .zip(b)
                    .map(|(x, y)| x * y)
                    .sum();
                worst = worst.max((weight - 1.0 / tree.density()).abs());
                count += 1;
            }
        }
        (worst, count)
    }

    #[test]
    fn the_vern7_weights_meet_their_order_conditions() {
        let tableau = &*VERN7;
        let a: Vec<Vec<f64>> = tableau
            .a
            .iter()
            .map(|row| {
                let mut full = row.clone();
                full.resize(tableau.stages, 0.0);
                full
            })
            .collect();
        for (row, c) in a.iter().zip(&tableau.c) {
            assert!((row.iter().sum::<f64>() - c).abs() < 1e-13);
        }
        let (worst, count) = worst_residual(&a, &tableau.b, 7);
        assert_eq!(count, 85);
        assert!(worst < 1e-13, "order 7: {worst:e}");
        let b_hat: Vec<f64> = tableau
            .b
            .iter()
            .zip(&tableau.d)
            .map(|(b, d)| b - d)
            .collect();
        let (worst, count) = worst_residual(&a, &b_hat, 6);
        assert_eq!(count, 37);
        assert!(worst < 1e-13, "embedded order 6: {worst:e}");
        // Neither is of a higher order: the conditions are the ones that hold, not ones any
        // weights would meet.
        let next = |weights: &[f64], order: usize| {
            trees(order)[order]
                .iter()
                .map(|tree| {
                    let weight: f64 = tree
                        .stage_weights(&a)
                        .iter()
                        .zip(weights)
                        .map(|(x, y)| x * y)
                        .sum();
                    (weight - 1.0 / tree.density()).abs()
                })
                .fold(0.0_f64, f64::max)
        };
        assert!(next(&tableau.b, 8) > 1e-6);
        assert!(next(&b_hat, 7) > 1e-6);
    }
}
