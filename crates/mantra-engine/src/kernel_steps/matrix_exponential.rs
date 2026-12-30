//! The `matrix_exponential` kernel over one subject per lane: `exp(A t)` by Padé [6/6] scaling
//! and squaring, and the step of a linear compartmental system with constant inflows, which
//! takes it of the augmented generator (issue #17).
//!
//! The scalar kernel runs this source over its derivative carrier and a lane pass runs it over a
//! lane carrier. Three things the algorithm decides from values are decided by each lane for
//! itself:
//!
//! - **How far the generator is scaled.** Each lane is scaled by its own power of two and
//!   squared that many times: the squarings run to the deepest lane's count, and a lane that is
//!   done keeps what it holds.
//! - **Which row pivots.** Each lane takes the row its own values pick, by a selected swap.
//! - **Which terms are left out.** A product is left out where its factor is an exact zero
//!   ([`JetAlgebra::is_exact_zero`]). A lane whose factor is not one computes the term, and a
//!   lane whose factor is one keeps what it held. It is not added a zero term: that would turn a
//!   `-0.0` into `+0.0`, and a zero times an infinity is not a zero.

// Matrix entries are indexed by row and column throughout.
#![allow(clippy::needless_range_loop)]

use mantra_model::lanes::{JetAlgebra, LaneMask, LaneScalar, MaskOf};
use mantra_types::{MantraError, Result};
use smallvec::SmallVec;

use super::{assign_where, is_observation_class, keep_where, stop_rate, Elapsed, LaneKernel};
use crate::prepared::RecordKind;

/// Padé [6/6] coefficients: `c_k = (12 - k)! 6! / (12! k! (6 - k)!)`.
pub(crate) const PADE: [f64; 7] = [
    1.0,
    0.5,
    5.0 / 44.0,
    1.0 / 66.0,
    1.0 / 792.0,
    1.0 / 15840.0,
    1.0 / 665280.0,
];

/// The norm up to which the Padé [6/6] approximant is used without scaling: Higham's `θ_6`, the
/// largest `θ` with `h̃(θ)/θ <= 2^-53` where `h̃` sums the absolute values of the series
/// coefficients of `log(exp(-x) r_6(x))` (Higham 2005, "The scaling and squaring method for the
/// matrix exponential revisited", Table 2.1: `5.4e-1`, to two figures; the digits here were
/// computed for MANTRA), so a scaled generator's exponential has a
/// backward error at unit roundoff. It was `1.87` before issue #284, a bound with a truncation
/// error near `1e-9` per scaled exponential.
pub(crate) const PADE_THETA: f64 = 0.541_466_095_120_896_7;

/// Below this a pivot of the Padé denominator is singular.
const SINGULAR_PIVOT: f64 = 1e-15;

type Matrix<T> = Vec<Vec<T>>;

/// The lanes in which a matrix exponential has no result, by what the scalar kernel reports.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Refused<M> {
    /// The generator's norm is infinite, so no power of two scales it into the approximant's
    /// range.
    pub unbounded: M,
    /// A pivot of the Padé denominator is singular.
    pub singular: M,
}

impl<M: LaneMask> Refused<M> {
    fn none() -> Self {
        Self {
            unbounded: M::splat(false),
            singular: M::splat(false),
        }
    }

    /// The lanes with no result.
    pub fn lanes(self) -> M {
        self.unbounded.or(self.singular)
    }

    /// Without the lanes of `excused`, which did not take the result.
    fn except(self, excused: M) -> Self {
        Self {
            unbounded: self.unbounded.and(excused.not()),
            singular: self.singular.and(excused.not()),
        }
    }
}

/// How many times a generator of 1-norm `norm` is halved to bring it into the approximant's
/// range, which is how many times its exponential is then squared: the least `m` with
/// `2^-m norm <= PADE_THETA`. `None` for an infinite norm, which no halving brings into range.
/// Every copy of the approximant asks here, so none of them halves without end (issue #269).
pub(crate) fn scaling_depth(norm: f64) -> Option<i32> {
    if norm == f64::INFINITY {
        return None;
    }
    let mut scaled_norm = norm;
    let mut m = 0;
    while scaled_norm > PADE_THETA {
        scaled_norm *= 0.5;
        m += 1;
    }
    Some(m)
}

/// The error of a generator [`scaling_depth`] has no answer for.
pub(crate) fn unbounded_generator() -> MantraError {
    MantraError::Numerical("matrix exponential of a generator whose norm is not finite".into())
}

impl Refused<bool> {
    /// The scalar kernel's error.
    pub fn into_result(self) -> Result<()> {
        if self.unbounded {
            return Err(unbounded_generator());
        }
        if self.singular {
            return Err(MantraError::Numerical(
                "singular matrix encountered in Padé linear solve".into(),
            ));
        }
        Ok(())
    }
}

/// The entries a matrix of the step holds inline: a 4 x 4 matrix, the augmented generator of a
/// three-compartment system.
const INLINE_ENTRIES: usize = 16;

/// A matrix of the step stored row by row in one buffer, its entries inline up to
/// [`INLINE_ENTRIES`], so a step over a carrier held on the stack allocates nothing for its
/// matrices. Every operation reads and writes the entries the nested rows did, in the same order.
#[derive(Debug, Clone)]
pub(crate) struct Dense<T> {
    columns: usize,
    entries: SmallVec<[T; INLINE_ENTRIES]>,
}

impl<T: JetAlgebra> Dense<T> {
    fn zeros(rows: usize, columns: usize, dimension: usize) -> Self {
        Self {
            columns,
            entries: smallvec::smallvec![T::constant(0.0, dimension); rows * columns],
        }
    }

    /// No matrix: what a step with no result returns.
    fn empty() -> Self {
        Self {
            columns: 0,
            entries: SmallVec::new(),
        }
    }

    fn from_rows(rows: &[Vec<T>]) -> Self {
        Self {
            columns: rows.first().map_or(0, Vec::len),
            entries: rows.iter().flatten().cloned().collect(),
        }
    }

    fn into_rows(self) -> Matrix<T> {
        if self.columns == 0 {
            return Vec::new();
        }
        self.entries
            .chunks(self.columns)
            .map(<[T]>::to_vec)
            .collect()
    }

    fn rows(&self) -> usize {
        self.entries.len().checked_div(self.columns).unwrap_or(0)
    }

    fn at(&self, row: usize, column: usize) -> &T {
        &self.entries[row * self.columns + column]
    }

    fn at_mut(&mut self, row: usize, column: usize) -> &mut T {
        &mut self.entries[row * self.columns + column]
    }

    /// Each entry mapped by `map`, in place of the matrix.
    fn map(&self, map: impl FnMut(&T) -> T) -> Self {
        Self {
            columns: self.columns,
            entries: self.entries.iter().map(map).collect(),
        }
    }
}

/// `a * b`, each entry summed in column order of `a`, without the terms an exactly zero entry of
/// `a` multiplies.
fn multiply<T: JetAlgebra>(a: &Dense<T>, b: &Dense<T>, dimension: usize) -> Dense<T> {
    let columns = b.columns;
    let mut c = Dense::<T>::zeros(a.rows(), columns, dimension);
    for i in 0..a.rows() {
        for k in 0..a.columns.min(b.rows()) {
            let factor = a.at(i, k);
            let left_out = factor.is_exact_zero();
            if left_out.all() {
                continue;
            }
            for j in 0..columns {
                let with_term = c.at(i, j).add(&factor.multiply(b.at(k, j)));
                keep_where(left_out, c.at_mut(i, j), with_term);
            }
        }
    }
    c
}

/// Each entry of `when_set` in the lanes of `mask` and of `otherwise` in the others.
fn select_matrix<T: JetAlgebra>(
    mask: MaskOf<T>,
    when_set: Dense<T>,
    otherwise: &Dense<T>,
) -> Dense<T> {
    if mask.all() {
        return when_set;
    }
    Dense {
        columns: when_set.columns,
        entries: when_set
            .entries
            .iter()
            .zip(&otherwise.entries)
            .map(|(set, unset)| T::select(mask, set, unset))
            .collect(),
    }
}

/// Rows `upper` and `lower` of `matrix` exchanged in the lanes of `swapped`.
fn swap_rows<T: JetAlgebra>(matrix: &mut Dense<T>, upper: usize, lower: usize, swapped: MaskOf<T>) {
    let columns = matrix.columns;
    if swapped.all() {
        for column in 0..columns {
            matrix
                .entries
                .swap(upper * columns + column, lower * columns + column);
        }
        return;
    }
    for column in 0..columns {
        let raised = T::select(swapped, matrix.at(lower, column), matrix.at(upper, column));
        let lowered = T::select(swapped, matrix.at(upper, column), matrix.at(lower, column));
        *matrix.at_mut(upper, column) = raised;
        *matrix.at_mut(lower, column) = lowered;
    }
}

/// `q^-1 p` by Gauss-Jordan elimination with partial pivoting on `[q | p]`, and the lanes in
/// which a pivot is singular. Each lane pivots on the row its own values pick.
fn solve<T: JetAlgebra>(mut q: Dense<T>, mut p: Dense<T>) -> (Dense<T>, MaskOf<T>) {
    let n = q.rows();
    let lanes = T::Scalar::LANES;
    let mut singular = MaskOf::<T>::splat(false);
    for k in 0..n {
        // Each comparison is a mask's, read a lane at a time: a recording guards it (issue
        // #480), and a lane's own numbers decide as they did when they were read themselves.
        let mut largest = q.at(k, k).value().abs();
        let mut pivot_row: SmallVec<[usize; 8]> = smallvec::smallvec![k; lanes];
        for r in (k + 1)..n {
            let size = q.at(r, k).value().abs();
            let larger = largest.less_than(size);
            for (lane, row) in pivot_row.iter_mut().enumerate() {
                if larger.lane(lane) {
                    *row = r;
                }
            }
            largest = T::Scalar::select(larger, size, largest);
        }
        singular = singular.or(largest.less_than(T::Scalar::splat(SINGULAR_PIVOT)));
        if singular.all() {
            // What the scalar kernel returns its error at.
            return (p, singular);
        }
        for r in (k + 1)..n {
            let swapped = lanes_where::<T>(|lane| pivot_row[lane] == r);
            if swapped.any() {
                swap_rows(&mut q, k, r, swapped);
                swap_rows(&mut p, k, r, swapped);
            }
        }

        let pivot = q.at(k, k).clone();
        for j in 0..n {
            *q.at_mut(k, j) = q.at(k, j).divide(&pivot);
            *p.at_mut(k, j) = p.at(k, j).divide(&pivot);
        }

        for i in 0..n {
            if i == k {
                continue;
            }
            let factor = q.at(i, k).clone();
            // A zero value can still carry a derivative, so the row is left as it is only under
            // a factor that is exactly zero (issue #66).
            let left_out = factor.is_exact_zero();
            if left_out.all() {
                continue;
            }
            for j in 0..n {
                let reduced = q.at(i, j).subtract(&factor.multiply(q.at(k, j)));
                keep_where(left_out, q.at_mut(i, j), reduced);
                let reduced = p.at(i, j).subtract(&factor.multiply(p.at(k, j)));
                keep_where(left_out, p.at_mut(i, j), reduced);
            }
        }
    }
    (p, singular)
}

/// The solution of `q x = b` by [`solve`]'s elimination, or `None` where a pivot is singular
/// (issue #495: a periodic state's `(I - Phi) x = b`).
pub(crate) fn solve_system<T: JetAlgebra>(q: &[Vec<T>], b: &[T]) -> Option<Vec<T>> {
    let n = b.len();
    if n == 0 {
        return Some(Vec::new());
    }
    // `solve` eliminates a square right-hand side; the columns past the first are exact zeros.
    let zero = T::constant(0.0, b[0].dimension());
    let right: Vec<Vec<T>> = b
        .iter()
        .map(|value| {
            let mut row = vec![zero.clone(); n];
            row[0] = value.clone();
            row
        })
        .collect();
    let (x, singular) = solve(Dense::from_rows(q), Dense::from_rows(&right));
    (!singular.any()).then(|| {
        x.into_rows()
            .into_iter()
            .map(|mut row| row.swap_remove(0))
            .collect()
    })
}

/// `exp(a t)` for a square matrix `a`, each lane at its own `t`, by Higham-style Padé [6/6]
/// scaling and squaring with a Gauss-Jordan solve; and the lanes that have no result. Every
/// operation is the carrier's, so the derivatives of any order the carrier holds are exact.
///
/// What a refused lane holds is not a result, and where every lane is refused nothing is
/// returned.
pub(crate) fn expm<T: JetAlgebra>(a: &[Vec<T>], t: T::Scalar) -> (Matrix<T>, Refused<MaskOf<T>>) {
    let (exponential, refused) = expm_dense(&Dense::from_rows(a), t);
    (exponential.into_rows(), refused)
}

/// The 1-norm of the value part of `a t` (its largest absolute column sum) and each lane's
/// scaling power `m`, the least with `2^-m * norm <= PADE_THETA` (0 for an infinite norm, which
/// [`expm_dense`] refuses).
fn scaling<T: JetAlgebra>(a: &Dense<T>, t: T::Scalar) -> (T::Scalar, SmallVec<[i32; 8]>) {
    let n = a.rows();
    let mut norm = T::Scalar::splat(0.0);
    for j in 0..n {
        let mut column_sum = T::Scalar::splat(0.0);
        for i in 0..n {
            column_sum += a.at(i, j).value().abs() * t.abs();
        }
        norm = T::Scalar::select(norm.less_than(column_sum), column_sum, norm);
    }
    // [`scaling_depth`] of each lane, by comparisons a recording guards (issue #480): a lane is
    // halved while it is over the range, and an infinite norm never is.
    let mut depth: SmallVec<[i32; 8]> = smallvec::smallvec![0; T::Scalar::LANES];
    let bounded = norm.equals(T::Scalar::splat(f64::INFINITY)).not();
    let mut scaled = norm;
    // More halvings than bring the largest finite number into range.
    for _ in 0..MOST_HALVINGS {
        let over = T::Scalar::splat(PADE_THETA).less_than(scaled).and(bounded);
        if !over.any() {
            break;
        }
        for (lane, depth) in depth.iter_mut().enumerate() {
            if over.lane(lane) {
                *depth += 1;
            }
        }
        scaled = T::Scalar::select(over, scaled * T::Scalar::splat(0.5), scaled);
    }
    (norm, depth)
}

/// More halvings than [`scaling_depth`] gives any finite norm.
const MOST_HALVINGS: usize = 1100;

/// The mask `set` gives a lane at a time: one built on the host only where the lanes differ, so
/// a single lane's is a constant a recording takes.
fn lanes_where<T: JetAlgebra>(set: impl Fn(usize) -> bool) -> MaskOf<T> {
    let first = set(0);
    if (1..T::Scalar::LANES).all(|lane| set(lane) == first) {
        MaskOf::<T>::splat(first)
    } else {
        MaskOf::<T>::from_lanes(set)
    }
}

/// [`expm`] of a [`Dense`] matrix.
fn expm_dense<T: JetAlgebra>(a: &Dense<T>, t: T::Scalar) -> (Dense<T>, Refused<MaskOf<T>>) {
    let mut refused = Refused::<MaskOf<T>>::none();
    let n = a.rows();
    if n == 0 {
        return (Dense::empty(), refused);
    }
    let dimension = a.at(0, 0).dimension();
    let (norm, depth) = scaling(a, t);
    // No power of two halves an infinite norm into range.
    refused.unbounded = norm.equals(T::Scalar::splat(f64::INFINITY));
    if refused.unbounded.all() {
        return (Dense::empty(), refused);
    }
    let halved = if depth.iter().all(|lane| *lane == depth[0]) {
        T::Scalar::splat(0.5_f64.powi(depth[0]))
    } else {
        T::Scalar::from_lanes(|lane| 0.5_f64.powi(depth[lane]))
    };
    let scale = halved * t;
    let x = a.map(|entry| entry.scale_by(scale));

    let mut id = Dense::zeros(n, n, dimension);
    for i in 0..n {
        *id.at_mut(i, i) = T::constant(1.0, dimension);
    }
    let x2 = multiply(&x, &x, dimension);
    let x4 = multiply(&x2, &x2, dimension);
    let x6 = multiply(&x4, &x2, dimension);

    // Odd terms: U = X (c1 I + c3 X^2 + c5 X^4).
    let mut w = Dense::zeros(n, n, dimension);
    // Even terms: V = c0 I + c2 X^2 + c4 X^4 + c6 X^6.
    let mut v = Dense::zeros(n, n, dimension);
    for i in 0..n {
        for j in 0..n {
            *w.at_mut(i, j) = id
                .at(i, j)
                .scale(PADE[1])
                .add(&x2.at(i, j).scale(PADE[3]))
                .add(&x4.at(i, j).scale(PADE[5]));
            *v.at_mut(i, j) = id
                .at(i, j)
                .scale(PADE[0])
                .add(&x2.at(i, j).scale(PADE[2]))
                .add(&x4.at(i, j).scale(PADE[4]))
                .add(&x6.at(i, j).scale(PADE[6]));
        }
    }
    let u = multiply(&x, &w, dimension);

    let mut p = Dense::zeros(n, n, dimension);
    let mut q = Dense::zeros(n, n, dimension);
    for i in 0..n {
        for j in 0..n {
            *p.at_mut(i, j) = v.at(i, j).add(u.at(i, j));
            *q.at_mut(i, j) = v.at(i, j).subtract(u.at(i, j));
        }
    }

    // R = Q^-1 P.
    let (mut r, singular) = solve(q, p);
    refused.singular = singular;
    if refused.lanes().all() {
        return (Dense::empty(), refused);
    }

    // Squaring: R <- R^(2^m), each lane to its own m.
    let deepest = depth.iter().copied().max().unwrap_or(0);
    for done in 0..deepest {
        let squaring = lanes_where::<T>(|lane| done < depth[lane]);
        r = select_matrix(squaring, multiply(&r, &r, dimension), &r);
    }
    (r, refused)
}

/// `exp(generator * elapsed)`: a data interval is the approximant's own time, and a
/// parameter-dependent one scales the generator itself so its derivatives enter every entry.
pub(crate) fn expm_over<T: JetAlgebra>(
    generator: &[Vec<T>],
    elapsed: &Elapsed<T>,
) -> (Matrix<T>, Refused<MaskOf<T>>) {
    let (exponential, refused) = expm_over_dense(&Dense::from_rows(generator), elapsed);
    (exponential.into_rows(), refused)
}

/// [`expm_over`] of a [`Dense`] generator.
fn expm_over_dense<T: JetAlgebra>(
    generator: &Dense<T>,
    elapsed: &Elapsed<T>,
) -> (Dense<T>, Refused<MaskOf<T>>) {
    match elapsed {
        Elapsed::Fixed(interval) => expm_dense(generator, *interval),
        Elapsed::Dual(_) => {
            let scaled = generator.map(|entry| elapsed.times(entry));
            expm_dense(&scaled, T::Scalar::splat(1.0))
        }
    }
}

/// Advances the amounts of a linear compartmental system over each lane's interval:
/// `x' = K x + u` with the rate matrix `rates` (`K[to][from]`) and the constant inflows
/// `inflows`, by the exponential of the augmented generator `[[K, u], [0, 0]]`, which integrates
/// the inflow exactly whether or not `K` is singular. A lane whose interval is an exactly-known
/// zero keeps its bits. Returns the lanes that have no result; where every lane that moves has
/// none, the amounts are left as they were.
pub(crate) fn advance<T: JetAlgebra>(
    rates: &[Vec<T>],
    inflows: &[T],
    amounts: &mut [T],
    elapsed: &Elapsed<T>,
) -> Refused<MaskOf<T>> {
    advance_through(rates, inflows, amounts, elapsed, None)
}

/// The exponentials one generator and one inflow took over the data intervals crossed under
/// them, by each interval's bits. [`expm`] is a function of its operands alone, so an interval
/// crossed again under the same generator and inflow takes the exponential it took, the bits a
/// second computation gives; a sampling grid repeats its intervals. Whoever holds a memo clears
/// it whenever the generator or the inflow changes. Only an exponential with no refused lane is
/// kept, and a parameter-dependent interval is never kept.
///
/// An interval `2^k` times a kept one whose scaling power is `k` more takes the kept exponential
/// squared `k` times: [`expm_dense`] scales both to the same matrix (a power of two times an
/// interval is exact), so its approximant is the same, and its squarings of it are the kept
/// one's and `k` more, the same operations in the same order. A sampling grid that doubles its
/// intervals takes one product per interval.
pub(crate) struct ExponentialMemo<T> {
    entries: Vec<MemoEntry<T>>,
    /// How many exponentials were derived by squaring.
    #[cfg(test)]
    derivations: usize,
}

struct MemoEntry<T> {
    /// Each lane's interval, by its bits.
    interval: SmallVec<[u64; 8]>,
    /// Each lane's scaling power.
    depth: SmallVec<[i32; 8]>,
    exponential: Dense<T>,
}

/// The intervals a memo keeps; past them a new one is computed and not kept.
const MEMO_CAPACITY: usize = 32;

/// The most squarings an exponential is derived through from a kept one.
const MEMO_DOUBLINGS: i32 = 8;

impl<T: JetAlgebra> ExponentialMemo<T> {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
            #[cfg(test)]
            derivations: 0,
        }
    }

    /// Forgets every exponential: the generator or the inflow changed.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn position(&self, interval: T::Scalar) -> Option<usize> {
        self.entries.iter().position(|entry| {
            entry
                .interval
                .iter()
                .enumerate()
                .all(|(lane, bits)| interval.lane(lane).to_bits() == *bits)
        })
    }

    /// The exponential of `generator` over `interval` as a kept one squared, where an interval
    /// `2^k` times `interval / 2^k` is kept with a scaling power `k` less in every lane; the
    /// fewest squarings that reach it. `depth` is the interval's own scaling power.
    fn derived(
        &self,
        interval: T::Scalar,
        norm: T::Scalar,
        depth: &[i32],
        dimension: usize,
    ) -> Option<Dense<T>> {
        let lanes = T::Scalar::LANES;
        if (0..lanes).any(|lane| !norm.lane(lane).is_finite()) {
            return None;
        }
        for k in 1..=MEMO_DOUBLINGS.min(depth.iter().copied().min().unwrap_or(0)) {
            let factor = 2.0_f64.powi(k);
            let held = self.entries.iter().find(|entry| {
                (0..lanes).all(|lane| {
                    (f64::from_bits(entry.interval[lane]) * factor).to_bits()
                        == interval.lane(lane).to_bits()
                        && entry.depth[lane] + k == depth[lane]
                })
            });
            if let Some(held) = held {
                let mut exponential = multiply(&held.exponential, &held.exponential, dimension);
                for _ in 1..k {
                    exponential = multiply(&exponential, &exponential, dimension);
                }
                return Some(exponential);
            }
        }
        None
    }
}

/// [`advance`] through `memo`, which holds the exponentials taken under `rates` and `inflows`.
pub(crate) fn advance_remembering<T: JetAlgebra>(
    rates: &[Vec<T>],
    inflows: &[T],
    amounts: &mut [T],
    elapsed: &Elapsed<T>,
    memo: &mut ExponentialMemo<T>,
) -> Refused<MaskOf<T>> {
    advance_through(rates, inflows, amounts, elapsed, Some(memo))
}

fn advance_through<T: JetAlgebra>(
    rates: &[Vec<T>],
    inflows: &[T],
    amounts: &mut [T],
    elapsed: &Elapsed<T>,
    memo: Option<&mut ExponentialMemo<T>>,
) -> Refused<MaskOf<T>> {
    let still = elapsed.is_exactly_zero();
    let n = amounts.len();
    if still.all() || n == 0 {
        return Refused::none();
    }
    let dimension = amounts[0].dimension();
    let interval = match elapsed {
        Elapsed::Fixed(interval) => Some(*interval),
        Elapsed::Dual(_) => None,
    };
    let held = match (memo, interval) {
        (Some(memo), Some(interval)) => Some((memo, interval)),
        _ => None,
    };
    let computed;
    let (exponential, refused) = match held {
        Some((memo, interval)) => match memo.position(interval) {
            Some(index) => (&memo.entries[index].exponential, Refused::none()),
            None => {
                let generator = augmented(rates, inflows, n, dimension);
                let (norm, depth) = scaling(&generator, interval);
                let (exponential, refused) = match memo.derived(interval, norm, &depth, dimension) {
                    Some(exponential) => {
                        #[cfg(test)]
                        {
                            memo.derivations += 1;
                        }
                        (exponential, Refused::none())
                    }
                    None => expm_over_dense(&generator, elapsed),
                };
                let refused = refused.except(still);
                if refused.lanes().any() || memo.entries.len() >= MEMO_CAPACITY {
                    computed = exponential;
                    (&computed, refused)
                } else {
                    memo.entries.push(MemoEntry {
                        interval: (0..T::Scalar::LANES)
                            .map(|lane| interval.lane(lane).to_bits())
                            .collect(),
                        depth,
                        exponential,
                    });
                    (&memo.entries[memo.entries.len() - 1].exponential, refused)
                }
            }
        },
        None => {
            let (exponential, refused) = exponential_of(rates, inflows, elapsed, n, dimension);
            computed = exponential;
            (&computed, refused.except(still))
        }
    };
    if refused.lanes().or(still).all() {
        return refused;
    }
    let advanced: Vec<T> = (0..n)
        .map(|i| {
            let mut sum = T::constant(0.0, dimension);
            for j in 0..n {
                sum = sum.add(&exponential.at(i, j).multiply(&amounts[j]));
            }
            // The inflow's integral: the last column times the augmented state's one.
            sum.add(exponential.at(i, n))
        })
        .collect();
    for (amount, advanced) in amounts.iter_mut().zip(advanced) {
        keep_where(still, amount, advanced);
    }
    refused
}

/// The exponential of the augmented generator `[[rates, inflows], [0, 0]]` over `elapsed`.
fn exponential_of<T: JetAlgebra>(
    rates: &[Vec<T>],
    inflows: &[T],
    elapsed: &Elapsed<T>,
    n: usize,
    dimension: usize,
) -> (Dense<T>, Refused<MaskOf<T>>) {
    expm_over_dense(&augmented(rates, inflows, n, dimension), elapsed)
}

/// The augmented generator `[[rates, inflows], [0, 0]]`.
fn augmented<T: JetAlgebra>(
    rates: &[Vec<T>],
    inflows: &[T],
    n: usize,
    dimension: usize,
) -> Dense<T> {
    let mut generator = Dense::zeros(n + 1, n + 1, dimension);
    for i in 0..n {
        for j in 0..n {
            *generator.at_mut(i, j) = rates[i][j].clone();
        }
        *generator.at_mut(i, n) = inflows[i].clone();
    }
    generator
}

/// The `matrix_exponential` kernel's state over one subject per lane.
#[derive(Debug, Clone)]
pub(crate) struct MatrixExponentialLanes<T: JetAlgebra> {
    /// The rate matrix `K`, indexed `[to][from]`.
    pub rates: Vec<Vec<T>>,
    pub amounts: Vec<T>,
    /// The constant inflow each compartment is receiving.
    pub inflows: Vec<T>,
    /// The compartment an intravenous dose enters, and the one an extravascular dose does.
    pub intravenous: usize,
    pub extravascular: usize,
    /// For each lane, the compartment a record reads by the endpoint it names
    /// (`StreamColumns::endpoint`); `None` for an endpoint the lane's plan does not resolve.
    pub read: Vec<Vec<Option<usize>>>,
}

/// Whether a `matrix_exponential` lane pass can execute a record of this kind. Anything else (a
/// reset, a dose resolved at execution, an analysis probe) keeps its subject on the scalar loop.
pub(crate) fn lane_executable(kind: RecordKind) -> bool {
    is_observation_class(kind) || super::DOSE_KINDS.contains(&kind)
}

impl<T: JetAlgebra> crate::lane_seats::LaneSeed<T> for MatrixExponentialLanes<T> {
    type Over<U: JetAlgebra> = MatrixExponentialLanes<U>;

    fn carriers(&self) -> Vec<&T> {
        self.rates
            .iter()
            .flatten()
            .chain(&self.amounts)
            .chain(&self.inflows)
            .collect()
    }

    /// The read tables are the seed's own: a lane group sets each lane's after gathering.
    fn with_carriers<U: JetAlgebra>(&self, carriers: Vec<U>) -> MatrixExponentialLanes<U> {
        let mut take = crate::lane_seats::taking(carriers);
        MatrixExponentialLanes {
            rates: self
                .rates
                .iter()
                .map(|row| row.iter().map(|_| take()).collect())
                .collect(),
            amounts: self.amounts.iter().map(|_| take()).collect(),
            inflows: self.inflows.iter().map(|_| take()).collect(),
            intravenous: self.intravenous,
            extravascular: self.extravascular,
            read: self.read.clone(),
        }
    }
}

impl<T: JetAlgebra> LaneKernel<T> for MatrixExponentialLanes<T> {
    fn executes(&self, kind: RecordKind) -> bool {
        lane_executable(kind)
    }

    fn advance(&mut self, elapsed: &Elapsed<T>) -> MaskOf<T> {
        advance(&self.rates, &self.inflows, &mut self.amounts, elapsed).lanes()
    }

    fn dose(&mut self, kind: RecordKind, lanes: MaskOf<T>, number: T::Scalar) -> MaskOf<T> {
        let target = match kind {
            RecordKind::BolusDose | RecordKind::InfusionStart | RecordKind::InfusionStop => {
                self.intravenous
            }
            RecordKind::ExtravascularDose
            | RecordKind::ExtravascularInfusionStart
            | RecordKind::ExtravascularInfusionStop => self.extravascular,
            _ => return lanes,
        };
        match kind {
            RecordKind::BolusDose | RecordKind::ExtravascularDose => {
                let amount = &mut self.amounts[target];
                let dosed = amount.add(&T::from_value(number, amount.dimension()));
                assign_where(lanes, amount, dosed);
            }
            RecordKind::InfusionStart | RecordKind::ExtravascularInfusionStart => {
                let inflow = &mut self.inflows[target];
                let started = inflow.add(&T::from_value(number, inflow.dimension()));
                assign_where(lanes, inflow, started);
            }
            // The scalar loop floors what is left at zero and reports nothing where more is
            // stopped than is running.
            _ => {
                stop_rate(lanes, &mut self.inflows[target], number);
            }
        }
        MaskOf::<T>::splat(false)
    }

    fn read_out(&self, endpoint: &[u32]) -> T {
        let compartment = |lane: usize| {
            self.read[lane]
                .get(endpoint[lane] as usize)
                .copied()
                .flatten()
                .unwrap_or(0)
        };
        let reads: Vec<usize> = (0..T::Scalar::LANES).map(compartment).collect();
        let mut out = self.amounts[reads[0]].clone();
        for (lane, &read) in reads.iter().enumerate().skip(1) {
            // Once for each compartment some lane reads and the first lane does not.
            if read != reads[0] && !reads[..lane].contains(&read) {
                let reading = MaskOf::<T>::from_lanes(|lane| reads[lane] == read);
                out = T::select(reading, &self.amounts[read], &out);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    //! The matrix exponential and the kernel's step in lanes: the one source gives the bits of
    //! the algorithm it replaced, each lane of it is its subject's scalar evaluation where the
    //! lanes scale, pivot and leave terms out differently, and lanes do not touch each other,
    //! down to the sign of a zero.
    use super::super::lane_pass;
    use super::super::two_lanes::{negative_zero, pair, record, TwoLanes};
    use super::*;
    use crate::prepared::PreparedPopulation;
    use mantra_data::{compile_events, DoseAdministration, EventKind};
    use mantra_model::lanes::F64x;
    use mantra_model::{FirstOrderFixed, SecondOrderFixed, SemanticId};

    /// The algorithm as the scalar kernel ran it before this module, statement for statement,
    /// over `DualNumber`: what the shared source is held to.
    #[allow(clippy::needless_range_loop)]
    mod before {
        use super::super::{Elapsed, PADE, PADE_THETA};
        use mantra_model::DualNumber;

        fn is_exact_zero<T: DualNumber>(value: &T) -> bool {
            value.value() == 0.0 && value.gradient_vector().iter().all(|g| *g == 0.0)
        }

        fn matmul<T: DualNumber>(a: &[Vec<T>], b: &[Vec<T>], dim: usize) -> Vec<Vec<T>> {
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

        /// `None` where the kernel returned its singular-matrix error.
        pub(super) fn solve<T: DualNumber>(
            mut q: Vec<Vec<T>>,
            mut p: Vec<Vec<T>>,
        ) -> Option<Vec<Vec<T>>> {
            let n = q.len();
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
                    return None;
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
            Some(p)
        }

        pub(super) fn expm<T: DualNumber>(a: &[Vec<T>], t: f64) -> Option<Vec<Vec<T>>> {
            let n = a.len();
            let dim = a[0][0].dimension();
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
            let mut id = vec![vec![T::constant(0.0, dim); n]; n];
            for i in 0..n {
                id[i][i] = T::constant(1.0, dim);
            }
            let x2 = matmul(&x, &x, dim);
            let x4 = matmul(&x2, &x2, dim);
            let x6 = matmul(&x4, &x2, dim);
            let mut w = vec![vec![T::constant(0.0, dim); n]; n];
            for i in 0..n {
                for j in 0..n {
                    w[i][j] = id[i][j]
                        .scale(PADE[1])
                        .add(&x2[i][j].scale(PADE[3]))
                        .add(&x4[i][j].scale(PADE[5]));
                }
            }
            let u = matmul(&x, &w, dim);
            let mut v = vec![vec![T::constant(0.0, dim); n]; n];
            for i in 0..n {
                for j in 0..n {
                    v[i][j] = id[i][j]
                        .scale(PADE[0])
                        .add(&x2[i][j].scale(PADE[2]))
                        .add(&x4[i][j].scale(PADE[4]))
                        .add(&x6[i][j].scale(PADE[6]));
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
            let mut r = solve(q, p)?;
            for _ in 0..m {
                r = matmul(&r, &r, dim);
            }
            Some(r)
        }

        /// The kernel loop's own step. `None` where it returned an error.
        pub(super) fn advance<T: DualNumber>(
            k_mat: &[Vec<T>],
            infusion_rates: &[T],
            amounts: &mut Vec<T>,
            elapsed: &Elapsed<T>,
        ) -> Option<()> {
            let n = amounts.len();
            let dim = amounts[0].dimension();
            if !elapsed.is_exactly_zero() {
                let mut aug = vec![vec![T::constant(0.0, dim); n + 1]; n + 1];
                for i in 0..n {
                    for j in 0..n {
                        aug[i][j] = k_mat[i][j].clone();
                    }
                    aug[i][n] = infusion_rates[i].clone();
                }
                let exp_aug = match elapsed {
                    Elapsed::Fixed(dt) => expm(&aug, *dt)?,
                    Elapsed::Dual(_) => {
                        let scaled: Vec<Vec<T>> = aug
                            .iter()
                            .map(|row| row.iter().map(|entry| elapsed.times(entry)).collect())
                            .collect();
                        expm(&scaled, 1.0)?
                    }
                };
                let mut next_amounts = vec![T::constant(0.0, dim); n];
                for i in 0..n {
                    let mut sum = T::constant(0.0, dim);
                    for j in 0..n {
                        let term = exp_aug[i][j].multiply(&amounts[j]);
                        sum = sum.add(&term);
                    }
                    sum = sum.add(&exp_aug[i][n]);
                    next_amounts[i] = sum;
                }
                *amounts = next_amounts;
            }
            Some(())
        }
    }

    /// A matrix from `(value, derivative)` pairs.
    /// The solve over nested rows, as these tests write their matrices.
    fn solve<T: JetAlgebra>(q: Matrix<T>, p: Matrix<T>) -> (Matrix<T>, MaskOf<T>) {
        let (r, singular) = super::solve(Dense::from_rows(&q), Dense::from_rows(&p));
        (r.into_rows(), singular)
    }

    fn matrix<C: TwoLanes>(entries: &[&[(f64, f64)]]) -> Matrix<C::One> {
        entries
            .iter()
            .map(|row| row.iter().map(|&(v, d)| C::filled(v, d)).collect())
            .collect()
    }

    /// Every entry of every carrier, with every NaN one value: a NaN's sign and payload are not
    /// a property of the computation.
    fn bits<C: TwoLanes>(matrix: &[Vec<C::One>]) -> Vec<Vec<u64>> {
        matrix
            .iter()
            .flatten()
            .map(|entry| {
                C::bits(entry)
                    .into_iter()
                    .map(|bits| {
                        if f64::from_bits(bits).is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            bits
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn lane_of<C: TwoLanes>(matrix: &[Vec<C>], lane: usize) -> Matrix<C::One> {
        matrix
            .iter()
            .map(|row| row.iter().map(|entry| entry.lane(lane)).collect())
            .collect()
    }

    fn paired<C: TwoLanes>(a: &[Vec<C::One>], b: &[Vec<C::One>]) -> Matrix<C> {
        a.iter()
            .zip(b)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| pair::<C>(a.clone(), b.clone()))
                    .collect()
            })
            .collect()
    }

    /// A zero the algorithm leaves the terms of out, and a zero value that carries a derivative,
    /// which it does not.
    const Z: (f64, f64) = (0.0, 0.0);
    const CARRIES: (f64, f64) = (0.0, 0.3);

    type Generator = &'static [&'static [(f64, f64)]];

    /// Generators with their intervals and how often each is scaled. They differ in everything
    /// the algorithm decides from values: the scaling depth, and which products are left out.
    /// The intervals were `0.29` of what they were before issue #284 moved `PADE_THETA` from
    /// `1.87` to `0.5415`, which keeps each generator at the depth its name states.
    const GENERATORS: [(&str, Generator, f64, i32); 8] = [
        (
            // A zero times a NaN is a NaN: the products the zeros of the first column are left
            // out of are not zeros, so a version that computed them returns other entries.
            "exact zeros beside an entry that is not a number, unscaled",
            &[
                &[(-0.5, 0.1), (0.25, 0.1), (f64::NAN, 0.0)],
                &[Z, (-0.25, 0.05), (0.125, 0.0)],
                &[Z, (0.125, 0.1), (-0.25, 0.1)],
            ],
            0.29,
            0,
        ),
        (
            "a compartmental system with structural zeros, scaled once",
            &[
                &[(-0.9, 0.1), (0.2, -0.05), Z],
                &[(0.5, 0.02), (-0.2, 0.03), Z],
                &[(0.4, -0.01), Z, Z],
            ],
            0.3625,
            1,
        ),
        (
            "the same over a long interval, scaled six times",
            &[
                &[(-0.9, 0.1), (0.2, -0.05), Z],
                &[(0.5, 0.02), (-0.2, 0.03), Z],
                &[(0.4, -0.01), Z, Z],
            ],
            17.4,
            6,
        ),
        (
            "a dense generator, scaled twice",
            &[
                &[(-1.4, 0.2), (0.7, 0.1), (0.3, -0.2)],
                &[(0.6, -0.1), (-1.1, 0.05), (0.8, 0.3)],
                &[(0.2, 0.15), (0.9, -0.25), (-0.5, 0.1)],
            ],
            0.725,
            2,
        ),
        (
            "an augmented generator, a last row of zeros and an inflow column, scaled four times",
            &[
                &[(-0.3, 0.1), (0.1, 0.0), (5.0, 0.0)],
                &[(0.3, -0.1), (-0.4, 0.2), Z],
                &[Z, Z, Z],
            ],
            0.87,
            4,
        ),
        (
            "a zero value that carries a derivative",
            &[
                &[(-0.6, 0.1), CARRIES, (0.2, 0.1)],
                &[CARRIES, (-0.3, 0.05), Z],
                &[(0.1, 0.2), Z, (-0.2, 0.1)],
            ],
            0.435,
            0,
        ),
        (
            "negative zeros, which are zeros to leave out",
            &[
                &[(-0.6, 0.1), (-0.0, -0.0), (0.2, 0.1)],
                &[(0.4, 0.05), (-0.3, 0.05), (-0.0, -0.0)],
                &[(-0.0, -0.0), (0.3, 0.0), (-0.2, 0.1)],
            ],
            0.2175,
            0,
        ),
        (
            "an interval of a thousandth",
            &[
                &[(-1.4, 0.2), (0.7, 0.1), (0.3, -0.2)],
                &[(0.6, -0.1), (-1.1, 0.05), (0.8, 0.3)],
                &[(0.2, 0.15), (0.9, -0.25), (-0.5, 0.1)],
            ],
            1.0e-3,
            0,
        ),
    ];

    /// How often the algorithm halves `a t` to bring its norm into the approximant's range.
    fn depth<C: TwoLanes>(a: &[Vec<C::One>], t: f64) -> i32 {
        let norm = (0..a.len())
            .map(|j| {
                a.iter()
                    .map(|row| row[j].value().abs() * t.abs())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max);
        let mut halvings = 0;
        while norm * 0.5_f64.powi(halvings) > PADE_THETA {
            halvings += 1;
        }
        halvings
    }

    fn the_exponential_is_the_one_that_ran_before<C: TwoLanes>() {
        let mut distinct = std::collections::BTreeSet::new();
        for (name, entries, t, halvings) in GENERATORS {
            let a = matrix::<C>(entries);
            assert_eq!(depth::<C>(&a, t), halvings, "{name}");
            let reference = before::expm(&a, t).expect(name);
            let (shared, refused) = expm::<C::One>(&a, t);
            assert!(!refused.lanes(), "{name}");
            assert_eq!(bits::<C>(&shared), bits::<C>(&reference), "{name}");
            distinct.insert(bits::<C>(&shared));
        }
        // Control: every generator is its own computation.
        assert_eq!(distinct.len(), GENERATORS.len());
    }

    /// Issue #17: the scalar kernel now runs the source a lane pass runs. That source returns the
    /// bits of the algorithm the kernel ran before, kept here statement for statement.
    #[test]
    fn the_shared_exponential_gives_the_bits_of_the_one_that_ran_before() {
        the_exponential_is_the_one_that_ran_before::<SecondOrderFixed<2, F64x<2>>>();
        the_exponential_is_the_one_that_ran_before::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn each_lane_is_its_own_exponential<C: TwoLanes>() {
        let mut depths_apart = 0;
        for (name_0, entries_0, t_0, halvings_0) in GENERATORS {
            for (name_1, entries_1, t_1, halvings_1) in GENERATORS {
                let (a, b) = (matrix::<C>(entries_0), matrix::<C>(entries_1));
                let (laned, refused) = expm::<C>(&paired::<C>(&a, &b), F64x([t_0, t_1]));
                assert!(!refused.lanes().any(), "{name_0} beside {name_1}");
                for (lane, (one, t)) in [(a, t_0), (b, t_1)].into_iter().enumerate() {
                    let (scalar, _) = expm::<C::One>(&one, t);
                    assert_eq!(
                        bits::<C>(&lane_of::<C>(&laned, lane)),
                        bits::<C>(&scalar),
                        "{name_0} beside {name_1}: lane {lane}"
                    );
                }
                depths_apart += usize::from(halvings_0 != halvings_1);
            }
        }
        // Control: most pairs square their lanes a different number of times.
        assert!(depths_apart > GENERATORS.len() * GENERATORS.len() / 2);
    }

    /// Each lane of an exponential is its own scalar exponential, for every pair of generators
    /// above: lanes that are scaled and squared a different number of times, and lanes that
    /// leave different products out.
    #[test]
    fn each_lane_of_an_exponential_is_its_own_scalar_exponential() {
        each_lane_is_its_own_exponential::<SecondOrderFixed<2, F64x<2>>>();
        each_lane_is_its_own_exponential::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn each_lane_pivots_for_itself<C: TwoLanes>() {
        let right: Generator = &[
            &[(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)],
            &[(-1.0, 0.3), (0.5, 0.2), (4.0, 0.1)],
            &[(0.25, 0.0), (-2.0, 0.1), (1.5, 0.2)],
        ];
        // Left-hand sides with the row each of the three eliminations pivots on (`None` where
        // one finds no pivot).
        let systems: [(&str, Generator, Option<[usize; 3]>); 6] = [
            (
                "no row exchanged",
                &[
                    &[(4.0, 0.1), (1.0, 0.2), (0.5, 0.1)],
                    &[(1.0, 0.3), (3.0, 0.1), (0.25, 0.2)],
                    &[(0.5, 0.2), (1.0, 0.1), (5.0, 0.3)],
                ],
                Some([0, 1, 2]),
            ),
            (
                "the last row first",
                &[
                    &[(0.5, 0.1), (1.0, 0.2), (0.5, 0.1)],
                    &[(1.0, 0.3), (3.0, 0.1), (0.25, 0.2)],
                    &[(4.0, 0.2), (1.0, 0.1), (5.0, 0.3)],
                ],
                Some([2, 1, 2]),
            ),
            (
                "the second row first, then the third",
                &[
                    &[(0.5, 0.1), (1.0, 0.2), (0.5, 0.1)],
                    &[(4.0, 0.3), (0.5, 0.1), (0.25, 0.2)],
                    &[(1.0, 0.2), (6.0, 0.1), (5.0, 0.3)],
                ],
                Some([1, 2, 2]),
            ),
            (
                "a zero that carries a derivative under the first pivot",
                &[
                    &[(4.0, 0.1), (1.0, 0.2), (0.5, 0.1)],
                    &[CARRIES, (3.0, 0.1), (0.25, 0.2)],
                    &[Z, (1.0, 0.1), (5.0, 0.3)],
                ],
                Some([0, 1, 2]),
            ),
            (
                // Rows the first elimination leaves as they are. Reduced by their zero factors
                // instead, they would take in the first row's entry that is not a number.
                "exact zeros under a pivot row that holds an entry that is not a number",
                &[
                    &[(4.0, 0.1), (1.0, 0.2), (f64::NAN, 0.0)],
                    &[Z, (3.0, 0.1), (0.25, 0.2)],
                    &[Z, (1.0, 0.1), (5.0, 0.3)],
                ],
                Some([0, 1, 2]),
            ),
            (
                "a second row that is twice the first",
                &[
                    &[(1.0, 0.1), (2.0, 0.2), (0.5, 0.1)],
                    &[(2.0, 0.3), (4.0, 0.1), (1.0, 0.2)],
                    &[(0.0, 0.2), (0.0, 0.1), (5.0, 0.3)],
                ],
                None,
            ),
        ];
        // The rows the reference pivots on, read back from which rows it exchanges.
        let pivots = |q: &[Vec<C::One>]| -> Option<[usize; 3]> {
            let mut q: Vec<Vec<f64>> = q
                .iter()
                .map(|row| row.iter().map(|e| e.value()).collect())
                .collect();
            let mut rows = [0; 3];
            for k in 0..3 {
                let pivot = (k..3).fold(k, |best, r| {
                    if q[r][k].abs() > q[best][k].abs() {
                        r
                    } else {
                        best
                    }
                });
                if q[pivot][k].abs() < SINGULAR_PIVOT {
                    return None;
                }
                rows[k] = pivot;
                q.swap(k, pivot);
                let (upper, lower) = q.split_at_mut(k + 1);
                for row in lower {
                    let factor = row[k] / upper[k][k];
                    if factor == 0.0 {
                        continue;
                    }
                    for j in 0..3 {
                        row[j] -= factor * upper[k][j];
                    }
                }
            }
            Some(rows)
        };
        let p = matrix::<C>(right);
        for (name_0, entries_0, pivots_0) in systems {
            let q0 = matrix::<C>(entries_0);
            assert_eq!(pivots(&q0), pivots_0, "{name_0}");
            // The scalar solve is the one that ran before, where it has a result.
            let reference = before::solve(q0.clone(), p.clone());
            let (scalar, singular) = solve::<C::One>(q0.clone(), p.clone());
            assert_eq!(singular, reference.is_none(), "{name_0}");
            assert_eq!(singular, pivots_0.is_none(), "{name_0}");
            if let Some(reference) = &reference {
                assert_eq!(bits::<C>(&scalar), bits::<C>(reference), "{name_0}");
            }
            for (name_1, entries_1, pivots_1) in systems {
                let q1 = matrix::<C>(entries_1);
                let (laned, singular) = solve::<C>(paired::<C>(&q0, &q1), paired::<C>(&p, &p));
                for (lane, (q, pivots)) in
                    [(&q0, pivots_0), (&q1, pivots_1)].into_iter().enumerate()
                {
                    assert_eq!(
                        singular.lane(lane),
                        pivots.is_none(),
                        "{name_0} beside {name_1}: lane {lane}"
                    );
                    if pivots.is_some() {
                        let (scalar, _) = solve::<C::One>(q.clone(), p.clone());
                        assert_eq!(
                            bits::<C>(&lane_of::<C>(&laned, lane)),
                            bits::<C>(&scalar),
                            "{name_0} beside {name_1}: lane {lane}"
                        );
                    }
                }
            }
        }
    }

    /// Each lane of the Padé solve pivots on the rows its own values pick, a lane with no pivot
    /// is reported and leaves the other lane's bits, and the scalar solve is the one that ran
    /// before.
    #[test]
    fn each_lane_of_the_solve_pivots_on_its_own_rows() {
        each_lane_pivots_for_itself::<SecondOrderFixed<2, F64x<2>>>();
        each_lane_pivots_for_itself::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn an_unbounded_generator_is_refused<C: TwoLanes>() {
        let (name, entries, t, _) = GENERATORS[2];
        let bounded = matrix::<C>(entries);
        let mut unbounded = bounded.clone();
        unbounded[1][2] = C::filled(f64::INFINITY, 0.0);
        let (_, refused) = expm::<C::One>(&unbounded, t);
        assert!(refused.unbounded && !refused.singular, "{name}");
        // An interval that overflows the norm is the same condition.
        let (_, refused) = expm::<C::One>(&bounded, f64::MAX);
        assert!(refused.unbounded, "{name}");
        assert!(refused.into_result().is_err());
        // Beside it, a bounded lane has its own result.
        let (laned, refused) = expm::<C>(&paired::<C>(&unbounded, &bounded), F64x([t, t]));
        assert_eq!(refused.unbounded, MaskOf::<C>::from_lanes(|lane| lane == 0));
        assert!(!refused.singular.any());
        let (scalar, _) = expm::<C::One>(&bounded, t);
        assert_eq!(bits::<C>(&lane_of::<C>(&laned, 1)), bits::<C>(&scalar));
    }

    /// A generator whose norm is infinite has no scaling power: the algorithm that ran before
    /// halved the norm until it was in range and so did not return. It is an error now, and a
    /// lane beside it is not disturbed. The two other copies of the approximant ask the same
    /// function for their scaling power and report the same error (issue #269).
    #[test]
    fn a_generator_with_an_infinite_norm_is_an_error_and_not_a_loop() {
        an_unbounded_generator_is_refused::<SecondOrderFixed<2, F64x<2>>>();
        an_unbounded_generator_is_refused::<FirstOrderFixed<2, F64x<2>>>();

        assert_eq!(scaling_depth(f64::INFINITY), None);
        assert_eq!(scaling_depth(PADE_THETA), Some(0));
        assert_eq!(scaling_depth(2.0 * PADE_THETA), Some(1));
        assert_eq!(scaling_depth(f64::MAX), Some(1025));
        let unbounded = nalgebra::DMatrix::from_row_slice(2, 2, &[-1.0, f64::INFINITY, 0.5, -2.0]);
        let error = crate::matrix_exponential::matrix_exp(&unbounded).unwrap_err();
        assert!(error.to_string().contains("norm is not finite"), "{error}");
        let bounded = nalgebra::DMatrix::from_row_slice(2, 2, &[-1.0, 0.25, 0.5, -2.0]);
        assert!(crate::matrix_exponential::matrix_exp(&bounded).is_ok());
        let dual = |value: f64| <FirstOrderFixed<2> as JetAlgebra>::constant(value, 2);
        let generator =
            |corner: f64| vec![vec![dual(-1.0), dual(corner)], vec![dual(0.5), dual(-2.0)]];
        let error =
            crate::hidden_markov_generator::matrix_exp_dual(&generator(f64::INFINITY)).unwrap_err();
        assert!(error.to_string().contains("norm is not finite"), "{error}");
        assert!(crate::hidden_markov_generator::matrix_exp_dual(&generator(0.25)).is_ok());
    }

    /// One lane's kernel with two compartments: rates, amounts and inflows that are numbers a
    /// test chose, shifted by `shift` so that two lanes differ in every entry.
    fn one<C: TwoLanes>(shift: f64, inflows: [f64; 2]) -> MatrixExponentialLanes<C::One> {
        let filled = |value: f64, derivative: f64| C::filled(value + shift, derivative + shift);
        MatrixExponentialLanes {
            rates: vec![
                vec![C::filled(-0.9 - shift, 0.1), filled(0.2, -0.05)],
                vec![filled(0.5, 0.02), C::filled(-0.2 - shift, 0.03)],
            ],
            amounts: vec![filled(40.0, 0.5), filled(15.0, -0.5)],
            inflows: inflows.iter().map(|&rate| C::filled(rate, 0.0)).collect(),
            intravenous: 0,
            extravascular: 1,
            // No endpoint named reads the first compartment; the endpoints named first and
            // second read the first and the second.
            read: vec![vec![Some(0), Some(0), Some(1)]],
        }
    }

    /// Two scalar kernels as one kernel of two lanes.
    fn lanes<C: TwoLanes>(
        a: &MatrixExponentialLanes<C::One>,
        b: &MatrixExponentialLanes<C::One>,
    ) -> MatrixExponentialLanes<C> {
        let both = |a: &[C::One], b: &[C::One]| -> Vec<C> {
            a.iter()
                .zip(b)
                .map(|(a, b)| pair::<C>(a.clone(), b.clone()))
                .collect()
        };
        MatrixExponentialLanes {
            rates: paired::<C>(&a.rates, &b.rates),
            amounts: both(&a.amounts, &b.amounts),
            inflows: both(&a.inflows, &b.inflows),
            intravenous: a.intravenous,
            extravascular: a.extravascular,
            read: vec![a.read[0].clone(), b.read[0].clone()],
        }
    }

    /// Every amount a step or a dose can change, entry by entry: the amounts, then the inflows.
    fn state_bits<C: TwoLanes>(kernel: &MatrixExponentialLanes<C::One>) -> Vec<Vec<u64>> {
        kernel
            .amounts
            .iter()
            .chain(&kernel.inflows)
            .map(C::bits)
            .collect()
    }

    fn state_of<C: TwoLanes>(
        kernel: &MatrixExponentialLanes<C>,
        lane: usize,
    ) -> MatrixExponentialLanes<C::One> {
        let all = |entries: &[C]| entries.iter().map(|e| e.lane(lane)).collect::<Vec<_>>();
        MatrixExponentialLanes {
            rates: lane_of::<C>(&kernel.rates, lane),
            amounts: all(&kernel.amounts),
            inflows: all(&kernel.inflows),
            intravenous: kernel.intravenous,
            extravascular: kernel.extravascular,
            read: vec![kernel.read[lane].clone()],
        }
    }

    fn each_lane_is_its_own_scalar_step<C: TwoLanes>() {
        // (lane 0, lane 1): inflows and interval.
        let cases = [
            (
                ([0.0, 0.0], 1.5),
                ([3.0, 2.0], 2.5),
                "a lane with no inflow and one with two",
            ),
            (
                ([3.0, 0.0], 0.25),
                ([0.0, 2.0], 40.0),
                "an unscaled lane beside one scaled six times",
            ),
            (
                ([3.0, 2.0], 1.5),
                ([3.0, 2.0], 0.0),
                "a lane that has not moved",
            ),
            (([0.0, 0.0], 0.0), ([0.0, 2.0], 0.0), "neither lane moves"),
        ];
        for ((inflows_0, t_0), (inflows_1, t_1), name) in cases {
            let a = one::<C>(0.0, inflows_0);
            let b = one::<C>(0.125, inflows_1);
            let mut laned = lanes::<C>(&a, &b);
            let refused = laned.advance(&Elapsed::Fixed(F64x([t_0, t_1])));
            assert!(!refused.any(), "{name}");
            for (lane, (mut scalar, t)) in [(a, t_0), (b, t_1)].into_iter().enumerate() {
                let before = state_bits::<C>(&scalar);
                // The scalar step is the kernel loop's step as it was.
                let mut reference = scalar.amounts.clone();
                before::advance(
                    &scalar.rates,
                    &scalar.inflows,
                    &mut reference,
                    &Elapsed::Fixed(t),
                )
                .expect(name);
                scalar.advance(&Elapsed::Fixed(t));
                assert_eq!(
                    scalar.amounts.iter().map(C::bits).collect::<Vec<_>>(),
                    reference.iter().map(C::bits).collect::<Vec<_>>(),
                    "{name}: lane {lane} against the step that ran before"
                );
                assert_eq!(
                    state_bits::<C>(&state_of(&laned, lane)),
                    state_bits::<C>(&scalar),
                    "{name}: lane {lane}"
                );
                // Control: a lane that moved changed, and one that did not kept its bits.
                assert_eq!(
                    state_bits::<C>(&scalar) == before,
                    t == 0.0,
                    "{name}: lane {lane}"
                );
            }
        }

        // A parameter-dependent interval scales the generator, as it did.
        let mut scalar = one::<C>(0.0, [3.0, 2.0]);
        let interval = Elapsed::Dual(C::filled(1.5, 0.2));
        let mut reference = scalar.amounts.clone();
        before::advance(&scalar.rates, &scalar.inflows, &mut reference, &interval).unwrap();
        let fixed = {
            let mut fixed = scalar.clone();
            fixed.advance(&Elapsed::Fixed(1.5));
            fixed
        };
        scalar.advance(&interval);
        assert_eq!(
            scalar.amounts.iter().map(C::bits).collect::<Vec<_>>(),
            reference.iter().map(C::bits).collect::<Vec<_>>()
        );
        assert_ne!(state_bits::<C>(&scalar), state_bits::<C>(&fixed));

        // A lane that has not moved keeps amounts an added zero would change.
        let moving = one::<C>(0.0, [3.0, 2.0]);
        let mut still = one::<C>(0.125, [3.0, 2.0]);
        for amount in &mut still.amounts {
            *amount = negative_zero::<C>();
        }
        assert_ne!(
            C::bits(&negative_zero::<C>().add_positive_zero_owned()),
            C::bits(&negative_zero::<C>())
        );
        let mut laned = lanes::<C>(&moving, &still);
        laned.advance(&Elapsed::Fixed(F64x([1.5, 0.0])));
        assert_eq!(
            state_bits::<C>(&state_of(&laned, 1)),
            state_bits::<C>(&still)
        );
    }

    /// Each lane of a step is the scalar step of that lane's own numbers, and the scalar step is
    /// the kernel loop's step as it was.
    #[test]
    fn each_lane_of_a_matrix_exponential_step_is_its_own_scalar_step() {
        each_lane_is_its_own_scalar_step::<SecondOrderFixed<2, F64x<2>>>();
        each_lane_is_its_own_scalar_step::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn a_record_touches_only_its_own_lane<C: TwoLanes>() {
        let (iv, extravascular) = (DoseAdministration::Iv, DoseAdministration::Extravascular);
        // Each dose with the entries it changes: the two amounts, then the two inflows.
        let doses = [
            (EventKind::BolusDose { amount: 7.0 }, 0),
            (EventKind::ExtravascularDose { amount: 7.0 }, 1),
            (
                EventKind::InfusionStart {
                    rate: 7.0,
                    administration: iv,
                },
                2,
            ),
            (
                EventKind::InfusionStop {
                    rate: 7.0,
                    administration: iv,
                },
                2,
            ),
            (
                EventKind::InfusionStart {
                    rate: 7.0,
                    administration: extravascular,
                },
                3,
            ),
            (
                EventKind::InfusionStop {
                    rate: 7.0,
                    administration: extravascular,
                },
                3,
            ),
        ];
        // Lane 0 holds nine of everything, its derivative entries `-0.0`; lane 1 holds `-0.0` in
        // every entry of every amount and inflow.
        let fill = |kernel: &mut MatrixExponentialLanes<C::One>, with: &C::One| {
            for entry in kernel.amounts.iter_mut().chain(&mut kernel.inflows) {
                *entry = with.clone();
            }
        };
        let (mut dosed, mut untouched) = (one::<C>(0.0, [0.0; 2]), one::<C>(0.125, [0.0; 2]));
        fill(&mut dosed, &C::filled(9.0, -0.0));
        fill(&mut untouched, &negative_zero::<C>());
        // Control: adding the zero constant a masked dose would add changes lane 1's entries.
        assert_ne!(
            C::bits(&negative_zero::<C>().add(&<C::One as JetAlgebra>::constant(0.0, 2))),
            C::bits(&negative_zero::<C>())
        );
        for (dose, changes) in doses {
            // Everything is at time zero, so no lane is advanced and the state changes only by
            // what a record does. Lane 0 takes the dose; lane 1 reads out twice.
            let population = compile_events(&[
                record("a", 0, 0, dose.clone()),
                record("a", 1, 1, EventKind::Observation { value: 1.0 }),
                record("b", 2, 0, EventKind::Observation { value: 1.0 }),
                record("b", 3, 1, EventKind::Observation { value: 1.0 }),
            ])
            .unwrap();
            let columns = PreparedPopulation::new(&population.subjects)
                .lowered_columns()
                .unwrap();
            let mut read_outs = Vec::new();
            let (faulted, after) = lane_pass(
                &columns,
                &[0, 1],
                lanes::<C>(&dosed, &untouched),
                |_, observing, _: &C| read_outs.push(observing),
            );
            assert!(!faulted.any(), "{dose:?}");
            assert_eq!(
                read_outs,
                [
                    MaskOf::<C>::from_lanes(|lane| lane == 1),
                    MaskOf::<C>::splat(true)
                ],
                "{dose:?}"
            );
            assert_eq!(
                state_bits::<C>(&state_of(&after, 1)),
                state_bits::<C>(&untouched),
                "{dose:?} in lane 0 changed lane 1"
            );
            // Control: the dose acted, on the entry it enters and on no other of its lane.
            let (was, is) = (
                state_bits::<C>(&dosed),
                state_bits::<C>(&state_of(&after, 0)),
            );
            let changed: Vec<usize> = (0..was.len()).filter(|&at| was[at] != is[at]).collect();
            assert_eq!(changed, [changes], "{dose:?}");
        }
    }

    #[test]
    fn a_matrix_exponential_record_in_one_lane_leaves_the_other_lanes_bits() {
        a_record_touches_only_its_own_lane::<SecondOrderFixed<2, F64x<2>>>();
        a_record_touches_only_its_own_lane::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn each_lane_reads_the_compartment_of_its_own_endpoint<C: TwoLanes>() {
        let observation = |subject: &str, row: usize, order: i32, endpoint: &str| {
            let mut record = record(subject, row, order, EventKind::Observation { value: 1.0 });
            record.endpoint = Some(SemanticId(endpoint.into()));
            record
        };
        // Subject `a` reads the parent then the metabolite; `b` the other way round, and then
        // both read the metabolite.
        let population = compile_events(&[
            observation("a", 0, 0, "parent"),
            observation("a", 1, 1, "metabolite"),
            observation("a", 2, 2, "metabolite"),
            observation("b", 3, 0, "metabolite"),
            observation("b", 4, 1, "parent"),
            observation("b", 5, 2, "metabolite"),
        ])
        .unwrap();
        let columns = PreparedPopulation::new(&population.subjects)
            .lowered_columns()
            .unwrap();
        let (a, b) = (one::<C>(0.0, [0.0; 2]), one::<C>(0.125, [0.0; 2]));
        let mut read: Vec<[Vec<u64>; 2]> = Vec::new();
        lane_pass(&columns, &[0, 1], lanes::<C>(&a, &b), |_, _, value: &C| {
            read.push([0, 1].map(|lane| C::bits(&value.lane(lane))))
        });
        let amount =
            |kernel: &MatrixExponentialLanes<C::One>, at: usize| C::bits(&kernel.amounts[at]);
        assert_eq!(
            read,
            [
                [amount(&a, 0), amount(&b, 1)],
                [amount(&a, 1), amount(&b, 0)],
                [amount(&a, 1), amount(&b, 1)],
            ]
        );
        // Control: the four amounts are four different numbers.
        let all = [amount(&a, 0), amount(&a, 1), amount(&b, 0), amount(&b, 1)];
        assert_eq!(
            all.iter().collect::<std::collections::BTreeSet<_>>().len(),
            4
        );
    }

    fn the_memo_gives_the_bits_a_fresh_exponential_gives<C: TwoLanes>() {
        let intervals = [0.5, 0.5, 1.0, 3.0, 1.0, 0.5, 12.0, 3.0, 0.0];
        let amounts_bits = |amounts: &[C::One]| -> Vec<Vec<u64>> {
            amounts.iter().map(|amount| C::bits(amount)).collect()
        };
        for inflows in [[0.0, 0.0], [3.0, 0.5]] {
            let kernel = one::<C>(0.0, inflows);
            let mut fresh = kernel.amounts.clone();
            let mut remembered = kernel.amounts.clone();
            let mut memo = ExponentialMemo::new();
            for &interval in &intervals {
                let elapsed = Elapsed::<C::One>::Fixed(LaneScalar::splat(interval));
                advance(&kernel.rates, &kernel.inflows, &mut fresh, &elapsed);
                advance_remembering(
                    &kernel.rates,
                    &kernel.inflows,
                    &mut remembered,
                    &elapsed,
                    &mut memo,
                );
                assert_eq!(
                    amounts_bits(&fresh),
                    amounts_bits(&remembered),
                    "{interval}"
                );
            }
            // Four distinct intervals that move; a zero one takes no exponential.
            assert_eq!(memo.entries.len(), 4);
        }
        // Control: a memo kept across a change of inflow gives other bits, which is why its
        // holder clears it.
        let (before, after) = (one::<C>(0.0, [0.0, 0.0]), one::<C>(0.0, [3.0, 0.5]));
        let elapsed = Elapsed::<C::One>::Fixed(LaneScalar::splat(2.0));
        let mut memo = ExponentialMemo::new();
        let mut stale = before.amounts.clone();
        advance_remembering(
            &before.rates,
            &before.inflows,
            &mut stale,
            &elapsed,
            &mut memo,
        );
        let mut stale = after.amounts.clone();
        advance_remembering(
            &after.rates,
            &after.inflows,
            &mut stale,
            &elapsed,
            &mut memo,
        );
        let mut fresh = after.amounts.clone();
        advance(&after.rates, &after.inflows, &mut fresh, &elapsed);
        assert_ne!(amounts_bits(&stale), amounts_bits(&fresh));
    }

    /// A data interval crossed again under the same generator and inflow takes the exponential
    /// it took, the bits a fresh one gives, with and without an inflow.
    #[test]
    fn a_remembered_exponential_is_the_fresh_one_to_the_bit() {
        the_memo_gives_the_bits_a_fresh_exponential_gives::<SecondOrderFixed<2, F64x<2>>>();
        the_memo_gives_the_bits_a_fresh_exponential_gives::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn doubled_intervals_square_a_kept_exponential<C: TwoLanes>() {
        // The augmented generator's norm puts every interval here past the approximant's range,
        // so each doubling raises the scaling power by one: 1, 2 and 4 are each the last one
        // squared, 16 is 4 squared twice and 3 is 0.75 squared twice.
        let chain = [0.5, 1.0, 2.0, 4.0, 16.0, 0.75, 3.0];
        let a = one::<C>(0.0, [3.0, 0.5]);
        let mut fresh = a.amounts.clone();
        let mut remembered = a.amounts.clone();
        let mut memo = ExponentialMemo::new();
        for &interval in &chain {
            let elapsed = Elapsed::<C::One>::Fixed(LaneScalar::splat(interval));
            advance(&a.rates, &a.inflows, &mut fresh, &elapsed);
            advance_remembering(&a.rates, &a.inflows, &mut remembered, &elapsed, &mut memo);
            let bits = |amounts: &[C::One]| amounts.iter().map(C::bits).collect::<Vec<_>>();
            assert_eq!(bits(&fresh), bits(&remembered), "{interval}");
        }
        assert_eq!(memo.derivations, 5);
        // Two lanes, the second at twice the first's interval and another generator: a lane is
        // derived only with every lane, from an entry that doubles each.
        let b = one::<C>(0.125, [3.0, 0.5]);
        let both = lanes::<C>(&a, &b);
        let mut fresh = both.amounts.clone();
        let mut remembered = both.amounts.clone();
        let mut memo = ExponentialMemo::new();
        for &interval in &chain {
            let elapsed = Elapsed::<C>::Fixed(<C as JetAlgebra>::Scalar::from_lanes(|lane| {
                interval * (1 + lane) as f64
            }));
            advance(&both.rates, &both.inflows, &mut fresh, &elapsed);
            advance_remembering(
                &both.rates,
                &both.inflows,
                &mut remembered,
                &elapsed,
                &mut memo,
            );
            for lane in 0..2 {
                let bits = |amounts: &[C]| {
                    amounts
                        .iter()
                        .map(|amount| C::bits(&amount.lane(lane)))
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&fresh), bits(&remembered), "{interval} lane {lane}");
            }
        }
        assert_eq!(memo.derivations, 5);
        // Control: a kept exponential squared once at an interval whose scaling power is not one
        // more (both in range) is not the fresh one's bits, which is why the power is compared.
        let small = one::<C>(0.0, [0.0, 0.0]);
        let tiny = Elapsed::<C::One>::Fixed(LaneScalar::splat(0.01));
        let twice = Elapsed::<C::One>::Fixed(LaneScalar::splat(0.02));
        let (kept, _) = exponential_of(&small.rates, &small.inflows, &tiny, 2, 2);
        let (direct, _) = exponential_of(&small.rates, &small.inflows, &twice, 2, 2);
        let squared = multiply(&kept, &kept, 2);
        assert_ne!(
            squared.entries.iter().map(C::bits).collect::<Vec<_>>(),
            direct.entries.iter().map(C::bits).collect::<Vec<_>>()
        );
    }

    /// An interval a power of two times a kept one, its scaling power that many more, takes the
    /// kept exponential squared: the bits a fresh one gives, scalar and in lanes.
    #[test]
    fn a_doubled_interval_squares_the_kept_exponential_to_the_bit() {
        doubled_intervals_square_a_kept_exponential::<SecondOrderFixed<2, F64x<2>>>();
        doubled_intervals_square_a_kept_exponential::<FirstOrderFixed<2, F64x<2>>>();
    }

    /// An endpoint of this kernel reads its own compartment, so the lanes of one step can read
    /// different compartments: each reads the one its own record's endpoint names.
    #[test]
    fn each_lane_reads_the_compartment_its_records_endpoint_names() {
        each_lane_reads_the_compartment_of_its_own_endpoint::<SecondOrderFixed<2, F64x<2>>>();
        each_lane_reads_the_compartment_of_its_own_endpoint::<FirstOrderFixed<2, F64x<2>>>();
    }
}
