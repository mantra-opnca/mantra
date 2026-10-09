//! The one place the contributions of a population's units are combined (issue #17, stage 7).
//!
//! A leaf axis ([`crate::map`], [`crate::try_map`]) returns one contribution per subject or group
//! in canonical index order. An [`Accumulator`] sums them in the [`ReductionOrder`] the runtime
//! policy declares:
//!
//! * [`ReductionOrder::OrderedLeftFold`], the strict default: `((0 + x0) + x1) + x2 ...`.
//! * [`ReductionOrder::PairwiseTree`], the relaxed one: adjacent pairs, level by level, an
//!   unpaired last term carried up unchanged. `(x0 + x1) + (x2 + x3)`, and for five terms
//!   `((x0 + x1) + (x2 + x3)) + x4`.
//!
//! Both read the terms in the order they are given and neither depends on a thread count, so a
//! result is the same bits however the map that produced the terms was scheduled. They differ
//! from each other in the last bits. The tree is the association a reduction has when it is
//! itself run in parallel, on threads or on a device, which is why a backend that reduces on its
//! own side declares this order and is then held to the tree's bits or to a stated tolerance
//! (`docs/execution-contract.md`).
//!
//! Sums inside one unit (over records, occasions, quadrature nodes, mixture classes) are not
//! reductions of this module: they are part of the unit's kernel and are left folds in both
//! modes.

use crate::count_reduction;
use mantra_types::ReductionOrder;

/// A value contributions are summed into: a scalar, a vector or a matrix of `f64`, added element
/// by element.
pub trait Summand: Clone {
    /// `self += term`. `term` has the shape of `self`.
    fn add(&mut self, term: &Self);
}

impl Summand for f64 {
    fn add(&mut self, term: &Self) {
        *self += *term;
    }
}

impl Summand for Vec<f64> {
    fn add(&mut self, term: &Self) {
        add_slice(self, term);
    }
}

impl Summand for Vec<Vec<f64>> {
    fn add(&mut self, term: &Self) {
        add_rows(self, term);
    }
}

fn add_slice(into: &mut [f64], term: &[f64]) {
    debug_assert_eq!(into.len(), term.len());
    for (total, value) in into.iter_mut().zip(term) {
        *total += *value;
    }
}

fn add_rows(into: &mut [Vec<f64>], term: &[Vec<f64>]) {
    debug_assert_eq!(into.len(), term.len());
    for (total, row) in into.iter_mut().zip(term) {
        add_slice(total, row);
    }
}

/// The sum of a sequence of contributions, taken in a declared [`ReductionOrder`].
///
/// Terms are added one at a time, in canonical index order, by [`Accumulator::add`] or
/// [`Accumulator::add_with`]; [`Accumulator::finish`] returns the sum. Under
/// [`ReductionOrder::OrderedLeftFold`] this is the loop it replaces, operation for operation.
#[derive(Debug, Clone)]
pub struct Accumulator<S: Summand> {
    order: ReductionOrder,
    /// The running total of a left fold. For a tree, the zero a fresh leaf starts from.
    base: S,
    /// Tree only: the sums of completed blocks of consecutive terms, widest first. The widths are
    /// the powers of two in the binary expansion of `terms`.
    blocks: Vec<S>,
    terms: usize,
}

impl<S: Summand> Accumulator<S> {
    /// An empty sum in `order`. `zero` gives the shape; with no term added it is the result.
    pub fn new(order: ReductionOrder, zero: S) -> Self {
        count_reduction(order);
        Self {
            order,
            base: zero,
            blocks: Vec::new(),
            terms: 0,
        }
    }

    /// Adds `term`.
    pub fn add(&mut self, term: &S) {
        self.add_with(|total| total.add(term));
    }

    /// Adds the term that `write` adds to the buffer it is handed.
    ///
    /// `write` must only add to the buffer (`+=`), and must add one term's worth: under a left
    /// fold the buffer is the running total, and under a tree it is a zero or the term before
    /// this one. It is how a term that is never materialised (an outer product, a sum of two
    /// fields) is added without building it.
    pub fn add_with(&mut self, write: impl FnOnce(&mut S)) {
        match self.order {
            ReductionOrder::OrderedLeftFold => write(&mut self.base),
            ReductionOrder::PairwiseTree => {
                if self.terms & 1 == 0 {
                    let mut leaf = self.base.clone();
                    write(&mut leaf);
                    self.blocks.push(leaf);
                } else {
                    // The last block is one term wide: this term completes its pair, and every
                    // block the pair then matches in width is merged into it in turn.
                    let mut block = self
                        .blocks
                        .pop()
                        .expect("an odd count leaves a single term");
                    write(&mut block);
                    let mut wider = self.terms >> 1;
                    while wider & 1 == 1 {
                        let mut left = self.blocks.pop().expect("one block per set bit");
                        left.add(&block);
                        block = left;
                        wider >>= 1;
                    }
                    self.blocks.push(block);
                }
            }
        }
        self.terms += 1;
    }

    /// How many terms were added.
    pub fn terms(&self) -> usize {
        self.terms
    }

    /// The sum.
    pub fn finish(mut self) -> S {
        // A left fold has no blocks. A tree's are merged narrowest first, each into the wider
        // block on its left: the unpaired remainders being carried up the levels.
        let Some(mut total) = self.blocks.pop() else {
            return self.base;
        };
        while let Some(mut left) = self.blocks.pop() {
            left.add(&total);
            total = left;
        }
        total
    }
}

impl Accumulator<f64> {
    /// An empty scalar sum.
    pub fn scalar(order: ReductionOrder) -> Self {
        Self::new(order, 0.0)
    }
}

impl Accumulator<Vec<f64>> {
    /// An empty sum of vectors of `length` entries.
    pub fn vector(order: ReductionOrder, length: usize) -> Self {
        Self::new(order, vec![0.0; length])
    }

    /// [`Accumulator::add`] for a term held as a slice.
    pub fn add_slice(&mut self, term: &[f64]) {
        self.add_with(|total| add_slice(total, term));
    }
}

impl Accumulator<Vec<Vec<f64>>> {
    /// An empty sum of `rows` by `columns` matrices.
    pub fn matrix(order: ReductionOrder, rows: usize, columns: usize) -> Self {
        Self::new(order, vec![vec![0.0; columns]; rows])
    }

    /// [`Accumulator::add`] for a term held as a slice of rows.
    pub fn add_rows(&mut self, term: &[Vec<f64>]) {
        self.add_with(|total| add_rows(total, term));
    }
}

/// The sum of `terms` in `order`.
pub fn sum(order: ReductionOrder, terms: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = Accumulator::scalar(order);
    for term in terms {
        total.add(&term);
    }
    total.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Terms whose sum depends on the order they are added in: magnitudes spread over sixteen
    /// decades with mixed signs, from a fixed linear congruential sequence.
    fn terms(count: usize) -> Vec<f64> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
                let decade = ((state >> 3) % 17) as i32 - 8;
                (unit - 0.5) * 10f64.powi(decade)
            })
            .collect()
    }

    /// The tree as it is defined, written the way it is described rather than the way it is
    /// accumulated: adjacent pairs level by level, an unpaired last term carried up unchanged.
    fn level_by_level(mut level: Vec<f64>) -> f64 {
        while level.len() > 1 {
            level = level
                .chunks(2)
                .map(|pair| match pair {
                    [left, right] => left + right,
                    [carried] => *carried,
                    _ => unreachable!("chunks of two"),
                })
                .collect();
        }
        level.first().copied().unwrap_or(0.0)
    }

    fn left_fold(terms: &[f64]) -> f64 {
        let mut total = 0.0;
        for term in terms {
            total += term;
        }
        total
    }

    #[test]
    fn a_left_fold_is_the_loop_it_replaces_and_a_tree_is_the_tree_as_defined() {
        let mut orders_differ = 0;
        for count in 0..=131 {
            let terms = terms(count);
            let strict = sum(ReductionOrder::OrderedLeftFold, terms.iter().copied());
            let tree = sum(ReductionOrder::PairwiseTree, terms.iter().copied());
            assert_eq!(strict.to_bits(), left_fold(&terms).to_bits(), "{count}");
            assert_eq!(
                tree.to_bits(),
                level_by_level(terms.clone()).to_bits(),
                "{count}"
            );
            orders_differ += usize::from(strict.to_bits() != tree.to_bits());
        }
        // The control: on these terms the two orders are different numbers, so each assertion
        // above would fail if the accumulator ran the other order.
        assert!(orders_differ > 100, "{orders_differ}");
    }

    #[test]
    fn a_vector_or_a_matrix_is_summed_entry_by_entry_in_the_same_order() {
        for order in [
            ReductionOrder::OrderedLeftFold,
            ReductionOrder::PairwiseTree,
        ] {
            for count in [0, 1, 2, 3, 7, 12, 37] {
                // Entry `e` of term `t` is scalar term `3 t + e`.
                let scalars = terms(3 * count);
                let mut vector = Accumulator::vector(order, 3);
                let mut matrix = Accumulator::matrix(order, 1, 3);
                let mut written = Accumulator::vector(order, 3);
                for term in scalars.chunks(3) {
                    vector.add_slice(term);
                    matrix.add_rows(&[term.to_vec()]);
                    written.add_with(|total| {
                        for (total, value) in total.iter_mut().zip(term) {
                            *total += *value;
                        }
                    });
                }
                assert_eq!(vector.terms(), count);
                let (vector, matrix, written) =
                    (vector.finish(), matrix.finish(), written.finish());
                for entry in 0..3 {
                    let expected = sum(order, scalars.iter().skip(entry).step_by(3).copied());
                    assert_eq!(vector[entry].to_bits(), expected.to_bits());
                    assert_eq!(matrix[0][entry].to_bits(), expected.to_bits());
                    assert_eq!(written[entry].to_bits(), expected.to_bits());
                }
            }
        }
    }

    /// What a tree is for, beside being the shape of a parallel reduction: its rounding error
    /// grows with the logarithm of the number of terms where a left fold's grows with the number.
    #[test]
    fn a_tree_is_closer_to_the_exact_sum_than_a_left_fold_of_many_like_terms() {
        let count = 1_000_000_usize;
        let exact = 0.1 * count as f64;
        let strict = sum(ReductionOrder::OrderedLeftFold, (0..count).map(|_| 0.1));
        let tree = sum(ReductionOrder::PairwiseTree, (0..count).map(|_| 0.1));
        assert!((strict - exact).abs() > 1e-7, "{}", strict - exact);
        assert!((tree - exact).abs() < 1e-10, "{}", tree - exact);
    }
}
