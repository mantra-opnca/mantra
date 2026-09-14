//! Single-allocation tensor storage for [`crate::HigherOrderDual`]'s order-2/3/4 derivative
//! tensors. Order two remains dense (preserving row-slice indexing); orders three and four store
//! only canonical non-decreasing multi-indices because exact mixed derivatives are symmetric.
//! This replaces nested `Vec<Vec<...>>` (which allocates once per row at every
//! nesting level — O(dimension^3) separate heap allocations for a single tensor) with one flat
//! `Vec<f64>` per tensor, indexed by a manually-computed row-major stride offset. See issue #94
//! and `validation/profiling/` for the allocation-storm evidence this fixes.
//!
//! `Tensor2` keeps `Index<usize>`/`IndexMut<usize>` row-slicing (`t[i]` returns a `dim`-length
//! `&[f64]`/`&mut [f64]` subslice of the flat buffer), so every existing `x.d2[i][j]` call site in
//! the workspace compiles unchanged — a flat buffer sliced once is exactly a matrix row, no view
//! type needed. `Tensor3`/`Tensor4` can't extend that trick (`Index::index` must return a
//! reference to `Self::Output`, and a second slicing step would need to return a reference to a
//! freshly-constructed 2D view, which the trait can't express), so they index via
//! `Index<[usize; 3]>`/`Index<[usize; 4]>` (tuple indexing, the same convention `ndarray` uses for
//! N-dimensional arrays) — every `x.d3[i][j][k]`/`x.d4[i][j][k][l]` call site becomes
//! `x.d3[[i,j,k]]`/`x.d4[[i,j,k,l]]`.
//!
//! `Tensor3`/`Tensor4` also carry a [`Grading`] (issue #119, "theta-graded jets"): a joint
//! `[theta; eta]` coordinate's third/fourth derivative tensor is, for every real consumer in the
//! workspace, only ever read at a multi-index with at most 1-2 theta-typed entries — see
//! `GradingPolicy`'s doc comment in `higher_order_dual.rs` for the exact rule and its closure
//! proof. `Grading::dense()` (the default degenerate case, `theta_count = 0`) retains every slot
//! and reduces `offset`'s two-part rank to today's plain colexicographic rank bit-for-bit, so it
//! needs no special-cased code path anywhere in this module.

use std::cell::RefCell;
use std::ops::{Index, IndexMut};
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor2 {
    data: Vec<f64>,
    dim: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor3 {
    data: Vec<f64>,
    dim: usize,
    grading: Grading,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor4 {
    data: Vec<f64>,
    dim: usize,
    grading: Grading,
}

/// Declares which multi-indices of a packed `Tensor3`/`Tensor4` are retained: a sorted index
/// `alpha` is retained iff its *theta-degree* (the count of its entries below `theta_count`, i.e.
/// "theta-typed" as opposed to eta-typed) is at most `max_theta_degree`. `mantra-model` never
/// assumes which coordinate layout `theta_count` refers to — that's the caller's convention (see
/// `GradingPolicy`'s doc comment).
///
/// `Grading::dense()` uses `theta_count = 0`, under which every index has theta-degree zero
/// regardless of `max_theta_degree` (no `usize` can be less than 0), so every slot is retained —
/// this is not a special case in `offset`/`packed_len` below, just the `T = 0` instance of the same
/// formula, and it is what makes every existing `Tensor3`/`Tensor4` byte layout provably unchanged
/// for dense tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grading {
    theta_count: usize,
    max_theta_degree: u8,
}

impl Grading {
    /// No slot is ever dropped.
    pub fn dense() -> Self {
        Grading {
            theta_count: 0,
            max_theta_degree: u8::MAX,
        }
    }

    /// The Hessian/IFT policy: retains a slot with at most 2 theta-typed indices, at every order.
    pub fn hessian(theta_count: usize) -> Self {
        Grading {
            theta_count,
            max_theta_degree: 2,
        }
    }

    /// The adjoint-gradient policy: retains a slot with at most 1 theta-typed index. The gradient
    /// path uses it for `Tensor3` only (it never builds a `Tensor4`); the Hessian-vector-product
    /// path (`GradingPolicy::HessianVector`, issue #129) applies the same cap to `Tensor4`.
    pub fn gradient(theta_count: usize) -> Self {
        Grading {
            theta_count,
            max_theta_degree: 1,
        }
    }

    /// Re-tags this grading's theta/eta split at a new `theta_count`, keeping its cap. Used when a
    /// dual is widened into a larger joint coordinate that inserts more theta-typed slots ahead of
    /// the existing eta block (`mantra_engine::widen_structural`): the retained/dropped partition
    /// is preserved because widening never turns a theta-typed index into an eta-typed one or vice
    /// versa, only shifts its position.
    pub fn with_theta_count(self, theta_count: usize) -> Self {
        Grading {
            theta_count,
            ..self
        }
    }

    /// Issue #123: `theta_count == 0` is exactly `Grading::dense()`'s condition — every index has
    /// theta-degree zero regardless of `max_theta_degree` (see the module doc comment), so
    /// `offset`'s two-part rank always degenerates to the plain colexicographic rank for a dense
    /// grading. Used to skip straight to that formula instead of deriving the same answer through
    /// the graded one.
    fn is_dense(&self) -> bool {
        self.theta_count == 0
    }

    fn theta_degree(&self, sorted_idx: &[usize]) -> usize {
        sorted_idx
            .iter()
            .take_while(|&&i| i < self.theta_count)
            .count()
    }

    fn retains_sorted(&self, sorted_idx: &[usize]) -> bool {
        self.theta_degree(sorted_idx) <= self.max_theta_degree as usize
    }

    /// The two-part rank of a sorted multi-index within this grading's packed storage: a
    /// theta-degree block offset (how much storage precedes this index's theta-degree), plus the
    /// colexicographic rank of the theta part times the eta block's width, plus the
    /// colexicographic rank of the eta part. Degenerates to the plain colexicographic rank when
    /// `theta_count == 0` (`g` is always `0`, so `block_offset` and the theta-rank term vanish).
    ///
    /// Costs several times as many `binomial` calls as the plain colex-rank formula it
    /// generalizes, and every `Tensor3`/`Tensor4` read/write pays it. A per-`(dim, grading)`
    /// lookup-table optimization was attempted here and measured to regress Tier 6 wall-clock
    /// *worse*, not better (cache-thrashing risk when call sites alternate gradings faster than
    /// expected) — reverted; see the branch history rather than re-attempting this shape without
    /// new measurement.
    fn offset(&self, sorted_idx: &[usize], dim: usize) -> usize {
        // Issue #123: for a dense grading this formula always reduces to `colex_rank` exactly
        // (`g` is provably 0, so `block_offset` and the theta-rank term both vanish) — skip
        // straight there rather than pay `theta_degree`'s scan and the wasted `multiset_len`
        // (`binomial`) call the general formula still computes for a term that's about to be
        // multiplied by zero.
        if self.is_dense() {
            return colex_rank(sorted_idx);
        }
        let order = sorted_idx.len();
        let g = self.theta_degree(sorted_idx);
        assert!(
            g <= self.max_theta_degree as usize,
            "index {sorted_idx:?} has theta-degree {g}, but this tensor's grading retains at \
             most {} theta-typed indices at order {order} -- this slot was dropped by design \
             (issue #119), not a caller bug; check whether a lower-theta-degree entry was meant",
            self.max_theta_degree
        );
        let t = self.theta_count;
        let e = dim - t;
        let block_offset: usize = (0..g)
            .map(|degree| multiset_len(t, degree) * multiset_len(e, order - degree))
            .sum();
        let theta_rank = colex_rank(&sorted_idx[..g]);
        let eta_rank = colex_rank_offset(&sorted_idx[g..], t);
        block_offset + theta_rank * multiset_len(e, order - g) + eta_rank
    }

    /// The number of retained canonical multi-indices of the given `order` over `0..dim` under
    /// this grading — the packed storage length `Tensor3`/`Tensor4::zeros` must allocate. Equals
    /// `symmetric_len(dim, order)` whenever `max_theta_degree >= order` (nothing dropped), by the
    /// standard multiset convolution identity `sum_g multiset_len(T,g)*multiset_len(E,k-g) =
    /// multiset_len(T+E,k)`.
    fn packed_len(&self, dim: usize, order: usize) -> usize {
        // Same reduction as `offset` above: dense storage always holds every canonical index, i.e.
        // exactly `multiset_len(dim, order)` (the `g = 0` term of the general sum below; every
        // other term is `multiset_len(0, g > 0) * ..= 0`, so summing them is pure waste).
        if self.is_dense() {
            return multiset_len(dim, order);
        }
        let t = self.theta_count;
        let e = dim - t;
        let cap = (self.max_theta_degree as usize).min(order);
        // Bounded only by `cap`/`order`, not by `t`: these are combinations *with* repetition, so
        // a theta-degree `g` can exceed `t` (e.g. the same lone theta coordinate picked 3 times).
        // `multiset_len(t, g)` is already correctly 0 when `t == 0` and `g > 0`, so no extra bound
        // is needed -- an earlier `.min(t)` here silently undercounted storage for small `t` and
        // produced out-of-bounds `offset()`s for indices `retained_indices` then omitted too.
        (0..=cap)
            .map(|g| multiset_len(t, g) * multiset_len(e, order - g))
            .sum()
    }
}

/// All canonical (sorted, non-decreasing — combinations-with-repetition) index tuples of exactly
/// `order` indices drawn from `0..dimension`. Shared by [`retained_indices_order3`]/
/// [`retained_indices_order4`]'s constructive enumeration and by
/// `mantra_engine::ode::SymmetricIndex`'s (ungraded, second-order) canonical tuple list.
pub fn canonical_tuples(dimension: usize, order: usize) -> Vec<Vec<usize>> {
    fn recurse(
        dimension: usize,
        order: usize,
        start: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == order {
            out.push(current.clone());
            return;
        }
        for v in start..dimension {
            current.push(v);
            recurse(dimension, order, v, current, out);
            current.pop();
        }
    }
    let mut out = Vec::new();
    recurse(dimension, order, 0, &mut Vec::new(), &mut out);
    out
}

/// Every retained canonical multi-index of `order` under `grading`, built directly from the
/// theta/eta block sizes rather than generating the full `O(dim^order)` space and filtering.
fn retained_indices(dim: usize, grading: Grading, order: usize) -> Vec<Vec<usize>> {
    let t = grading.theta_count;
    let e = dim - t;
    let cap = (grading.max_theta_degree as usize).min(order);
    let mut out = Vec::new();
    // See `Grading::packed_len`'s comment: no `.min(t)` here either, for the same reason.
    for g in 0..=cap {
        for theta_part in canonical_tuples(t, g) {
            for eta_part in canonical_tuples(e, order - g) {
                let mut idx = theta_part.clone();
                idx.extend(eta_part.iter().map(|&v| v + t));
                out.push(idx);
            }
        }
    }
    out
}

thread_local! {
    // `multiply_owned`/`divide_owned`/`compose_scalar_owned` call `retained_indices_order3/4` on
    // every invocation, and those run inside `generic_ode`'s `rhs`/`jac` closures -- evaluated
    // once per BDF step (and per Jacobian sparsity-probe column). Rebuilding the retained set via
    // `canonical_tuples`'s recursion on every call measurably regressed Tier 6 wall-clock (740
    // ms/iteration vs. a 467 ms/iteration pre-#119 baseline at the same seed/iteration count), and
    // a `HashMap`-memoized `Rc` (a cache *hit* is a refcount bump, not an allocation) was still not
    // enough (577 ms/iteration) -- hashing `(dim, Grading)` on every call turned out to cost more
    // than the dense nested loop it replaced. Within one `generic_ode` solve, every call in this
    // hot path uses the *same* `(dim, grading)` thousands of times in a row before it ever changes
    // (a whole `rhs`/`jac` evaluation, or a whole tensor operation, stays at one coordinate's
    // grading), so a single-slot last-used cache -- an equality check against two small fields, no
    // hashing -- is the right structure, not a general-purpose map. Caching is per-thread (never
    // shared across threads), so this can't affect cross-thread bitwise invariance.
    static ORDER3_CACHE: RefCell<CachedIndices<3>> = const { RefCell::new(None) };
    static ORDER4_CACHE: RefCell<CachedIndices<4>> = const { RefCell::new(None) };
}

type CachedIndices<const K: usize> = Option<((usize, Grading), Rc<Vec<[usize; K]>>)>;

/// Every retained order-3 canonical multi-index under `grading` — replaces the
/// `for i in 0..n { for j in i..n { for k in j..n {...} } }` nests in `higher_order_dual.rs`.
/// Memoized (last `(dim, grading)` used) per thread; see `ORDER3_CACHE`'s comment. Iterate with
/// `for &idx in retained_indices_order3(dim, grading).iter() { ... }`.
pub fn retained_indices_order3(dim: usize, grading: Grading) -> Rc<Vec<[usize; 3]>> {
    ORDER3_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((key, value)) = cache.as_ref() {
            if *key == (dim, grading) {
                return value.clone();
            }
        }
        let value: Rc<Vec<[usize; 3]>> = Rc::new(
            retained_indices(dim, grading, 3)
                .into_iter()
                .map(|idx| [idx[0], idx[1], idx[2]])
                .collect(),
        );
        *cache = Some(((dim, grading), value.clone()));
        value
    })
}

/// The order-4 sibling of [`retained_indices_order3`].
pub fn retained_indices_order4(dim: usize, grading: Grading) -> Rc<Vec<[usize; 4]>> {
    ORDER4_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((key, value)) = cache.as_ref() {
            if *key == (dim, grading) {
                return value.clone();
            }
        }
        let value: Rc<Vec<[usize; 4]>> = Rc::new(
            retained_indices(dim, grading, 4)
                .into_iter()
                .map(|idx| [idx[0], idx[1], idx[2], idx[3]])
                .collect(),
        );
        *cache = Some(((dim, grading), value.clone()));
        value
    })
}

impl Tensor2 {
    pub fn zeros(dim: usize) -> Self {
        Tensor2 {
            data: vec![0.0; dim * dim],
            dim,
        }
    }

    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        debug_assert_eq!(data.len(), dim * dim, "Tensor2::from_flat length mismatch");
        Tensor2 { data, dim }
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    pub fn as_flat_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_flat_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }
}

impl Index<usize> for Tensor2 {
    type Output = [f64];

    fn index(&self, i: usize) -> &[f64] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

impl IndexMut<usize> for Tensor2 {
    fn index_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.dim..(i + 1) * self.dim]
    }
}

impl Tensor3 {
    pub fn zeros(dim: usize, grading: Grading) -> Self {
        Tensor3 {
            data: vec![0.0; grading.packed_len(dim, 3)],
            dim,
            grading,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class that `grading` keeps.
    pub fn from_flat(data: Vec<f64>, dim: usize, grading: Grading) -> Self {
        assert_eq!(
            data.len(),
            dim * dim * dim,
            "Tensor3::from_flat length mismatch"
        );
        let mut packed = Self::zeros(dim, grading);
        for i in 0..dim {
            for j in i..dim {
                for k in j..dim {
                    if grading.retains_sorted(&[i, j, k]) {
                        packed[[i, j, k]] = data[(i * dim + j) * dim + k];
                    }
                }
            }
        }
        packed
    }

    pub fn from_packed(data: Vec<f64>, dim: usize, grading: Grading) -> Self {
        assert_eq!(
            data.len(),
            grading.packed_len(dim, 3),
            "Tensor3::from_packed length mismatch"
        );
        Tensor3 { data, dim, grading }
    }

    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    pub fn as_packed_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    pub fn grading(&self) -> Grading {
        self.grading
    }

    /// Whether `idx` (in any order) is retained by this tensor's grading — a non-panicking
    /// counterpart to `Index`/`IndexMut`'s assert, used to guard a seeding write into a slot that
    /// grading may have dropped (`Index`/`IndexMut` cannot return `Result`, so this is the only
    /// non-panicking way to check first).
    pub fn retains(&self, mut idx: [usize; 3]) -> bool {
        idx.sort_unstable();
        self.grading.retains_sorted(&idx)
    }

    fn offset(&self, mut idx: [usize; 3]) -> usize {
        assert!(
            idx.iter().all(|&i| i < self.dim),
            "Tensor3 index out of bounds"
        );
        idx.sort_unstable();
        self.grading.offset(&idx, self.dim)
    }
}

impl Index<[usize; 3]> for Tensor3 {
    type Output = f64;

    fn index(&self, idx: [usize; 3]) -> &f64 {
        &self.data[self.offset(idx)]
    }
}

impl IndexMut<[usize; 3]> for Tensor3 {
    fn index_mut(&mut self, idx: [usize; 3]) -> &mut f64 {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

impl Tensor4 {
    pub fn zeros(dim: usize, grading: Grading) -> Self {
        Tensor4 {
            data: vec![0.0; grading.packed_len(dim, 4)],
            dim,
            grading,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class that `grading` keeps.
    pub fn from_flat(data: Vec<f64>, dim: usize, grading: Grading) -> Self {
        assert_eq!(
            data.len(),
            dim * dim * dim * dim,
            "Tensor4::from_flat length mismatch"
        );
        let mut packed = Self::zeros(dim, grading);
        for i in 0..dim {
            for j in i..dim {
                for k in j..dim {
                    for l in k..dim {
                        if grading.retains_sorted(&[i, j, k, l]) {
                            packed[[i, j, k, l]] = data[((i * dim + j) * dim + k) * dim + l];
                        }
                    }
                }
            }
        }
        packed
    }

    pub fn from_packed(data: Vec<f64>, dim: usize, grading: Grading) -> Self {
        assert_eq!(
            data.len(),
            grading.packed_len(dim, 4),
            "Tensor4::from_packed length mismatch"
        );
        Tensor4 { data, dim, grading }
    }

    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    pub fn as_packed_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    pub fn grading(&self) -> Grading {
        self.grading
    }

    /// See `Tensor3::retains`'s doc comment.
    pub fn retains(&self, mut idx: [usize; 4]) -> bool {
        idx.sort_unstable();
        self.grading.retains_sorted(&idx)
    }

    fn offset(&self, mut idx: [usize; 4]) -> usize {
        assert!(
            idx.iter().all(|&i| i < self.dim),
            "Tensor4 index out of bounds"
        );
        idx.sort_unstable();
        self.grading.offset(&idx, self.dim)
    }
}

#[cfg(test)]
fn symmetric_len(dim: usize, order: usize) -> usize {
    if dim == 0 {
        0
    } else {
        binomial(dim + order - 1, order)
    }
}

fn colex_rank(sorted_idx: &[usize]) -> usize {
    sorted_idx
        .iter()
        .enumerate()
        .map(|(i, &v)| binomial(v + i, i + 1))
        .sum()
}

fn colex_rank_offset(sorted_idx: &[usize], offset: usize) -> usize {
    sorted_idx
        .iter()
        .enumerate()
        .map(|(i, &v)| binomial((v - offset) + i, i + 1))
        .sum()
}

fn multiset_len(n: usize, k: usize) -> usize {
    if k == 0 {
        1
    } else if n == 0 {
        0
    } else {
        binomial(n + k - 1, k)
    }
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    match k.min(n - k) {
        0 => 1,
        1 => n,
        2 => {
            n.checked_mul(n - 1)
                .expect("symmetric tensor dimension overflow")
                / 2
        }
        3 => {
            n.checked_mul(n - 1)
                .and_then(|v| v.checked_mul(n - 2))
                .expect("symmetric tensor dimension overflow")
                / 6
        }
        4 => {
            n.checked_mul(n - 1)
                .and_then(|v| v.checked_mul(n - 2))
                .and_then(|v| v.checked_mul(n - 3))
                .expect("symmetric tensor dimension overflow")
                / 24
        }
        k => (0..k).fold(1usize, |value, i| {
            value
                .checked_mul(n - i)
                .expect("symmetric tensor dimension overflow")
                / (i + 1)
        }),
    }
}

impl Index<[usize; 4]> for Tensor4 {
    type Output = f64;

    fn index(&self, idx: [usize; 4]) -> &f64 {
        &self.data[self.offset(idx)]
    }
}

impl IndexMut<[usize; 4]> for Tensor4 {
    fn index_mut(&mut self, idx: [usize; 4]) -> &mut f64 {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor2_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor2::zeros(dim);
            for i in 0..dim {
                for j in 0..dim {
                    t[i][j] = (i * 100 + j) as f64;
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    assert_eq!(t[i][j], (i * 100 + j) as f64, "dim={dim} i={i} j={j}");
                }
            }
        }
    }

    #[test]
    fn tensor3_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor3::zeros(dim, Grading::dense());
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        let mut idx = [i, j, k];
                        idx.sort_unstable();
                        t[[i, j, k]] = (idx[0] * 10000 + idx[1] * 100 + idx[2]) as f64;
                    }
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        assert_eq!(
                            t[[i, j, k]],
                            {
                                let mut idx = [i, j, k];
                                idx.sort_unstable();
                                (idx[0] * 10000 + idx[1] * 100 + idx[2]) as f64
                            },
                            "dim={dim} i={i} j={j} k={k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tensor4_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor4::zeros(dim, Grading::dense());
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        for l in 0..dim {
                            let mut idx = [i, j, k, l];
                            idx.sort_unstable();
                            t[[i, j, k, l]] =
                                (idx[0] * 1_000_000 + idx[1] * 10_000 + idx[2] * 100 + idx[3])
                                    as f64;
                        }
                    }
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        for l in 0..dim {
                            assert_eq!(
                                t[[i, j, k, l]],
                                {
                                    let mut idx = [i, j, k, l];
                                    idx.sort_unstable();
                                    (idx[0] * 1_000_000 + idx[1] * 10_000 + idx[2] * 100 + idx[3])
                                        as f64
                                },
                                "dim={dim} i={i} j={j} k={k} l={l}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn from_flat_preserves_data() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let t = Tensor2::from_flat(data, 2);
        assert_eq!(t[0][0], 1.0);
        assert_eq!(t[0][1], 2.0);
        assert_eq!(t[1][0], 3.0);
        assert_eq!(t[1][1], 4.0);
    }

    #[test]
    fn symmetric_storage_has_binomial_size_and_aliases_permutations() {
        let mut t3 = Tensor3::zeros(13, Grading::dense());
        let mut t4 = Tensor4::zeros(13, Grading::dense());
        assert_eq!(t3.packed_len(), 455);
        assert_eq!(t4.packed_len(), 1820);
        t3[[1, 7, 3]] = 4.5;
        t4[[9, 2, 5, 2]] = 8.25;
        assert_eq!(t3[[7, 3, 1]], 4.5);
        assert_eq!(t4[[2, 9, 2, 5]], 8.25);
    }

    #[test]
    fn is_finite_detects_nan_and_infinite() {
        let mut t = Tensor3::zeros(2, Grading::dense());
        assert!(t.is_finite());
        t[[0, 1, 0]] = f64::NAN;
        assert!(!t.is_finite());
    }

    #[test]
    fn dense_grading_packed_len_matches_symmetric_len() {
        for dim in [0, 1, 2, 5, 13] {
            assert_eq!(Grading::dense().packed_len(dim, 3), symmetric_len(dim, 3));
            assert_eq!(Grading::dense().packed_len(dim, 4), symmetric_len(dim, 4));
        }
    }

    #[test]
    fn with_theta_count_on_a_dense_grading_still_matches_symmetric_len_even_at_small_theta_count() {
        // Regression for a real bug: `widen_structural` re-tags a Dense grading's theta_count via
        // `.with_theta_count(k)` while keeping the uncapped max_theta_degree, and an earlier
        // packed_len/retained_indices implementation wrongly bounded the theta-degree loop at
        // `.min(t)` -- silently correct only when t=0 (the untagged dense case), and an
        // undercount (out-of-bounds offset()s for the indices retained_indices then omitted) for
        // any small nonzero t, exactly what `with_theta_count` produces.
        for dim in [3, 5, 8] {
            for t in 0..=dim {
                let grading = Grading::dense().with_theta_count(t);
                assert_eq!(
                    grading.packed_len(dim, 3),
                    symmetric_len(dim, 3),
                    "dim={dim} t={t} order=3"
                );
                assert_eq!(
                    grading.packed_len(dim, 4),
                    symmetric_len(dim, 4),
                    "dim={dim} t={t} order=4"
                );
                assert_eq!(
                    retained_indices_order3(dim, grading).len(),
                    symmetric_len(dim, 3),
                    "dim={dim} t={t} retained_indices_order3 count"
                );
            }
        }
    }

    #[test]
    fn with_theta_count_on_a_dense_grading_round_trips_every_index_at_small_theta_count() {
        // Direct write/read round trip at the exact shape widen_structural produces (t=1, a
        // single fixed effect widened ahead of several eta directions) -- would have panicked
        // with an out-of-bounds offset under the bug the test above guards structurally.
        let dim = 5;
        let grading = Grading::dense().with_theta_count(1);
        let mut t3 = Tensor3::zeros(dim, grading);
        for &idx in retained_indices_order3(dim, grading).iter() {
            t3[idx] = (idx[0] * 100 + idx[1] * 10 + idx[2]) as f64;
        }
        for &idx in retained_indices_order3(dim, grading).iter() {
            assert_eq!(
                t3[idx],
                (idx[0] * 100 + idx[1] * 10 + idx[2]) as f64,
                "{idx:?}"
            );
        }
    }

    #[test]
    fn hessian_grading_shrinks_packed_len_by_the_hand_computed_multiset_convolution() {
        // dim=6, theta_count=4 (2 eta). Order 3, cap 2: g in {0,1,2} (g=3 excluded by cap).
        // multiset_len(4,0)*multiset_len(2,3) + multiset_len(4,1)*multiset_len(2,2)
        //   + multiset_len(4,2)*multiset_len(2,1)
        // = 1*4 + 4*3 + 10*2 = 4 + 12 + 20 = 36, vs dense binomial(6+2,3) = 56.
        let grading = Grading::hessian(4);
        assert_eq!(Tensor3::zeros(6, grading).packed_len(), 36);
        assert!(36 < symmetric_len(6, 3));
    }

    /// Runs `f`, catching a panic without letting its raw unlabeled message reach the console —
    /// these two tests deliberately trigger a panic as the pass condition, and under
    /// `--nocapture`/IDE/alternate test runners libtest's own capture doesn't apply, so without
    /// this the expected panic prints as if it were an unhandled crash (issue #168).
    fn catch_unwind_silently<R>(
        f: impl FnOnce() -> R + std::panic::UnwindSafe,
    ) -> std::thread::Result<R> {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(f);
        std::panic::set_hook(prev);
        result
    }

    #[test]
    fn graded_tensor3_panics_on_a_dropped_pure_theta_slot() {
        let t = Tensor3::zeros(5, Grading::hessian(3));
        let result = catch_unwind_silently(std::panic::AssertUnwindSafe(|| t[[0, 1, 2]]));
        assert!(
            result.is_err(),
            "theta-degree-3 slot must panic, not read 0"
        );
    }

    #[test]
    fn graded_tensor3_write_to_a_dropped_slot_panics() {
        let mut t = Tensor3::zeros(5, Grading::hessian(3));
        let result = catch_unwind_silently(std::panic::AssertUnwindSafe(|| t[[0, 1, 2]] = 1.0));
        assert!(result.is_err(), "write to a dropped slot must panic");
    }

    #[test]
    fn retains_agrees_with_the_panic_boundary() {
        let t = Tensor3::zeros(5, Grading::hessian(3));
        assert!(!t.retains([0, 1, 2]), "theta-degree 3 > cap 2");
        assert!(t.retains([0, 1, 3]), "theta-degree 2 <= cap 2");
        assert!(t.retains([3, 4, 4]), "theta-degree 0 <= cap 2");
    }

    #[test]
    fn retained_indices_order3_matches_a_brute_force_filter_of_all_canonical_tuples() {
        let dim = 6;
        let grading = Grading::hessian(4);
        let mut expected: Vec<[usize; 3]> = canonical_tuples(dim, 3)
            .into_iter()
            .map(|v| [v[0], v[1], v[2]])
            .filter(|idx| grading.retains_sorted(idx))
            .collect();
        let mut actual = retained_indices_order3(dim, grading).as_ref().clone();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected);
    }

    #[test]
    fn retained_indices_order4_matches_a_brute_force_filter_of_all_canonical_tuples() {
        let dim = 6;
        let grading = Grading::hessian(4);
        let mut expected: Vec<[usize; 4]> = canonical_tuples(dim, 4)
            .into_iter()
            .map(|v| [v[0], v[1], v[2], v[3]])
            .filter(|idx| grading.retains_sorted(idx))
            .collect();
        let mut actual = retained_indices_order4(dim, grading).as_ref().clone();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected);
    }
}
