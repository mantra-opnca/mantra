//! Single-allocation tensor storage for [`crate::HigherOrderDual`]'s order-2/3/4 derivative
//! tensors. Order two stores both halves (preserving row-slice indexing; a theta-linear tensor,
//! issue #103, drops the theta-by-theta block and keeps row slices for its eta rows only); orders
//! three and four store only canonical non-decreasing multi-indices because exact mixed
//! derivatives are symmetric.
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

use crate::lanes::{LaneMask, LaneScalar};

/// A symmetric order-2 tensor, both halves stored. Dense unless built theta-linear (issue #103):
/// then the leading `theta` rows keep only their eta columns (`theta..dim`), every slot with two
/// theta-typed indices is dropped, and an eta row stays a full `dim`-long row. A dense tensor is
/// the `theta = 0` instance of the same layout, laid out as it always was.
#[derive(Clone, PartialEq)]
pub struct Tensor2<S = f64> {
    data: Vec<S>,
    dim: usize,
    theta: usize,
}

/// A dense tensor prints as it always has (its fields before issue #103 added `theta`), so
/// output recorded from one, such as a golden digest of a `Debug` rendering, is unchanged.
impl<S: std::fmt::Debug> std::fmt::Debug for Tensor2<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("Tensor2");
        out.field("data", &self.data).field("dim", &self.dim);
        if self.theta != 0 {
            out.field("theta", &self.theta);
        }
        out.finish()
    }
}

/// Where entry `(i, j)` of a `dim`-dimensional order-2 tensor whose leading `theta` rows are short
/// is stored, or `None` when both indices are theta-typed and the slot is dropped (`theta = 0` is
/// the dense row-major layout).
#[inline]
pub fn tensor2_offset(i: usize, j: usize, dim: usize, theta: usize) -> Option<usize> {
    if i < theta {
        (j >= theta).then(|| i * (dim - theta) + (j - theta))
    } else {
        Some(theta * (dim - theta) + (i - theta) * dim + j)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor3<S = f64> {
    data: Vec<S>,
    dim: usize,
    grading: Grading,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor4<S = f64> {
    data: Vec<S>,
    dim: usize,
    grading: Grading,
}

/// Declares which multi-indices of a packed `Tensor3`/`Tensor4` are retained: a sorted index
/// `alpha` is retained iff its *theta-degree* (the count of its entries below `theta_count`, i.e.
/// "theta-typed" as opposed to eta-typed) is at most `max_theta_degree`, **and**, when
/// `occasion_blocks` is set, its eta-typed entries that fall inside an occasion's kappa block all
/// belong to the *same* block (entries in the shared eta prefix or in a trailing direction column
/// are wildcards, compatible with any block). `mantra-model` never assumes which coordinate layout
/// `theta_count`/`occasion_blocks` refers to — that's the caller's convention (see
/// `GradingPolicy`'s doc comment).
///
/// `Grading::dense()` uses `theta_count = 0` and no occasion blocks, under which every index has
/// theta-degree zero regardless of `max_theta_degree` (no `usize` can be less than 0), so every
/// slot is retained — this is not a special case in `offset`/`packed_len` below, just the `T = 0`,
/// `occasion_blocks = None` instance of the same formulas, and it is what makes every existing
/// `Tensor3`/`Tensor4` byte layout provably unchanged for dense tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grading {
    theta_count: usize,
    max_theta_degree: u8,
    occasion_blocks: Option<OccasionBlockLayout>,
}

/// Issue #52 Stage 4 Gate A round 2: the eta-typed axis, past `theta_count`, is laid out as
/// `[shared_eta (wildcard) | block_0 | block_1 | ... | block_{block_count-1} | direction columns
/// (wildcard)]` — the physical layout `mantra_engine::occasion_execution`'s occasion-aware passes
/// already build (subject-level eta shared across occasions, one contiguous `kappa` slice per
/// occasion group, a trailing directional-derivative column). "Wildcard" entries (shared eta or a
/// direction column) are compatible with any block choice, or none; entries inside two *different*
/// occasion blocks are never allowed in the same retained slot.
///
/// This is a genuine approximation, not a re-derivation of an exact sparsity: occasion blocks are
/// only *exactly* independent in the closed-form random-effect prior
/// (`Ω⁻¹ ⊕ I_{block_count}⊗Π⁻¹`), not in the data term, which carries real (if often small)
/// carry-over sensitivity across an occasion switch whenever the earlier occasion hasn't fully
/// washed out — see `crate::occasion_execution`'s `DerivativeScope::Truncated`, which already
/// makes and diagnoses the same approximation one derivative order lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct OccasionBlockLayout {
    shared_eta: usize,
    block_width: usize,
    block_count: usize,
    direction_columns: usize,
}

impl OccasionBlockLayout {
    fn wildcard_width(&self) -> usize {
        self.shared_eta + self.direction_columns
    }

    /// Which occasion block eta-relative position `j` (`j = raw_index - theta_count`) belongs to,
    /// or `None` if it's a wildcard (shared eta or a direction column).
    fn block_of(&self, j: usize) -> Option<usize> {
        let block_region_end = self.shared_eta + self.block_width * self.block_count;
        if j >= self.shared_eta && j < block_region_end {
            Some((j - self.shared_eta) / self.block_width)
        } else {
            None
        }
    }

    /// Renumbers a wildcard eta-relative position `j` (`block_of(j).is_none()`) into `0..wildcard_width()`,
    /// moving the trailing direction columns to sit right after the shared-eta prefix.
    fn wildcard_position(&self, j: usize) -> usize {
        if j < self.shared_eta {
            j
        } else {
            let block_region_end = self.shared_eta + self.block_width * self.block_count;
            self.shared_eta + (j - block_region_end)
        }
    }

    fn raw_from_wildcard_position(&self, pos: usize) -> usize {
        if pos < self.shared_eta {
            pos
        } else {
            self.shared_eta + self.block_width * self.block_count + (pos - self.shared_eta)
        }
    }

    fn raw_from_block(&self, block: usize, within: usize) -> usize {
        self.shared_eta + block * self.block_width + within
    }

    /// The number of retained eta-typed multi-indices of length `m`: entirely wildcard
    /// (`multiset_len(w, m)`), plus, for each of the `block_count` blocks, the combinations that
    /// use at least one entry from that block (`multiset_len(w + r, m) - multiset_len(w, m)`,
    /// i.e. every wildcard-or-block-b combination minus the all-wildcard ones already counted).
    fn eta_retained_len(&self, m: usize) -> usize {
        let w = self.wildcard_width();
        let per_block = multiset_len(w + self.block_width, m).saturating_sub(multiset_len(w, m));
        multiset_len(w, m) + self.block_count * per_block
    }

    /// The rank of a sorted, retained eta-part (raw absolute indices, `>= theta_count`) within the
    /// `eta_retained_len(m)`-sized packed space: ranks `0..multiset_len(w,m)` are the all-wildcard
    /// combinations (colex rank over the `w`-wide wildcard alphabet); ranks
    /// `multiset_len(w,m) + b*per_block .. multiset_len(w,m) + (b+1)*per_block` are the
    /// combinations using block `b` (colex rank over the `w+r`-wide wildcard-plus-block-b
    /// alphabet, shifted past the all-wildcard prefix that alphabet's own colex order shares).
    fn eta_rank(&self, sorted_eta_part: &[usize], theta_count: usize, m: usize) -> usize {
        let w = self.wildcard_width();
        let r = self.block_width;
        let block = sorted_eta_part
            .iter()
            .find_map(|&i| self.block_of(i - theta_count));
        match block {
            None => {
                let mut mapped: Vec<usize> = sorted_eta_part
                    .iter()
                    .map(|&i| self.wildcard_position(i - theta_count))
                    .collect();
                mapped.sort_unstable();
                colex_rank(&mapped)
            }
            Some(b) => {
                let mut mapped: Vec<usize> = sorted_eta_part
                    .iter()
                    .map(|&i| {
                        let j = i - theta_count;
                        match self.block_of(j) {
                            Some(_) => w + (j - self.shared_eta - b * r),
                            None => self.wildcard_position(j),
                        }
                    })
                    .collect();
                mapped.sort_unstable();
                let per_block = multiset_len(w + r, m).saturating_sub(multiset_len(w, m));
                let local = colex_rank(&mapped) - multiset_len(w, m);
                multiset_len(w, m) + b * per_block + local
            }
        }
    }
}

impl Grading {
    /// No slot is ever dropped.
    pub fn dense() -> Self {
        Grading {
            theta_count: 0,
            max_theta_degree: u8::MAX,
            occasion_blocks: None,
        }
    }

    /// The Hessian/IFT policy: retains a slot with at most 2 theta-typed indices, at every order.
    pub fn hessian(theta_count: usize) -> Self {
        Grading {
            theta_count,
            max_theta_degree: 2,
            occasion_blocks: None,
        }
    }

    /// The adjoint-gradient policy: retains a slot with at most 1 theta-typed index. The gradient
    /// path uses it for `Tensor3` only (it never builds a `Tensor4`); the Hessian-vector-product
    /// path (`GradingPolicy::HessianVector`, issue #129) applies the same cap to `Tensor4`.
    pub fn gradient(theta_count: usize) -> Self {
        Grading {
            theta_count,
            max_theta_degree: 1,
            occasion_blocks: None,
        }
    }

    /// Issue #52 Stage 4 Gate A round 2: as `gradient` (at most 1 theta-typed index), plus: an
    /// eta-typed entry past `theta_count + shared_eta` belongs to occasion block
    /// `(j - shared_eta) / block_width`, and a slot is retained only if every entry's block
    /// membership agrees (entries in the shared eta prefix or a trailing direction column are
    /// wildcards). See `OccasionBlockLayout`'s doc comment for why this is an approximation, not
    /// an exact grading.
    #[allow(clippy::too_many_arguments)]
    pub fn occasion_block_gradient(
        theta_count: usize,
        shared_eta: usize,
        block_width: usize,
        block_count: usize,
        direction_columns: usize,
    ) -> Self {
        Grading {
            theta_count,
            max_theta_degree: 1,
            occasion_blocks: Some(OccasionBlockLayout {
                shared_eta,
                block_width,
                block_count,
                direction_columns,
            }),
        }
    }

    /// Re-tags this grading's theta/eta split at a new `theta_count`, keeping its cap and any
    /// occasion-block layout. Used when a dual is widened into a larger joint coordinate that
    /// inserts more theta-typed slots ahead of the existing eta block
    /// (`mantra_engine::widen_structural`): the retained/dropped partition is preserved because
    /// widening never turns a theta-typed index into an eta-typed one or vice versa, only shifts
    /// its position, and an occasion-block layout is already defined relative to `theta_count`, so
    /// re-tagging it alone re-anchors the whole layout correctly too.
    /// How many leading coordinates are theta-typed.
    pub fn theta_count(&self) -> usize {
        self.theta_count
    }

    pub fn with_theta_count(self, theta_count: usize) -> Self {
        Grading {
            theta_count,
            ..self
        }
    }

    /// Issue #123: `theta_count == 0` (and no occasion-block layout) is exactly
    /// `Grading::dense()`'s condition — every index has theta-degree zero regardless of
    /// `max_theta_degree` (see the module doc comment), so `offset`'s two-part rank always
    /// degenerates to the plain colexicographic rank for a dense grading. Used to skip straight to
    /// that formula instead of deriving the same answer through the graded one.
    fn is_dense(&self) -> bool {
        self.theta_count == 0 && self.occasion_blocks.is_none()
    }

    fn theta_degree(&self, sorted_idx: &[usize]) -> usize {
        sorted_idx
            .iter()
            .take_while(|&&i| i < self.theta_count)
            .count()
    }

    fn eta_len(&self, dim: usize, m: usize) -> usize {
        match &self.occasion_blocks {
            None => multiset_len(dim - self.theta_count, m),
            Some(layout) => layout.eta_retained_len(m),
        }
    }

    /// Whether the sorted multi-index `sorted_idx` is stored under this grading.
    pub(crate) fn retains(&self, sorted_idx: &[usize]) -> bool {
        self.retains_sorted(sorted_idx)
    }

    fn retains_sorted(&self, sorted_idx: &[usize]) -> bool {
        let g = self.theta_degree(sorted_idx);
        if g > self.max_theta_degree as usize {
            return false;
        }
        if let Some(layout) = &self.occasion_blocks {
            let mut seen_block: Option<usize> = None;
            for &i in &sorted_idx[g..] {
                if let Some(b) = layout.block_of(i - self.theta_count) {
                    match seen_block {
                        None => seen_block = Some(b),
                        Some(sb) if sb != b => return false,
                        _ => {}
                    }
                }
            }
        }
        true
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
        if let Some(layout) = &self.occasion_blocks {
            let mut seen_block: Option<usize> = None;
            for &i in &sorted_idx[g..] {
                if let Some(b) = layout.block_of(i - self.theta_count) {
                    match seen_block {
                        None => seen_block = Some(b),
                        Some(sb) => assert!(
                            sb == b,
                            "index {sorted_idx:?} spans occasion blocks {sb} and {b}, but this \
                             tensor's grading retains at most one occasion block per slot (issue \
                             #52 Stage 4 Gate A round 2) -- this slot was dropped by design, not \
                             a caller bug; a caller reading every (k, l) pair over the full latent \
                             width must check `retains` first and substitute the approximation's \
                             own zero for a dropped cross-block entry"
                        ),
                    }
                }
            }
        }
        let t = self.theta_count;
        let block_offset: usize = (0..g)
            .map(|degree| multiset_len(t, degree) * self.eta_len(dim, order - degree))
            .sum();
        let theta_rank = colex_rank(&sorted_idx[..g]);
        let eta_rank = match &self.occasion_blocks {
            None => colex_rank_offset(&sorted_idx[g..], t),
            Some(layout) => layout.eta_rank(&sorted_idx[g..], t, order - g),
        };
        block_offset + theta_rank * self.eta_len(dim, order - g) + eta_rank
    }

    /// The position of the sorted multi-index `sorted_idx` in this grading's packed storage of
    /// its own order -- the offset `Tensor3`/`Tensor4` indexing resolves, for a caller (such as
    /// the ODE state packer) that reuses one index list many times and so computes it once.
    /// Panics, like indexing, on a slot this grading drops.
    pub fn packed_offset(&self, sorted_idx: &[usize], dim: usize) -> usize {
        self.offset(sorted_idx, dim)
    }

    /// The number of retained canonical multi-indices of the given `order` over `0..dim` under
    /// this grading — the packed storage length `Tensor3`/`Tensor4::zeros` must allocate. Equals
    /// `symmetric_len(dim, order)` whenever `max_theta_degree >= order` (nothing dropped), by the
    /// standard multiset convolution identity `sum_g multiset_len(T,g)*multiset_len(E,k-g) =
    /// multiset_len(T+E,k)`.
    pub fn packed_len(&self, dim: usize, order: usize) -> usize {
        // Same reduction as `offset` above: dense storage always holds every canonical index, i.e.
        // exactly `multiset_len(dim, order)` (the `g = 0` term of the general sum below; every
        // other term is `multiset_len(0, g > 0) * ..= 0`, so summing them is pure waste).
        if self.is_dense() {
            return multiset_len(dim, order);
        }
        let t = self.theta_count;
        let cap = (self.max_theta_degree as usize).min(order);
        // Bounded only by `cap`/`order`, not by `t`: these are combinations *with* repetition, so
        // a theta-degree `g` can exceed `t` (e.g. the same lone theta coordinate picked 3 times).
        // `multiset_len(t, g)` is already correctly 0 when `t == 0` and `g > 0`, so no extra bound
        // is needed -- an earlier `.min(t)` here silently undercounted storage for small `t` and
        // produced out-of-bounds `offset()`s for indices `retained_indices` then omitted too.
        (0..=cap)
            .map(|g| multiset_len(t, g) * self.eta_len(dim, order - g))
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
    match &grading.occasion_blocks {
        None => {
            for g in 0..=cap {
                for theta_part in canonical_tuples(t, g) {
                    for eta_part in canonical_tuples(e, order - g) {
                        let mut idx = theta_part.clone();
                        idx.extend(eta_part.iter().map(|&v| v + t));
                        out.push(idx);
                    }
                }
            }
        }
        Some(layout) => {
            let w = layout.wildcard_width();
            for g in 0..=cap {
                let m = order - g;
                for theta_part in canonical_tuples(t, g) {
                    for wildcard_part in canonical_tuples(w, m) {
                        let mut idx = theta_part.clone();
                        idx.extend(
                            wildcard_part
                                .iter()
                                .map(|&p| t + layout.raw_from_wildcard_position(p)),
                        );
                        idx.sort_unstable();
                        out.push(idx);
                    }
                    for b in 0..layout.block_count {
                        for combo in canonical_tuples(w + layout.block_width, m) {
                            if combo.iter().all(|&v| v < w) {
                                continue; // all-wildcard: already produced above
                            }
                            let mut idx = theta_part.clone();
                            idx.extend(combo.iter().map(|&v| {
                                t + if v < w {
                                    layout.raw_from_wildcard_position(v)
                                } else {
                                    layout.raw_from_block(b, v - w)
                                }
                            }));
                            idx.sort_unstable();
                            out.push(idx);
                        }
                    }
                }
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
    //
    // Issue #434: a Laplace fit's closure alternates a few shapes within one subject (the
    // joint pass's coordinate, the moving basis's composed coordinate, the factored pass's own),
    // and a single slot rebuilt the set at every switch. The cache keeps the last
    // `INDEX_CACHE_SLOTS` shapes, most recent first: still equality checks, no hashing.
    static ORDER3_CACHE: RefCell<CachedIndices<3>> = const { RefCell::new(Vec::new()) };
    static ORDER4_CACHE: RefCell<CachedIndices<4>> = const { RefCell::new(Vec::new()) };
}

/// How many `(dim, grading)` shapes each order's retained-index cache keeps.
const INDEX_CACHE_SLOTS: usize = 4;

type CachedIndices<const K: usize> = Vec<((usize, Grading), Rc<Vec<[usize; K]>>)>;

/// The retained order-`K` indices of `(dim, grading)` from `cache`, built and kept (most recent
/// first, the oldest of [`INDEX_CACHE_SLOTS`] dropped) where it has none.
fn cached_indices<const K: usize>(
    cache: &RefCell<CachedIndices<K>>,
    dim: usize,
    grading: Grading,
) -> Rc<Vec<[usize; K]>> {
    let mut cache = cache.borrow_mut();
    if let Some(position) = cache.iter().position(|(key, _)| *key == (dim, grading)) {
        if position > 0 {
            let hit = cache.remove(position);
            cache.insert(0, hit);
        }
        return cache[0].1.clone();
    }
    let value: Rc<Vec<[usize; K]>> = Rc::new(
        retained_indices(dim, grading, K)
            .into_iter()
            .map(|idx| std::array::from_fn(|a| idx[a]))
            .collect(),
    );
    cache.truncate(INDEX_CACHE_SLOTS - 1);
    cache.insert(0, ((dim, grading), value.clone()));
    value
}

/// Every retained order-3 canonical multi-index under `grading` — replaces the
/// `for i in 0..n { for j in i..n { for k in j..n {...} } }` nests in `higher_order_dual.rs`.
/// Memoized (the last few `(dim, grading)` used) per thread; see `ORDER3_CACHE`'s comment.
/// Iterate with `for &idx in retained_indices_order3(dim, grading).iter() { ... }`.
pub fn retained_indices_order3(dim: usize, grading: Grading) -> Rc<Vec<[usize; 3]>> {
    ORDER3_CACHE.with(|cache| cached_indices(cache, dim, grading))
}

/// The order-4 sibling of [`retained_indices_order3`].
pub fn retained_indices_order4(dim: usize, grading: Grading) -> Rc<Vec<[usize; 4]>> {
    ORDER4_CACHE.with(|cache| cached_indices(cache, dim, grading))
}

/// A packed read location in a `HigherOrderDual`: the derivative order in the top three bits
/// (0 = value, 1 = `d1`, 2 = dense `d2`, 3 = packed `d3`, 4 = packed `d4`) and the position in
/// that order's flat buffer below. Resolving a slot is a shift and a match; it never sorts,
/// ranks or calls `binomial`.
pub type Slot = u32;

const SLOT_ORDER_SHIFT: u32 = 29;
const SLOT_OFFSET_MASK: u32 = (1 << SLOT_ORDER_SHIFT) - 1;

fn pack_slot(order: usize, offset: usize) -> Slot {
    assert!(
        offset <= SLOT_OFFSET_MASK as usize,
        "product plan slot offset overflow"
    );
    ((order as u32) << SLOT_ORDER_SHIFT) | offset as u32
}

pub fn slot_offset(slot: Slot) -> usize {
    (slot & SLOT_OFFSET_MASK) as usize
}

/// The packed-storage location of the entry at sorted multi-index `sorted` (order 0..=4) of an
/// operand whose `d3`/`d4` tensors carry `grading3`/`grading4` and whose coordinate dimension
/// is `dim`. This is exactly the location `HigherOrderDual`'s own indexing resolves, computed
/// once so a plan can replay it.
fn operand_slot(
    sorted: &[usize],
    dim: usize,
    theta2: usize,
    grading3: Grading,
    grading4: Grading,
) -> Slot {
    match sorted.len() {
        0 => pack_slot(0, 0),
        1 => pack_slot(1, sorted[0]),
        2 => pack_slot(
            2,
            tensor2_offset(sorted[0], sorted[1], dim, theta2)
                .expect("a retained index's sub-pairs are retained"),
        ),
        3 => pack_slot(3, grading3.offset(sorted, dim)),
        4 => pack_slot(4, grading4.offset(sorted, dim)),
        _ => unreachable!("HigherOrderDual only supports orders 0..=4"),
    }
}

/// The identity of one [`LeibnizPlan`]: everything its slot locations depend on. `f`/`g` are
/// the two operands' `d3`/`d4` gradings and `result` is the grading of the tensor written
/// (the effective one, which differs from `f`'s only when a dense literal is multiplied by a
/// graded dual).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeibnizPlanKey {
    pub dim: usize,
    pub order: usize,
    /// The operands' `d2` short-row counts (`Tensor2::theta`, 0 when dense).
    pub f2: usize,
    pub g2: usize,
    pub f3: Grading,
    pub f4: Grading,
    pub g3: Grading,
    pub g4: Grading,
    pub result: Grading,
}

/// Every retained order-`order` (3 or 4) index of the result grading, in the iteration order of
/// `retained_indices_order3/4`, with the slots `leibniz_sum` reads for it. Entry `n` owns
/// `terms[n * stride .. (n + 1) * stride]` (`stride = 2^order`), one `(f_slot, g_slot)` pair per
/// subset mask in ascending mask order, so a plan replays `leibniz_sum`'s arithmetic term for
/// term and in the same order. `out[n]` is where the product is written in the result tensor and
/// `numerator[n]` is the same index's slot in the (possibly differently graded) left operand,
/// which `divide_owned` reads.
#[derive(Debug)]
pub struct LeibnizPlan {
    pub stride: usize,
    pub out: Vec<u32>,
    pub numerator: Vec<u32>,
    pub terms: Vec<(Slot, Slot)>,
}

impl LeibnizPlan {
    fn build(key: LeibnizPlanKey) -> Self {
        let stride = 1usize << key.order;
        let indices: Vec<Vec<usize>> = match key.order {
            3 => retained_indices_order3(key.dim, key.result)
                .iter()
                .map(|idx| idx.to_vec())
                .collect(),
            4 => retained_indices_order4(key.dim, key.result)
                .iter()
                .map(|idx| idx.to_vec())
                .collect(),
            _ => unreachable!("Leibniz plans cover orders 3 and 4"),
        };
        let mut out = Vec::with_capacity(indices.len());
        let mut numerator = Vec::with_capacity(indices.len());
        let mut terms = Vec::with_capacity(indices.len() * stride);
        for idx in &indices {
            let own = if key.order == 3 { key.f3 } else { key.f4 };
            out.push(key.result.offset(idx, key.dim) as u32);
            numerator.push(own.offset(idx, key.dim) as u32);
            for mask in 0..stride {
                let mut f_idx = [0usize; 4];
                let mut f_len = 0;
                let mut g_idx = [0usize; 4];
                let mut g_len = 0;
                for (position, &direction) in idx.iter().enumerate() {
                    if (mask >> position) & 1 == 1 {
                        f_idx[f_len] = direction;
                        f_len += 1;
                    } else {
                        g_idx[g_len] = direction;
                        g_len += 1;
                    }
                }
                terms.push((
                    operand_slot(&f_idx[..f_len], key.dim, key.f2, key.f3, key.f4),
                    operand_slot(&g_idx[..g_len], key.dim, key.g2, key.g3, key.g4),
                ));
            }
        }
        LeibnizPlan {
            stride,
            out,
            numerator,
            terms,
        }
    }
}

/// How many distinct plans of one kind a thread keeps. One `generic_ode` solve alternates
/// between a handful of operand-grading combinations (graded x graded, graded x dense literal,
/// and each at two orders), so the single-slot cache the index lists use would thrash here; a
/// scan over a few entries compares small keys, never hashes.
const PLAN_MEMO_CAPACITY: usize = 8;

/// The plans of one kind a thread has built, least recently used evicted. The one memo every
/// plan kind goes through. A hit stamps the entry and moves nothing: a product asks for its
/// order-4 and its order-3 plan in turn, so a memo that reordered its entries on a hit would
/// shift them on every product.
struct PlanMemo<K, P> {
    clock: u64,
    entries: Vec<(K, u64, Rc<P>)>,
}

impl<K: PartialEq + Copy, P> PlanMemo<K, P> {
    const fn new() -> Self {
        PlanMemo {
            clock: 0,
            entries: Vec::new(),
        }
    }

    fn get(&mut self, key: K, build: impl FnOnce(K) -> P) -> Rc<P> {
        self.clock += 1;
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.0 == key) {
            entry.1 = self.clock;
            return entry.2.clone();
        }
        let plan = Rc::new(build(key));
        if self.entries.len() == PLAN_MEMO_CAPACITY {
            let oldest = (0..self.entries.len())
                .min_by_key(|&position| self.entries[position].1)
                .expect("a full memo holds entries");
            self.entries.swap_remove(oldest);
        }
        self.entries.push((key, self.clock, plan.clone()));
        plan
    }
}

thread_local! {
    static LEIBNIZ_MEMO: RefCell<PlanMemo<LeibnizPlanKey, LeibnizPlan>> =
        const { RefCell::new(PlanMemo::new()) };
    static COMPOSE_MEMO: RefCell<PlanMemo<ComposePlanKey, ComposePlan>> =
        const { RefCell::new(PlanMemo::new()) };
    static SUM_MEMO: RefCell<PlanMemo<SumPlanKey, SumPlan>> =
        const { RefCell::new(PlanMemo::new()) };
}

/// The memoized [`LeibnizPlan`] for `key`, built on first use. Per-thread, so it cannot affect
/// cross-thread bitwise invariance.
pub fn leibniz_plan(key: LeibnizPlanKey) -> Rc<LeibnizPlan> {
    LEIBNIZ_MEMO.with(|memo| memo.borrow_mut().get(key, LeibnizPlan::build))
}

/// The identity of one [`ComposePlan`]: a scalar composition reads and writes the retained
/// order-`order` (3 or 4) slots of one dual, plus (at order 4) four sub-triples of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposePlanKey {
    pub dim: usize,
    pub order: usize,
    pub g3: Grading,
    pub g4: Grading,
}

/// Packed offsets for `compose_scalar_owned`, one entry per retained index in
/// `retained_indices_order{3,4}` order: `own[n]` is the index's slot in the order-`order`
/// tensor and, at order 4 only, `triples[n]` the `d3` slots of its sub-triples
/// `[ijk, ijl, ikl, jkl]` (all retained, by the down-set property).
#[derive(Debug)]
pub struct ComposePlan {
    pub own: Vec<u32>,
    pub triples: Vec<[u32; 4]>,
}

impl ComposePlan {
    fn build(key: ComposePlanKey) -> Self {
        match key.order {
            3 => ComposePlan {
                own: retained_indices_order3(key.dim, key.g3)
                    .iter()
                    .map(|idx| key.g3.offset(idx, key.dim) as u32)
                    .collect(),
                triples: Vec::new(),
            },
            4 => {
                let indices = retained_indices_order4(key.dim, key.g4);
                let mut own = Vec::with_capacity(indices.len());
                let mut triples = Vec::with_capacity(indices.len());
                for &[i, j, k, l] in indices.iter() {
                    own.push(key.g4.offset(&[i, j, k, l], key.dim) as u32);
                    let at = |t: [usize; 3]| key.g3.offset(&t, key.dim) as u32;
                    triples.push([at([i, j, k]), at([i, j, l]), at([i, k, l]), at([j, k, l])]);
                }
                ComposePlan { own, triples }
            }
            _ => unreachable!("compose plans cover orders 3 and 4"),
        }
    }
}

/// The memoized [`ComposePlan`] for `key` (the memo of [`leibniz_plan`]).
pub fn compose_plan(key: ComposePlanKey) -> Rc<ComposePlan> {
    COMPOSE_MEMO.with(|memo| memo.borrow_mut().get(key, ComposePlan::build))
}

/// The identity of one [`DenseOffsets`]: an order-`order` (3 or 4) tensor over `dim`
/// coordinates under `grading`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseOffsetsKey {
    pub dim: usize,
    pub order: usize,
    pub grading: Grading,
}

/// For every index tuple over `[0, dim)^order` in row-major order, the packed offset
/// `Tensor3`/`Tensor4` indexing resolves it to (the tuple sorted), or [`DenseOffsets::DROPPED`]
/// where the grading does not retain it (issue #434): a reader of many tuples finds each slot
/// with one load where indexing sorts the tuple and sums binomials.
#[derive(Debug)]
pub struct DenseOffsets {
    pub offsets: Vec<u32>,
}

impl DenseOffsets {
    /// The entry of a tuple the grading drops.
    pub const DROPPED: u32 = u32::MAX;

    fn build(key: DenseOffsetsKey) -> Self {
        let DenseOffsetsKey {
            dim,
            order,
            grading,
        } = key;
        assert!(
            order == 3 || order == 4,
            "dense offsets cover orders 3 and 4"
        );
        let len = dim.pow(order as u32);
        let mut offsets = Vec::with_capacity(len);
        let mut tuple = [0usize; 4];
        for flat in 0..len {
            let mut rest = flat;
            for position in (0..order).rev() {
                tuple[position] = rest % dim;
                rest /= dim;
            }
            let mut sorted = tuple;
            sorted[..order].sort_unstable();
            let sorted = &sorted[..order];
            offsets.push(if grading.retains_sorted(sorted) {
                grading.offset(sorted, dim) as u32
            } else {
                Self::DROPPED
            });
        }
        DenseOffsets { offsets }
    }
}

thread_local! {
    static DENSE_OFFSETS_MEMO: RefCell<PlanMemo<DenseOffsetsKey, DenseOffsets>> =
        const { RefCell::new(PlanMemo::new()) };
}

/// The memoized [`DenseOffsets`] for `key` (the memo of [`leibniz_plan`]).
pub fn dense_offsets(key: DenseOffsetsKey) -> Rc<DenseOffsets> {
    DENSE_OFFSETS_MEMO.with(|memo| memo.borrow_mut().get(key, DenseOffsets::build))
}

/// The identity of one [`SumPlan`]: the gradings of the two tensors a sum or difference reads
/// and of the tensor it writes, at one order (3 or 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SumPlanKey {
    pub dim: usize,
    pub order: usize,
    pub left: Grading,
    pub right: Grading,
    pub result: Grading,
}

/// Packed offsets for the sum or difference of two tensors whose gradings differ, one entry per
/// retained index of the result grading in `retained_indices_order{3,4}` order: where the entry
/// is written and where each operand holds it. Two tensors of the same grading need no plan (a
/// slot-for-slot zip is the same sum); this covers a dense literal meeting a graded dual.
#[derive(Debug)]
pub struct SumPlan {
    pub out: Vec<u32>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
}

impl SumPlan {
    fn build(key: SumPlanKey) -> Self {
        let indices: Vec<Vec<usize>> = match key.order {
            3 => retained_indices_order3(key.dim, key.result)
                .iter()
                .map(|idx| idx.to_vec())
                .collect(),
            4 => retained_indices_order4(key.dim, key.result)
                .iter()
                .map(|idx| idx.to_vec())
                .collect(),
            _ => unreachable!("sum plans cover orders 3 and 4"),
        };
        let at = |grading: Grading| -> Vec<u32> {
            indices
                .iter()
                .map(|idx| grading.offset(idx, key.dim) as u32)
                .collect()
        };
        SumPlan {
            out: at(key.result),
            left: at(key.left),
            right: at(key.right),
        }
    }
}

/// The memoized [`SumPlan`] for `key` (the memo of [`leibniz_plan`]).
pub fn sum_plan(key: SumPlanKey) -> Rc<SumPlan> {
    SUM_MEMO.with(|memo| memo.borrow_mut().get(key, SumPlan::build))
}

/// `left[i] <- op(left[i], right[i])` for every index `i` that `result` retains, over the packed
/// storage of two order-`order` tensors. The one place a sum or difference of two tensors is
/// formed, whatever their gradings: the same grading is a slot-for-slot zip, and two different
/// ones replay a [`SumPlan`], so no entry resolves an index. Returns the result's storage when it
/// is not laid out as `left` is, and writes `left` in place otherwise.
fn combine_packed<S: LaneScalar>(
    dim: usize,
    order: usize,
    (left_grading, left): (Grading, &mut [S]),
    (right_grading, right): (Grading, &[S]),
    result: Grading,
    op: impl Fn(S, S) -> S,
) -> Option<Vec<S>> {
    if left_grading == right_grading {
        for (left, right) in left.iter_mut().zip(right) {
            *left = op(*left, *right);
        }
        return None;
    }
    let plan = sum_plan(SumPlanKey {
        dim,
        order,
        left: left_grading,
        right: right_grading,
        result,
    });
    if left_grading == result {
        for (&out, &right_slot) in plan.out.iter().zip(&plan.right) {
            left[out as usize] = op(left[out as usize], right[right_slot as usize]);
        }
        return None;
    }
    let mut data = vec![S::splat(0.0); result.packed_len(dim, order)];
    for ((&out, &left_slot), &right_slot) in plan.out.iter().zip(&plan.left).zip(&plan.right) {
        data[out as usize] = op(left[left_slot as usize], right[right_slot as usize]);
    }
    Some(data)
}

impl<S: LaneScalar> Tensor2<S> {
    pub fn zeros(dim: usize) -> Self {
        Tensor2 {
            data: vec![S::splat(0.0); dim * dim],
            dim,
            theta: 0,
        }
    }

    /// An all-zero tensor whose leading `theta` rows are short (`theta = 0` is [`Self::zeros`]).
    pub fn zeros_theta_linear(dim: usize, theta: usize) -> Self {
        assert!(theta <= dim, "more theta-typed rows than coordinates");
        Tensor2 {
            data: vec![S::splat(0.0); dim * dim - theta * theta],
            dim,
            theta,
        }
    }

    pub fn from_flat(data: Vec<S>, dim: usize) -> Self {
        Self::from_flat_theta_linear(data, dim, 0)
    }

    /// [`Self::from_flat`] for a tensor whose leading `theta` rows are short.
    pub fn from_flat_theta_linear(data: Vec<S>, dim: usize, theta: usize) -> Self {
        debug_assert_eq!(
            data.len(),
            dim * dim - theta * theta,
            "Tensor2::from_flat length mismatch"
        );
        Tensor2 { data, dim, theta }
    }

    /// How many leading rows are short (0 for a dense tensor).
    pub fn theta(&self) -> usize {
        self.theta
    }

    /// Whether every slot is stored.
    pub fn is_dense(&self) -> bool {
        self.theta == 0
    }

    /// Whether entry `(i, j)` is stored.
    #[inline]
    pub fn retains(&self, i: usize, j: usize) -> bool {
        i >= self.theta || j >= self.theta
    }

    /// The first column `j >= i` row `i` stores: a short row starts at its eta columns.
    #[inline]
    pub fn first_column_from(&self, i: usize) -> usize {
        if i < self.theta {
            self.theta.max(i)
        } else {
            i
        }
    }

    /// Entry `(i, j)`, zero where the slot is dropped.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> S {
        match tensor2_offset(i, j, self.dim, self.theta) {
            Some(offset) => self.data[offset],
            None => S::splat(0.0),
        }
    }

    /// Writes `value` at `(i, j)` and `(j, i)`. Panics where the slot is dropped.
    #[inline]
    pub fn set_symmetric(&mut self, i: usize, j: usize, value: S) {
        let at = |a, b| {
            tensor2_offset(a, b, self.dim, self.theta)
                .expect("a theta-linear Tensor2 drops every slot with two theta-typed indices")
        };
        let (ij, ji) = (at(i, j), at(j, i));
        self.data[ij] = value;
        self.data[ji] = value;
    }

    /// Every entry is finite, in every lane.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite().all())
    }

    /// The lanes in which every entry satisfies `holds`.
    pub fn lanes_where(&self, holds: impl Fn(S) -> S::Mask) -> S::Mask {
        self.data
            .iter()
            .fold(S::Mask::splat(true), |lanes, &entry| {
                lanes.and(holds(entry))
            })
    }

    /// Overwrites this tensor with `other`'s entries when both have the same shape, reusing this
    /// tensor's storage; returns `false` (leaving `self` untouched) otherwise.
    pub fn copy_from_same_shape(&mut self, other: &Self) -> bool {
        if self.dim != other.dim || self.theta != other.theta {
            return false;
        }
        self.data.copy_from_slice(&other.data);
        true
    }

    /// `self <- op(self, other)` at every slot the `result` layout (`theta` short rows) stores.
    /// Two tensors of one layout are zipped slot for slot; a dense literal meeting a theta-linear
    /// tensor holds zeros at the dropped slots by construction, which are dropped.
    pub fn combine_with(&mut self, other: &Self, result: usize, op: impl Fn(S, S) -> S) {
        debug_assert_eq!(self.dim, other.dim);
        if self.theta == other.theta {
            for (left, right) in self.data.iter_mut().zip(&other.data) {
                *left = op(*left, *right);
            }
            return;
        }
        let dim = self.dim;
        let mut out = Tensor2::zeros_theta_linear(dim, result);
        for i in 0..dim {
            for j in out.first_row_column(i)..dim {
                let at = tensor2_offset(i, j, dim, result).expect("a stored slot");
                out.data[at] = op(self.get(i, j), other.get(i, j));
            }
        }
        *self = out;
    }

    /// The first column row `i` stores.
    #[inline]
    fn first_row_column(&self, i: usize) -> usize {
        if i < self.theta {
            self.theta
        } else {
            0
        }
    }

    pub fn as_flat_slice(&self) -> &[S] {
        &self.data
    }

    pub fn as_flat_mut_slice(&mut self) -> &mut [S] {
        &mut self.data
    }
}

/// Row `i`, every column, of a dense tensor or an eta row of a theta-linear one. A theta-typed
/// row of a theta-linear tensor is not a full row: it panics, and its entries are read with
/// [`Tensor2::get`].
impl<S> Index<usize> for Tensor2<S> {
    type Output = [S];

    fn index(&self, i: usize) -> &[S] {
        assert!(
            i >= self.theta,
            "row {i} of a theta-linear Tensor2 holds only its eta columns; read it with `get`"
        );
        let start = self.theta * (self.dim - self.theta) + (i - self.theta) * self.dim;
        &self.data[start..start + self.dim]
    }
}

impl<S> IndexMut<usize> for Tensor2<S> {
    fn index_mut(&mut self, i: usize) -> &mut [S] {
        assert!(
            i >= self.theta,
            "row {i} of a theta-linear Tensor2 holds only its eta columns; write it with `set_symmetric`"
        );
        let start = self.theta * (self.dim - self.theta) + (i - self.theta) * self.dim;
        &mut self.data[start..start + self.dim]
    }
}

impl<S: LaneScalar> Tensor3<S> {
    pub fn zeros(dim: usize, grading: Grading) -> Self {
        Tensor3 {
            data: vec![S::splat(0.0); grading.packed_len(dim, 3)],
            dim,
            grading,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class that `grading` keeps.
    pub fn from_flat(data: Vec<S>, dim: usize, grading: Grading) -> Self {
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

    /// `self <- op(self, other)` entry by entry over the slots `result` retains, leaving `self`
    /// graded as `result` (see [`combine_packed`]). `result` must retain only slots both
    /// tensors hold.
    pub fn combine_with(&mut self, other: &Self, result: Grading, op: impl Fn(S, S) -> S) {
        // Two tensors of one grading are zipped whatever their lengths, as they always were (an
        // operand below this order carries an empty tensor).
        assert!(
            self.grading == other.grading || self.dim == other.dim,
            "Tensor3::combine_with dimension mismatch"
        );
        if let Some(data) = combine_packed(
            self.dim,
            3,
            (self.grading, &mut self.data),
            (other.grading, &other.data),
            result,
            op,
        ) {
            self.data = data;
            self.grading = result;
        }
    }

    pub fn from_packed(data: Vec<S>, dim: usize, grading: Grading) -> Self {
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

    /// The coordinate dimension this tensor was built for (zero for the empty tensor a carrier
    /// below this order holds).
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn as_packed_slice(&self) -> &[S] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [S] {
        &mut self.data
    }

    /// Every entry is finite, in every lane.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite().all())
    }

    /// The lanes in which every entry satisfies `holds`.
    pub fn lanes_where(&self, holds: impl Fn(S) -> S::Mask) -> S::Mask {
        self.data
            .iter()
            .fold(S::Mask::splat(true), |lanes, &entry| {
                lanes.and(holds(entry))
            })
    }

    pub fn grading(&self) -> Grading {
        self.grading
    }

    /// Overwrites this tensor with `other`'s entries when both have the same dimension and
    /// grading, reusing this tensor's storage; returns `false` (leaving `self` untouched)
    /// otherwise.
    pub fn copy_from_same_shape(&mut self, other: &Self) -> bool {
        if self.dim != other.dim || self.grading != other.grading {
            return false;
        }
        self.data.copy_from_slice(&other.data);
        true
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

impl<S: LaneScalar> Index<[usize; 3]> for Tensor3<S> {
    type Output = S;

    fn index(&self, idx: [usize; 3]) -> &S {
        &self.data[self.offset(idx)]
    }
}

impl<S: LaneScalar> IndexMut<[usize; 3]> for Tensor3<S> {
    fn index_mut(&mut self, idx: [usize; 3]) -> &mut S {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

impl<S: LaneScalar> Tensor4<S> {
    pub fn zeros(dim: usize, grading: Grading) -> Self {
        Tensor4 {
            data: vec![S::splat(0.0); grading.packed_len(dim, 4)],
            dim,
            grading,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class that `grading` keeps.
    pub fn from_flat(data: Vec<S>, dim: usize, grading: Grading) -> Self {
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

    /// `self <- op(self, other)` entry by entry over the slots `result` retains, leaving `self`
    /// graded as `result` (see [`combine_packed`]). `result` must retain only slots both
    /// tensors hold.
    pub fn combine_with(&mut self, other: &Self, result: Grading, op: impl Fn(S, S) -> S) {
        // Two tensors of one grading are zipped whatever their lengths, as they always were (an
        // operand below this order carries an empty tensor).
        assert!(
            self.grading == other.grading || self.dim == other.dim,
            "Tensor4::combine_with dimension mismatch"
        );
        if let Some(data) = combine_packed(
            self.dim,
            4,
            (self.grading, &mut self.data),
            (other.grading, &other.data),
            result,
            op,
        ) {
            self.data = data;
            self.grading = result;
        }
    }

    pub fn from_packed(data: Vec<S>, dim: usize, grading: Grading) -> Self {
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

    /// The coordinate dimension this tensor was built for (zero for the empty tensor a carrier
    /// below this order holds).
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn as_packed_slice(&self) -> &[S] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [S] {
        &mut self.data
    }

    /// Every entry is finite, in every lane.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite().all())
    }

    /// The lanes in which every entry satisfies `holds`.
    pub fn lanes_where(&self, holds: impl Fn(S) -> S::Mask) -> S::Mask {
        self.data
            .iter()
            .fold(S::Mask::splat(true), |lanes, &entry| {
                lanes.and(holds(entry))
            })
    }

    pub fn grading(&self) -> Grading {
        self.grading
    }

    /// Overwrites this tensor with `other`'s entries when both have the same dimension and
    /// grading, reusing this tensor's storage; returns `false` (leaving `self` untouched)
    /// otherwise.
    pub fn copy_from_same_shape(&mut self, other: &Self) -> bool {
        if self.dim != other.dim || self.grading != other.grading {
            return false;
        }
        self.data.copy_from_slice(&other.data);
        true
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

impl<S: LaneScalar> Index<[usize; 4]> for Tensor4<S> {
    type Output = S;

    fn index(&self, idx: [usize; 4]) -> &S {
        &self.data[self.offset(idx)]
    }
}

impl<S: LaneScalar> IndexMut<[usize; 4]> for Tensor4<S> {
    fn index_mut(&mut self, idx: [usize; 4]) -> &mut S {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repeated key is served by the plan built for it, and a full memo gives up the key used
    /// longest ago. Key 0 is the first inserted and then the most recently used, so a memo that
    /// evicted in insertion order would rebuild it.
    #[test]
    fn a_plan_memo_builds_once_per_key_and_evicts_the_least_recently_used() {
        let mut memo: PlanMemo<usize, usize> = PlanMemo::new();
        let builds = std::cell::Cell::new(0);
        let mut get = |key: usize| {
            memo.get(key, |key| {
                builds.set(builds.get() + 1);
                key * 10
            })
        };
        let first: Vec<_> = (0..PLAN_MEMO_CAPACITY).map(&mut get).collect();
        for (key, plan) in first.iter().enumerate() {
            assert_eq!(**plan, key * 10);
            assert!(Rc::ptr_eq(plan, &get(key)));
        }
        assert_eq!(builds.get(), PLAN_MEMO_CAPACITY);
        get(0);
        get(100);
        assert_eq!(builds.get(), PLAN_MEMO_CAPACITY + 1);
        assert!(Rc::ptr_eq(&first[0], &get(0)));
        assert_eq!(builds.get(), PLAN_MEMO_CAPACITY + 1);
        assert!(!Rc::ptr_eq(&first[1], &get(1)));
        assert_eq!(builds.get(), PLAN_MEMO_CAPACITY + 2);
    }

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
        assert_eq!(Tensor3::<f64>::zeros(6, grading).packed_len(), 36);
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
        let t = Tensor3::<f64>::zeros(5, Grading::hessian(3));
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
        let t = Tensor3::<f64>::zeros(5, Grading::hessian(3));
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

    // theta_count=2, shared_eta=1 (raw index 2), block_width=2, block_count=3 (raw indices
    // 3..9, i.e. block 0 = {3,4}, block 1 = {5,6}, block 2 = {7,8}), direction_columns=1 (raw
    // index 9). dim = 10.
    fn occasion_fixture_grading() -> Grading {
        Grading::occasion_block_gradient(2, 1, 2, 3, 1)
    }

    #[test]
    fn occasion_block_gradient_retains_wildcard_and_same_block_but_drops_cross_block() {
        let g = occasion_fixture_grading();
        // All wildcard (shared eta + direction column), 0 theta-typed: retained.
        assert!(g.retains_sorted(&[2, 2, 9]));
        // One theta-typed plus two entries from the same block: retained (theta-degree 1).
        assert!(g.retains_sorted(&[0, 3, 4]));
        // Wildcard mixed with a single block: retained.
        assert!(g.retains_sorted(&[2, 3, 9]));
        // Two different blocks in the same slot: dropped regardless of theta-degree.
        assert!(!g.retains_sorted(&[3, 5, 9]));
        assert!(!g.retains_sorted(&[0, 4, 6]));
        // Theta-degree still capped at 1, exactly as plain `gradient`.
        assert!(!g.retains_sorted(&[0, 1, 3]));
    }

    #[test]
    fn occasion_block_gradient_matches_a_brute_force_filter_of_all_canonical_tuples() {
        let dim = 10;
        let grading = occasion_fixture_grading();
        for order in [3, 4] {
            let mut expected: Vec<Vec<usize>> = canonical_tuples(dim, order)
                .into_iter()
                .filter(|idx| grading.retains_sorted(idx))
                .collect();
            let mut actual: Vec<Vec<usize>> = retained_indices(dim, grading, order);
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected, "order={order}");
        }
    }

    #[test]
    fn occasion_block_gradient_packed_len_matches_hand_computed_multiset_formula() {
        // w = shared_eta + direction_columns = 2, r = block_width = 2, K = block_count = 3.
        // Order 3, cap 1: g in {0,1}.
        //   g=0: eta_retained(3) = multiset_len(2,3) + 3*(multiset_len(4,3)-multiset_len(2,3))
        //                        = 4 + 3*(20-4) = 4 + 48 = 52
        //   g=1: multiset_len(2,1)*eta_retained(2), eta_retained(2)=multiset_len(2,2)+3*(multiset_len(4,2)-multiset_len(2,2))
        //                        = 3 + 3*(10-3) = 3+21 = 24; times multiset_len(2,1)=2 -> 48
        // total = 52 + 48 = 100
        let grading = occasion_fixture_grading();
        assert_eq!(Tensor3::<f64>::zeros(10, grading).packed_len(), 100);
    }

    #[test]
    fn occasion_block_gradient_round_trips_every_retained_index() {
        let dim = 10;
        let grading = occasion_fixture_grading();
        let mut t3 = Tensor3::zeros(dim, grading);
        for (n, &idx) in retained_indices_order3(dim, grading).iter().enumerate() {
            t3[idx] = n as f64 + 0.5;
        }
        for (n, &idx) in retained_indices_order3(dim, grading).iter().enumerate() {
            assert_eq!(t3[idx], n as f64 + 0.5, "{idx:?}");
        }
        let mut t4 = Tensor4::zeros(dim, grading);
        for (n, &idx) in retained_indices_order4(dim, grading).iter().enumerate() {
            t4[idx] = n as f64 + 0.5;
        }
        for (n, &idx) in retained_indices_order4(dim, grading).iter().enumerate() {
            assert_eq!(t4[idx], n as f64 + 0.5, "{idx:?}");
        }
    }

    #[test]
    fn occasion_block_gradient_read_of_a_cross_block_slot_panics_instead_of_aliasing() {
        // Regression: `offset()` used to only assert the theta-degree cap, so a genuinely
        // cross-block index (dropped by `retains_sorted`) silently computed *some* in-bounds
        // offset rather than panicking -- aliasing onto another slot's storage and returning that
        // slot's value instead of failing loudly. This exact shape (two different kappa blocks
        // plus a wildcard direction column) is what
        // `conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse`'s
        // final readout must guard with `retains` before indexing.
        let dim = 10;
        let grading = occasion_fixture_grading();
        assert!(
            !grading.retains_sorted(&[3, 5, 9]),
            "block 0 vs block 1: must be dropped"
        );
        let t = Tensor3::<f64>::zeros(dim, grading);
        let result = catch_unwind_silently(std::panic::AssertUnwindSafe(|| t[[3, 5, 9]]));
        assert!(
            result.is_err(),
            "reading a cross-block slot must panic, not alias"
        );
    }

    #[test]
    fn occasion_block_gradient_with_zero_blocks_matches_plain_gradient() {
        // block_count=0 must degenerate exactly to `Grading::gradient` over the remaining
        // (wildcard-only) width.
        let dim = 6;
        let plain = Grading::gradient(2);
        let degenerate = Grading::occasion_block_gradient(2, 4, 2, 0, 0);
        for order in [3, 4] {
            assert_eq!(
                plain.packed_len(dim, order),
                degenerate.packed_len(dim, order),
                "order={order}"
            );
            let mut expected: Vec<Vec<usize>> = retained_indices(dim, plain, order);
            let mut actual: Vec<Vec<usize>> = retained_indices(dim, degenerate, order);
            expected.sort();
            actual.sort();
            assert_eq!(actual, expected, "order={order}");
        }
    }
}
