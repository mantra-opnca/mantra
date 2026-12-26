//! Fourth-order forward-mode dual number (`HigherOrderDual`), the issue #27 extension of
//! `SecondOrderDual`'s "hyper-dual number" contract. Rather than hand-deriving one closed-form
//! propagation formula per operator per order (which `SecondOrderDual`'s second-order rules do,
//! and which becomes rapidly more error-prone at third/fourth order — a multiply's fourth-order
//! rule alone has dozens of product-rule terms if written out by hand), every propagation rule
//! here is an instance of exactly two well-known combinatorial identities:
//!
//! 1. **The generalized (multivariate) Leibniz product rule**: for `h = f*g`, the mixed partial
//!    derivative along a list of directions `idx = [i_0, .., i_{k-1}]` is
//!    `sum over subsets S of positions {0..k}` of `(d^|S| f at idx[S]) * (d^(k-|S|) g at
//!    idx[complement(S)])`. This is the ordinary two-term product rule applied one derivative at
//!    a time, generalized; [`leibniz_sum`] implements it directly by enumerating the (at most
//!    `2^4 = 16`) subsets.
//! 2. **Faà di Bruno composition**: for `h = phi(f)` where `phi` is a scalar
//!    function whose own derivative sequence `[phi(x0), phi'(x0), phi''(x0), ...]` at the base
//!    point is known in closed form, `dh/dx_{i0} = phi'(f) * df/dx_{i0}` lets every higher mixed
//!    partial of `h` be written as sums over set partitions. [`compose_scalar_owned`] implements
//!    the order-at-most-four expansion once, overwriting an owned input from highest derivative
//!    order to lowest without allocating scratch tensors; `exp`, `log`, `sin`, `cos`, `asin`, `atan`, `sqrt`,
//!    `abs`, `lgamma`, and `digamma` are each just a 5-element derivative-sequence closed form fed
//!    into it (the `sin_outer`/`cos_outer`/etc. functions in `crate::lib`, shared with
//!    `ForwardValue`/`SecondOrderDual` so each closed form is derived once, not per type). The
//!    grammar's other new operators (`tan`, hyperbolic/inverse-hyperbolic, `logit`, `expit`,
//!    `pow`, `softplus`, `relu`, `negate`) are pure compositions of these plus arithmetic and need
//!    no new closed form at all — see `docs/model-ir.md`. `standard_normal_cdf` remains an
//!    inherent method, not part of the `DualNumber` trait, since the expression grammar has no use
//!    for it.
//!
//! `divide_owned` differentiates `h*g=f` order-by-order in place; `reciprocal_owned` is the scalar
//! composition with `phi(x)=1/x`.
//!
//! `d2` remains dense, while `d3` and `d4` store only non-decreasing multi-indices, respectively
//! `binomial(n+2,3)` and `binomial(n+3,4)` entries. Tuple indexing canonicalizes permutations, so
//! the public exact-symmetric tensor contract is unchanged. This substantially extends the useful
//! dimension range but remains combinatorial and is not a neural-scale derivative strategy; see
//! `validation/profiling/README.md` for measured timings and exact capacity-planning byte counts.

use mantra_types::math;
use mantra_types::Result;

// `JetAlgebra` is named by path below and not imported: it shares method names with `DualNumber`.
use crate::lanes::{F64x, LaneMask, LaneScalar};

use crate::{
    abs_outer, asin_outer, atan_outer, cos_outer, digamma_outer, lgamma_outer, sin_outer,
    special_unary_outer, sqrt_outer,
    tensor::{
        compose_plan, leibniz_plan, retained_indices_order3, retained_indices_order4, slot_offset,
        ComposePlanKey, Grading, LeibnizPlanKey, Slot,
    },
    DualNumber, SpecialUnary, Tensor2, Tensor3, Tensor4,
};

/// Which slots of a fresh `HigherOrderDual`'s `d3`/`d4` are retained (issue #119, "theta-graded
/// jets"). An exhaustive grep of every `.d3[`/`.d4[` *read* site in the workspace shows no
/// consumer ever indexes a slot with more than 2 theta-typed entries on the Hessian/IFT path, or
/// more than 1 on the adjoint-gradient path (which never reads `d4` at all) — the rest of a dense
/// fourth-order tensor is computed, integrated through `generic_ode`'s BDF solver at real cost,
/// and never read. `theta_count` (how many of a dual's leading coordinates are theta-typed, as
/// opposed to eta-typed) is supplied by the caller: `mantra-model`/`mantra-engine`'s tensor code
/// never assumes a layout, since two different layouts exist in production (the ODE/structural
/// carrier `[fixed_log; eta]`, `theta_count = p`, and the widened NLL carrier
/// `[fixed_log; residual_log; eta]`, `theta_count = p + r`).
///
/// The rule is safe because the retained set is a **down-set** under sub-multi-index: dropping to
/// a stricter, non-increasing cap as order increases means every propagation rule below
/// (`leibniz_sum`, and the loops in `multiply_owned`/`compose_scalar_owned`/`divide_owned`) reads
/// only sub-multi-indices of the slot it writes, so if a write is retained, every read it needs is
/// retained too — truncation is a ring homomorphism, and no dropped slot is ever needed by a
/// retained one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GradingPolicy {
    /// No slot dropped — needed by every finite-difference oracle sweep that checks *every*
    /// `d3`/`d4` entry, since those sweeps are the correctness backstop for orders 3-4 and must
    /// not be limited to the slots production happens to read.
    Dense,
    /// Retains at most 2 theta-typed indices per slot at every order — the Hessian/IFT path.
    Hessian,
    /// Retains at most 1 theta-typed index at order 3 and never builds `d4` at all (mirrors
    /// `max_order < 4`'s existing zero-dimensional convention) — the adjoint-gradient path.
    Gradient,
    /// As `Gradient`, and `d2` drops its theta-by-theta block too (issue #103): every retained
    /// slot at every order has at most one theta-typed index, so a carrier over `p` theta-typed
    /// and `q` eta-typed coordinates stores `O(p q^2)` entries, not `O(p^2)`. The adjoint gradient
    /// reads no slot with two theta-typed indices, so its value is `Gradient`'s; the network
    /// forward route runs on it, where a carrier over every weight would otherwise hold a dense
    /// `p x p` block per scalar.
    ThetaLinear,
    /// Retains at most 1 theta-typed index at **both** order 3 and order 4 — the exact Laplace
    /// Hessian-vector-product path (issue #129 research question 3). The caller appends one
    /// trailing *eta-typed* direction column carrying a fixed/residual tangent `v`, so a slot such
    /// as `(eta, eta, theta_c, direction)` has theta-degree 1 and is retained, while the
    /// `(eta, eta, theta_a, theta_b)` slots the dense Hessian needs (theta-degree 2) are not.
    HessianVector,
    /// Issue #52 Stage 4 Gate A round 2: as `HessianVector` (at most 1 theta-typed index, at both
    /// order 3 and 4), plus an occasion-block-aware eta cap —
    /// `Grading::occasion_block_gradient`'s "at most one occasion block per slot" rule. Built for
    /// the occasion-aware log-determinant-gradient contraction, where the plain `HessianVector`
    /// grading's eta-typed block (subject eta, every occasion's kappa, and the direction column)
    /// stays fully dense over the whole `q + K*r` latent width regardless of how the theta
    /// direction is seeded — this caps that instead, at the cost of being an **approximation**
    /// (it drops third-order carry-over sensitivity across an occasion switch; see
    /// `crate::tensor::Grading::occasion_block_gradient`'s doc comment, and
    /// `mantra_engine::occasion_execution::DerivativeScope::Truncated`'s doc for the accepted
    /// second-order precedent this generalizes).
    OccasionBlockGradient {
        /// Width of the eta block shared across all occasions (the subject-level random effects).
        shared_eta: usize,
        /// Width of one occasion's own kappa block.
        block_width: usize,
        /// Number of occasion blocks (`K`).
        block_count: usize,
        /// Width of the trailing wildcard direction column(s) appended after the last block.
        direction_columns: usize,
    },
}

impl GradingPolicy {
    /// The `Tensor3` grading this policy implies at a given `theta_count`. `pub` (issue #52 Stage
    /// 4 Gate A round 2) so a caller building a dual with `embed_graded` rather than through
    /// `constant_through_order_graded`/`seeded_coordinate_through_order` can compute the exact
    /// same grading those do, without duplicating this match.
    pub fn tensor3_grading(self, theta_count: usize) -> Grading {
        match self {
            GradingPolicy::Dense => Grading::dense(),
            GradingPolicy::Hessian => Grading::hessian(theta_count),
            GradingPolicy::Gradient | GradingPolicy::ThetaLinear | GradingPolicy::HessianVector => {
                Grading::gradient(theta_count)
            }
            GradingPolicy::OccasionBlockGradient {
                shared_eta,
                block_width,
                block_count,
                direction_columns,
            } => Grading::occasion_block_gradient(
                theta_count,
                shared_eta,
                block_width,
                block_count,
                direction_columns,
            ),
        }
    }

    /// How many leading rows of `d2` this policy keeps short at a given `theta_count`
    /// ([`Tensor2::theta`]): `theta_count` under `ThetaLinear`, 0 (dense) under every other.
    pub fn tensor2_theta(self, theta_count: usize) -> usize {
        match self {
            GradingPolicy::ThetaLinear => theta_count,
            GradingPolicy::Dense
            | GradingPolicy::Hessian
            | GradingPolicy::Gradient
            | GradingPolicy::HessianVector
            | GradingPolicy::OccasionBlockGradient { .. } => 0,
        }
    }

    /// The number of entries a carrier of `dimension` coordinates holds through `max_order` under
    /// this policy at `theta_count` (its value, `d1`, `d2`, and `d3`/`d4` as graded), without
    /// building one: what a caller sizing a pass before it runs reads (issue #103).
    pub fn carrier_entries(self, dimension: usize, max_order: u8, theta_count: usize) -> usize {
        let theta2 = self.tensor2_theta(theta_count);
        let d2 = dimension * dimension - theta2 * theta2.min(dimension);
        let d3 = if max_order >= 3 {
            self.tensor3_grading(theta_count).packed_len(dimension, 3)
        } else {
            0
        };
        let d4 = if max_order >= 4 {
            self.tensor4_grading(theta_count).packed_len(dimension, 4)
        } else {
            0
        };
        1 + dimension + d2 + d3 + d4
    }

    /// The `Tensor4` sibling of [`Self::tensor3_grading`].
    pub fn tensor4_grading(self, theta_count: usize) -> Grading {
        match self {
            GradingPolicy::Dense => Grading::dense(),
            GradingPolicy::Hessian => Grading::hessian(theta_count),
            // Never read: the Gradient policy's d4 is always zero-dimensional (max_order < 4).
            GradingPolicy::Gradient | GradingPolicy::ThetaLinear => Grading::dense(),
            GradingPolicy::HessianVector => Grading::gradient(theta_count),
            GradingPolicy::OccasionBlockGradient { .. } => self.tensor3_grading(theta_count),
        }
    }
}

/// A value together with its exact derivative tensors up to fourth order with respect to a
/// declared coordinate vector. `d1[i]` is `d(value)/dx_i`; `d2[i][j]` is `d²(value)/dx_i/dx_j`;
/// `d3`/`d4` continue the pattern. `d2` is dense; `d3`/`d4` are symmetric packed tensors whose
/// tuple index canonicalizes permutations (Clairaut's theorem). See the `tests` module for the
/// symmetry checks that guard the propagation rules below.
#[derive(Debug, Clone, PartialEq)]
pub struct HigherOrderDual<S = f64> {
    pub value: S,
    pub d1: Vec<S>,
    pub d2: Tensor2<S>,
    pub d3: Tensor3<S>,
    pub d4: Tensor4<S>,
    pub max_order: u8,
}

/// The grading a binary arithmetic op's *result* should use: whichever operand isn't
/// `Grading::dense()`, or dense if both are. A dense operand is always compatible with a graded
/// one because every slot dense would drop that the other operand doesn't is, by construction,
/// held by a value with identically zero derivatives at every order (a `DualNumber::constant`
/// literal — the only place a dense operand meets a graded one in this crate) — dropping an
/// always-zero contribution loses no information. Two operands that are both non-dense but
/// disagree on grading is a genuine caller bug (e.g. mixing the ODE-carrier `theta_count` with the
/// widened NLL carrier's), not a case to silently paper over.
fn effective_grading(a: Grading, b: Grading) -> Grading {
    if a == Grading::dense() {
        b
    } else if b == Grading::dense() {
        a
    } else {
        assert_eq!(a, b, "operands have mismatched non-dense grading");
        a
    }
}

thread_local! {
    /// The `(dimension, theta_count)` pairs whose literals and zeros are built graded on this
    /// thread, and the grading they are built under ([`with_graded_literals`]).
    static LITERAL_SHAPES: std::cell::RefCell<(GradingPolicy, Vec<(usize, usize)>)> =
        const { std::cell::RefCell::new((GradingPolicy::Dense, Vec::new())) };
}

/// The grading and theta count a literal of `dimension` is built at on this thread, if any.
fn literal_shape(dimension: usize) -> Option<(GradingPolicy, usize)> {
    LITERAL_SHAPES.with(|shapes| {
        let shapes = shapes.borrow();
        shapes
            .1
            .iter()
            .find(|(d, _)| *d == dimension)
            .map(|(_, theta)| (shapes.0, *theta))
    })
}

/// The theta count a dual of `dimension` is built theta-linear at on this thread, if any.
fn theta_linear_shape(dimension: usize) -> Option<usize> {
    literal_shape(dimension)
        .filter(|(policy, _)| *policy == GradingPolicy::ThetaLinear)
        .map(|(_, theta)| theta)
}

/// Runs `body` with every literal of a listed dimension (`DualNumber::constant`) built in the
/// shape `policy` gives a carrier at the listed theta count, on this thread (issue #103):
///
/// * [`GradingPolicy::ThetaLinear`]: third order, `d3` gradient-graded and `d2` without its
///   theta-by-theta block; every zero dual built with a gradient grading at its theta count
///   ([`HigherOrderDual::dimension_zeros_graded`]) is built in that shape too;
/// * [`GradingPolicy::Gradient`]: third order, `d3` gradient-graded;
/// * [`GradingPolicy::Hessian`]: fourth order, `d3` and `d4` Hessian-graded.
///
/// A literal is otherwise dense and of full order, `O(n^4)` entries, which at a few hundred
/// coordinates is gigabytes per literal, where the graded carriers it meets hold `O(n^2)`: a
/// network's input centres and output scales made the fourth-order closure behind a fit's default
/// uncertainty step take more memory than the machine had at 369 weights. Inside a pass whose
/// every carrier of a listed dimension is graded so, the shaped literal gives the same retained
/// slots, bit for bit. Any other policy, and a dimension listed twice with two theta counts, is
/// built dense. Restored when `body` returns or unwinds; nested scopes see their own list.
pub fn with_graded_literals<R>(
    policy: GradingPolicy,
    shapes: &[(usize, usize)],
    body: impl FnOnce() -> R,
) -> R {
    struct Restore((GradingPolicy, Vec<(usize, usize)>));
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = std::mem::replace(&mut self.0, (GradingPolicy::Dense, Vec::new()));
            LITERAL_SHAPES.with(|shapes| *shapes.borrow_mut() = previous);
        }
    }
    let mut unique: Vec<(usize, usize)> = Vec::new();
    let shaped = matches!(
        policy,
        GradingPolicy::ThetaLinear | GradingPolicy::Gradient | GradingPolicy::Hessian
    );
    for &(dimension, theta) in shapes.iter().filter(|_| shaped) {
        if shapes.iter().all(|&(d, t)| d != dimension || t == theta)
            && !unique.contains(&(dimension, theta))
        {
            unique.push((dimension, theta));
        }
    }
    let previous = LITERAL_SHAPES.with(|current| current.replace((policy, unique)));
    let _restore = Restore(previous);
    body()
}

/// What this thread builds a literal of each dimension as ([`with_graded_literals`]): a snapshot
/// that [`LiteralShapes::install`] puts back on another thread (issue #425), so a tape recorded
/// there builds its constants as the walk it records did.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LiteralShapes {
    policy: GradingPolicy,
    shapes: Vec<(usize, usize)>,
}

/// This thread's [`LiteralShapes`].
pub fn literal_shapes() -> LiteralShapes {
    LITERAL_SHAPES.with(|shapes| {
        let (policy, shapes) = shapes.borrow().clone();
        LiteralShapes { policy, shapes }
    })
}

impl LiteralShapes {
    /// Runs `body` with this thread's literals built as the snapshot's were.
    pub fn install<R>(&self, body: impl FnOnce() -> R) -> R {
        with_graded_literals(self.policy, &self.shapes, body)
    }

    /// The theta counts literals of `dimension` are built at: one or none.
    pub(crate) fn theta_of(&self, dimension: usize) -> impl Iterator<Item = usize> + '_ {
        self.shapes
            .iter()
            .filter(move |(listed, _)| *listed == dimension)
            .map(|&(_, theta)| theta)
    }

    /// Whether literals of `dimension` are built in a shape of their own.
    pub(crate) fn lists(&self, dimension: usize) -> bool {
        self.theta_of(dimension).next().is_some()
    }

    /// The snapshot with each carrier over `theta` theta-typed coordinates over `count` of them.
    pub(crate) fn reduced(&self, theta: usize, count: usize) -> Self {
        Self {
            policy: self.policy,
            shapes: self
                .shapes
                .iter()
                .filter(|(dimension, listed)| *listed == theta && *dimension >= theta)
                .map(|(dimension, _)| (dimension - theta + count, count))
                .collect(),
        }
    }
}

/// [`with_graded_literals`] under [`GradingPolicy::ThetaLinear`].
pub fn with_theta_linear_literals<R>(shapes: &[(usize, usize)], body: impl FnOnce() -> R) -> R {
    with_graded_literals(GradingPolicy::ThetaLinear, shapes, body)
}

/// [`effective_grading`] for `d2`'s short-row count: a dense literal (0) meets a theta-linear
/// tensor at the latter's layout, whose dropped slots the literal holds as zeros.
fn effective_theta2(a: usize, b: usize) -> usize {
    if a == 0 {
        b
    } else if b == 0 {
        a
    } else {
        assert_eq!(a, b, "operands have mismatched theta-linear d2 layouts");
        a
    }
}

/// Reads the tensor entry at `idx` (order = `idx.len()`, 0..=4). The indexed reference algorithm's
/// reader: production reads through plans and the unrolled low-order products; the tests keep this
/// one as the oracle they are bit-compared against.
#[cfg(test)]
fn get(t: &HigherOrderDual, idx: &[usize]) -> f64 {
    match idx.len() {
        0 => t.value,
        1 => t.d1[idx[0]],
        2 => t.d2.get(idx[0], idx[1]),
        3 => t.d3[[idx[0], idx[1], idx[2]]],
        4 => t.d4[[idx[0], idx[1], idx[2], idx[3]]],
        _ => unreachable!("HigherOrderDual only supports orders 0..=4"),
    }
}

#[cfg(test)]
/// The generalized Leibniz product-rule sum for `h = f*g` at index list `idx`: sums, over every
/// subset `S` of the `idx` positions, `(f at idx[S]) * (g at idx[complement(S)])`. When
/// `exclude_full_set` is set, the `S = idx` term (which would read `g`'s order-0 value only when
/// `idx` is nonempty) is skipped — used by `divide_owned`, which differentiates `h*g=f` and needs
/// exactly this sum's lower-order part to isolate `h`'s unknown derivative at the current order.
fn leibniz_sum(
    f: &HigherOrderDual,
    g: &HigherOrderDual,
    idx: &[usize],
    exclude_full_set: bool,
) -> f64 {
    let k = idx.len();
    let limit: u32 = 1 << k;
    let mut total = 0.0;
    for mask in 0..limit {
        if exclude_full_set && mask == limit - 1 {
            continue;
        }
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
        total += get(f, &f_idx[..f_len]) * get(g, &g_idx[..g_len]);
    }
    total
}

/// [`leibniz_sum`] at `idx = [i]` with the subset loop unrolled: masks 0 and 1, in that order, from
/// the same `0.0` seed, so the result is bit-identical (issue #256 gate D stage 2c; measured to move
/// fit wall time by under 2%, kept because it is simpler than the generic loop it replaces).
#[inline]
fn product_order1<S: LaneScalar>(
    f: &HigherOrderDual<S>,
    g: &HigherOrderDual<S>,
    i: usize,
    exclude_full_set: bool,
) -> S {
    let mut total = S::splat(0.0);
    total += f.value * g.d1[i];
    if !exclude_full_set {
        total += f.d1[i] * g.value;
    }
    total
}

/// [`leibniz_sum`] at `idx = [i, j]` with the subset loop unrolled: masks 0..=3 in ascending order
/// (`i` and `j` each go to `f` when their bit is set), from the same `0.0` seed.
#[inline]
fn product_order2<S: LaneScalar>(
    f: &HigherOrderDual<S>,
    g: &HigherOrderDual<S>,
    i: usize,
    j: usize,
    exclude_full_set: bool,
) -> S {
    let mut total = S::splat(0.0);
    total += f.value * g.d2.get(i, j);
    total += f.d1[i] * g.d1[j];
    total += f.d1[j] * g.d1[i];
    if !exclude_full_set {
        total += f.d2.get(i, j) * g.value;
    }
    total
}

/// An order-3 plan entry's Leibniz sum (`leibniz_sum` replayed from the plan's `(f_slot, g_slot)`
/// pairs) with the subset masks unrolled: the derivative order each mask reads is fixed by the
/// mask's popcount (the same for every entry), so the five-way slot match is gone and each read is
/// one offset into a known buffer. Same products, same ascending-mask order, same `0.0` seed, so
/// bit-identical. `FULL = false` drops the all-set mask (`divide_owned`'s lower-order part).
#[inline]
fn plan_sum_order3<const FULL: bool, S: LaneScalar>(
    f: &HigherOrderDual<S>,
    g: &HigherOrderDual<S>,
    terms: &[(Slot, Slot)],
) -> S {
    let t: &[(Slot, Slot); 8] = terms.try_into().expect("an order-3 plan entry has 8 terms");
    let (f1, f2, f3) = (
        f.d1.as_slice(),
        f.d2.as_flat_slice(),
        f.d3.as_packed_slice(),
    );
    let (g1, g2, g3) = (
        g.d1.as_slice(),
        g.d2.as_flat_slice(),
        g.d3.as_packed_slice(),
    );
    let mut total = S::splat(0.0);
    total += f.value * g3[slot_offset(t[0].1)];
    total += f1[slot_offset(t[1].0)] * g2[slot_offset(t[1].1)];
    total += f1[slot_offset(t[2].0)] * g2[slot_offset(t[2].1)];
    total += f2[slot_offset(t[3].0)] * g1[slot_offset(t[3].1)];
    total += f1[slot_offset(t[4].0)] * g2[slot_offset(t[4].1)];
    total += f2[slot_offset(t[5].0)] * g1[slot_offset(t[5].1)];
    total += f2[slot_offset(t[6].0)] * g1[slot_offset(t[6].1)];
    if FULL {
        total += f3[slot_offset(t[7].0)] * g.value;
    }
    total
}

/// [`plan_sum`]'s replay of an order-4 plan entry with the subset masks unrolled: the derivative order each
/// mask reads is fixed by the mask's popcount (the same for every entry), so the five-way slot match
/// is gone and each read is one offset into a known buffer. Same products, same ascending-mask order,
/// same `0.0` seed, so bit-identical. `FULL = false` drops the all-set mask (`divide_owned`'s lower-order
/// part).
#[inline]
fn plan_sum_order4<const FULL: bool, S: LaneScalar>(
    f: &HigherOrderDual<S>,
    g: &HigherOrderDual<S>,
    terms: &[(Slot, Slot)],
) -> S {
    let t: &[(Slot, Slot); 16] = terms
        .try_into()
        .expect("an order-4 plan entry has 16 terms");
    let (f1, f2, f3, f4) = (
        f.d1.as_slice(),
        f.d2.as_flat_slice(),
        f.d3.as_packed_slice(),
        f.d4.as_packed_slice(),
    );
    let (g1, g2, g3, g4) = (
        g.d1.as_slice(),
        g.d2.as_flat_slice(),
        g.d3.as_packed_slice(),
        g.d4.as_packed_slice(),
    );
    let mut total = S::splat(0.0);
    total += f.value * g4[slot_offset(t[0].1)];
    total += f1[slot_offset(t[1].0)] * g3[slot_offset(t[1].1)];
    total += f1[slot_offset(t[2].0)] * g3[slot_offset(t[2].1)];
    total += f2[slot_offset(t[3].0)] * g2[slot_offset(t[3].1)];
    total += f1[slot_offset(t[4].0)] * g3[slot_offset(t[4].1)];
    total += f2[slot_offset(t[5].0)] * g2[slot_offset(t[5].1)];
    total += f2[slot_offset(t[6].0)] * g2[slot_offset(t[6].1)];
    total += f3[slot_offset(t[7].0)] * g1[slot_offset(t[7].1)];
    total += f1[slot_offset(t[8].0)] * g3[slot_offset(t[8].1)];
    total += f2[slot_offset(t[9].0)] * g2[slot_offset(t[9].1)];
    total += f2[slot_offset(t[10].0)] * g2[slot_offset(t[10].1)];
    total += f3[slot_offset(t[11].0)] * g1[slot_offset(t[11].1)];
    total += f2[slot_offset(t[12].0)] * g2[slot_offset(t[12].1)];
    total += f3[slot_offset(t[13].0)] * g1[slot_offset(t[13].1)];
    total += f3[slot_offset(t[14].0)] * g1[slot_offset(t[14].1)];
    if FULL {
        total += f4[slot_offset(t[15].0)] * g.value;
    }
    total
}

/// The plan key for a product writing an order-`order` result under `result` grading.
fn plan_key<S: LaneScalar>(
    f: &HigherOrderDual<S>,
    g: &HigherOrderDual<S>,
    order: usize,
    result: Grading,
) -> LeibnizPlanKey {
    LeibnizPlanKey {
        dim: f.dimension(),
        order,
        f2: f.d2.theta(),
        g2: g.d2.theta(),
        f3: f.d3.grading(),
        f4: f.d4.grading(),
        g3: g.d3.grading(),
        g4: g.d4.grading(),
        result,
    }
}

/// Composes a scalar function `phi` with `f`, given `phi`'s own derivative sequence
/// `outer = [phi(x0), phi'(x0), phi''(x0), ...]` at `x0 = f.value`, up to order `outer.len() - 1`.
/// The explicit order-at-most-four Faà di Bruno expansion lets an owned input be overwritten from
/// highest to lowest order: an order-k output reads only the same input entry at order k and lower
/// input orders, so no scratch tensor or recursively allocated `phi'(f)` dual is required.
fn compose_scalar(f: &HigherOrderDual, outer: &[f64]) -> HigherOrderDual {
    compose_scalar_owned(f.clone(), outer)
}

fn compose_scalar_owned<S: LaneScalar>(
    mut f: HigherOrderDual<S>,
    outer: &[S],
) -> HigherOrderDual<S> {
    let n = f.dimension();
    let order = (outer.len() - 1).min(f.max_order as usize) as u8;
    if order < 4 && f.max_order >= 4 {
        f = f.truncate_to_third_order();
    }
    f.max_order = order;

    if order >= 4 {
        // Every sub-triple of a retained order-4 index is itself retained (the down-set property
        // `GradingPolicy`'s doc comment proves), so each `f.d3[...]` read below is always in
        // bounds for this tensor's own grading.
        let plan = compose_plan(ComposePlanKey {
            dim: n,
            order: 4,
            g3: f.d3.grading(),
            g4: f.d4.grading(),
        });
        for (entry, &[i, j, k, l]) in retained_indices_order4(n, f.d4.grading())
            .iter()
            .enumerate()
        {
            let fi = f.d1[i];
            let fj = f.d1[j];
            let fk = f.d1[k];
            let fl = f.d1[l];
            let [ijk, ijl, ikl, jkl] = plan.triples[entry].map(|offset| offset as usize);
            let own = plan.own[entry] as usize;
            let value = outer[1] * f.d4.as_packed_slice()[own]
                + outer[2]
                    * (f.d3.as_packed_slice()[ijk] * fl
                        + f.d3.as_packed_slice()[ijl] * fk
                        + f.d3.as_packed_slice()[ikl] * fj
                        + f.d3.as_packed_slice()[jkl] * fi
                        + f.d2.get(i, j) * f.d2.get(k, l)
                        + f.d2.get(i, k) * f.d2.get(j, l)
                        + f.d2.get(i, l) * f.d2.get(j, k))
                + outer[3]
                    * (f.d2.get(i, j) * fk * fl
                        + f.d2.get(i, k) * fj * fl
                        + f.d2.get(i, l) * fj * fk
                        + f.d2.get(j, k) * fi * fl
                        + f.d2.get(j, l) * fi * fk
                        + f.d2.get(k, l) * fi * fj)
                + outer[4] * fi * fj * fk * fl;
            f.d4.as_packed_mut_slice()[own] = value;
        }
    }
    if order >= 3 {
        let plan = compose_plan(ComposePlanKey {
            dim: n,
            order: 3,
            g3: f.d3.grading(),
            g4: f.d4.grading(),
        });
        for (entry, &[i, j, k]) in retained_indices_order3(n, f.d3.grading())
            .iter()
            .enumerate()
        {
            let own = plan.own[entry] as usize;
            let value = outer[1] * f.d3.as_packed_slice()[own]
                + outer[2]
                    * (f.d2.get(i, j) * f.d1[k]
                        + f.d2.get(i, k) * f.d1[j]
                        + f.d2.get(j, k) * f.d1[i])
                + outer[3] * f.d1[i] * f.d1[j] * f.d1[k];
            f.d3.as_packed_mut_slice()[own] = value;
        }
    }
    if order >= 2 {
        for i in 0..n {
            for j in f.d2.first_column_from(i)..n {
                let value = outer[1] * f.d2.get(i, j) + outer[2] * f.d1[i] * f.d1[j];
                f.d2.set_symmetric(i, j, value);
            }
        }
    }
    if order >= 1 {
        for derivative in &mut f.d1 {
            *derivative *= outer[1];
        }
    }
    f.value = outer[0];
    f
}

/// The standard-normal density `phi(x0)` and its next three derivatives, via the closed-form
/// probabilist's-Hermite-polynomial identity `phi^(n)(x) = (-1)^n He_n(x) * phi(x)`
/// (`He_0=1, He_1=x, He_2=x²-1, He_3=x³-3x`) — a standard, independently-verifiable mathematical
/// fact (not a fresh derivation), used both by `standard_normal_cdf` (whose derivatives are
/// *exactly* `phi`'s, one order down — `Phi' = phi` — matching this crate's existing exact-vs.
/// -approximated-CDF convention, see `mantra-engine::likelihood_derivatives`) and directly.
fn standard_normal_density_derivatives(x: f64) -> [f64; 4] {
    let phi = math::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt();
    let he0 = 1.0;
    let he1 = x;
    let he2 = x * x - 1.0;
    let he3 = x * x * x - 3.0 * x;
    [phi * he0, -phi * he1, phi * he2, -phi * he3]
}

/// The arithmetic, once for one lane and for several (issue #17): at `f64` it is the carrier's
/// own, and at `F64x<L>` every entry holds one number per lane and every operation is the scalar
/// operation in each lane. A lane carrier has one shape (order and gradings) for all its lanes.
/// The layout of a [`HigherOrderDual`]'s entries (issue #425): its width, order and the slots its
/// tensors retain. Two carriers of one shape hold their entries at the same places, so a program
/// recorded over one carrier's flat entries ([`HigherOrderDual::push_entries`]) reads and writes
/// any other's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HigherOrderShape {
    pub dimension: usize,
    pub max_order: u8,
    /// `d2`'s short leading rows ([`GradingPolicy::ThetaLinear`]); zero for a dense `d2`.
    pub d2_theta: usize,
    pub d3_grading: Grading,
    pub d4_grading: Grading,
}

impl HigherOrderShape {
    /// How many entries a carrier of this shape holds: the value, `d1`, then each tensor's
    /// stored entries.
    pub fn entries(&self) -> usize {
        let n = self.dimension;
        let d2 = if self.d2_theta == 0 {
            n * n
        } else {
            self.d2_theta * (n - self.d2_theta) + (n - self.d2_theta) * n
        };
        let d4 = if self.max_order >= 4 {
            self.d4_grading.packed_len(n, 4)
        } else {
            Grading::dense().packed_len(0, 4)
        };
        1 + n + d2 + self.d3_grading.packed_len(n, 3) + d4
    }
}

impl<S: LaneScalar> HigherOrderDual<S> {
    /// The layout of this carrier's entries.
    pub fn shape(&self) -> HigherOrderShape {
        HigherOrderShape {
            dimension: self.dimension(),
            max_order: self.max_order,
            d2_theta: self.d2.theta(),
            d3_grading: self.d3.grading(),
            d4_grading: self.d4.grading(),
        }
    }

    /// Appends the carrier's entries to `entries`: the value, `d1`, then `d2`, `d3` and `d4` as
    /// stored.
    pub fn push_entries(&self, entries: &mut Vec<S>) {
        entries.push(self.value);
        entries.extend_from_slice(&self.d1);
        entries.extend_from_slice(self.d2.as_flat_slice());
        entries.extend_from_slice(self.d3.as_packed_slice());
        entries.extend_from_slice(self.d4.as_packed_slice());
    }

    /// Overwrites the carrier's entries with the first [`HigherOrderShape::entries`] of
    /// `entries` of its own shape, in [`Self::push_entries`]'s order.
    pub fn set_entries(&mut self, entries: &[S]) {
        let mut at = 0;
        let mut fill = |target: &mut [S]| {
            target.copy_from_slice(&entries[at..at + target.len()]);
            at += target.len();
        };
        fill(std::slice::from_mut(&mut self.value));
        fill(&mut self.d1);
        fill(self.d2.as_flat_mut_slice());
        fill(self.d3.as_packed_mut_slice());
        fill(self.d4.as_packed_mut_slice());
    }

    /// The carrier of `shape` whose entries are the first [`HigherOrderShape::entries`] of
    /// `entries`, in [`Self::push_entries`]'s order.
    pub fn from_entries(shape: &HigherOrderShape, entries: &[S]) -> Self {
        let mut out = Self::dimension_zeros_plain(
            shape.dimension,
            shape.max_order,
            shape.d3_grading,
            shape.d4_grading,
        );
        if shape.d2_theta != 0 {
            out.d2 = Tensor2::zeros_theta_linear(shape.dimension, shape.d2_theta);
        }
        let mut at = 0;
        let mut fill = |target: &mut [S]| {
            target.copy_from_slice(&entries[at..at + target.len()]);
            at += target.len();
        };
        fill(std::slice::from_mut(&mut out.value));
        fill(&mut out.d1);
        fill(out.d2.as_flat_mut_slice());
        fill(out.d3.as_packed_mut_slice());
        fill(out.d4.as_packed_mut_slice());
        out
    }
}

impl<S: LaneScalar> HigherOrderDual<S> {
    fn dimension_zeros(dimension: usize, max_order: u8) -> Self {
        Self::dimension_zeros_graded(dimension, max_order, Grading::dense(), Grading::dense())
    }

    /// [`Self::dimension_zeros_graded`] with `d2`'s leading `d2_theta` rows short
    /// ([`GradingPolicy::ThetaLinear`]; 0 is the dense `d2` every other policy keeps).
    pub fn dimension_zeros_shaped(
        dimension: usize,
        max_order: u8,
        d2_theta: usize,
        d3_grading: Grading,
        d4_grading: Grading,
    ) -> Self {
        let mut out = Self::dimension_zeros_plain(dimension, max_order, d3_grading, d4_grading);
        if d2_theta != 0 {
            out.d2 = Tensor2::zeros_theta_linear(dimension, d2_theta);
        }
        out
    }

    /// Builds an all-zero dual with explicit `d3`/`d4` gradings, rather than deriving them from a
    /// `GradingPolicy` + `theta_count` pair — used where the correct grading is dictated by an
    /// existing dual's own grading (re-tagged to a new `theta_count`) rather than freshly chosen,
    /// e.g. `mantra_engine::widen_structural`'s output, or a `generic_ode` boundary state that
    /// must match its fixed-effect duals' grading exactly (the `multiply_owned`/`divide_owned`
    /// grading-equality asserts below would otherwise fire on a mismatch).
    pub fn dimension_zeros_graded(
        dimension: usize,
        max_order: u8,
        d3_grading: Grading,
        d4_grading: Grading,
    ) -> Self {
        // Inside a theta-linear scope a gradient-graded zero of a listed dimension is built in
        // that shape, as its carriers are (`with_theta_linear_literals`).
        if max_order <= 3 {
            if let Some(theta) = theta_linear_shape(dimension) {
                if d3_grading == Grading::gradient(theta) {
                    let mut out = Self::dimension_zeros_plain(
                        dimension,
                        max_order,
                        d3_grading,
                        Grading::dense(),
                    );
                    out.d2 = Tensor2::zeros_theta_linear(dimension, theta);
                    return out;
                }
            }
        }
        Self::dimension_zeros_plain(dimension, max_order, d3_grading, d4_grading)
    }

    fn dimension_zeros_plain(
        dimension: usize,
        max_order: u8,
        d3_grading: Grading,
        d4_grading: Grading,
    ) -> Self {
        HigherOrderDual {
            value: S::splat(0.0),
            d1: vec![S::splat(0.0); dimension],
            d2: Tensor2::zeros(dimension),
            d3: Tensor3::zeros(dimension, d3_grading),
            d4: if max_order >= 4 {
                Tensor4::zeros(dimension, d4_grading)
            } else {
                Tensor4::zeros(0, Grading::dense())
            },
            max_order,
        }
    }

    /// `self <- op(self, other)` at every order, `op` being the sum or the difference: the one
    /// body of `add_owned` and `subtract_owned`. The result is graded by `effective_grading`, and
    /// the tensors are combined in place unless `self` is the dense literal of a mixed pair.
    fn combine_owned(mut self, other: &Self, op: impl Fn(S, S) -> S + Copy) -> Self {
        assert_eq!(self.dimension(), other.dimension());
        self.max_order = self.max_order.min(other.max_order);
        self.value = op(self.value, other.value);
        for (left, right) in self.d1.iter_mut().zip(&other.d1) {
            *left = op(*left, *right);
        }
        let d2_theta = effective_theta2(self.d2.theta(), other.d2.theta());
        self.d2.combine_with(&other.d2, d2_theta, op);
        let d3_grading = effective_grading(self.d3.grading(), other.d3.grading());
        self.d3.combine_with(&other.d3, d3_grading, op);
        if self.max_order >= 4 {
            let d4_grading = effective_grading(self.d4.grading(), other.d4.grading());
            self.d4.combine_with(&other.d4, d4_grading, op);
        } else if self.d4.packed_len() != 0 {
            self.d4 = Tensor4::zeros(0, Grading::dense());
        }
        self
    }

    /// An all-zero dual with the same dimension, order, and grading as `self` — for building an
    /// accumulator that will be combined with values of this exact shape.
    pub fn zeros_like(&self) -> Self {
        Self::dimension_zeros_shaped(
            self.dimension(),
            self.max_order,
            self.d2.theta(),
            self.d3.grading(),
            self.d4.grading(),
        )
    }

    pub fn truncate_to_third_order(mut self) -> Self {
        self.d4 = Tensor4::zeros(0, Grading::dense());
        self.max_order = 3;
        self
    }

    pub fn dimension(&self) -> usize {
        self.d1.len()
    }

    fn jet_multiply(mut self, other: &Self) -> Self {
        assert_eq!(self.dimension(), other.dimension());
        let n = self.dimension();
        let d3_grading = effective_grading(self.d3.grading(), other.d3.grading());
        self.max_order = self.max_order.min(other.max_order);
        // Every sub-multi-index of a retained order-4/3 index is itself retained (the down-set
        // property `GradingPolicy`'s doc comment proves) at the same cap, so every `leibniz_sum`
        // read below -- of either operand, at its own unmodified pre-multiply value -- stays in
        // bounds regardless of which branch runs. Multiply's Leibniz sum has no self-referential
        // lower-order dependency (unlike divide's), so order-4 can safely run before order-3 while
        // both still read only the original, unmodified operands -- matching the pre-#119
        // in-place algorithm's own d4-then-d3-then-d2-then-d1 order. In place (no allocation) when
        // this tensor's own grading already matches the effective one (the common case); a fresh
        // buffer only when it doesn't (a dense literal operand's mismatched storage layout would
        // otherwise be written into as if it already had the smaller graded shape).
        if self.max_order >= 4 {
            let d4_grading = effective_grading(self.d4.grading(), other.d4.grading());
            let plan = leibniz_plan(plan_key(&self, other, 4, d4_grading));
            if self.d4.grading() == d4_grading {
                for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                    let value = plan_sum_order4::<true, S>(&self, other, terms);
                    self.d4.as_packed_mut_slice()[plan.out[entry] as usize] = value;
                }
            } else {
                let mut new_d4 = Tensor4::zeros(n, d4_grading);
                for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                    let value = plan_sum_order4::<true, S>(&self, other, terms);
                    new_d4.as_packed_mut_slice()[plan.out[entry] as usize] = value;
                }
                self.d4 = new_d4;
            }
        } else if self.d4.packed_len() != 0 {
            self.d4 = Tensor4::zeros(0, Grading::dense());
        }
        let plan = leibniz_plan(plan_key(&self, other, 3, d3_grading));
        if self.d3.grading() == d3_grading {
            for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                let value = plan_sum_order3::<true, S>(&self, other, terms);
                self.d3.as_packed_mut_slice()[plan.out[entry] as usize] = value;
            }
        } else {
            let mut new_d3 = Tensor3::zeros(n, d3_grading);
            for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                let value = plan_sum_order3::<true, S>(&self, other, terms);
                new_d3.as_packed_mut_slice()[plan.out[entry] as usize] = value;
            }
            self.d3 = new_d3;
        }
        let d2_theta = effective_theta2(self.d2.theta(), other.d2.theta());
        if self.d2.theta() != d2_theta {
            // A dense literal times a theta-linear dual: the product takes the latter's layout.
            let mut new_d2 = Tensor2::zeros_theta_linear(n, d2_theta);
            for i in 0..n {
                for j in new_d2.first_column_from(i)..n {
                    new_d2.set_symmetric(i, j, product_order2(&self, other, i, j, false));
                }
            }
            self.d2 = new_d2;
        } else {
            for i in 0..n {
                for j in self.d2.first_column_from(i)..n {
                    let value = product_order2(&self, other, i, j, false);
                    self.d2.set_symmetric(i, j, value);
                }
            }
        }
        for i in 0..n {
            self.d1[i] = product_order1(&self, other, i, false);
        }
        self.value *= other.value;
        self
    }

    fn jet_divide(mut self, other: &Self) -> Self {
        assert_eq!(self.dimension(), other.dimension());
        let n = self.dimension();
        let d3_grading = effective_grading(self.d3.grading(), other.d3.grading());
        self.max_order = self.max_order.min(other.max_order);
        self.value /= other.value;
        for i in 0..n {
            let numerator = self.d1[i];
            self.d1[i] = (numerator - product_order1(&self, other, i, true)) / other.value;
        }
        let d2_theta = effective_theta2(self.d2.theta(), other.d2.theta());
        if self.d2.theta() != d2_theta {
            // A dense literal over a theta-linear dual: the quotient takes the latter's layout,
            // each entry reading the quotient's own lower orders as the in-place loop does.
            let mut new_d2 = Tensor2::zeros_theta_linear(n, d2_theta);
            for i in 0..n {
                for j in new_d2.first_column_from(i)..n {
                    let numerator = self.d2.get(i, j);
                    let value =
                        (numerator - product_order2(&self, other, i, j, true)) / other.value;
                    new_d2.set_symmetric(i, j, value);
                }
            }
            self.d2 = new_d2;
        } else {
            for i in 0..n {
                for j in self.d2.first_column_from(i)..n {
                    let numerator = self.d2.get(i, j);
                    let value =
                        (numerator - product_order2(&self, other, i, j, true)) / other.value;
                    self.d2.set_symmetric(i, j, value);
                }
            }
        }
        // Unlike `multiply_owned`'s pure product rule, `divide_owned` differentiates `h*g=f` and
        // isolates `h`'s own order-k derivative using `h`'s *already-computed* lower orders on the
        // right-hand side (`exclude_full_set` removes only the order-k self-term, not the lower
        // orders read through the other subset sizes) -- so `self.d3` must already hold `h`'s
        // divided value, not `f`'s original one, by the time the order-4 loop's `leibniz_sum`
        // reads it, which the in-place branch gets for free (each slot is finalized before the
        // next order's loop starts) and the fresh-buffer branch gets by assigning `self.d3` before
        // the order-4 loop runs, preserving the value/d1/d2/d3/d4 ascending order the original
        // in-place implementation relied on. In place (no allocation) when this tensor's own
        // grading already matches the effective one; a fresh buffer only on a genuine mismatch --
        // see `add_owned`'s comment.
        // `exclude_full_set` drops the final (all-set) mask, the last term of each plan entry.
        let plan = leibniz_plan(plan_key(&self, other, 3, d3_grading));
        if self.d3.grading() == d3_grading {
            for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                let numerator = self.d3.as_packed_slice()[plan.numerator[entry] as usize];
                let value =
                    (numerator - plan_sum_order3::<false, S>(&self, other, terms)) / other.value;
                self.d3.as_packed_mut_slice()[plan.out[entry] as usize] = value;
            }
        } else {
            let mut new_d3 = Tensor3::zeros(n, d3_grading);
            for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                let numerator = self.d3.as_packed_slice()[plan.numerator[entry] as usize];
                let value =
                    (numerator - plan_sum_order3::<false, S>(&self, other, terms)) / other.value;
                new_d3.as_packed_mut_slice()[plan.out[entry] as usize] = value;
            }
            self.d3 = new_d3;
        }
        if self.max_order >= 4 {
            let d4_grading = effective_grading(self.d4.grading(), other.d4.grading());
            let plan = leibniz_plan(plan_key(&self, other, 4, d4_grading));
            if self.d4.grading() == d4_grading {
                for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                    let numerator = self.d4.as_packed_slice()[plan.numerator[entry] as usize];
                    let value = (numerator - plan_sum_order4::<false, S>(&self, other, terms))
                        / other.value;
                    self.d4.as_packed_mut_slice()[plan.out[entry] as usize] = value;
                }
            } else {
                let mut new_d4 = Tensor4::zeros(n, d4_grading);
                for (entry, terms) in plan.terms.chunks_exact(plan.stride).enumerate() {
                    let numerator = self.d4.as_packed_slice()[plan.numerator[entry] as usize];
                    let value = (numerator - plan_sum_order4::<false, S>(&self, other, terms))
                        / other.value;
                    new_d4.as_packed_mut_slice()[plan.out[entry] as usize] = value;
                }
                self.d4 = new_d4;
            }
        } else {
            self.d4 = Tensor4::zeros(0, Grading::dense());
        }
        self
    }

    fn jet_scale(mut self, factor: S) -> Self {
        self.value *= factor;
        for value in &mut self.d1 {
            *value *= factor;
        }
        for value in self.d2.as_flat_mut_slice() {
            *value *= factor;
        }
        for value in self.d3.as_packed_mut_slice() {
            *value *= factor;
        }
        for value in self.d4.as_packed_mut_slice() {
            *value *= factor;
        }
        self
    }

    // The sum with a zero constant keeps this value's gradings and order (a constant is dense
    // and of full order, and `combine_owned` takes the other operand's shape then), so only the
    // stored entries move.
    fn jet_add_positive_zero(mut self) -> Self {
        let zero = S::splat(0.0);
        self.value += zero;
        for entry in self
            .d1
            .iter_mut()
            .chain(self.d2.as_flat_mut_slice())
            .chain(self.d3.as_packed_mut_slice())
            .chain(self.d4.as_packed_mut_slice())
        {
            *entry += zero;
        }
        self
    }

    /// The lanes in which the value and every stored derivative entry satisfies `holds`.
    /// [`crate::lanes::JetAlgebra::entries_within`]: `None` from a scalar that does not answer,
    /// asked of the value before anything is recorded.
    fn jet_entries_within(&self, bound: f64) -> Option<S::Mask> {
        self.value.within_magnitude(bound)?;
        Some(self.lanes_where(|entry| {
            entry
                .within_magnitude(bound)
                .expect("a scalar that answers of one entry answers of every entry")
        }))
    }

    fn lanes_where(&self, holds: impl Fn(S) -> S::Mask + Copy) -> S::Mask {
        self.d1
            .iter()
            .fold(holds(self.value), |lanes, &entry| lanes.and(holds(entry)))
            .and(self.d2.lanes_where(holds))
            .and(self.d3.lanes_where(holds))
            .and(self.d4.lanes_where(holds))
    }

    /// Each lane of `when_set` where the mask is set and of `otherwise` where it is not. The two
    /// may be graded differently, as the operands of a sum may: the result is graded as their sum
    /// is, and a lane that keeps the dense operand keeps its entries at the retained slots (the
    /// slots dropped are zero in it by construction, see `effective_grading`).
    fn jet_select(mask: S::Mask, when_set: &Self, otherwise: &Self) -> Self {
        when_set
            .clone()
            .combine_owned(otherwise, |set, unset| S::select(mask, set, unset))
    }
}

/// The retained `d3` and `d4` slots of one shape with their packed positions, each tuple
/// nondecreasing, for [`HigherOrderDual::compose_through`] (issue #434): the positions indexing
/// would rank at every slot of every call, worked out once per shape.
#[derive(Debug)]
struct FaaDiBrunoPlan {
    d3: Vec<(usize, [usize; 3])>,
    d4: Vec<(usize, [usize; 4])>,
}

/// A shape's dimension, `d3`/`d4` gradings and whether it has a `d4`.
type FaaDiBrunoKey = (usize, Grading, Grading, bool);

thread_local! {
    // One slot, compared by equality, as `EMBED_PLAN`: a fit composes every subject in one shape.
    // Per thread, so it cannot reach a result's bits.
    static FAA_DI_BRUNO_PLAN: std::cell::RefCell<
        Option<(FaaDiBrunoKey, std::rc::Rc<FaaDiBrunoPlan>)>,
    > = const { std::cell::RefCell::new(None) };
}

fn faa_di_bruno_plan(shape: &HigherOrderDual) -> std::rc::Rc<FaaDiBrunoPlan> {
    let n = shape.dimension();
    let key = (
        n,
        shape.d3.grading(),
        shape.d4.grading(),
        shape.max_order >= 4,
    );
    FAA_DI_BRUNO_PLAN.with(|cache| {
        if let Some((cached, plan)) = cache.borrow().as_ref() {
            if *cached == key {
                return plan.clone();
            }
        }
        let d3 = retained_indices_order3(n, key.1)
            .iter()
            .map(|&idx| {
                let mut sorted = idx;
                sorted.sort_unstable();
                (key.1.packed_offset(&sorted, n), sorted)
            })
            .collect();
        let d4 = if key.3 {
            retained_indices_order4(n, key.2)
                .iter()
                .map(|&idx| {
                    let mut sorted = idx;
                    sorted.sort_unstable();
                    (key.2.packed_offset(&sorted, n), sorted)
                })
                .collect()
        } else {
            Vec::new()
        };
        let plan = std::rc::Rc::new(FaaDiBrunoPlan { d3, d4 });
        *cache.borrow_mut() = Some((key, plan.clone()));
        plan
    })
}

/// The six orderings of three indices (repeats where they repeat).
fn permutations3([a, b, c]: [usize; 3]) -> [[usize; 3]; 6] {
    [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ]
}

/// The twenty-four orderings of four indices (repeats where they repeat).
fn permutations4([a, b, c, d]: [usize; 4]) -> Vec<[usize; 4]> {
    permutations3([b, c, d])
        .into_iter()
        .flat_map(|[x, y, z]| [[a, x, y, z], [x, a, y, z], [x, y, a, z], [x, y, z, a]])
        .collect()
}

/// What an [`HigherOrderDual::embed_graded`] reads its copies from: the map, the destination's
/// width and both sides' `d3`/`d4` gradings.
#[derive(Debug, Clone, PartialEq, Eq)]
struct EmbedPlanKey {
    slot_map: Vec<usize>,
    n: usize,
    from: (Grading, Grading),
    to: (Grading, Grading),
    order4: bool,
}

/// The `(destination, source)` packed offsets an embedding copies at orders 3 and 4 (issue #434):
/// the offsets indexing would rank with `binomial` at every entry of every call, worked out once.
#[derive(Debug)]
struct EmbedPlan {
    d3: Vec<(usize, usize)>,
    d4: Vec<(usize, usize)>,
}

/// The two most recent embedding plans, the latest first.
type EmbedPlans = [Option<(EmbedPlanKey, std::rc::Rc<EmbedPlan>)>; 2];

thread_local! {
    // Two slots, compared by equality: a closure's records widen with the same map and shapes many
    // times in a row (the reasoning of `tensor`'s `ORDER3_CACHE`), and the factored joint pass
    // alternates two maps per subject (its values widened, its records padded). Per thread, so it
    // cannot reach a result's bits.
    static EMBED_PLAN: std::cell::RefCell<EmbedPlans> =
        const { std::cell::RefCell::new([None, None]) };
}

fn embed_plan(key: EmbedPlanKey) -> std::rc::Rc<EmbedPlan> {
    EMBED_PLAN.with(|cache| {
        {
            let mut slots = cache.borrow_mut();
            if let Some(hit) = slots
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|(cached, _)| *cached == key))
            {
                slots.swap(0, hit);
                return slots[0].as_ref().expect("the slot just matched").1.clone();
            }
        }
        let m = key.slot_map.len();
        let mut inverse: Vec<Option<usize>> = vec![None; key.n];
        for (local, &global) in key.slot_map.iter().enumerate() {
            inverse[global] = Some(local);
        }
        let d3 = retained_indices_order3(key.n, key.to.0)
            .iter()
            .filter_map(|&idx| {
                let [Some(i), Some(j), Some(k)] = idx.map(|global| inverse[global]) else {
                    return None;
                };
                let mut local = [i, j, k];
                local.sort_unstable();
                Some((
                    key.to.0.packed_offset(&idx, key.n),
                    key.from.0.packed_offset(&local, m),
                ))
            })
            .collect();
        let d4 = if key.order4 {
            retained_indices_order4(key.n, key.to.1)
                .iter()
                .filter_map(|&idx| {
                    let [Some(i), Some(j), Some(k), Some(l)] = idx.map(|global| inverse[global])
                    else {
                        return None;
                    };
                    let mut local = [i, j, k, l];
                    local.sort_unstable();
                    Some((
                        key.to.1.packed_offset(&idx, key.n),
                        key.from.1.packed_offset(&local, m),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        let plan = std::rc::Rc::new(EmbedPlan { d3, d4 });
        let mut slots = cache.borrow_mut();
        slots[1] = slots[0].take();
        slots[0] = Some((key, plan.clone()));
        plan
    })
}

impl HigherOrderDual {
    /// Re-injects `self` (local dimension `slot_map.len()`) into a wider `n`-dimensional space:
    /// local index `j` becomes global index `slot_map[j]`, and every other global coordinate's
    /// derivative is exactly zero (issue #52 Stage 2's occasion `embed`; generalizes
    /// `mantra_engine::widen_structural`'s one hardcoded `[fixed;eta]->[fixed;residual;eta]`
    /// remap to an arbitrary injective map — that function is now a thin wrapper around this).
    ///
    /// `theta_count` sets the *output*'s own theta/eta split (`Grading::with_theta_count`): pass
    /// `self`'s own theta_count when embedding does not introduce new theta-typed slots (the
    /// common case — an occasion group's kappa slot map only repositions eta-typed coordinates,
    /// so theta_count is unchanged), or a different value when it does (as `widen_structural`
    /// does, inserting a fresh theta-typed residual block ahead of `self`'s own eta block).
    ///
    /// `slot_map` must be injective (every caller's own tests check this, not a runtime cost
    /// here). Every output slot with no source in `slot_map` — including any new theta-typed slot
    /// introduced by a widened `theta_count` — is exactly zero, which is correct precisely when
    /// that slot has no dependency on any of `self`'s own coordinates.
    pub fn embed(&self, slot_map: &[usize], n: usize, theta_count: usize) -> Self {
        self.embed_graded(
            slot_map,
            n,
            self.d3.grading().with_theta_count(theta_count),
            self.d4.grading().with_theta_count(theta_count),
        )
    }

    /// As `embed`, but the destination's own `d3`/`d4` grading is supplied explicitly rather than
    /// derived from `self`'s own grading re-tagged at a new `theta_count` — needed whenever
    /// embedding changes more than the theta/eta split. `Grading::with_theta_count` can re-anchor
    /// an occasion-block layout's `theta_count`, but it cannot change the layout itself, so it
    /// cannot turn a single occasion group's locally-seeded `block_count = 1` dual into the
    /// subject's shared `block_count = K` layout — this is that seam.
    #[allow(clippy::needless_range_loop)]
    pub fn embed_graded(
        &self,
        slot_map: &[usize],
        n: usize,
        d3_grading: Grading,
        d4_grading: Grading,
    ) -> Self {
        debug_assert_eq!(slot_map.len(), self.d1.len());
        let mut inverse: Vec<Option<usize>> = vec![None; n];
        for (local, &global) in slot_map.iter().enumerate() {
            debug_assert!(
                inverse[global].is_none(),
                "HigherOrderDual::embed slot_map must be injective"
            );
            inverse[global] = Some(local);
        }
        // A theta-linear `d2` stays theta-linear at the destination's theta/eta split.
        let d2_theta = if self.d2.is_dense() {
            0
        } else {
            d3_grading.theta_count()
        };
        let mut out =
            Self::dimension_zeros_shaped(n, self.max_order, d2_theta, d3_grading, d4_grading);
        out.value = self.value;
        let m = slot_map.len();
        for i in 0..m {
            let si = slot_map[i];
            out.d1[si] = self.d1[i];
            for j in i..m {
                let sj = slot_map[j];
                if out.d2.retains(si, sj) {
                    out.d2.set_symmetric(si, sj, self.d2.get(i, j));
                }
            }
        }
        let plan = embed_plan(EmbedPlanKey {
            slot_map: slot_map.to_vec(),
            n,
            from: (self.d3.grading(), self.d4.grading()),
            to: (out.d3.grading(), out.d4.grading()),
            order4: self.max_order >= 4,
        });
        let (from, to) = (self.d3.as_packed_slice(), out.d3.as_packed_mut_slice());
        for &(target, source) in &plan.d3 {
            to[target] = from[source];
        }
        let (from, to) = (self.d4.as_packed_slice(), out.d4.as_packed_mut_slice());
        for &(target, source) in &plan.d4 {
            to[target] = from[source];
        }
        out
    }

    /// The dual of `x -> self(x_local)` where local coordinate `i` *is* global coordinate
    /// `slot_map[i]` — [`Self::embed`] without the injectivity requirement (issue #97, stage 2).
    /// When several local coordinates share a global slot, every derivative sums over all the
    /// local index tuples that land on it (the multilinear chain rule for a coordinate identified
    /// with another), so `d/dy` of `f(x, x)` is `f_1 + f_2` and `d²/dy²` is `f_11 + 2 f_12 + f_22`.
    /// With an injective `slot_map` it equals `embed`.
    ///
    /// The retained/dropped grading partition must be preserved by the map (a theta-typed local
    /// slot must land on a theta-typed global slot, and likewise for eta), which is what the
    /// caller's `theta_count` re-tag encodes.
    #[allow(clippy::needless_range_loop)]
    pub fn fold(&self, slot_map: &[usize], n: usize, theta_count: usize) -> Self {
        debug_assert_eq!(slot_map.len(), self.d1.len());
        let mut preimage: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (local, &global) in slot_map.iter().enumerate() {
            preimage[global].push(local);
        }
        let mut out = Self::dimension_zeros_shaped(
            n,
            self.max_order,
            if self.d2.is_dense() { 0 } else { theta_count },
            self.d3.grading().with_theta_count(theta_count),
            self.d4.grading().with_theta_count(theta_count),
        );
        out.value = self.value;
        for g in 0..n {
            for &i in &preimage[g] {
                out.d1[g] += self.d1[i];
            }
        }
        for g in 0..n {
            for h in out.d2.first_column_from(g)..n {
                let mut total = 0.0;
                for &i in &preimage[g] {
                    for &j in &preimage[h] {
                        total += self.d2.get(i, j);
                    }
                }
                out.d2.set_symmetric(g, h, total);
            }
        }
        for &idx in retained_indices_order3(n, out.d3.grading()).iter() {
            let mut total = 0.0;
            for &i in &preimage[idx[0]] {
                for &j in &preimage[idx[1]] {
                    for &k in &preimage[idx[2]] {
                        if self.d3.retains([i, j, k]) {
                            total += self.d3[[i, j, k]];
                        }
                    }
                }
            }
            out.d3[idx] = total;
        }
        if self.max_order >= 4 {
            for &idx in retained_indices_order4(n, out.d4.grading()).iter() {
                let mut total = 0.0;
                for &i in &preimage[idx[0]] {
                    for &j in &preimage[idx[1]] {
                        for &k in &preimage[idx[2]] {
                            for &l in &preimage[idx[3]] {
                                if self.d4.retains([i, j, k, l]) {
                                    total += self.d4[[i, j, k, l]];
                                }
                            }
                        }
                    }
                }
                out.d4[idx] = total;
            }
        }
        out
    }

    pub fn constant_through_order(value: f64, dimension: usize, max_order: u8) -> Self {
        assert!(max_order <= 4);
        let mut out = Self::dimension_zeros(dimension, max_order);
        out.value = value;
        out
    }

    /// The graded sibling of `constant_through_order`, for a caller that knows the coordinate's
    /// theta/eta split and wants a specific `GradingPolicy` applied from the start — seeding at
    /// the intended grading directly, not building dense and truncating after the fact (see
    /// `GradingPolicy`'s doc comment for why order matters here).
    pub fn constant_through_order_graded(
        value: f64,
        dimension: usize,
        max_order: u8,
        theta_count: usize,
        policy: GradingPolicy,
    ) -> Self {
        assert!(max_order <= 4);
        let mut out = Self::dimension_zeros_shaped(
            dimension,
            max_order,
            policy.tensor2_theta(theta_count),
            policy.tensor3_grading(theta_count),
            policy.tensor4_grading(theta_count),
        );
        out.value = value;
        out
    }

    /// Seeds one estimated coordinate `x_index(theta_index + t * direction)` through `max_order`,
    /// where `outer = [d1, d2, d3, d4]` are the chart's own derivatives `d^k x / d theta^k` at the
    /// base point (already multiplied by any affine chart scale). Every mixed partial along
    /// `a` copies of `index` and `b` copies of the optional direction column is exactly
    /// `direction^b * outer[a + b - 1]`, because the coordinate is a function of the single scalar
    /// `theta_index + t * direction`; all other slots are zero. With `direction = None` this is the
    /// ordinary one-hot coordinate seed every `joint_higher_order_*` seeder already writes.
    #[allow(clippy::too_many_arguments)]
    pub fn seeded_coordinate_through_order(
        value: f64,
        dimension: usize,
        max_order: u8,
        theta_count: usize,
        policy: GradingPolicy,
        index: usize,
        outer: [f64; 4],
        direction: Option<(usize, f64)>,
    ) -> Self {
        let mut dual =
            Self::constant_through_order_graded(value, dimension, max_order, theta_count, policy);
        let mut slots: Vec<(usize, f64)> = vec![(index, 1.0)];
        if let Some((column, v)) = direction {
            slots.push((column, v));
        }
        for &(i, vi) in &slots {
            dual.d1[i] = vi * outer[0];
            for &(j, vj) in &slots {
                if dual.d2.retains(i, j) {
                    dual.d2.set_symmetric(i, j, vi * vj * outer[1]);
                }
                for &(k, vk) in &slots {
                    if dual.d3.retains([i, j, k]) {
                        dual.d3[[i, j, k]] = vi * vj * vk * outer[2];
                    }
                    if max_order >= 4 {
                        for &(l, vl) in &slots {
                            if dual.d4.retains([i, j, k, l]) {
                                dual.d4[[i, j, k, l]] = vi * vj * vk * vl * outer[3];
                            }
                        }
                    }
                }
            }
        }
        dual
    }

    /// `outer(inner[0], ..., inner[u - 1])` in the shape of `shape` (its dimension, order and
    /// grading): the jet of a composition by Faà di Bruno's formula (issue #434), `outer` holding
    /// the derivatives of a function of `u` coordinates (every slot retained) and each inner
    /// carrier one argument's jet over `shape`'s coordinates, in that shape or a denser one. Each
    /// retained slot of the result is the sum over the set partitions of its indices; the sums
    /// over the arguments are staged, each contraction formed once (`p`, `q`, `r` below), so the
    /// cost is that of a few carriers of the result's shape, not of a carrier product per
    /// monomial. A retained slot reads only slots on subsets of its indices, which every grading
    /// retains with it. Exact: the composition's derivatives, summed in a fixed order, not the
    /// bits of the same function evaluated on the inner carriers.
    pub fn compose_through(outer: &Self, inner: &[Self], shape: &Self) -> Self {
        assert_eq!(
            outer.dimension(),
            inner.len(),
            "one inner carrier per outer coordinate"
        );
        let n = shape.dimension();
        assert!(
            inner.iter().all(|argument| argument.dimension() == n),
            "every argument is over the result's coordinates"
        );
        let order = shape.max_order;
        assert!(
            outer.max_order >= order && inner.iter().all(|a| a.max_order >= order),
            "the outer and inner jets are of the result's order"
        );
        // An argument with no derivative (a literal) is in no term: every term reads a
        // derivative of each argument it names.
        let active: Vec<usize> = (0..inner.len())
            .filter(|&a| !inner[a].has_no_derivative())
            .collect();
        let arguments: Vec<&Self> = active.iter().map(|&a| &inner[a]).collect();
        let u = active.len();
        // The outer jet's derivatives in the active arguments, every ordering of an index written.
        let f1: Vec<f64> = active.iter().map(|&a| outer.d1[a]).collect();
        let mut f2 = vec![0.0; u * u];
        let mut f3 = vec![0.0; if order >= 3 { u * u * u } else { 0 }];
        let mut f4 = vec![0.0; if order >= 4 { u * u * u * u } else { 0 }];
        for a in 0..u {
            for b in a..u {
                let entry = outer.d2.get(active[a], active[b]);
                f2[a * u + b] = entry;
                f2[b * u + a] = entry;
                for c in (b..u).filter(|_| order >= 3) {
                    let entry = outer.d3[[active[a], active[b], active[c]]];
                    for [x, y, z] in permutations3([a, b, c]) {
                        f3[(x * u + y) * u + z] = entry;
                    }
                    for d in (c..u).filter(|_| order >= 4) {
                        let entry = outer.d4[[active[a], active[b], active[c], active[d]]];
                        for [w, x, y, z] in permutations4([a, b, c, d]) {
                            f4[((w * u + x) * u + y) * u + z] = entry;
                        }
                    }
                }
            }
        }
        Self::compose_dense(outer.value, &f1, &f2, &f3, &f4, &arguments, shape)
    }

    /// Whether every derivative entry is zero (a literal, or a value no coordinate reaches).
    fn has_no_derivative(&self) -> bool {
        let n = self.dimension();
        self.d1.iter().all(|&entry| entry == 0.0)
            && (0..n).all(|i| (i..n).all(|j| self.d2.get(i, j) == 0.0))
            && self.d3.as_packed_slice().iter().all(|&entry| entry == 0.0)
            && self.d4.as_packed_slice().iter().all(|&entry| entry == 0.0)
    }

    /// [`Self::compose_through`] over the outer derivatives as dense arrays in the arguments
    /// (`f2[a u + b]` and so on, every ordering written).
    fn compose_dense(
        value: f64,
        f1: &[f64],
        f2: &[f64],
        f3: &[f64],
        f4: &[f64],
        inner: &[&Self],
        shape: &Self,
    ) -> Self {
        let u = inner.len();
        let n = shape.dimension();
        let order = shape.max_order;
        let mut out = shape.zeros_like();
        out.value = value;
        let plan = faa_di_bruno_plan(&out);
        // An argument in the result's grading is read at the result's packed positions.
        let packed: Vec<bool> = inner
            .iter()
            .map(|argument| {
                argument.d3.grading() == out.d3.grading()
                    && (order < 4 || argument.d4.grading() == out.d4.grading())
            })
            .collect();
        let a1 = |i: usize, a: usize| inner[a].d1[i];
        let v2 = |a: usize, i: usize, j: usize| inner[a].d2.get(i, j);
        let v3 = |a: usize, index: [usize; 3]| {
            if inner[a].d3.retains(index) {
                inner[a].d3[index]
            } else {
                0.0
            }
        };
        let v4 = |a: usize, index: [usize; 4]| {
            if inner[a].d4.retains(index) {
                inner[a].d4[index]
            } else {
                0.0
            }
        };
        // d1: sum_a f_a v_a,i
        for i in 0..n {
            let mut sum = 0.0;
            for (a, f) in f1.iter().enumerate() {
                sum += f * a1(i, a);
            }
            out.d1[i] = sum;
        }
        // p2[i][b] = sum_a f_ab v_a,i; q2[i][j][b] = sum_a f_ab v_a,ij (both orders of i, j).
        let mut p2 = vec![0.0; n * u];
        for i in 0..n {
            for b in 0..u {
                let mut sum = 0.0;
                for a in 0..u {
                    sum += f2[a * u + b] * a1(i, a);
                }
                p2[i * u + b] = sum;
            }
        }
        let mut q2 = vec![0.0; n * n * u];
        for i in 0..n {
            for j in i..n {
                if !out.d2.retains(i, j) {
                    continue;
                }
                for b in 0..u {
                    let mut sum = 0.0;
                    for a in 0..u {
                        sum += f2[a * u + b] * v2(a, i, j);
                    }
                    q2[(i * n + j) * u + b] = sum;
                    q2[(j * n + i) * u + b] = sum;
                }
                let mut sum = 0.0;
                for (a, f) in f1.iter().enumerate() {
                    sum += f * v2(a, i, j);
                }
                for b in 0..u {
                    sum += p2[i * u + b] * a1(j, b);
                }
                out.d2.set_symmetric(i, j, sum);
            }
        }
        if order < 3 {
            return out;
        }
        // p33[i][j][c] = sum_ab f_abc v_a,i v_b,j, symmetric in i, j.
        let mut p3 = vec![0.0; n * u * u];
        for i in 0..n {
            for b in 0..u {
                for c in 0..u {
                    let mut sum = 0.0;
                    for a in 0..u {
                        sum += f3[(a * u + b) * u + c] * a1(i, a);
                    }
                    p3[(i * u + b) * u + c] = sum;
                }
            }
        }
        let mut p33 = vec![0.0; n * n * u];
        for i in 0..n {
            for j in i..n {
                for c in 0..u {
                    let mut sum = 0.0;
                    for b in 0..u {
                        sum += p3[(i * u + b) * u + c] * a1(j, b);
                    }
                    p33[(i * n + j) * u + c] = sum;
                    p33[(j * n + i) * u + c] = sum;
                }
            }
        }
        let pair = |i: usize, j: usize| i * n + j;
        let v3_at = |a: usize, position: usize, index: [usize; 3]| {
            if packed[a] {
                inner[a].d3.as_packed_slice()[position]
            } else {
                v3(a, index)
            }
        };
        for &(position, [i, j, k]) in &plan.d3 {
            let mut sum = 0.0;
            for (a, f) in f1.iter().enumerate() {
                sum += f * v3_at(a, position, [i, j, k]);
            }
            for b in 0..u {
                sum += q2[pair(i, j) * u + b] * a1(k, b);
                sum += q2[pair(i, k) * u + b] * a1(j, b);
                sum += q2[pair(j, k) * u + b] * a1(i, b);
            }
            for c in 0..u {
                sum += p33[pair(i, j) * u + c] * a1(k, c);
            }
            out.d3.as_packed_mut_slice()[position] = sum;
        }
        if order < 4 {
            return out;
        }
        let triple = |i: usize, j: usize, k: usize| (i * n + j) * n + k;
        // q3[ijk][b] = sum_a f_ab v_a,ijk over sorted retained triples.
        let mut q3 = vec![0.0; n * n * n * u];
        for &(position, [i, j, k]) in &plan.d3 {
            for b in 0..u {
                let mut sum = 0.0;
                for a in 0..u {
                    sum += f2[a * u + b] * v3_at(a, position, [i, j, k]);
                }
                q3[triple(i, j, k) * u + b] = sum;
            }
        }
        // r2[ij][k][c] = sum_ab f_abc v_a,ij v_b,k over sorted pairs.
        let mut r2 = vec![0.0; n * n * n * u];
        let mut r = vec![0.0; u * u];
        for i in 0..n {
            for j in i..n {
                if !out.d2.retains(i, j) {
                    continue;
                }
                for b in 0..u {
                    for c in 0..u {
                        let mut sum = 0.0;
                        for a in 0..u {
                            sum += f3[(a * u + b) * u + c] * v2(a, i, j);
                        }
                        r[b * u + c] = sum;
                    }
                }
                for k in 0..n {
                    for c in 0..u {
                        let mut sum = 0.0;
                        for b in 0..u {
                            sum += r[b * u + c] * a1(k, b);
                        }
                        r2[triple(i, j, k) * u + c] = sum;
                    }
                }
            }
        }
        // p444[ijk][d] = sum_abc f_abcd v_a,i v_b,j v_c,k over sorted triples.
        let mut p4 = vec![0.0; n * u * u * u];
        for i in 0..n {
            for b in 0..u {
                for c in 0..u {
                    for d in 0..u {
                        let mut sum = 0.0;
                        for a in 0..u {
                            sum += f4[((a * u + b) * u + c) * u + d] * a1(i, a);
                        }
                        p4[((i * u + b) * u + c) * u + d] = sum;
                    }
                }
            }
        }
        let mut p44 = vec![0.0; n * n * u * u];
        for i in 0..n {
            for j in i..n {
                for c in 0..u {
                    for d in 0..u {
                        let mut sum = 0.0;
                        for b in 0..u {
                            sum += p4[((i * u + b) * u + c) * u + d] * a1(j, b);
                        }
                        p44[(pair(i, j) * u + c) * u + d] = sum;
                    }
                }
            }
        }
        let mut p444 = vec![0.0; n * n * n * u];
        for i in 0..n {
            for j in i..n {
                for k in j..n {
                    for d in 0..u {
                        let mut sum = 0.0;
                        for c in 0..u {
                            sum += p44[(pair(i, j) * u + c) * u + d] * a1(k, c);
                        }
                        p444[triple(i, j, k) * u + d] = sum;
                    }
                }
            }
        }
        for &(position, [i, j, k, l]) in &plan.d4 {
            let mut sum = 0.0;
            for a in 0..u {
                sum += f1[a]
                    * if packed[a] {
                        inner[a].d4.as_packed_slice()[position]
                    } else {
                        v4(a, [i, j, k, l])
                    };
            }
            for b in 0..u {
                sum += q3[triple(i, j, k) * u + b] * a1(l, b);
                sum += q3[triple(i, j, l) * u + b] * a1(k, b);
                sum += q3[triple(i, k, l) * u + b] * a1(j, b);
                sum += q3[triple(j, k, l) * u + b] * a1(i, b);
            }
            for b in 0..u {
                sum += q2[pair(i, j) * u + b] * v2(b, k, l);
                sum += q2[pair(i, k) * u + b] * v2(b, j, l);
                sum += q2[pair(i, l) * u + b] * v2(b, j, k);
            }
            for c in 0..u {
                sum += r2[triple(i, j, k) * u + c] * a1(l, c);
                sum += r2[triple(i, k, j) * u + c] * a1(l, c);
                sum += r2[triple(i, l, j) * u + c] * a1(k, c);
                sum += r2[triple(j, k, i) * u + c] * a1(l, c);
                sum += r2[triple(j, l, i) * u + c] * a1(k, c);
                sum += r2[triple(k, l, i) * u + c] * a1(j, c);
            }
            for d in 0..u {
                sum += p444[triple(i, j, k) * u + d] * a1(l, d);
            }
            out.d4.as_packed_mut_slice()[position] = sum;
        }
        out
    }

    /// `1/self`, evaluated as a scalar composition with the exact first-through-fourth
    /// derivatives of the reciprocal. The owned form reuses this value's packed derivative
    /// buffers in place. Outside [`crate::binary_scale::MARGIN`] (issue #356) the jet is divided
    /// by its value's power of two `s` first and the result divided by `s` again, `1 / x =
    /// (1 / s) (1 / (x / s))`, both exact: the derivatives `1 / x^k` are formed at a quotient in
    /// `[1, 2)`, so they stay normal numbers where the jet's own derivatives share its scale.
    pub fn reciprocal(&self) -> Self {
        self.clone().reciprocal_owned()
    }

    pub fn reciprocal_owned(self) -> Self {
        let scale = crate::binary_scale::binary_scale(self.value);
        if scale != 1.0 {
            return self
                .jet_scale(1.0 / scale)
                .reciprocal_owned()
                .jet_scale(1.0 / scale);
        }
        let x = self.value;
        compose_scalar_owned(
            self,
            &[
                1.0 / x,
                -1.0 / x.powi(2),
                2.0 / x.powi(3),
                -6.0 / x.powi(4),
                24.0 / x.powi(5),
            ],
        )
    }

    /// The standard normal CDF `Phi(self)` with the caller-supplied order-0 value, and derivatives
    /// *exactly* `phi`'s (via `Phi' = phi`, `Phi'' = phi'`, ... through
    /// `standard_normal_density_derivatives`'s closed-form Hermite identity). The censored
    /// likelihood no longer uses this: `-ln Phi` composed on a `Phi` value is not tail-stable, so
    /// it takes the `LogNdtr` special function instead (issue #249).
    pub fn standard_normal_cdf(&self, normal_cdf_value: f64) -> Self {
        self.clone().standard_normal_cdf_owned(normal_cdf_value)
    }

    pub fn standard_normal_cdf_owned(self, normal_cdf_value: f64) -> Self {
        let [phi0, phi1, phi2, phi3] = standard_normal_density_derivatives(self.value);
        let outer = [normal_cdf_value, phi0, phi1, phi2, phi3];
        compose_scalar_owned(self, &outer)
    }
}

/// The lane form: `L` carriers of one shape side by side, each lane the scalar carrier's
/// arithmetic (`higher_order_lanes_match_the_scalar_carrier_bit_for_bit`).
impl<const L: usize> HigherOrderDual<F64x<L>> {
    /// The carrier whose lane `l` is `lane(l)`, entry for entry. The lanes must agree in
    /// dimension, order and gradings: they do when every lane was seeded the same way, which is
    /// what makes them one lane group.
    pub fn from_lanes(lane: impl Fn(usize) -> HigherOrderDual) -> Self {
        let lanes: Vec<HigherOrderDual> = (0..L).map(lane).collect();
        let first = &lanes[0];
        for other in &lanes[1..] {
            assert!(
                DualNumber::lane_shape(other) == DualNumber::lane_shape(first),
                "the lanes of a higher-order carrier have one shape"
            );
        }
        let gather = |entries: &dyn Fn(&HigherOrderDual) -> &[f64]| -> Vec<F64x<L>> {
            (0..entries(first).len())
                .map(|entry| F64x::from_lanes(|lane| entries(&lanes[lane])[entry]))
                .collect()
        };
        HigherOrderDual {
            value: F64x::from_lanes(|lane| lanes[lane].value),
            d1: gather(&|lane| lane.d1.as_slice()),
            d2: Tensor2::from_flat_theta_linear(
                gather(&|lane| lane.d2.as_flat_slice()),
                first.d1.len(),
                first.d2.theta(),
            ),
            d3: Tensor3::from_packed(
                gather(&|lane| lane.d3.as_packed_slice()),
                first.d3.dim(),
                first.d3.grading(),
            ),
            d4: Tensor4::from_packed(
                gather(&|lane| lane.d4.as_packed_slice()),
                first.d4.dim(),
                first.d4.grading(),
            ),
            max_order: first.max_order,
        }
    }

    /// The scalar carrier in lane `lane`.
    pub fn lane(&self, lane: usize) -> HigherOrderDual {
        let scatter = |entries: &[F64x<L>]| -> Vec<f64> {
            entries.iter().map(|entry| entry.lane(lane)).collect()
        };
        HigherOrderDual {
            value: self.value.lane(lane),
            d1: scatter(&self.d1),
            d2: Tensor2::from_flat_theta_linear(
                scatter(self.d2.as_flat_slice()),
                self.d1.len(),
                self.d2.theta(),
            ),
            d3: Tensor3::from_packed(
                scatter(self.d3.as_packed_slice()),
                self.d3.dim(),
                self.d3.grading(),
            ),
            d4: Tensor4::from_packed(
                scatter(self.d4.as_packed_slice()),
                self.d4.dim(),
                self.d4.grading(),
            ),
            max_order: self.max_order,
        }
    }
}

impl<const L: usize> crate::lanes::LaneCarrier for HigherOrderDual<F64x<L>> {
    type One = HigherOrderDual;

    fn from_lanes(lane: impl Fn(usize) -> HigherOrderDual) -> Self {
        Self::from_lanes(lane)
    }

    fn lane(&self, lane: usize) -> HigherOrderDual {
        self.lane(lane)
    }
}

impl<const L: usize> crate::lanes::Laned<L> for HigherOrderDual {
    type Lanes = HigherOrderDual<F64x<L>>;
}

/// [`JetAlgebra`](crate::lanes::JetAlgebra) for the higher-order carrier over a scalar that is
/// not `f64`: the lane form (`F64x`) and the recording form (`Recorded`, issue #425). One body, so
/// the two are the same operations in the same order (the scalar carrier is `DualNumber`'s).
macro_rules! higher_order_jet_algebra {
    ([$($generics:tt)*], $scalar:ty) => {
        impl<$($generics)*> crate::lanes::JetAlgebra for HigherOrderDual<$scalar> {
            type Scalar = $scalar;

            fn constant(value: f64, dimension: usize) -> Self {
                <Self as crate::lanes::JetAlgebra>::from_value(<$scalar as LaneScalar>::splat(value), dimension)
            }

            // As the scalar carrier's constant: dense, of full order.
            fn from_value(value: $scalar, dimension: usize) -> Self {
                let mut out = Self::dimension_zeros(dimension, 4);
                out.value = value;
                out
            }

            fn value(&self) -> $scalar {
                self.value
            }

            fn dimension(&self) -> usize {
                Self::dimension(self)
            }

            fn add(&self, other: &Self) -> Self {
                self.clone()
                    .combine_owned(other, |left, right| left + right)
            }

            fn subtract(&self, other: &Self) -> Self {
                self.clone()
                    .combine_owned(other, |left, right| left - right)
            }

            fn multiply(&self, other: &Self) -> Self {
                self.clone().jet_multiply(other)
            }

            fn divide(&self, other: &Self) -> Self {
                self.clone().jet_divide(other)
            }

            fn scale(&self, factor: f64) -> Self {
                self.clone().jet_scale(<$scalar as LaneScalar>::splat(factor))
            }

            fn scale_by(&self, factor: $scalar) -> Self {
                self.clone().jet_scale(factor)
            }

            fn exp(&self) -> Self {
                let e = self.value.exp();
                compose_scalar_owned(self.clone(), &[e, e, e, e, e])
            }

            fn log(&self) -> (Self, <$scalar as LaneScalar>::Mask) {
                (
                    log_in_binary_units(self.clone(), log_outer, LaneScalar::ln),
                    self.value.at_most(<$scalar as LaneScalar>::splat(0.0)),
                )
            }

            fn add_owned(self, other: &Self) -> Self {
                self.combine_owned(other, |left, right| left + right)
            }

            fn subtract_owned(self, other: &Self) -> Self {
                self.combine_owned(other, |left, right| left - right)
            }

            fn multiply_owned(self, other: &Self) -> Self {
                self.jet_multiply(other)
            }

            fn divide_owned(self, other: &Self) -> Self {
                self.jet_divide(other)
            }

            fn scale_owned(self, factor: f64) -> Self {
                self.jet_scale(<$scalar as LaneScalar>::splat(factor))
            }

            fn scale_by_owned(self, factor: $scalar) -> Self {
                self.jet_scale(factor)
            }

            fn exp_owned(self) -> Self {
                let e = self.value.exp();
                compose_scalar_owned(self, &[e, e, e, e, e])
            }

            fn is_finite(&self) -> <$scalar as LaneScalar>::Mask {
                self.lanes_where(|entry| entry.is_finite())
            }

            /// The value alone: the scalar carrier reports no first-order gradient
            /// (`DualNumber::gradient_vector`), so its `is_exact_zero` asks nothing else.
            fn is_exact_zero(&self) -> <$scalar as LaneScalar>::Mask {
                self.value.equals(<$scalar as LaneScalar>::splat(0.0))
            }

            fn is_positive_zero(&self) -> <$scalar as LaneScalar>::Mask {
                self.lanes_where(|entry| entry.is_positive_zero())
            }

            fn entries_within(&self, bound: f64) -> Option<<$scalar as LaneScalar>::Mask> {
                self.jet_entries_within(bound)
            }

            fn add_positive_zero_owned(self) -> Self {
                self.jet_add_positive_zero()
            }

            fn select(mask: <$scalar as LaneScalar>::Mask, when_set: &Self, otherwise: &Self) -> Self {
                Self::jet_select(mask, when_set, otherwise)
            }
        }
    };
}

higher_order_jet_algebra!([const L: usize], F64x<L>);
higher_order_jet_algebra!([], crate::lanes::recorded::Recorded);

/// The logarithm of `f`, its derivatives formed by `outer` (the logarithm and its first four
/// derivatives at a point) and its value by `ln` (issue #356). Where every lane's value is within
/// [`crate::binary_scale::MARGIN`] binary orders of one this is `compose_scalar_owned(f,
/// outer(value))`, the arithmetic as it was. Otherwise `f` is divided by each lane's
/// [`crate::binary_scale::binary_scale`] first, the derivatives are formed at the quotient (in
/// `[1, 2)`, so `1 / x^4` is a normal number) and composed with the divided derivative tensors,
/// and the value is `ln` of the undivided value: `ln(x / s)` has every derivative of `ln(x)`.
/// A lane in units of one is multiplied by one, exactly.
fn log_in_binary_units<S: LaneScalar>(
    f: HigherOrderDual<S>,
    outer: impl Fn(S) -> [S; 5],
    ln: impl Fn(S) -> S,
) -> HigherOrderDual<S> {
    let x = f.value;
    let scale = x.binary_scale();
    if scale.equals(S::splat(1.0)).all() {
        return compose_scalar_owned(f, &outer(x));
    }
    let unit = f.jet_scale(S::splat(1.0) / scale);
    let at = outer(unit.value);
    let mut out = compose_scalar_owned(unit, &at);
    out.value = ln(x);
    out
}

/// The logarithm and its first four derivatives at `x0`, as [`DualNumber::log`] forms them.
pub(crate) fn log_outer<S: LaneScalar>(x0: S) -> [S; 5] {
    [
        x0.ln(),
        S::splat(1.0) / x0,
        S::splat(-1.0) / (x0 * x0),
        S::splat(2.0) / (x0 * x0 * x0),
        S::splat(-6.0) / (x0 * x0 * x0 * x0),
    ]
}

/// A literal of `dimension` coordinates as this thread builds one ([`with_graded_literals`]).
fn literal<S: LaneScalar>(value: S, dimension: usize) -> HigherOrderDual<S> {
    let mut out = match literal_shape(dimension) {
        Some((GradingPolicy::ThetaLinear, theta)) => HigherOrderDual::dimension_zeros_shaped(
            dimension,
            3,
            theta,
            Grading::gradient(theta),
            Grading::dense(),
        ),
        Some((GradingPolicy::Gradient, theta)) => HigherOrderDual::dimension_zeros_plain(
            dimension,
            3,
            Grading::gradient(theta),
            Grading::dense(),
        ),
        Some((GradingPolicy::Hessian, theta)) => HigherOrderDual::dimension_zeros_plain(
            dimension,
            4,
            Grading::hessian(theta),
            Grading::hessian(theta),
        ),
        Some((
            GradingPolicy::Dense
            | GradingPolicy::HessianVector
            | GradingPolicy::OccasionBlockGradient { .. },
            _,
        ))
        | None => HigherOrderDual::dimension_zeros(dimension, 4),
    };
    out.value = value;
    out
}

/// The tape's number over a recording at third or fourth order (issue #425): the carrier's own
/// operations over recorded numbers, as [`crate::fixed_jet`]'s first-order `RecordedTapeJet`.
/// Each decision the `f64` carrier makes by reading a value is a guard here, a function it
/// composes from a sequence is a call of the engine's own (`HostFunction::Outer`), and every
/// other read of a value pins it. The shapes (order, gradings) are host data, decided as the
/// `f64` carrier decides them, so a recording holds for one set of leaf shapes.
#[derive(Debug, Clone)]
pub(crate) struct RecordedHigherOrderTapeJet(pub(crate) HigherOrderDual<Recorded>);

use crate::lanes::recorded::{HostFunction, HostTest, OuterRule, Recorded};

impl RecordedHigherOrderTapeJet {
    /// `scale` by a number of the recording (a fused call's weight).
    pub(crate) fn scaled(&self, factor: Recorded) -> Self {
        Self(self.0.clone().jet_scale(factor))
    }

    /// `constant` of a number of the recording.
    pub(crate) fn lifted(value: Recorded, dimension: usize) -> Self {
        Self(literal(value, dimension))
    }

    /// Coordinate `index` at `value`, carried to first order.
    pub(crate) fn first_order(value: Recorded, dimension: usize, index: usize) -> Self {
        let mut out = HigherOrderDual::dimension_zeros(dimension, 1);
        out.value = value;
        out.d1[index] = LaneScalar::splat(1.0);
        Self(out)
    }

    /// `rule` of `self` by the carrier's chain rule, or the rule's own error where it has no
    /// value at `self`.
    fn outer(&self, rule: OuterRule) -> Result<Self> {
        let x = self.0.value;
        if !x.host_test(HostTest::Defined(rule)).all() {
            return Err(rule
                .sequence(x.recorded_value())
                .map(|_| ())
                .expect_err("a rule with no value at a point reports why"));
        }
        // At first order no further derivative is read, and a call may have no form where the
        // program runs.
        let orders = if self.0.max_order < 2 { 2 } else { 5 };
        let outer: Vec<Recorded> = (0..orders)
            .map(|order| x.host(HostFunction::Outer { rule, order }))
            .collect();
        Ok(Self(compose_scalar_owned(self.0.clone(), &outer)))
    }

    /// A gamma function: below the margin by the recurrence of
    /// [`crate::binary_scale::unary_in_binary_units`], which reads the value and so pins it.
    fn gamma(&self, rule: OuterRule, unary: crate::binary_scale::Unary) -> Result<Self> {
        if self.0.value.host_test(HostTest::BelowMargin).all() {
            return crate::binary_scale::unary_in_binary_units(self, unary)
                .expect("below the margin a gamma function is taken in binary units");
        }
        self.outer(rule)
    }

    /// The logarithm's sequence as the `f64` carrier's `log_owned` forms it: its powers by
    /// repeated squaring, as `powi` takes them.
    fn log_owned_outer(x: Recorded) -> [Recorded; 5] {
        let one: Recorded = LaneScalar::splat(1.0);
        let square = x * x;
        [
            x.ln(),
            one / x,
            <Recorded as LaneScalar>::splat(-1.0) / square,
            <Recorded as LaneScalar>::splat(2.0) / (x * square),
            <Recorded as LaneScalar>::splat(-6.0) / (square * square),
        ]
    }
}

impl DualNumber for RecordedHigherOrderTapeJet {
    fn constant(value: f64, dimension: usize) -> Self {
        Self(literal(LaneScalar::splat(value), dimension))
    }

    fn value(&self) -> f64 {
        self.0.value.pinned()
    }

    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn add(&self, other: &Self) -> Self {
        self.clone().add_owned(other)
    }

    fn subtract(&self, other: &Self) -> Self {
        self.clone().subtract_owned(other)
    }

    fn multiply(&self, other: &Self) -> Self {
        self.clone().multiply_owned(other)
    }

    fn divide(&self, other: &Self) -> Self {
        self.clone().divide_owned(other)
    }

    fn scale(&self, factor: f64) -> Self {
        self.clone().scale_owned(factor)
    }

    fn exp(&self) -> Self {
        self.clone().exp_owned()
    }

    fn log(&self) -> Result<Self> {
        if self.0.value.at_most(LaneScalar::splat(0.0)).all() {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(Self(log_in_binary_units(
            self.0.clone(),
            log_outer,
            LaneScalar::ln,
        )))
    }

    // `sin_outer` and `cos_outer`'s sequences; a tape that reads either is never made a program
    // (the `f64` carrier may take the pair from one fused call).
    fn sin(&self) -> Self {
        let x = self.0.value;
        let (s, c) = (x.host(HostFunction::Sin), x.host(HostFunction::Cos));
        Self(compose_scalar_owned(self.0.clone(), &[s, c, -s, -c, s]))
    }

    fn cos(&self) -> Self {
        let x = self.0.value;
        let (s, c) = (x.host(HostFunction::Sin), x.host(HostFunction::Cos));
        Self(compose_scalar_owned(self.0.clone(), &[c, -s, -c, s, c]))
    }

    fn asin(&self) -> Result<Self> {
        self.outer(OuterRule::Asin)
    }

    fn atan(&self) -> Self {
        self.outer(OuterRule::Atan)
            .expect("atan has a value everywhere")
    }

    fn sqrt(&self) -> Result<Self> {
        if !self.0.value.host_test(HostTest::EvenBinaryScaleIsOne).all() {
            return crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Sqrt,
            )
            .expect("outside the margin a square root is taken in binary units");
        }
        self.outer(OuterRule::Sqrt)
    }

    fn abs(&self) -> Self {
        self.outer(OuterRule::Abs)
            .expect("abs has a value everywhere")
    }

    fn lgamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Lgamma, crate::binary_scale::Unary::Lgamma)
    }

    fn digamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Digamma, crate::binary_scale::Unary::Digamma)
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            return self.gamma(OuterRule::Special(op), crate::binary_scale::Unary::Trigamma);
        }
        self.outer(OuterRule::Special(op))
    }

    fn min(&self, other: &Self) -> Self {
        if self.0.value.less_than(other.0.value).all() {
            self.clone()
        } else if other.0.value.less_than(self.0.value).all() {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if other.0.value.less_than(self.0.value).all() {
            self.clone()
        } else if self.0.value.less_than(other.0.value).all() {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn magnitude_exceeds(&self, other: &Self) -> bool {
        self.0.value.magnitude_exceeds(other.0.value)
    }

    fn negligible_pivot(&self, entries: &[Self], tolerance: f64) -> bool {
        self.0
            .value
            .negligible_pivot(entries.iter().map(|entry| entry.0.value), tolerance)
    }

    fn is_finite(&self) -> bool {
        <HigherOrderDual<Recorded> as crate::lanes::JetAlgebra>::is_finite(&self.0).all()
    }

    fn derivative_order(&self) -> usize {
        usize::from(self.0.max_order)
    }

    fn has_derivatives(&self) -> bool {
        let zero: Recorded = LaneScalar::splat(0.0);
        let mut none = <Recorded as LaneScalar>::Mask::splat(true);
        for entry in self
            .0
            .d1
            .iter()
            .chain(self.0.d2.as_flat_slice())
            .chain(self.0.d3.as_packed_slice())
            .chain(self.0.d4.as_packed_slice())
        {
            none = none.and(entry.equals(zero));
        }
        !none.all()
    }

    fn add_owned(self, other: &Self) -> Self {
        Self(self.0.combine_owned(&other.0, |left, right| left + right))
    }

    fn subtract_owned(self, other: &Self) -> Self {
        Self(self.0.combine_owned(&other.0, |left, right| left - right))
    }

    fn multiply_owned(self, other: &Self) -> Self {
        Self(self.0.jet_multiply(&other.0))
    }

    fn divide_owned(self, other: &Self) -> Self {
        Self(self.0.jet_divide(&other.0))
    }

    fn scale_owned(self, factor: f64) -> Self {
        Self(self.0.jet_scale(LaneScalar::splat(factor)))
    }

    fn exp_owned(self) -> Self {
        let e = self.0.value.exp();
        Self(compose_scalar_owned(self.0, &[e, e, e, e, e]))
    }

    fn log_owned(self) -> Result<Self> {
        if self.0.value.at_most(LaneScalar::splat(0.0)).all() {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(Self(log_in_binary_units(
            self.0,
            Self::log_owned_outer,
            LaneScalar::ln,
        )))
    }

    // `pow_dual`'s first branch on a guard that the base is positive; its others read the
    // operands, and so pin them.
    fn pow_owned(self, exponent: Self) -> Result<Self> {
        let zero: Recorded = LaneScalar::splat(0.0);
        if zero.less_than(self.0.value).all() {
            return Ok(exponent.multiply_owned(&self.log()?).exp_owned());
        }
        crate::pow_dual(self, exponent)
    }

    fn comparison_holds(comparison: crate::SelectComparison, lhs: &Self, rhs: &Self) -> bool {
        match comparison {
            crate::SelectComparison::Eq => lhs.0.value.equals(rhs.0.value),
            crate::SelectComparison::Gt => rhs.0.value.less_than(lhs.0.value),
            crate::SelectComparison::Ge => rhs.0.value.at_most(lhs.0.value),
        }
        .all()
    }

    fn magnitude_at_least(&self, bound: f64) -> bool {
        let bound: Recorded = LaneScalar::splat(bound);
        bound.at_most(self.0.value.abs()).all()
    }

    // The `f64` carrier reports no first-order gradient, so its zero test reads the value alone.
    fn is_exact_zero(&self) -> bool {
        self.0.value.equals(LaneScalar::splat(0.0)).all()
    }

    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.0.value += LaneScalar::splat(c);
        self
    }

    fn is_positive_zero(&self) -> bool {
        <HigherOrderDual<Recorded> as crate::lanes::JetAlgebra>::is_positive_zero(&self.0).all()
    }

    fn add_positive_zero_owned(self) -> Self {
        Self(self.0.jet_add_positive_zero())
    }
}

impl DualNumber for HigherOrderDual {
    fn as_higher_order(&self) -> Option<&HigherOrderDual> {
        Some(self)
    }

    fn as_higher_order_mut(&mut self) -> Option<&mut HigherOrderDual> {
        Some(self)
    }

    fn constant(value: f64, dimension: usize) -> Self {
        literal(value, dimension)
    }

    fn lane_shape(&self) -> crate::lanes::LaneShape {
        crate::lanes::LaneShape {
            dimension: self.d1.len(),
            max_order: self.max_order,
            gradings: Some((self.d3.grading(), self.d4.grading(), self.d4.packed_len())),
            d2_theta: self.d2.theta(),
        }
    }

    fn duplicate_into(&self, mut buffer: Self) -> Self {
        // Every shape must match before anything is copied: a partial copy into `buffer` that is
        // then abandoned for a clone would be harmless, but a half-written result never is.
        if buffer.d1.len() == self.d1.len()
            && buffer.d3.grading() == self.d3.grading()
            && buffer.d4.grading() == self.d4.grading()
            && buffer.d2.copy_from_same_shape(&self.d2)
            && buffer.d3.copy_from_same_shape(&self.d3)
            && buffer.d4.copy_from_same_shape(&self.d4)
        {
            buffer.value = self.value;
            buffer.d1.copy_from_slice(&self.d1);
            buffer.max_order = self.max_order;
            buffer
        } else {
            self.clone()
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        HigherOrderDual::dimension(self)
    }

    fn add(&self, other: &Self) -> Self {
        self.clone().add_owned(other)
    }

    fn subtract(&self, other: &Self) -> Self {
        self.clone().subtract_owned(other)
    }

    fn multiply(&self, other: &Self) -> Self {
        self.clone().multiply_owned(other)
    }

    fn divide(&self, other: &Self) -> Self {
        self.clone().divide_owned(other)
    }

    fn scale(&self, factor: f64) -> Self {
        self.clone().scale_owned(factor)
    }

    fn exp(&self) -> Self {
        let e = math::exp(self.value);
        compose_scalar(self, &[e, e, e, e, e])
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(log_in_binary_units(self.clone(), log_outer, LaneScalar::ln))
    }

    fn sin(&self) -> Self {
        compose_scalar(self, &sin_outer(self.value))
    }

    fn cos(&self) -> Self {
        compose_scalar(self, &cos_outer(self.value))
    }

    fn asin(&self) -> Result<Self> {
        Ok(compose_scalar(self, &asin_outer(self.value)?))
    }

    fn atan(&self) -> Self {
        compose_scalar(self, &atan_outer(self.value))
    }

    fn sqrt(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        Ok(compose_scalar(self, &sqrt_outer(self.value)?))
    }

    fn abs(&self) -> Self {
        compose_scalar(self, &abs_outer(self.value))
    }

    fn lgamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        Ok(compose_scalar(self, &lgamma_outer(self.value)?))
    }

    fn digamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        Ok(compose_scalar(self, &digamma_outer(self.value)?))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
        Ok(compose_scalar(self, &special_unary_outer(op, self.value)?))
    }

    fn min(&self, other: &Self) -> Self {
        if self.value < other.value {
            self.clone()
        } else if other.value < self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if self.value > other.value {
            self.clone()
        } else if other.value > self.value {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn add_owned(self, other: &Self) -> Self {
        self.combine_owned(other, |left, right| left + right)
    }

    fn subtract_owned(self, other: &Self) -> Self {
        self.combine_owned(other, |left, right| left - right)
    }

    fn multiply_owned(self, other: &Self) -> Self {
        self.jet_multiply(other)
    }

    fn divide_owned(self, other: &Self) -> Self {
        self.jet_divide(other)
    }

    fn scale_owned(self, factor: f64) -> Self {
        self.jet_scale(factor)
    }

    fn exp_owned(self) -> Self {
        let e = math::exp(self.value);
        compose_scalar_owned(self, &[e, e, e, e, e])
    }

    fn log_owned(self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(log_in_binary_units(
            self,
            |x: f64| {
                [
                    math::ln(x),
                    1.0 / x,
                    -1.0 / x.powi(2),
                    2.0 / x.powi(3),
                    -6.0 / x.powi(4),
                ]
            },
            math::ln,
        ))
    }

    fn sin_owned(self) -> Self {
        let outer = sin_outer(self.value);
        compose_scalar_owned(self, &outer)
    }

    fn cos_owned(self) -> Self {
        let outer = cos_outer(self.value);
        compose_scalar_owned(self, &outer)
    }

    fn asin_owned(self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(compose_scalar_owned(self, &outer))
    }

    fn atan_owned(self) -> Self {
        let outer = atan_outer(self.value);
        compose_scalar_owned(self, &outer)
    }

    fn sqrt_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        let outer = sqrt_outer(self.value)?;
        Ok(compose_scalar_owned(self, &outer))
    }

    fn abs_owned(self) -> Self {
        let outer = abs_outer(self.value);
        compose_scalar_owned(self, &outer)
    }

    fn lgamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        let outer = lgamma_outer(self.value)?;
        Ok(compose_scalar_owned(self, &outer))
    }

    fn digamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        let outer = digamma_outer(self.value)?;
        Ok(compose_scalar_owned(self, &outer))
    }

    fn special_unary_owned(self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                &self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
        let outer = special_unary_outer(op, self.value)?;
        Ok(compose_scalar_owned(self, &outer))
    }

    fn min_owned(self, other: &Self) -> Self {
        if self.value < other.value {
            self
        } else if other.value < self.value {
            other.clone()
        } else {
            self.add_owned(other).scale_owned(0.5)
        }
    }

    fn max_owned(self, other: &Self) -> Self {
        if self.value > other.value {
            self
        } else if other.value > self.value {
            other.clone()
        } else {
            self.add_owned(other).scale_owned(0.5)
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite()
            && self.d1.iter().all(|x| x.is_finite())
            && self.d2.is_finite()
            && self.d3.is_finite()
            && self.d4.is_finite()
    }

    fn entries_within(&self, bound: f64) -> Option<bool> {
        self.jet_entries_within(bound)
    }

    fn derivative_order(&self) -> usize {
        usize::from(self.max_order)
    }

    fn has_derivatives(&self) -> bool {
        self.d1
            .iter()
            .chain(self.d2.as_flat_slice())
            .chain(self.d3.as_packed_slice())
            .chain(self.d4.as_packed_slice())
            .any(|d| *d != 0.0)
    }

    /// Issue #123: the default `add_scalar_owned` builds `Self::constant(c, dimension)` — a full
    /// dense-width `Tensor3`/`Tensor4` allocation (`Grading::dense()`) — purely to add a scalar
    /// that has no derivative at any order. Skip that allocation entirely: a constant's derivative
    /// is zero everywhere, so `d1`/`d2`/`d3`/`d4`/`max_order`/grading are all provably unchanged by
    /// adding one, leaving only `value` to update.
    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.value += c;
        self
    }

    fn is_positive_zero(&self) -> bool {
        crate::is_positive_zero(self.value)
            && [
                self.d1.as_slice(),
                self.d2.as_flat_slice(),
                self.d3.as_packed_slice(),
                self.d4.as_packed_slice(),
            ]
            .into_iter()
            .flatten()
            .copied()
            .all(crate::is_positive_zero)
    }

    fn add_positive_zero_owned(self) -> Self {
        self.jet_add_positive_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(n: usize, index: usize, value: f64) -> HigherOrderDual {
        let mut d = HigherOrderDual::constant(value, n);
        d.d1[index] = 1.0;
        d
    }

    #[test]
    fn a_composition_by_faa_di_bruno_is_the_jet_of_the_function_of_its_arguments() {
        // `g(h(x))` two ways: `compose_through` of `g`'s jet in its arguments with `h`'s jets,
        // and `g` evaluated on `h`'s jets; every retained slot agrees to rounding, on a dense
        // carrier and on the two gradings the Laplace closures run under.
        let g = |u: &[HigherOrderDual]| {
            u[0].multiply(&u[1])
                .add(&u[2].exp())
                .add(&u[0].multiply(&u[1]).multiply(&u[2]).multiply(&u[2]))
                .add(&u[1].divide(&u[0].add(&u[2].multiply(&u[2]))))
        };
        for (policy, theta, order) in [
            (GradingPolicy::Dense, 0, 4),
            (GradingPolicy::Hessian, 2, 4),
            (GradingPolicy::Gradient, 2, 3),
        ] {
            let n = 5;
            let x: Vec<HigherOrderDual> = (0..n)
                .map(|i| {
                    HigherOrderDual::seeded_coordinate_through_order(
                        0.3 + 0.2 * i as f64,
                        n,
                        order,
                        theta,
                        policy,
                        i,
                        [1.0, 0.0, 0.0, 0.0],
                        None,
                    )
                })
                .collect();
            let inner = vec![
                x[0].multiply(&x[2]).exp(),
                x[1].add(&x[3].multiply(&x[3])).add(&x[4].multiply(&x[0])),
                x[2].divide(&x[4].add(&x[1])),
            ];
            let local: Vec<HigherOrderDual> = inner
                .iter()
                .enumerate()
                .map(|(a, value)| {
                    HigherOrderDual::seeded_coordinate_through_order(
                        value.value,
                        inner.len(),
                        order,
                        0,
                        GradingPolicy::Dense,
                        a,
                        [1.0, 0.0, 0.0, 0.0],
                        None,
                    )
                })
                .collect();
            let composed = HigherOrderDual::compose_through(&g(&local), &inner, &inner[0]);
            let direct = g(&inner);
            let close = |left: f64, right: f64, slot: &str| {
                assert!(
                    (left - right).abs() <= 1e-12 * right.abs().max(1.0),
                    "{policy:?} {slot}: composed {left} against {right}"
                );
            };
            close(composed.value, direct.value, "value");
            for i in 0..n {
                close(composed.d1[i], direct.d1[i], "d1");
                for j in 0..n {
                    close(composed.d2.get(i, j), direct.d2.get(i, j), "d2");
                    for k in 0..n {
                        assert_eq!(composed.d3.retains([i, j, k]), direct.d3.retains([i, j, k]));
                        if direct.d3.retains([i, j, k]) {
                            close(composed.d3[[i, j, k]], direct.d3[[i, j, k]], "d3");
                        }
                        for l in (0..n).filter(|_| order >= 4) {
                            if direct.d4.retains([i, j, k, l]) {
                                close(composed.d4[[i, j, k, l]], direct.d4[[i, j, k, l]], "d4");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn embed_scatters_local_derivatives_to_slot_map_and_zeros_elsewhere() {
        // A dual with nontrivial d1..d4 (max_order defaults to 4, dense grading).
        let x = seeded(3, 0, 1.3);
        let y = seeded(3, 1, 0.6);
        let z = seeded(3, 2, 2.1);
        let dual = x.multiply(&y).add(&z.exp());
        let slot_map = [1usize, 4, 6];
        let n = 8;
        let embedded = dual.embed(&slot_map, n, 0);
        assert_eq!(embedded.value, dual.value);
        assert_eq!(embedded.dimension(), n);
        // Every local index's derivative reappears at its mapped global index...
        for (local, &global) in slot_map.iter().enumerate() {
            assert_eq!(embedded.d1[global], dual.d1[local]);
        }
        for (li, &gi) in slot_map.iter().enumerate() {
            for (lj, &gj) in slot_map.iter().enumerate() {
                assert_eq!(embedded.d2[gi][gj], dual.d2[li][lj]);
            }
        }
        for (a, &ga) in slot_map.iter().enumerate() {
            for (b, &gb) in slot_map.iter().enumerate() {
                for (c, &gc) in slot_map.iter().enumerate() {
                    assert_eq!(embedded.d3[[ga, gb, gc]], dual.d3[[a, b, c]]);
                    assert_eq!(embedded.d4[[ga, gb, gc, gc]], dual.d4[[a, b, c, c]]);
                }
            }
        }
        // ...and every global index outside the slot map is exactly zero at every order.
        for outside in (0..n).filter(|index| !slot_map.contains(index)) {
            assert_eq!(embedded.d1[outside], 0.0);
            for other in 0..n {
                assert_eq!(embedded.d2[outside][other], 0.0);
                assert_eq!(embedded.d2[other][outside], 0.0);
            }
        }
        for &idx in retained_indices_order4(n, embedded.d4.grading()).iter() {
            if idx.iter().any(|g| !slot_map.contains(g)) {
                assert_eq!(
                    embedded.d4[idx], 0.0,
                    "{idx:?} should be zero (touches an unmapped slot)"
                );
            }
        }
    }

    #[test]
    fn embed_with_a_wider_theta_count_matches_widen_structural_style_relabeling() {
        // p=2 theta-typed, q=2 eta-typed locally; widen by inserting r=1 fresh theta slot ahead
        // of the eta block, mirroring mantra_engine::widen_structural's own remap exactly.
        let (p, r, q) = (2, 1, 2);
        let mut dual = HigherOrderDual::dimension_zeros_graded(
            p + q,
            2,
            crate::Grading::hessian(p),
            crate::Grading::dense(),
        );
        dual.value = 4.2;
        for i in 0..p + q {
            dual.d1[i] = (i + 1) as f64;
            for j in 0..p + q {
                dual.d2[i][j] = ((i + 1) * (j + 1)) as f64;
            }
        }
        let slot_map: Vec<usize> = (0..p).chain((p..p + q).map(|k| p + r + (k - p))).collect();
        let embedded = dual.embed(&slot_map, p + r + q, p + r);
        assert_eq!(embedded.d3.grading(), crate::Grading::hessian(p + r));
        // The theta block keeps its own values; the eta block shifts right by r; the newly
        // inserted residual block [p, p+r) is exactly zero (no source coordinate maps there).
        for i in 0..p {
            assert_eq!(embedded.d1[i], dual.d1[i]);
        }
        for k in p..p + r {
            assert_eq!(embedded.d1[k], 0.0);
        }
        for (local, &global) in slot_map.iter().enumerate().skip(p) {
            assert_eq!(embedded.d1[global], dual.d1[local]);
        }
    }

    #[test]
    fn consuming_operations_match_borrowed_compatibility_surface() {
        let x = seeded(4, 1, 1.7);
        let y = seeded(4, 3, 0.8);
        assert_eq!(x.add(&y), x.clone().add_owned(&y));
        assert_eq!(x.subtract(&y), x.clone().subtract_owned(&y));
        assert_eq!(x.multiply(&y), x.clone().multiply_owned(&y));
        assert_eq!(x.divide(&y), x.clone().divide_owned(&y));
        assert_eq!(x.exp(), x.clone().exp_owned());
        assert_eq!(x.log().unwrap(), x.clone().log_owned().unwrap());
        assert_eq!(x.sin(), x.clone().sin_owned());
        assert_eq!(x.sqrt().unwrap(), x.clone().sqrt_owned().unwrap());
    }

    /// A dual with a distinct nonzero value in every slot its gradings retain, so any
    /// mis-ordered, dropped or mis-addressed Leibniz term changes the result.
    fn filled(n: usize, g3: Grading, g4: Grading, seed: f64) -> HigherOrderDual {
        let mut d = HigherOrderDual::dimension_zeros_graded(n, 4, g3, g4);
        let mut counter = seed;
        let mut next = || {
            counter += 0.173;
            1.0 + math::sin(counter * 7.31) * 0.45
        };
        d.value = next();
        for i in 0..n {
            d.d1[i] = next();
        }
        for i in 0..n {
            for j in i..n {
                let v = next();
                d.d2[i][j] = v;
                d.d2[j][i] = v;
            }
        }
        for &idx in retained_indices_order3(n, g3).iter() {
            d.d3[idx] = next();
        }
        for &idx in retained_indices_order4(n, g4).iter() {
            d.d4[idx] = next();
        }
        d
    }

    /// The pre-plan algorithm: `leibniz_sum` through `Index`, one slot at a time.
    fn reference_product(
        f: &HigherOrderDual,
        g: &HigherOrderDual,
        divide: bool,
    ) -> HigherOrderDual {
        let n = f.dimension();
        let r3 = effective_grading(f.d3.grading(), g.d3.grading());
        let r4 = effective_grading(f.d4.grading(), g.d4.grading());
        let mut h = HigherOrderDual::dimension_zeros_graded(n, 4, r3, r4);
        if divide {
            h.value = f.value / g.value;
            for i in 0..n {
                h.d1[i] = (f.d1[i] - leibniz_sum(&h, g, &[i], true)) / g.value;
            }
            for i in 0..n {
                for j in i..n {
                    let v = (f.d2[i][j] - leibniz_sum(&h, g, &[i, j], true)) / g.value;
                    h.d2[i][j] = v;
                    h.d2[j][i] = v;
                }
            }
            for &idx in retained_indices_order3(n, r3).iter() {
                h.d3[idx] = (f.d3[idx] - leibniz_sum(&h, g, &idx, true)) / g.value;
            }
            for &idx in retained_indices_order4(n, r4).iter() {
                h.d4[idx] = (f.d4[idx] - leibniz_sum(&h, g, &idx, true)) / g.value;
            }
        } else {
            h.value = f.value * g.value;
            for i in 0..n {
                h.d1[i] = leibniz_sum(f, g, &[i], false);
            }
            for i in 0..n {
                for j in i..n {
                    let v = leibniz_sum(f, g, &[i, j], false);
                    h.d2[i][j] = v;
                    h.d2[j][i] = v;
                }
            }
            for &idx in retained_indices_order3(n, r3).iter() {
                h.d3[idx] = leibniz_sum(f, g, &idx, false);
            }
            for &idx in retained_indices_order4(n, r4).iter() {
                h.d4[idx] = leibniz_sum(f, g, &idx, false);
            }
        }
        h
    }

    /// The per-index sum/difference `add_owned`/`subtract_owned` used before the packed-slice
    /// zip and the sum plan.
    fn reference_sum(f: &HigherOrderDual, g: &HigherOrderDual, subtract: bool) -> HigherOrderDual {
        let n = f.dimension();
        let r3 = effective_grading(f.d3.grading(), g.d3.grading());
        let r4 = effective_grading(f.d4.grading(), g.d4.grading());
        let op = |a: f64, b: f64| if subtract { a - b } else { a + b };
        let mut h = HigherOrderDual::dimension_zeros_graded(n, 4, r3, r4);
        h.value = op(f.value, g.value);
        for i in 0..n {
            h.d1[i] = op(f.d1[i], g.d1[i]);
            for j in 0..n {
                h.d2[i][j] = op(f.d2[i][j], g.d2[i][j]);
            }
        }
        for &idx in retained_indices_order3(n, r3).iter() {
            h.d3[idx] = op(f.d3[idx], g.d3[idx]);
        }
        for &idx in retained_indices_order4(n, r4).iter() {
            h.d4[idx] = op(f.d4[idx], g.d4[idx]);
        }
        h
    }

    #[test]
    fn planned_products_are_bitwise_identical_to_the_indexed_leibniz_sum() {
        let n = 5;
        let dense = Grading::dense();
        let hessian = Grading::hessian(2);
        let gradient = Grading::gradient(2);
        // graded x graded, graded x dense literal, dense x graded, and dense x dense: every
        // operand-grading combination a `generic_ode` solve produces.
        let combos = [
            (dense, dense),
            (hessian, hessian),
            (gradient, gradient),
            (hessian, dense),
            (dense, hessian),
            (gradient, dense),
            (dense, gradient),
        ];
        for (index, &(fg, gg)) in combos.iter().enumerate() {
            let f = filled(n, fg, fg, 0.3 + index as f64);
            let g = filled(n, gg, gg, 1.9 + index as f64);
            let product = f.clone().multiply_owned(&g);
            let reference = reference_product(&f, &g, false);
            assert_eq!(product, reference, "multiply, combo {index}");
            let quotient = f.clone().divide_owned(&g);
            let reference = reference_product(&f, &g, true);
            assert_eq!(quotient, reference, "divide, combo {index}");
            for subtract in [false, true] {
                let sum = if subtract {
                    f.clone().subtract_owned(&g)
                } else {
                    f.clone().add_owned(&g)
                };
                let reference = reference_sum(&f, &g, subtract);
                assert_eq!(sum, reference, "subtract={subtract}, combo {index}");
            }
        }
    }

    /// The pre-plan `compose_scalar_owned`: every slot read and written through `Index`.
    fn reference_compose(f: &HigherOrderDual, outer: &[f64]) -> HigherOrderDual {
        let n = f.dimension();
        let order = (outer.len() - 1).min(f.max_order as usize);
        let mut h = f.clone();
        if order < 4 && f.max_order >= 4 {
            h = h.truncate_to_third_order();
        }
        h.max_order = order as u8;
        if order >= 4 {
            for &[i, j, k, l] in retained_indices_order4(n, f.d4.grading()).iter() {
                let (fi, fj, fk, fl) = (h.d1[i], h.d1[j], h.d1[k], h.d1[l]);
                let value = outer[1] * h.d4[[i, j, k, l]]
                    + outer[2]
                        * (h.d3[[i, j, k]] * fl
                            + h.d3[[i, j, l]] * fk
                            + h.d3[[i, k, l]] * fj
                            + h.d3[[j, k, l]] * fi
                            + h.d2[i][j] * h.d2[k][l]
                            + h.d2[i][k] * h.d2[j][l]
                            + h.d2[i][l] * h.d2[j][k])
                    + outer[3]
                        * (h.d2[i][j] * fk * fl
                            + h.d2[i][k] * fj * fl
                            + h.d2[i][l] * fj * fk
                            + h.d2[j][k] * fi * fl
                            + h.d2[j][l] * fi * fk
                            + h.d2[k][l] * fi * fj)
                    + outer[4] * fi * fj * fk * fl;
                h.d4[[i, j, k, l]] = value;
            }
        }
        if order >= 3 {
            for &[i, j, k] in retained_indices_order3(n, h.d3.grading()).iter() {
                let value = outer[1] * h.d3[[i, j, k]]
                    + outer[2]
                        * (h.d2[i][j] * h.d1[k] + h.d2[i][k] * h.d1[j] + h.d2[j][k] * h.d1[i])
                    + outer[3] * h.d1[i] * h.d1[j] * h.d1[k];
                h.d3[[i, j, k]] = value;
            }
        }
        for i in 0..n {
            for j in i..n {
                let value = outer[1] * h.d2[i][j] + outer[2] * h.d1[i] * h.d1[j];
                h.d2[i][j] = value;
                h.d2[j][i] = value;
            }
        }
        for derivative in &mut h.d1 {
            *derivative *= outer[1];
        }
        h.value = outer[0];
        h
    }

    #[test]
    fn planned_composition_is_bitwise_identical_to_the_indexed_algorithm() {
        let n = 5;
        for (index, grading) in [Grading::dense(), Grading::hessian(2), Grading::gradient(2)]
            .into_iter()
            .enumerate()
        {
            let f = filled(n, grading, grading, 0.7 + index as f64);
            for outer in [
                &[1.3, 0.9, -0.4, 0.25, 0.6][..],
                &[1.3, 0.9, -0.4, 0.25][..],
            ] {
                assert_eq!(
                    compose_scalar_owned(f.clone(), outer),
                    reference_compose(&f, outer),
                    "grading {index}, outer length {}",
                    outer.len()
                );
            }
        }
    }

    /// `d`'s twin under `GradingPolicy::ThetaLinear`: every slot it retains copied, the
    /// theta-by-theta block of `d2` dropped.
    fn theta_linear_twin(d: &HigherOrderDual, theta: usize) -> HigherOrderDual {
        let n = d.dimension();
        let mut twin = HigherOrderDual::dimension_zeros_shaped(
            n,
            d.max_order,
            theta,
            d.d3.grading(),
            d.d4.grading(),
        );
        twin.value = d.value;
        twin.d1.clone_from(&d.d1);
        for i in 0..n {
            for j in twin.d2.first_column_from(i)..n {
                twin.d2.set_symmetric(i, j, d.d2[i][j]);
            }
        }
        twin.d3 = d.d3.clone();
        twin.d4 = d.d4.clone();
        twin
    }

    /// Every slot `theta_linear` stores equals `gradient`'s, bit for bit, and the dropped block
    /// reads as zero.
    fn assert_retained_equal(
        theta_linear: &HigherOrderDual,
        gradient: &HigherOrderDual,
        what: &str,
    ) {
        let n = gradient.dimension();
        let theta = theta_linear.d2.theta();
        assert!(theta > 0, "{what}: the result kept its theta-linear d2");
        assert_eq!(
            theta_linear.value.to_bits(),
            gradient.value.to_bits(),
            "{what}: value"
        );
        for i in 0..n {
            assert_eq!(
                theta_linear.d1[i].to_bits(),
                gradient.d1[i].to_bits(),
                "{what}: d1[{i}]"
            );
            for j in 0..n {
                let expected = if i < theta && j < theta {
                    0.0
                } else {
                    gradient.d2[i][j]
                };
                assert_eq!(
                    theta_linear.d2.get(i, j).to_bits(),
                    expected.to_bits(),
                    "{what}: d2[{i}][{j}]"
                );
            }
        }
        assert_eq!(
            theta_linear.d3.grading(),
            gradient.d3.grading(),
            "{what}: d3 grading"
        );
        for &idx in retained_indices_order3(n, gradient.d3.grading()).iter() {
            assert_eq!(
                theta_linear.d3[idx].to_bits(),
                gradient.d3[idx].to_bits(),
                "{what}: d3{idx:?}"
            );
        }
    }

    /// Issue #103: dropping the theta-by-theta block of `d2` drops nothing the `Gradient`
    /// grading's retained slots read. Every operation on theta-linear operands (and on a
    /// theta-linear operand with a dense literal, in either position) gives `Gradient`'s retained
    /// slots bit for bit. Fails under: a product, quotient or composition that reads a dropped
    /// slot as anything but the zero its retained outputs never need, a sum with a literal that
    /// keeps the literal's layout, or an embed/fold that loses the layout.
    #[test]
    fn theta_linear_d2_gives_the_gradient_grading_bit_for_bit() {
        let (n, theta) = (6, 3);
        let gradient = Grading::gradient(theta);
        let f = filled(n, gradient, Grading::dense(), 0.4).truncate_to_third_order();
        let g = filled(n, gradient, Grading::dense(), 2.2).truncate_to_third_order();
        let literal = HigherOrderDual::constant(1.7, n);
        let (tf, tg) = (theta_linear_twin(&f, theta), theta_linear_twin(&g, theta));
        assert_eq!(tf.d2.as_flat_slice().len(), n * n - theta * theta);
        assert_retained_equal(&tf.multiply(&tg), &f.multiply(&g), "f g");
        assert_retained_equal(&tf.divide(&tg), &f.divide(&g), "f / g");
        assert_retained_equal(&tf.add(&tg), &f.add(&g), "f + g");
        assert_retained_equal(&tf.subtract(&tg), &f.subtract(&g), "f - g");
        assert_retained_equal(&literal.multiply(&tf), &literal.multiply(&f), "c f");
        assert_retained_equal(&tf.multiply(&literal), &f.multiply(&literal), "f c");
        assert_retained_equal(&literal.divide(&tf), &literal.divide(&f), "c / f");
        assert_retained_equal(&tf.divide(&literal), &f.divide(&literal), "f / c");
        assert_retained_equal(&literal.add(&tf), &literal.add(&f), "c + f");
        assert_retained_equal(&literal.subtract(&tf), &literal.subtract(&f), "c - f");
        assert_retained_equal(&tf.exp(), &f.exp(), "exp f");
        assert_retained_equal(&tf.log().unwrap(), &f.log().unwrap(), "log f");
        assert_retained_equal(&tf.sin(), &f.sin(), "sin f");
        assert_retained_equal(&tf.reciprocal(), &f.reciprocal(), "1 / f");
        assert_retained_equal(
            &tf.special_unary(crate::SpecialUnary::Tanh).unwrap(),
            &f.special_unary(crate::SpecialUnary::Tanh).unwrap(),
            "tanh f",
        );
        // Widened as `mantra_engine::widen_structural` widens: two theta-typed slots inserted.
        let slot_map: Vec<usize> = (0..theta).chain(theta + 2..n + 2).collect();
        assert_retained_equal(
            &tf.embed(&slot_map, n + 2, theta + 2),
            &f.embed(&slot_map, n + 2, theta + 2),
            "embed",
        );
        let shared: Vec<usize> = vec![0, 0, 1, 2, 3, 4];
        assert_retained_equal(&tf.fold(&shared, 5, 2), &f.fold(&shared, 5, 2), "fold");
        let seeded = |policy| {
            HigherOrderDual::seeded_coordinate_through_order(
                0.8,
                n,
                3,
                theta,
                policy,
                1,
                [1.1, 0.3, -0.2, 0.1],
                Some((4, 0.6)),
            )
        };
        assert_retained_equal(
            &seeded(GradingPolicy::ThetaLinear),
            &seeded(GradingPolicy::Gradient),
            "seeded",
        );
    }

    /// `duplicate_into` equals `clone` whatever the buffer holds, and reuses the buffer's storage
    /// only when its shape matches. Fails under: a copy that skips a tensor, or a shape check that
    /// lets a differently graded buffer be overwritten in place.
    #[test]
    fn duplicate_into_equals_clone_and_reuses_a_matching_buffer() {
        let n = 5;
        let hessian = Grading::hessian(2);
        let source = filled(n, hessian, hessian, 0.4);
        let same_shape = filled(n, hessian, hessian, 2.2);
        let buffer_d1 = same_shape.d1.as_ptr();
        let copy = source.duplicate_into(same_shape);
        assert_eq!(copy, source);
        assert_eq!(copy.d1.as_ptr(), buffer_d1, "matching buffer is reused");
        for other in [
            filled(n, Grading::dense(), Grading::dense(), 1.1),
            filled(n, Grading::gradient(2), Grading::hessian(2), 1.3),
            filled(n + 1, hessian, hessian, 1.7),
            HigherOrderDual::constant(0.0, 0),
        ] {
            assert_eq!(source.duplicate_into(other), source);
        }
    }

    fn assert_symmetric(d: &HigherOrderDual, tolerance: f64) {
        let n = d.dimension();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (d.d2[i][j] - d.d2[j][i]).abs() < tolerance,
                    "d2 asymmetric at ({i},{j})"
                );
                for k in 0..n {
                    let perms = [
                        d.d3[[i, j, k]],
                        d.d3[[i, k, j]],
                        d.d3[[j, i, k]],
                        d.d3[[j, k, i]],
                        d.d3[[k, i, j]],
                        d.d3[[k, j, i]],
                    ];
                    for p in perms {
                        assert!(
                            (p - d.d3[[i, j, k]]).abs() < tolerance,
                            "d3 asymmetric at ({i},{j},{k})"
                        );
                    }
                }
            }
        }
    }

    /// Central-difference oracle for an arbitrary scalar function of `n` variables, used to
    /// validate `HigherOrderDual` arithmetic independently of its own combinatorial derivation —
    /// evaluates the *value* only (via `f64` arithmetic mirroring the dual expression), so it
    /// shares no code with `compose_scalar`/`leibniz_sum`.
    fn fd_partial(f: impl Fn(&[f64]) -> f64, x: &[f64], idx: &[usize], h: f64) -> f64 {
        match idx.len() {
            1 => {
                let mut xp = x.to_vec();
                let mut xm = x.to_vec();
                xp[idx[0]] += h;
                xm[idx[0]] -= h;
                (f(&xp) - f(&xm)) / (2.0 * h)
            }
            2 => {
                let (i, j) = (idx[0], idx[1]);
                if i == j {
                    let mut xp = x.to_vec();
                    let mut xm = x.to_vec();
                    xp[i] += h;
                    xm[i] -= h;
                    (f(&xp) - 2.0 * f(x) + f(&xm)) / (h * h)
                } else {
                    let mut pp = x.to_vec();
                    let mut pm = x.to_vec();
                    let mut mp = x.to_vec();
                    let mut mm = x.to_vec();
                    pp[i] += h;
                    pp[j] += h;
                    pm[i] += h;
                    pm[j] -= h;
                    mp[i] -= h;
                    mp[j] += h;
                    mm[i] -= h;
                    mm[j] -= h;
                    (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * h)
                }
            }
            _ => unreachable!("test helper only exercises orders 1 and 2 directly"),
        }
    }

    #[test]
    fn multiply_matches_finite_differences_and_is_symmetric() {
        let n = 3;
        let a = seeded(n, 0, 1.3);
        let b = seeded(n, 1, -0.7);
        let mut c = HigherOrderDual::constant(0.9, n);
        c.d1[2] = 1.0;
        let product = a.multiply(&b).multiply(&c);
        assert_symmetric(&product, 1e-6);

        let f = |x: &[f64]| x[0] * x[1] * x[2];
        let x0 = [1.3, -0.7, 0.9];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (product.d1[i] - fd1).abs() < 1e-6,
                "d1[{i}]={}, fd={fd1}",
                product.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (product.d2[i][j] - fd2).abs() < 1e-4,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    product.d2[i][j]
                );
            }
        }
        // Third derivative of x0*x1*x2 along (0,1,2) is exactly 1 everywhere; a strong,
        // hand-checkable closed-form target independent of any FD stencil.
        assert!((product.d3[[0, 1, 2]] - 1.0).abs() < 1e-10);
        assert!((product.d3[[0, 0, 0]]).abs() < 1e-10);
        assert!((product.d4[[0, 1, 2, 0]]).abs() < 1e-10);
    }

    #[test]
    fn divide_recovers_multiplicative_inverse() {
        let n = 2;
        let a = seeded(n, 0, 2.0);
        let one = a.divide(&a);
        assert!((one.value - 1.0).abs() < 1e-12);
        for i in 0..n {
            assert!(one.d1[i].abs() < 1e-9, "d1[{i}]={}", one.d1[i]);
            for j in 0..n {
                assert!(one.d2[i][j].abs() < 1e-8, "d2[{i}][{j}]={}", one.d2[i][j]);
            }
        }
    }

    #[test]
    fn divide_matches_finite_differences() {
        let n = 2;
        let a = seeded(n, 0, 3.0);
        let b = seeded(n, 1, 1.5);
        let quotient = a.divide(&b);
        assert_symmetric(&quotient, 1e-5);
        let f = |x: &[f64]| x[0] / x[1];
        let x0 = [3.0, 1.5];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!((quotient.d1[i] - fd1).abs() < 1e-6);
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (quotient.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    quotient.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn divide_then_multiply_back_recovers_the_original_at_every_order_through_four() {
        // Regression for a real bug: `divide_owned` isolates h's own order-k derivative using h's
        // *already-computed* lower orders on the right-hand side (unlike `multiply_owned`'s pure
        // Leibniz sum, which has no such self-reference) -- reordering the order-3/order-4 writes
        // relative to that dependency silently computed a wrong d4 while leaving d1/d2/d3 correct
        // (order 4 is the first order whose formula reads a sub-index of size 3, i.e. `self.d3`).
        // `a.divide(&b).multiply(&b)` must recover `a` exactly at every order 0-4, which a wrong
        // d4 in either operation would break.
        let n = 3;
        let a = seeded(n, 0, 1.7)
            .add(&seeded(n, 1, -0.4).scale(1.3))
            .add(&seeded(n, 2, 0.6).scale(0.8));
        let b = seeded(n, 0, 0.5)
            .add(&seeded(n, 1, 0.9).scale(2.1))
            .add(&seeded(n, 2, -0.3).scale(1.4));
        let round_tripped = a.divide(&b).multiply(&b);
        assert!((round_tripped.value - a.value).abs() < 1e-9);
        for i in 0..n {
            assert!((round_tripped.d1[i] - a.d1[i]).abs() < 1e-8, "d1[{i}]");
            for j in 0..n {
                assert!(
                    (round_tripped.d2[i][j] - a.d2[i][j]).abs() < 1e-6,
                    "d2[{i}][{j}]"
                );
                for k in 0..n {
                    assert!(
                        (round_tripped.d3[[i, j, k]] - a.d3[[i, j, k]]).abs() < 1e-4,
                        "d3[{i}][{j}][{k}]: {} vs {}",
                        round_tripped.d3[[i, j, k]],
                        a.d3[[i, j, k]]
                    );
                    for l in 0..n {
                        assert!(
                            (round_tripped.d4[[i, j, k, l]] - a.d4[[i, j, k, l]]).abs() < 1e-2,
                            "d4[{i}][{j}][{k}][{l}]: {} vs {}",
                            round_tripped.d4[[i, j, k, l]],
                            a.d4[[i, j, k, l]]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exp_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.4).add(&seeded(n, 1, 0.6).scale(0.5));
        let h = x.exp();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::exp(v[0] + 0.5 * v[1]);
        let x0 = [0.4, 0.6];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
        }
        // exp is its own fourth derivative along a pure direction.
        assert!((h.d4[[0, 0, 0, 0]] - h.value).abs() < 1e-6);
    }

    #[test]
    fn log_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 2.0).add(&seeded(n, 1, 0.3).scale(3.0));
        let h = x.log().unwrap();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::ln(v[0] + 3.0 * v[1]);
        let x0 = [2.0, 0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-5);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn sqrt_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 4.0).add(&seeded(n, 1, 0.6).scale(2.0));
        let s = x.sqrt().unwrap();
        assert_symmetric(&s, 1e-4);
        let f = |v: &[f64]| (v[0] + 2.0 * v[1]).sqrt();
        let x0 = [4.0, 0.6];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (s.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                s.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (s.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    s.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn sqrt_allows_zero_and_rejects_negative() {
        let zero = HigherOrderDual::constant(0.0, 1).sqrt();
        assert!(
            zero.is_ok(),
            "sqrt(0) should be a defined value, not a domain error"
        );
        let negative = HigherOrderDual::constant(-1.0, 1).sqrt();
        assert!(
            negative.is_err(),
            "sqrt of a negative value should be a domain error"
        );
    }

    #[test]
    fn sin_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.7).add(&seeded(n, 1, -0.3).scale(1.5));
        let h = x.sin();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::sin(v[0] + 1.5 * v[1]);
        let x0 = [0.7, -0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
        // sin is its own fourth derivative along a pure direction.
        assert!((h.d4[[0, 0, 0, 0]] - math::sin(x.value)).abs() < 1e-6);
    }

    #[test]
    fn cos_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.7).add(&seeded(n, 1, -0.3).scale(1.5));
        let h = x.cos();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::cos(v[0] + 1.5 * v[1]);
        let x0 = [0.7, -0.3];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn asin_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 0.2).add(&seeded(n, 1, 0.1).scale(0.5));
        let h = x.asin().unwrap();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::asin(v[0] + 0.5 * v[1]);
        let x0 = [0.2, 0.1];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-5);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn asin_domain_errors_only_beyond_the_boundary() {
        assert!(
            HigherOrderDual::constant(1.5, 1).asin().is_err(),
            "asin(1.5) should be a domain error"
        );
        assert!(
            HigherOrderDual::constant(1.0, 1).asin().is_ok(),
            "asin(1.0) is a defined value; its singular derivative is not a domain error"
        );
    }

    #[test]
    fn atan_matches_finite_differences_and_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 1.3).add(&seeded(n, 1, -0.8).scale(0.7));
        let h = x.atan();
        assert_symmetric(&h, 1e-4);
        let f = |v: &[f64]| math::atan(v[0] + 0.7 * v[1]);
        let x0 = [1.3, -0.8];
        for i in 0..n {
            let fd1 = fd_partial(f, &x0, &[i], 1e-4);
            assert!(
                (h.d1[i] - fd1).abs() < 1e-5,
                "d1[{i}]={}, fd={fd1}",
                h.d1[i]
            );
            for j in 0..n {
                let fd2 = fd_partial(f, &x0, &[i, j], 1e-3);
                assert!(
                    (h.d2[i][j] - fd2).abs() < 1e-3,
                    "d2[{i}][{j}]={}, fd={fd2}",
                    h.d2[i][j]
                );
            }
        }
    }

    #[test]
    fn abs_matches_finite_differences_away_from_the_kink_and_is_zero_beyond_first_order() {
        let n = 1;
        let x = seeded(n, 0, 2.5);
        let h = x.abs();
        let f = |v: &[f64]| v[0].abs();
        let fd1 = fd_partial(f, &[2.5], &[0], 1e-4);
        assert!((h.d1[0] - fd1).abs() < 1e-6);
        assert!((h.d2[0][0]).abs() < 1e-12);
        assert!((h.d3[[0, 0, 0]]).abs() < 1e-12);
        assert!((h.d4[[0, 0, 0, 0]]).abs() < 1e-12);
    }

    #[test]
    fn abs_kink_convention_is_zero_derivative_at_zero() {
        let h = HigherOrderDual::constant(0.0, 1).abs();
        assert_eq!(h.value, 0.0);
        assert_eq!(h.d1[0], 0.0);
    }

    #[test]
    fn lgamma_matches_finite_differences_and_known_value() {
        let n = 1;
        let x = seeded(n, 0, 5.0);
        let h = x.lgamma().unwrap();
        assert!(
            (h.value - math::ln(24.0_f64)).abs() < 1e-9,
            "lgamma(5) should be ln(4!)"
        );
        let f = |v: &[f64]| crate::special_functions::ln_gamma(v[0]);
        let fd1 = fd_partial(f, &[5.0], &[0], 1e-4);
        let fd2 = fd_partial(f, &[5.0], &[0, 0], 1e-3);
        assert!((h.d1[0] - fd1).abs() < 1e-5);
        assert!((h.d2[0][0] - fd2).abs() < 1e-3);
    }

    #[test]
    fn lgamma_domain_error_for_non_positive_values() {
        assert!(HigherOrderDual::constant(0.0, 1).lgamma().is_err());
        assert!(HigherOrderDual::constant(-1.0, 1).lgamma().is_err());
    }

    #[test]
    fn digamma_matches_finite_differences_of_lgamma() {
        let n = 1;
        let x = seeded(n, 0, 3.0);
        let h = x.digamma().unwrap();
        // digamma is lgamma's own first derivative — cross-check against the same FD oracle
        // applied one order down, independent of both closed forms agreeing internally.
        let lgamma_f = |v: &[f64]| crate::special_functions::ln_gamma(v[0]);
        let fd_value = fd_partial(lgamma_f, &[3.0], &[0], 1e-5);
        assert!(
            (h.value - fd_value).abs() < 1e-4,
            "digamma(3)={}, fd={fd_value}",
            h.value
        );

        let f = |v: &[f64]| crate::special_functions::polygamma(0, v[0]);
        let fd1 = fd_partial(f, &[3.0], &[0], 1e-4);
        assert!((h.d1[0] - fd1).abs() < 1e-5);
    }

    #[test]
    fn digamma_domain_error_for_non_positive_values() {
        assert!(HigherOrderDual::constant(0.0, 1).digamma().is_err());
        assert!(HigherOrderDual::constant(-2.0, 1).digamma().is_err());
    }

    #[test]
    fn min_max_select_the_correct_branch_and_average_at_an_exact_tie() {
        let n = 1;
        let mut small = seeded(n, 0, 1.0);
        small.d1[0] = 2.0;
        let mut large = HigherOrderDual::constant(3.0, n);
        large.d1[0] = 5.0;

        let minimum = small.min(&large);
        assert_eq!(minimum.value, 1.0);
        assert_eq!(minimum.d1[0], 2.0);
        let maximum = small.max(&large);
        assert_eq!(maximum.value, 3.0);
        assert_eq!(maximum.d1[0], 5.0);

        // Exact tie: both operands share a value but differ in derivative — the documented
        // convention averages every derivative order, not just the first.
        let mut tie_a = HigherOrderDual::constant(2.0, n);
        tie_a.d1[0] = 1.0;
        let mut tie_b = HigherOrderDual::constant(2.0, n);
        tie_b.d1[0] = 7.0;
        let tie_min = tie_a.min(&tie_b);
        assert_eq!(tie_min.value, 2.0);
        assert_eq!(
            tie_min.d1[0], 4.0,
            "tie should average both operands' derivatives"
        );
        let tie_max = tie_a.max(&tie_b);
        assert_eq!(tie_max.d1[0], 4.0);
    }

    #[test]
    fn standard_normal_cdf_derivative_matches_exact_density() {
        let n = 1;
        let x = seeded(n, 0, 0.5);
        let normal_cdf_value = 0.6914624613; // Phi(0.5), reference value
        let phi = x.standard_normal_cdf(normal_cdf_value);
        assert!((phi.value - normal_cdf_value).abs() < 1e-9);
        let expected_density = math::exp(-0.5_f64 * 0.25) / (2.0 * std::f64::consts::PI).sqrt();
        assert!(
            (phi.d1[0] - expected_density).abs() < 1e-12,
            "phi.d1[0]={}, expected={expected_density}",
            phi.d1[0]
        );
    }

    #[test]
    fn reciprocal_tensor_is_symmetric() {
        let n = 2;
        let x = seeded(n, 0, 1.7).add(&seeded(n, 1, -0.4));
        let r = x.reciprocal();
        assert_symmetric(&r, 1e-6);
    }
}
