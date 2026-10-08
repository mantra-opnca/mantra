//! Issue #130: a `diffsol_la::LinearSolver` that exploits the augmented Newton Jacobian's
//! block structure for `solve_ode_segment_second_order`/`_directional`/`_higher_order` (and their
//! `solve_ode_run_*` batched siblings).
//!
//! **Phase 1** (every call site): the block-diagonal Jacobian `ode.rs`'s `jac` closures supply has
//! every one of its `chunk_len` blocks equal to the *same* `n_compartments x n_compartments` state
//! Jacobian `f_y`. Rather than let diffsol factor the whole `n_compartments*chunk_len`-square
//! assembled matrix, [`SharedBlockLU`] extracts that one shared block, factors it once via
//! `nalgebra`'s dense LU, and solves every slot via cached back-substitution.
//!
//! **Phase 2** (`solve_ode_segment_second_order`/`_run_second_order` only, so far): the *true*
//! augmented Jacobian is block *lower triangular*, not block diagonal — slot alpha's augmented RHS
//! genuinely depends on every slot beta whose multi-index is a sub-multiset of alpha's (see
//! `second_order_coupling_dependencies`/`second_order_coupling_affected` in `ode.rs`, and
//! `HigherOrderM`'s doc comment for the general argument). `ode.rs`'s `jac` closure now also probes
//! those off-diagonal `(alpha, beta)` blocks via restricted finite differencing of the *exact*
//! nonlinear augmented `rhs` (not the block-diagonal-only rank-1 probe), so the matrix diffsol
//! assembles is genuinely block lower triangular for those call sites. [`SharedBlockLU`] solves it
//! via block forward substitution: slots are solved in increasing packed-slot order (which is
//! already increasing derivative order, by the packing convention every caller uses), each slot's
//! right-hand side corrected by `-C_{alpha,beta} * delta_beta` for every already-solved dependency
//! before back-substituting against the *same* shared, once-factored diagonal block. This is exact
//! linear algebra (forward substitution), not iterative — no Krylov solver is needed.
//!
//! A call site with no coupling to exploit (`_directional`, `_higher_order` — Phase 2 not attempted
//! there yet, see issue #130's decision-gate writeup) passes an all-empty dependency list via
//! [`SharedBlockLayoutGuard::new`], which makes the forward-substitution loop below degenerate to
//! Phase 1's original independent per-slot solve.
//!
//! Two `LinearSolver` impls, not one fully generic one: block extraction for `NalgebraMat` uses
//! `DenseMatrix::get_index` (`O(n^2)` per block, `n` = compartment count) directly at the
//! `chunk_len`-strided positions each block sits at; `FaerSparseMat` instead uses
//! `Matrix::triplet_iter` (already `O(nnz)` for a sparse matrix, so no dense-scan cost). A single
//! generic impl using `triplet_iter` for both would make `NalgebraMat`'s extraction
//! `O((n*chunk_len)^2)` (`triplet_iter` enumerates every dense entry, not just the relevant block's),
//! which measurably erased this module's own Phase 1 benefit at the joint dimensions issue #130's
//! fixtures exercise until this was fixed.
//!
//! `diffsol_la::LinearSolver: Default` gives diffsol no way to pass per-problem configuration when
//! it constructs the solver (`LS::default()`, see `diffsol::OdeSolverProblem::bdf_solver`) — so the
//! packing layout (`n_compartments`, `chunk_len`, coupling dependencies) is threaded through via
//! [`SharedBlockLayoutGuard`], an RAII guard the caller holds for the duration of one diffsol solve
//! built with a `SharedBlockLU`-typed linear solver.

use std::cell::RefCell;

use diffsol::{
    DenseMatrix, FaerContext, FaerSparseMat, FaerVec, Matrix, NalgebraContext, NalgebraMat,
    NalgebraVec, Vector,
};
use diffsol_la::{linear_solver_error, LaError, LinearOp, LinearSolver as LaLinearSolver};
use nalgebra::{DMatrix, DVector, Dyn, LU};

/// `(alpha, beta) -> C_{alpha,beta}` pairs extracted for one linearisation (Phase 2 coupling
/// blocks); empty at a Phase-1-only call site.
type CouplingBlocks = Vec<((usize, usize), DMatrix<f64>)>;

/// The exact Newton matrix of a call site whose coupling is too wide to hand to diffsol block by
/// block (issue #270): the third- and fourth-order solves, where a slot depends on every slot of
/// a sub-multiset of its multi-index. The call site knows how to solve its own true linearisation
/// (it is a linear system in jet arithmetic); the solver asks for it at each linearisation and
/// uses it in place of the shared block.
pub(crate) trait ExactNewton {
    /// The factored true matrix `I - c J` at the point the supplied Jacobian was last evaluated
    /// at, with `c` read off `diagonal = I - c f_y`, the shared block diffsol assembled. `None`
    /// where there is no such factorisation, and the shared block is solved with as before.
    fn factor(&self, diagonal: &DMatrix<f64>) -> Option<Box<dyn ExactNewtonFactor>>;
}

/// One factorisation of [`ExactNewton`]: solves the packed augmented system in place.
pub(crate) trait ExactNewtonFactor {
    fn solve_in_place(&self, state: &mut [f64]);
}

/// `n_compartments`/`chunk_len`: see [`SharedBlockLayoutGuard::new`]. `dependencies[alpha]` lists
/// the slots `alpha`'s own augmented RHS depends on beyond the shared diagonal block (Phase 2) —
/// empty for every `alpha` at a Phase-1-only call site.
#[derive(Clone)]
struct SharedBlockLayout {
    n_compartments: usize,
    chunk_len: usize,
    dependencies: Vec<Vec<usize>>,
    exact: Option<std::rc::Rc<dyn ExactNewton>>,
}

thread_local! {
    static SHARED_BLOCK_LAYOUT: RefCell<Option<SharedBlockLayout>> = const { RefCell::new(None) };
}

/// RAII guard setting the thread-local layout `SharedBlockLU` reads from `set_linearisation`/
/// `solve_in_place`, for the duration of one diffsol solve. Restores whatever layout (if any) was
/// previously set on drop, so nested/sequential solves on the same thread never see a stale layout.
pub(crate) struct SharedBlockLayoutGuard {
    previous: Option<SharedBlockLayout>,
}

impl SharedBlockLayoutGuard {
    /// `n_compartments`: number of ODE compartments (`ode.rs`'s `n`). `chunk_len`: per-compartment
    /// augmented-slot width (`ode.rs`'s `chunk_len`/`second_order_chunk_len`/`SymmetricIndex::chunk_len`).
    /// The augmented state's packed layout is `index = compartment * chunk_len + slot`, matching
    /// `pack_second_order`/`SymmetricIndex::pack`. `dependencies` must have exactly `chunk_len`
    /// entries, `dependencies[alpha]` listing the (strictly lower-index, per the packing order)
    /// slots `alpha` depends on for Phase 2's forward substitution; pass `vec![Vec::new(); chunk_len]`
    /// for a Phase-1-only call site.
    pub(crate) fn new(
        n_compartments: usize,
        chunk_len: usize,
        dependencies: Vec<Vec<usize>>,
    ) -> Self {
        debug_assert_eq!(dependencies.len(), chunk_len);
        Self::set(SharedBlockLayout {
            n_compartments,
            chunk_len,
            dependencies,
            exact: None,
        })
    }

    /// A call site that solves its own true linearisation ([`ExactNewton`]); the shared block is
    /// still factored, and is what a linearisation with no exact factorisation falls back to.
    pub(crate) fn with_exact_newton(
        n_compartments: usize,
        chunk_len: usize,
        exact: std::rc::Rc<dyn ExactNewton>,
    ) -> Self {
        Self::set(SharedBlockLayout {
            n_compartments,
            chunk_len,
            dependencies: vec![Vec::new(); chunk_len],
            exact: Some(exact),
        })
    }

    fn set(layout: SharedBlockLayout) -> Self {
        let previous = SHARED_BLOCK_LAYOUT.with(|cell| cell.replace(Some(layout)));
        Self { previous }
    }
}

impl Drop for SharedBlockLayoutGuard {
    fn drop(&mut self) {
        SHARED_BLOCK_LAYOUT.with(|cell| *cell.borrow_mut() = self.previous.take());
    }
}

fn shared_block_layout() -> SharedBlockLayout {
    SHARED_BLOCK_LAYOUT
        .with(|cell| cell.borrow().clone())
        .expect(
            "SharedBlockLU used outside a SharedBlockLayoutGuard: \
         every call site must wrap its diffsol solve in SharedBlockLayoutGuard::new(...)",
        )
}

/// See the module doc comment. `M` is the outer (assembled, `n_compartments*chunk_len`-square)
/// matrix type diffsol builds from `ode.rs`'s `jac` closure — `NalgebraMat<f64>` or
/// `FaerSparseMat<f64>`. Every block (shared diagonal, or a Phase 2 off-diagonal coupling block) is
/// always extracted into and solved/applied via small dense `nalgebra` types regardless of `M`,
/// since `n_compartments` is small in every fixture this targets.
pub(crate) struct SharedBlockLU<M> {
    matrix: Option<M>,
    /// The one shared `f_y` block's factorization, reused across every slot.
    diagonal_lu: Option<LU<f64, Dyn, Dyn>>,
    /// Phase 2 only: `(alpha, beta) -> C_{alpha,beta}`, the off-diagonal coupling block. Empty
    /// whenever every slot's dependency list is empty (Phase-1-only call sites never populate this
    /// beyond an empty vec, since block extraction only visits pairs `dependencies` names).
    coupling_blocks: CouplingBlocks,
    /// The call site's own factorisation of its true matrix, where it has one ([`ExactNewton`]).
    exact_factor: Option<Box<dyn ExactNewtonFactor>>,
}

impl<M> Default for SharedBlockLU<M> {
    fn default() -> Self {
        Self {
            matrix: None,
            diagonal_lu: None,
            coupling_blocks: Vec::new(),
            exact_factor: None,
        }
    }
}

/// Extracts the `n x n` block sitting at strided positions `(i*chunk_len+row_slot, j*chunk_len+col_slot)`
/// for `i, j` in `0..n`, via `DenseMatrix::get_index` — `O(n^2)` regardless of `chunk_len`.
fn extract_dense_block(
    matrix: &NalgebraMat<f64>,
    n: usize,
    chunk_len: usize,
    row_slot: usize,
    col_slot: usize,
) -> DMatrix<f64> {
    let mut block = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            block[(i, j)] =
                DenseMatrix::get_index(matrix, i * chunk_len + row_slot, j * chunk_len + col_slot);
        }
    }
    block
}

/// Extracts every block `(alpha, beta)` named by `dependencies` (plus the shared diagonal at
/// `beta==alpha`, always slot 0's copy since every diagonal block is identical) from a dense
/// `NalgebraMat`, in one pass over `n^2` reads per named block.
fn extract_dense_blocks(
    matrix: &NalgebraMat<f64>,
    n: usize,
    chunk_len: usize,
    dependencies: &[Vec<usize>],
) -> (DMatrix<f64>, CouplingBlocks) {
    let diagonal = extract_dense_block(matrix, n, chunk_len, 0, 0);
    let mut coupling = Vec::new();
    for (alpha, betas) in dependencies.iter().enumerate() {
        for &beta in betas {
            coupling.push((
                (alpha, beta),
                extract_dense_block(matrix, n, chunk_len, alpha, beta),
            ));
        }
    }
    (diagonal, coupling)
}

/// Sparse counterpart of [`extract_dense_blocks`]: one pass over `matrix`'s nonzero triplets,
/// bucketing each entry by `(row % chunk_len, col % chunk_len)` into whichever named block (the
/// diagonal, or a `dependencies`-listed coupling pair) it belongs to. `O(nnz)`, matching
/// `FaerSparseMat`'s own storage — never a dense `O((n*chunk_len)^2)` scan.
fn extract_sparse_blocks(
    matrix: &FaerSparseMat<f64>,
    n: usize,
    chunk_len: usize,
    dependencies: &[Vec<usize>],
) -> (DMatrix<f64>, CouplingBlocks) {
    let mut wanted: std::collections::HashSet<(usize, usize)> =
        std::collections::HashSet::from([(0, 0)]);
    for (alpha, betas) in dependencies.iter().enumerate() {
        for &beta in betas {
            wanted.insert((alpha, beta));
        }
    }
    let mut blocks: std::collections::HashMap<(usize, usize), DMatrix<f64>> = wanted
        .iter()
        .map(|&key| (key, DMatrix::<f64>::zeros(n, n)))
        .collect();

    let (indices, values) = matrix.triplet_iter();
    for ((row, col), value) in indices.zip(values) {
        let row_slot = row % chunk_len;
        let col_slot = col % chunk_len;
        if let Some(block) = blocks.get_mut(&(row_slot, col_slot)) {
            let i = row / chunk_len;
            let j = col / chunk_len;
            if i < n && j < n {
                block[(i, j)] = value;
            }
        }
    }

    let diagonal = blocks.remove(&(0, 0)).expect("(0, 0) always requested");
    let mut coupling = Vec::new();
    for (alpha, betas) in dependencies.iter().enumerate() {
        for &beta in betas {
            let block = blocks.get(&(alpha, beta)).expect("requested above").clone();
            coupling.push(((alpha, beta), block));
        }
    }
    (diagonal, coupling)
}

/// Shared block-forward-substitution solve: both impls below call this once the diagonal block is
/// factored and every named coupling block extracted (Phase 1 alone: `coupling_blocks` is empty,
/// and this degenerates to independent per-slot back-substitution). Slots are processed in
/// increasing index order, which every packing convention (`pack_second_order`, `SymmetricIndex`)
/// already orders by increasing derivative order — so by the time slot `alpha` is solved, every
/// `beta` its dependency list names has already been solved and is available in `solved`.
fn solve_via_forward_substitution<V: Vector<T = f64>>(
    diagonal_lu: Option<&LU<f64, Dyn, Dyn>>,
    coupling_blocks: &CouplingBlocks,
    state: &mut V,
) -> Result<(), LaError> {
    let diagonal_lu = diagonal_lu.ok_or_else(|| linear_solver_error!(LuNotInitialized))?;
    let layout = shared_block_layout();
    let (n, chunk_len) = (layout.n_compartments, layout.chunk_len);

    let mut solved: Vec<DVector<f64>> = Vec::with_capacity(chunk_len);
    for alpha in 0..chunk_len {
        let mut rhs = DVector::<f64>::zeros(n);
        for i in 0..n {
            rhs[i] = state.get_index(i * chunk_len + alpha);
        }
        for &beta in &layout.dependencies[alpha] {
            let block = coupling_blocks
                .iter()
                .find(|((a, b), _)| *a == alpha && *b == beta)
                .map(|(_, block)| block)
                .expect("every dependency listed in the layout was extracted in set_linearisation");
            rhs -= block * &solved[beta];
        }
        if !diagonal_lu.solve_mut(&mut rhs) {
            return Err(linear_solver_error!(LuSolveFailed));
        }
        for i in 0..n {
            state.set_index(i * chunk_len + alpha, rhs[i]);
        }
        solved.push(rhs);
    }
    Ok(())
}

/// The call site's own solve of its true matrix ([`ExactNewtonFactor`]), on a copy of `state`.
fn solve_via_exact_factor<V: Vector<T = f64>>(
    exact: &dyn ExactNewtonFactor,
    state: &mut V,
) -> Result<(), LaError> {
    let mut values: Vec<f64> = (0..state.len()).map(|k| state.get_index(k)).collect();
    exact.solve_in_place(&mut values);
    for (k, value) in values.into_iter().enumerate() {
        state.set_index(k, value);
    }
    Ok(())
}

impl LaLinearSolver<NalgebraMat<f64>> for SharedBlockLU<NalgebraMat<f64>> {
    fn set_sparsity<
        C: LinearOp<T = f64, V = NalgebraVec<f64>, M = NalgebraMat<f64>, C = NalgebraContext>,
    >(
        &mut self,
        op: &C,
    ) {
        let matrix = NalgebraMat::<f64>::new_from_sparsity(
            op.nrows(),
            op.ncols(),
            op.sparsity(),
            *op.context(),
        );
        self.matrix = Some(matrix);
    }

    fn set_linearisation<
        C: LinearOp<T = f64, V = NalgebraVec<f64>, M = NalgebraMat<f64>, C = NalgebraContext>,
    >(
        &mut self,
        op: &C,
    ) {
        let matrix = self
            .matrix
            .as_mut()
            .expect("SharedBlockLU: set_sparsity must be called before set_linearisation");
        op.matrix_inplace(matrix);

        let layout = shared_block_layout();
        let (diagonal, coupling) = extract_dense_blocks(
            matrix,
            layout.n_compartments,
            layout.chunk_len,
            &layout.dependencies,
        );
        self.exact_factor = layout
            .exact
            .as_ref()
            .and_then(|exact| exact.factor(&diagonal));
        self.diagonal_lu = Some(diagonal.lu());
        self.coupling_blocks = coupling;
    }

    fn solve_in_place(&self, state: &mut NalgebraVec<f64>) -> Result<(), LaError> {
        if let Some(exact) = &self.exact_factor {
            return solve_via_exact_factor(exact.as_ref(), state);
        }
        solve_via_forward_substitution(self.diagonal_lu.as_ref(), &self.coupling_blocks, state)
    }
}

impl LaLinearSolver<FaerSparseMat<f64>> for SharedBlockLU<FaerSparseMat<f64>> {
    fn set_sparsity<
        C: LinearOp<T = f64, V = FaerVec<f64>, M = FaerSparseMat<f64>, C = FaerContext>,
    >(
        &mut self,
        op: &C,
    ) {
        let matrix = FaerSparseMat::<f64>::new_from_sparsity(
            op.nrows(),
            op.ncols(),
            op.sparsity(),
            *op.context(),
        );
        self.matrix = Some(matrix);
    }

    fn set_linearisation<
        C: LinearOp<T = f64, V = FaerVec<f64>, M = FaerSparseMat<f64>, C = FaerContext>,
    >(
        &mut self,
        op: &C,
    ) {
        let matrix = self
            .matrix
            .as_mut()
            .expect("SharedBlockLU: set_sparsity must be called before set_linearisation");
        op.matrix_inplace(matrix);

        let layout = shared_block_layout();
        let (diagonal, coupling) = extract_sparse_blocks(
            matrix,
            layout.n_compartments,
            layout.chunk_len,
            &layout.dependencies,
        );
        self.exact_factor = layout
            .exact
            .as_ref()
            .and_then(|exact| exact.factor(&diagonal));
        self.diagonal_lu = Some(diagonal.lu());
        self.coupling_blocks = coupling;
    }

    fn solve_in_place(&self, state: &mut FaerVec<f64>) -> Result<(), LaError> {
        if let Some(exact) = &self.exact_factor {
            return solve_via_exact_factor(exact.as_ref(), state);
        }
        solve_via_forward_substitution(self.diagonal_lu.as_ref(), &self.coupling_blocks, state)
    }
}
