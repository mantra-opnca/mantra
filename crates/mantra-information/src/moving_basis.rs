// Every routine below indexes several parallel arrays at once (the factor, its cells, a slot's
// indices), as `laplace_hessian_vector.rs` does and for the reason it gives.
#![allow(clippy::needless_range_loop)]

//! The random-effect basis that moves with Omega's chart (issue #278).
//!
//! The single-level Laplace closures eliminate each subject's random effects in coordinates `w`
//! with `eta = B(c) w`, where `c` are Omega's log-Cholesky coordinates and `B(c) B(c)^T = Omega(c)`
//! at every `c`, not only at the current point. In them the subject's term of the objective is
//!
//! ```text
//! f(theta, B(c) w) + 0.5 w'w + 0.5 ln det(I + B(c)^T A B(c)),      A = d^2 f / d eta^2,
//! ```
//!
//! so the prior has no parameter left in it: Omega enters through the observation term alone, as
//! the point `B(c) w` it is evaluated at, and an Omega coordinate is one more coordinate of that
//! term's joint derivative. Nothing in it is of the order of an inverse pivot of `B`: the
//! derivatives of `B(c) w` with respect to `c` and `w` are entries of `B`, entries of `w` and
//! ones.
//!
//! The basis of issue #280 (`whitened_eta`) holds the factor where it is, `eta = L z`, and
//! differentiates the prior `0.5 z' (L^-1 Omega(c) L^-T)^-1 z` at fixed `z`. That is the same
//! objective and the same total derivatives, but its partial ones are not bounded: the second
//! derivative of the prior with respect to the strict-lower entry of a row whose pivot `p` has
//! collapsed is `z_j^2 / p^2`, and the implicit-function correction takes all but an order-one
//! remainder of it away again. The Hessian that left was right to `1e-4` of its scale at a pivot
//! of `1e-8`, to `6e-2` at `1e-9` and not at all from `1e-10`
//! (`validation/omega_conditioning`). The two bases are one change of latent variable apart,
//! `z = L^-1 B(c) w`, which is the identity at the current point.
//!
//! [`MovingBasis::compose`] is the chain rule through `(c, w) -> B(c) w`: from the joint
//! derivative of `f` over `[theta; eta]`, the joint derivative of `(theta, c, w) -> f(theta, B(c)
//! w)` over `[theta; c; w]`. The closures then read an Omega coordinate where they read a fixed or
//! residual one.
//!
//! `B` is the factor of the chart's free block with each structural copy written out: the free
//! rows as they are, a `same` replica as the rows of its source in columns of its own (so a
//! replica whose source has covariance with the effects before it needs no factorization: `B` has
//! more columns than rows then, and `w` more entries than `eta`, which changes neither the
//! objective nor the Laplace term, since the directions `B` does not see are integrated exactly),
//! and a held group as the constant factor the plan carries for it.

use mantra_model::{
    compose_plan, dense_offsets, retained_indices_order3, retained_indices_order4, ComposePlanKey,
    DenseOffsets, DenseOffsetsKey, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
};
use mantra_types::{MantraError, Result};

/// `eta = B(c) w` for Omega's log-Cholesky coordinates `c`; see the module documentation.
#[derive(Debug, Clone)]
pub struct MovingBasis {
    /// `B` at the current point: one row per random effect, `latent` columns.
    factor: Vec<Vec<f64>>,
    latent: usize,
    /// For each chart coordinate, the cells `(row, column)` of `B` that are its entry of the free
    /// factor: one for a plan with no replica, one more per replica of the entry's row.
    cells: Vec<Vec<(usize, usize)>>,
    /// The derivative of that entry with respect to its coordinate: one for a strict-lower entry,
    /// the entry itself for a diagonal one, whose coordinate is its logarithm.
    rate: Vec<f64>,
    logged: Vec<bool>,
    /// `d ln|Omega| / d c`: two for a logged diagonal of the free factor, and what each replica
    /// of a row adds. The latent block `I + B^T A B` has the log-determinant of the eta block
    /// `A + Omega^-1` plus `ln|Omega|`, so this is what a derivative of the one is short of the
    /// other.
    log_determinant_gradient: Vec<f64>,
    /// The plan's own square factor `L`, where a search's whitened coordinates `z = L^-1 eta` are
    /// not this basis's (a plan with replicas, whose `B` is not square).
    plan_lower: Option<Vec<Vec<f64>>>,
    /// The entries of `B` that no chart coordinate writes but that move with several of them
    /// (issue #209): a held covariance cell's factor entry, solved from the others. Their index in
    /// [`Self::entry_cells`] is `cells.len() + position`.
    dependent: Vec<DependentEntry>,
}

/// A factor entry that is a function of the chart coordinates (issue #209): the cells of `B` it
/// fills, and its first and second derivatives over the chart, from
/// `mantra_manifolds::CholeskyPattern::factor_jets`.
#[derive(Debug, Clone)]
struct DependentEntry {
    cells: Vec<(usize, usize)>,
    first: Vec<f64>,
    second: Vec<Vec<f64>>,
}

/// The indices of one kind in a slot: at most four, kept on the stack (a slot is evaluated for
/// every retained entry of a fourth-order derivative, for every subject, at every closure).
#[derive(Clone, Copy, Default)]
struct Indices {
    len: usize,
    items: [usize; 4],
}

impl Indices {
    fn push(&mut self, index: usize) {
        self.items[self.len] = index;
        self.len += 1;
    }

    fn with(mut self, index: usize) -> Self {
        self.push(index);
        self
    }

    fn as_slice(&self) -> &[usize] {
        &self.items[..self.len]
    }

    /// These indices without the entries at `first` and, when given, `second`.
    fn without(&self, first: usize, second: Option<usize>) -> Self {
        let mut out = Self::default();
        for (position, &index) in self.as_slice().iter().enumerate() {
            if position != first && Some(position) != second {
                out.push(index);
            }
        }
        out
    }
}

/// The source derivative with some of its eta slots contracted with the columns of `B` and the
/// others left as they are: `data[d][e]` holds, for each tuple of `d` source coordinates and `e`
/// latent ones, `sum_i f[u_1..u_d, eta_{i_1}..eta_{i_e}] B[i_1][k_1] .. B[i_e][k_e]`.
struct Mixed {
    dimension: usize,
    latent: usize,
    data: [[Vec<f64>; 5]; 3],
}

impl Mixed {
    fn at(&self, own: &[usize], latent: &[usize]) -> f64 {
        let table = &self.data[own.len()][latent.len()];
        let mut offset = 0;
        for &u in own {
            offset = offset * self.dimension + u;
        }
        for &k in latent {
            offset = offset * self.latent + k;
        }
        // A table that was not built is one the source does not carry: nothing reads it.
        table.get(offset).copied().unwrap_or(0.0)
    }
}

impl MovingBasis {
    /// The basis of a covariance whose whole lower factor is its chart: every entry of the lower
    /// triangle a coordinate, in the row-major order of `SpdPoint::coordinates`.
    pub fn of_factor(lower: &[Vec<f64>]) -> Self {
        let q = lower.len();
        let free: Vec<usize> = (0..q).collect();
        Self::from_structure(q, &free, lower, &[], &[], lower, None, &[])
            .expect("a factor with no replica has no sub-block to factor")
    }

    /// The basis of the plan's Omega: its free block's factor, each `same` replica's rows and
    /// each held group's own factor. Under a declared block-diagonal structure (issue #34) the
    /// chart coordinates are the free block's within-group entries only
    /// (`ExecutableModelPlan::omega_free_coordinate_entries`).
    pub fn for_omega(model: &ExecutableModelPlan) -> Result<Self> {
        let free = model.omega_free_indices();
        let replicas: Vec<(Vec<usize>, Vec<usize>)> = model
            .omega_replicas
            .iter()
            .map(|replica| {
                (
                    replica.source_indices.clone(),
                    replica.replica_indices.clone(),
                )
            })
            .collect();
        let mut held = Vec::new();
        for group in model.omega_held.iter().filter(|group| !group.zero) {
            let mut indices = group.indices.clone();
            indices.sort_unstable();
            let block = model.omega_sub_block_lower(&indices)?;
            held.push((indices, block));
        }
        let free_lower = model.free_omega_lower()?;
        if replicas.iter().any(|(source, _)| {
            source
                .iter()
                .any(|index| !free.iter().any(|free| free == index))
        }) {
            return Err(MantraError::Validation(
                "a covariance replica's source is not a free effect".into(),
            ));
        }
        let held_cells = model.free_omega_held_cells();
        let kept: Option<Vec<usize>> =
            (model.free_omega_structure().is_some() || !held_cells.is_empty()).then(|| {
                model
                    .omega_free_coordinate_entries()
                    .into_iter()
                    .map(|(i, j)| i * (i + 1) / 2 + j)
                    .collect()
            });
        // A held cell's factor entry (issue #209) is a function of the chart coordinates: its
        // derivatives are the chart's own, from the point the plan's coordinates name.
        let mut dependent = Vec::new();
        if !held_cells.is_empty() {
            use mantra_manifolds::CovarianceChart;
            let jets = model
                .free_omega_chart_point()?
                .factor_jets(true)?
                .ok_or_else(|| {
                    MantraError::Validation("a held covariance cell has no chart jets".into())
                })?;
            for cell in &held_cells {
                let (i, j) = (cell.i, cell.j);
                dependent.push((
                    i * (i + 1) / 2 + j,
                    jets.first[i][j].clone(),
                    jets.second[i][j].clone(),
                ));
            }
        }
        Self::from_structure(
            model.eta_dimension(),
            &free,
            free_lower,
            &replicas,
            &held,
            model.omega_lower()?,
            kept.as_deref(),
            &dependent,
        )
    }

    /// The basis of a subject's occasion-level latent vector `[eta; kappa_0; ...; kappa_{K-1}]`
    /// (issue #293): Omega's basis ([`Self::for_omega`]) beside `groups` copies of Pi's
    /// ([`Self::of_factor`] of the plan's factor), every copy written by Pi's one set of chart
    /// coordinates. The chart is Omega's coordinates, then Pi's, the order the occasion closures'
    /// theta has them in. The plan's prior factor is `blockdiag(L_Omega, I_K ⊗ L_Pi)`, the one the
    /// occasion search whitens by, so its whitened mode is this basis's latent mode wherever
    /// Omega's basis is its factor.
    ///
    /// Pi is read on its whole lower factor: a held Pi parameter, a structured Pi or a Pi relation
    /// is refused by name, as are a `same` Omega replica and a FREM plan.
    pub fn for_occasion(model: &ExecutableModelPlan, groups: usize) -> Result<Self> {
        if model.occasion_block.is_none() {
            return Err(MantraError::Validation(
                "the occasion basis needs an occasion-level block".into(),
            ));
        }
        if model.frem_coordinate_dimension() > 0 {
            return Err(MantraError::Unsupported(
                "the occasion basis does not cover a FREM plan (issue #293)".into(),
            ));
        }
        let pi_lower = model.pi_lower()?;
        let r = pi_lower.len();
        if model.pi_coordinate_dimension() != r * (r + 1) / 2 {
            return Err(MantraError::Unsupported(
                "the occasion basis reads Pi on its whole lower factor; a held, structured or \
                 related Pi coordinate is not covered (issue #293)"
                    .into(),
            ));
        }
        let pi = Self::of_factor(pi_lower);
        let omega = if model.eta_dimension() > 0 {
            Some(Self::for_omega(model)?)
        } else {
            None
        };
        // A `same` replica makes `ln|Omega|` non-linear in the chart, which the occasion closures'
        // split of the prior's normalizer from the log-determinant does not carry.
        if omega.as_ref().is_some_and(Self::has_replicas) {
            return Err(MantraError::Unsupported(
                "the occasion basis does not cover a `same` Omega replica (issue #293)".into(),
            ));
        }
        let m_omega = omega.as_ref().map_or(0, Self::coordinates);
        let mut blocks: Vec<(&Self, usize)> = Vec::with_capacity(groups + 1);
        if let Some(omega) = &omega {
            blocks.push((omega, 0));
        }
        blocks.extend(std::iter::repeat_n((&pi, m_omega), groups));
        Self::block_diagonal(&blocks, m_omega + pi.coordinates())
    }

    /// The block-diagonal basis of several bases, each `(basis, chart_offset)`: their rows and
    /// latent columns stacked in order, a block's chart coordinate `a` being coordinate
    /// `chart_offset + a` of `coordinates`. Blocks at one offset share their coordinates: each is
    /// one more set of cells those coordinates write, as a `same` replica's rows are.
    fn block_diagonal(blocks: &[(&Self, usize)], coordinates: usize) -> Result<Self> {
        let rows: usize = blocks.iter().map(|(basis, _)| basis.factor.len()).sum();
        let latent: usize = blocks.iter().map(|(basis, _)| basis.latent).sum();
        let mut factor = vec![vec![0.0; latent]; rows];
        let mut plan_lower = vec![vec![0.0; rows]; rows];
        let mut cells = vec![Vec::new(); coordinates];
        let mut rate = vec![0.0; coordinates];
        let mut logged = vec![false; coordinates];
        let mut written = vec![false; coordinates];
        let mut log_determinant_gradient = vec![0.0; coordinates];
        let mut dependent = Vec::new();
        let mut same = true;
        let (mut row_offset, mut column_offset) = (0, 0);
        for &(basis, chart_offset) in blocks {
            let q = basis.factor.len();
            let m = basis.cells.len();
            if chart_offset + m > coordinates {
                return Err(MantraError::Validation(
                    "a block's chart coordinates lie outside the combined chart".into(),
                ));
            }
            for i in 0..q {
                for j in 0..basis.latent {
                    factor[row_offset + i][column_offset + j] = basis.factor[i][j];
                }
            }
            let lower = basis.plan_lower.as_deref().unwrap_or(&basis.factor);
            same &= basis.plan_lower.is_none();
            for i in 0..q {
                for j in 0..q {
                    plan_lower[row_offset + i][row_offset + j] = lower[i][j];
                }
            }
            for a in 0..m {
                let at = chart_offset + a;
                if written[at] && (rate[at] != basis.rate[a] || logged[at] != basis.logged[a]) {
                    return Err(MantraError::Validation(
                        "two blocks sharing a chart coordinate move it differently".into(),
                    ));
                }
                written[at] = true;
                rate[at] = basis.rate[a];
                logged[at] = basis.logged[a];
                log_determinant_gradient[at] += basis.log_determinant_gradient[a];
                cells[at].extend(
                    basis.cells[a]
                        .iter()
                        .map(|&(row, column)| (row + row_offset, column + column_offset)),
                );
            }
            for entry in &basis.dependent {
                let mut first = vec![0.0; coordinates];
                let mut second = vec![vec![0.0; coordinates]; coordinates];
                for a in 0..entry.first.len() {
                    first[chart_offset + a] = entry.first[a];
                    for b in 0..entry.second[a].len() {
                        second[chart_offset + a][chart_offset + b] = entry.second[a][b];
                    }
                }
                dependent.push(DependentEntry {
                    cells: entry
                        .cells
                        .iter()
                        .map(|&(row, column)| (row + row_offset, column + column_offset))
                        .collect(),
                    first,
                    second,
                });
            }
            row_offset += q;
            column_offset += basis.latent;
        }
        Ok(Self {
            factor,
            latent,
            cells,
            rate,
            logged,
            log_determinant_gradient,
            plan_lower: (!same).then_some(plan_lower),
            dependent,
        })
    }

    /// `kept`, where given, names the dense row-major positions of the free block's lower
    /// triangle that are chart coordinates (issue #34); every other entry of that factor is a
    /// structural zero, written into `B` as zero and never a coordinate.
    #[allow(clippy::too_many_arguments)]
    fn from_structure(
        q: usize,
        free: &[usize],
        free_lower: &[Vec<f64>],
        replicas: &[(Vec<usize>, Vec<usize>)],
        held: &[(Vec<usize>, Vec<Vec<f64>>)],
        plan_lower: &[Vec<f64>],
        kept: Option<&[usize]>,
        dependent: &[(usize, Vec<f64>, Vec<Vec<f64>>)],
    ) -> Result<Self> {
        let free_dimension = free.len();
        let coordinate = |i: usize, j: usize| i * (i + 1) / 2 + j;
        let m = free_dimension * (free_dimension + 1) / 2;
        let mut cells = vec![Vec::new(); m];
        let mut rate = vec![1.0; m];
        let mut logged = vec![false; m];
        let mut log_determinant_gradient = vec![0.0; m];
        for i in 0..free_dimension {
            rate[coordinate(i, i)] = free_lower[i][i];
            logged[coordinate(i, i)] = true;
            log_determinant_gradient[coordinate(i, i)] = 2.0;
            for j in 0..=i {
                cells[coordinate(i, j)].push((free[i], j));
            }
        }
        let mut latent = free_dimension;
        for (source, replica) in replicas {
            let positions: Vec<usize> = source
                .iter()
                .map(|index| {
                    free.iter()
                        .position(|free| free == index)
                        .expect("a replica's source is a free effect")
                })
                .collect();
            let width = positions.iter().max().map_or(0, |last| last + 1);
            for (&position, &row) in positions.iter().zip(replica) {
                for j in 0..=position {
                    cells[coordinate(position, j)].push((row, latent + j));
                }
            }
            latent += width;
            // The replica's covariance is `N N^T` for `N` the rows of the free factor at its
            // source: `d ln|N N^T| = 2 tr((N N^T)^-1 N dN^T)`, with `(N N^T)^-1 = R^-T R^-1` for
            // the triangular factor `R` of an orthogonal decomposition of `N`, so that `N N^T` is
            // never formed.
            let size = positions.len();
            let triangular = mantra_model::principal_sub_block_factor(free_lower, &positions)?;
            for j in 0..width {
                // Column `j` of `R^-T R^-1 N`.
                let mut column: Vec<f64> = positions
                    .iter()
                    .map(|&position| {
                        if j <= position {
                            free_lower[position][j]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                for a in 0..size {
                    for b in 0..a {
                        column[a] -= triangular[a][b] * column[b];
                    }
                    column[a] /= triangular[a][a];
                }
                for a in (0..size).rev() {
                    for b in a + 1..size {
                        column[a] -= triangular[b][a] * column[b];
                    }
                    column[a] /= triangular[a][a];
                }
                for (a, &position) in positions.iter().enumerate() {
                    if j <= position {
                        let at = coordinate(position, j);
                        log_determinant_gradient[at] += 2.0 * rate[at] * column[a];
                    }
                }
            }
        }
        let mut constants = Vec::new();
        for (indices, block) in held {
            for (a, &row) in indices.iter().enumerate() {
                for b in 0..=a {
                    constants.push((row, latent + b, block[a][b]));
                }
            }
            latent += indices.len();
        }
        let mut factor = vec![vec![0.0; latent]; q];
        for i in 0..free_dimension {
            for j in 0..=i {
                for &(row, column) in &cells[coordinate(i, j)] {
                    factor[row][column] = free_lower[i][j];
                }
            }
        }
        for (row, column, value) in constants {
            factor[row][column] = value;
        }
        // A search hands over the mode as `z = L^-1 eta` in the plan's factor. Those are this
        // basis's coordinates exactly when `B` is that factor.
        let same = latent == q
            && plan_lower.len() == q
            && (0..q).all(|i| (0..q).all(|j| factor[i][j] == plan_lower[i][j]));
        let dense_cells = cells.clone();
        let (cells, rate, logged, log_determinant_gradient) = match kept {
            None => (cells, rate, logged, log_determinant_gradient),
            Some(kept) => {
                for (position, cell) in cells.iter().enumerate() {
                    if !kept.contains(&position)
                        && !dependent.iter().any(|(at, _, _)| *at == position)
                        && cell.iter().any(|&(row, column)| factor[row][column] != 0.0)
                    {
                        return Err(MantraError::Validation(
                            "a structural zero of the Omega factor is not zero".into(),
                        ));
                    }
                }
                (
                    kept.iter().map(|&k| cells[k].clone()).collect(),
                    kept.iter().map(|&k| rate[k]).collect(),
                    kept.iter().map(|&k| logged[k]).collect(),
                    kept.iter().map(|&k| log_determinant_gradient[k]).collect(),
                )
            }
        };
        let dependent = dependent
            .iter()
            .map(|(at, first, second)| DependentEntry {
                cells: dense_cells[*at].clone(),
                first: first.clone(),
                second: second.clone(),
            })
            .collect();
        Ok(Self {
            factor,
            latent,
            cells,
            rate,
            logged,
            log_determinant_gradient,
            plan_lower: (!same).then(|| plan_lower.to_vec()),
            dependent,
        })
    }

    /// This basis with `extra` more chart coordinates that write no cell of `B`: a FREM plan's
    /// covariate-block coordinates (issue #212), which the observation term and the prior do not
    /// depend on, so that a composed derivative carries them where the covariate term is added.
    pub(crate) fn with_extra_coordinates(mut self, extra: usize) -> Self {
        for _ in 0..extra {
            self.cells.push(Vec::new());
            self.rate.push(0.0);
            self.logged.push(false);
            self.log_determinant_gradient.push(0.0);
        }
        // A held cell's entry (issue #209) does not depend on them either: its derivatives over
        // the extra coordinates are zero, which `partial` indexes by chart coordinate.
        for entry in &mut self.dependent {
            entry.first.extend(std::iter::repeat_n(0.0, extra));
            for row in &mut entry.second {
                row.extend(std::iter::repeat_n(0.0, extra));
            }
            let width = entry.first.len();
            entry
                .second
                .extend(std::iter::repeat_n(vec![0.0; width], extra));
        }
        self
    }

    /// `dB/dc` for chart coordinate `coordinate`, as its nonzero cells `(row, column, value)`: the
    /// coordinate's own entry (the entry itself where its coordinate is its logarithm) and every
    /// dependent entry that moves with it.
    pub(crate) fn factor_first_derivative(&self, coordinate: usize) -> Vec<(usize, usize, f64)> {
        let mut out: Vec<(usize, usize, f64)> = self.cells[coordinate]
            .iter()
            .map(|&(row, column)| (row, column, self.rate[coordinate]))
            .collect();
        for entry in &self.dependent {
            if entry.first[coordinate] != 0.0 {
                out.extend(
                    entry
                        .cells
                        .iter()
                        .map(|&(row, column)| (row, column, entry.first[coordinate])),
                );
            }
        }
        out
    }

    /// `d2B/dc_first dc_second`, as its nonzero cells: a logged diagonal's own second derivative
    /// (the entry again), and a dependent entry's.
    pub(crate) fn factor_second_derivative(
        &self,
        first: usize,
        second: usize,
    ) -> Vec<(usize, usize, f64)> {
        let mut out = Vec::new();
        if first == second && self.logged[first] {
            out.extend(
                self.cells[first]
                    .iter()
                    .map(|&(row, column)| (row, column, self.rate[first])),
            );
        }
        for entry in &self.dependent {
            let value = entry.second[first][second];
            if value != 0.0 {
                out.extend(
                    entry
                        .cells
                        .iter()
                        .map(|&(row, column)| (row, column, value)),
                );
            }
        }
        out
    }

    /// `d ln|Omega| / d c` for each chart coordinate.
    pub fn log_determinant_gradient(&self) -> &[f64] {
        &self.log_determinant_gradient
    }

    /// The number of latent coordinates `w`.
    pub fn latent_dimension(&self) -> usize {
        self.latent
    }

    /// The number of chart coordinates `c`.
    pub fn coordinates(&self) -> usize {
        self.cells.len()
    }

    /// `B` at the current point.
    pub fn factor(&self) -> &[Vec<f64>] {
        &self.factor
    }

    /// Whether a chart coordinate writes more than one cell of `B`: a `same` replica. Without one
    /// `ln|Omega|` is twice the sum of the logged diagonals, linear in the chart.
    pub fn has_replicas(&self) -> bool {
        self.cells.iter().any(|cells| cells.len() > 1)
    }

    /// The mode in this basis from its whitened coordinates `z = L^-1 eta` in the plan's factor:
    /// `z` itself where `B` is that factor, and otherwise the least-norm `w` with `B w = eta`,
    /// `B^T Omega^-1 eta = B^T L^-T z` (the mode is of that form: `w = -B^T df/d(eta)`).
    pub fn latent_mode(&self, z: &[f64]) -> Result<Vec<f64>> {
        let Some(lower) = &self.plan_lower else {
            return Ok(z.to_vec());
        };
        let q = lower.len();
        if z.len() != q {
            return Err(MantraError::Validation(format!(
                "a whitened mode of dimension {} where {q} was expected",
                z.len()
            )));
        }
        // Backward substitution: L^T x = z.
        let mut x = vec![0.0; q];
        for i in (0..q).rev() {
            let mut value = z[i];
            for (k, row) in lower.iter().enumerate().skip(i + 1) {
                value -= row[i] * x[k];
            }
            x[i] = value / lower[i][i];
        }
        Ok((0..self.latent)
            .map(|j| (0..q).map(|i| self.factor[i][j] * x[i]).sum())
            .collect())
    }

    /// `B v`: a latent vector as a random-effect one.
    pub fn eta(&self, latent: &[f64]) -> Vec<f64> {
        self.factor
            .iter()
            .map(|row| row.iter().zip(latent).map(|(b, v)| b * v).sum())
            .collect()
    }

    /// `d(eta_hat)/d(theta)` from the latent mode `w` and its sensitivity `d(w)/d(theta)`
    /// (`latent x theta_dim`), the chart coordinates being columns `chart_offset..` of `theta`:
    /// `B dw/d(theta)`, and for a chart coordinate `(dB/dc) w` beside it.
    pub fn eta_sensitivity(
        &self,
        w: &[f64],
        latent_sensitivity: &[Vec<f64>],
        chart_offset: usize,
    ) -> Vec<Vec<f64>> {
        let theta_dim = latent_sensitivity.first().map_or(0, Vec::len);
        let mut out: Vec<Vec<f64>> = self
            .factor
            .iter()
            .map(|row| {
                (0..theta_dim)
                    .map(|c| {
                        row.iter()
                            .zip(latent_sensitivity)
                            .map(|(b, s)| b * s[c])
                            .sum()
                    })
                    .collect()
            })
            .collect();
        for (a, cells) in self.cells.iter().enumerate() {
            for &(row, column) in cells {
                out[row][chart_offset + a] += self.rate[a] * w[column];
            }
        }
        // A held cell's entry moves with several coordinates (issue #209).
        for entry in &self.dependent {
            for (a, &slope) in entry.first.iter().enumerate() {
                if slope != 0.0 {
                    for &(row, column) in &entry.cells {
                        out[row][chart_offset + a] += slope * w[column];
                    }
                }
            }
        }
        out
    }

    /// The joint second-order derivative of `(theta, c, w) -> f(theta, B(c) w)` over
    /// `[theta (theta_count); c; w]` from that of `f` over `[theta; eta]`.
    pub(crate) fn compose_second_order(
        &self,
        theta_count: usize,
        w: &[f64],
        (value, gradient, hessian): (f64, Vec<f64>, Vec<Vec<f64>>),
    ) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let n = gradient.len();
        let mut jet = HigherOrderDual::constant_through_order_graded(
            value,
            n,
            2,
            theta_count,
            GradingPolicy::Gradient,
        );
        jet.d1.copy_from_slice(&gradient);
        for (i, row) in hessian.iter().enumerate() {
            jet.d2[i].copy_from_slice(row);
        }
        let composed = self.compose(&jet, theta_count, w, GradingPolicy::Gradient, None)?;
        let dimension = composed.d1.len();
        let hessian = (0..dimension).map(|i| composed.d2[i].to_vec()).collect();
        Ok((composed.value, composed.d1, hessian))
    }

    /// `<N, dB/dc_a>` for each chart coordinate `a`, with `N` a matrix of `B`'s shape (one row per
    /// random effect, one column per latent coordinate): what a functional that reads `B` linearly
    /// at fixed `N` changes by along the chart (issue #434, the factored adjoint gradient). A
    /// chart coordinate's entry is `rate N[row][column]` over the cells it writes, and a held
    /// cell's dependent entry (issue #209) adds its slope along each coordinate, as in
    /// [`Self::compose_gradient`], which is this with `N = g_eta w'`.
    pub fn contract_chart_derivative(&self, n: &[Vec<f64>]) -> Result<Vec<f64>> {
        let q = self.factor.len();
        if n.len() != q || n.iter().any(|row| row.len() != self.latent) {
            return Err(MantraError::Validation(format!(
                "a matrix to contract with the basis's chart derivative must be {q} by {}",
                self.latent
            )));
        }
        let along = |cells: &[(usize, usize)]| -> f64 {
            cells.iter().map(|&(row, column)| n[row][column]).sum()
        };
        let mut out: Vec<f64> = self
            .cells
            .iter()
            .zip(&self.rate)
            .map(|(cells, rate)| rate * along(cells))
            .collect();
        for entry in &self.dependent {
            let moved = along(&entry.cells);
            if moved != 0.0 {
                for (a, &slope) in entry.first.iter().enumerate() {
                    out[a] += slope * moved;
                }
            }
        }
        Ok(out)
    }

    /// `dB` along `direction`, a move over the chart coordinates.
    pub(crate) fn factor_along(&self, direction: &[f64]) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.latent]; self.factor.len()];
        for (coordinate, by) in direction.iter().enumerate() {
            if *by != 0.0 {
                for (row, column, value) in self.factor_first_derivative(coordinate) {
                    out[row][column] += value * by;
                }
            }
        }
        out
    }

    /// Adds `sum_b direction_b <N, d2B/dc_a dc_b>` to each `out[a]`: what
    /// [`Self::contract_chart_derivative`] at a held `N` moves by along the chart.
    pub(crate) fn add_chart_second_derivative(
        &self,
        n: &[Vec<f64>],
        direction: &[f64],
        out: &mut [f64],
    ) {
        for (a, out) in out.iter_mut().enumerate() {
            for (b, by) in direction.iter().enumerate() {
                // Only a dependent entry (issue #209) mixes two coordinates.
                if *by == 0.0 || (a != b && self.dependent.is_empty()) {
                    continue;
                }
                for (row, column, value) in self.factor_second_derivative(a, b) {
                    *out += n[row][column] * value * by;
                }
            }
        }
    }

    /// The gradient of `(theta, c, w) -> f(theta, B(c) w)` over `[theta (theta_count); c; w]` from
    /// `gradient`, that of `f` over `[theta; eta]`: the first order of [`Self::compose`] with no
    /// jet, for a caller that needs no second derivative (a posterior sampler's leapfrog step,
    /// issue #304). A chart coordinate's entry is `rate g_eta[row] w[column]` over the cells it
    /// writes, and a held cell's dependent entry (issue #209) adds its slope along each coordinate.
    pub fn compose_gradient(
        &self,
        theta_count: usize,
        w: &[f64],
        gradient: &[f64],
    ) -> Result<Vec<f64>> {
        let q = self.factor.len();
        let k = self.latent;
        let m = self.cells.len();
        if gradient.len() != theta_count + q || w.len() != k {
            return Err(MantraError::Validation(format!(
                "a gradient over {} coordinates and a latent vector of dimension {} where \
                 {theta_count} parameters, {q} random effects and {k} latent coordinates were \
                 expected",
                gradient.len(),
                w.len()
            )));
        }
        let along_eta = &gradient[theta_count..];
        // `g_eta' dB w` over the cells of `B` an entry fills.
        let along = |cells: &[(usize, usize)]| -> f64 {
            cells
                .iter()
                .map(|&(row, column)| along_eta[row] * w[column])
                .sum()
        };
        let mut out = Vec::with_capacity(theta_count + m + k);
        out.extend_from_slice(&gradient[..theta_count]);
        for a in 0..m {
            out.push(self.rate[a] * along(&self.cells[a]));
        }
        for entry in &self.dependent {
            let moved = along(&entry.cells);
            if moved != 0.0 {
                for (a, &slope) in entry.first.iter().enumerate() {
                    out[theta_count + a] += slope * moved;
                }
            }
        }
        for j in 0..k {
            out.push((0..q).map(|i| along_eta[i] * self.factor[i][j]).sum());
        }
        Ok(out)
    }

    /// The joint derivative of `(theta, c, w) -> f(theta, B(c) w)` over `[theta (theta_count); c;
    /// w]`, graded by `policy` with the chart coordinates counted with `theta`, from `jet`, that
    /// of `f` over `[theta; eta]`.
    ///
    /// `jet` may carry one more column after `eta`, the direction a Hessian-vector product
    /// differentiates along (`mantra_engine::conditional_nll_joint_hessian_vector_jet`: a tangent
    /// of the fixed and residual coordinates). The composed derivative then has that column
    /// last, and `tangent`, when given, adds a tangent of the chart coordinates to it: a slot
    /// with the direction in it is the derivative along the whole joint tangent. Slots with the
    /// direction twice are left zero; nothing reads them.
    pub(crate) fn compose(
        &self,
        jet: &HigherOrderDual,
        theta_count: usize,
        w: &[f64],
        policy: GradingPolicy,
        tangent: Option<&[f64]>,
    ) -> Result<HigherOrderDual> {
        let q = self.factor.len();
        let k = self.latent;
        let m = self.cells.len();
        let n = jet.d1.len();
        if n < theta_count + q || n > theta_count + q + 1 || w.len() != k {
            return Err(MantraError::Validation(format!(
                "a joint derivative over {n} coordinates and a latent mode of dimension {} where \
                 {theta_count} parameters, {q} random effects and {k} latent coordinates were \
                 expected",
                w.len()
            )));
        }
        if tangent.is_some_and(|tangent| tangent.len() != m) {
            return Err(MantraError::Validation(
                "an Omega tangent of the wrong dimension".into(),
            ));
        }
        let direction = (n == theta_count + q + 1).then_some(theta_count + q);
        let order = jet.max_order as usize;
        // Two Omega coordinates in one slot are read by the dense Hessian and by the tangent of
        // a Hessian-vector product; a gradient reads one.
        let pairs =
            tangent.is_some() || matches!(policy, GradingPolicy::Hessian | GradingPolicy::Dense);
        // Under `ThetaLinear` (issue #103) no slot with two theta-typed indices is kept, so the
        // source's theta-by-theta block, which only those slots read, is not tabulated either.
        let theta_pairs = !matches!(policy, GradingPolicy::ThetaLinear);
        let mixed = self.mixed(jet, theta_count, direction, order, pairs, theta_pairs);

        let dimension = theta_count + m + k + usize::from(direction.is_some());
        let mut out = HigherOrderDual::constant_through_order_graded(
            jet.value,
            dimension,
            jet.max_order,
            theta_count + m,
            policy,
        );
        let value_of = |slot: &[usize]| -> f64 {
            // A slot's indices by what they differentiate: a coordinate the observation term has
            // itself (its position in the source), an Omega chart coordinate, a latent
            // coordinate, or the direction column.
            let (mut chart, mut own, mut latent) =
                (Indices::default(), Indices::default(), Indices::default());
            let mut directions = 0;
            for &position in slot {
                if position < theta_count {
                    own.push(position);
                } else if position < theta_count + m {
                    chart.push(position - theta_count);
                } else if position < theta_count + m + k {
                    latent.push(position - theta_count - m);
                } else {
                    directions += 1;
                }
            }
            self.slot(
                &mixed,
                theta_count,
                w,
                direction,
                tangent,
                (chart, own, latent, directions),
            )
        };
        for i in 0..dimension {
            out.d1[i] = value_of(&[i]);
        }
        if order >= 2 {
            for i in 0..dimension {
                for j in out.d2.first_column_from(i)..dimension {
                    out.d2.set_symmetric(i, j, value_of(&[i, j]));
                }
            }
        }
        // Each retained slot is written at its packed offset from the memoized plan (issue
        // #434), the offset its index would resolve to.
        let (g3, g4) = (out.d3.grading(), out.d4.grading());
        let plan = |order: usize| {
            compose_plan(ComposePlanKey {
                dim: dimension,
                order,
                g3,
                g4,
            })
        };
        if order >= 3 {
            let offsets = plan(3);
            let indices = retained_indices_order3(dimension, g3);
            let packed = out.d3.as_packed_mut_slice();
            for (slot, &offset) in indices.iter().zip(&offsets.own) {
                packed[offset as usize] = value_of(slot);
            }
        }
        if order >= 4 {
            let offsets = plan(4);
            let indices = retained_indices_order4(dimension, g4);
            let packed = out.d4.as_packed_mut_slice();
            for (slot, &offset) in indices.iter().zip(&offsets.own) {
                packed[offset as usize] = value_of(slot);
            }
        }
        Ok(out)
    }

    /// See [`Mixed`]. `pairs` asks for the tables with two uncontracted source coordinates;
    /// `theta_pairs` for the second-order block of two, which a theta-linear jet does not keep.
    fn mixed(
        &self,
        jet: &HigherOrderDual,
        theta_count: usize,
        direction: Option<usize>,
        order: usize,
        pairs: bool,
        theta_pairs: bool,
    ) -> Mixed {
        let q = self.factor.len();
        let k = self.latent;
        let n = jet.d1.len();
        // Each retained slot of order three and four by one load from its tuple's packed offset
        // (issue #434): the entry `jet.d3[[i, j, l]]` reads, where it is retained.
        let offsets = |order: usize, dim: usize, grading| {
            dense_offsets(DenseOffsetsKey {
                dim,
                order,
                grading,
            })
        };
        let order3 = (jet.max_order >= 3 && jet.d3.dim() == n)
            .then(|| (offsets(3, n, jet.d3.grading()), jet.d3.as_packed_slice()));
        let order4 = (jet.max_order >= 4 && jet.d4.dim() == n)
            .then(|| (offsets(4, n, jet.d4.grading()), jet.d4.as_packed_slice()));
        let read = |table: &Option<(std::rc::Rc<DenseOffsets>, &[f64])>, flat: usize| {
            table.as_ref().and_then(|(offsets, packed)| {
                let offset = offsets.offsets[flat];
                (offset != DenseOffsets::DROPPED).then(|| packed[offset as usize])
            })
        };
        let source = |slot: &[usize]| -> Option<f64> {
            match *slot {
                [i] => Some(jet.d1[i]),
                [i, j] => jet.d2.retains(i, j).then(|| jet.d2.get(i, j)),
                [i, j, l] => read(&order3, (i * n + j) * n + l),
                [i, j, l, o] => read(&order4, ((i * n + j) * n + l) * n + o),
                _ => None,
            }
        };
        let mut data: [[Vec<f64>; 5]; 3] = Default::default();
        for own in 0..=2usize {
            for latent in 0..=4usize {
                let total = own + latent;
                // With no random effect (issue #389) a table over a latent mode has no column.
                if total == 0 || total > order || (latent > 0 && q == 0) {
                    continue;
                }
                // The second-order block is read whole. Beyond it, two uncontracted coordinates
                // are read only where two Omega coordinates share a slot, or one shares it with
                // the direction.
                let all_pairs = pairs || (total == 2 && theta_pairs);
                if own == 2 && !all_pairs && direction.is_none() {
                    continue;
                }
                let block = k.pow(latent as u32);
                let mut table = vec![0.0; n.pow(own as u32) * block];
                let cells = q.pow(latent as u32);
                let mut dense = vec![0.0; cells.max(block)];
                let mut next = vec![0.0; cells.max(block) * k.max(1)];
                let first_range = if own == 0 { 0..1 } else { 0..n };
                for u in first_range {
                    let second_range = if own == 2 { u..n } else { 0..1 };
                    for v in second_range {
                        let mut slot = [0usize; 4];
                        if own >= 1 {
                            slot[0] = u;
                        }
                        if own == 2 {
                            slot[1] = v;
                            let directions = usize::from(Some(u) == direction)
                                + usize::from(Some(v) == direction);
                            // The direction twice is never read.
                            if (directions == 2 && total > 2) || (directions == 0 && !all_pairs) {
                                continue;
                            }
                        }
                        for position in 0..latent {
                            slot[own + position] = theta_count;
                        }
                        if source(&slot[..total]).is_none() {
                            continue;
                        }
                        // The eta block of the source at this tuple, dense, then each of its
                        // modes contracted with `B`.
                        for (start, value) in dense.iter_mut().enumerate().take(cells) {
                            let mut offset = start;
                            for position in (0..latent).rev() {
                                slot[own + position] = theta_count + offset % q;
                                offset /= q;
                            }
                            *value = source(&slot[..total]).unwrap_or(0.0);
                        }
                        for mode in 0..latent {
                            // Modes before `mode` are already latent (`k` wide), those after
                            // still random-effect ones (`q` wide).
                            let before = k.pow(mode as u32);
                            let after = q.pow((latent - 1 - mode) as u32);
                            for head in 0..before {
                                for column in 0..k {
                                    let target = (head * k + column) * after;
                                    next[target..target + after].fill(0.0);
                                    for (i, row) in self.factor.iter().enumerate() {
                                        let b = row[column];
                                        if b != 0.0 {
                                            let from = (head * q + i) * after;
                                            for tail in 0..after {
                                                next[target + tail] += b * dense[from + tail];
                                            }
                                        }
                                    }
                                }
                            }
                            let filled = before * k * after;
                            if dense.len() < filled {
                                dense.resize(filled, 0.0);
                            }
                            dense[..filled].copy_from_slice(&next[..filled]);
                        }
                        let at = match own {
                            0 => 0,
                            1 => u,
                            _ => u * n + v,
                        };
                        table[at * block..(at + 1) * block].copy_from_slice(&dense[..block]);
                        if own == 2 && u != v {
                            let mirrored = v * n + u;
                            table[mirrored * block..(mirrored + 1) * block]
                                .copy_from_slice(&dense[..block]);
                        }
                    }
                }
                data[own][latent] = table;
            }
        }
        Mixed {
            dimension: n,
            latent: k,
            data,
        }
    }

    /// One slot of the composed derivative, from its chart, own and latent indices and the
    /// number of times the direction column is in it.
    fn slot(
        &self,
        mixed: &Mixed,
        theta_count: usize,
        w: &[f64],
        direction: Option<usize>,
        tangent: Option<&[f64]>,
        (chart, own, latent, directions): (Indices, Indices, Indices, usize),
    ) -> f64 {
        match directions {
            0 => self.partial(mixed, theta_count, w, chart, own, latent),
            1 => {
                // d/ds of f(theta + s v_theta, B(c + s v_c) w): the source's own direction
                // column, and each chart coordinate weighted by the tangent.
                let mut value = 0.0;
                if let Some(column) = direction {
                    value += self.partial(mixed, theta_count, w, chart, own.with(column), latent);
                }
                if let Some(tangent) = tangent {
                    if chart.len < 2 {
                        for (coordinate, &weight) in tangent.iter().enumerate() {
                            if weight != 0.0 {
                                value += weight
                                    * self.partial(
                                        mixed,
                                        theta_count,
                                        w,
                                        chart.with(coordinate),
                                        own,
                                        latent,
                                    );
                            }
                        }
                    }
                }
                value
            }
            _ => 0.0,
        }
    }

    /// The partial derivative of `f(theta, B(c) w)` with respect to the chart coordinates
    /// `chart` (at most two), the source's own coordinates `own` and the latent ones `latent`.
    ///
    /// With `beta` the entries of `B` the chart moves, `eta = B(beta) w` is bilinear in `(beta,
    /// w)`: its only derivatives are `d eta/d w_k = B e_k`, `d eta/d beta_a = E_a w` and
    /// `d^2 eta/d beta_a d w_k = E_a e_k`, with `E_a` the cells of entry `a`. The chain rule
    /// through it is then a sum over the ways each chart coordinate either stands alone
    /// (contracting a slot of `f` with `E_a w`) or pairs with one latent index of the slot
    /// (contracting it with `E_a e_k`, which removes that latent index). A logged diagonal
    /// coordinate adds the chain rule through `beta = exp(c)`.
    fn partial(
        &self,
        mixed: &Mixed,
        theta_count: usize,
        w: &[f64],
        chart: Indices,
        own: Indices,
        latent: Indices,
    ) -> f64 {
        if chart.len + own.len > 2 {
            return 0.0;
        }
        match *chart.as_slice() {
            [] => mixed.at(own.as_slice(), latent.as_slice()),
            [a] => {
                let mut value =
                    self.rate[a] * self.entry_first(mixed, theta_count, w, a, own, latent);
                for (d, entry) in self.dependent.iter().enumerate() {
                    if entry.first[a] != 0.0 {
                        let at = self.cells.len() + d;
                        value += entry.first[a]
                            * self.entry_first(mixed, theta_count, w, at, own, latent);
                    }
                }
                value
            }
            [a, b] => {
                let mut value = self.rate[a]
                    * self.rate[b]
                    * self.entry_second(mixed, theta_count, w, a, b, latent);
                if a == b && self.logged[a] {
                    value += self.rate[a] * self.entry_first(mixed, theta_count, w, a, own, latent);
                }
                if !self.dependent.is_empty() {
                    value += self.dependent_second(mixed, theta_count, w, a, b, own, latent);
                }
                value
            }
            _ => 0.0,
        }
    }

    /// The terms of the second chart derivative a held cell's entry adds (issue #209): `beta_d`
    /// moves with `c_a`, so a pair `(a, b)` reaches it through `d beta_d / d c_a` against every
    /// entry the other coordinate writes, through the pair of dependent entries, and through
    /// `d^2 beta_d / d c_a d c_b` against the first derivative.
    #[allow(clippy::too_many_arguments)]
    fn dependent_second(
        &self,
        mixed: &Mixed,
        theta_count: usize,
        w: &[f64],
        a: usize,
        b: usize,
        own: Indices,
        latent: Indices,
    ) -> f64 {
        let m = self.cells.len();
        let mut value = 0.0;
        for (d, entry) in self.dependent.iter().enumerate() {
            let at = m + d;
            if entry.first[a] != 0.0 {
                value += entry.first[a]
                    * self.rate[b]
                    * self.entry_second(mixed, theta_count, w, at, b, latent);
            }
            if entry.first[b] != 0.0 {
                value += entry.first[b]
                    * self.rate[a]
                    * self.entry_second(mixed, theta_count, w, a, at, latent);
            }
            for (e, other) in self.dependent.iter().enumerate() {
                if entry.first[a] != 0.0 && other.first[b] != 0.0 {
                    value += entry.first[a]
                        * other.first[b]
                        * self.entry_second(mixed, theta_count, w, at, m + e, latent);
                }
            }
            if entry.second[a][b] != 0.0 {
                value +=
                    entry.second[a][b] * self.entry_first(mixed, theta_count, w, at, own, latent);
            }
        }
        value
    }

    /// The cells of `B` entry `a` writes: a chart coordinate's, or (past them) a held cell's.
    fn entry_cells(&self, entry: usize) -> &[(usize, usize)] {
        match self.cells.get(entry) {
            Some(cells) => cells,
            None => &self.dependent[entry - self.cells.len()].cells,
        }
    }

    /// `d/d beta_a` of the slot `(own, latent)`.
    fn entry_first(
        &self,
        mixed: &Mixed,
        theta_count: usize,
        w: &[f64],
        a: usize,
        own: Indices,
        latent: Indices,
    ) -> f64 {
        let mut value = 0.0;
        for &(row, column) in self.entry_cells(a) {
            let with_row = own.with(theta_count + row);
            if w[column] != 0.0 {
                value += w[column] * mixed.at(with_row.as_slice(), latent.as_slice());
            }
            for (position, &index) in latent.as_slice().iter().enumerate() {
                if index == column {
                    value += mixed.at(
                        with_row.as_slice(),
                        latent.without(position, None).as_slice(),
                    );
                }
            }
        }
        value
    }

    /// `d^2/d beta_a d beta_b` of the slot `latent` (no own coordinate: a slot holds at most two
    /// that are not latent).
    fn entry_second(
        &self,
        mixed: &Mixed,
        theta_count: usize,
        w: &[f64],
        a: usize,
        b: usize,
        latent: Indices,
    ) -> f64 {
        let mut value = 0.0;
        let slots = latent.as_slice();
        for &(row_a, column_a) in self.entry_cells(a) {
            for &(row_b, column_b) in self.entry_cells(b) {
                let rows = [theta_count + row_a, theta_count + row_b];
                if w[column_a] != 0.0 && w[column_b] != 0.0 {
                    value += w[column_a] * w[column_b] * mixed.at(&rows, slots);
                }
                for (position, &index) in slots.iter().enumerate() {
                    if index == column_a && w[column_b] != 0.0 {
                        value += w[column_b]
                            * mixed.at(&rows, latent.without(position, None).as_slice());
                    }
                    if index == column_b && w[column_a] != 0.0 {
                        value += w[column_a]
                            * mixed.at(&rows, latent.without(position, None).as_slice());
                    }
                    if index == column_a {
                        for (other, &second) in slots.iter().enumerate() {
                            if other != position && second == column_b {
                                value += mixed
                                    .at(&rows, latent.without(position, Some(other)).as_slice());
                            }
                        }
                    }
                }
            }
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::DualNumber;
    use mantra_types::math;

    /// `f(x) = exp(a.x) + (b.x)^4 + x_0 x_last^2` on coordinates given as duals.
    fn objective(x: &[HigherOrderDual]) -> HigherOrderDual {
        let weights = [0.6, -0.3, 0.8, 0.5, -0.7, 0.4, 0.2];
        let quartic = [0.1, 0.0, 0.9, -0.4, 0.3, -0.2, 0.5];
        let mut linear = x[0].scale(0.0);
        let mut direction = linear.clone();
        for (index, value) in x.iter().enumerate() {
            linear = linear.add(&value.scale(weights[index % weights.len()]));
            direction = direction.add(&value.scale(quartic[index % quartic.len()]));
        }
        let square = direction.multiply(&direction);
        let last = &x[x.len() - 1];
        linear
            .exp()
            .add(&square.multiply(&square))
            .add(&x[0].multiply(last).multiply(last))
    }

    struct Case {
        theta: Vec<f64>,
        basis: MovingBasis,
        /// Chart coordinates at the current point.
        chart: Vec<f64>,
        /// Entries of `B` that no chart coordinate moves.
        constant: Vec<Vec<f64>>,
        w: Vec<f64>,
    }

    impl Case {
        fn plain(lower: Vec<Vec<f64>>, theta: Vec<f64>, w: Vec<f64>) -> Self {
            let q = lower.len();
            let mut chart = Vec::new();
            for (i, row) in lower.iter().enumerate() {
                for (j, value) in row.iter().enumerate().take(i + 1) {
                    chart.push(if i == j { math::ln(*value) } else { *value });
                }
            }
            Self {
                theta,
                basis: MovingBasis::of_factor(&lower),
                chart,
                constant: vec![vec![0.0; q]; q],
                w,
            }
        }

        /// The source derivative: `f` over `[theta; eta]`, with the direction column carrying
        /// `theta_tangent` when given.
        fn source(
            &self,
            policy: GradingPolicy,
            order: u8,
            theta_tangent: Option<&[f64]>,
        ) -> HigherOrderDual {
            let tc = self.theta.len();
            let eta = self.basis.eta(&self.w);
            let n = tc + eta.len() + usize::from(theta_tangent.is_some());
            let seed = |value: f64, axis: usize, along: f64| {
                let mut out =
                    HigherOrderDual::constant_through_order_graded(value, n, order, tc, policy);
                out.d1[axis] = 1.0;
                if along != 0.0 {
                    out.d1[n - 1] = along;
                }
                out
            };
            let mut x = Vec::new();
            for (a, &value) in self.theta.iter().enumerate() {
                x.push(seed(value, a, theta_tangent.map_or(0.0, |t| t[a])));
            }
            for (i, &value) in eta.iter().enumerate() {
                x.push(seed(value, tc + i, 0.0));
            }
            objective(&x)
        }

        /// The composed derivative taken directly: `f(theta, B(c) w)` over `[theta; c; w]`, each
        /// coordinate seeded and `B(c) w` formed in the dual arithmetic.
        fn direct(
            &self,
            policy: GradingPolicy,
            order: u8,
            tangent: Option<(&[f64], &[f64])>,
        ) -> HigherOrderDual {
            let tc = self.theta.len();
            let m = self.chart.len();
            let k = self.w.len();
            let q = self.basis.factor().len();
            let n = tc + m + k + usize::from(tangent.is_some());
            let seed = |value: f64, axis: usize, along: f64| {
                let mut out =
                    HigherOrderDual::constant_through_order_graded(value, n, order, tc + m, policy);
                out.d1[axis] = 1.0;
                if along != 0.0 {
                    out.d1[n - 1] = along;
                }
                out
            };
            let mut x = Vec::new();
            for (a, &value) in self.theta.iter().enumerate() {
                x.push(seed(value, a, tangent.map_or(0.0, |(theta, _)| theta[a])));
            }
            let entries: Vec<HigherOrderDual> = (0..m)
                .map(|a| {
                    let coordinate = seed(
                        self.chart[a],
                        tc + a,
                        tangent.map_or(0.0, |(_, chart)| chart[a]),
                    );
                    if self.basis.logged[a] {
                        coordinate.exp()
                    } else {
                        coordinate
                    }
                })
                .collect();
            let latent: Vec<HigherOrderDual> =
                (0..k).map(|j| seed(self.w[j], tc + m + j, 0.0)).collect();
            for i in 0..q {
                let mut eta = latent[0].scale(0.0);
                for j in 0..k {
                    if self.constant[i][j] != 0.0 {
                        eta = eta.add(&latent[j].scale(self.constant[i][j]));
                    }
                }
                for (a, cells) in self.basis.cells.iter().enumerate() {
                    for &(row, column) in cells {
                        if row == i {
                            eta = eta.add(&entries[a].multiply(&latent[column]));
                        }
                    }
                }
                x.push(eta);
            }
            objective(&x)
        }

        fn check(&self, policy: GradingPolicy, order: u8, tangent: Option<(&[f64], &[f64])>) {
            let tc = self.theta.len();
            let m = self.chart.len();
            let k = self.w.len();
            let source = self.source(policy, order, tangent.map(|(theta, _)| theta));
            let composed = self
                .basis
                .compose(
                    &source,
                    tc,
                    &self.w,
                    policy,
                    tangent.map(|(_, chart)| chart),
                )
                .unwrap();
            let direct = self.direct(policy, order, tangent);
            let n = direct.d1.len();
            assert_eq!(composed.d1.len(), n);
            let is_direction = |i: usize| tangent.is_some() && i == n - 1;
            let checked = |slot: &[usize]| {
                let directions = slot.iter().filter(|&&i| is_direction(i)).count();
                let parameters = slot.iter().filter(|&&i| i < tc + m).count();
                directions < 2 && parameters + directions <= 2
            };
            let mut scale = 0.0_f64;
            let mut compared = 0;
            let mut close = |a: f64, b: f64, slot: &[usize]| {
                scale = scale.max(b.abs());
                compared += 1;
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs().max(b.abs())),
                    "{policy:?} order {order} slot {slot:?} (theta {tc}, chart {m}, latent {k}): \
                     composed {a} against direct {b}"
                );
            };
            assert!((composed.value - direct.value).abs() <= 1e-13 * direct.value.abs());
            if tangent.is_none() {
                // The first-order composition is the composed derivative's first order.
                let gradient = self
                    .basis
                    .compose_gradient(tc, &self.w, &source.d1)
                    .unwrap();
                assert_eq!(gradient.len(), n);
                for i in 0..n {
                    let (a, b) = (gradient[i], composed.d1[i]);
                    assert!(
                        (a - b).abs() <= 1e-13 * (1.0 + b.abs()),
                        "first order, coordinate {i}: {a} against {b}"
                    );
                }
            }
            for i in 0..n {
                close(composed.d1[i], direct.d1[i], &[i]);
                for j in 0..n {
                    if checked(&[i, j]) {
                        close(composed.d2[i][j], direct.d2[i][j], &[i, j]);
                    }
                    for l in 0..n {
                        if order >= 3 && direct.d3.retains([i, j, l]) && checked(&[i, j, l]) {
                            close(composed.d3[[i, j, l]], direct.d3[[i, j, l]], &[i, j, l]);
                        }
                        if order >= 4 {
                            for o in 0..n {
                                if direct.d4.retains([i, j, l, o]) && checked(&[i, j, l, o]) {
                                    close(
                                        composed.d4[[i, j, l, o]],
                                        direct.d4[[i, j, l, o]],
                                        &[i, j, l, o],
                                    );
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                compared > 50 && scale > 1e-2,
                "{compared} slots, scale {scale}"
            );
        }
    }

    #[test]
    fn the_composed_derivative_is_the_derivative_in_the_chart_and_latent_coordinates() {
        // A collapsed pivot in the second row: no slot of the composed derivative divides by it.
        let case = Case::plain(
            vec![
                vec![0.7, 0.0, 0.0],
                vec![-0.2, 1e-9, 0.0],
                vec![0.4, 0.3, 0.05],
            ],
            vec![0.3, -0.4],
            vec![0.2, -0.1, 0.5],
        );
        case.check(GradingPolicy::Hessian, 4, None);
        case.check(GradingPolicy::Gradient, 3, None);
        case.check(GradingPolicy::Gradient, 2, None);
        let theta_tangent = [0.7, -0.3];
        let chart_tangent = [0.4, -0.6, 0.9, 0.2, -0.5, 0.3];
        case.check(
            GradingPolicy::HessianVector,
            4,
            Some((&theta_tangent, &chart_tangent)),
        );
        // A tangent of the fixed coordinates alone, and of the chart alone.
        case.check(
            GradingPolicy::HessianVector,
            4,
            Some((&theta_tangent, &[0.0; 6])),
        );
        case.check(
            GradingPolicy::HessianVector,
            4,
            Some((&[0.0, 0.0], &chart_tangent)),
        );
    }

    /// Two free effects, a replica of the second (whose row of the free factor reaches into the
    /// first's column, so the replica's rows are not a factor of their own) and a held effect.
    #[test]
    fn a_replica_and_a_held_effect_are_rows_of_the_same_basis() {
        let free_lower = vec![vec![0.6, 0.0], vec![0.25, 0.3]];
        let held = vec![(vec![3], vec![vec![0.8]])];
        let replicas = vec![(vec![1], vec![2])];
        // The plan's own factor of the whole covariance: free block, replica variance, held.
        let replica_sd = (0.25f64 * 0.25 + 0.3 * 0.3).sqrt();
        let plan_lower = vec![
            vec![0.6, 0.0, 0.0, 0.0],
            vec![0.25, 0.3, 0.0, 0.0],
            vec![0.0, 0.0, replica_sd, 0.0],
            vec![0.0, 0.0, 0.0, 0.8],
        ];
        let basis = MovingBasis::from_structure(
            4,
            &[0, 1],
            &free_lower,
            &replicas,
            &held,
            &plan_lower,
            None,
            &[],
        )
        .unwrap();
        assert_eq!(basis.latent_dimension(), 5);
        // ln|Omega| = 2 ln l00 + 2 ln l11 + ln(l10^2 + l11^2) + const, in the coordinates
        // (ln l00, l10, ln l11).
        let variance = 0.25f64 * 0.25 + 0.3 * 0.3;
        let expected = [2.0, 2.0 * 0.25 / variance, 2.0 + 2.0 * 0.3 * 0.3 / variance];
        for (got, expected) in basis.log_determinant_gradient().iter().zip(expected) {
            assert!((got - expected).abs() < 1e-14, "{got} against {expected}");
        }
        // B B^T is the covariance the chart expands to.
        let b = basis.factor();
        for i in 0..4 {
            for j in 0..4 {
                let product: f64 = (0..5).map(|c| b[i][c] * b[j][c]).sum();
                let expected: f64 = (0..4).map(|c| plan_lower[i][c] * plan_lower[j][c]).sum();
                assert!((product - expected).abs() < 1e-15, "({i}, {j})");
            }
        }
        // A mode handed over in the plan's factor is the same random-effect vector in this one.
        let z = [0.4, -0.7, 1.1, 0.3];
        let eta: Vec<f64> = (0..4)
            .map(|i| (0..4).map(|j| plan_lower[i][j] * z[j]).sum())
            .collect();
        let w = basis.latent_mode(&z).unwrap();
        for (a, b) in basis.eta(&w).iter().zip(&eta) {
            assert!((a - b).abs() < 1e-15);
        }
        let mut constant = vec![vec![0.0; 5]; 4];
        constant[3][4] = 0.8;
        let case = Case {
            theta: vec![0.3],
            chart: vec![math::ln(0.6f64), 0.25, math::ln(0.3f64)],
            constant,
            w,
            basis,
        };
        case.check(GradingPolicy::Hessian, 4, None);
        case.check(GradingPolicy::Gradient, 3, None);
        case.check(
            GradingPolicy::HessianVector,
            4,
            Some((&[0.5], &[0.4, -0.6, 0.9])),
        );
    }

    /// The factor's own chart derivatives, which Louis' identity reads, against differences of the
    /// factor rebuilt at moved chart coordinates. `Cov(1, 0)` is held at `c`, so `L_10 = c / L_00`
    /// is a dependent entry and both kinds of cell are checked.
    #[test]
    fn the_factor_derivatives_are_those_of_the_rebuilt_factor() {
        let held = 0.12;
        let build = |chart: &[f64]| {
            let (l00, l11) = (math::exp(chart[0]), math::exp(chart[1]));
            let l10 = held / l00;
            let lower = vec![vec![l00, 0.0], vec![l10, l11]];
            let first = vec![-l10, 0.0];
            let second = vec![vec![l10, 0.0], vec![0.0, 0.0]];
            MovingBasis::from_structure(
                2,
                &[0, 1],
                &lower,
                &[],
                &[],
                &lower,
                Some(&[0, 2]),
                &[(1, first, second)],
            )
            .unwrap()
        };
        let dense = |cells: Vec<(usize, usize, f64)>| {
            let mut out = vec![vec![0.0; 2]; 2];
            for (row, column, value) in cells {
                out[row][column] += value;
            }
            out
        };
        let chart = [math::ln(0.6f64), math::ln(0.3f64)];
        let moved = |coordinate: usize, step: f64| {
            let mut at = chart;
            at[coordinate] += step;
            build(&at)
        };
        let basis = build(&chart);
        assert_eq!(basis.coordinates(), 2);
        let h = 1e-6;
        let (mut dependent_first, mut dependent_second) = (0, 0);
        for d in 0..2 {
            let (up, down) = (moved(d, h), moved(d, -h));
            let first = dense(basis.factor_first_derivative(d));
            for i in 0..2 {
                for c in 0..2 {
                    let expected = (up.factor()[i][c] - down.factor()[i][c]) / (2.0 * h);
                    assert!(
                        (first[i][c] - expected).abs() < 1e-9,
                        "dB[{i}][{c}]/dc{d}: {} against {expected}",
                        first[i][c]
                    );
                    dependent_first += usize::from((i, c) == (1, 0) && expected.abs() > 1e-3);
                }
            }
            for e in 0..2 {
                let second = dense(basis.factor_second_derivative(d, e));
                let (up, down) = (
                    dense(moved(e, h).factor_first_derivative(d)),
                    dense(moved(e, -h).factor_first_derivative(d)),
                );
                for i in 0..2 {
                    for c in 0..2 {
                        let expected = (up[i][c] - down[i][c]) / (2.0 * h);
                        assert!(
                            (second[i][c] - expected).abs() < 1e-8,
                            "d2B[{i}][{c}]/dc{d}dc{e}: {} against {expected}",
                            second[i][c]
                        );
                        dependent_second += usize::from((i, c) == (1, 0) && expected.abs() > 1e-3);
                    }
                }
            }
        }
        assert_eq!((dependent_first, dependent_second), (1, 1));
    }
}
