//! The stage matrix of `rodas4_jet` over the compiled pattern of the state Jacobian (issue #165):
//! what a method-of-lines field, or any network whose states read few others, does not store,
//! difference or eliminate. The dense route's operations in the dense route's order, less those on
//! an entry the pattern says is zero, so the numbers are the dense route's and the choice between
//! them ([`JacobianPattern::of`]) is one of cost alone.
//!
//! - **Differences.** Columns no row reads two of share one perturbed evaluation. A row's
//!   perturbed value then differs from the unperturbed one by its one perturbed column, as it does
//!   when the columns are perturbed one at a time.
//! - **Elimination.** Rows hold their nonzero columns and take fill as it arises. A structural zero
//!   is never the larger pivot candidate, so the row exchanges are the dense ones.
//! - **A number that is not finite** in the matrix is the dense route's, where it spreads through the
//!   zeros too.

use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan};
use mantra_types::Result;

use crate::rodas4_jet::{singular_column, JET_PIVOT_FLOOR};

/// The fewest states the pattern is used at, and the largest share of the matrix it may fill:
/// below or above them the dense loops cost no more.
const MIN_STATES: usize = 8;
const MAX_DENSITY: f64 = 0.5;

/// A row's entries by increasing column.
pub(crate) type SparseRow<T> = Vec<(usize, T)>;

/// The Jacobian's pattern, with its columns in groups no row reads two of.
pub(crate) struct JacobianPattern {
    pub(crate) rows: std::sync::Arc<[Box<[usize]>]>,
    pub(crate) groups: Vec<Vec<usize>>,
}

impl JacobianPattern {
    /// The pattern of `plan`'s dynamics over `states` states, where using it costs less. `None`
    /// too where a derivative reads a state the pattern does not list: through an algebraic
    /// variable's solve or a delayed state.
    pub(crate) fn of(plan: &ExecutableModelPlan, states: usize) -> Option<Self> {
        let CompiledComponent::GenericOde(ode) = &plan.kernel else {
            return None;
        };
        let applies = ode.algebraic.is_none()
            && ode.delays.is_none()
            && ode.process_noise.is_none()
            && ode.jacobian_pattern.len() == states
            && states >= MIN_STATES
            && ode.jacobian_density() <= MAX_DENSITY;
        applies.then(|| Self::new(ode.jacobian_pattern.clone()))
    }

    pub(crate) fn new(rows: std::sync::Arc<[Box<[usize]>]>) -> Self {
        let mut groups: Vec<(Vec<usize>, Vec<bool>)> = Vec::new();
        let mut readers = vec![Vec::new(); rows.len()];
        for (row, columns) in rows.iter().enumerate() {
            for &column in columns {
                readers[column].push(row);
            }
        }
        for (column, readers) in readers.iter().enumerate() {
            let free = groups
                .iter()
                .position(|(_, taken)| readers.iter().all(|&row| !taken[row]));
            let at = free.unwrap_or_else(|| {
                groups.push((Vec::new(), vec![false; rows.len()]));
                groups.len() - 1
            });
            groups[at].0.push(column);
            for &row in readers {
                groups[at].1[row] = true;
            }
        }
        Self {
            rows,
            groups: groups.into_iter().map(|(columns, _)| columns).collect(),
        }
    }
}

/// `L` and `U` of the row-exchanged matrix, each row its nonzero columns.
#[derive(Debug)]
pub(crate) struct SparseJetLu<T> {
    lower: Vec<SparseRow<T>>,
    /// The diagonal first.
    upper: Vec<SparseRow<T>>,
    pivots: Vec<usize>,
}

impl<T: DualNumber> SparseJetLu<T> {
    /// [`crate::rodas4_jet::JetLu::factor`] over the rows' nonzero columns.
    pub(crate) fn factor(mut rows: Vec<SparseRow<T>>) -> Result<Self> {
        let n = rows.len();
        let mut lower: Vec<SparseRow<T>> = (0..n).map(|_| Vec::new()).collect();
        let mut pivots: Vec<usize> = (0..n).collect();
        // Every row at or below `col` has lost its columns before `col`.
        let leads = |row: &SparseRow<T>, col: usize| row.first().is_some_and(|(at, _)| *at == col);
        for col in 0..n {
            let (mut max_row, mut max_val) = (col, 0.0);
            for (row, entries) in rows.iter().enumerate().skip(col) {
                if leads(entries, col) {
                    let v = entries[0].1.value().abs();
                    if v > max_val {
                        (max_row, max_val) = (row, v);
                    }
                }
            }
            if max_val <= JET_PIVOT_FLOOR {
                return Err(singular_column(col, max_val));
            }
            rows.swap(max_row, col);
            lower.swap(max_row, col);
            pivots.swap(max_row, col);
            let (above, below) = rows.split_at_mut(col + 1);
            let pivot_row = &above[col];
            for (row, lower) in below.iter_mut().zip(&mut lower[col + 1..]) {
                if !leads(row, col) {
                    continue;
                }
                let entries = std::mem::take(row);
                let mut entries = entries.into_iter().peekable();
                let (_, lead) = entries.next().expect("a leading entry");
                let factor = lead.divide(&pivot_row[0].1);
                for (k, above) in &pivot_row[1..] {
                    while let Some(entry) = entries.next_if(|(at, _)| at < k) {
                        row.push(entry);
                    }
                    let own = match entries.next_if(|(at, _)| at == k) {
                        Some((_, own)) => own,
                        None => T::constant(0.0, above.dimension()).scale(-1.0),
                    };
                    row.push((*k, own.subtract(&factor.multiply(above))));
                }
                row.extend(entries);
                lower.push((col, factor));
            }
        }
        Ok(Self {
            lower,
            upper: rows,
            pivots,
        })
    }

    /// [`crate::rodas4_jet::JetLu::solve_in_place`] over the nonzero columns.
    pub(crate) fn solve_in_place(&self, b: &mut [T]) {
        let mut x: Vec<T> = self.pivots.iter().map(|&row| b[row].clone()).collect();
        for (row, entries) in self.lower.iter().enumerate() {
            for (col, entry) in entries {
                x[row] = x[row].subtract(&entry.multiply(&x[*col]));
            }
        }
        for (row, entries) in self.upper.iter().enumerate().rev() {
            for (col, entry) in &entries[1..] {
                x[row] = x[row].subtract(&entry.multiply(&x[*col]));
            }
            x[row] = x[row].divide(&entries[0].1);
        }
        b.clone_from_slice(&x);
    }
}
