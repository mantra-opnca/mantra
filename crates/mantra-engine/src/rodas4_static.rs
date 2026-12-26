//! The stage matrix of `rodas4_static_bdf` (issue #483): eliminated in one order, chosen once
//! from the pattern of the state Jacobian, with no row exchanges.
//!
//! The tableau, the step control and the record timeline are [`crate::rodas4_jet`]'s; this module
//! gives them another [`StageMatrix`]. A fixed order makes every elimination of a model the same
//! list of operations, which is what a program compiled once, and many solves run together, need.
//! [`Elimination::factor`] and [`Elimination::solve`] are written once over
//! [`LaneScalar`]: run on `f64`, or recorded as two [`ScalarProgram`]s a back end compiles, to the
//! same bits. Where programs are in force the whole step is one recorded source
//! ([`whole_step`]), and this form is its reference. Both are the reference for a device's form,
//! not a faster processor method: without a device it was slower than `bdf` on most systems
//! measured (`docs/execution-contract.md`).
//!
//! A fixed order can meet a pivot an exchange would have avoided. Each pivot is tested
//! ([`PIVOT_FLOOR`]); one that fails ends the solve by name, and `bdf` then solves it from its
//! start, as the method declares (`ode.rs`, `solve_static_order`).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

use mantra_model::lanes::recorded::{record, Recorded, ScalarProgram};
use mantra_model::lanes::{LaneMask, LaneScalar};
use mantra_model::{DualNumber, ExecutableModelPlan, TapeIdentity};
use mantra_types::{MantraError, OdeSolverFailureKind, Result};

use crate::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use crate::rodas4::{RODAS4, STAGES};
use crate::rodas4_jet::{build_sparse_jet_fd_jacobian, JetRhsLeaves, StageMatrix, Value};
use crate::rodas4_jet_sparse::JacobianPattern;

mod whole_step;
use whole_step::{StepPrograms, WholeStep};

/// The states each state's derivative reads, its own among them, increasing.
pub(crate) type Rows = Arc<[Box<[usize]>]>;

/// A pivot is accepted while it is above this share of the numbers it was summed from, and while
/// the diagonal entry it began as is at least this share of what the elimination took from it: at
/// least ten of its sixteen digits are then its own. Part of the method, not a setting.
const PIVOT_FLOOR: f64 = 1e-6;

/// `target -= multiplier * source`, by slot.
#[derive(Debug, Clone, Copy)]
struct Update {
    target: usize,
    source: usize,
}

/// One row's part of eliminating a column.
#[derive(Debug)]
struct Below {
    row: usize,
    /// The slot of the row's entry in the column, which becomes the multiplier.
    lead: usize,
    /// The update of the row's own diagonal, whose size the pivot test keeps, and the others.
    diagonal: Option<Update>,
    others: Vec<Update>,
}

/// One pattern's elimination: the order, the fill, and every operation by slot.
pub(crate) struct Elimination {
    rows: Rows,
    jacobian: JacobianPattern,
    /// The state eliminated at each place.
    order: Vec<usize>,
    /// The slot each entry of the Jacobian, row by row, is written to.
    entries: Vec<usize>,
    slots: usize,
    /// By place.
    diagonal: Vec<usize>,
    below: Vec<Vec<Below>>,
    /// The factor's entries before and after the diagonal of each place: `(slot, place)`.
    lower: Vec<Vec<(usize, usize)>>,
    upper: Vec<Vec<(usize, usize)>>,
    pivot_floor: f64,
}

/// Symmetric minimum degree over `rows`: the state coupled to the fewest of those left comes
/// next, the lowest position on a tie.
fn minimum_degree(rows: &[Box<[usize]>]) -> Vec<usize> {
    let mut couples: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); rows.len()];
    for (row, columns) in rows.iter().enumerate() {
        for &column in columns.iter().filter(|&&column| column != row) {
            couples[row].insert(column);
            couples[column].insert(row);
        }
    }
    let mut left: BTreeSet<usize> = (0..rows.len()).collect();
    let mut order = Vec::with_capacity(rows.len());
    while let Some(&next) = left.iter().min_by_key(|&&state| couples[state].len()) {
        left.remove(&next);
        order.push(next);
        let around = std::mem::take(&mut couples[next]);
        for &one in &around {
            couples[one].extend(around.iter().filter(|&&other| other != one));
            couples[one].remove(&next);
        }
    }
    order
}

/// The columns, by place, each row of the factor holds: its own and the fill.
fn filled(rows: &[Box<[usize]>], order: &[usize]) -> Vec<BTreeSet<usize>> {
    let mut place = vec![0; order.len()];
    for (at, &state) in order.iter().enumerate() {
        place[state] = at;
    }
    let mut filled: Vec<BTreeSet<usize>> = order
        .iter()
        .map(|&state| rows[state].iter().map(|&column| place[column]).collect())
        .collect();
    for col in 0..order.len() {
        let beyond: Vec<usize> = filled[col].range(col + 1..).copied().collect();
        for row in &mut filled[col + 1..] {
            if row.contains(&col) {
                row.extend(&beyond);
            }
        }
    }
    filled
}

impl Elimination {
    pub(crate) fn of(rows: &Rows) -> Self {
        let order = minimum_degree(rows);
        let filled = filled(rows, &order);
        Self::over(rows, order, &filled)
    }

    fn over(rows: &Rows, order: Vec<usize>, filled: &[BTreeSet<usize>]) -> Self {
        let n = order.len();
        let mut place = vec![0; n];
        for (at, &state) in order.iter().enumerate() {
            place[state] = at;
        }
        let mut slots = 0;
        let slot: Vec<Vec<(usize, usize)>> = filled
            .iter()
            .map(|columns| {
                let row = columns.iter().map(|&column| {
                    slots += 1;
                    (column, slots - 1)
                });
                row.collect()
            })
            .collect();
        let find = |row: usize, column: usize| {
            let at = slot[row].binary_search_by_key(&column, |&(column, _)| column);
            at.ok().map(|at| slot[row][at].1)
        };
        let entries = rows
            .iter()
            .enumerate()
            .flat_map(|(row, columns)| columns.iter().map(move |&column| (row, column)))
            .map(|(row, column)| find(place[row], place[column]).expect("an entry of the pattern"))
            .collect();
        let below = (0..n).map(|col| {
            let beyond: Vec<_> = slot[col].iter().filter(|(k, _)| *k > col).collect();
            let rows = (col + 1..n).filter_map(|row| {
                let lead = find(row, col)?;
                let mut step = Below {
                    row,
                    lead,
                    diagonal: None,
                    others: Vec::new(),
                };
                for &&(k, source) in &beyond {
                    // Every one is there: `filled` closes the pattern under this update.
                    let Some(target) = find(row, k) else { continue };
                    let update = Update { target, source };
                    if k == row {
                        step.diagonal = Some(update);
                    } else {
                        step.others.push(update);
                    }
                }
                Some(step)
            });
            rows.collect()
        });
        let part = |keep: fn(usize, usize) -> bool| -> Vec<Vec<(usize, usize)>> {
            let rows = slot.iter().enumerate().map(|(row, columns)| {
                let kept = columns.iter().filter(|(column, _)| keep(*column, row));
                kept.map(|&(column, slot)| (slot, column)).collect()
            });
            rows.collect()
        };
        Self {
            jacobian: JacobianPattern::new(rows.clone()),
            rows: rows.clone(),
            entries,
            slots,
            diagonal: (0..n)
                .map(|at| find(at, at).expect("a diagonal entry"))
                .collect(),
            below: below.collect(),
            lower: part(|column, row| column < row),
            upper: part(|column, row| column > row),
            order,
            pivot_floor: PIVOT_FLOOR,
        }
    }

    /// The factors of `shift I - J` into `w`, `jacobian` holding `J`'s entries row by row, or the
    /// place whose pivot is refused.
    fn factor<L: LaneScalar>(
        &self,
        jacobian: &[L],
        shift: L,
        w: &mut Vec<L>,
    ) -> std::result::Result<(), usize> {
        w.clear();
        w.resize(self.slots, L::splat(0.0));
        for (&slot, &entry) in self.entries.iter().zip(jacobian) {
            w[slot] = entry * L::splat(-1.0);
        }
        let floor = L::splat(self.pivot_floor);
        // Of each diagonal entry: the numbers it is the sum of, itself, and the sizes of what the
        // elimination has taken from it.
        let mut parts = Vec::with_capacity(self.order.len());
        for &at in &self.diagonal {
            let size = shift + w[at].abs();
            w[at] += shift;
            parts.push((size, w[at], L::splat(0.0)));
        }
        for (col, below) in self.below.iter().enumerate() {
            let pivot = w[self.diagonal[col]];
            let (size, original, taken) = parts[col];
            let held = (floor * (size + taken))
                .less_than(pivot.abs())
                .and((floor * taken).at_most(original.abs()));
            if !held.all() {
                return Err(col);
            }
            for step in below {
                let multiplier = w[step.lead] / pivot;
                w[step.lead] = multiplier;
                if let Some(Update { target, source }) = step.diagonal {
                    let update = multiplier * w[source];
                    parts[step.row].2 += update.abs();
                    w[target] -= update;
                }
                for &Update { target, source } in &step.others {
                    let update = multiplier * w[source];
                    w[target] -= update;
                }
            }
        }
        Ok(())
    }

    /// `r` replaced by the solution, `x` being room to work in.
    fn solve<L: LaneScalar>(&self, w: &[L], r: &mut [L], x: &mut Vec<L>) {
        x.clear();
        for (lower, &state) in self.lower.iter().zip(&self.order) {
            let mut value = r[state];
            for &(slot, column) in lower {
                value -= w[slot] * x[column];
            }
            x.push(value);
        }
        for (row, upper) in self.upper.iter().enumerate().rev() {
            let mut value = x[row];
            for &(slot, column) in upper {
                value -= w[slot] * x[column];
            }
            x[row] = value / w[self.diagonal[row]];
        }
        for (&value, &state) in x.iter().zip(&self.order) {
            r[state] = value;
        }
    }

    /// The two programs of the elimination: `[jacobian entries, shift] -> factors`, whose guards
    /// are the pivot tests, and `[factors, r] -> x`, which has none. Recorded at a point where
    /// every pivot held; `None` where the recorder refuses.
    fn programs(&self, jacobian: &[f64], shift: f64) -> Option<[ScalarProgram; 2]> {
        let mut inputs = jacobian.to_vec();
        inputs.push(shift);
        let (factor, factors) = record(&inputs, |inputs: &[Recorded]| {
            let (jacobian, shift) = inputs.split_at(jacobian.len());
            let mut w = Vec::new();
            match self.factor(jacobian, shift[0], &mut w) {
                Ok(()) => w,
                Err(_) => Vec::new(),
            }
        })
        .ok()?;
        if factors.len() != self.slots {
            return None;
        }
        let mut inputs = factors;
        inputs.resize(self.slots + self.order.len(), 1.0);
        let (solve, _) = record(&inputs, |inputs: &[Recorded]| {
            let (w, r) = inputs.split_at(self.slots);
            let mut r = r.to_vec();
            self.solve(w, &mut r, &mut Vec::new());
            r
        })
        .ok()?;
        Some([factor, solve])
    }
}

/// One pattern's elimination as a back end's programs, shared by every solve that runs it
/// (`kernel_program::tape_program::TapePrograms`).
#[derive(Default)]
pub(crate) struct EliminationPrograms {
    /// `None` inside where the recorder or the back end refused.
    made: OnceLock<Option<[Box<dyn RunnableProgram>; 2]>>,
    /// Held by the one solve that is compiling; only ever tried, never waited for.
    recording: Mutex<()>,
    /// The whole step's, by the tape and the compartment of each state leaf.
    #[allow(clippy::type_complexity)]
    steps: Mutex<HashMap<(TapeIdentity, Vec<usize>), Arc<StepPrograms>>>,
}

impl EliminationPrograms {
    fn runnable(&self) -> Option<&[Box<dyn RunnableProgram>; 2]> {
        self.made.get().and_then(Option::as_ref)
    }

    fn make(&self, of: &Elimination, backend: &dyn ProgramBackend, jacobian: &[f64], shift: f64) {
        if self.made.get().is_some() {
            return;
        }
        let _recorder = match self.recording.try_lock() {
            Ok(recorder) => recorder,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if self.made.get().is_some() {
            return;
        }
        let made = of.programs(jacobian, shift).and_then(|[factor, solve]| {
            Some([
                backend.compile(&factor).ok()?,
                backend.compile(&solve).ok()?,
            ])
        });
        let _ = self.made.set(made);
    }
}

thread_local! {
    /// This thread's last elimination: consecutive solves are nearly always of one model, whose
    /// plan is recompiled at every step of a fit while its pattern stays. A function of the
    /// pattern alone, so which thread made it changes nothing.
    static LAST: RefCell<Option<Arc<Elimination>>> = const { RefCell::new(None) };
}

fn elimination(rows: &Rows) -> Arc<Elimination> {
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        if let Some(kept) = last.as_ref() {
            if Arc::ptr_eq(&kept.rows, rows) || kept.rows == *rows {
                return kept.clone();
            }
        }
        last.insert(Arc::new(Elimination::of(rows))).clone()
    })
}

/// The stage matrices of one solve in the fixed order.
pub(crate) struct FixedOrder<'p> {
    plan: &'p ExecutableModelPlan,
    elimination: Arc<Elimination>,
    /// The whole step as programs, where a drive began that may take them.
    whole: Option<WholeStep<'p>>,
    /// The right-hand side's evaluations inside them.
    evaluations: u64,
    programs: Option<(Arc<EliminationPrograms>, Arc<dyn ProgramBackend>)>,
    /// The state the Jacobian below was differenced at, its entries row by row then the shift, and
    /// the right-hand side there: a step rejected and tried again begins at the same state.
    at: Vec<f64>,
    entries: Vec<f64>,
    f0: Vec<Value>,
    jacobians: u64,
    /// The factors, then the right-hand side of the solve in hand.
    factors: Vec<f64>,
    solution: Vec<f64>,
    room: Vec<f64>,
}

impl<'p> FixedOrder<'p> {
    /// For `plan`'s right-hand side, of the state alone, whose Jacobian's pattern is `rows`.
    pub(crate) fn new(plan: &'p ExecutableModelPlan, rows: &Rows) -> Self {
        let elimination = elimination(rows);
        Self {
            plan,
            whole: None,
            evaluations: 0,
            programs: crate::kernel_program::tape_program::elimination_programs(rows),
            at: Vec::new(),
            entries: Vec::new(),
            f0: Vec::new(),
            jacobians: 0,
            factors: Vec::new(),
            solution: Vec::new(),
            room: Vec::new(),
            elimination,
        }
    }

    /// Whether the Jacobian in hand was differenced at `y`.
    fn holds(&self, y: &[Value]) -> bool {
        let mut pairs = self.at.iter().zip(y);
        self.at.len() == y.len() && pairs.all(|(a, b)| a.to_bits() == b.value().to_bits())
    }
}

fn refused(message: String) -> MantraError {
    MantraError::OdeSolverFailure {
        kind: OdeSolverFailureKind::SingularStageMatrix,
        message,
    }
}

impl StageMatrix<Value> for FixedOrder<'_> {
    const NAME: &'static str = "rodas4_static_bdf";

    fn factor<F: FnMut(&[Value]) -> Vec<Value>>(
        &mut self,
        rhs: &mut F,
        y: &[Value],
        dt: f64,
    ) -> Result<Option<Vec<Value>>> {
        if self.entries.is_empty() || !self.holds(y) {
            self.jacobians += 1;
            self.entries.clear();
            let Some((f0, rows)) = build_sparse_jet_fd_jacobian(rhs, y, &self.elimination.jacobian)
            else {
                return Err(refused(
                    "rodas4_static_bdf: the state Jacobian is not finite".into(),
                ));
            };
            let entries = rows.iter().flatten().map(|(_, entry)| entry.value());
            self.entries.extend(entries);
            self.entries.push(0.0);
            self.at = y.iter().map(DualNumber::value).collect();
            self.f0 = f0;
        }
        let shift = 1.0 / (RODAS4.gamma * dt);
        let last = self.entries.len() - 1;
        self.entries[last] = shift;
        let compiled = self
            .programs
            .as_ref()
            .and_then(|(programs, _)| programs.runnable());
        if let Some([factor, _]) = compiled {
            self.factors.resize(self.elimination.slots, 0.0);
            if factor.run(&self.entries, &mut self.factors) {
                return Ok(Some(self.f0.clone()));
            }
        }
        // No program, or one that stopped at a refused pivot, which this names.
        let jacobian = &self.entries[..last];
        if let Err(place) = self.elimination.factor(jacobian, shift, &mut self.factors) {
            let state = self.elimination.order[place] + 1;
            return Err(refused(format!(
                "rodas4_static_bdf: the pivot of state {state} in the fixed elimination order is \
                 lost to cancellation at a step of {dt:e}"
            )));
        }
        if let Some((programs, backend)) = &self.programs {
            programs.make(&self.elimination, &**backend, jacobian, shift);
        }
        Ok(Some(self.f0.clone()))
    }

    fn solve(&mut self, r: &mut [Value]) -> Result<()> {
        let values = r.iter().map(DualNumber::value);
        let compiled = self
            .programs
            .as_ref()
            .and_then(|(programs, _)| programs.runnable());
        let mut answered = false;
        if let Some([_, solve]) = compiled {
            self.factors.truncate(self.elimination.slots);
            self.factors.extend(values.clone());
            self.solution.resize(r.len(), 0.0);
            answered = solve.run(&self.factors, &mut self.solution);
            self.factors.truncate(self.elimination.slots);
        }
        if !answered {
            self.solution.clear();
            self.solution.extend(values);
            self.elimination
                .solve(&self.factors, &mut self.solution, &mut self.room);
        }
        for (entry, &value) in r.iter_mut().zip(&self.solution) {
            *entry = Value::constant(value, 0);
        }
        Ok(())
    }

    fn jacobians(&self, _attempts: u64) -> u64 {
        self.jacobians
    }

    fn begin(
        &mut self,
        leaves: &JetRhsLeaves<Value>,
        infusion_rates: &[f64],
        rtol: f64,
        atol: &[f64],
    ) {
        // A watch is shown each evaluation, and the carrier the tape's walk is recorded over may
        // round a sine and cosine apart from the walk's (`TapeProgram::for_plan`).
        if crate::step_trace::is_watching() || self.plan.ode_tape_has_trigonometry() {
            return;
        }
        let (Some((programs, backend)), Some(tape)) =
            (&self.programs, self.plan.ode_tape_identity())
        else {
            return;
        };
        let (fixed, random, state_compartment) = leaves.parts();
        let numbers =
            |leaves: &[Value]| -> Vec<f64> { leaves.iter().map(DualNumber::value).collect() };
        let steps = {
            let mut steps = programs.steps.lock().expect("the step programs");
            let key = (tape, state_compartment.to_vec());
            steps.entry(key).or_default().clone()
        };
        let held = whole_step::Fixed {
            fixed: &numbers(fixed),
            random: &numbers(random),
            state_compartment,
            rates: infusion_rates,
            rtol,
            atol,
        };
        let entries = self.elimination.entries.len();
        self.whole = Some(WholeStep::new(
            self.plan,
            steps,
            backend.clone(),
            entries,
            &held,
        ));
    }

    fn whole_attempt(
        &mut self,
        y: &[Value],
        dt: f64,
    ) -> Option<(Vec<Value>, Vec<Vec<Value>>, f64)> {
        let mut whole = self.whole.take()?;
        let attempt = self.attempt_in(&mut whole, y, dt);
        self.whole = Some(whole);
        attempt
    }

    fn evaluations(&self) -> u64 {
        self.evaluations
    }
}

impl FixedOrder<'_> {
    /// [`StageMatrix::whole_attempt`] in `whole`. The Jacobian is kept where [`Self::factor`] looks
    /// for it, so an attempt handed back to the drive's own form differences nothing again.
    fn attempt_in(
        &mut self,
        whole: &mut WholeStep<'_>,
        y: &[Value],
        dt: f64,
    ) -> Option<(Vec<Value>, Vec<Vec<Value>>, f64)> {
        let numbers = |values: &[f64]| -> Vec<Value> {
            let values = values.iter();
            values.map(|&value| Value::constant(value, 0)).collect()
        };
        let state = || y.iter().map(DualNumber::value);
        if self.entries.is_empty() || !self.holds(y) {
            let (f0, jacobian) = whole.linearise(&self.elimination, state())?;
            self.jacobians += 1;
            self.evaluations += 1 + self.elimination.jacobian.groups.len() as u64;
            self.entries.clear();
            self.entries.extend_from_slice(jacobian);
            self.entries.push(0.0);
            self.f0 = numbers(f0);
            self.at.clear();
            self.at.extend(state());
        }
        let jacobian = &self.entries[..self.entries.len() - 1];
        let f0 = self.f0.iter().map(DualNumber::value);
        let (new, stages, norm) = whole.attempt(&self.elimination, state(), f0, jacobian, dt)?;
        self.evaluations += STAGES as u64 - 1;
        let stages = stages.chunks_exact(y.len()).map(numbers).collect();
        Some((numbers(new), stages, norm))
    }
}

#[cfg(test)]
#[path = "rodas4_static/tests.rs"]
mod tests;
