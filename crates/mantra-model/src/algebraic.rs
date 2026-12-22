//! Algebraic variables of a `generic_ode` component (issue #22, the index-1 DAE slice;
//! `docs/differential-dae.md`).
//!
//! A component may declare algebraic variables `z`, each with a constraint `0 = g(x, z, p)`, beside
//! its states `x' = f(x, z, p)`. The system is semi-explicit and of index one: compilation matches
//! every constraint to an algebraic variable it reads (a structurally nonsingular `g_z`) and refuses
//! a system with no such matching by name, as a higher-index or ill-posed system.
//!
//! The system is executed by elimination: wherever the right-hand side is evaluated, `z(x, p)` is
//! solved from the constraints first, so every integrator and every derivative order runs the
//! reduced ODE `x' = f(x, z(x, p), p)` unchanged. The root is found on values by Newton's method;
//! its derivatives are the implicit ones, by [`crate::equilibrium::CHORD_STEPS`] chord steps
//! `z <- z - J^-1 g(x, z, p)` on the caller's carrier from the root, `J` the value of `g_z` there,
//! as an equilibrated state start's are (`equilibrium.rs`).
//!
//! Each root is tracked from the last one found in the same solve, never from the declared guess:
//! Newton must contract from that predictor (every step at most half the one before, Deuflhard's
//! natural monotonicity test) and the root may not move more than twice the first step from it.
//! Where the inputs moved far, the path from the last inputs to the new ones is followed in
//! halved pieces. A point where no piece contracts (a fold, where the branch ends) is refused as a
//! non-finite rate, so the stepper rejects the step and shrinks it; only at the step floor is the
//! solve refused, with the reason named. The root is never taken from another branch silently.
//!
//! The first root of a solve, with nothing to track from, is its consistent start: damped Newton
//! from each variable's declared guess with the states held. A start with no root is refused by
//! name. A root whose constraint Jacobian has a pivot below the declared floor
//! ([`crate::GenericOdeTolerances::algebraic_pivot_floor`]) relative to its row of `[g_x g_z]` is
//! refused by name for the rest of the solve: there the implicit derivatives lose their digits
//! without any error.

use crate::equilibrium::CHORD_STEPS;
use crate::{
    execute_tape_ops_in_range, run_every_op, CompiledComponent, CompiledOdeComponent, DualNumber,
    ExecutableModelPlan, Expression, ForwardValue, SemanticId, TapeIdentity, TapeLeaves,
};
use mantra_types::{MantraError, Result, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

/// The default floor on a constraint Jacobian's relative pivot
/// ([`crate::GenericOdeTolerances::algebraic_pivot_floor`]). The DAE spike's gradient came back 90%
/// wrong, with no error, at a relative pivot near `1.25e-8`; at `1.25e-6` it was right to `2e-5`.
pub const DEFAULT_ALGEBRAIC_PIVOT_FLOOR: f64 = 1e-6;

/// One algebraic variable of a `generic_ode` component and its constraint `0 = constraint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlgebraicVariable {
    /// The variable's id: derivatives, constraints and outputs read it as a `state` leaf.
    pub id: SemanticId,
    /// The variable's unit (issue #71); left out, it is unverified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// `g` in `0 = g(x, z, p)`: an expression over the states, the algebraic variables and the
    /// parameters, never the event time.
    pub constraint: Expression,
    /// Where the consistent start's Newton begins for this variable (default `0`). A constraint
    /// with several roots starts on the branch whose basin holds the guess.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guess: Option<f64>,
}

/// The compiled algebraic variables of a `generic_ode` component.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledAlgebraic {
    pub ids: Vec<SemanticId>,
    pub constraints: Vec<Expression>,
    pub guesses: Vec<f64>,
    /// The variable each constraint was matched to (a structurally nonsingular `g_z`).
    pub matching: Vec<usize>,
    /// The tape output of the first constraint: constraint `i` is output `first_output + i`.
    pub(crate) first_output: usize,
}

impl CompiledAlgebraic {
    /// The algebraic variables' ids, in declaration order.
    pub fn ids(&self) -> &[SemanticId] {
        &self.ids
    }

    /// What `inspect-model` reports: each variable, its Newton guess and the constraint (by
    /// declaration index) the compiler's structural matching assigned it.
    pub fn summary(&self) -> serde_json::Value {
        let mut matched_to = vec![0; self.ids.len()];
        for (constraint, &variable) in self.matching.iter().enumerate() {
            matched_to[variable] = constraint;
        }
        serde_json::json!({
            "solved_by": "nested elimination: Newton on the constraints inside the right-hand side",
            "variables": self
                .ids
                .iter()
                .zip(&self.guesses)
                .zip(&matched_to)
                .map(|((id, guess), constraint)| serde_json::json!({
                    "id": id.0,
                    "guess": guess,
                    "matched_constraint": constraint,
                }))
                .collect::<Vec<_>>(),
        })
    }
}

/// The ids every state reference in a `generic_ode` component may name: its compartments and its
/// algebraic variables.
pub(crate) fn state_scope(
    compartments: &BTreeSet<SemanticId>,
    variables: &[AlgebraicVariable],
) -> BTreeSet<SemanticId> {
    compartments
        .iter()
        .cloned()
        .chain(variables.iter().map(|variable| variable.id.clone()))
        .collect()
}

/// The tape's outputs: the derivatives, then each constraint.
pub(crate) fn tape_rows(
    derivatives: &[Expression],
    variables: &[AlgebraicVariable],
) -> Vec<Expression> {
    derivatives
        .iter()
        .cloned()
        .chain(variables.iter().map(|variable| variable.constraint.clone()))
        .collect()
}

/// The states and algebraic variables `expression` reads, directly or through an individual
/// parameter.
fn state_reads(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
) -> BTreeSet<SemanticId> {
    let mut found = crate::expression_leaf_ids(expression, "state");
    let mut pending: Vec<SemanticId> = crate::expression_leaf_ids(expression, "individual")
        .into_iter()
        .collect();
    let mut seen = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        if let Some(definition) = definitions.get(&id) {
            found.extend(crate::expression_leaf_ids(definition, "state"));
            pending.extend(crate::expression_leaf_ids(definition, "individual"));
        }
    }
    found
}

/// Compiles a component's algebraic variables: ids unique and unclaimed, every constraint's
/// references resolved, and a matching of constraints to variables (Kuhn's augmenting paths) that
/// proves `g_z` structurally nonsingular. `None` for a component with none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_algebraic(
    component: &SemanticId,
    compartments: &BTreeSet<SemanticId>,
    variables: &[AlgebraicVariable],
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeSet<SemanticId>,
    first_output: usize,
) -> Result<Option<CompiledAlgebraic>> {
    if variables.is_empty() {
        return Ok(None);
    }
    let mut ids = BTreeSet::new();
    for variable in variables {
        let id = &variable.id;
        if compartments.contains(id)
            || definitions.contains_key(id)
            || fixed.contains_key(id)
            || random.contains(id)
        {
            return Err(MantraError::Validation(format!(
                "generic_ode {} algebraic variable {} names a compartment or a parameter",
                component.0, id.0
            )));
        }
        if !ids.insert(id.clone()) {
            return Err(MantraError::Validation(format!(
                "generic_ode {} declares algebraic variable {} twice",
                component.0, id.0
            )));
        }
        if let Some(guess) = variable.guess {
            if !guess.is_finite() {
                return Err(MantraError::Validation(format!(
                    "generic_ode {} algebraic variable {} has a non-finite guess",
                    component.0, id.0
                )));
            }
        }
    }
    let scope = state_scope(compartments, variables);
    let index: BTreeMap<&SemanticId, usize> = variables
        .iter()
        .enumerate()
        .map(|(i, variable)| (&variable.id, i))
        .collect();
    let time_scoped = crate::time_scoped_parameter_ids(definitions);
    let mut incidence = Vec::with_capacity(variables.len());
    for variable in variables {
        crate::visit_expression_references(
            &variable.constraint,
            definitions,
            fixed,
            random,
            Some(&scope),
            false,
        )?;
        // The time leaf carries no id, so it is found by its operation; a clock and an individual
        // parameter that reads either are reads of the event time too.
        if crate::expression_reads_time(&variable.constraint)
            || crate::expression_leaf_ids(&variable.constraint, "individual")
                .iter()
                .any(|id| time_scoped.contains(id))
        {
            return Err(MantraError::Unsupported(format!(
                "the constraint of algebraic variable {} reads the event time, which the DAE slice \
                 does not support (issue #22)",
                variable.id.0
            )));
        }
        incidence.push(
            state_reads(&variable.constraint, definitions)
                .iter()
                .filter_map(|id| index.get(id).copied())
                .collect::<Vec<_>>(),
        );
    }
    let matching = match structural_matching(&incidence) {
        Some(matching) => matching,
        None => {
            return Err(MantraError::Unsupported(format!(
                "the constraints of generic_ode {} are structurally singular in their algebraic \
                 variables: no matching assigns each constraint a distinct variable it reads, so \
                 the system is not of index one (a higher-index system, or a constraint that \
                 determines no algebraic variable); the DAE slice executes index-one systems alone \
                 (issue #22)",
                component.0
            )))
        }
    };
    Ok(Some(CompiledAlgebraic {
        ids: variables
            .iter()
            .map(|variable| variable.id.clone())
            .collect(),
        constraints: variables
            .iter()
            .map(|variable| variable.constraint.clone())
            .collect(),
        guesses: variables
            .iter()
            .map(|variable| variable.guess.unwrap_or(0.0))
            .collect(),
        matching,
        first_output,
    }))
}

/// Refuses by name, for a component with algebraic variables, every model feature whose execution
/// path the DAE slice has not validated: each would otherwise evaluate the dynamics outside a
/// subject's solve, nest one solve in another, or read the algebraic variables where nothing
/// solves them.
pub(crate) fn refuse_unsupported(
    model: &crate::ScientificModel,
    dosing: &crate::CompiledGenericOdeDosing,
) -> Result<()> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "a generic_ode component with algebraic variables does not support {what} in the \
             index-1 DAE slice (issue #22)"
        )))
    };
    if matches!(dosing, crate::CompiledGenericOdeDosing::Transit { .. }) {
        return refuse("transit dosing");
    }
    if !model.processed_values.is_empty() {
        return refuse("processed values, whose reference solves nest inside the subject's");
    }
    if !model.model_events.is_empty() || !model.model_event_registers.is_empty() {
        return refuse("model-triggered events");
    }
    if !model.hidden_markov_chains.is_empty() {
        return refuse("hidden Markov chains");
    }
    if !model.iov_lumped.is_empty()
        || model
            .random_effects
            .iter()
            .any(|block| block.level != crate::RandomEffectLevel::Subject)
    {
        return refuse(
            "random effects above or below the subject level (occasion, period, group or lumped)",
        );
    }
    if model.has_dose_inputs() || model.has_dose_input_levels() {
        return refuse(
            "dose input slots (a lag_spread, a model-sourced infusion duration or rate)",
        );
    }
    Ok(())
}

/// A perfect matching of constraints (rows) to variables (columns) by Kuhn's augmenting paths:
/// `matching[row]` is the row's variable. `None` where there is none.
fn structural_matching(incidence: &[Vec<usize>]) -> Option<Vec<usize>> {
    let n = incidence.len();
    let mut owner: Vec<Option<usize>> = vec![None; n];
    fn augment(
        row: usize,
        incidence: &[Vec<usize>],
        owner: &mut [Option<usize>],
        seen: &mut [bool],
    ) -> bool {
        for &column in &incidence[row] {
            if seen[column] {
                continue;
            }
            seen[column] = true;
            if owner[column].is_none_or(|other| augment(other, incidence, owner, seen)) {
                owner[column] = Some(row);
                return true;
            }
        }
        false
    }
    for row in 0..n {
        let mut seen = vec![false; n];
        if !augment(row, incidence, &mut owner, &mut seen) {
            return None;
        }
    }
    let mut matching = vec![0; n];
    for (column, row) in owner.iter().enumerate() {
        matching[(*row)?] = column;
    }
    Some(matching)
}

// --- Execution -----------------------------------------------------------------------------

/// Why a kernel program is not recorded from a tape with algebraic variables.
pub(crate) const RECORDING_REFUSED: &str =
    "a generic_ode component with algebraic variables solves them inside the walk, which a \
     recorded kernel program does not hold (issue #22)";

/// Why a tape with algebraic variables is not walked over slices or lanes.
pub(crate) fn slice_walk_refused() -> MantraError {
    MantraError::Unsupported(
        "a generic_ode component with algebraic variables is walked over id-keyed maps alone, \
         where its algebraic variables are solved; the slice and lane walks are refused (issue \
         #22)"
            .into(),
    )
}

/// Where a solve last found its algebraic root: the inputs and the root.
#[derive(Debug, Clone)]
struct Anchor {
    /// The tape whose root this is: another plan's anchor is never a predictor.
    tape: TapeIdentity,
    states: Vec<f64>,
    fixed: BTreeMap<SemanticId, f64>,
    random: BTreeMap<SemanticId, f64>,
    root: Vec<f64>,
}

#[derive(Debug, Default)]
struct Scope {
    /// Whether the solve under way is of a plan with algebraic variables.
    active: bool,
    /// The last root found, and whether the last solve for one succeeded.
    anchor: Option<Anchor>,
    latest_found: bool,
    /// Under a driver that reports the steps it accepts ([`track_acceptance`]): the root at the
    /// last accepted solution, every trial point's predictor. Otherwise the last root found is.
    tracks_acceptance: bool,
    accepted: Option<Anchor>,
    /// Whether the elimination failed at a point since the last accepted solution.
    failed_since_accept: bool,
    /// A refusal that holds for the rest of the solve (a pivot below the floor, a consistent
    /// start with no root).
    refused: Option<String>,
    /// Why the last elimination of the solve that failed did, for the message of a solve that
    /// fails after it.
    last_failure: Option<String>,
}

thread_local! {
    static SCOPE: RefCell<Scope> = RefCell::new(Scope::default());
    static PIVOT_FLOOR: Cell<f64> = const { Cell::new(DEFAULT_ALGEBRAIC_PIVOT_FLOOR) };
}

/// Starts a subject's solve of `plan` on this thread: the next root is a consistent start, and no
/// refusal of an earlier solve carries over. Called where every solve evaluates its initial state,
/// so a solve's roots never depend on what this thread solved before.
pub(crate) fn begin_solve(plan: &ExecutableModelPlan) {
    SCOPE.with(|scope| {
        *scope.borrow_mut() = Scope {
            active: plan.algebraic().is_some(),
            ..Scope::default()
        }
    });
}

/// Declares that the driver of the solve under way reports each solution it accepts
/// ([`accept`]): from here every trial point's root is tracked from the root at the last accepted
/// solution, never from a rejected trial's (which may lie past a fold the solution never reaches).
pub fn track_acceptance() {
    SCOPE.with(|scope| scope.borrow_mut().tracks_acceptance = true);
}

/// Records that the solution the right-hand side was last evaluated at was accepted: its root,
/// if the elimination found one there, is the predictor of every later trial point.
pub fn accept() {
    SCOPE.with(|scope| {
        let mut scope = scope.borrow_mut();
        if scope.latest_found {
            scope.accepted = scope.anchor.clone();
        }
        scope.failed_since_accept = false;
    });
}

/// Whether the elimination failed at a trial point since the last accepted solution, and did not
/// refuse the solve: a stepper failure that follows is the rejected step's, and the step is
/// retried shorter from the last accepted solution.
pub fn failed_since_accept() -> bool {
    SCOPE.with(|scope| {
        let scope = scope.borrow();
        scope.failed_since_accept && scope.refused.is_none()
    })
}

/// Sets the floor on a constraint Jacobian's relative pivot for this thread's solves (runtime
/// policy, [`crate::GenericOdeTolerances::algebraic_pivot_floor`]); the engine sets it from the
/// policy of every solve it starts.
pub fn set_pivot_floor(floor: f64) {
    PIVOT_FLOOR.with(|cell| cell.set(floor));
}

/// Whether the solve under way on this thread is of a plan with algebraic variables: its steppers
/// check every accepted solution against the right-hand side, so a step that crossed a point the
/// elimination refuses is rejected.
pub fn in_algebraic_solve() -> bool {
    SCOPE.with(|scope| scope.borrow().active)
}

/// Why the algebraic elimination of the solve under way refused, if it did, for the message of a
/// solve that failed.
pub fn failure_note() -> Option<String> {
    SCOPE.with(|scope| {
        let scope = scope.borrow();
        scope.refused.clone().or_else(|| {
            scope.last_failure.as_ref().map(|failure| {
                format!("the last trial point whose step the elimination rejected: {failure}")
            })
        })
    })
}

/// The scaled size of a step: each entry over the variable's magnitude at the predictor plus an
/// absolute floor (the integrator's default absolute tolerance).
const ABSOLUTE_SCALE: f64 = 1e-10;
/// Newton has converged when the scaled step is at most this.
const NEWTON_TOLERANCE: f64 = 1e-12;
/// Below this a step is at rounding, and a failure to contract is not a branch's.
const ROUNDING: f64 = 1e-11;
const NEWTON_STEPS: usize = 30;
const START_STEPS: usize = 100;
/// The finest piece of the path from the last inputs to the new ones.
const FINEST_PIECE: f64 = 1.0 / 1_048_576.0;
const MOST_PIECES: usize = 512;

/// An LU factorization with row pivoting of `g_z`, and its smallest pivot relative to the pivot
/// row's largest entry of `[g_x g_z]`.
struct Factor {
    n: usize,
    lu: Vec<f64>,
    rows: Vec<usize>,
    relative_pivot: f64,
}

impl Factor {
    fn new(gz: &[f64], row_scale: &[f64], n: usize) -> Option<Self> {
        let mut lu = gz.to_vec();
        let mut rows: Vec<usize> = (0..n).collect();
        let mut relative_pivot = f64::INFINITY;
        for k in 0..n {
            let pivot = (k..n)
                .max_by(|&a, &b| lu[a * n + k].abs().total_cmp(&lu[b * n + k].abs()))
                .unwrap_or(k);
            if lu[pivot * n + k] == 0.0 || !lu[pivot * n + k].is_finite() {
                return None;
            }
            if pivot != k {
                for j in 0..n {
                    lu.swap(k * n + j, pivot * n + j);
                }
                rows.swap(k, pivot);
            }
            let scale = row_scale[rows[k]];
            if scale > 0.0 {
                relative_pivot = relative_pivot.min(lu[k * n + k].abs() / scale);
            }
            for i in k + 1..n {
                let factor = lu[i * n + k] / lu[k * n + k];
                lu[i * n + k] = factor;
                for j in k + 1..n {
                    lu[i * n + j] -= factor * lu[k * n + j];
                }
            }
        }
        Some(Self {
            n,
            lu,
            rows,
            relative_pivot,
        })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y: Vec<f64> = self.rows.iter().map(|&row| b[row]).collect();
        for i in 0..n {
            for j in 0..i {
                y[i] -= self.lu[i * n + j] * y[j];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                y[i] -= self.lu[i * n + j] * y[j];
            }
            y[i] /= self.lu[i * n + i];
        }
        y
    }

    /// The inverse, row-major.
    fn inverse(&self) -> Vec<f64> {
        let n = self.n;
        let mut inverse = vec![0.0; n * n];
        for column in 0..n {
            let mut e = vec![0.0; n];
            e[column] = 1.0;
            let x = self.solve(&e);
            for row in 0..n {
                inverse[row * n + column] = x[row];
            }
        }
        inverse
    }
}

/// The constraints on values at one set of inputs: `g`, `g_z` and the row scales of `[g_x g_z]`.
struct Residual {
    g: Vec<f64>,
    gz: Vec<f64>,
    row_scale: Vec<f64>,
}

/// The constraints of one component at one set of inputs, on values.
struct ValueProblem<'a> {
    kernel: &'a CompiledOdeComponent,
    algebraic: &'a CompiledAlgebraic,
    fixed: BTreeMap<SemanticId, ForwardValue>,
    random: BTreeMap<SemanticId, ForwardValue>,
    state: BTreeMap<SemanticId, ForwardValue>,
    scratch: Vec<ForwardValue>,
}

impl<'a> ValueProblem<'a> {
    fn new(
        kernel: &'a CompiledOdeComponent,
        algebraic: &'a CompiledAlgebraic,
        states: &[f64],
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
    ) -> Self {
        let n = kernel.compartments.len();
        let width = n + algebraic.ids.len();
        let seeded = |value: f64, direction: usize| {
            let mut derivatives = vec![0.0; width];
            derivatives[direction] = value;
            derivatives
        };
        Self {
            kernel,
            algebraic,
            fixed: fixed
                .iter()
                .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, width)))
                .collect(),
            random: random
                .iter()
                .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, width)))
                .collect(),
            state: kernel
                .compartments
                .iter()
                .zip(states)
                .enumerate()
                .map(|(j, (id, value))| {
                    (
                        id.clone(),
                        ForwardValue {
                            value: *value,
                            derivatives: seeded(1.0, j),
                        },
                    )
                })
                .collect(),
            scratch: Vec::new(),
        }
    }

    fn residual(&mut self, z: &[f64]) -> Result<Residual> {
        let n = self.kernel.compartments.len();
        let m = self.algebraic.ids.len();
        let width = n + m;
        for (k, (id, value)) in self.algebraic.ids.iter().zip(z).enumerate() {
            let mut derivatives = vec![0.0; width];
            derivatives[n + k] = 1.0;
            self.state.insert(
                id.clone(),
                ForwardValue {
                    value: *value,
                    derivatives,
                },
            );
        }
        let tape = &self.kernel.tape;
        if self.scratch.len() != tape.ops.len() {
            self.scratch = vec![ForwardValue::constant(0.0, width); tape.ops.len()];
        }
        execute_tape_ops_in_range(
            &tape.ops,
            &tape.select_branch_starts,
            0..tape.ops.len(),
            None,
            width,
            TapeLeaves::Maps {
                fixed: &self.fixed,
                random: &self.random,
                state: &self.state,
            },
            &mut self.scratch,
            &mut run_every_op,
        )?;
        let mut g = Vec::with_capacity(m);
        let mut gz = Vec::with_capacity(m * m);
        let mut row_scale = Vec::with_capacity(m);
        for i in 0..m {
            let row = &self.scratch[tape.output_slot[self.algebraic.first_output + i]];
            g.push(row.value);
            let derivative = |j: usize| row.derivatives.get(j).copied().unwrap_or(0.0);
            gz.extend((0..m).map(|k| derivative(n + k)));
            row_scale.push((0..width).map(|j| derivative(j).abs()).fold(0.0, f64::max));
        }
        if g.iter().chain(&gz).any(|value| !value.is_finite()) {
            return Err(MantraError::Numerical(
                "a constraint or its Jacobian is not finite".into(),
            ));
        }
        Ok(Residual { g, gz, row_scale })
    }
}

fn scaled_norm(step: &[f64], weights: &[f64]) -> f64 {
    step.iter()
        .zip(weights)
        .map(|(s, w)| s.abs() / w)
        .fold(0.0, f64::max)
}

/// Newton from `predictor`, every step at most half the one before and the root within twice the
/// first step of it.
fn tracked_newton(problem: &mut ValueProblem<'_>, predictor: &[f64]) -> Result<Vec<f64>> {
    let weights: Vec<f64> = predictor
        .iter()
        .map(|value| value.abs() + ABSOLUTE_SCALE)
        .collect();
    let mut z = predictor.to_vec();
    let mut first = None;
    let mut previous: Option<f64> = None;
    for _ in 0..NEWTON_STEPS {
        let residual = problem.residual(&z)?;
        let m = z.len();
        let factor = Factor::new(&residual.gz, &residual.row_scale, m).ok_or_else(|| {
            MantraError::Numerical("the constraint Jacobian is singular on the way".into())
        })?;
        let step = factor.solve(&residual.g);
        let size = scaled_norm(&step, &weights);
        if let Some(before) = previous {
            if size > 0.5 * before && size > ROUNDING {
                return Err(MantraError::Numerical(format!(
                    "Newton from the last root does not contract (a step of {size:e} after one of \
                     {before:e}): the branch ends or turns here"
                )));
            }
        }
        first.get_or_insert(size);
        for (value, delta) in z.iter_mut().zip(&step) {
            *value -= delta;
        }
        if size <= NEWTON_TOLERANCE {
            let moved: Vec<f64> = z.iter().zip(predictor).map(|(a, b)| a - b).collect();
            let jump = scaled_norm(&moved, &weights);
            let bound = 2.0 * first.unwrap_or(size) + ROUNDING;
            if jump > bound {
                return Err(MantraError::Numerical(format!(
                    "the root moved {jump:e} from the last one, past the bound {bound:e} its \
                     first step allows"
                )));
            }
            return Ok(z);
        }
        previous = Some(size);
    }
    Err(MantraError::Numerical(
        "Newton from the last root did not converge".into(),
    ))
}

/// Damped Newton from the declared guesses, the states held: the consistent start.
fn consistent_start(problem: &mut ValueProblem<'_>, guess: &[f64]) -> Result<Vec<f64>> {
    // A step is measured against the iterate it moves, not the guess: from a guess of zero the
    // guess's weight is `ABSOLUTE_SCALE`, under which a root reached to rounding (a step of 1e-17
    // at a value of 0.9) still read as far from converged, and the search refused it because no
    // step could lower a residual already at rounding (SBML Test Suite cases 00534 and 00570).
    let weights_at =
        |z: &[f64]| -> Vec<f64> { z.iter().map(|value| value.abs() + ABSOLUTE_SCALE).collect() };
    let mut z = guess.to_vec();
    let mut residual = problem.residual(&z)?;
    // Each constraint's residual over its row's scale at the guess, held for the whole search so
    // the measure a step must lower does not move with it.
    let scales: Vec<f64> = residual
        .row_scale
        .iter()
        .map(|scale| if *scale > 0.0 { *scale } else { 1.0 })
        .collect();
    let size_of = |residual: &Residual| {
        residual
            .g
            .iter()
            .zip(&scales)
            .map(|(g, scale)| (g / scale).abs())
            .fold(0.0, f64::max)
    };
    for _ in 0..START_STEPS {
        let m = z.len();
        let factor = Factor::new(&residual.gz, &residual.row_scale, m).ok_or_else(|| {
            MantraError::Numerical("the constraint Jacobian is singular at an iterate".into())
        })?;
        let step = factor.solve(&residual.g);
        if scaled_norm(&step, &weights_at(&z)) <= NEWTON_TOLERANCE {
            for (value, delta) in z.iter_mut().zip(&step) {
                *value -= delta;
            }
            return Ok(z);
        }
        let before = size_of(&residual);
        let mut length = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let trial: Vec<f64> = z
                .iter()
                .zip(&step)
                .map(|(value, delta)| value - length * delta)
                .collect();
            if let Ok(next) = problem.residual(&trial) {
                if size_of(&next) < before {
                    accepted = Some((trial, next));
                    break;
                }
            }
            length *= 0.5;
        }
        let Some((trial, next)) = accepted else {
            return Err(MantraError::Numerical(format!(
                "no damped Newton step lowers the constraints' residual from {before:e}"
            )));
        };
        z = trial;
        residual = next;
    }
    Err(MantraError::Numerical(format!(
        "Newton reached its {START_STEPS} steps"
    )))
}

fn interpolate(
    from: &BTreeMap<SemanticId, f64>,
    to: &BTreeMap<SemanticId, f64>,
    s: f64,
) -> BTreeMap<SemanticId, f64> {
    to.iter()
        .map(|(id, value)| {
            let start = from.get(id).copied().unwrap_or(*value);
            (id.clone(), start + s * (value - start))
        })
        .collect()
}

/// The root at `inputs`, followed from `anchor` along the straight path between their inputs in
/// halved pieces where a whole piece does not contract.
fn follow(
    kernel: &CompiledOdeComponent,
    algebraic: &CompiledAlgebraic,
    anchor: &Anchor,
    states: &[f64],
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
) -> Result<Vec<f64>> {
    let mut z = anchor.root.clone();
    let mut reached = 0.0;
    let mut piece = 1.0_f64;
    let mut pieces = 0;
    let mut last_error = None;
    while reached < 1.0 {
        pieces += 1;
        if pieces > MOST_PIECES {
            break;
        }
        let target = (reached + piece).min(1.0);
        let at_states: Vec<f64> = anchor
            .states
            .iter()
            .zip(states)
            .map(|(a, b)| a + target * (b - a))
            .collect();
        let mut problem = ValueProblem::new(
            kernel,
            algebraic,
            if target == 1.0 { states } else { &at_states },
            &if target == 1.0 {
                fixed.clone()
            } else {
                interpolate(&anchor.fixed, fixed, target)
            },
            &if target == 1.0 {
                random.clone()
            } else {
                interpolate(&anchor.random, random, target)
            },
        );
        match tracked_newton(&mut problem, &z) {
            Ok(root) => {
                z = root;
                reached = target;
                piece = (2.0 * piece).min(1.0);
            }
            Err(error) => {
                last_error = Some(error);
                piece *= 0.5;
                if piece < FINEST_PIECE {
                    break;
                }
            }
        }
    }
    if reached < 1.0 {
        return Err(last_error.unwrap_or_else(|| {
            MantraError::Numerical("the path from the last root took too many pieces".into())
        }));
    }
    Ok(z)
}

impl ExecutableModelPlan {
    /// The compiled algebraic variables of the plan's `generic_ode` component, if it declares any.
    pub fn algebraic(&self) -> Option<&CompiledAlgebraic> {
        if let CompiledComponent::GenericOde(kernel) = &self.kernel {
            kernel.algebraic.as_deref()
        } else {
            None
        }
    }

    /// The algebraic variables at a state, on the caller's carrier: the root on values, tracked
    /// from the last one this solve found, and its implicit derivatives by chord steps. `scratch`
    /// is the tape's buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn algebraic_forward<T: DualNumber>(
        &self,
        kernel: &CompiledOdeComponent,
        algebraic: &CompiledAlgebraic,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &mut BTreeMap<SemanticId, T>,
        dimension: usize,
        scratch: &mut Vec<T>,
    ) -> Result<()> {
        // A trial point an integrator reached from a step already rejected is no new failure:
        // the reason kept for the solve's message stays the one that rejected the step.
        if state
            .values()
            .chain(fixed.values())
            .chain(random.values())
            .any(|value| !value.value().is_finite())
        {
            return Err(MantraError::Numerical(
                "the algebraic variables are not solved at a non-finite input".into(),
            ));
        }
        let root = match self.algebraic_root(kernel, algebraic, fixed, random, state) {
            Ok(root) => root,
            Err(error) => {
                SCOPE.with(|scope| {
                    let mut scope = scope.borrow_mut();
                    if scope.refused.is_none() {
                        scope.last_failure = Some(error.to_string());
                    }
                    scope.failed_since_accept = true;
                });
                return Err(error);
            }
        };
        let mut z: Vec<T> = root
            .value
            .iter()
            .map(|value| T::constant(*value, dimension))
            .collect();
        if dimension > 0 {
            let tape = &kernel.tape;
            let m = z.len();
            if scratch.len() != tape.ops.len() {
                *scratch = vec![T::constant(0.0, dimension); tape.ops.len()];
            }
            for _ in 0..CHORD_STEPS {
                for (id, value) in algebraic.ids.iter().zip(&z) {
                    state.insert(id.clone(), value.clone());
                }
                execute_tape_ops_in_range(
                    &tape.ops,
                    &tape.select_branch_starts,
                    0..tape.ops.len(),
                    None,
                    dimension,
                    TapeLeaves::Maps {
                        fixed,
                        random,
                        state,
                    },
                    scratch,
                    &mut run_every_op,
                )?;
                let g: Vec<T> = (0..m)
                    .map(|i| scratch[tape.output_slot[algebraic.first_output + i]].clone())
                    .collect();
                for (k, value) in z.iter_mut().enumerate() {
                    let mut correction = T::constant(0.0, dimension);
                    for (i, gi) in g.iter().enumerate() {
                        let coefficient = root.inverse[k * m + i];
                        if coefficient != 0.0 {
                            correction = correction.add(&gi.scale(coefficient));
                        }
                    }
                    *value = value.subtract(&correction);
                }
            }
        }
        for (id, value) in algebraic.ids.iter().zip(z) {
            state.insert(id.clone(), value);
        }
        Ok(())
    }

    /// The root on values at a state and the inverse of `g_z` there.
    fn algebraic_root<T: DualNumber>(
        &self,
        kernel: &CompiledOdeComponent,
        algebraic: &CompiledAlgebraic,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &BTreeMap<SemanticId, T>,
    ) -> Result<Root> {
        if let Some(refused) = SCOPE.with(|scope| scope.borrow().refused.clone()) {
            return Err(MantraError::Unsupported(refused));
        }
        let states: Vec<f64> = kernel
            .compartments
            .iter()
            .map(|id| state.get(id).map_or(f64::NAN, DualNumber::value))
            .collect();
        let fixed: BTreeMap<SemanticId, f64> = fixed
            .iter()
            .map(|(id, value)| (id.clone(), value.value()))
            .collect();
        let random: BTreeMap<SemanticId, f64> = random
            .iter()
            .map(|(id, value)| (id.clone(), value.value()))
            .collect();
        if states
            .iter()
            .chain(fixed.values())
            .chain(random.values())
            .any(|value| !value.is_finite())
        {
            return Err(MantraError::Numerical(
                "the algebraic variables are not solved at a non-finite input".into(),
            ));
        }
        let anchor = SCOPE.with(|scope| {
            let scope = scope.borrow();
            if !scope.active {
                return Err(MantraError::Unsupported(
                    "an algebraic variable is solved only inside a subject's solve, which starts \
                     at its initial state; this execution path does not start one (issue #22)"
                        .into(),
                ));
            }
            let predictor = if scope.tracks_acceptance && scope.accepted.is_some() {
                &scope.accepted
            } else {
                &scope.anchor
            };
            Ok(predictor
                .clone()
                .filter(|anchor| anchor.tape == kernel.tape.identity()))
        })?;
        SCOPE.with(|scope| scope.borrow_mut().latest_found = false);
        let root = match &anchor {
            Some(anchor) => follow(kernel, algebraic, anchor, &states, &fixed, &random)?,
            None => {
                let mut problem = ValueProblem::new(kernel, algebraic, &states, &fixed, &random);
                consistent_start(&mut problem, &algebraic.guesses).map_err(|error| {
                    let message = format!(
                        "the algebraic variables' consistent start was refused: Newton from the \
                         declared guesses, the states held, found no root of the constraints \
                         ({error})"
                    );
                    SCOPE.with(|scope| scope.borrow_mut().refused = Some(message.clone()));
                    MantraError::Unsupported(message)
                })?
            }
        };
        let mut problem = ValueProblem::new(kernel, algebraic, &states, &fixed, &random);
        let residual = problem.residual(&root)?;
        let m = root.len();
        let factor = Factor::new(&residual.gz, &residual.row_scale, m);
        let floor = PIVOT_FLOOR.with(Cell::get);
        let refusal = match &factor {
            None => Some(
                "the constraint Jacobian g_z is singular at the root: the algebraic variables are \
                 not determined there"
                    .to_string(),
            ),
            Some(factor) if factor.relative_pivot < floor => Some(format!(
                "the constraint Jacobian g_z has a pivot of {:e} relative to its row of [g_x g_z], \
                 below the declared floor {floor:e} (`--algebraic-pivot-floor`): the algebraic \
                 variables' derivatives would lose their digits there",
                factor.relative_pivot
            )),
            Some(_) => None,
        };
        if let Some(message) = refusal {
            // At the consistent start no step can avoid it, and the solve is refused; at a trial
            // point it rejects the step, and refuses the solve only once the step cannot shrink.
            if anchor.is_none() {
                SCOPE.with(|scope| scope.borrow_mut().refused = Some(message.clone()));
                return Err(MantraError::Unsupported(message));
            }
            return Err(MantraError::Numerical(message));
        }
        let inverse = factor.map(|factor| factor.inverse()).unwrap_or_default();
        SCOPE.with(|scope| {
            let mut scope = scope.borrow_mut();
            scope.anchor = Some(Anchor {
                tape: kernel.tape.identity(),
                states,
                fixed,
                random,
                root: root.clone(),
            });
            scope.latest_found = true;
        });
        Ok(Root {
            value: root,
            inverse,
        })
    }
}

struct Root {
    value: Vec<f64>,
    inverse: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_finds_a_permutation_and_refuses_a_singular_pattern() {
        assert_eq!(
            structural_matching(&[vec![1], vec![0, 1]]),
            Some(vec![1, 0])
        );
        assert_eq!(structural_matching(&[vec![0], vec![0]]), None);
        assert_eq!(structural_matching(&[vec![]]), None);
    }

    #[test]
    fn factor_reports_the_pivot_relative_to_its_row() {
        // g = 1e-8 z - 0.8 x: g_z = 1e-8 against a row whose largest entry is 0.8.
        let factor = Factor::new(&[1e-8], &[0.8], 1).unwrap();
        assert!((factor.relative_pivot - 1.25e-8).abs() < 1e-20);
        let factor = Factor::new(&[0.0, 2.0, 4.0, 1.0], &[2.0, 4.0], 2).unwrap();
        assert_eq!(factor.solve(&[2.0, 5.0]), vec![1.0, 1.0]);
        assert!(Factor::new(&[1.0, 2.0, 2.0, 4.0], &[2.0, 4.0], 2).is_none());
    }
}
