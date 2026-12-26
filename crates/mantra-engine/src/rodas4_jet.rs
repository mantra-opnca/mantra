//! Jet-valued Rodas4 (issue #145): the *same* six-stage Rosenbrock method
//! [`crate::rodas4`] implements against diffsol's `f64`-only operator/linear-solver traits over a
//! *widened* scalar sensitivity state, reimplemented here directly against
//! [`mantra_model::DualNumber`]'s named-method arithmetic over a state vector held at
//! **physical ODE-state width** — each vector entry is itself a jet (`SecondOrderDual`/
//! `HigherOrderDual`) carrying its own value/derivative-tensor structure, rather than the
//! physical state being augmented with one extra scalar slot per differentiated coordinate.
//!
//! # Why this cannot reuse [`crate::rodas4`]'s generic functions with `T = HigherOrderDual`
//!
//! `rodas4.rs`'s stepper is generic over `Rhs: NonLinearOpJacobian<T = f64>` and
//! `LS: LaLinearSolver<Rhs::M>` — both bounds, and `diffsol_la::LinearSolver` itself, are
//! pinned to `T = f64` throughout the `diffsol`/`diffsol_la` crates. `DualNumber` types
//! (`ForwardValue`/`SecondOrderDual`/`HigherOrderDual`) implement no `std::ops`/`num_traits`
//! arithmetic and so are not drop-in compatible with those traits at all — this module is a
//! structurally separate, bespoke stepper built only on `DualNumber`'s own named-method
//! arithmetic (`add`/`subtract`/`multiply`/`divide`/`scale`), never on diffsol's operator
//! machinery, exactly the reason `rodas4.rs` itself already gives (its own header, `rodas4.rs`
//! lines 1-56) for avoiding `diffsol::OdeSolverMethod`.
//!
//! # The payoff: no pack/unpack
//!
//! `ode.rs`'s existing second-/higher-order `Rodas4` call sites build a `HigherOrderDual`
//! state map, call [`mantra_model::ExecutableModelPlan::ode_tape_forward`] on it (already
//! generic over `T: DualNumber`), then *flatten* the resulting jet into a fixed-`f64` chunk
//! purely so the widened system can be handed to diffsol's `f64`-only `OdeBuilder`. Since this
//! module never goes through diffsol at all, it skips that round-trip entirely: the state
//! vector this module integrates is `Vec<T>` — one jet per physical compartment — and the RHS
//! closure ([`evaluate_jet_rhs`]) calls `ode_tape_forward`/`ode_tape_compartment` directly on
//! that physical-width state, no chunk-packing `SymmetricIndex` involved. The Jacobian this
//! module needs is therefore only `n_phys x n_phys` (its *entries* are jets, carrying every
//! differentiated coordinate's derivative automatically via `DualNumber`'s own chain rule), not
//! the `augmented_len x augmented_len` dense Jacobian `rodas4.rs`'s `build_fd_jacobian` must
//! forward-difference at second/higher order — the documented 97x-vs-`bdf` blowup issue #137
//! measured on a wide-augmented-carrier fixture, and the entire hypothesis this module tests.
//!
//! # Accept/reject and pivoting: primal-only
//!
//! Exactly like `rodas4.rs`'s own "error norm over physical components only" convention
//! (`rodas4_stages`'s doc comment), every scalar decision here — step accept/reject, minimum-
//! step underflow, LU pivot selection — reads only [`mantra_model::DualNumber::value`], never a
//! derivative component, so every derivative channel rides the *same* discrete step sequence.
//! Unlike `rodas4.rs`, there is no `physical_stride`/`physical_count` distinction to make here
//! at all: every component of this module's state vector *is* a physical compartment (no
//! augmentation), so the error norm is always the plain RMS over all `n` entries.
//!
//! # Scope
//!
//! Wired in at every order as a production-supported (not default)
//! `GenericOdeSolverMethod::Rodas4Jet` opt-in; the directional (matrix-free) solves refuse it by
//! name. The value-only solve ([`drive_values`], issue #425) is this same stepper on a jet of no
//! derivative, [`FirstOrderFixed<0>`]. There is indeed nothing to propagate at that order, which
//! is why it was refused until then, but `rodas4` is not the same solve: it takes its Jacobian
//! from analytic products and its factorization from diffsol, so its bits, its work and its
//! failures are its own. The value-only solve here takes the first-order solve's steps and gives
//! its values to the bit, and is one fixed algorithm in plain numbers.
//!
//! Two validated linear-algebra formulations exist: this module's own [`JetLu`] (formulation 1,
//! generic dense jet LU, primal-pivoted — used for every carrier), and
//! `rodas4_jet_primal`'s `PrimalJetLu2` (formulation 2, primal-factorization reuse,
//! `SecondOrderDual`-only). [`StageLinearSolve`] dispatches between them automatically per
//! stage-matrix solve, invisible to callers — see its own doc comment for the measured
//! crossover the dispatch threshold is set from. Full decision-gate evidence across both phases:
//! `validation/rodas4_jet_comparison/README.md`.
use crate::rodas4_jet_sparse::{JacobianPattern, SparseJetLu, SparseRow};
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_model::{
    DualNumber, ExecutableModelPlan, FirstOrderFixed, FlatCarrier, ForwardValue, HigherOrderDual,
    SecondOrderDual,
};
use mantra_types::{MantraError, OdeSolverFailureKind, Result, SemanticId};

use crate::rodas4::{FD_RELATIVE_STEP, FD_STEP_FLOOR, MIN_RELATIVE_STEP, RODAS4, STAGES};
use crate::telemetry;

/// Guards against a literally-zero (or denormal-underflow) pivot. `rodas4.rs`'s dense f64
/// stepper defers singular-matrix detection to `diffsol_la::LinearSolverError`; this bespoke
/// jet-valued LU has no such library to defer to, so [`JetLu::factor`] checks the pivot
/// candidate's own primal magnitude directly.
pub(crate) const JET_PIVOT_FLOOR: f64 = 1e-300;

/// A right-hand-side tape run as its recorded program (issue #425) at the leaves of a drive:
/// where it answers, each compartment's derivative is written into `scratch` at the slot the walk
/// writes it, with the walk's bits; `false` where the walk must run.
pub(crate) trait RhsProgram<T> {
    /// `held` says the fixed and random leaves are the ones of the last call: none varies in time.
    fn run(
        &mut self,
        plan: &ExecutableModelPlan,
        fixed: &[T],
        random: &[T],
        state: &[T],
        scratch: &mut Vec<T>,
        held: bool,
    ) -> bool;

    /// [`Self::run`] at a state given as entries (issue #437): `state` holds every state leaf's
    /// entries, in the tape's state-leaf order, each leaf of the carrier `shape` names. What the
    /// program wrote, each compartment's derivative entries in compartment order, or why the
    /// caller must walk the tape. `fixed` and `random` are the last call's, but for the fixed
    /// leaves `varying` names by position, each a constant of the value given.
    fn run_entries(
        &mut self,
        plan: &ExecutableModelPlan,
        fixed: &[T],
        random: &[T],
        state: &[f64],
        shape: &<T as crate::explicit_flat::FlatJet>::Shape,
        varying: &[(usize, f64)],
    ) -> EntriesRun<'_>
    where
        T: crate::explicit_flat::FlatJet;

    /// Whether [`Self::run_entries`] takes fixed leaves that vary in time.
    fn takes_varying_leaves(&self) -> bool;
}

/// What [`RhsProgram::run_entries`] gives (issue #437).
pub(crate) enum EntriesRun<'a> {
    /// No program answered: the caller walks the tape.
    Walk,
    /// A program answered, writing compartments' derivatives of another shape than the state's
    /// (a carrier the flat drive does not hold): the caller drives the carriers instead.
    OtherShape,
    /// Each compartment's derivative entries, one after another in compartment order.
    Entries(&'a [f64]),
}

/// A right-hand-side tape's recorded program over a fixed-width carrier `T`
/// (`kernel_program::tape_program`), with how a carrier crosses into its inputs and out of its
/// outputs.
pub(crate) struct LeafProgram<T> {
    pub(crate) program: crate::kernel_program::tape_program::TapeProgram,
    /// Appends a leaf's entries to the program's inputs (`FlatCarrier::push_entries`).
    pub(crate) push: fn(&T, &mut Vec<f64>),
    /// The carrier an output's entries are (`FlatCarrier::from_entries`).
    pub(crate) from: fn(&[f64]) -> T,
    /// How many inputs the fixed and random leaves fill, once they are pushed.
    pub(crate) head: Option<usize>,
}

impl<T: DualNumber> RhsProgram<T> for LeafProgram<T> {
    fn run(
        &mut self,
        plan: &ExecutableModelPlan,
        fixed: &[T],
        random: &[T],
        state: &[T],
        scratch: &mut Vec<T>,
        held: bool,
    ) -> bool {
        let Self {
            program,
            push,
            from,
            head,
        } = self;
        match *head {
            Some(head) if held => program.inputs.truncate(head),
            _ => {
                program.inputs.clear();
                for leaf in fixed.iter().chain(random) {
                    push(leaf, &mut program.inputs);
                }
                *head = Some(program.inputs.len());
            }
        }
        for leaf in state {
            push(leaf, &mut program.inputs);
        }
        if !program.run(plan) {
            return false;
        }
        if scratch.len() != program.slots {
            *scratch = vec![T::constant(0.0, program.width()); program.slots];
        }
        let entries = program.outputs.len() / program.output_slots.len().max(1);
        for (&slot, output) in program
            .output_slots
            .iter()
            .zip(program.outputs.chunks_exact(entries))
        {
            scratch[slot] = from(output);
        }
        true
    }

    fn run_entries(
        &mut self,
        plan: &ExecutableModelPlan,
        fixed: &[T],
        random: &[T],
        state: &[f64],
        _shape: &<T as crate::explicit_flat::FlatJet>::Shape,
        varying: &[(usize, f64)],
    ) -> EntriesRun<'_>
    where
        T: crate::explicit_flat::FlatJet,
    {
        let Self {
            program,
            push,
            head,
            ..
        } = self;
        match *head {
            Some(head) => program.inputs.truncate(head),
            _ => {
                program.inputs.clear();
                for leaf in fixed.iter().chain(random) {
                    push(leaf, &mut program.inputs);
                }
                *head = Some(program.inputs.len());
            }
        }
        if !varying.is_empty() {
            // Every leaf is as many entries as every other on a fixed-width carrier.
            let entries = program.inputs.len() / (fixed.len() + random.len());
            for &(slot, value) in varying {
                let leaf = &mut program.inputs[slot * entries..(slot + 1) * entries];
                leaf.fill(0.0);
                leaf[0] = value;
            }
        }
        program.inputs.extend_from_slice(state);
        if !program.run(plan) {
            return EntriesRun::Walk;
        }
        EntriesRun::Entries(&program.outputs)
    }

    fn takes_varying_leaves(&self) -> bool {
        true
    }
}

/// A right-hand-side tape's compiled program over the third- or fourth-order carrier
/// (`kernel_program::higher_order_tapes`), keyed by the shapes of the leaves it was made at.
pub(crate) struct HigherOrderProgram {
    tape: crate::kernel_program::higher_order_tapes::HigherOrderTape,
    state_ids: Vec<SemanticId>,
    state: BTreeMap<SemanticId, mantra_model::HigherOrderDual>,
    output_slots: Vec<usize>,
    slots: usize,
}

impl HigherOrderProgram {
    /// `None` where no back end is installed or the tape takes none
    /// (`HigherOrderTape::for_plan`), and for leaves that vary in time, which the program holds
    /// at the values it was made with.
    pub(crate) fn for_plan(
        plan: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, mantra_model::HigherOrderDual>,
        random: &BTreeMap<SemanticId, mantra_model::HigherOrderDual>,
        continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    ) -> Option<Self> {
        if !continuous.is_empty() {
            crate::kernel_program::higher_order_tapes::decline("a leaf varies within the solve");
            return None;
        }
        let tape = crate::kernel_program::higher_order_tapes::HigherOrderTape::for_plan(
            plan, fixed, random,
        )?;
        let (_, _, state_ids) = plan.ode_tape_leaf_ids()?;
        Some(Self {
            tape,
            state_ids: state_ids.to_vec(),
            state: BTreeMap::new(),
            output_slots: plan.ode_tape_output_slots()?.to_vec(),
            slots: plan.ode_tape_identity()?.slots(),
        })
    }
}

impl RhsProgram<mantra_model::HigherOrderDual> for HigherOrderProgram {
    fn run(
        &mut self,
        plan: &ExecutableModelPlan,
        _fixed: &[mantra_model::HigherOrderDual],
        _random: &[mantra_model::HigherOrderDual],
        state: &[mantra_model::HigherOrderDual],
        scratch: &mut Vec<mantra_model::HigherOrderDual>,
        _held: bool,
    ) -> bool {
        for (id, leaf) in self.state_ids.iter().zip(state) {
            match self.state.get_mut(id) {
                Some(held) => held.clone_from(leaf),
                None => {
                    self.state.insert(id.clone(), leaf.clone());
                }
            }
        }
        let Some(derivatives) = self.tape.run(plan, &self.state) else {
            return false;
        };
        if scratch.len() != self.slots {
            let dimension = derivatives.first().map_or(0, DualNumber::dimension);
            *scratch = vec![mantra_model::HigherOrderDual::constant(0.0, dimension); self.slots];
        }
        for (&slot, derivative) in self.output_slots.iter().zip(derivatives) {
            scratch[slot].clone_from(derivative);
        }
        true
    }

    fn run_entries(
        &mut self,
        plan: &ExecutableModelPlan,
        _fixed: &[mantra_model::HigherOrderDual],
        _random: &[mantra_model::HigherOrderDual],
        state: &[f64],
        shape: &mantra_model::HigherOrderShape,
        _varying: &[(usize, f64)],
    ) -> EntriesRun<'_> {
        match self.tape.run_entries(plan, state, *shape) {
            None => EntriesRun::Walk,
            Some((_, returns)) if returns.iter().any(|(returned, _)| returned != shape) => {
                EntriesRun::OtherShape
            }
            Some((entries, _)) => EntriesRun::Entries(entries),
        }
    }

    /// It holds every leaf at the value it was made with ([`Self::for_plan`]).
    fn takes_varying_leaves(&self) -> bool {
        false
    }
}

/// Looks ids up in an id-keyed map, in one pass over the map where they come in its order (issue
/// #462). A segment gathers every leaf of its tape again, and one search per leaf, each comparing
/// long names that share a prefix, was a fifth of a network model's sampling time;
/// [`ExecutableModelPlan::ode_tape_leaf_order`] gives the order. Any order of ids gives what
/// `BTreeMap::get` gives.
pub(crate) struct LeafCursor<'a, T> {
    map: &'a BTreeMap<SemanticId, T>,
    next: std::iter::Peekable<std::collections::btree_map::Range<'a, SemanticId, T>>,
}

impl<'a, T> LeafCursor<'a, T> {
    pub(crate) fn new(map: &'a BTreeMap<SemanticId, T>) -> Self {
        Self {
            map,
            next: map.range::<SemanticId, _>(..).peekable(),
        }
    }

    pub(crate) fn get(&mut self, id: &SemanticId) -> Option<&'a T> {
        /// Entries no leaf reads that are stepped over before the map is searched.
        const STEPS: usize = 4;
        for _ in 0..STEPS {
            let Some((key, value)) = self.next.peek() else {
                return self.map.get(id);
            };
            match (*key).cmp(id) {
                std::cmp::Ordering::Equal => return Some(value),
                std::cmp::Ordering::Less => self.next.next(),
                // Past it: absent, or an id out of order.
                std::cmp::Ordering::Greater => return self.map.get(id),
            };
        }
        self.next = self.map.range(id..).peekable();
        self.next
            .peek()
            .and_then(|(key, value)| (*key == id).then_some(*value))
    }

    /// The lookup as a function of the id, each value read by `read`.
    pub(crate) fn reading<U>(
        mut self,
        read: impl Fn(&T) -> U + 'a,
    ) -> impl FnMut(&SemanticId) -> Option<U> + 'a {
        move |id| self.get(id).map(&read)
    }
}

/// The leaves of a model's right-hand side tape for one drive of the jet stepper, resolved once:
/// the fixed and random leaves as slices in the tape's own order
/// ([`ExecutableModelPlan::ode_tape_leaf_ids`]) and where each state leaf sits among the
/// compartments. A stage of the stepper evaluates the right-hand side once and once more per
/// compartment for its Jacobian, and each of those used to build an id-keyed map of the state and
/// compare leaf names on the way through the tape (issue #17, stage 5).
///
/// `None` from [`Self::resolve`] when the tape reads a leaf the maps do not hold; the stepper then
/// walks the maps, as it always has, and reports the leaf per call.
pub(crate) struct JetRhsLeaves<T> {
    /// The tape's recorded program on a fixed-width carrier (issue #425), where one is in force:
    /// tried before every walk, and the walk runs wherever it does not answer.
    program: Option<std::cell::RefCell<Box<dyn RhsProgram<T>>>>,
    fixed: Vec<T>,
    /// The `fixed` slots of inputs that vary continuously in time (the event time and smooth
    /// covariates, issue #303), rewritten at each evaluation's absolute time.
    continuous: Vec<(usize, crate::covariates::SeriesInterpolator)>,
    random: Vec<T>,
    /// The compartment each state leaf is the value of; empty when the state leaves are the
    /// compartments in order, and the stepper's own state is handed to the tape as it is.
    state_compartment: Vec<usize>,
    /// What this drive decided about the tape's network calls (issue #103): on a theta-linear
    /// third-order jet each is evaluated in one step, decided once from the weights.
    fusion: std::cell::RefCell<mantra_model::NetworkFusion>,
}

impl<T: DualNumber> JetRhsLeaves<T> {
    pub(crate) fn resolve(
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    ) -> Option<Self> {
        let dimension = fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension);
        Self::resolve_from(
            plan,
            compartments,
            LeafCursor::new(fixed).reading(T::clone),
            LeafCursor::new(random).reading(T::clone),
            continuous,
            dimension,
        )
    }

    /// [`Self::resolve`] from the values themselves, for a caller that would build the maps for
    /// these leaves alone (issue #448).
    pub(crate) fn resolve_from(
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        mut fixed: impl FnMut(&SemanticId) -> Option<T>,
        mut random: impl FnMut(&SemanticId) -> Option<T>,
        continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
        dimension: usize,
    ) -> Option<Self> {
        let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
        let continuous = fixed_ids
            .iter()
            .enumerate()
            .filter_map(|(slot, id)| {
                continuous
                    .get(id)
                    .map(|interpolator| (slot, interpolator.clone()))
            })
            .collect();
        let (fixed_order, random_order) = plan.ode_tape_leaf_order()?;
        let slice = |value: &mut dyn FnMut(&SemanticId) -> Option<T>,
                     ids: &[SemanticId],
                     order: &[usize]| {
            let mut slots: Vec<Option<T>> = ids.iter().map(|_| None).collect();
            for &slot in order {
                let id = &ids[slot];
                slots[slot] = value(id).or_else(|| {
                    // An unset dose-input slot is no input (issue #197).
                    mantra_model::is_dose_input_slot(id).then(|| T::constant(0.0, dimension))
                });
            }
            slots.into_iter().collect::<Option<Vec<T>>>()
        };
        let state_compartment = state_ids
            .iter()
            .map(|id| {
                compartments
                    .iter()
                    .position(|compartment| compartment == id)
            })
            .collect::<Option<Vec<usize>>>()?;
        let in_order = state_compartment.len() == compartments.len()
            && state_compartment.iter().copied().eq(0..compartments.len());
        Some(Self {
            program: None,
            fixed: slice(&mut fixed, fixed_ids, fixed_order)?,
            continuous,
            random: slice(&mut random, random_ids, random_order)?,
            fusion: std::cell::RefCell::new(mantra_model::NetworkFusion::new()),
            state_compartment: if in_order {
                Vec::new()
            } else {
                state_compartment
            },
        })
    }

    /// The fixed and the random leaves, and the compartment of each state leaf (empty where they
    /// are the compartments in order).
    pub(crate) fn parts(&self) -> (&[T], &[T], &[usize]) {
        (&self.fixed, &self.random, &self.state_compartment)
    }

    /// These leaves with the tape's recorded program tried before each walk.
    pub(crate) fn with_program(mut self, program: Option<Box<dyn RhsProgram<T>>>) -> Self {
        self.program = program.map(std::cell::RefCell::new);
        self
    }

    /// The recorded program these leaves held.
    pub(crate) fn into_program(self) -> Option<Box<dyn RhsProgram<T>>> {
        self.program.map(std::cell::RefCell::into_inner)
    }

    /// The tape at these leaves and the state `state` (in the tape's leaf order) by its recorded
    /// program, written where the walk writes it; `false` where the walk must run.
    fn run_in_program(
        &self,
        plan: &ExecutableModelPlan,
        fixed: &[T],
        state: &[T],
        scratch: &mut Vec<T>,
    ) -> bool {
        self.program.as_ref().is_some_and(|program| {
            program.borrow_mut().run(
                plan,
                fixed,
                &self.random,
                state,
                scratch,
                self.continuous.is_empty(),
            )
        })
    }

    /// Walks the tape at state `y`; the bits of [`ExecutableModelPlan::ode_tape_forward`] on the
    /// maps these leaves were resolved from, whether its recorded program or the walk ran.
    fn forward(&self, plan: &ExecutableModelPlan, y: &[T], t: f64, scratch: &mut Vec<T>) -> bool {
        self.forward_from(plan, y, t, scratch, true)
    }

    /// [`Self::forward`], trying the recorded program first only where `try_program`.
    fn forward_from(
        &self,
        plan: &ExecutableModelPlan,
        y: &[T],
        t: f64,
        scratch: &mut Vec<T>,
        try_program: bool,
    ) -> bool {
        let timed;
        let fixed = if self.continuous.is_empty() {
            &self.fixed
        } else {
            let mut values = self.fixed.clone();
            let dimension = values.first().map_or(0, DualNumber::dimension);
            for (slot, interpolator) in &self.continuous {
                values[*slot] = T::constant(interpolator.value_at(t), dimension);
            }
            timed = values;
            &timed
        };
        if try_program && self.program.is_some() {
            let in_program = if self.state_compartment.is_empty() {
                self.run_in_program(plan, fixed, y, scratch)
            } else {
                let state: Vec<T> = self
                    .state_compartment
                    .iter()
                    .map(|&compartment| y[compartment].clone())
                    .collect();
                self.run_in_program(plan, fixed, &state, scratch)
            };
            if in_program {
                if y.iter().all(DualNumber::is_finite) {
                    crate::step_trace::record_tape_evaluation(
                        y.iter().map(DualNumber::value),
                        false,
                    );
                }
                return true;
            }
        }
        let mut fusion = self.fusion.borrow_mut();
        let ok = if self.state_compartment.is_empty() {
            plan.ode_tape_forward_indexed_fused(fixed, &self.random, y, scratch, &mut fusion)
                .is_ok()
        } else {
            let state: Vec<T> = self
                .state_compartment
                .iter()
                .map(|&compartment| y[compartment].clone())
                .collect();
            plan.ode_tape_forward_indexed_fused(fixed, &self.random, &state, scratch, &mut fusion)
                .is_ok()
        };
        if y.iter().all(DualNumber::is_finite) {
            crate::step_trace::record_tape_evaluation(y.iter().map(DualNumber::value), !ok);
        }
        ok
    }
}

/// The number of coordinates a drive's constants carry (a failed evaluation's NaN, an infusion's
/// rate): the state's, which every stage is summed into, and the leaves' only for a state with no
/// compartment. A tape that reads no fixed or random leaf (a hidden Markov chain's states, #437)
/// has none to read it from.
pub(crate) fn jet_dimension<T: DualNumber>(
    y0: &[T],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
) -> usize {
    y0.iter()
        .chain(fixed.values())
        .chain(random.values())
        .next()
        .map_or(0, DualNumber::dimension)
}

/// What [`JetRhsLeaves::forward_entries`] did (issue #437).
pub(crate) enum EntriesForward {
    /// The recorded program wrote every compartment's derivative entries.
    Written,
    /// No program answered: the caller walks the tape on carriers.
    Walk,
    /// The program's derivatives are of another shape than the state's.
    OtherShape,
}

impl<T: crate::explicit_flat::FlatJet> JetRhsLeaves<T> {
    /// Whether the drive over entries (`crate::explicit_flat`) can take its right-hand side from
    /// these leaves: a recorded program is in force, and takes the leaves that vary in time.
    pub(crate) fn takes_entries(&self) -> bool {
        self.program.as_ref().is_some_and(|program| {
            self.continuous.is_empty() || program.borrow().takes_varying_leaves()
        })
    }

    /// The tape at time `t` and the state whose compartments' entries are `y` (compartment order, `entries`
    /// per compartment, every one of carrier shape `shape`) by its recorded program, each
    /// compartment's derivative entries written into `out` in compartment order: the entries of
    /// what [`Self::forward`] writes where its program answers. `permuted` is a buffer for the
    /// state in the tape's leaf order where it is not the compartments'.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_entries(
        &self,
        plan: &ExecutableModelPlan,
        y: &[f64],
        t: f64,
        entries: usize,
        shape: &T::Shape,
        permuted: &mut Vec<f64>,
        out: &mut [f64],
    ) -> EntriesForward {
        let Some(program) = self.program.as_ref() else {
            return EntriesForward::Walk;
        };
        let state = if self.state_compartment.is_empty() {
            y
        } else {
            permuted.clear();
            for &compartment in &self.state_compartment {
                permuted.extend_from_slice(&y[compartment * entries..(compartment + 1) * entries]);
            }
            permuted.as_slice()
        };
        let mut program = program.borrow_mut();
        let mut varying = [(0, 0.0); 4];
        let many: Vec<(usize, f64)>;
        let at = |(slot, input): &(usize, crate::covariates::SeriesInterpolator)| {
            (*slot, input.value_at(t))
        };
        let varying = if self.continuous.len() <= varying.len() {
            for (held, leaf) in varying.iter_mut().zip(&self.continuous) {
                *held = at(leaf);
            }
            &varying[..self.continuous.len()]
        } else {
            many = self.continuous.iter().map(at).collect();
            &many
        };
        match program.run_entries(plan, &self.fixed, &self.random, state, shape, varying) {
            EntriesRun::Walk => EntriesForward::Walk,
            EntriesRun::OtherShape => EntriesForward::OtherShape,
            EntriesRun::Entries(written) => {
                if written.len() != out.len() {
                    return EntriesForward::OtherShape;
                }
                out.copy_from_slice(written);
                EntriesForward::Written
            }
        }
    }

    /// [`evaluate_jet_rhs_into`] with the tape walked, never its program (which the caller has
    /// asked already).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn walk_into(
        &self,
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        scratch: &mut Vec<T>,
        infusion_rates: &[f64],
        dimension: usize,
        y: &[T],
        t: f64,
        out: &mut Vec<T>,
    ) {
        let ok = self.forward_from(plan, y, t, scratch, false);
        write_rhs_outputs(
            plan,
            compartments,
            ok,
            scratch,
            infusion_rates,
            dimension,
            out,
        );
    }
}

/// Evaluates the model's own compiled right-hand-side tape (`ode_tape_forward`) directly on a
/// physical-width jet-valued state — no `SymmetricIndex` chunk pack/unpack, unlike `ode.rs`'s
/// widened-system RHS closures (e.g. `ode.rs`'s `solve_ode_segment_higher_order::rhs`, which
/// this function's body mirrors minus the pack/unpack round-trip). `scratch` is reused across
/// calls (resized by `ode_tape_forward` itself on first use / tape-length change) to avoid
/// reallocating the tape's op buffer every stage evaluation. `leaves` are the tape's leaves
/// resolved once for the drive ([`JetRhsLeaves`]); without them the id-keyed maps are walked.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_jet_rhs<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    leaves: Option<&JetRhsLeaves<T>>,
    scratch: &mut Vec<T>,
    infusion_rates: &[f64],
    dimension: usize,
    y: &[T],
    t: f64,
) -> Vec<T> {
    let mut out = Vec::new();
    evaluate_jet_rhs_into(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        leaves,
        scratch,
        infusion_rates,
        dimension,
        y,
        t,
        &mut out,
    );
    out
}

/// [`evaluate_jet_rhs`] written into `out`, whose jets are reused where they have the shape of
/// the ones written (`DualNumber::duplicate_into`): the same values, with no allocation per call
/// once `out` holds a derivative per compartment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_jet_rhs_into<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    leaves: Option<&JetRhsLeaves<T>>,
    scratch: &mut Vec<T>,
    infusion_rates: &[f64],
    dimension: usize,
    y: &[T],
    t: f64,
    out: &mut Vec<T>,
) {
    let ok = match leaves {
        Some(leaves) => leaves.forward(plan, y, t, scratch),
        None => {
            let state_map: BTreeMap<SemanticId, T> = compartments
                .iter()
                .zip(y)
                .map(|(id, value)| (id.clone(), value.clone()))
                .collect();
            let mut timed = fixed.clone();
            for (id, interpolator) in continuous {
                timed.insert(id.clone(), T::constant(interpolator.value_at(t), dimension));
            }
            crate::ode::tape_forward(plan, &timed, random, &state_map, scratch).is_ok()
        }
    };
    write_rhs_outputs(
        plan,
        compartments,
        ok,
        scratch,
        infusion_rates,
        dimension,
        out,
    );
}

/// Each compartment's derivative from a tape evaluation that did (`ok`) or did not complete,
/// with the constant inflow of an active finite-duration dose: [`evaluate_jet_rhs_into`]'s
/// outputs.
fn write_rhs_outputs<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    ok: bool,
    scratch: &[T],
    infusion_rates: &[f64],
    dimension: usize,
    out: &mut Vec<T>,
) {
    out.truncate(compartments.len());
    for i in 0..compartments.len() {
        let derivative = if ok {
            plan.ode_tape_compartment(scratch, i).ok()
        } else {
            None
        };
        let written = match (derivative, i < out.len()) {
            (Some(derivative), true) => {
                let held = std::mem::replace(&mut out[i], T::constant(0.0, 0));
                derivative.duplicate_into(held)
            }
            (Some(derivative), false) => derivative.clone(),
            (None, _) => T::constant(f64::NAN, dimension),
        };
        if i < out.len() {
            out[i] = written;
        } else {
            out.push(written);
        }
    }
    // The constant inflow into each compartment under an active finite-duration dose.
    for (index, rate) in infusion_rates.iter().enumerate() {
        if *rate != 0.0 {
            out[index] = out[index].add(&T::constant(*rate, dimension));
        }
    }
}

/// The exact `n_phys x n_phys` Jacobian of a jet-valued right-hand side, obtained by
/// forward-differencing only each state entry's *primal* part (analogue of `rodas4.rs`'s
/// `build_fd_jacobian`, one dimension down: there the augmented `f64` state is
/// `augmented_len`-wide; here the jet-valued state is `n_phys`-wide, and each Jacobian *entry*
/// is itself a full jet carrying the true cross-coordinate coupling automatically, since the
/// perturbed evaluation `rhs(y_pert)` reruns the tape's own `DualNumber` arithmetic at the
/// bumped primal). `T::constant(h, dim)` is a zero-derivative perturbation, so `y_pert[j]`
/// keeps `y[j]`'s own derivative structure intact and only its primal shifts.
fn build_jet_fd_jacobian<T: DualNumber, F: FnMut(&[T]) -> Vec<T>>(
    rhs: &mut F,
    y: &[T],
    n: usize,
) -> Vec<Vec<T>> {
    let f0 = rhs(y);
    let mut jacobian: Vec<Vec<T>> = vec![Vec::with_capacity(n); n];
    let mut y_pert = y.to_vec();
    for col in 0..n {
        let base = y[col].clone();
        let dim = base.dimension();
        let h = FD_RELATIVE_STEP * base.value().abs().max(FD_STEP_FLOOR);
        y_pert[col] = base.add(&T::constant(h, dim));
        let f1 = rhs(&y_pert);
        y_pert[col] = base;
        for row in 0..n {
            let diff = f1[row].subtract(&f0[row]);
            jacobian[row].push(diff.scale(1.0 / h));
        }
    }
    jacobian
}

/// [`build_jet_fd_jacobian`]'s entries on `pattern`, the columns of a group perturbed together, or
/// `None` where an evaluation is not finite. Its other entries are zero. Before them, the
/// right-hand side at `y` they are differences from.
#[allow(clippy::type_complexity)]
pub(crate) fn build_sparse_jet_fd_jacobian<T: StageLinearSolve, F: FnMut(&[T]) -> Vec<T>>(
    rhs: &mut F,
    y: &[T],
    pattern: &JacobianPattern,
) -> Option<(Vec<T>, Vec<SparseRow<T>>)> {
    let (mut entries, mut buffer) = (Vec::new(), Vec::new());
    let mut finite = |f: &[T]| {
        f.iter().all(|jet| {
            entries.resize(T::shape_entries(&jet.flat_shape()), 0.0);
            jet.write_entries(&mut entries, &mut buffer);
            entries.iter().all(|entry| entry.is_finite())
        })
    };
    let f0 = rhs(y);
    let mut found: Vec<Vec<Option<T>>> = pattern
        .rows
        .iter()
        .map(|columns| columns.iter().map(|_| None).collect())
        .collect();
    let mut group_of = vec![0; y.len()];
    for (group, columns) in pattern.groups.iter().enumerate() {
        for &col in columns {
            group_of[col] = group;
        }
    }
    let steps: Vec<f64> = y
        .iter()
        .map(|base| FD_RELATIVE_STEP * base.value().abs().max(FD_STEP_FLOOR))
        .collect();
    let mut y_pert = y.to_vec();
    if !finite(&f0) {
        return None;
    }
    for (group, columns) in pattern.groups.iter().enumerate() {
        for &col in columns {
            y_pert[col] = y[col].add(&T::constant(steps[col], y[col].dimension()));
        }
        let f1 = rhs(&y_pert);
        for &col in columns {
            y_pert[col] = y[col].clone();
        }
        if !finite(&f1) {
            return None;
        }
        for ((columns, found), (f1, f0)) in
            pattern.rows.iter().zip(&mut found).zip(f1.iter().zip(&f0))
        {
            if let Some(at) = columns.iter().position(|&col| group_of[col] == group) {
                found[at] = Some(f1.subtract(f0).scale(1.0 / steps[columns[at]]));
            }
        }
    }
    let rows = pattern.rows.iter().zip(found).map(|(columns, found)| {
        let entries = found
            .into_iter()
            .map(|entry| entry.expect("every column has a group"));
        columns.iter().copied().zip(entries).collect()
    });
    let rows = rows.collect();
    Some((f0, rows))
}

/// `W = I/(gamma*dt) - J` built from a jet-valued Jacobian, entrywise — the jet analogue of
/// `rodas4.rs`'s `build_stage_matrix`, which uses base `Matrix` trait ops (`from_diagonal`,
/// `Add`, `Scale`) generic over dense/sparse `f64` storage; here there is no such trait to lean
/// on, so the loop is written out directly against `Vec<Vec<T>>`.
fn build_jet_stage_matrix<T: DualNumber>(jacobian: &[Vec<T>], dt: f64, gamma: f64) -> Vec<Vec<T>> {
    let n = jacobian.len();
    let inv_gamma_dt = 1.0 / (gamma * dt);
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let neg_j = jacobian[i][j].scale(-1.0);
                    if i == j {
                        let dim = jacobian[i][j].dimension();
                        neg_j.add(&T::constant(inv_gamma_dt, dim))
                    } else {
                        neg_j
                    }
                })
                .collect()
        })
        .collect()
}

/// [`build_jet_stage_matrix`] over the Jacobian's nonzero columns, each row's own among them.
fn build_sparse_jet_stage_matrix<T: DualNumber>(
    jacobian: Vec<SparseRow<T>>,
    dt: f64,
    gamma: f64,
) -> Vec<SparseRow<T>> {
    let inv_gamma_dt = 1.0 / (gamma * dt);
    let mut w = jacobian;
    for (i, row) in w.iter_mut().enumerate() {
        for (j, entry) in row {
            let neg_j = entry.scale(-1.0);
            *entry = if i == *j {
                neg_j.add(&T::constant(inv_gamma_dt, entry.dimension()))
            } else {
                neg_j
            };
        }
    }
    w
}

pub(crate) fn singular_column(col: usize, max_val: f64) -> MantraError {
    MantraError::OdeSolverFailure {
        kind: OdeSolverFailureKind::SingularStageMatrix,
        message: format!(
            "rodas4_jet stage matrix column {col} has pivot magnitude {max_val:e} at/under the \
             {JET_PIVOT_FLOOR:e} floor"
        ),
    }
}

/// A generic dense LU factorization over jet-valued entries (issue #145's "generic jet LU"
/// formulation), partial-pivoted on each candidate's *primal* magnitude only
/// ([`mantra_model::DualNumber::value`]) — the direct generalization of
/// `HigherOrderDual::min`/`max`'s existing `.value()`-branching convention to row selection, so
/// pivot choice never depends on (and therefore never perturbs) any derivative channel.
#[derive(Debug)]
pub(crate) struct JetLu<T: DualNumber> {
    lu: Vec<Vec<T>>,
    /// `pivots[i]` is the original row now sitting at row `i` of `lu` (the permutation applied
    /// to `A`'s rows so that `P*A = L*U`) — apply the same permutation to a right-hand side
    /// before forward/back substitution in [`JetLu::solve_in_place`].
    pivots: Vec<usize>,
}

impl<T: DualNumber> JetLu<T> {
    /// Factors `a` (`n x n`, row-major) in place using Doolittle elimination with partial
    /// pivoting. Returns [`OdeSolverFailureKind::SingularStageMatrix`] if every pivot candidate
    /// in a column has primal magnitude at or under [`JET_PIVOT_FLOOR`].
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn factor(mut lu: Vec<Vec<T>>) -> Result<Self> {
        let n = lu.len();
        let mut pivots: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut max_row = col;
            let mut max_val = lu[col][col].value().abs();
            for row in (col + 1)..n {
                let v = lu[row][col].value().abs();
                if v > max_val {
                    max_val = v;
                    max_row = row;
                }
            }
            if max_val <= JET_PIVOT_FLOOR {
                return Err(singular_column(col, max_val));
            }
            if max_row != col {
                lu.swap(max_row, col);
                pivots.swap(max_row, col);
            }
            let pivot = lu[col][col].clone();
            for row in (col + 1)..n {
                let factor = lu[row][col].divide(&pivot);
                for k in (col + 1)..n {
                    let sub = factor.multiply(&lu[col][k]);
                    lu[row][k] = lu[row][k].subtract(&sub);
                }
                lu[row][col] = factor;
            }
        }
        Ok(JetLu { lu, pivots })
    }

    /// Solves `A x = b` in place against this factorization: permute `b` by [`JetLu::pivots`],
    /// forward-substitute against the unit-lower-triangular part of `lu`, then back-substitute
    /// against its upper-triangular part.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn solve_in_place(&self, b: &mut [T]) {
        let n = self.lu.len();
        let mut x: Vec<T> = (0..n).map(|i| b[self.pivots[i]].clone()).collect();
        for row in 1..n {
            let mut acc = x[row].clone();
            for col in 0..row {
                acc = acc.subtract(&self.lu[row][col].multiply(&x[col]));
            }
            x[row] = acc;
        }
        for row in (0..n).rev() {
            let mut acc = x[row].clone();
            for col in (row + 1)..n {
                acc = acc.subtract(&self.lu[row][col].multiply(&x[col]));
            }
            x[row] = acc.divide(&self.lu[row][row]);
        }
        b.clone_from_slice(&x);
    }
}

/// Chooses which validated linear-algebra formulation factors/solves one stage-matrix system —
/// formulation 1 ([`JetLu`], generic over any `DualNumber`) or formulation 2
/// ([`crate::rodas4_jet_primal::PrimalJetLu2`], `SecondOrderDual`-only, factors only the primal
/// part once and reuses it across every derivative order's back-solve). `Factored` is factored
/// *once* per step attempt and solved [`STAGES`] times against the same factorization (matching
/// `rodas4.rs`'s own "one Jacobian, one factorization, six back-solves" convention) — this is why
/// the trait separates `factor_stage`/`solve_stage` rather than combining them into one call.
///
/// Stable Rust has no specialization, so each concrete carrier this module is ever instantiated
/// with needs its own explicit `impl` here rather than a blanket default overridden for one type.
///
/// The `SecondOrderDual` crossover threshold below is the one measured, documented number this
/// dispatch depends on — see `rodas4_jet_primal.rs`'s own benchmark test
/// (`primal_jet_lu2_vs_generic_jet_lu_wall_time_at_increasing_physical_dimension`) for the data
/// it was set from: roughly break-even at `n_phys` 1-2 (0.94x-1.35x), formulation 2 clearly ahead
/// from `n_phys = 4` (2.92x) through `n_phys = 16` (5.94x). `4` is the first *measured* point
/// where switching reliably pays off, not an interpolated guess.
pub(crate) trait StageLinearSolve: DualNumber + crate::explicit_flat::FlatJet {
    type Factored;
    fn factor_stage(w: Vec<Vec<Self>>) -> Result<Self::Factored>;
    /// [`Self::factor_stage`] of the matrix whose nonzero columns are `w`'s, with its numbers.
    fn factor_sparse_stage(w: Vec<SparseRow<Self>>) -> Result<Self::Factored>;
    fn solve_stage(factored: &Self::Factored, r: &mut [Self]) -> Result<()>;
}

/// How a step's stage matrix `W = I/(gamma dt) - J` is made and solved: all that a method on this
/// module's tableau, step control and record timeline may do in its own way.
pub(crate) trait StageMatrix<T> {
    /// What the method's failures call it.
    const NAME: &'static str;
    /// Factors `W` at `y` for a step of `dt`, `rhs` being the right-hand side at the step's start.
    /// It hands back `rhs(y)` where it has it; the stepper evaluates it otherwise.
    fn factor<F: FnMut(&[T]) -> Vec<T>>(
        &mut self,
        rhs: &mut F,
        y: &[T],
        dt: f64,
    ) -> Result<Option<Vec<T>>>;
    /// `W x = r`, `x` in the place of `r`.
    fn solve(&mut self, r: &mut [T]) -> Result<()>;
    /// The Jacobians differenced over `attempts` step attempts.
    fn jacobians(&self, attempts: u64) -> u64 {
        attempts
    }
    /// A drive of a right-hand side of the state alone begins, at these leaves, inflows and
    /// tolerances.
    fn begin(
        &mut self,
        _leaves: &JetRhsLeaves<T>,
        _infusion_rates: &[f64],
        _rtol: f64,
        _atol: &[f64],
    ) {
    }
    /// What [`rodas4_jet_stages`] returns for this attempt, to the bit, from a program of the whole
    /// step (issue #483); `None` where that function must run.
    #[allow(clippy::type_complexity)]
    fn whole_attempt(&mut self, _y: &[T], _dt: f64) -> Option<(Vec<T>, Vec<Vec<T>>, f64)> {
        None
    }
    /// The evaluations of the right-hand side made inside [`Self::whole_attempt`].
    fn evaluations(&self) -> u64 {
        0
    }
}

/// `rodas4_jet`'s: a Jacobian at every attempt, eliminated with row exchanges ([`JetLu`], or over
/// `pattern` where it is given).
pub(crate) struct Exchanging<'a, T: StageLinearSolve> {
    pattern: Option<&'a JacobianPattern>,
    factored: Option<T::Factored>,
}

impl<'a, T: StageLinearSolve> Exchanging<'a, T> {
    pub(crate) fn over(pattern: Option<&'a JacobianPattern>) -> Self {
        Self {
            pattern,
            factored: None,
        }
    }
}

impl<T: StageLinearSolve> StageMatrix<T> for Exchanging<'_, T> {
    const NAME: &'static str = "rodas4_jet";

    fn factor<F: FnMut(&[T]) -> Vec<T>>(
        &mut self,
        rhs: &mut F,
        y: &[T],
        dt: f64,
    ) -> Result<Option<Vec<T>>> {
        let sparse = self
            .pattern
            .and_then(|pattern| build_sparse_jet_fd_jacobian(rhs, y, pattern));
        self.factored = Some(match sparse {
            Some((_, jacobian)) => {
                T::factor_sparse_stage(build_sparse_jet_stage_matrix(jacobian, dt, RODAS4.gamma))?
            }
            None => {
                let jacobian = build_jet_fd_jacobian(rhs, y, y.len());
                T::factor_stage(build_jet_stage_matrix(&jacobian, dt, RODAS4.gamma))?
            }
        });
        Ok(None)
    }

    fn solve(&mut self, r: &mut [T]) -> Result<()> {
        T::solve_stage(self.factored.as_ref().expect("a factored stage matrix"), r)
    }
}

/// [`JetLu`] over every column, or over the nonzero ones.
pub(crate) enum JetFactor<T: DualNumber> {
    Dense(JetLu<T>),
    Sparse(SparseJetLu<T>),
}

impl<T: DualNumber> JetFactor<T> {
    fn solve_in_place(&self, r: &mut [T]) {
        match self {
            Self::Dense(lu) => lu.solve_in_place(r),
            Self::Sparse(lu) => lu.solve_in_place(r),
        }
    }
}

impl StageLinearSolve for ForwardValue {
    type Factored = JetFactor<Self>;
    fn factor_stage(w: Vec<Vec<Self>>) -> Result<Self::Factored> {
        JetLu::factor(w).map(JetFactor::Dense)
    }
    fn factor_sparse_stage(w: Vec<SparseRow<Self>>) -> Result<Self::Factored> {
        SparseJetLu::factor(w).map(JetFactor::Sparse)
    }
    fn solve_stage(factored: &Self::Factored, r: &mut [Self]) -> Result<()> {
        factored.solve_in_place(r);
        Ok(())
    }
}

/// The value-only solve's carrier (issue #425), by the factorization [`ForwardValue`] takes.
impl StageLinearSolve for FirstOrderFixed<0> {
    type Factored = JetFactor<Self>;
    fn factor_stage(w: Vec<Vec<Self>>) -> Result<Self::Factored> {
        JetLu::factor(w).map(JetFactor::Dense)
    }
    fn factor_sparse_stage(w: Vec<SparseRow<Self>>) -> Result<Self::Factored> {
        SparseJetLu::factor(w).map(JetFactor::Sparse)
    }
    fn solve_stage(factored: &Self::Factored, r: &mut [Self]) -> Result<()> {
        factored.solve_in_place(r);
        Ok(())
    }
}

impl StageLinearSolve for HigherOrderDual {
    // No formulation 2 at order 3/4 (`rodas4_jet_primal.rs`'s own scope note) — always
    // formulation 1.
    type Factored = JetFactor<Self>;
    fn factor_stage(w: Vec<Vec<Self>>) -> Result<Self::Factored> {
        JetLu::factor(w).map(JetFactor::Dense)
    }
    fn factor_sparse_stage(w: Vec<SparseRow<Self>>) -> Result<Self::Factored> {
        SparseJetLu::factor(w).map(JetFactor::Sparse)
    }
    fn solve_stage(factored: &Self::Factored, r: &mut [Self]) -> Result<()> {
        factored.solve_in_place(r);
        Ok(())
    }
}

/// [`SecondOrderDual`]'s factored stage matrix: whichever of the two validated formulations
/// [`SecondOrderDual::factor_stage`] chose for this system's physical dimension.
pub(crate) enum SecondOrderStageLu {
    Generic(JetLu<SecondOrderDual>),
    Primal(crate::rodas4_jet_primal::PrimalJetLu2),
}

impl StageLinearSolve for SecondOrderDual {
    type Factored = SecondOrderStageLu;
    fn factor_stage(w: Vec<Vec<Self>>) -> Result<Self::Factored> {
        const PRIMAL_FACTORIZATION_THRESHOLD: usize = 4;
        if w.len() >= PRIMAL_FACTORIZATION_THRESHOLD {
            Ok(SecondOrderStageLu::Primal(
                crate::rodas4_jet_primal::PrimalJetLu2::factor(w)?,
            ))
        } else {
            Ok(SecondOrderStageLu::Generic(JetLu::factor(w)?))
        }
    }
    // The pattern is used only above that threshold (`JacobianPattern::of`).
    fn factor_sparse_stage(w: Vec<SparseRow<Self>>) -> Result<Self::Factored> {
        Ok(SecondOrderStageLu::Primal(
            crate::rodas4_jet_primal::PrimalJetLu2::factor_rows(w)?,
        ))
    }
    fn solve_stage(factored: &Self::Factored, r: &mut [Self]) -> Result<()> {
        match factored {
            SecondOrderStageLu::Generic(lu) => {
                lu.solve_in_place(r);
                Ok(())
            }
            SecondOrderStageLu::Primal(lu) => lu.solve_in_place(r),
        }
    }
}

/// One accepted jet-valued step's stage increments, kept for dense-output interpolation — the
/// jet analogue of `rodas4.rs`'s `AcceptedStep`.
#[derive(Debug)]
pub(crate) struct AcceptedJetStep<T: DualNumber> {
    t_start: f64,
    dt: f64,
    next_dt: f64,
    y_start: Vec<T>,
    y_end: Vec<T>,
    stages: Vec<Vec<T>>,
}

impl<T: DualNumber> AcceptedJetStep<T> {
    /// Rodas4's own quadratic continuous extension (mechanical port of `rodas4.rs`'s
    /// `AcceptedStep::interpolate`, `f64` arithmetic replaced by `DualNumber` calls).
    fn interpolate(&self, t: f64) -> Vec<T> {
        let theta = (t - self.t_start) / self.dt;
        let n = self.y_start.len();
        (0..n)
            .map(|i| {
                let dim = self.y_start[i].dimension();
                let mut kappa0 = T::constant(0.0, dim);
                let mut kappa1 = T::constant(0.0, dim);
                for stage in 0..STAGES {
                    let h0 = RODAS4.h[0][stage];
                    let h1 = RODAS4.h[1][stage];
                    if h0 != 0.0 {
                        kappa0 = kappa0.add(&self.stages[stage][i].scale(h0));
                    }
                    if h1 != 0.0 {
                        kappa1 = kappa1.add(&self.stages[stage][i].scale(h1));
                    }
                }
                let inner = kappa0.add(&kappa1.scale(theta));
                let tail = self.y_end[i].add(&inner.scale(1.0 - theta));
                self.y_start[i].scale(1.0 - theta).add(&tail.scale(theta))
            })
            .collect()
    }
}

/// One Rodas4 step attempt: builds and factors `W`, solves the six stages, returns
/// `(y_new, stage_vectors, primal_error_norm)`. Jet analogue of `rodas4.rs`'s `rodas4_stages`,
/// minus the `physical_stride`/`physical_count` split — every entry of `y` is a physical
/// compartment here, so the RMS error norm always runs over every entry.
#[allow(clippy::too_many_arguments)]
fn rodas4_jet_stages<T: DualNumber, F: FnMut(&[T], f64) -> Vec<T>, M: StageMatrix<T>>(
    rhs: &mut F,
    y: &[T],
    t: f64,
    dt: f64,
    rtol: f64,
    atol: &[f64],
    non_autonomous: bool,
    matrix: &mut M,
) -> Result<(Vec<T>, Vec<Vec<T>>, f64)> {
    let n = y.len();
    let f0 = match matrix.factor(&mut |v: &[T]| rhs(v, t), y, dt)? {
        Some(f0) => f0,
        None => rhs(y, t),
    };
    // `f_t` for a non-autonomous run (issue #303), the one-sided second-order difference of
    // `rodas4.rs`'s `rodas4_stages`.
    let f_t: Option<Vec<T>> = non_autonomous.then(|| {
        let e = (mantra_types::math::cbrt(f64::EPSILON) * t.abs().max(1.0)).min(0.25 * dt);
        let f1 = rhs(y, t + e);
        let f2 = rhs(y, t + 2.0 * e);
        f0.iter()
            .zip(&f1)
            .zip(&f2)
            .map(|((a, b), c)| {
                b.scale(4.0)
                    .subtract(&a.scale(3.0))
                    .subtract(c)
                    .scale(1.0 / (2.0 * e))
            })
            .collect()
    });

    let mut stages: Vec<Vec<T>> = Vec::with_capacity(STAGES);
    let mut u_stage: Vec<T> = y.to_vec();
    for stage in 0..STAGES {
        u_stage = y.to_vec();
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let a_ij = RODAS4.a[stage][j];
            if a_ij != 0.0 {
                for (u_i, k_j_i) in u_stage.iter_mut().zip(k_j) {
                    *u_i = u_i.add(&k_j_i.scale(a_ij));
                }
            }
        }
        let mut stage_rhs = if stage == 0 {
            f0.clone()
        } else if non_autonomous {
            rhs(&u_stage, t + RODAS4.alpha[stage] * dt)
        } else {
            rhs(&u_stage, t)
        };
        if let Some(f_t) = &f_t {
            let weight = dt * RODAS4.d[stage];
            if weight != 0.0 {
                for (r_i, f_t_i) in stage_rhs.iter_mut().zip(f_t) {
                    *r_i = r_i.add(&f_t_i.scale(weight));
                }
            }
        }
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let c_ij = RODAS4.c[stage][j];
            if c_ij != 0.0 {
                let scale = c_ij / dt;
                for (r_i, k_j_i) in stage_rhs.iter_mut().zip(k_j) {
                    *r_i = r_i.add(&k_j_i.scale(scale));
                }
            }
        }
        matrix.solve(&mut stage_rhs)?;
        stages.push(stage_rhs);
    }

    // Stiffly accurate: b_i = a[STAGES-1][i], b_s = 1 (see `rodas4.rs::rodas4_stages`'s
    // identical comment) — u_stage already holds y + sum_{j<STAGES-1} a_{STAGES-1,j}*k_j from
    // building the last stage's own evaluation point.
    let mut y_new = u_stage;
    for (y_i, k_i) in y_new.iter_mut().zip(&stages[STAGES - 1]) {
        *y_i = y_i.add(k_i);
    }

    let mut sum_sq = 0.0;
    for i in 0..n {
        let scale = atol[i] + rtol * y[i].value().abs().max(y_new[i].value().abs());
        let e = stages[STAGES - 1][i].value() / scale;
        sum_sq += e * e;
    }
    let err_norm = (sum_sq / n as f64).sqrt();

    Ok((y_new, stages, err_norm))
}

/// Drives one accept/reject-controlled step, jet analogue of `rodas4.rs`'s `attempt_step`
/// (identical Hairer & Wanner I-controller, same `MIN_RELATIVE_STEP`/budget conventions).
#[allow(clippy::too_many_arguments)]
fn attempt_jet_step<T: DualNumber, F: FnMut(&[T], f64) -> Vec<T>, M: StageMatrix<T>>(
    rhs: &mut F,
    y: &[T],
    t: f64,
    dt_guess: f64,
    t_stop: f64,
    rtol: f64,
    atol: &[f64],
    rejects_budget: &mut usize,
    rejected_attempts: &mut u64,
    non_autonomous: bool,
    matrix: &mut M,
) -> Result<AcceptedJetStep<T>> {
    let min_dt = (t_stop - t) * MIN_RELATIVE_STEP;
    let mut dt = dt_guess.min(t_stop - t);
    loop {
        if dt < min_dt {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::MinimumStepSizeReached,
                message: format!(
                    "{} step size underflowed below {min_dt:e} at t={t} without an \
                     acceptable local error{}",
                    M::NAME,
                    crate::ode::algebraic_note()
                ),
            });
        }
        let (y_new, stages, err_norm) = match matrix.whole_attempt(y, dt) {
            Some(attempt) => attempt,
            None => rodas4_jet_stages(rhs, y, t, dt, rtol, atol, non_autonomous, matrix)?,
        };
        let err_norm = crate::step_trace::error_norm(err_norm);

        // A non-finite norm is a rejection at the controller's largest shrink, as in `rodas4.rs`'s
        // `attempt_step` (issue #14).
        let safety = 0.9;
        let fac = if !err_norm.is_finite() {
            0.1
        } else if err_norm == 0.0 {
            6.0
        } else {
            (safety * math::powf(err_norm, -RODAS4.err_exp)).clamp(0.1, 6.0)
        };

        if err_norm <= 1.0 {
            return Ok(AcceptedJetStep {
                t_start: t,
                dt,
                next_dt: dt * fac,
                y_start: y.to_vec(),
                y_end: y_new,
                stages,
            });
        }
        *rejected_attempts += 1;
        crate::step_trace::record_rejected_trial(y_new.len(), |i| y_new[i].value());
        if *rejects_budget == 0 {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                message: format!(
                    "{} exceeded its per-solve rejected-step budget at t={t} (last \
                     weighted error norm {err_norm:e}){}",
                    M::NAME,
                    crate::ode::algebraic_note()
                ),
            });
        }
        *rejects_budget -= 1;
        dt *= fac;
    }
}

/// Advances a physical-width jet-valued state from `y0` at `base_time` through every one of
/// `targets`, returning one jet-valued state per target — the jet analogue of `rodas4.rs`'s
/// `drive_rodas4_run`, with no `n`/`physical_stride`/`physical_count` parameters: `y0.len()`
/// alone determines the system width, since there is no augmentation to locate within it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_rodas4_jet_run<T: DualNumber + StageLinearSolve>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
) -> Result<Vec<Vec<T>>> {
    let pattern = JacobianPattern::of(plan, compartments.len());
    drive_with_program(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        None,
        None,
        &mut Exchanging::over(pattern.as_ref()),
    )
}

/// The value-only solve (issue #425): [`drive_rodas4_jet_run`] on the values alone, whatever
/// derivatives `fixed`, `random` and `y0` carry, which it does not read. Every decision of the
/// stepper reads a jet's value and [`FirstOrderFixed<0>`] has [`ForwardValue`]'s arithmetic, so it
/// takes the first-order solve's steps and gives its values to the bit. The right-hand-side
/// tape's recorded program is tried before each walk where one is in force. `dense` is shown every
/// accepted step with its continuous extension.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_values(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: &[ForwardValue],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Vec<f64>>> {
    let pattern = JacobianPattern::of(plan, compartments.len());
    drive_values_by(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        budget,
        dense,
        &mut Exchanging::over(pattern.as_ref()),
    )
}

/// The value-only solve's carrier: a number.
pub(crate) type Value = FirstOrderFixed<0>;

/// [`drive_values`] with its stage matrices made and solved by `matrix`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_values_by<M: StageMatrix<Value>>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: &[ForwardValue],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    matrix: &mut M,
) -> Result<Vec<Vec<f64>>> {
    let value = |jet: &ForwardValue| Value::constant(jet.value, 0);
    let values = |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, Value> {
        map.iter()
            .map(|(id, jet)| (id.clone(), value(jet)))
            .collect()
    };
    let program = crate::kernel_program::tape_program::TapeProgram::for_plan(plan, 0).map(
        |program| -> Box<dyn RhsProgram<Value>> {
            Box::new(LeafProgram {
                program,
                push: <Value as FlatCarrier<f64>>::push_entries,
                from: <Value as FlatCarrier<f64>>::from_entries,
                head: None,
            })
        },
    );
    let states = drive_with_program(
        plan,
        compartments,
        &values(fixed),
        &values(random),
        continuous,
        infusion_rates,
        y0.iter().map(value).collect(),
        base_time,
        targets,
        rtol,
        atol,
        telemetry::SolveOrder::Value,
        budget,
        program,
        dense,
        matrix,
    )?;
    Ok(states
        .into_iter()
        .map(|state| state.iter().map(DualNumber::value).collect())
        .collect())
}

/// [`drive_rodas4_jet_run`] on the third- or fourth-order carrier, with the right-hand-side tape's
/// compiled program tried before each walk where one is installed
/// (`kernel_program::higher_order_tapes`, the `mantra` binary): the walk's bits wherever its
/// guards hold (issue #425).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_higher_order(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<HigherOrderDual>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
) -> Result<Vec<Vec<HigherOrderDual>>> {
    let program = HigherOrderProgram::for_plan(plan, fixed, random, continuous)
        .map(|program| -> Box<dyn RhsProgram<_>> { Box::new(program) });
    let pattern = JacobianPattern::of(plan, compartments.len());
    drive_with_program(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        program,
        None,
        &mut Exchanging::over(pattern.as_ref()),
    )
}

#[allow(clippy::too_many_arguments)]
fn drive_with_program<T: DualNumber, M: StageMatrix<T>>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    program: Option<Box<dyn RhsProgram<T>>>,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    matrix: &mut M,
) -> Result<Vec<Vec<T>>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    // The jet right-hand side carries no transit input, which a transit-dosed component needs
    // between doses: an explicit error, never a solve that silently leaves it out.
    if let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel {
        if matches!(
            ode.dosing,
            mantra_model::CompiledGenericOdeDosing::Transit { .. }
        ) {
            return Err(MantraError::Unsupported(
                "GenericOdeSolverMethod::Rodas4Jet does not support transit dosing: its jet \
right-hand side carries no transit input; select Bdf, Esdirk34, or Tsit45 instead"
                    .into(),
            ));
        }
    }
    let t_stop = *targets.last().expect("non-empty targets");
    let n = compartments.len();
    let dimension = jet_dimension(&y0, fixed, random);
    // A right-hand side that reads the event time or a smooth covariate (issue #303) is evaluated
    // at each stage's absolute time, with the `f_t` term.
    let non_autonomous = !continuous.is_empty();
    let fixed_at_start;
    let fixed = if continuous.is_empty() {
        fixed
    } else {
        let mut map = fixed.clone();
        for (id, interpolator) in continuous {
            map.insert(
                id.clone(),
                T::constant(interpolator.value_at(base_time), dimension),
            );
        }
        fixed_at_start = map;
        &fixed_at_start
    };

    let leaves = JetRhsLeaves::resolve(plan, compartments, fixed, random, continuous)
        .map(|leaves| leaves.with_program(program));
    if let (Some(leaves), false) = (&leaves, non_autonomous) {
        matrix.begin(leaves, infusion_rates, rtol, atol);
    }
    let mut scratch: Vec<T> = Vec::new();
    let mut rhs_evaluations: u64 = 0;
    let mut rhs = |y: &[T], t: f64| -> Vec<T> {
        rhs_evaluations += 1;
        evaluate_jet_rhs(
            plan,
            compartments,
            fixed,
            random,
            continuous,
            leaves.as_ref(),
            &mut scratch,
            infusion_rates,
            dimension,
            y,
            t,
        )
    };

    let mut accepted_steps: u64 = 0;
    let mut rejected_attempts: u64 = 0;
    let steps = || -> Result<Vec<Vec<T>>> {
        let mut results = Vec::with_capacity(targets.len());
        let mut y = y0;
        let mut t = base_time;
        let mut next_idx = 0usize;
        let f0 = rhs(&y, t);
        let primal = |v: &[T]| -> Vec<f64> { v.iter().map(DualNumber::value).collect() };
        let (y_primal, f0_primal) = (primal(&y), primal(&f0));
        let mut dt_guess = crate::rodas4::starting_step(
            &y_primal,
            &f0_primal,
            |h| {
                let y1: Vec<T> = y.iter().zip(&f0).map(|(a, b)| a.add(&b.scale(h))).collect();
                primal(&rhs(&y1, t + h))
            },
            t_stop - base_time,
            rtol,
            atol,
        );
        let mut covered = crate::step_trace::is_tracing().then(Vec::new);

        while t < t_stop {
            accepted_steps += 1;
            if accepted_steps as usize > budget {
                return Err(MantraError::OdeSolverFailure {
                    kind: OdeSolverFailureKind::StepBudgetExceeded,
                    message: format!(
                        "{} solve exceeded the {budget}-step budget without \
                         reaching the target time{}",
                        M::NAME,
                        crate::ode::algebraic_note()
                    ),
                });
            }
            let mut rejects_budget = budget;
            let step = attempt_jet_step(
                &mut rhs,
                &y,
                t,
                dt_guess.min(t_stop - t),
                t_stop,
                rtol,
                atol,
                &mut rejects_budget,
                &mut rejected_attempts,
                non_autonomous,
                &mut *matrix,
            )?;
            dt_guess = step.next_dt;
            t = step.t_start + step.dt;
            crate::step_trace::record_accepted_state(t, n, |i| step.y_end[i].value());
            if let Some(dense) = crate::model_events_detect::again(&mut dense) {
                let mut at = |time: f64| -> Result<Vec<f64>> {
                    Ok(if time >= t {
                        primal(&step.y_end)
                    } else {
                        primal(&step.interpolate(time))
                    })
                };
                dense.step(step.t_start, t, &mut at)?;
            }

            while next_idx < targets.len() && targets[next_idx] <= t {
                let target = targets[next_idx];
                let value = if target == t {
                    step.y_end.clone()
                } else {
                    step.interpolate(target)
                };
                crate::step_trace::record_output_state(target, n, |i| value[i].value());
                results.push(value);
                if let Some(covered) = covered.as_mut() {
                    covered.push(accepted_steps + rejected_attempts);
                }
                next_idx += 1;
            }
            y = step.y_end;
        }

        if let Some(attempts_at_target) = covered {
            crate::step_trace::record(crate::step_trace::RunTrace {
                order: solve_order,
                base_time,
                targets: targets.to_vec(),
                attempts_at_target,
                accepted: accepted_steps,
                rejected: rejected_attempts,
            });
        }

        debug_assert_eq!(next_idx, targets.len());
        Ok(results)
    };
    let result = steps();

    // Recorded whether the run finished or failed (issue #14): one factorization and one back-solve
    // per stage on every attempt, and the Jacobians the stage matrix was differenced from.
    let attempts = accepted_steps + rejected_attempts;
    telemetry::record_segment_solve(
        solve_order,
        n,
        targets.len(),
        telemetry::SegmentSolveStatistics {
            steps: accepted_steps,
            error_test_failures: rejected_attempts,
            newton_iterations: 0,
            newton_failures: 0,
            linear_solver_setups: attempts,
            linear_solver_setups_from_convergence_fail: 0,
            linear_solver_setups_from_error_test_fail: rejected_attempts,
            rhs_evaluations: rhs_evaluations + matrix.evaluations(),
            jacobian_evaluations: matrix.jacobians(attempts),
            jacobian_products: 0,
            back_solves: attempts * STAGES as u64,
            domain_rollbacks: 0,
            failure: result.as_ref().err().map(crate::ode::failure_kind),
        },
        // Nothing is built: the stage matrix is part of every attempt.
        0,
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dual(value: f64, dimension: usize) -> HigherOrderDual {
        HigherOrderDual::constant(value, dimension)
    }

    fn seed(value: f64, dimension: usize, index: usize) -> HigherOrderDual {
        let mut d = HigherOrderDual::constant(value, dimension);
        d.d1[index] = 1.0;
        d
    }

    /// Three compartments whose derivatives read the states in the order given: the tape's state
    /// leaves are in order of first use, which is the compartments' own order only for `[A, B, C]`.
    fn three_state_plan(first_derivative_reads: [&str; 3]) -> ExecutableModelPlan {
        use serde_json::json;
        let state = |id: &str| json!({"op": "state", "id": id});
        let ind = |id: &str| json!({"op": "individual", "id": id});
        let [x, y, z] = first_derivative_reads;
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "three-states",
                "parameters": [
                    {"id": "K", "value": 0.7, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                    {"id": "Q", "value": 1.3, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                    {"id": "SIG", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
                "individual_parameters": [
                    {"id": "k", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "K"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
                    {"id": "q", "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "Q"}}
                ],
                "components": [{
                    "kind": "generic_ode", "id": "PK", "compartments": ["A", "B", "C"],
                    "derivatives": [
                        {"op": "subtract",
                         "left": {"op": "multiply", "args": [ind("q"), state(x), state(y)]},
                         "right": {"op": "multiply", "args": [ind("k"), state(z)]}},
                        {"op": "multiply", "args": [ind("k"), state("A"), state("C")]},
                        {"op": "negate", "arg": {"op": "multiply", "args": [ind("q"), state("B")]}}
                    ],
                    "dosing": {"mode": "direct", "dose_compartment": "A"}
                }],
                "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "A"}},
                               "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Issue #17, stage 5: the right-hand side through the leaves resolved once is the right-hand
    /// side through the id-keyed maps, to the bit, whether the tape's state leaves are the
    /// compartments in order or not; and a tape that reads a leaf the maps lack is left to the maps.
    /// Issue #462: in tape order, in reverse, repeated, and at ids the map does not hold, a cursor
    /// gives what the map gives. Fails under a cursor that skips an entry after a miss or takes the
    /// entry after an absent id for it.
    #[test]
    fn a_leaf_cursor_gives_what_the_map_gives_in_any_order() {
        let id = |k: usize| SemanticId(format!("NET_L1_W{k}"));
        let map: BTreeMap<SemanticId, f64> = (0..40)
            .filter(|k| k % 7 != 3)
            .map(|k| (id(k), k as f64))
            .collect();
        let sorted: Vec<SemanticId> = map.keys().cloned().collect();
        let orders: [Vec<SemanticId>; 4] = [
            (0..45).map(id).collect(),
            (0..45).rev().map(id).collect(),
            sorted.iter().chain(&sorted).cloned().collect(),
            (0..200).map(|k| id(k * 17 % 45)).collect(),
        ];
        for order in &orders {
            let mut cursor = LeafCursor::new(&map);
            for id in order {
                assert_eq!(cursor.get(id), map.get(id), "{}", id.0);
            }
        }
    }

    #[test]
    fn the_jet_right_hand_side_through_resolved_leaves_is_the_one_through_the_maps() {
        use mantra_model::ForwardValue;
        let compartments: Vec<SemanticId> = ["A", "B", "C"]
            .iter()
            .map(|id| SemanticId((*id).into()))
            .collect();
        let state: Vec<ForwardValue> = [
            (2.5, [0.3, -0.1, 0.7]),
            (0.4, [1.1, 0.2, -0.6]),
            (7.0, [-0.9, 0.5, 0.25]),
        ]
        .iter()
        .map(|(value, derivatives)| ForwardValue {
            value: *value,
            derivatives: derivatives.to_vec(),
        })
        .collect();
        let directions = vec![
            vec![1.0, 0.2, 0.0],
            vec![0.0, 1.0, 0.4],
            vec![0.5, 0.0, 1.0],
        ];
        for (reads, in_order) in [(["A", "B", "C"], true), (["C", "A", "B"], false)] {
            let plan = three_state_plan(reads);
            let (fixed, random) =
                crate::ode::seed_fixed_and_random_directional(&plan, &[0.21], &directions);
            let leaves =
                JetRhsLeaves::resolve(&plan, &compartments, &fixed, &random, &BTreeMap::new())
                    .unwrap();
            assert_eq!(leaves.state_compartment.is_empty(), in_order, "{reads:?}");
            let through = |leaves: Option<&JetRhsLeaves<ForwardValue>>| {
                evaluate_jet_rhs(
                    &plan,
                    &compartments,
                    &fixed,
                    &random,
                    &BTreeMap::new(),
                    leaves,
                    &mut Vec::new(),
                    &[0.0, 1.5, 0.0],
                    3,
                    &state,
                    0.0,
                )
            };
            let (resolved, by_id) = (through(Some(&leaves)), through(None));
            assert_eq!(resolved.len(), 3);
            for (a, b) in resolved.iter().zip(&by_id) {
                assert!(a.value.is_finite() && a.derivatives.iter().any(|d| *d != 0.0));
                assert_eq!(a.value.to_bits(), b.value.to_bits(), "{reads:?}");
                for (da, db) in a.derivatives.iter().zip(&b.derivatives) {
                    assert_eq!(da.to_bits(), db.to_bits(), "{reads:?}");
                }
            }
            // The first derivative is not symmetric under a rotation of the states: a state read
            // from the wrong compartment changes it.
            let mut rotated = state.clone();
            rotated.rotate_left(1);
            let moved = evaluate_jet_rhs(
                &plan,
                &compartments,
                &fixed,
                &random,
                &BTreeMap::new(),
                Some(&leaves),
                &mut Vec::new(),
                &[0.0, 1.5, 0.0],
                3,
                &rotated,
                0.0,
            );
            assert_ne!(moved[0].value, resolved[0].value, "{reads:?}");

            let mut short = fixed.clone();
            short.pop_first();
            assert!(
                JetRhsLeaves::resolve(&plan, &compartments, &short, &random, &BTreeMap::new())
                    .is_none()
            );
        }
    }

    /// `JetLu` on a known `p`-dependent 2x2 linear system: `A(p) x = b(p)` with
    /// `A = [[2+p, 1], [1, 3]]`, `b = [1, 2+p]`. Checks both the primal solution and `dx/dp`
    /// against the closed-form `dx/dp = A^-1 (db/dp - dA/dp * x)` — fails an implementation
    /// that pivots on the wrong row, or drops the stage matrix's own derivative dependence.
    #[test]
    fn jet_lu_matches_closed_form_sensitivity() {
        let dim = 1;
        let p = seed(0.25, dim, 0);
        let a00 = dual(2.0, dim).add(&p);
        let a01 = dual(1.0, dim);
        let a10 = dual(1.0, dim);
        let a11 = dual(3.0, dim);
        let b0 = dual(1.0, dim);
        let b1 = dual(2.0, dim).add(&p);

        let lu = JetLu::factor(vec![
            vec![a00.clone(), a01.clone()],
            vec![a10.clone(), a11.clone()],
        ])
        .expect("non-singular");
        let mut rhs = [b0.clone(), b1.clone()];
        lu.solve_in_place(&mut rhs);

        // Closed-form reference at p0 = 0.25, purely in f64.
        let p0 = 0.25;
        let (m00, m01, m10, m11) = (2.0 + p0, 1.0, 1.0, 3.0);
        let det = m00 * m11 - m01 * m10;
        let (rb0, rb1) = (1.0, 2.0 + p0);
        let x0 = (rb0 * m11 - m01 * rb1) / det;
        let x1 = (m00 * rb1 - rb0 * m10) / det;
        assert!((rhs[0].value() - x0).abs() < 1e-10);
        assert!((rhs[1].value() - x1).abs() < 1e-10);

        // dA/dp = [[1,0],[0,0]], db/dp = [0,1]. dx/dp = A^-1 (db/dp - dA/dp x).
        let da_x = [x0, 0.0];
        let rhs_sens = [0.0 - da_x[0], 1.0 - da_x[1]];
        let dx0 = (rhs_sens[0] * m11 - m01 * rhs_sens[1]) / det;
        let dx1 = (m00 * rhs_sens[1] - rhs_sens[0] * m10) / det;
        assert!((rhs[0].d1[0] - dx0).abs() < 1e-8);
        assert!((rhs[1].d1[0] - dx1).abs() < 1e-8);
    }

    /// `JetLu`'s pivot selection must depend only on each candidate's primal magnitude, never
    /// a derivative component — matches a plain-f64 reference LU's pivot choice on a
    /// deliberately small-diagonal matrix that requires a row swap.
    #[test]
    fn jet_lu_pivots_on_primal_magnitude_only() {
        let dim = 1;
        // a00 tiny in value but with a large derivative slot; a plausible-wrong
        // implementation comparing derivative-influenced magnitude would refuse to swap.
        let mut a00 = dual(1e-10, dim);
        a00.d1[0] = 1e6;
        let a01 = dual(1.0, dim);
        let a10 = dual(1.0, dim);
        let a11 = dual(1.0, dim);

        let lu = JetLu::factor(vec![vec![a00, a01], vec![a10, a11]]).expect("non-singular");
        // Reference: plain f64 partial-pivot LU on the primal-only matrix swaps rows (|1.0| >
        // |1e-10|), so pivots should read [1, 0].
        assert_eq!(lu.pivots, vec![1, 0]);
    }

    /// A deliberately singular stage matrix (zero column) must raise
    /// `OdeSolverFailureKind::SingularStageMatrix`, not panic or silently produce NaN.
    #[test]
    fn jet_lu_rejects_singular_matrix() {
        let dim = 1;
        let zero = dual(0.0, dim);
        let one = dual(1.0, dim);
        let err = JetLu::factor(vec![vec![zero.clone(), zero.clone()], vec![zero, one]])
            .expect_err("singular column should be rejected");
        match err {
            MantraError::OdeSolverFailure { kind, .. } => {
                assert_eq!(kind, OdeSolverFailureKind::SingularStageMatrix);
            }
            other => panic!("expected OdeSolverFailure, got {other:?}"),
        }
    }

    fn sd_dual(value: f64, dimension: usize) -> SecondOrderDual {
        SecondOrderDual {
            value,
            gradient: vec![0.0; dimension],
            hessian: mantra_model::FlatSquare::zeros(dimension),
        }
    }

    fn sd_diagonally_dominant_system(
        n: usize,
        dim: usize,
    ) -> (Vec<Vec<SecondOrderDual>>, Vec<SecondOrderDual>) {
        let mut w = vec![vec![sd_dual(0.0, dim); n]; n];
        for i in 0..n {
            w[i][i] = sd_dual(2.0 + i as f64, dim);
            if i + 1 < n {
                w[i][i + 1] = sd_dual(0.3, dim);
                w[i + 1][i] = sd_dual(0.2, dim);
            }
        }
        let r: Vec<SecondOrderDual> = (0..n).map(|i| sd_dual(1.0 + i as f64, dim)).collect();
        (w, r)
    }

    /// Issue #145 phase 3A: `SecondOrderDual::factor_stage` must pick `Generic` (formulation 1)
    /// below [`SecondOrderDual`]'s `PRIMAL_FACTORIZATION_THRESHOLD` and `Primal` (formulation 2)
    /// at/above it, and — regardless of which backend it picks — the dispatched solve must agree
    /// with calling `JetLu` directly. Fails an implementation where the dispatch condition is
    /// inverted, off-by-one, or where switching backends silently changes the answer.
    #[test]
    fn stage_linear_solve_dispatch_picks_the_right_backend_and_agrees_with_jet_lu() {
        let dim = 1;
        for &n in &[3usize, 4usize] {
            let (w, r0) = sd_diagonally_dominant_system(n, dim);
            let factored = SecondOrderDual::factor_stage(w.clone()).expect("non-singular");
            match (&factored, n) {
                (SecondOrderStageLu::Generic(_), 3) => {}
                (SecondOrderStageLu::Primal(_), 4) => {}
                _ => panic!("dispatch picked the wrong backend for n_phys={n}"),
            }

            let mut via_dispatch = r0.clone();
            SecondOrderDual::solve_stage(&factored, &mut via_dispatch).expect("non-singular");

            let mut via_generic = r0.clone();
            JetLu::factor(w)
                .expect("non-singular")
                .solve_in_place(&mut via_generic);

            for (a, b) in via_dispatch.iter().zip(&via_generic) {
                assert!(
                    (a.value - b.value).abs() < 1e-6,
                    "n_phys={n}: dispatch={a:?} vs generic={b:?}"
                );
            }
        }
    }

    /// Issue #145 phase 3B.1, revised by issue #14: a right-hand side that always returns a
    /// non-finite (NaN) trial state must terminate, not hang or panic, and it terminates where a
    /// step that never passes should, at the minimum step size, with reject budget to spare.
    /// Before issue #14 a NaN norm made the step factor NaN, `dt` NaN, slipped past `dt < min_dt`
    /// and spent the whole budget (`NonlinearSolverDiverged`); a NaN norm now shrinks by 10x.
    #[test]
    fn attempt_jet_step_terminates_at_the_minimum_step_on_persistent_non_finite_trials() {
        let dim = 1;
        let y = vec![HigherOrderDual::constant(1.0, dim)];
        let mut rhs = |_y: &[HigherOrderDual], _t: f64| -> Vec<HigherOrderDual> {
            vec![HigherOrderDual::constant(f64::NAN, dim)]
        };
        let mut rejects_budget = 50usize;
        let mut rejected_attempts = 0u64;
        let err = attempt_jet_step(
            &mut rhs,
            &y,
            0.0,
            1.0,
            1.0,
            1e-8,
            &[1e-10],
            &mut rejects_budget,
            &mut rejected_attempts,
            false,
            &mut Exchanging::over(None),
        )
        .expect_err("persistently non-finite trial state should fail, not hang or panic");
        match err {
            MantraError::OdeSolverFailure { kind, .. } => {
                assert_eq!(kind, OdeSolverFailureKind::MinimumStepSizeReached);
            }
            other => panic!("expected OdeSolverFailure, got {other:?}"),
        }
        // 1 -> 1e-13 < 1e-12 * span in thirteen 10x shrinks.
        assert_eq!(rejected_attempts, 13);
        assert_eq!(rejects_budget, 50 - 13);
    }

    /// Issue #14: one attempt whose trial left the right-hand side's domain is rejected and the
    /// next, shorter one is taken; the step is not lost to a NaN step size.
    #[test]
    fn attempt_jet_step_recovers_from_a_transient_non_finite_trial() {
        let dim = 1;
        let y = vec![HigherOrderDual::constant(1.0, dim)];
        let mut calls = 0usize;
        let mut rhs = |y: &[HigherOrderDual], _t: f64| -> Vec<HigherOrderDual> {
            calls += 1;
            if calls <= 3 {
                vec![HigherOrderDual::constant(f64::NAN, dim)]
            } else {
                vec![y[0].scale(-1.0)]
            }
        };
        let mut rejects_budget = 50usize;
        let mut rejected_attempts = 0u64;
        let step = attempt_jet_step(
            &mut rhs,
            &y,
            0.0,
            1.0,
            1.0,
            1e-6,
            &[1e-10],
            &mut rejects_budget,
            &mut rejected_attempts,
            false,
            &mut Exchanging::over(None),
        )
        .expect("a transient non-finite trial is a rejection, not a failure");
        assert!(rejected_attempts >= 1);
        assert!(step.dt <= 0.1, "dt = {}", step.dt);
        let exact = math::exp(-step.dt);
        assert!((step.y_end[0].value() - exact).abs() < 1e-6);
    }

    /// A diffusing, eliminating line of `n` cells whose last one also reads the first, on jets of
    /// `carrier`: a pattern with fill, row by row what [`JacobianPattern`] lists.
    fn hold_a_line_of_cells<T: StageLinearSolve>(n: usize, seed: impl Fn(f64, usize) -> T) {
        let pattern: Vec<Box<[usize]>> = (0..n)
            .map(|i| {
                let mut row: Vec<usize> = (i.saturating_sub(1)..(i + 2).min(n)).collect();
                if i + 1 == n {
                    row.insert(0, 0);
                }
                row.into()
            })
            .collect();
        let pattern = JacobianPattern::new(pattern.into());
        assert!(pattern.groups.len() <= 4, "{:?}", pattern.groups);
        let (diffusion, vmax, km) = (seed(40.0, 0), seed(0.5, 1), seed(1.0, 2));
        let y: Vec<T> = (0..n)
            .map(|i| diffusion.scale(0.01 * i as f64).add(&vmax))
            .collect();
        for blown_up in [false, true] {
            let mut evaluations = 0;
            let mut rhs = |y: &[T], _: f64| -> Vec<T> {
                evaluations += 1;
                let cell = |i: usize| {
                    let left = y[i.saturating_sub(1)].subtract(&y[i]);
                    let right = y[(i + 1).min(n - 1)].subtract(&y[i]);
                    let flow = diffusion.multiply(&left.add(&right));
                    let lost = vmax.multiply(&y[i]).divide(&km.add(&y[i]));
                    let far = if i + 1 == n {
                        y[0].scale(3.0)
                    } else {
                        flow.scale(0.0)
                    };
                    let rate = flow.subtract(&lost).add(&far);
                    if blown_up && i == 3 {
                        rate.scale(f64::INFINITY)
                    } else {
                        rate
                    }
                };
                (0..n).map(cell).collect()
            };
            let atol = vec![1e-10; n];
            let mut run = |pattern| {
                let (y, stages, norm) = rodas4_jet_stages(
                    &mut rhs,
                    &y,
                    0.0,
                    0.01,
                    1e-8,
                    &atol,
                    false,
                    &mut Exchanging::over(pattern),
                )
                .unwrap();
                let mut bits = vec![norm.to_bits()];
                for jet in y.iter().chain(stages.iter().flatten()) {
                    let mut entries = vec![0.0; T::shape_entries(&jet.flat_shape())];
                    jet.write_entries(&mut entries, &mut Vec::new());
                    bits.extend(entries.iter().map(|entry| {
                        if entry.is_nan() {
                            u64::MAX
                        } else {
                            entry.to_bits()
                        }
                    }));
                }
                bits
            };
            let (dense, sparse) = (run(None), run(Some(&pattern)));
            let differing = dense.iter().zip(&sparse).filter(|(a, b)| a != b).count();
            assert_eq!(differing, 0, "of {} numbers", dense.len());
            if !blown_up {
                assert!(evaluations < 2 * n + 20, "{evaluations} evaluations");
            }
        }
    }

    /// Issue #425: a stage matrix that is exactly singular ends a value-only step by name, dense
    /// and over the pattern, at the first attempt: no shorter step is tried in its place, and no
    /// number is made from it. `y' = 4 y` at a unit step has `I/(gamma h) - J = 4 - 4`, and at
    /// `y = 1` the difference `2^-26` gives that Jacobian exactly.
    #[test]
    fn a_value_step_on_a_singular_stage_matrix_is_refused_by_name() {
        type Value = FirstOrderFixed<0>;
        for n in [1usize, 9] {
            let y = vec![Value::constant(1.0, 0); n];
            let diagonal: Vec<Box<[usize]>> = (0..n).map(|i| vec![i].into()).collect();
            let pattern = JacobianPattern::new(diagonal.into());
            for pattern in [None, Some(&pattern)] {
                let mut rhs = |y: &[Value], _: f64| y.iter().map(|y| y.scale(4.0)).collect();
                let (mut budget, mut rejected) = (50, 0);
                let error = attempt_jet_step(
                    &mut rhs,
                    &y,
                    0.0,
                    1.0,
                    1.0,
                    1e-8,
                    &vec![1e-10; n],
                    &mut budget,
                    &mut rejected,
                    false,
                    &mut Exchanging::over(pattern),
                )
                .expect_err("a singular stage matrix");
                assert!(
                    matches!(
                        error,
                        MantraError::OdeSolverFailure {
                            kind: OdeSolverFailureKind::SingularStageMatrix,
                            ..
                        }
                    ),
                    "{n} states: {error}"
                );
                assert_eq!((budget, rejected), (50, 0));
            }
        }
    }

    /// Issue #165: the structured stage matrix is the dense one's numbers, on every carrier, with
    /// fill and with a right-hand side that is not finite. Fails where a group perturbs two columns
    /// one row reads, where fill is dropped, and where the operations are taken in another order.
    #[test]
    fn a_step_over_the_pattern_is_the_dense_step_bit_for_bit() {
        hold_a_line_of_cells(12, |value, _| FirstOrderFixed::<0>::constant(value, 0));
        hold_a_line_of_cells(12, |value, index| {
            let mut derivatives = vec![0.0; 3];
            derivatives[index] = 1.0;
            ForwardValue { value, derivatives }
        });
        hold_a_line_of_cells(12, |value, index| {
            let mut dual = sd_dual(value, 3);
            dual.gradient[index] = 1.0;
            dual
        });
        hold_a_line_of_cells(12, |value, index| seed(value, 3, index));
    }
}
