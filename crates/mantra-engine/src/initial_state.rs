//! Initial compartment amounts and reset handling shared by every kernel (issue #105).
//!
//! A model's `initial_state` is compiled into `ExecutableModelPlan::initial_state` and evaluated by
//! `ExecutableModelPlan::initial_state_forward` at whatever coordinate seeding the calling
//! derivative style already uses for its individual parameters, so a parameter-valued baseline
//! carries exact sensitivities through the same chain rule as every other individual quantity. The
//! helpers here only pick the seeding for each style; kernels consume the resulting
//! `Vec<Option<T>>` (empty = the model declares no baseline; `None` = zero).
//!
//! The baseline is applied at the subject's state start (issue #303), which is event time zero
//! unless the subject declares a `state_start`, and again at every reset. An initial value that
//! reads the event time is evaluated at each of those times, so [`InitialState`] carries one set of
//! amounts per reset as well; otherwise the start's amounts serve every reset unchanged.

use crate::ode;
use mantra_data::{EventKind, EventRecord, SubjectEvents};
use mantra_model::clocks::ClockInstant;
use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, GradingPolicy, HigherOrderDual, SecondOrderDual,
};
use mantra_types::{MantraError, Result};

/// One slot per `CompiledComponent::compartment_names()` entry, or empty when no baseline is
/// declared. `None` means the compartment starts (and resets) at exactly zero.
pub(crate) type InitialAmounts<T> = Vec<Option<T>>;

/// The declared baseline of one subject: its amounts at the state start and, when an initial value
/// reads the event time (issue #303), at each of the subject's resets.
#[derive(Debug, Clone)]
pub(crate) struct InitialState<T> {
    start: InitialAmounts<T>,
    /// The declared initial state where the start is an equilibrium (issue #329, slice 3): what
    /// a reset restores, since the equilibrium is the state start's and not the model's.
    declared: Option<InitialAmounts<T>>,
    resets: Vec<(f64, InitialAmounts<T>)>,
    /// The values of each reset to a declared state assignment (issue #329, slice 3), by time and
    /// assignment id: always evaluated at the reset's own time.
    assigned: Vec<(f64, String, InitialAmounts<T>)>,
    /// The periodic state of each steady-state reset (issue #495), by time and source row.
    steady: Vec<(f64, usize, InitialAmounts<T>)>,
}

impl<T> InitialState<T> {
    /// The baseline evaluated by `evaluate` at `subject`'s state start and, when the model's
    /// initial values read the event time, at each of its reset times.
    pub(crate) fn evaluate(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        mut evaluate: impl FnMut(ClockInstant) -> Result<InitialAmounts<T>>,
    ) -> Result<Self> {
        // Issue #303: an initial value that reads an anchored clock reads it at the instant it is
        // applied, outside any record.
        let clocks = crate::clocks::SubjectClocks::for_initial_state(model, subject)?;
        let (start, declared) = match subject.start_equilibration() {
            Some(equilibrate) => {
                let at = clocks.instant(subject.state_start());
                let declared = evaluate(at.clone())?;
                (
                    evaluate(at.with_equilibration(Some(equilibrate)))?,
                    Some(declared),
                )
            }
            None => (evaluate(clocks.instant(subject.state_start()))?, None),
        };
        let mut resets = Vec::new();
        let mut assigned: Vec<(f64, String, InitialAmounts<T>)> = Vec::new();
        let mut steady = Vec::new();
        for record in &subject.events {
            let EventKind::Reset {
                assignment,
                steady_state,
                ..
            } = &record.event
            else {
                continue;
            };
            if steady_state.is_some() {
                let instant = clocks.instant(record.time);
                let instant = crate::steady_state::at_record(model, subject, record, instant)?;
                steady.push((record.time, record.source_row, evaluate(instant)?));
                continue;
            }
            match assignment {
                Some(id) => {
                    if !assigned
                        .iter()
                        .any(|(time, at, _)| *time == record.time && at == id)
                    {
                        let instant = clocks.instant(record.time).with_assignment(Some(id));
                        assigned.push((record.time, id.clone(), evaluate(instant)?));
                    }
                }
                None if model.initial_state_reads_time()
                    && !resets.iter().any(|(time, _)| *time == record.time) =>
                {
                    resets.push((record.time, evaluate(clocks.instant(record.time))?));
                }
                None => {}
            }
        }
        Ok(Self {
            start,
            declared,
            resets,
            assigned,
            steady,
        })
    }

    /// Amounts that are the same at every time: a baseline that does not read the event time,
    /// or none at all.
    pub(crate) fn constant(start: InitialAmounts<T>) -> Self {
        Self {
            start,
            declared: None,
            resets: Vec::new(),
            assigned: Vec::new(),
            steady: Vec::new(),
        }
    }

    /// The same baseline with every set of amounts passed through `convert` (a change of
    /// derivative carrier).
    pub(crate) fn map<U>(
        self,
        mut convert: impl FnMut(InitialAmounts<T>) -> InitialAmounts<U>,
    ) -> InitialState<U> {
        InitialState {
            start: convert(self.start),
            declared: self.declared.map(&mut convert),
            resets: self
                .resets
                .into_iter()
                .map(|(time, amounts)| (time, convert(amounts)))
                .collect(),
            assigned: self
                .assigned
                .into_iter()
                .map(|(time, id, amounts)| (time, id, convert(amounts)))
                .collect(),
            steady: self
                .steady
                .into_iter()
                .map(|(time, row, amounts)| (time, row, convert(amounts)))
                .collect(),
        }
    }

    /// The amounts the state starts with.
    pub(crate) fn at_start(&self) -> &[Option<T>] {
        &self.start
    }

    /// The amounts the reset `record` evaluates to: [`Self::at_reset`]'s, or the periodic state of
    /// a steady-state reset (issue #495), which [`crate::steady_state::after_reset`] applies.
    pub(crate) fn at_record(&self, record: &EventRecord) -> &[Option<T>] {
        let EventKind::Reset {
            assignment,
            steady_state,
            ..
        } = &record.event
        else {
            unreachable!("only a reset restores a baseline")
        };
        if steady_state.is_none() {
            return self.at_reset(record.time, assignment.as_deref());
        }
        self.steady
            .iter()
            .find(|(at, row, _)| *at == record.time && *row == record.source_row)
            .map(|(_, _, amounts)| amounts.as_slice())
            .expect("every steady-state reset is evaluated for the subject it runs")
    }

    /// The amounts a reset at `time` restores, or, for a reset to a declared state assignment
    /// (issue #329), the assignment's values there (`None` at every state it does not name).
    pub(crate) fn at_reset(&self, time: f64, assignment: Option<&str>) -> &[Option<T>] {
        if let Some(id) = assignment {
            return self
                .assigned
                .iter()
                .find(|(at, assigned, _)| *at == time && assigned == id)
                .map(|(_, _, amounts)| amounts.as_slice())
                .expect("every reset to an assignment is evaluated for the subject it runs");
        }
        if self.resets.is_empty() {
            return self.declared.as_deref().unwrap_or(&self.start);
        }
        self.resets
            .iter()
            .find(|(at, _)| *at == time)
            .map(|(_, amounts)| amounts.as_slice())
            .expect("a time-reading baseline is evaluated at every reset of the subject it runs")
    }
}

/// The declared amount of compartment `index`, or an exact zero carrying no sensitivity.
pub(crate) fn amount_or_zero<T: DualNumber>(
    initial: &[Option<T>],
    index: usize,
    dimension: usize,
) -> T {
    initial
        .get(index)
        .and_then(Option::as_ref)
        .cloned()
        .unwrap_or_else(|| T::constant(0.0, dimension))
}

/// Whether `subject` under `model` has a baseline to evaluate: declared state values, or an
/// equilibrated state start (issue #329, slice 3), which starts at the equilibrium even from a
/// zero declared state, or a steady-state reset (issue #495).
pub(crate) fn needs_baseline(model: &ExecutableModelPlan, subject: &SubjectEvents) -> bool {
    model.declares_state_values()
        || subject.start_equilibration().is_some()
        || subject.has_steady_state_reset()
}

/// Refuses an equilibrated state start (issue #329, slice 3) on a path that does not evaluate
/// one: the checkpointed adjoint, occasion and lumped-occasion plans, model-triggered events and
/// the factored joint pass.
pub(crate) fn refuse_equilibrated_start(subject: &SubjectEvents, path: &str) -> Result<()> {
    if subject.start_equilibration().is_some() {
        return Err(MantraError::Unsupported(format!(
            "subject {}: {path} does not start a subject at an equilibrated state start (issue \
#329): only a single-level generic_ode's forward passes do",
            subject.subject.0
        )));
    }
    Ok(())
}

/// The refusal of a reset to a declared state assignment (issue #329, slice 3) by a path that
/// cannot apply one: a closed-form dose-history kernel, a transit input, the checkpointed adjoint.
pub(crate) fn assignment_refused(path: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "{path} does not apply a reset to a declared state assignment (issue #329): only a \
directly dosed generic_ode's forward passes do"
    ))
}

/// The compartment indices a reset event addresses: every compartment when `named` is empty,
/// otherwise the named ones; for a reset to a declared state assignment (issue #329), the states
/// the assignment names. An unknown name is an explicit error, never a silent no-op.
pub(crate) fn reset_indices(
    model: &ExecutableModelPlan,
    named: &[String],
    assignment: Option<&str>,
) -> Result<Vec<usize>> {
    if let Some(id) = assignment {
        return Ok(model
            .assignment(id)?
            .values
            .iter()
            .map(|value| value.index)
            .collect());
    }
    let names = model.kernel.compartment_names();
    if named.is_empty() {
        return Ok((0..names.len()).collect());
    }
    named
        .iter()
        .map(|name| {
            names
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "reset names compartment {name:?}, which the model's component does not \
declare (addressable: {})",
                        names.join(", ")
                    ))
                })
        })
        .collect()
}

/// Value-only style: constants carrying no derivative (dimension 0), matching `simulate_subject`.
pub(crate) fn value_style(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<InitialState<ForwardValue>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let dimension = model
        .decision_seeds
        .as_ref()
        .map_or(0, |layout| layout.dimension);
    let mut fixed = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                ForwardValue::constant(parameter.value, dimension),
            )
        })
        .collect();
    // The subject's constant covariates, as every other style's seeds carry them.
    model.extend_fixed_with_covariates(&mut fixed);
    let random = model
        .eta_ids
        .iter()
        .cloned()
        .zip(
            eta.iter()
                .map(|value| ForwardValue::constant(*value, dimension)),
        )
        .collect();
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(model, &fixed, &random, dimension, time)
    })
}

/// First-order style over the joint `[fixed_log; eta]` coordinate.
pub(crate) fn first_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<InitialState<ForwardValue>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = ode::seed_fixed_and_random(model, eta);
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(
            model,
            &fixed,
            &random,
            model.fixed_parameter_ids.len() + model.eta_ids.len(),
            time,
        )
    })
}

/// Second-order style over the eta-only coordinate.
pub(crate) fn second_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<InitialState<SecondOrderDual>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = ode::seed_eta_second_order(model, eta);
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(model, &fixed, &random, model.eta_ids.len(), time)
    })
}

/// Second-order style over the joint `[fixed_log; eta]` coordinate.
pub(crate) fn joint_second_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<InitialState<SecondOrderDual>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = ode::seed_joint_second_order(model, eta);
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(
            model,
            &fixed,
            &random,
            model.fixed_parameter_ids.len() + model.eta_ids.len(),
            time,
        )
    })
}

/// Second-order style over the fixed effects at `moved` alone (issue #480).
pub(crate) fn moved_second_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    moved: &[usize],
) -> Result<InitialState<SecondOrderDual>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = model.seed_moved_second_order(eta, moved);
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(model, &fixed, &random, moved.len(), time)
    })
}

/// Group-aware sibling of [`joint_second_order`] (issue #81 axis 1 phase 4b-ii-A): second-order
/// style over the joint `[fixed_log; eta; group]` coordinate.
pub(crate) fn joint_second_order_with_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
) -> Result<InitialState<SecondOrderDual>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = ode::seed_joint_second_order_with_group(model, eta, group);
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(
            model,
            &fixed,
            &random,
            model.fixed_parameter_ids.len() + model.eta_ids.len() + group.len(),
            time,
        )
    })
}

/// Higher-order style over the joint coordinate (plus the optional direction column).
pub(crate) fn joint_higher_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
) -> Result<InitialState<HigherOrderDual>> {
    if !needs_baseline(model, subject) {
        return Ok(InitialState::constant(Vec::new()));
    }
    let (fixed, random) = ode::seed_joint_higher_order_through_directed(
        model,
        eta,
        max_order,
        policy,
        fixed_direction,
    );
    let dimension = model.fixed_parameter_ids.len()
        + model.eta_ids.len()
        + usize::from(fixed_direction.is_some());
    InitialState::evaluate(model, subject, |time| {
        crate::steady_state::baseline(model, &fixed, &random, dimension, time)
    })
}
