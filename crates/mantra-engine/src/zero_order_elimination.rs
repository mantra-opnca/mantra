//! Closed-form event-propagation kernel for
//! `StructuralComponent::OneCompartmentZeroOrderElimination` (issue #63, a follow-up to issue
//! #32's Michaelis-Menten promotion): a single compartment eliminating at a constant,
//! amount-independent rate, `dA/dt = -K0`.
//!
//! # Math
//!
//! Integrating `dA/dt = -K0` directly gives `A(t) = A0 - K0*t` — trivial, unlike
//! `michaelis_menten.rs`'s nonlinear kinetics. The entire difficulty is that, unlike first-order
//! or Michaelis-Menten elimination (both of which only approach zero asymptotically as `t ->
//! infinity`), zero-order elimination reaches exactly zero in finite time (`t* = A0/K0`) and must
//! stay there: the naive formula goes negative past `t*`, which is unphysical. The exact solution
//! is therefore `A(t) = max(A0 - K0*t, 0)`.
//!
//! # The clamp's derivative behavior
//!
//! `propagate` below evaluates that `max` via `DualNumber::max`, i.e. the *same* generic
//! branch-selection convention `crates/mantra-model/src/higher_order_dual.rs` already
//! established and unit-tests at the grammar level (`min_max_select_the_correct_branch_and_
//! average_at_an_exact_tie`): whichever operand has the larger *value* is returned wholesale,
//! full derivative tensor and all, and the two operands are averaged entrywise at an exact tie.
//! This is not merely "reused by analogy" — it is the mathematically correct answer here:
//!
//! - **Away from the tie** (`A0 - K0*t != 0`), one operand is a smooth function of the
//!   parameters and the other (`0`) is a true constant; `max` selects whichever is larger at the
//!   *current* parameter values, and since the elimination time `t*(K0, A0)` moves continuously
//!   with the parameters, a sufficiently small parameter perturbation cannot flip which side of
//!   `t*` the observation time `t` falls on. So the selected branch's derivative genuinely *is*
//!   the local derivative of `A(t)` in a neighborhood of the current parameters — not a
//!   one-sided approximation. In particular, for `t` strictly past the current `t*`, every
//!   derivative of `A` is *exactly* zero (the `0` branch's own derivative), matching the physical
//!   fact that the compartment stays empty under small perturbations, not a numerical artifact of
//!   clamping a near-zero negative value to zero.
//! - **At the exact tie** (`t == t*` to the last bit), the one-sided derivatives from below
//!   (`-K0`, `-t`, ... w.r.t. `K0`) and from above (`0`) genuinely disagree — a real kink, not a
//!   removable one. Averaging the two branches is the same convention already established and
//!   tested for every other `min`/`max` use in the grammar, so this component introduces no new
//!   tie-breaking rule.
//!
//! # Multi-dose chaining, including revival after depletion
//!
//! Because the kinetics are autonomous, arbitrary multi-dose bolus sequences are supported the
//! same way every other kernel in this crate supports them: `propagate` is called once per
//! inter-event segment with `A0` reseeded to the *current* state, and a `BolusDose` event adds
//! directly to that state before the next segment — see `michaelis_menten.rs`'s module doc
//! comment for the same pattern. This composes correctly with the clamp with no extra
//! bookkeeping: once a segment's `propagate` call returns the *exact* `T::constant(0.0, _)` (the
//! zero branch, not merely a value close to zero), every subsequent segment starting from that
//! state also selects the zero branch until a new dose adds a positive amount back in — so a
//! later dose correctly "revives" the compartment (fresh sensitivities from that dose onward),
//! and the elimination history *before* the compartment last hit zero correctly has no bearing on
//! sensitivities after the revival, exactly as the physics requires.
//!
//! # Capability boundary
//!
//! IV-bolus dosing only, for the same reason as `michaelis_menten.rs`: infusion/extravascular
//! dosing into this kinetics has no closed form derived here; `generic_ode` covers it numerically.

use crate::{Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan};
use mantra_types::{MantraError, Result};

/// Advances a zero-order-eliminating compartment's amount by `dt`, clamping at zero — see module
/// doc comment for why `DualNumber::max` against a true zero constant is exact, not approximate,
/// at every sensitivity order.
#[cfg(test)]
fn propagate<T: DualNumber>(a0: &T, k0: &T, dt: f64) -> T {
    propagate_elapsed(a0, k0, &crate::dose_events::Elapsed::Fixed(dt))
}

/// `propagate` over an elapsed time that may carry its own derivative (a model-sourced dose lag
/// or infusion duration, issue #99).
fn propagate_elapsed<T: DualNumber>(a0: &T, k0: &T, elapsed: &crate::dose_events::Elapsed<T>) -> T {
    if elapsed.is_exactly_zero() {
        return a0.clone();
    }
    let zero = T::constant(0.0, a0.dimension());
    let depleted = a0.subtract(&elapsed.times(k0));
    depleted.max(&zero)
}

/// The `one_compartment_zero_order_elimination` analogue of
/// `crate::simulate_subject_forward`/`michaelis_menten::simulate_subject_forward`: the same
/// event-loop shape (bolus dosing, five observation-like event kinds all reading
/// `central / volume`), generic over `T: DualNumber` so every sensitivity order reuses this one
/// function. Bolus-only: `ExtravascularDose`/`InfusionStart`/`InfusionStop` are rejected
/// explicitly (see module doc comment's Capability boundary).
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    k0: T,
    volume: T,
    initial: &[Option<T>],
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    // Issue #64 stage 1: see `crate::simulate_subject_forward`'s doc comment on this parameter.
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_forward_with_occasion(
        model,
        subject,
        k0,
        volume,
        initial,
        dose_context,
        probes,
        None,
    )
}

/// [`simulate_subject_forward`] that can also run under occasion and period draws (issue #100):
/// with `occasion` set, `k0`/`volume`/`initial` are replaced by the drive's own seeds for the
/// (occasion group, period group) in force, reseeded at every boundary after the outgoing
/// interval has been integrated under the outgoing parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward_with_occasion<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mut k0: T,
    mut volume: T,
    initial: &[Option<T>],
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, (T, T)>>,
) -> Result<Vec<(Prediction, T)>> {
    match &model.kernel {
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {}
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::GenericOde(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "zero_order_elimination::simulate_subject_forward requires a \
one_compartment_zero_order_elimination component"
                    .into(),
            ))
        }
    }
    let mut initial_store;
    let mut initial = initial;
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let mut source = crate::occasions::KernelEvents::new(
        model,
        &events,
        subject,
        dose_context,
        occasion.as_deref(),
    )?;
    let mut active = source.first_keys()?;
    if let Some(drive) = occasion.as_mut() {
        (k0, volume) = (drive.params)(active.0, active.1, &Default::default())?;
        initial_store = (drive.baseline)(active.0, active.1)?;
        initial = &initial_store;
    }
    let dimension = k0.dimension();
    // Single compartment `central` (issue #105).
    let mut central = crate::initial_state::amount_or_zero(initial, 0, dimension);
    let mut time = crate::dose_events::EventTime::<T>::fixed(0.0);
    let mut predictions = Vec::new();
    // A model with `dose_values` resolves each dose against the pre-dose amount (issue #99).
    while let Some((step, group, period)) = source.pop()? {
        let elapsed = time.until(&step.time)?;
        if !elapsed.is_exactly_zero() {
            central = propagate_elapsed(&central, &k0, &elapsed);
        }
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; reseed
            // parameters and baseline for the incoming one.
            active = (group, period);
            if let Some(drive) = occasion.as_mut() {
                (k0, volume) = (drive.params)(group, period, &Default::default())?;
                initial_store = (drive.baseline)(group, period)?;
                initial = &initial_store;
            }
        }
        time = step.time.clone();
        let contexts: &[Option<crate::dose_events::DoseContext<T>>] =
            occasion.as_ref().map_or(&[], |drive| &drive.contexts[..]);
        let Some(slot) = source.settle(group, contexts, step.slot, &step.time, &mut || {
            std::collections::BTreeMap::from([(
                mantra_model::SemanticId("central".into()),
                central.clone(),
            )])
        })?
        else {
            continue;
        };
        let record = match slot {
            crate::dose_events::Slot::Action(action) => {
                match action {
                    crate::dose_events::Action::Bolus { amount } => {
                        central = central.add(&amount);
                    }
                    crate::dose_events::Action::Extravascular { .. } => {
                        return Err(MantraError::Validation(
                            "extravascular dose used with a one_compartment_zero_order_elimination component (bolus-only)".into(),
                        ));
                    }
                    crate::dose_events::Action::InfusionStart { .. }
                    | crate::dose_events::Action::InfusionStop { .. } => {
                        return Err(MantraError::Validation(
                            "infusion dose used with a one_compartment_zero_order_elimination component (bolus-only)".into(),
                        ));
                    }
                }
                continue;
            }
            crate::dose_events::Slot::Record(record) => record,
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are settled before the record match")
            }
        };
        match record.event {
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below.
            EventKind::AnalysisProbe { side } => {
                let ratio = central.divide(&volume);
                if let Some(sink) = probes.as_mut() {
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: None,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: ratio.value(),
                        gradient: ratio.gradient_vector(),
                        side,
                        state: Some(vec![central.value()]),
                    });
                }
            }
            EventKind::Reset { ref compartments } => {
                for _ in crate::initial_state::reset_indices(model, compartments)? {
                    central = crate::initial_state::amount_or_zero(initial, 0, dimension);
                }
            }
            EventKind::BolusDose { amount } => {
                central = central.add(&T::constant(amount, dimension));
            }
            EventKind::ExtravascularDose { .. } => {
                return Err(MantraError::Validation(
                    "extravascular_dose event used with a one_compartment_zero_order_elimination \
component (bolus-only; declare depots on a mammillary_linear component or use generic_ode \
instead)"
                        .into(),
                ));
            }
            EventKind::InfusionStart { .. } | EventKind::InfusionStop { .. } => {
                return Err(MantraError::Validation(
                    "infusion event used with a one_compartment_zero_order_elimination component \
(bolus-only — infusion into a zero-order-eliminating compartment has no closed form derived \
here; use generic_ode instead)"
                        .into(),
                ));
            }
            EventKind::Observation { value } => {
                let ratio = central.divide(&volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(value),
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            EventKind::CensoredObservation { lloq, uloq, .. } => {
                let ratio = central.divide(&volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq,
                        uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => {
                let ratio = central.divide(&volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Aggregate,
                        observation: value,
                        lloq,
                        uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            EventKind::MissingObservation => {
                let ratio = central.divide(&volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            EventKind::ExcludedObservation { value, ref reason } => {
                let ratio = central.divide(&volume);
                predictions.push((
                    Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: value,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: Some(reason.clone()),
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
        }
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// Splits a `*_zero_order_elimination_values`-family result (see
/// `ExecutableModelPlan::zero_order_elimination_values`'s doc comment for the fixed field order)
/// into `(k0, volume)`.
pub(crate) fn unpack<T>(mut values: Vec<T>) -> (T, T) {
    let volume = values
        .pop()
        .expect("expected 2 zero_order_elimination values");
    let k0 = values
        .pop()
        .expect("expected 2 zero_order_elimination values");
    (k0, volume)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{ForwardValue, HigherOrderDual};

    fn value(x: f64) -> ForwardValue {
        ForwardValue::constant(x, 0)
    }

    #[test]
    fn propagate_matches_the_linear_formula_before_depletion() {
        let a = propagate(&value(100.0), &value(20.0), 2.0);
        assert!((a.value() - 60.0).abs() < 1e-12);
    }

    #[test]
    fn propagate_clamps_at_exactly_zero_after_depletion() {
        // t* = 100/20 = 5; well past that, the naive formula would go negative.
        let a = propagate(&value(100.0), &value(20.0), 8.0);
        assert_eq!(a.value(), 0.0);
    }

    #[test]
    fn propagate_at_zero_elapsed_time_returns_a0() {
        let a = propagate(&value(100.0), &value(20.0), 0.0);
        assert_eq!(a.value(), 100.0);
    }

    #[test]
    fn propagate_is_continuous_across_the_elimination_time() {
        let (a0, k0) = (100.0, 20.0);
        let t_star = a0 / k0;
        let just_before = propagate(&value(a0), &value(k0), t_star - 1e-6);
        let just_after = propagate(&value(a0), &value(k0), t_star + 1e-6);
        assert!(just_before.value() > 0.0 && just_before.value() < 1e-4);
        assert_eq!(just_after.value(), 0.0);
    }

    /// The derivative-behavior claim in the module doc comment: past the elimination time, dA/dK0
    /// is exactly zero (the zero branch's own derivative), not merely small.
    #[test]
    fn derivative_is_exactly_zero_past_the_elimination_time() {
        let dimension = 1;
        let mut k0 = ForwardValue::constant(20.0, dimension);
        k0.derivatives[0] = 1.0;
        let a0 = ForwardValue::constant(100.0, dimension);
        let t_star = 100.0 / 20.0;

        let after = propagate(&a0, &k0, t_star + 1.0);
        assert_eq!(after.value(), 0.0);
        assert_eq!(after.derivatives[0], 0.0);
    }

    /// Before the elimination time, dA/dK0 matches the direct closed-form derivative of
    /// `A0 - K0*t`, i.e. `-t`.
    #[test]
    fn derivative_matches_the_linear_formula_before_depletion() {
        let dimension = 1;
        let mut k0 = ForwardValue::constant(20.0, dimension);
        k0.derivatives[0] = 1.0;
        let a0 = ForwardValue::constant(100.0, dimension);
        let t = 2.0;

        let a = propagate(&a0, &k0, t);
        assert!((a.derivatives[0] - (-t)).abs() < 1e-12);
    }

    /// A later dose revives the compartment after it hit exactly zero: sensitivities after the
    /// revival depend only on the revival dose and elapsed time since it, not on the pre-depletion
    /// history — the multi-dose claim in the module doc comment.
    #[test]
    fn a_later_dose_revives_the_compartment_with_fresh_sensitivities() {
        let dimension = 1;
        let mut k0 = ForwardValue::constant(20.0, dimension);
        k0.derivatives[0] = 1.0;

        // First dose of 100, well past its own elimination time (t*=5) by t=10: hits exact zero.
        let dose1 = ForwardValue::constant(100.0, dimension);
        let depleted = propagate(&dose1, &k0, 10.0);
        assert_eq!(depleted.value(), 0.0);
        assert_eq!(depleted.derivatives[0], 0.0);

        // Revival dose of 40 (a plain data constant, no K0-sensitivity of its own) added on top.
        let revived = depleted.add(&ForwardValue::constant(40.0, dimension));
        assert_eq!(revived.value(), 40.0);
        assert_eq!(revived.derivatives[0], 0.0);

        // 1 time unit after the revival dose: matches the direct closed-form derivative -t=-1,
        // exactly as if the compartment had never been dosed before.
        let a = propagate(&revived, &k0, 1.0);
        assert!((a.value() - 20.0).abs() < 1e-12);
        assert!((a.derivatives[0] - (-1.0)).abs() < 1e-12);
    }

    /// Regression evidence that every sensitivity order (not just first/second, which are
    /// independently oracle-validated in
    /// `crates/mantra-engine/examples/zero_order_elimination_independent_oracle_validation.rs`)
    /// stays finite and well-behaved across the clamp boundary — a `HigherOrderDual` carries d1
    /// through d4, all of which must select the same branch consistently.
    #[test]
    fn higher_order_derivatives_are_finite_and_zero_past_depletion() {
        let dimension = 1;
        let mut k0 = HigherOrderDual::constant(20.0, dimension);
        k0.d1[0] = 1.0;
        let a0 = HigherOrderDual::constant(100.0, dimension);

        let after = propagate(&a0, &k0, 100.0);
        assert_eq!(after.value, 0.0);
        assert_eq!(after.d1[0], 0.0);
        assert_eq!(after.d2[0][0], 0.0);
        assert_eq!(after.d3[[0, 0, 0]], 0.0);
        assert_eq!(after.d4[[0, 0, 0, 0]], 0.0);
        assert!(after.is_finite());
    }
}
