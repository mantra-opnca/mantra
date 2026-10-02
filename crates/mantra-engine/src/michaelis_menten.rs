//! Closed-form event-propagation kernel for `StructuralComponent::OneCompartmentMichaelisMenten`
//! (issue #32): a single compartment eliminating by genuinely nonlinear Michaelis-Menten kinetics,
//! promoted from the closed-form oracle `crates/mantra-reference/src/nonlinear_ode.rs` built to
//! validate this kinetics as a `generic_ode` fixture in issue #31.
//!
//! # Math
//!
//! `dA/dt = -Vmax*A/(Km+A)`. Separating variables and integrating gives `Km*ln(A/A0) + (A-A0) =
//! -Vmax*t`; substituting `x = A/Km` turns this into `x*e^x = z`, i.e. `A(t) = Km*W0(z)`, `z =
//! (A0/Km)*exp((A0-Vmax*t)/Km)` — the exact solution (a standard Michaelis-Menten identity), not
//! an approximation. `W0` is the principal branch of the Lambert W function, found here via
//! Halley's method on `w*e^w - z = 0`, generic over `T: DualNumber` — `lambert_w0` below is built
//! purely from `+ - * / exp` (the same primitives `mammillary.rs`'s own `acos`/`cosh`/`sinh`
//! helpers are built from), so it needs no order-specific derivative code at all: running the
//! *same* fixed-point iteration with `T` seeded as `ForwardValue`/`SecondOrderDual`/
//! `HigherOrderDual` differentiates *through* the iteration and gets that order's exact
//! sensitivities "for free", exactly the precedent `mammillary_linear`'s spectral-projector kernel
//! already set for a different closed form.
//!
//! Because the kinetics are autonomous (the right-hand side depends only on the current amount,
//! never on absolute time), arbitrary multi-dose bolus sequences are supported the same way every
//! other kernel in this crate supports them: `propagate` is called once per inter-event segment
//! with `A0` reseeded to the *current* state, and a `BolusDose` event adds directly to that state
//! before the next segment.
//!
//! # Capability boundary
//!
//! - **Infusion/extravascular dosing** has no known general closed form here (a constant zero-
//!   order forcing term breaks the separation-of-variables step above) and is rejected explicitly;
//!   `generic_ode` already covers it numerically.
//! - **Independent-oracle validation only reaches 2nd order.** `lambert_w0` below is generic over
//!   every sensitivity order (see above), so 3rd/4th-order sensitivities exist and are wired
//!   through every dispatch point like any other component, but
//!   `crates/mantra-reference/src/nonlinear_ode.rs`'s hand-derived closed forms — the independent
//!   check every other order here is validated against — stop at the Hessian (its own documented
//!   scope limit, since `log z` is not linear in `log Km`, breaking the "pure exponential of a
//!   linear functional" trick that gives the linear kernels' higher orders free independent
//!   validation, and the only downstream consumer of a Michaelis-Menten Hessian,
//!   `mantra-fit`'s `DampedNewton`, doesn't need higher than that). Hand-deriving genuinely new
//!   `d3W/dz3`/`d4W/dz4` closed forms to close this gap is deferred; see
//!   `validation/michaelis_menten/README.md`. `tests::lambert_w0_higher_order_derivatives_are_
//!   converged_not_just_the_value` below is the regression evidence this module has instead: it
//!   confirms 3rd/4th-order output stops changing as the (fixed, un-early-exited) iteration count
//!   grows, which is necessary but not sufficient for correctness — a converged-but-wrong iterate
//!   would pass it too, unlike a genuinely independent oracle.

use crate::{Prediction, PredictionRecordState};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{CompiledComponent, DualNumber, ExecutableModelPlan};
use mantra_types::{MantraError, Result};

/// Number of Halley iterations `lambert_w0` always runs, deliberately with **no early exit**
/// (unlike `mantra_reference::nonlinear_ode::lambert_w0`'s `f64`-only, early-exiting version):
/// early-exiting on the *value*'s convergence risks leaving a `DualNumber`'s derivative entries
/// under-converged, since deriving through a fixed-point iteration only recovers the true implicit
/// derivative once the iteration itself has converged at that order too. Halley's method is
/// cubically convergent, so this many iterations converges every order tested here (see
/// `tests::lambert_w0_higher_order_derivatives_are_converged_not_just_the_value`) with wide margin.
const HALLEY_ITERATIONS: usize = 15;

/// Lambert W, principal branch (`W0`), via Halley's method on `w*e^w - z = 0`, generic over
/// `T: DualNumber` — see module doc comment. Domain: `z >= 0` only (this kernel's `z` is always
/// positive for `A0, Km, Vmax > 0`, `t >= 0`), matching
/// `mantra_reference::nonlinear_ode::lambert_w0`'s own documented domain restriction.
fn lambert_w0<T: DualNumber>(z: &T) -> Result<T> {
    let dimension = z.dimension();
    let one = T::constant(1.0, dimension);
    let two = T::constant(2.0, dimension);
    // Seed: Winitzki's global approximation (accurate to a few percent for every z >= 0) —
    // independently re-derived in mantra_reference::nonlinear_ode::lambert_w0's doc comment.
    let l1 = one.add(z).log()?;
    let l2 = one.add(&l1).log()?;
    let mut w = l1.multiply(&one.subtract(&l2.divide(&two.add(&l1))));
    for _ in 0..HALLEY_ITERATIONS {
        let ew = w.exp();
        let wew = w.multiply(&ew);
        let f = wew.subtract(z);
        let denom = ew
            .multiply(&w.add(&one))
            .subtract(&w.add(&two).multiply(&f).divide(&w.scale(2.0).add(&two)));
        w = w.subtract(&f.divide(&denom));
    }
    Ok(w)
}

/// Advances a Michaelis-Menten-eliminating compartment's amount by `dt`, reseeding from `a0` (the
/// autonomous-ODE property that makes arbitrary multi-dose chaining just "propagate, then add the
/// next dose" — see module doc comment). Returns `a0` unchanged when `dt == 0.0`, or when nothing
/// has been dosed yet (`a0.value() <= 0.0`, avoiding `log(0)`/`log(negative)`).
///
/// An exactly-zero `a0` that `carries_sensitivity` (a parameter-valued baseline, issue #105) is not
/// short-circuited: `A = Km*W0(z)` is analytic at `A0 = 0` (`W0(z) = z - z^2 + ...`, so
/// `dA/dA0 = exp(-Vmax*t/Km)` there), and returning `a0` would drop that derivative. `z` is then
/// formed without `log`, as `(A0/Km)*exp((A0 - Vmax*dt)/Km)`.
#[cfg(test)]
fn propagate<T: DualNumber>(
    a0: &T,
    vmax: &T,
    km: &T,
    dt: f64,
    carries_sensitivity: bool,
) -> Result<T> {
    propagate_elapsed(
        a0,
        vmax,
        km,
        &crate::dose_events::Elapsed::Fixed(dt),
        carries_sensitivity,
    )
}

/// `propagate` over an elapsed time that may carry its own derivative (a model-sourced dose lag
/// or infusion duration, issue #99).
fn propagate_elapsed<T: DualNumber>(
    a0: &T,
    vmax: &T,
    km: &T,
    elapsed: &crate::dose_events::Elapsed<T>,
    carries_sensitivity: bool,
) -> Result<T> {
    if elapsed.is_exactly_zero() || a0.value() < 0.0 || (a0.value() == 0.0 && !carries_sensitivity)
    {
        return Ok(a0.clone());
    }
    let elapsed_over_km = a0.subtract(&elapsed.times(vmax)).divide(km);
    let z = if a0.value() == 0.0 {
        a0.divide(km).multiply(&elapsed_over_km.exp())
    } else {
        a0.log()?.subtract(&km.log()?).add(&elapsed_over_km).exp()
    };
    let w = lambert_w0(&z)?;
    Ok(km.multiply(&w))
}

/// The `one_compartment_michaelis_menten` analogue of `crate::simulate_subject_forward`: the same
/// event-loop shape (bolus dosing, five observation-like event kinds all reading
/// `central / volume`), generic over `T: DualNumber` so every sensitivity order reuses this one
/// function. Bolus-only: `ExtravascularDose`/`InfusionStart`/`InfusionStop` are rejected
/// explicitly (see module doc comment's Capability boundary).
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    vmax: T,
    km: T,
    volume: T,
    initial: &[Option<T>],
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    // Issue #64 stage 1: see `crate::simulate_subject_forward`'s doc comment on this parameter.
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_forward_with_occasion(
        model,
        subject,
        vmax,
        km,
        volume,
        initial,
        dose_context,
        probes,
        None,
    )
}

/// [`simulate_subject_forward`] that can also run under occasion and period draws (issue #100):
/// with `occasion` set, `vmax`/`km`/`volume`/`initial` are replaced by the drive's own seeds for
/// the (occasion group, period group) in force, reseeded at every boundary after the outgoing
/// interval has been integrated under the outgoing parameters.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward_with_occasion<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mut vmax: T,
    mut km: T,
    mut volume: T,
    initial: &[Option<T>],
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, (T, T, T)>>,
) -> Result<Vec<(Prediction, T)>> {
    match &model.kernel {
        CompiledComponent::OneCompartmentMichaelisMenten(_) => {}
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::GenericOde(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => {
            return Err(MantraError::Unsupported(
                "michaelis_menten::simulate_subject_forward requires a \
one_compartment_michaelis_menten component"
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
        (vmax, km, volume) = (drive.params)(active.0, active.1, &Default::default())?;
        initial_store = (drive.baseline)(active.0, active.1)?;
        initial = &initial_store;
    }
    let dimension = vmax.dimension();
    // A parameter-valued baseline carries sensitivity even when its value is exactly 0 (same slot
    // on every reset), so `propagate` must not treat that zero as a derivative-free empty state.
    let carries_sensitivity = model.initial_state.iter().any(|entry| {
        entry.index == 0
            && matches!(
                entry.source,
                mantra_model::InitialValueSource::Individual { .. }
            )
    });
    // Single compartment `central` (issue #105).
    let mut central = crate::initial_state::amount_or_zero(initial, 0, dimension);
    let mut time = crate::dose_events::EventTime::<T>::fixed(0.0);
    let mut predictions = Vec::new();
    // A model with `dose_values` resolves each dose against the pre-dose amount (issue #99).
    while let Some((step, group, period)) = source.pop()? {
        let elapsed = time.until(&step.time)?;
        if !elapsed.is_exactly_zero() {
            central = propagate_elapsed(&central, &vmax, &km, &elapsed, carries_sensitivity)?;
        }
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; reseed
            // parameters and baseline for the incoming one.
            active = (group, period);
            if let Some(drive) = occasion.as_mut() {
                (vmax, km, volume) = (drive.params)(group, period, &Default::default())?;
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
                            "extravascular dose used with a one_compartment_michaelis_menten component (bolus-only)".into(),
                        ));
                    }
                    crate::dose_events::Action::InfusionStart { .. }
                    | crate::dose_events::Action::InfusionStop { .. } => {
                        return Err(MantraError::Validation(
                            "infusion dose used with a one_compartment_michaelis_menten component (bolus-only)".into(),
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
                    "extravascular_dose event used with a one_compartment_michaelis_menten \
component (bolus-only; declare depots on a mammillary_linear component or use generic_ode \
instead)"
                        .into(),
                ));
            }
            EventKind::InfusionStart { .. } | EventKind::InfusionStop { .. } => {
                return Err(MantraError::Validation(
                    "infusion event used with a one_compartment_michaelis_menten component \
(bolus-only — infusion into a Michaelis-Menten-eliminating compartment has no known general \
closed form; use generic_ode instead)"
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

/// Splits a `*_michaelis_menten_values`-family result (see
/// `ExecutableModelPlan::michaelis_menten_values`'s doc comment for the fixed field order) into
/// `(vmax, km, volume)`.
pub(crate) fn unpack<T>(mut values: Vec<T>) -> (T, T, T) {
    let volume = values.pop().expect("expected 3 michaelis_menten values");
    let km = values.pop().expect("expected 3 michaelis_menten values");
    let vmax = values.pop().expect("expected 3 michaelis_menten values");
    (vmax, km, volume)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{ForwardValue, HigherOrderDual, SecondOrderDual};

    fn value(x: f64) -> ForwardValue {
        ForwardValue::constant(x, 0)
    }

    #[test]
    fn lambert_w0_matches_known_values() {
        assert!(lambert_w0(&value(0.0)).unwrap().value().abs() < 1e-14);
        assert!((lambert_w0(&value(std::f64::consts::E)).unwrap().value() - 1.0).abs() < 1e-13);
        // The omega constant: W(1) = Omega ~= 0.5671432904097838.
        assert!((lambert_w0(&value(1.0)).unwrap().value() - 0.567_143_290_409_783_8).abs() < 1e-13);
    }

    #[test]
    fn lambert_w0_round_trips_over_a_wide_range() {
        for &z in &[1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 1e3, 1e6, 1e12] {
            let w = lambert_w0(&value(z)).unwrap().value();
            let reconstructed = w * w.exp();
            let scale = z.abs().max(1.0);
            assert!(
                (reconstructed - z).abs() / scale < 1e-10,
                "z={z}: w={w}, w*e^w={reconstructed}"
            );
        }
    }

    /// Cross-checks `propagate`'s value against `mantra_reference::nonlinear_ode`'s independent
    /// closed-form oracle (the same one issue #31 validated `GenericOde` against) — this module's
    /// production kernel and that oracle share the mathematical identity `A(t)=Km*W0(z)` (there is
    /// only one exact solution) but reach it via different code paths (Halley's method run
    /// directly here vs. `mantra_reference`'s own independent Halley implementation), so this is a
    /// fast regression check, not a substitute for the full independent-oracle validation example
    /// (`crates/mantra-engine/examples/michaelis_menten_independent_oracle_validation.rs`).
    #[test]
    fn propagate_matches_independent_reference_oracle() {
        let (a0, km, vmax, t) = (100.0, 80.0, 40.0, 2.0);
        let production = propagate(&value(a0), &value(vmax), &value(km), t, false)
            .unwrap()
            .value();
        let oracle = mantra_reference::nonlinear_ode::michaelis_menten_state(vmax, km, a0, t);
        assert!((production - oracle).abs() / oracle < 1e-12);
    }

    #[test]
    fn propagate_returns_a0_unchanged_before_any_dose() {
        let result = propagate(&value(0.0), &value(40.0), &value(80.0), 5.0, false).unwrap();
        assert_eq!(result.value(), 0.0);
    }

    /// A parameter-valued baseline of exactly 0 still has `dA/dA0 = exp(-Vmax*t/Km)` and
    /// `d2A/dA0^2 = 2*(c - c^2)/Km` (`c = exp(-Vmax*t/Km)`, from `W0(z) = z - z^2 + ...`); the
    /// zero short-circuit would return `a0` itself (derivative 1, second derivative 0).
    #[test]
    fn propagate_carries_the_sensitivity_of_a_zero_valued_parameter_baseline() {
        let (vmax, km, t) = (40.0, 80.0, 3.0);
        let a0 = SecondOrderDual {
            value: 0.0,
            gradient: vec![1.0],
            hessian: mantra_model::FlatSquare::from_flat(1, vec![0.0]),
        };
        let constant = |x: f64| SecondOrderDual::constant(x, 1);
        let result = propagate(&a0, &constant(vmax), &constant(km), t, true).unwrap();
        let c = (-vmax * t / km).exp();
        assert_eq!(result.value(), 0.0);
        assert!(
            (result.gradient[0] - c).abs() < 1e-12,
            "{}",
            result.gradient[0]
        );
        let expected_second = 2.0 * (c - c * c) / km;
        assert!(
            (result.hessian[0][0] - expected_second).abs() < 1e-10,
            "{} vs {expected_second}",
            result.hessian[0][0]
        );
        // Continuous with the log-form path just above zero.
        let tiny = SecondOrderDual {
            value: 1e-9,
            gradient: vec![1.0],
            hessian: mantra_model::FlatSquare::from_flat(1, vec![0.0]),
        };
        let above = propagate(&tiny, &constant(vmax), &constant(km), t, true).unwrap();
        assert!((above.gradient[0] - result.gradient[0]).abs() < 1e-8);
        // Without the flag (literal/undeclared baseline) the exact-zero state stays a constant.
        let flagless = propagate(&a0, &constant(vmax), &constant(km), t, false).unwrap();
        assert_eq!(flagless.gradient[0], 1.0);
    }

    #[test]
    fn propagate_at_zero_elapsed_time_returns_a0() {
        let result = propagate(&value(100.0), &value(40.0), &value(80.0), 0.0, false).unwrap();
        assert_eq!(result.value(), 100.0);
    }

    #[test]
    fn propagate_state_is_positive_and_monotonically_decreasing() {
        let (km, vmax) = (80.0, 40.0);
        let mut previous = 100.0;
        let mut a0 = value(previous);
        for &dt in &[0.5, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
            a0 = propagate(&a0, &value(vmax), &value(km), dt, false).unwrap();
            assert!(
                a0.value() > 0.0 && a0.value() < previous,
                "dt={dt}: a={} previous={previous}",
                a0.value()
            );
            previous = a0.value();
        }
    }

    /// Confirms 3rd/4th-order sensitivities are *converged* (stop changing as the un-early-exited
    /// Halley iteration count grows) — necessary regression evidence given this module's
    /// documented gap (no independent oracle reaches these orders). Not sufficient on its own: a
    /// converged-but-wrong iterate would pass this too; see module doc comment.
    #[test]
    fn lambert_w0_higher_order_derivatives_are_converged_not_just_the_value() {
        let dimension = 1;
        let mut z = HigherOrderDual::constant(2.0, dimension);
        z.d1[0] = 1.0;
        z.d2[0][0] = 1.0;
        z.d3[[0, 0, 0]] = 1.0;
        z.d4[[0, 0, 0, 0]] = 1.0;

        let fewer = lambert_w0_with_iterations(&z, 8);
        let more = lambert_w0_with_iterations(&z, HALLEY_ITERATIONS);
        assert!((fewer.d3[[0, 0, 0]] - more.d3[[0, 0, 0]]).abs() < 1e-10);
        assert!((fewer.d4[[0, 0, 0, 0]] - more.d4[[0, 0, 0, 0]]).abs() < 1e-9);
    }

    /// Test-only variant of `lambert_w0` with a caller-supplied iteration count, to compare
    /// convergence at two different counts.
    fn lambert_w0_with_iterations(z: &HigherOrderDual, iterations: usize) -> HigherOrderDual {
        let dimension = z.dimension();
        let one = HigherOrderDual::constant(1.0, dimension);
        let two = HigherOrderDual::constant(2.0, dimension);
        let l1 = one.add(z).log().unwrap();
        let l2 = one.add(&l1).log().unwrap();
        let mut w = l1.multiply(&one.subtract(&l2.divide(&two.add(&l1))));
        for _ in 0..iterations {
            let ew = w.exp();
            let wew = w.multiply(&ew);
            let f = wew.subtract(z);
            let denom = ew
                .multiply(&w.add(&one))
                .subtract(&w.add(&two).multiply(&f).divide(&w.scale(2.0).add(&two)));
            w = w.subtract(&f.divide(&denom));
        }
        w
    }
}
