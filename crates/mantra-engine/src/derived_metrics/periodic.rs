//! Periodic regimens and steady-state certification (issue #64 stage 3).
//!
//! A regimen repeats one canonical cycle with period `tau`. It is lowered to ordinary `Dose` and
//! `Reset` records at `k * tau + offset`, so routes, lags, infusions, resets and simultaneous-event
//! order are the existing machinery, not a reimplementation. The metrics are then ordinary
//! finite-window primitives over one cycle.
//!
//! # Steady state is a numerical claim
//!
//! * `fixed_cycles { count }` simulates exactly `count` cycles, analyses the last, and is *never*
//!   reported as converged.
//! * `periodic_convergence` compares the **complete component state** (every compartment amount,
//!   in `CompiledComponent::compartment_names` order) just before the first dose of successive
//!   cycles — the same phase — under a declared scaled norm: with tolerances `atol`, `rtol`, the
//!   residual at boundary `k` is `max_i |s_k,i - s_{k-1},i| / (atol + rtol * |s_k,i|)`, and the
//!   state has converged when it is `<= 1` at `consecutive_cycles` successive boundaries. Endpoint
//!   equality alone would be insufficient: a hidden compartment can still be drifting.
//!
//! A kernel whose state includes an absorption dose history that no amount vector captures
//! (transit absorption, absorption-model mammillary, transit-dosed `generic_ode`) has no complete
//! finite state, so `periodic_convergence` is refused for it rather than certified on a partial
//! one; `fixed_cycles` still works. A scenario with a time-varying covariate is a non-periodic
//! driver and is likewise refused for `periodic_convergence`.
//!
//! # Time convention
//!
//! The regimen replaces the scenario's own dosing (an event document that also carries dose or
//! reset records is rejected). The request's window, `value_at_time` times and sample times are
//! relative to the start of the analysed final cycle, and so are the reported times.

use crate::derived_metrics::compute::evaluate_scenario;
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{
    ConvergenceCriterion, MetricOutput, MetricResult, MetricStatus, SensitivityStatus,
    SteadyStateEvidence,
};
use crate::derived_metrics::request::{
    BurnInPolicy, DerivedMetricRequest, MetricKind, PeriodicRegimen, ReferenceSpec, RegimenAction,
    SeriesTransform, TrajectorySpec, Window,
};
use crate::derived_metrics::trajectory::{
    scenario_without_observations, KernelSampler, LevelEffects,
};
use mantra_data::{execution_order, EventKind, EventRecord, SubjectEvents};
use mantra_model::{DecisionSeedLayout, DoseSeedField, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

pub(super) fn validate(regimen: &PeriodicRegimen) -> Result<()> {
    if !(regimen.period.is_finite() && regimen.period > 0.0) {
        return Err(MantraError::Validation(
            "a regimen period must be positive and finite".into(),
        ));
    }
    if regimen.cycle.is_empty() {
        return Err(MantraError::Validation(
            "a regimen cycle needs at least one dose or reset".into(),
        ));
    }
    for action in &regimen.cycle {
        let offset = match action {
            RegimenAction::Dose { offset, .. } | RegimenAction::Reset { offset, .. } => *offset,
        };
        if !(offset.is_finite() && offset >= 0.0 && offset < regimen.period) {
            return Err(MantraError::Validation(format!(
                "regimen action offset {offset} must lie in [0, period = {})",
                regimen.period
            )));
        }
    }
    match &regimen.burn_in {
        BurnInPolicy::FixedCycles { count } => {
            if *count == 0 {
                return Err(MantraError::Validation(
                    "fixed_cycles needs count >= 1".into(),
                ));
            }
        }
        BurnInPolicy::PeriodicConvergence {
            absolute_tolerance,
            relative_tolerance,
            consecutive_cycles,
            maximum_cycles,
        } => {
            if !(absolute_tolerance.is_finite() && *absolute_tolerance > 0.0)
                || !(relative_tolerance.is_finite() && *relative_tolerance >= 0.0)
                || *consecutive_cycles == 0
                || maximum_cycles < consecutive_cycles
            {
                return Err(MantraError::Validation(
                    "periodic_convergence needs a positive finite absolute_tolerance, a \
                     non-negative finite relative_tolerance, consecutive_cycles >= 1 and \
                     maximum_cycles >= consecutive_cycles"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

/// The scenario with `cycles` repetitions of the regimen lowered to ordinary records.
fn lower(
    subject: &SubjectEvents,
    regimen: &PeriodicRegimen,
    cycles: usize,
) -> Result<(SubjectEvents, usize)> {
    let base = scenario_without_observations(subject);
    if base.events.iter().any(|record| {
        matches!(
            record.event,
            EventKind::Dose { .. }
                | EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. }
                | EventKind::InfusionStop { .. }
                | EventKind::Reset { .. }
        )
    }) {
        return Err(MantraError::Validation(format!(
            "subject {} carries dose or reset records, but a periodic regimen replaces the \
             scenario's dosing; remove them from the event document",
            subject.subject.0
        )));
    }
    let first_row = base
        .events
        .iter()
        .map(|record| record.source_row)
        .max()
        .map_or(0, |max| max + 1);
    let mut generated = Vec::with_capacity(cycles * regimen.cycle.len());
    for cycle in 0..cycles {
        for (index, action) in regimen.cycle.iter().enumerate() {
            let (offset, order, event) = match action {
                RegimenAction::Dose {
                    offset,
                    order,
                    administration,
                    amount,
                    rate,
                    duration,
                    lag,
                    bioavailability,
                } => (
                    *offset,
                    *order,
                    EventKind::Dose {
                        administration: *administration,
                        amount: *amount,
                        rate: *rate,
                        duration: *duration,
                        lag: *lag,
                        bioavailability: *bioavailability,
                        tags: Default::default(),
                    },
                ),
                RegimenAction::Reset {
                    offset,
                    order,
                    compartments,
                } => (
                    *offset,
                    *order,
                    EventKind::Reset {
                        compartments: compartments.clone(),
                        assignment: None,
                        steady_state: None,
                    },
                ),
            };
            generated.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                subject: subject.subject.clone(),
                time: cycle as f64 * regimen.period + offset,
                order,
                source_row: first_row + cycle * regimen.cycle.len() + index,
                endpoint: None,
                event,
            });
        }
    }
    // The canonical compiler applies the same dose validation and simultaneous-record rules as an
    // event document, so a malformed cycle fails here exactly as it would there.
    mantra_data::compile_events(&generated)?;
    let mut events = base.events;
    events.extend(generated);
    events.sort_by(execution_order);
    Ok((
        SubjectEvents {
            subject: subject.subject.clone(),
            events,
        },
        first_row,
    ))
}

/// The model with the regimen's decision gradients expanded onto the lowered records (issue #66).
///
/// A lowered record of cycle `k`, action `j` sits at source row `first_row + k * len + j`. Its
/// amount, rate, duration and lag carry action `j`'s own gradient; its time carries
/// `(k - analysed)` times the period's gradient plus the action's offset gradient. The time rate is
/// *relative to the analysed cycle* because every metric is read in the analysed cycle's own frame
/// (`shift_request`): the trajectory is time-translation invariant (no series covariates, checked
/// here), so `y(t0 + s; events at k tau + o)` equals `Y(s; events at (k - analysed) tau + o)` and
/// the derivative of the frame-relative metric is exactly the seeded derivative with those rates.
/// `None` when the model carries no regimen seeds.
fn seeded_for_cycles(
    model: &ExecutableModelPlan,
    regimen: &PeriodicRegimen,
    first_row: usize,
    cycles: usize,
    analysed: usize,
) -> Result<Option<ExecutableModelPlan>> {
    let Some(layout) = model.decision_seeds.as_ref() else {
        return Ok(None);
    };
    let Some(seeds) = layout.regimen.as_ref() else {
        return Ok(None);
    };
    if !model.series_backed_covariates.is_empty()
        || !model.series_backed_categorical_covariates.is_empty()
        || !model.has_covariate_occurred_series.is_empty()
    {
        return Err(MantraError::Unsupported(
            "decision gradients through a periodic regimen need a time-translation-invariant \
             scenario, and a time-varying series covariate is not"
                .into(),
        ));
    }
    let nd = layout.dimension;
    let length = regimen.cycle.len();
    let mut fields = layout.fields.clone();
    for cycle in 0..cycles {
        for index in 0..length {
            let row = first_row + cycle * length + index;
            let mut time = vec![0.0; nd];
            let rate = cycle as f64 - analysed as f64;
            for (t, p) in time.iter_mut().zip(&seeds.period) {
                *t += rate * p;
            }
            for ((action, field), gradient) in &seeds.fields {
                if *action != index {
                    continue;
                }
                if *field == DoseSeedField::Time {
                    for (t, g) in time.iter_mut().zip(gradient) {
                        *t += g;
                    }
                } else {
                    fields.insert((row, *field), gradient.clone());
                }
            }
            if time.iter().any(|t| *t != 0.0) {
                fields.insert((row, DoseSeedField::Time), time);
            }
        }
    }
    Ok(Some(model.with_decision_seeds(DecisionSeedLayout {
        dimension: nd,
        fields,
        regimen: None,
    })))
}

/// One metric's scaled cycle-to-cycle change of its gradient, `max |g_a - g_(a-1)| / (atol + rtol *
/// |g_a|)`, under the burn-in's own tolerances; `None` when either gradient is unavailable.
fn gradient_residual(
    now: &MetricResult,
    before: &MetricResult,
    absolute: f64,
    relative: f64,
) -> Option<f64> {
    let (a, b) = (now.sensitivity.as_ref()?, before.sensitivity.as_ref()?);
    if a.status != SensitivityStatus::Differentiable
        || b.status != SensitivityStatus::Differentiable
        || a.gradient.len() != b.gradient.len()
    {
        return None;
    }
    Some(
        a.gradient
            .iter()
            .zip(&b.gradient)
            .map(|(x, y)| (x - y).abs() / (absolute + relative * x.abs()))
            .fold(0.0_f64, f64::max),
    )
}

/// Replaces each metric's decision gradient by the one of the first cycle `a >= analysed` whose
/// gradient agrees with cycle `a - 1`'s under the burn-in's scaled norm (issue #66). State
/// convergence does not imply gradient convergence — a sensitivity carries a `k * exp(-k t)`
/// factor the state does not — so the analysed cycle's gradient is not taken on trust: it is
/// certified periodic, or a later cycle is used, or (at `maximum_cycles`) it is refused as not
/// steady. Values stay those of the state-converged analysed cycle; only the gradient is advanced.
#[allow(clippy::too_many_arguments)]
fn certify_gradients(
    results: &mut [MetricResult],
    analysed: usize,
    maximum: usize,
    absolute: f64,
    relative: f64,
    cycle_results: &mut dyn FnMut(usize) -> Result<Vec<MetricResult>>,
) -> Result<()> {
    let mut previous = cycle_results(analysed - 1)?;
    let mut pending: Vec<bool> = results
        .iter()
        .map(|r| {
            r.sensitivity
                .as_ref()
                .is_some_and(|s| s.status == SensitivityStatus::Differentiable)
        })
        .collect();
    let mut last: Vec<f64> = vec![f64::INFINITY; results.len()];
    let mut current: Option<Vec<MetricResult>> = None;
    for cycle in analysed..=maximum {
        if !pending.iter().any(|p| *p) {
            break;
        }
        let now = match current.take() {
            Some(now) => now,
            None if cycle == analysed => results.to_vec(),
            None => cycle_results(cycle)?,
        };
        for (index, waiting) in pending.iter_mut().enumerate() {
            if !*waiting {
                continue;
            }
            match gradient_residual(&now[index], &previous[index], absolute, relative) {
                Some(residual) if residual <= 1.0 => {
                    results[index].sensitivity = now[index].sensitivity.clone();
                    *waiting = false;
                }
                Some(residual) => last[index] = residual,
                None => {
                    // Not differentiable in this cycle for its own (typed) reason: report it.
                    results[index].sensitivity = now[index].sensitivity.clone();
                    *waiting = false;
                }
            }
        }
        previous = now;
        if cycle < maximum && pending.iter().any(|p| *p) {
            current = Some(cycle_results(cycle + 1)?);
        }
    }
    for (index, waiting) in pending.iter().enumerate() {
        if *waiting {
            if let Some(sensitivity) = results[index].sensitivity.as_mut() {
                sensitivity.status = SensitivityStatus::NonDifferentiable;
                sensitivity.gradient.clear();
                sensitivity.reason = Some(format!(
                    "the decision gradient had not reached the periodic steady state by cycle \
                     {maximum}: its last cycle-to-cycle change was {:.3} of the burn-in tolerance",
                    last[index]
                ));
            }
        }
    }
    Ok(())
}

fn shift_request(request: &DerivedMetricRequest, t0: f64) -> DerivedMetricRequest {
    let mut shifted = request.clone();
    shifted.trajectory = match &request.trajectory {
        TrajectorySpec::ContinuousPrediction {
            window,
            event_side,
            end_event_side,
        } => TrajectorySpec::ContinuousPrediction {
            window: Window {
                start: window.start + t0,
                end: window.end + t0,
            },
            event_side: *event_side,
            end_event_side: *end_event_side,
        },
        TrajectorySpec::SampledPrediction {
            times,
            interpolation,
            event_side,
        } => TrajectorySpec::SampledPrediction {
            times: times.iter().map(|t| t + t0).collect(),
            interpolation: *interpolation,
            event_side: *event_side,
        },
        // Rejected by request validation before a regimen is ever evaluated.
        TrajectorySpec::ObservedOutcome { .. } => request.trajectory.clone(),
    };
    for metric in &mut shifted.metrics {
        shift_kind(&mut metric.kind, t0);
    }
    // Issue #255: every time a series declares (a reference time, a cumulative origin) moves with
    // the window; a width does not.
    for series in &mut shifted.series {
        match &mut series.transform {
            SeriesTransform::AbsoluteChangeFromReference { reference, .. }
            | SeriesTransform::RelativeChangeFromReference { reference, .. }
            | SeriesTransform::PercentChangeFromReference { reference, .. } => {
                shift_reference(reference, t0)
            }
            SeriesTransform::CumulativeTimeAverage { origin } => *origin += t0,
            SeriesTransform::MovingTimeAverage { .. } => {}
        }
    }
    shifted.regimen = None;
    shifted
}

fn shift_reference(reference: &mut ReferenceSpec, t0: f64) {
    match reference {
        ReferenceSpec::TrajectoryValue { time, .. }
        | ReferenceSpec::ObservedScheduleValue { time } => *time += t0,
        // A covariate is time-invariant; a declared series is refused with a regimen.
        ReferenceSpec::DeclaredCovariate { .. } | ReferenceSpec::DeclaredSeries { .. } => {}
    }
}

/// Moves every absolute time a metric declares by `t0`; durations, widths and thresholds stay.
fn shift_kind(kind: &mut MetricKind, t0: f64) {
    match kind {
        MetricKind::ValueAtTime { time, .. }
        | MetricKind::ConditionAtTime { time, .. }
        | MetricKind::SlopeAtTime { time, .. }
        | MetricKind::ProbabilityOfCondition { time, .. } => *time += t0,
        MetricKind::AnyCondition { times, .. }
        | MetricKind::AllCondition { times, .. }
        | MetricKind::ConditionFraction { times, .. }
        | MetricKind::SeriesValues { times, .. } => times.iter_mut().for_each(|t| *t += t0),
        MetricKind::TimeToCondition {
            origin, horizon, ..
        }
        | MetricKind::RestrictedEventFreeTime {
            origin, horizon, ..
        } => {
            *origin += t0;
            *horizon += t0;
        }
        MetricKind::ChangeFromReferenceAtTime {
            reference, time, ..
        }
        | MetricKind::PercentChangeFromReferenceAtTime {
            reference, time, ..
        } => {
            *time += t0;
            shift_reference(reference, t0);
        }
        _ => {}
    }
}

/// Moves every absolute time in an issue #255 output back by `t0` (an event time is already a
/// time since its origin).
fn unshift_output(output: &mut MetricOutput, t0: f64) {
    match output {
        MetricOutput::Time { time, .. } => *time -= t0,
        MetricOutput::EventTime { origin, .. } => *origin -= t0,
        MetricOutput::TimeSeries { points } => points.iter_mut().for_each(|p| p.time -= t0),
        MetricOutput::Episodes { episodes, .. } => episodes.iter_mut().for_each(|e| {
            e.start -= t0;
            e.end -= t0;
        }),
        MetricOutput::Scalar { .. }
        | MetricOutput::Fraction { .. }
        | MetricOutput::Indicator { .. }
        | MetricOutput::Count { .. } => {}
    }
}

fn unshift(mut results: Vec<MetricResult>, t0: f64) -> Vec<MetricResult> {
    for result in &mut results {
        result.time = result.time.map(|t| t - t0);
        for d in &mut result.certificate.discontinuities_considered {
            *d -= t0;
        }
        if let Some(output) = result.output.as_mut() {
            unshift_output(output, t0);
        }
        if let Some(domain) = result.certificate.series_domain.as_mut() {
            *domain = (domain.0 - t0, domain.1 - t0);
        }
    }
    results
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    levels: &LevelEffects,
    request: &DerivedMetricRequest,
    regimen: &PeriodicRegimen,
    endpoint_index: usize,
    policy: &RuntimePolicy,
) -> Result<(Vec<MetricResult>, SteadyStateEvidence)> {
    validate(regimen)?;
    let period = regimen.period;
    match &regimen.burn_in {
        BurnInPolicy::FixedCycles { count } => {
            let (scenario, first_row) = lower(subject, regimen, *count)?;
            let t0 = (*count - 1) as f64 * period;
            let seeded = seeded_for_cycles(model, regimen, first_row, *count, *count - 1)?;
            let results = unshift(
                evaluate_scenario(
                    seeded.as_ref().unwrap_or(model),
                    &scenario,
                    eta,
                    &shift_request(request, t0),
                    endpoint_index,
                    policy,
                    None,
                    levels,
                )?,
                t0,
            );
            Ok((
                results,
                SteadyStateEvidence {
                    policy: "fixed_cycles".into(),
                    cycles_simulated: *count,
                    analysed_cycle_start: t0,
                    converged: false,
                    criterion: None,
                },
            ))
        }
        BurnInPolicy::PeriodicConvergence {
            absolute_tolerance,
            relative_tolerance,
            consecutive_cycles,
            maximum_cycles,
        } => {
            if !model.series_backed_covariates.is_empty()
                || !model.series_backed_categorical_covariates.is_empty()
                || !model.has_covariate_occurred_series.is_empty()
            {
                return Err(MantraError::Unsupported(
                    "periodic_convergence needs a periodic driver, and a time-varying series \
                     covariate is not periodic; use fixed_cycles for a finite scenario"
                        .into(),
                ));
            }
            let (maximum, consecutive) = (*maximum_cycles, *consecutive_cycles);
            let (scenario, _) = lower(subject, regimen, maximum + 1)?;
            let names = model.kernel.compartment_names();
            let mut sampler = KernelSampler {
                model,
                scenario: &scenario,
                eta,
                solver: policy.generic_ode_solver,
                endpoint: request
                    .target
                    .endpoint("a periodic regimen")?
                    .endpoint
                    .clone(),
                endpoint_index,
                factor: 1.0,
                segments: Vec::new(),
                evaluations: 0,
                track: false,
                phase_cuts: Vec::new(),
                cache: Default::default(),
                levels: levels.clone(),
                horizon: None,
            };
            let points: Vec<(f64, AnalysisProbeSide)> = (0..=maximum)
                .map(|k| (k as f64 * period, AnalysisProbeSide::Before))
                .collect();
            let (_, states, _) = sampler.read_full(&points)?;
            let mut boundaries = Vec::with_capacity(states.len());
            for state in states {
                match state {
                    Some(state) if state.len() == names.len() => boundaries.push(state),
                    _ => {
                        return Err(MantraError::Unsupported(
                            "periodic_convergence needs the complete component state, but this \
                             kernel's state includes an absorption dose history that no \
                             compartment-amount vector captures; use fixed_cycles"
                                .into(),
                        ))
                    }
                }
            }
            let mut history = Vec::with_capacity(maximum);
            let mut consecutive_below = 0;
            let mut converged_at = None;
            for k in 1..=maximum {
                let residual = boundaries[k]
                    .iter()
                    .zip(&boundaries[k - 1])
                    .map(|(now, before)| {
                        (now - before).abs() / (absolute_tolerance + relative_tolerance * now.abs())
                    })
                    .fold(0.0_f64, f64::max);
                history.push(residual);
                if residual <= 1.0 {
                    consecutive_below += 1;
                } else {
                    consecutive_below = 0;
                }
                if converged_at.is_none() && consecutive_below >= consecutive {
                    converged_at = Some(k);
                    break;
                }
            }
            let converged = converged_at.is_some();
            let analysed = converged_at.unwrap_or(maximum);
            let t0 = analysed as f64 * period;
            // Every trajectory read re-simulates the whole scenario, and the analysed cycle only
            // depends on what came before it, so the metrics run on the scenario truncated to the
            // cycles that matter: `maximum_cycles + 1` cycles of burn-in would otherwise be
            // re-integrated on every one of a metric's hundreds of reads (measured: 5 s for one
            // generic_ode realisation).
            let (scenario, first_row) = lower(subject, regimen, analysed + 1)?;
            let seeded = seeded_for_cycles(model, regimen, first_row, analysed + 1, analysed)?;
            let mut results = unshift(
                evaluate_scenario(
                    seeded.as_ref().unwrap_or(model),
                    &scenario,
                    eta,
                    &shift_request(request, t0),
                    endpoint_index,
                    policy,
                    None,
                    levels,
                )?,
                t0,
            );
            if seeded.is_some() && analysed >= 1 && converged {
                let mut cycle_results = |cycle: usize| -> Result<Vec<MetricResult>> {
                    let (scenario, first_row) = lower(subject, regimen, cycle + 1)?;
                    let seeded = seeded_for_cycles(model, regimen, first_row, cycle + 1, cycle)?;
                    let start = cycle as f64 * period;
                    Ok(unshift(
                        evaluate_scenario(
                            seeded.as_ref().unwrap_or(model),
                            &scenario,
                            eta,
                            &shift_request(request, start),
                            endpoint_index,
                            policy,
                            None,
                            levels,
                        )?,
                        start,
                    ))
                };
                certify_gradients(
                    &mut results,
                    analysed,
                    maximum,
                    *absolute_tolerance,
                    *relative_tolerance,
                    &mut cycle_results,
                )?;
            }
            if !converged {
                for result in &mut results {
                    if result.status == MetricStatus::Ok {
                        result.status = MetricStatus::NotConverged;
                        result.certificate.termination_reason = "steady_state_not_reached".into();
                    }
                }
            }
            Ok((
                results,
                SteadyStateEvidence {
                    policy: "periodic_convergence".into(),
                    cycles_simulated: analysed + 1,
                    analysed_cycle_start: t0,
                    converged,
                    criterion: Some(ConvergenceCriterion {
                        norm: "max over compartments of |s_k - s_(k-1)| / (atol + rtol * |s_k|), \
                               the pre-dose state at successive cycle starts"
                            .into(),
                        state_components: names,
                        absolute_tolerance: *absolute_tolerance,
                        relative_tolerance: *relative_tolerance,
                        consecutive_cycles: consecutive,
                        maximum_cycles: maximum,
                        cycles_attempted: history.len(),
                        final_residual: *history.last().unwrap_or(&f64::INFINITY),
                        residual_history: history,
                    }),
                },
            ))
        }
    }
}
