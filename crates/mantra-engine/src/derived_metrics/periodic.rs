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
    ConvergenceCriterion, MetricResult, MetricStatus, SteadyStateEvidence,
};
use crate::derived_metrics::request::{
    BurnInPolicy, DerivedMetricRequest, MetricKind, PeriodicRegimen, RegimenAction, TrajectorySpec,
    Window,
};
use crate::derived_metrics::trajectory::{scenario_without_observations, KernelSampler};
use mantra_data::{execution_order, EventKind, EventRecord, SubjectEvents};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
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
) -> Result<SubjectEvents> {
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
                    },
                ),
            };
            generated.push(EventRecord {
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
    Ok(SubjectEvents {
        subject: subject.subject.clone(),
        events,
    })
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
        if let MetricKind::ValueAtTime { time, .. } = &mut metric.kind {
            *time += t0;
        }
    }
    shifted.regimen = None;
    shifted
}

fn unshift(mut results: Vec<MetricResult>, t0: f64) -> Vec<MetricResult> {
    for result in &mut results {
        result.time = result.time.map(|t| t - t0);
        for d in &mut result.certificate.discontinuities_considered {
            *d -= t0;
        }
    }
    results
}

pub(super) fn evaluate(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    regimen: &PeriodicRegimen,
    endpoint_index: usize,
    policy: &RuntimePolicy,
) -> Result<(Vec<MetricResult>, SteadyStateEvidence)> {
    validate(regimen)?;
    let period = regimen.period;
    match &regimen.burn_in {
        BurnInPolicy::FixedCycles { count } => {
            let scenario = lower(subject, regimen, *count)?;
            let t0 = (*count - 1) as f64 * period;
            let results = unshift(
                evaluate_scenario(
                    model,
                    &scenario,
                    eta,
                    &shift_request(request, t0),
                    endpoint_index,
                    policy,
                    None,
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
            let scenario = lower(subject, regimen, maximum + 1)?;
            let names = model.kernel.compartment_names();
            let mut sampler = KernelSampler {
                model,
                scenario: &scenario,
                eta,
                solver: policy.generic_ode_solver,
                endpoint: request.target.endpoint.clone(),
                endpoint_index,
                factor: 1.0,
                segments: Vec::new(),
                evaluations: 0,
                track: false,
                phase_cuts: Vec::new(),
                cache: Default::default(),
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
            let scenario = lower(subject, regimen, analysed + 1)?;
            let mut results = unshift(
                evaluate_scenario(
                    model,
                    &scenario,
                    eta,
                    &shift_request(request, t0),
                    endpoint_index,
                    policy,
                    None,
                )?,
                t0,
            );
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
