//! The `TrajectoryEvaluator` (issue #64): evaluates one subject's residual-free endpoint
//! trajectory through the compiled kernels' own forward loops and reduces it with the shared metric
//! reducers in [`crate::derived_metrics::primitives`].
//!
//! # No second evaluator
//!
//! A trajectory read is an `EventKind::AnalysisProbe` record injected into the subject's raw event
//! stream (`probe::lower_probes_for_execution`) and answered by the *same* kernel forward loop that
//! answers an observation — [`crate::evaluate_probes`] — so a probe can never drift from a
//! prediction. The subject's own observation-like records are dropped first: a metrics request
//! analyses the *scenario* (doses, resets, covariates), never its sampling schedule.
//!
//! # Discontinuities
//!
//! The window is partitioned at every state-action record of the lowered event stream (bolus and
//! extravascular doses, infusion start/stop, resets) and at every series-covariate breakpoint.
//! Each partition is one [`Segment`]; every refinement stays inside a segment, so no root finder or
//! bracketing search ever straddles a jump. The full list is echoed in each metric's certificate.
//!
//! # Window edges
//!
//! A window edge that coincides with such a boundary must name `event_side` (the answer can
//! differ). `after` at the start and `before` at the end are the ordinary closed-window reading;
//! `before` at the start and `after` at the end add a zero-length point segment so the pre-dose (or
//! post-dose) value is a member of the trajectory.

use crate::derived_metrics::primitives::{self, Extremum, Outcome, Sampler, Segment};
use crate::derived_metrics::probe::{lower_probes_for_execution, AnalysisProbeSide};
use crate::derived_metrics::report::{MetricCertificate, MetricResult, MetricStatus};
use crate::derived_metrics::request::{
    EventSide, MetricKind, MetricSpec, NumericsPolicy, SampleInterpolation, TrajectorySpec,
};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SemanticId};

fn side_of(side: Option<EventSide>) -> Option<AnalysisProbeSide> {
    side.map(|side| match side {
        EventSide::Before => AnalysisProbeSide::Before,
        EventSide::After => AnalysisProbeSide::After,
    })
}

fn side_rank(side: AnalysisProbeSide) -> u8 {
    match side {
        AnalysisProbeSide::Before => 0,
        AnalysisProbeSide::After => 1,
    }
}

/// The subject's scenario: only the records that act on state or on covariates.
pub(crate) fn scenario_without_observations(subject: &SubjectEvents) -> SubjectEvents {
    SubjectEvents {
        subject: subject.subject.clone(),
        events: subject
            .events
            .iter()
            .filter(|record| {
                !matches!(
                    record.event,
                    EventKind::Observation { .. }
                        | EventKind::CensoredObservation { .. }
                        | EventKind::AggregateObservation { .. }
                        | EventKind::MissingObservation
                        | EventKind::ExcludedObservation { .. }
                        | EventKind::OccasionSwitch { .. }
                        | EventKind::AnalysisProbe { .. }
                )
            })
            .cloned()
            .collect(),
    }
}

/// Sorted, de-duplicated times at which the endpoint trajectory may be discontinuous or its
/// dynamics change.
pub(crate) fn discontinuities(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
) -> Result<Vec<f64>> {
    let lowered = mantra_data::lower_doses_for_execution(scenario)?;
    let mut times: Vec<f64> = lowered
        .events
        .iter()
        .filter(|record| {
            matches!(
                record.event,
                EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
                    | EventKind::InfusionStart { .. }
                    | EventKind::InfusionStop { .. }
                    | EventKind::Reset { .. }
            )
        })
        .map(|record| record.time)
        .collect();
    times.extend(
        crate::covariates::merged_series_breakpoints(model, scenario)?
            .iter()
            .map(|breakpoint| breakpoint.time),
    );
    times.extend(
        crate::covariates::merged_categorical_series_breakpoints(model, scenario)?
            .iter()
            .map(|breakpoint| breakpoint.time),
    );
    times.sort_by(f64::total_cmp);
    times.dedup();
    Ok(times)
}

/// Reads the endpoint trajectory through the kernel's forward loop, scaled by the request's
/// explicit `scale.factor` so thresholds and integrals are in the requested output unit.
pub(crate) struct KernelSampler<'a> {
    pub model: &'a ExecutableModelPlan,
    pub scenario: &'a SubjectEvents,
    pub eta: &'a [f64],
    pub solver: GenericOdeSolverPolicy,
    pub endpoint: SemanticId,
    pub endpoint_index: usize,
    pub factor: f64,
    pub segments: Vec<Segment>,
    pub evaluations: usize,
}

impl KernelSampler<'_> {
    /// One batched trajectory read at `(time, side)` points, in the order given.
    pub(crate) fn read(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        Ok(self.read_full(points)?.0)
    }

    /// [`Self::read`] plus each point's complete component state (`None` for a kernel whose state
    /// includes an absorption dose history).
    #[allow(clippy::type_complexity)]
    pub(crate) fn read_full(
        &mut self,
        points: &[(f64, AnalysisProbeSide)],
    ) -> Result<(Vec<f64>, Vec<Option<Vec<f64>>>)> {
        self.evaluations += points.len();
        let mut order: Vec<usize> = (0..points.len()).collect();
        order.sort_by(|&a, &b| {
            points[a]
                .0
                .total_cmp(&points[b].0)
                .then_with(|| side_rank(points[a].1).cmp(&side_rank(points[b].1)))
        });
        let sorted: Vec<(f64, AnalysisProbeSide)> = order.iter().map(|&i| points[i]).collect();
        let with_probes = lower_probes_for_execution(self.scenario, &self.endpoint, &sorted);
        let probes = crate::evaluate_probes(self.model, &with_probes, self.eta, self.solver)?;
        if probes.len() != points.len() {
            return Err(MantraError::Numerical(format!(
                "trajectory evaluation returned {} probe values for {} requested points",
                probes.len(),
                points.len()
            )));
        }
        let mut values = vec![0.0; points.len()];
        let mut states = vec![None; points.len()];
        for (rank, &original) in order.iter().enumerate() {
            if probes[rank].endpoint != self.endpoint_index {
                return Err(MantraError::Numerical(
                    "trajectory probe resolved to a different endpoint than requested".into(),
                ));
            }
            values[original] = self.factor * probes[rank].value;
            states[original] = probes[rank].state.clone();
        }
        Ok((values, states))
    }
}

impl Sampler for KernelSampler<'_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        self.read(points)
    }
    fn evaluations(&self) -> usize {
        self.evaluations
    }
}

/// Partitions a closed window at `cuts` (every discontinuity), adding point segments for the
/// pre-dose start or post-dose end readings.
pub(crate) fn build_segments(
    start: f64,
    end: f64,
    discontinuities: &[f64],
    start_side: Option<EventSide>,
    end_side: Option<EventSide>,
) -> Result<Vec<Segment>> {
    let coincident = |time: f64| discontinuities.contains(&time);
    for (edge, name, side) in [(start, "start", start_side), (end, "end", end_side)] {
        if coincident(edge) && side.is_none() {
            return Err(MantraError::Validation(format!(
                "trajectory window {name} t={edge} coincides with a dose, infusion, reset or \
                 covariate boundary, where the trajectory can differ before and after it; declare \
                 `event_side` (`before` or `after`) explicitly"
            )));
        }
    }
    let (start_side, end_side) = (side_of(start_side), side_of(end_side));
    let mut edges = vec![start];
    edges.extend(
        discontinuities
            .iter()
            .copied()
            .filter(|&time| time > start && time < end),
    );
    edges.push(end);
    let mut segments = Vec::new();
    if coincident(start) && start_side == Some(AnalysisProbeSide::Before) {
        segments.push(Segment {
            start,
            end: start,
            left: AnalysisProbeSide::Before,
            right: AnalysisProbeSide::Before,
        });
    }
    for pair in edges.windows(2) {
        segments.push(Segment {
            start: pair[0],
            end: pair[1],
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::Before,
        });
    }
    if coincident(end) && end_side == Some(AnalysisProbeSide::After) && end > start {
        segments.push(Segment {
            start: end,
            end,
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::After,
        });
    }
    Ok(segments)
}

fn certificate(
    outcome: &Outcome,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> MetricCertificate {
    MetricCertificate {
        evaluations: outcome.effort.evaluations,
        refinements: outcome.effort.refinements,
        estimated_error: outcome.effort.estimated_error,
        tolerance: numerics.absolute_tolerance,
        termination_reason: outcome.effort.reason.into(),
        discontinuities_considered: discontinuities.to_vec(),
    }
}

fn result(
    spec: &MetricSpec,
    outcome: Outcome,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> MetricResult {
    MetricResult {
        id: spec.id.clone(),
        status: outcome.status,
        value: outcome.value,
        time: outcome.time,
        certificate: certificate(&outcome, numerics, discontinuities),
    }
}

/// Continuous-trajectory reduction of every requested metric for one subject.
pub(crate) fn evaluate_continuous(
    sampler: &mut KernelSampler<'_>,
    metrics: &[MetricSpec],
    window: (f64, f64),
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> Result<Vec<MetricResult>> {
    let inside: Vec<f64> = discontinuities
        .iter()
        .copied()
        .filter(|&time| time >= window.0 && time <= window.1)
        .collect();
    let mut results = Vec::with_capacity(metrics.len());
    for spec in metrics {
        let outcome = match &spec.kind {
            MetricKind::Integral => primitives::integral(sampler, numerics)?,
            MetricKind::TimeWeightedAverage => {
                primitives::time_weighted_average(sampler, numerics)?
            }
            MetricKind::Maximum => {
                primitives::extremum(sampler, Extremum::Maximum, None, numerics)?
            }
            MetricKind::Minimum => {
                primitives::extremum(sampler, Extremum::Minimum, None, numerics)?
            }
            MetricKind::TimeOfMaximum { tie } => {
                primitives::extremum(sampler, Extremum::Maximum, Some(*tie), numerics)?
            }
            MetricKind::TimeOfMinimum { tie } => {
                primitives::extremum(sampler, Extremum::Minimum, Some(*tie), numerics)?
            }
            MetricKind::ValueAtTime { time, event_side } => {
                value_at_time(sampler, *time, *event_side, window, &inside)?
            }
            MetricKind::FirstCrossing {
                threshold,
                direction,
            } => primitives::first_crossing(sampler, *threshold, *direction, numerics)?,
            MetricKind::DurationAbove {
                threshold,
                boundary,
            } => primitives::duration(sampler, *threshold, true, *boundary, numerics)?,
            MetricKind::DurationBelow {
                threshold,
                boundary,
            } => primitives::duration(sampler, *threshold, false, *boundary, numerics)?,
        };
        results.push(result(spec, outcome, numerics, &inside));
    }
    Ok(results)
}

fn value_at_time(
    sampler: &mut KernelSampler<'_>,
    time: f64,
    event_side: Option<EventSide>,
    window: (f64, f64),
    discontinuities: &[f64],
) -> Result<Outcome> {
    if !time.is_finite() || time < window.0 || time > window.1 {
        return Err(MantraError::Validation(format!(
            "value_at_time t={time} lies outside the trajectory window [{}, {}]",
            window.0, window.1
        )));
    }
    if discontinuities.contains(&time) && event_side.is_none() {
        return Err(MantraError::Validation(format!(
            "value_at_time t={time} coincides with a dose, infusion, reset or covariate boundary; \
             declare `event_side` (`before` or `after`) explicitly"
        )));
    }
    let side = side_of(event_side).unwrap_or(AnalysisProbeSide::After);
    let before = sampler.evaluations();
    let value = sampler.read(&[(time, side)])?[0];
    let finite = value.is_finite();
    Ok(Outcome {
        status: if finite {
            MetricStatus::Ok
        } else {
            MetricStatus::NonFinite
        },
        value: finite.then_some(value),
        time: None,
        effort: primitives::Effort {
            evaluations: sampler.evaluations() - before,
            refinements: 0,
            estimated_error: None,
            reason: "single_evaluation",
        },
    })
}

/// Sampled-schedule reduction: only the explicit sample times are evaluated, extrema are sample
/// extrema, and integrals/crossings/durations use the declared interpolation rule.
pub(crate) fn evaluate_sampled(
    sampler: &mut KernelSampler<'_>,
    metrics: &[MetricSpec],
    times: &[f64],
    interpolation: SampleInterpolation,
    event_side: Option<EventSide>,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> Result<Vec<MetricResult>> {
    let SampleInterpolation::LinearTrapezoid = interpolation;
    if times.len() < 2
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(MantraError::Validation(
            "sampled_prediction times must be at least two finite, strictly increasing values"
                .into(),
        ));
    }
    if discontinuities.iter().any(|d| times.contains(d)) && event_side.is_none() {
        return Err(MantraError::Validation(
            "a sample time coincides with a dose, infusion, reset or covariate boundary; declare \
             `event_side` (`before` or `after`) explicitly"
                .into(),
        ));
    }
    let side = side_of(event_side).unwrap_or(AnalysisProbeSide::After);
    let before = sampler.evaluations();
    let points: Vec<(f64, AnalysisProbeSide)> = times.iter().map(|&t| (t, side)).collect();
    let values = sampler.read(&points)?;
    let evaluations = sampler.evaluations() - before;
    let samples: Vec<(f64, f64)> = times.iter().copied().zip(values).collect();
    let inside: Vec<f64> = discontinuities
        .iter()
        .copied()
        .filter(|&t| t >= times[0] && t <= times[times.len() - 1])
        .collect();
    let mut results = Vec::with_capacity(metrics.len());
    for spec in metrics {
        let mut outcome = match &spec.kind {
            MetricKind::Integral => primitives::sampled::integral(&samples),
            MetricKind::TimeWeightedAverage => primitives::sampled::time_weighted_average(&samples),
            MetricKind::Maximum => {
                primitives::sampled::extremum(&samples, Extremum::Maximum, None, numerics)
            }
            MetricKind::Minimum => {
                primitives::sampled::extremum(&samples, Extremum::Minimum, None, numerics)
            }
            MetricKind::TimeOfMaximum { tie } => {
                primitives::sampled::extremum(&samples, Extremum::Maximum, Some(*tie), numerics)
            }
            MetricKind::TimeOfMinimum { tie } => {
                primitives::sampled::extremum(&samples, Extremum::Minimum, Some(*tie), numerics)
            }
            MetricKind::ValueAtTime { time, .. } => {
                let Some(sample) = samples.iter().find(|s| s.0 == *time) else {
                    return Err(MantraError::Validation(format!(
                        "value_at_time t={time} is not one of the sampled_prediction times; a \
                         sampled trajectory has no value between its samples"
                    )));
                };
                Outcome {
                    status: MetricStatus::Ok,
                    value: Some(sample.1),
                    time: None,
                    effort: primitives::Effort {
                        evaluations: 0,
                        refinements: 0,
                        estimated_error: None,
                        reason: "sample_value",
                    },
                }
            }
            MetricKind::FirstCrossing {
                threshold,
                direction,
            } => primitives::sampled::first_crossing(&samples, *threshold, *direction, numerics),
            MetricKind::DurationAbove {
                threshold,
                boundary,
            } => primitives::sampled::duration(&samples, *threshold, true, *boundary, numerics),
            MetricKind::DurationBelow {
                threshold,
                boundary,
            } => primitives::sampled::duration(&samples, *threshold, false, *boundary, numerics),
        };
        outcome.effort.evaluations = evaluations;
        results.push(result(spec, outcome, numerics, &inside));
    }
    Ok(results)
}

/// Builds the subject's sampler for a request's trajectory (the segment partition is only
/// meaningful for a continuous trajectory; a sampled one carries none).
pub(crate) fn segments_for(
    trajectory: &TrajectorySpec,
    discontinuities: &[f64],
) -> Result<Vec<Segment>> {
    match trajectory {
        TrajectorySpec::ContinuousPrediction {
            window,
            event_side,
            end_event_side,
        } => {
            if !window.start.is_finite() || !window.end.is_finite() || window.start > window.end {
                return Err(MantraError::Validation(format!(
                    "trajectory window [{}, {}] must be finite with start <= end",
                    window.start, window.end
                )));
            }
            build_segments(
                window.start,
                window.end,
                discontinuities,
                *event_side,
                end_event_side.or(*event_side),
            )
        }
        TrajectorySpec::SampledPrediction { .. } => Ok(Vec::new()),
    }
}
