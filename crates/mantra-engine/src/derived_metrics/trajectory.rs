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
//! bracketing search ever straddles a jump. So is every record at which another occasion's or
//! period's effects come into force, and every event the model's own rules generate, whose times
//! the solve itself gives (issue #512). The full list is echoed in each metric's certificate.
//!
//! # Window edges
//!
//! A window edge that coincides with such a boundary must name `event_side` (the answer can
//! differ). `after` at the start and `before` at the end are the ordinary closed-window reading;
//! `before` at the start and `after` at the end add a zero-length point segment so the pre-dose (or
//! post-dose) value is a member of the trajectory.

use crate::derived_metrics::extended::{self, is_extended, SampledInputs};
use crate::derived_metrics::primitives::{self, Extremum, Outcome, Sampler, Segment};
use crate::derived_metrics::probability::{ProbabilityContext, TailSource};
use crate::derived_metrics::probe::{lower_probes_for_execution, AnalysisProbeSide};
use crate::derived_metrics::report::{MetricCertificate, MetricResult, MetricStatus};
use crate::derived_metrics::request::{
    CensoringPolicy, EventSide, IntegrationMethod, MetricKind, MetricSpec, NumericsPolicy,
    ObservationCensoring, SampleInterpolation, SeriesSpec, TrajectorySpec,
};
use crate::derived_metrics::series::{self, Bounded, SampledContext, SampledSeries, SeriesBank};
use crate::occasions::{SubjectOccasionSchedule, SubjectPeriodSchedule};
use crate::rng::KeyedRng;
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SemanticId};

use crate::derived_metrics::series::side_of;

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
                !is_observation_like(&record.event)
                    && !matches!(
                        record.event,
                        EventKind::OccasionSwitch { .. } | EventKind::AnalysisProbe { .. }
                    )
            })
            .cloned()
            .collect(),
    }
}

/// The occasion schedule that says which effects are in force at each record, with the period
/// schedule nested in it: an occasion block's own, or a lumped declaration's. `None` for a plan
/// with neither.
pub(crate) fn schedules_of(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Option<(SubjectOccasionSchedule, Option<SubjectPeriodSchedule>)>> {
    if model.occasion_block.is_some() {
        return crate::occasions::build_subject_schedules_with_period(model, subject).map(Some);
    }
    match model.iov_lumped.first() {
        Some(declaration) => crate::iov_lumped::resolve_iov_lumped_schedule(declaration, subject)
            .map(|schedule| Some((schedule, None))),
        None => Ok(None),
    }
}

/// The scenario a metric of `subject` runs on: its records without its observations, which act on
/// no state. Where the effects change by occasion the subject's own records are all kept (issue
/// #512): occasions are numbered from them, and one occasion's effects give way to the next at the
/// first record of it that a kernel executes, which may be an observation. They are kept too where
/// the model has event rules, which run to the last record and refuse a tie with any.
pub(crate) fn scenario_of<'a>(
    model: &ExecutableModelPlan,
    subject: &'a SubjectEvents,
) -> std::borrow::Cow<'a, SubjectEvents> {
    if model.occasion_block.is_some()
        || !model.iov_lumped.is_empty()
        || !model.model_events.is_empty()
    {
        std::borrow::Cow::Borrowed(subject)
    } else {
        std::borrow::Cow::Owned(scenario_without_observations(subject))
    }
}

fn is_observation_like(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
    )
}

/// The times at which another occasion's or period's effects come into force: the trajectory can
/// jump there (a volume) or turn (a clearance), whether or not a dose is given (issue #512).
fn effect_switches(model: &ExecutableModelPlan, scenario: &SubjectEvents) -> Result<Vec<f64>> {
    let Some((schedule, periods)) = schedules_of(model, scenario)? else {
        return Ok(Vec::new());
    };
    let stream = crate::occasions::grouped_execution_stream(model, scenario, &schedule)?;
    let periods = crate::occasions::period_groups_for_stream(&stream, scenario, periods.as_ref())?;
    let pairs: Vec<(usize, usize)> = stream.groups.iter().copied().zip(periods).collect();
    Ok(pairs
        .windows(2)
        .zip(&stream.events.events[1..])
        .filter(|(pair, _)| pair[0] != pair[1])
        .map(|(_, record)| record.time)
        .collect())
}

/// Sorted, de-duplicated times at which the endpoint trajectory may be discontinuous or its
/// dynamics change.
pub(crate) fn discontinuities(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
) -> Result<Vec<f64>> {
    let lowered = crate::dose_events::lowered_events(scenario)?;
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
    times.extend(effect_switches(model, scenario)?);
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
    /// Decision-sensitivity mode (issue #66 stage 3): the model is decision-seeded, every read
    /// also returns the gradient of the (scaled) trajectory with respect to the decision
    /// coordinates, memoised per `(time, side)` so that the reducers run once per gradient
    /// component without re-running the kernel at nodes they share.
    pub track: bool,
    /// Times at which an absorption-model response changes dynamics without an event (lags and
    /// zero-order phase ends, issue #66): its value is continuous there but a moved dose's
    /// sensitivity jumps, so a read *at* one is nudged one ulp to the side the probe asks for.
    /// Empty outside `track` mode.
    pub phase_cuts: Vec<f64>,
    pub cache: std::collections::HashMap<(u64, u8), (f64, Vec<f64>)>,
    /// The effects at every other level (issues #237, #512): a read runs the loop that owns the
    /// plan's latent structure, each probe under the effects an observation of it would have.
    pub levels: LevelEffects,
    /// On a model with event rules, the last time the request reads (issue #512). Rules run to
    /// the last record or read, so every read carries one here: the same events at the same times,
    /// whichever points a refinement asks for.
    pub horizon: Option<f64>,
}

/// The last time `trajectory` is read at, where `model` has event rules.
pub(crate) fn event_horizon(
    model: &ExecutableModelPlan,
    trajectory: &TrajectorySpec,
) -> Option<f64> {
    if model.model_events.is_empty() {
        return None;
    }
    match trajectory {
        TrajectorySpec::ContinuousPrediction { window, .. } => Some(window.end),
        TrajectorySpec::SampledPrediction { times, .. }
        | TrajectorySpec::ObservedOutcome { times, .. } => times.iter().copied().reduce(f64::max),
    }
}

/// The times of the events `model`'s rules generate for `scenario` at these effects, up to the
/// last record or `horizon` and any known to follow it (issue #512). They are what the solve that
/// answers a read resolves, never a second resolution.
pub(crate) fn generated_instants(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
    levels: &LevelEffects,
    solver: GenericOdeSolverPolicy,
    horizon: Option<f64>,
) -> Result<Vec<f64>> {
    let (Some(horizon), Some(endpoint)) = (horizon, model.endpoints.first()) else {
        return Ok(Vec::new());
    };
    let mut sampler = KernelSampler {
        model,
        scenario,
        eta,
        solver,
        endpoint: endpoint.id.clone(),
        endpoint_index: 0,
        factor: 1.0,
        segments: Vec::new(),
        evaluations: 0,
        track: false,
        phase_cuts: Vec::new(),
        cache: Default::default(),
        levels: levels.clone(),
        horizon: Some(horizon),
    };
    let (read, generated) =
        crate::model_events::capturing(|| sampler.read(&[(horizon, AnalysisProbeSide::After)]));
    read?;
    let (events, _) = generated.ok_or_else(|| {
        MantraError::Numerical(format!(
            "subject {}: the solve resolved no schedule of the model's event rules",
            scenario.subject.0
        ))
    })?;
    Ok(events
        .into_iter()
        .filter(|event| event.status != crate::model_events::GeneratedStatus::Cancelled)
        .map(|event| event.time)
        .collect())
}

/// The random effects above and below the subject level at one realisation (issue #512), as the
/// structured evaluators take them. Empty on a plan with subject-level effects alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LevelEffects {
    /// `[eta; kappa per occasion group; period effects per period group]`, `Some` exactly where
    /// the plan has an occasion block.
    pub occasion: Option<Vec<f64>>,
    /// The effects of the subject's own group at every tier, in the group chain's order.
    pub group: Vec<f64>,
}

impl KernelSampler<'_> {
    /// [`Self::read`] with each point's decision gradient; only valid in `track` mode.
    pub(crate) fn read_tracked(
        &mut self,
        points: &[(f64, AnalysisProbeSide)],
    ) -> Result<Vec<(f64, Vec<f64>)>> {
        let key = |point: &(f64, AnalysisProbeSide)| (point.0.to_bits(), side_rank(point.1));
        let missing: Vec<(f64, AnalysisProbeSide)> = points
            .iter()
            .filter(|point| !self.cache.contains_key(&key(point)))
            .copied()
            .collect();
        if !missing.is_empty() {
            let (values, _, gradients) = self.read_full(&missing)?;
            for ((point, value), gradient) in missing.iter().zip(values).zip(gradients) {
                self.cache.insert(key(point), (value, gradient));
            }
        }
        Ok(points
            .iter()
            .map(|point| self.cache[&key(point)].clone())
            .collect())
    }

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
    ) -> Result<(Vec<f64>, Vec<Option<Vec<f64>>>, Vec<Vec<f64>>)> {
        self.evaluations += points.len();
        let mut order: Vec<usize> = (0..points.len()).collect();
        order.sort_by(|&a, &b| {
            points[a]
                .0
                .total_cmp(&points[b].0)
                .then_with(|| side_rank(points[a].1).cmp(&side_rank(points[b].1)))
        });
        let sorted: Vec<(f64, AnalysisProbeSide)> = order.iter().map(|&i| points[i]).collect();
        let nudged: Vec<(f64, AnalysisProbeSide)> = sorted
            .iter()
            .map(|&(time, side)| {
                if self.phase_cuts.contains(&time) {
                    let toward = match side {
                        AnalysisProbeSide::After => f64::INFINITY,
                        AnalysisProbeSide::Before => f64::NEG_INFINITY,
                    };
                    (next_toward(time, toward), side)
                } else {
                    (time, side)
                }
            })
            .collect();
        let probes = self.probe_points(&nudged)?;
        if probes.len() != points.len() {
            return Err(MantraError::Numerical(format!(
                "trajectory evaluation returned {} probe values for {} requested points",
                probes.len(),
                points.len()
            )));
        }
        let mut values = vec![0.0; points.len()];
        let mut states = vec![None; points.len()];
        let mut gradients = vec![Vec::new(); points.len()];
        for (rank, &original) in order.iter().enumerate() {
            if probes[rank].endpoint != self.endpoint_index {
                return Err(MantraError::Numerical(
                    "trajectory probe resolved to a different endpoint than requested".into(),
                ));
            }
            values[original] = self.factor * probes[rank].value;
            states[original] = probes[rank].state.clone();
            gradients[original] = probes[rank]
                .gradient
                .iter()
                .map(|g| self.factor * g)
                .collect();
        }
        Ok((values, states, gradients))
    }

    /// The kernel's own answers to probes at `points` (sorted by time and side), one per point.
    fn probe_points(
        &self,
        points: &[(f64, AnalysisProbeSide)],
    ) -> Result<Vec<crate::derived_metrics::probe::TrajectoryPoint>> {
        let beyond = self
            .horizon
            .filter(|horizon| points.last().is_none_or(|last| last.0 < *horizon));
        if let Some(horizon) = beyond {
            let mut extended = points.to_vec();
            extended.push((horizon, AnalysisProbeSide::After));
            let mut probes = self.probe_points(&extended)?;
            probes.truncate(points.len());
            return Ok(probes);
        }
        let with_probes = lower_probes_for_execution(self.scenario, &self.endpoint, points);
        if !self.levels.group.is_empty() && self.levels.occasion.is_none() {
            return Ok(crate::evaluate_probes_with_group(
                self.model,
                &with_probes,
                self.eta,
                &self.levels.group,
                self.solver,
            )?
            .0);
        }
        if !self.model.iov_lumped.is_empty() {
            let bound = crate::covariates::bind_subject_covariates(self.model, &with_probes)?;
            return Ok(crate::iov_lumped::evaluate_probes_iov_lumped(
                bound.as_ref().unwrap_or(self.model),
                &with_probes,
                self.eta,
            )?
            .0);
        }
        let probes = match &self.levels.occasion {
            None => crate::evaluate_probes(self.model, &with_probes, self.eta, self.solver)?,
            Some(latent) => {
                // The schedules are built from the probe-bearing subject, whose loop reads each
                // probe under the effects in force there.
                let (schedule, period_schedule) =
                    crate::occasions::build_subject_schedules_with_period(
                        self.model,
                        &with_probes,
                    )?;
                let mut probes = Vec::new();
                crate::occasion_execution::simulate_subject_occasion_aware_probing(
                    self.model,
                    &with_probes,
                    &schedule,
                    period_schedule.as_ref(),
                    latent,
                    &self.levels.group,
                    self.solver,
                    Some(&mut probes),
                )?;
                probes
            }
        };
        Ok(probes)
    }
}

impl KernelSampler<'_> {
    /// `∫` of the (scaled) endpoint trajectory over the positive-length span of the window, from
    /// diffsol's output integration instead of probe refinement (issue #64 stage 4). The window is
    /// the union of the sampler's segments; its two edges are injected as probe records so every
    /// solver segment lies wholly inside or outside it. `evaluations` counts integrated segments
    /// and the certificate carries no error estimate (diffsol does not expose one).
    pub(crate) fn output_integral(&mut self, numerics: &NumericsPolicy) -> Result<Outcome> {
        let spans: Vec<&Segment> = self
            .segments
            .iter()
            .filter(|segment| segment.length() > 0.0)
            .collect();
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
            return Ok(primitives::empty_window_outcome("empty_window"));
        };
        let (start, end) = (first.start, last.end);
        let with_probes = lower_probes_for_execution(
            self.scenario,
            &self.endpoint,
            &[
                (start, AnalysisProbeSide::After),
                (end, AnalysisProbeSide::Before),
            ],
        );
        let mut window = crate::ode::WindowIntegral {
            endpoint: self.endpoint_index,
            start,
            end,
            absolute_tolerance: numerics.absolute_tolerance,
            relative_tolerance: numerics.relative_tolerance,
            value: 0.0,
            segments: 0,
        };
        // The value is diffsol's own output integral of the unseeded trajectory. A decision-seeded
        // plan carries a gradient block this integrator has no use for (the decision gradient of
        // the same integral is the adaptive quadrature of each gradient component, `Tracked`), so
        // the value run strips the seeds and is bitwise the value an unseeded request reports.
        let unseeded;
        let model = if self.model.decision_seeds.is_some() {
            let mut plain = self.model.clone();
            plain.decision_seeds = None;
            unseeded = plain;
            &unseeded
        } else {
            self.model
        };
        crate::evaluate_ode_window_integral(
            model,
            &with_probes,
            self.eta,
            self.solver,
            &mut window,
        )?;
        self.evaluations += window.segments;
        Ok(Outcome::new(
            MetricStatus::Ok,
            Some(self.factor * window.value),
            None,
            primitives::Effort {
                evaluations: window.segments,
                refinements: 0,
                estimated_error: None,
                reason: "ode_output_integral",
            },
        ))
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
        censored_samples: None,
        non_positive_samples: None,
        detection: None,
        series_domain: None,
        tail: None,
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
        output: extended::output_of(&outcome, &spec.kind),
        value: outcome.value,
        time: outcome.time,
        certificate: certificate(&outcome, numerics, discontinuities),
        sensitivity: None,
    }
}

/// Continuous-trajectory reduction of every requested metric for one subject.
pub(crate) fn evaluate_continuous(
    sampler: &mut KernelSampler<'_>,
    metrics: &[MetricSpec],
    series_specs: &[SeriesSpec],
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
    // Issue #255: one series bank per realisation, built on the first metric that needs it.
    let mut bank: Option<SeriesBank> = None;
    for spec in metrics {
        let scenario = sampler.scenario;
        let track = sampler.track;
        let probability = probability_context(sampler, spec)?;
        let output_integral = matches!(
            numerics.integration_method,
            IntegrationMethod::OdeOutputIntegral
        );
        let (mut metric, outcome) = reduce_metric(
            sampler,
            spec,
            series_specs,
            &mut bank,
            window,
            numerics,
            discontinuities,
            &inside,
            scenario,
            probability.as_ref(),
            output_integral,
        )?;
        if track {
            metric.sensitivity = Some(if is_extended(spec) {
                crate::derived_metrics::sensitivity::extended_continuous(
                    sampler,
                    spec,
                    &metric,
                    series_specs,
                    numerics,
                    &inside,
                    window,
                    probability.as_ref(),
                )?
            } else {
                crate::derived_metrics::sensitivity::continuous(
                    sampler,
                    &spec.kind,
                    outcome
                        .as_ref()
                        .expect("a v1 metric keeps the outcome it was built from"),
                    numerics,
                    &inside,
                    window,
                )?
            });
        }
        results.push(metric);
    }
    Ok(results)
}

/// One continuous-trajectory metric of `sampler` over `window`: the one algorithm behind a
/// `mantra metrics` report (issues #64 and #255) and a model's processed value (issue #317),
/// whatever reads the trajectory. `output_integral` routes an `integral` or
/// `time_weighted_average` through the kernel's own output integration (a `KernelSampler`'s,
/// issue #64 stage 4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_metric(
    sampler: &mut dyn ReduceSampler,
    spec: &MetricSpec,
    series_specs: &[SeriesSpec],
    bank: &mut Option<SeriesBank>,
    window: (f64, f64),
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
    inside: &[f64],
    scenario: &SubjectEvents,
    probability: Option<&ProbabilityContext>,
    output_integral: bool,
) -> Result<(MetricResult, Option<Outcome>)> {
    if is_extended(spec) {
        if bank.is_none() {
            *bank = Some(SeriesBank::build(
                series_specs,
                sampler.as_sampler(),
                window,
                discontinuities,
                scenario,
                numerics,
            )?);
        }
        return Ok((
            extended::continuous_metric(
                bank.as_mut().expect("built above"),
                sampler.as_sampler(),
                spec,
                numerics,
                window,
                scenario,
                probability,
            )?,
            None,
        ));
    }
    if matches!(spec.kind, MetricKind::IntegralToInfinity) {
        return integral_to_infinity(
            sampler,
            spec,
            window,
            numerics,
            discontinuities,
            inside,
            output_integral,
        );
    }
    let outcome = match &spec.kind {
        MetricKind::Integral if output_integral => sampler.output_integral(numerics)?,
        MetricKind::Integral => primitives::integral(sampler.as_sampler(), numerics)?,
        MetricKind::TimeWeightedAverage if output_integral => {
            let length: f64 = sampler
                .as_sampler()
                .segments()
                .iter()
                .map(Segment::length)
                .sum();
            let mut outcome = sampler.output_integral(numerics)?;
            if length > 0.0 {
                outcome.value = outcome.value.map(|value| value / length);
            }
            outcome
        }
        MetricKind::TimeWeightedAverage => {
            primitives::time_weighted_average(sampler.as_sampler(), numerics)?
        }
        MetricKind::Maximum => {
            primitives::extremum(sampler.as_sampler(), Extremum::Maximum, None, numerics)?
        }
        MetricKind::Minimum => {
            primitives::extremum(sampler.as_sampler(), Extremum::Minimum, None, numerics)?
        }
        MetricKind::TimeOfMaximum { tie } => primitives::extremum(
            sampler.as_sampler(),
            Extremum::Maximum,
            Some(*tie),
            numerics,
        )?,
        MetricKind::TimeOfMinimum { tie } => primitives::extremum(
            sampler.as_sampler(),
            Extremum::Minimum,
            Some(*tie),
            numerics,
        )?,
        MetricKind::ValueAtTime { time, event_side } => {
            value_at_time(sampler.as_sampler(), *time, *event_side, window, inside)?
        }
        MetricKind::FirstCrossing {
            threshold,
            direction,
        } => primitives::first_crossing(sampler.as_sampler(), *threshold, *direction, numerics)?,
        MetricKind::DurationAbove {
            threshold,
            boundary,
        } => primitives::duration(sampler.as_sampler(), *threshold, true, *boundary, numerics)?,
        MetricKind::DurationBelow {
            threshold,
            boundary,
        } => primitives::duration(sampler.as_sampler(), *threshold, false, *boundary, numerics)?,
        _ => unreachable!("issue #255 kinds are evaluated by `extended`"),
    };
    Ok((
        result(spec, outcome.clone(), numerics, inside),
        Some(outcome),
    ))
}

/// `integral_to_infinity` (issue #237): the window's integral plus the certified tail after its
/// end, or a `tail_not_certified` status naming why, never the finite integral alone.
fn integral_to_infinity(
    sampler: &mut dyn ReduceSampler,
    spec: &MetricSpec,
    window: (f64, f64),
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
    inside: &[f64],
    output_integral: bool,
) -> Result<(MetricResult, Option<Outcome>)> {
    let mut outcome = if output_integral {
        sampler.output_integral(numerics)?
    } else {
        primitives::integral(sampler.as_sampler(), numerics)?
    };
    let refuse = |mut outcome: Outcome, reason: String| -> (MetricResult, Option<Outcome>) {
        outcome.status = MetricStatus::TailNotCertified;
        outcome.value = None;
        let mut metric = result(spec, outcome.clone(), numerics, inside);
        metric.output = None;
        metric.certificate.termination_reason = reason;
        (metric, Some(outcome))
    };
    let Some(finite) = outcome.value.filter(|_| outcome.status == MetricStatus::Ok) else {
        return Ok((
            result(spec, outcome.clone(), numerics, inside),
            Some(outcome),
        ));
    };
    if let Some(later) = discontinuities.iter().find(|time| **time > window.1) {
        return Ok(refuse(
            outcome,
            format!(
                "a state action or covariate change at {later} follows the window end {}: the \
                 system after the window is not time-invariant",
                window.1
            ),
        ));
    }
    let Some((generator, state)) = sampler.linear_system_at(window.1)? else {
        return Ok(refuse(
            outcome,
            "the kernel exposes no linear system at the window end".into(),
        ));
    };
    match crate::derived_metrics::tail::certify(&generator, &state, window.1, finite) {
        Ok(certificate) => {
            outcome.value = Some(finite + certificate.tail);
            let mut metric = result(spec, outcome.clone(), numerics, inside);
            metric.certificate.tail = Some(certificate);
            Ok((metric, Some(outcome)))
        }
        Err(reason) => Ok(refuse(outcome, reason)),
    }
}

/// A sampler the shared reducer reads: any [`Sampler`], and the kernel's own output integral
/// where one exists.
pub(crate) trait ReduceSampler {
    fn as_sampler(&mut self) -> &mut dyn Sampler;
    fn output_integral(&mut self, numerics: &NumericsPolicy) -> Result<Outcome>;
    /// The linear system the kernel propagates just after `time` and its state there (issue
    /// #237), `None` where the kernel is not linear in its state.
    fn linear_system_at(
        &mut self,
        time: f64,
    ) -> Result<Option<(crate::derived_metrics::probe::LinearGenerator, Vec<f64>)>>;
}

impl ReduceSampler for KernelSampler<'_> {
    fn as_sampler(&mut self) -> &mut dyn Sampler {
        self
    }
    fn output_integral(&mut self, numerics: &NumericsPolicy) -> Result<Outcome> {
        KernelSampler::output_integral(self, numerics)
    }
    fn linear_system_at(
        &mut self,
        time: f64,
    ) -> Result<Option<(crate::derived_metrics::probe::LinearGenerator, Vec<f64>)>> {
        let point = self.probe_points(&[(time, AnalysisProbeSide::After)])?;
        Ok(point.into_iter().next().and_then(|point| {
            let scale = self.factor;
            match (point.generator, point.state) {
                (Some(mut generator), Some(state)) => {
                    // The request's output scale multiplies the read-out.
                    for c in &mut generator.output {
                        *c *= scale;
                    }
                    generator.offset *= scale;
                    Some((generator, state))
                }
                _ => None,
            }
        }))
    }
}

fn value_at_time(
    sampler: &mut dyn Sampler,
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
    let value = sampler.eval(&[(time, side)])?[0];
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
        detail: None,
    })
}

pub(crate) fn validate_schedule(
    times: &[f64],
    event_side: Option<EventSide>,
    discontinuities: &[f64],
    kind: &str,
) -> Result<AnalysisProbeSide> {
    if times.len() < 2
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(MantraError::Validation(format!(
            "{kind} times must be at least two finite, strictly increasing values"
        )));
    }
    if discontinuities.iter().any(|d| times.contains(d)) && event_side.is_none() {
        return Err(MantraError::Validation(
            "a sample time coincides with a dose, infusion, reset or covariate boundary; declare \
             `event_side` (`before` or `after`) explicitly"
                .into(),
        ));
    }
    Ok(side_of(event_side).unwrap_or(AnalysisProbeSide::After))
}

/// Sample counts an `observed_outcome` realisation adds to every certificate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseCounts {
    pub censored: usize,
    pub non_positive: usize,
}

/// Sampled-schedule reduction: only the explicit sample times are evaluated, extrema are sample
/// extrema, and integrals/crossings/durations use the declared interpolation rule.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_sampled(
    sampler: &mut KernelSampler<'_>,
    metrics: &[MetricSpec],
    series_specs: &[SeriesSpec],
    times: &[f64],
    interpolation: SampleInterpolation,
    event_side: Option<EventSide>,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> Result<Vec<MetricResult>> {
    let side = validate_schedule(times, event_side, discontinuities, "sampled_prediction")?;
    let before = sampler.evaluations();
    let points: Vec<(f64, AnalysisProbeSide)> = times.iter().map(|&t| (t, side)).collect();
    let (values, gradients) = if sampler.track {
        let read = sampler.read_tracked(&points)?;
        let (values, gradients): (Vec<f64>, Vec<Vec<f64>>) = read.into_iter().unzip();
        (values, Some(gradients))
    } else {
        (sampler.read(&points)?, None)
    };
    let evaluations = sampler.evaluations() - before;
    let blocked = if sampler.track {
        crate::derived_metrics::sensitivity::sample_on_moved_event(sampler, times)?
    } else {
        None
    };
    let samples: Vec<(f64, f64)> = times.iter().copied().zip(values).collect();
    let extended = if metrics.iter().any(is_extended) {
        let slot = SampledSeries {
            times: times.to_vec(),
            values: samples.iter().map(|s| Ok(Bounded::known(s.1))).collect(),
            shortened: vec![false; times.len()],
        };
        Some(sampled_inputs(
            series_specs,
            slot,
            SampledContext {
                scenario: sampler.scenario,
                predictions: &samples,
                observed: false,
                interpolation,
            },
            numerics,
            match metrics
                .iter()
                .find(|m| matches!(m.kind, MetricKind::ProbabilityOfCondition { .. }))
            {
                Some(spec) => probability_context(sampler, spec)?.map(TailSource::Law),
                None => None,
            },
        )?)
    } else {
        None
    };
    reduce_samples(
        &samples,
        times,
        metrics,
        interpolation,
        numerics,
        discontinuities,
        evaluations,
        None,
        gradients.as_deref(),
        blocked.as_deref(),
        extended.as_ref(),
    )
}

pub(crate) fn sampled_inputs<'a>(
    series_specs: &[SeriesSpec],
    slot: SampledSeries,
    context: SampledContext<'a>,
    numerics: &'a NumericsPolicy,
    probability: Option<TailSource>,
) -> Result<SampledInputs<'a>> {
    let slots = series::sampled_series(series_specs, slot, &context)?;
    Ok(SampledInputs {
        slots,
        ids: series_specs.iter().map(|spec| spec.id.clone()).collect(),
        context,
        numerics,
        probability,
    })
}

/// The resolved observation law a `probability_of_condition` metric reads, built only for one.
fn probability_context(
    sampler: &KernelSampler<'_>,
    spec: &MetricSpec,
) -> Result<Option<ProbabilityContext>> {
    if !matches!(spec.kind, MetricKind::ProbabilityOfCondition { .. }) {
        return Ok(None);
    }
    Ok(Some(ProbabilityContext {
        residual: sampler
            .model
            .resolved_endpoint_residual(sampler.endpoint_index, sampler.eta, &sampler.levels.group)?
            .into_owned(),
        factor: sampler.factor,
    }))
}

/// The `observed_outcome` reduction (issue #64): the noise-free predictions at the schedule are
/// drawn through the endpoint's compiled error model on `rng`, censored against the declared
/// reporting limits, scaled by the request's `scale.factor`, and reduced exactly like a sampled
/// schedule. The noise is drawn on the *unscaled* prediction, on which the error model is stated.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_observed(
    sampler: &mut KernelSampler<'_>,
    metrics: &[MetricSpec],
    series_specs: &[SeriesSpec],
    times: &[f64],
    interpolation: SampleInterpolation,
    event_side: Option<EventSide>,
    censoring: Option<&ObservationCensoring>,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
    rng: &mut KeyedRng,
) -> Result<Vec<MetricResult>> {
    let side = validate_schedule(times, event_side, discontinuities, "observed_outcome")?;
    let before = sampler.evaluations();
    let points: Vec<(f64, AnalysisProbeSide)> = times.iter().map(|&t| (t, side)).collect();
    let track = sampler.track;
    if track && censoring.is_some() {
        return Err(MantraError::Unsupported(
            "decision sensitivities of an observed_outcome do not support reporting-limit \
             censoring: which samples are censored is piecewise in the decision, so a pathwise \
             derivative at fixed noise draws would miss the boundary mass"
                .into(),
        ));
    }
    let factor = std::mem::replace(&mut sampler.factor, 1.0);
    let read = if track {
        sampler.read_tracked(&points).map(|read| {
            let (values, gradients): (Vec<f64>, Vec<Vec<f64>>) = read.into_iter().unzip();
            (values, Some(gradients))
        })
    } else {
        sampler.read(&points).map(|values| (values, None))
    };
    sampler.factor = factor;
    let (predictions, prediction_gradients) = read?;
    let blocked = if track {
        crate::derived_metrics::sensitivity::sample_on_moved_event(sampler, times)?
    } else {
        None
    };
    let evaluations = sampler.evaluations() - before;
    let residual = sampler.model.resolved_endpoint_residual(
        sampler.endpoint_index,
        sampler.eta,
        &sampler.levels.group,
    )?;
    let mut samples = Vec::with_capacity(times.len());
    // Issue #255: every scheduled visit with what is known of it (a removed censored sample is
    // known to lie beyond its limit).
    let mut visits: Vec<std::result::Result<Bounded, MetricStatus>> =
        Vec::with_capacity(times.len());
    let mut sample_gradients: Vec<Vec<f64>> = Vec::new();
    let (mut censored, mut non_positive) = (0, 0);
    let mut any_censored = false;
    for (index, (&time, &prediction)) in times.iter().zip(&predictions).enumerate() {
        let value = if let Some(gradients) = &prediction_gradients {
            // The reparameterisation gradient: the draw is held fixed, so the sample moves with
            // the prediction by `dy/d prediction`, and the decision reaches it through the
            // prediction's own gradient (scaled like the sample).
            let (value, slope) =
                crate::simulate::sample_observation_noise_pathwise(&residual, prediction, rng)?;
            let slope = slope.ok_or_else(|| {
                MantraError::Unsupported(
                    "decision sensitivities of an observed_outcome need a residual family with a \
                     pathwise derivative (Gaussian-family and lognormal errors); a discrete or \
                     rejection-sampled draw is not differentiable in its mean"
                        .into(),
                )
            })?;
            sample_gradients.push(
                gradients[index]
                    .iter()
                    .map(|g| g * slope * factor)
                    .collect(),
            );
            value
        } else {
            crate::simulate::sample_observation_noise(&residual, prediction, rng)?
        };
        if value <= 0.0 {
            non_positive += 1;
        }
        let outside = censoring.is_some_and(|limits| {
            limits.lloq.is_some_and(|lloq| value < lloq)
                || limits.uloq.is_some_and(|uloq| value > uloq)
        });
        if outside {
            censored += 1;
            any_censored = true;
            if let Some(limits) =
                censoring.filter(|limits| limits.policy == CensoringPolicy::DropFlagged)
            {
                visits.push(Ok(match limits.lloq {
                    Some(lloq) if value < lloq => Bounded::below(lloq * factor),
                    _ => Bounded::above(
                        limits.uloq.expect("outside the limits: above uloq") * factor,
                    ),
                }));
                continue;
            }
        }
        visits.push(Ok(Bounded::known(value * factor)));
        samples.push((time, value * factor));
    }
    let counts = NoiseCounts {
        censored,
        non_positive,
    };
    if any_censored
        && censoring.is_some_and(|limits| limits.policy == CensoringPolicy::FailRealisation)
    {
        let inside = inside_window(discontinuities, times);
        return Ok(metrics
            .iter()
            .map(|spec| {
                let outcome = Outcome::new(
                    MetricStatus::CensoredRealisation,
                    None,
                    None,
                    primitives::Effort {
                        evaluations,
                        refinements: 0,
                        estimated_error: None,
                        reason: "censored_sample_fail_realisation",
                    },
                );
                let mut result = result(spec, outcome, numerics, &inside);
                result.certificate.censored_samples = Some(counts.censored);
                result.certificate.non_positive_samples = Some(counts.non_positive);
                result
            })
            .collect());
    }
    let kept: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let scaled_predictions: Vec<(f64, f64)> = times
        .iter()
        .zip(&predictions)
        .map(|(&t, &p)| (t, p * factor))
        .collect();
    let extended = if metrics.iter().any(is_extended) {
        let slot = SampledSeries {
            times: times.to_vec(),
            values: visits,
            shortened: vec![false; times.len()],
        };
        Some(sampled_inputs(
            series_specs,
            slot,
            SampledContext {
                scenario: sampler.scenario,
                predictions: &scaled_predictions,
                observed: true,
                interpolation,
            },
            numerics,
            None,
        )?)
    } else {
        None
    };
    reduce_samples(
        &samples,
        &kept,
        metrics,
        interpolation,
        numerics,
        discontinuities,
        evaluations,
        Some(counts),
        prediction_gradients.map(|_| sample_gradients.as_slice()),
        blocked.as_deref(),
        extended.as_ref(),
    )
}

/// What a recorded visit cannot give: a `trajectory_value` reference (the residual-free
/// prediction) and `probability_of_condition` (the endpoint's law at a prediction), refused by name.
pub(crate) fn refuse_unrecorded(series_specs: &[SeriesSpec], metrics: &[MetricSpec]) -> Result<()> {
    use crate::derived_metrics::request::ReferenceSpec;
    let trajectory_reference = |reference: Option<&ReferenceSpec>| {
        matches!(reference, Some(ReferenceSpec::TrajectoryValue { .. }))
    };
    for spec in series_specs {
        if trajectory_reference(spec.transform.reference()) {
            return Err(MantraError::Unsupported(format!(
                "series `{}`: a trajectory_value reference reads the residual-free prediction, which \
                 a recorded visit does not have; use observed_schedule_value",
                spec.id
            )));
        }
    }
    for spec in metrics {
        let reference = match &spec.kind {
            MetricKind::ChangeFromReferenceAtTime { reference, .. }
            | MetricKind::PercentChangeFromReferenceAtTime { reference, .. } => Some(reference),
            _ => None,
        };
        if trajectory_reference(reference) {
            return Err(MantraError::Unsupported(format!(
                "metric {}: a trajectory_value reference reads the residual-free prediction, which a \
                 recorded visit does not have; use observed_schedule_value",
                spec.id
            )));
        }
        if matches!(spec.kind, MetricKind::ProbabilityOfCondition { .. }) {
            return Err(MantraError::Unsupported(format!(
                "metric {}: probability_of_condition reads the endpoint's law at a prediction, which a \
                 recorded visit does not have; use condition_at_time",
                spec.id
            )));
        }
    }
    Ok(())
}

/// Every metric on one subject's recorded visits (issue #87, a predictive check): the visits are
/// data, observed or simulated, each known or beyond a reporting limit, reduced exactly as an
/// `observed_outcome` schedule's drawn samples under `drop_flagged` are. A recorded visit has no
/// residual-free trajectory behind it, so a `trajectory_value` reference and
/// `probability_of_condition` are refused by name; a record's own order says which side of a
/// coincident dose it is on, so no `event_side` is asked for.
pub(crate) fn evaluate_visits(
    scenario: &SubjectEvents,
    metrics: &[MetricSpec],
    series_specs: &[SeriesSpec],
    visits: &[(f64, Bounded)],
    interpolation: SampleInterpolation,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> Result<Vec<MetricResult>> {
    refuse_unrecorded(series_specs, metrics)?;
    if visits.is_empty() {
        return Err(MantraError::Validation("no visit to reduce".into()));
    }
    let times: Vec<f64> = visits.iter().map(|v| v.0).collect();
    let samples: Vec<(f64, f64)> = visits
        .iter()
        .filter_map(|(t, b)| b.value().map(|v| (*t, v)))
        .collect();
    let kept: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let counts = NoiseCounts {
        censored: visits.len() - samples.len(),
        non_positive: samples.iter().filter(|s| s.1 <= 0.0).count(),
    };
    let extended = if metrics.iter().any(is_extended) {
        let slot = SampledSeries {
            times: times.clone(),
            values: visits.iter().map(|(_, b)| Ok(*b)).collect(),
            shortened: vec![false; times.len()],
        };
        Some(sampled_inputs(
            series_specs,
            slot,
            SampledContext {
                scenario,
                predictions: &[],
                observed: true,
                interpolation,
            },
            numerics,
            None,
        )?)
    } else {
        None
    };
    reduce_samples(
        &samples,
        &kept,
        metrics,
        interpolation,
        numerics,
        discontinuities,
        0,
        Some(counts),
        None,
        None,
        extended.as_ref(),
    )
}

fn inside_window(discontinuities: &[f64], times: &[f64]) -> Vec<f64> {
    discontinuities
        .iter()
        .copied()
        .filter(|&t| t >= times[0] && t <= times[times.len() - 1])
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_samples(
    samples: &[(f64, f64)],
    times: &[f64],
    metrics: &[MetricSpec],
    interpolation: SampleInterpolation,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
    evaluations: usize,
    counts: Option<NoiseCounts>,
    gradients: Option<&[Vec<f64>]>,
    // Why no sample gradient can be trusted (a sample on a decision-moved event), if so.
    blocked: Option<&str>,
    extended_inputs: Option<&SampledInputs<'_>>,
) -> Result<Vec<MetricResult>> {
    let inside = if times.is_empty() {
        Vec::new()
    } else {
        inside_window(discontinuities, times)
    };
    let log_down = interpolation == SampleInterpolation::LinearUpLogDown;
    let mut results = Vec::with_capacity(metrics.len());
    for spec in metrics {
        if is_extended(spec) {
            let inputs = extended_inputs.expect("built for every extended metric");
            let mut metric = extended::sampled_metric(inputs, spec, evaluations, &inside)?;
            if let Some(counts) = counts {
                metric.certificate.censored_samples = Some(counts.censored);
                metric.certificate.non_positive_samples = Some(counts.non_positive);
            }
            if let Some(gradients) = gradients {
                metric.sensitivity = Some(match blocked {
                    Some(reason) => {
                        crate::derived_metrics::sensitivity::refused_sampled(&spec.kind, reason)
                    }
                    None => crate::derived_metrics::sensitivity::extended_sampled(
                        spec,
                        &metric,
                        samples,
                        gradients,
                        match inputs.probability.as_ref() {
                            Some(TailSource::Law(context)) => Some(context),
                            // A composite score reports no gradient (refused before any read).
                            _ => None,
                        },
                    ),
                });
            }
            results.push(metric);
            continue;
        }
        if log_down
            && matches!(
                spec.kind,
                MetricKind::FirstCrossing { .. }
                    | MetricKind::DurationAbove { .. }
                    | MetricKind::DurationBelow { .. }
            )
        {
            return Err(MantraError::Validation(format!(
                "metric {} is defined on the linear interpolant; linear_up_log_down applies to \
                 integral and time_weighted_average only",
                spec.id
            )));
        }
        let mut outcome = match &spec.kind {
            MetricKind::Integral => primitives::sampled::integral_with(samples, interpolation),
            MetricKind::TimeWeightedAverage => {
                primitives::sampled::time_weighted_average_with(samples, interpolation)
            }
            MetricKind::Maximum => {
                primitives::sampled::extremum(samples, Extremum::Maximum, None, numerics)
            }
            MetricKind::Minimum => {
                primitives::sampled::extremum(samples, Extremum::Minimum, None, numerics)
            }
            MetricKind::TimeOfMaximum { tie } => {
                primitives::sampled::extremum(samples, Extremum::Maximum, Some(*tie), numerics)
            }
            MetricKind::TimeOfMinimum { tie } => {
                primitives::sampled::extremum(samples, Extremum::Minimum, Some(*tie), numerics)
            }
            MetricKind::ValueAtTime { time, .. } => match samples.iter().find(|s| s.0 == *time) {
                Some(sample) => Outcome {
                    status: MetricStatus::Ok,
                    value: Some(sample.1),
                    time: None,
                    effort: primitives::Effort {
                        evaluations: 0,
                        refinements: 0,
                        estimated_error: None,
                        reason: "sample_value",
                    },
                    detail: None,
                },
                // A sample removed by `drop_flagged` is a missing value, not a substituted one.
                None if counts.is_some_and(|c| c.censored > 0) => Outcome::new(
                    MetricStatus::EmptyWindow,
                    None,
                    None,
                    primitives::Effort {
                        evaluations: 0,
                        refinements: 0,
                        estimated_error: None,
                        reason: "sample_dropped_as_censored",
                    },
                ),
                None => {
                    return Err(MantraError::Validation(format!(
                        "value_at_time t={time} is not one of the sampled times; a sampled \
                         trajectory has no value between its samples"
                    )))
                }
            },
            MetricKind::FirstCrossing {
                threshold,
                direction,
            } => primitives::sampled::first_crossing(samples, *threshold, *direction, numerics),
            MetricKind::DurationAbove {
                threshold,
                boundary,
            } => primitives::sampled::duration(samples, *threshold, true, *boundary, numerics),
            MetricKind::DurationBelow {
                threshold,
                boundary,
            } => primitives::sampled::duration(samples, *threshold, false, *boundary, numerics),
            _ => unreachable!("issue #255 kinds are evaluated by `extended`"),
        };
        outcome.effort.evaluations = evaluations;
        let sensitivity = gradients.map(|gradients| match blocked {
            Some(reason) => {
                crate::derived_metrics::sensitivity::refused_sampled(&spec.kind, reason)
            }
            None => crate::derived_metrics::sensitivity::sampled(
                &spec.kind,
                samples,
                gradients,
                &outcome,
                interpolation,
                numerics,
            ),
        });
        let mut metric = result(spec, outcome, numerics, &inside);
        metric.sensitivity = sensitivity;
        if let Some(counts) = counts {
            metric.certificate.censored_samples = Some(counts.censored);
            metric.certificate.non_positive_samples = Some(counts.non_positive);
        }
        results.push(metric);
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
        TrajectorySpec::SampledPrediction { .. } | TrajectorySpec::ObservedOutcome { .. } => {
            Ok(Vec::new())
        }
    }
}

/// The adjacent representable `f64` to `value` in the direction of `toward`.
fn next_toward(value: f64, toward: f64) -> f64 {
    if value == toward || value.is_nan() {
        return value;
    }
    if value == 0.0 {
        return f64::from_bits(1).copysign(toward);
    }
    let bits = value.to_bits();
    let up = (toward > value) == (value > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}
