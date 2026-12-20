//! The sequential interacting multiple-model filter (issue #293, `docs/segmented-iov.md` section
//! 10; Bayard and Jelliffe 2004): each subject filtered over a frozen discrete support of its random
//! effects, mass moving between support points at each update by a declared transition law.
//!
//! An analysis of a frozen population, never a fit. At update `t`, for every support point `j`:
//!
//! 1. **Mixing.** `mu_{l|j} ∝ pi_{lj} mu_l(t-1)`, and the compartment amounts the interval starts
//!    from are `x0_j = sum_l mu_{l|j} x_l(t-1)`: IMM's approximation of the history tree, named in
//!    the report.
//! 2. **Propagation.** From `x0_j`, under point `j`'s effects, through the interval's events: the
//!    interval as a subject of its own that starts at the previous update (`StateStart`) with
//!    `x0_j` as its declared initial state, the series in force restated there, an infusion still
//!    running re-expressed from there and a recorded lag still pending carried over. The kernels'
//!    own value loops run it, so a dose, an infusion and a record mean here what they mean in
//!    every other evaluation.
//! 3. **Scoring.** The interval's records by the plan's own observation term
//!    ([`crate::zero_variance::observation_nll_at_eta_or_zero_density`]): `Lambda_j`.
//! 4. **Update.** `mu_j(t) ∝ Lambda_j sum_l pi_{lj} mu_l(t-1)`; the normalizer is the one-step-ahead
//!    predictive density of the interval's records before they are seen.
//!
//! What it does not carry is refused by name: occasion, period and group levels, a population
//! mixture, model-triggered events, model-sourced dose quantities, clocks, and a kernel whose state
//! includes an absorption dose history that no amount vector holds. A subject whose propagation or
//! scoring fails at some point fails by name; it is never dropped from the report. Subjects run on
//! the subject axis and each subject's points in order, so the report is the same bits at any
//! thread count.

use mantra_data::{
    execution_order, AnalysisProbeSide, EventKind, EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_exec::Axis;
use mantra_model::{
    CompiledInitialValue, ExecutableModelPlan, GenericOdeSolverPolicy, InitialValueSource,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const IMM_REQUEST_SCHEMA: &str = "mantra.imm-request/v1alpha1";
pub const IMM_REPORT_SCHEMA: &str = "mantra.imm-report/v1alpha1";

/// What a filter is asked to do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImmRequest {
    pub schema_version: String,
    /// The digest of the support-distribution artifact the filter runs over (`sha256:` of its
    /// bytes): the caller refuses another artifact.
    pub support_digest: String,
    pub update_grid: UpdateGrid,
    pub transition: Transition,
}

/// Where the filter updates. Declared, never defaulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UpdateGrid {
    /// After every scored observation record (observed or censored).
    EachObservation,
    /// At the end of every dose interval: just before each dose after the first, and at the last
    /// record.
    EachDoseInterval,
}

/// The law of a jump between support points at an update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transition {
    /// Stay with probability `1 - p_jump`, otherwise jump uniformly to another point (Bayard and
    /// Jelliffe's form). `p_jump = 0` is the sequential multiple-model filter without interaction.
    StayOrJump { p_jump: f64 },
    /// An explicit row-stochastic matrix, `rows[l][j]` the probability of `l -> j`.
    Matrix { rows: Vec<Vec<f64>> },
}

/// The support the filter runs over: random-effect vectors in the plan's order, and their prior
/// weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ImmSupport {
    pub points: Vec<Vec<f64>>,
    pub weights: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImmReport {
    pub schema_version: String,
    pub model_id: String,
    pub support_digest: String,
    pub support_points: usize,
    pub update_grid: UpdateGrid,
    pub transition: Transition,
    /// What the filter approximates, named.
    pub approximation: String,
    /// The random effects, in the plan's order, whose filtered moments each update reports.
    pub effects: Vec<String>,
    pub subjects: Vec<SubjectImm>,
    pub failed_subjects: Vec<FailedImmSubject>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedImmSubject {
    pub subject: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectImm {
    pub subject: String,
    /// The sum of the updates' one-step-ahead predictive log densities: the subject's log
    /// likelihood under the filter.
    pub log_score: f64,
    pub updates: Vec<ImmUpdate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImmUpdate {
    pub index: usize,
    /// The time and source row of the record that closes the interval.
    pub time: f64,
    pub source_row: usize,
    /// The interval's scored records with their predictive and filtered means.
    pub records: Vec<ImmRecord>,
    /// `ln sum_j c_j Lambda_j`, `c` the mixed prior of this update: the predictive log density of
    /// the interval's records before they are seen (zero for an interval without one).
    pub log_predictive_density: f64,
    /// The filtered probabilities over the support, in its order.
    pub probabilities: Vec<f64>,
    /// The filtered mean of each random effect.
    pub effect_mean: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImmRecord {
    pub source_row: usize,
    pub time: f64,
    pub observation: Option<f64>,
    /// The prediction averaged over the support with the mixed prior weights `c`: before the
    /// record is seen.
    pub predictive_mean: f64,
    /// The same with the filtered weights: after.
    pub filtered_mean: f64,
}

/// The mixing approximation, in the report's words.
const APPROXIMATION: &str = "interacting multiple model: at each update the compartment amounts \
     each support point starts from are the mixture of the points' amounts under the mixing \
     probabilities (Bayard and Jelliffe 2004), an approximation of the full history tree; with no \
     jump the filter is the exact sequential multiple-model filter";

impl ImmRequest {
    pub fn validate(&self, points: usize) -> Result<()> {
        if self.schema_version != IMM_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "an IMM request is {IMM_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        match &self.transition {
            Transition::StayOrJump { p_jump } => {
                if !(0.0..=1.0).contains(p_jump) {
                    return Err(MantraError::Validation(format!(
                        "p_jump {p_jump} is not a probability"
                    )));
                }
            }
            Transition::Matrix { rows } => {
                if rows.len() != points || rows.iter().any(|row| row.len() != points) {
                    return Err(MantraError::Validation(format!(
                        "the transition matrix must be {points} x {points}, one row and column \
                         per support point"
                    )));
                }
                for (l, row) in rows.iter().enumerate() {
                    let total: f64 = row.iter().sum();
                    if row.iter().any(|p| !p.is_finite() || *p < 0.0) || (total - 1.0).abs() > 1e-12
                    {
                        return Err(MantraError::Validation(format!(
                            "transition row {l} is not a probability vector (sum {total})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// `pi[l][j]`.
    fn transition_probability(&self, l: usize, j: usize, points: usize) -> f64 {
        match &self.transition {
            // With one point there is no other to jump to: it stays.
            Transition::StayOrJump { .. } if points == 1 => 1.0,
            Transition::StayOrJump { p_jump } => {
                if l == j {
                    1.0 - p_jump
                } else if points > 1 {
                    p_jump / (points - 1) as f64
                } else {
                    0.0
                }
            }
            Transition::Matrix { rows } => rows[l][j],
        }
    }
}

/// What the filter cannot carry, refused by name before any subject runs.
pub fn refuse_unsupported(plan: &ExecutableModelPlan) -> Result<()> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "mantra imm does not carry {what} across an update (issue #293)"
        )))
    };
    if plan.occasion_block.is_some() || plan.period_block.is_some() {
        return refuse("occasion- or period-level random effects");
    }
    if !plan.group_chain.is_empty() {
        return refuse("group-level random effects");
    }
    if plan.population_mixture.is_some() {
        return refuse("a population mixture");
    }
    if !plan.model_events.is_empty() {
        return refuse("model-triggered events");
    }
    if plan.resolves_doses_at_execution() {
        return refuse("a model-sourced dose quantity (dose_values)");
    }
    if !plan.clocks.is_empty() {
        return refuse("a clock read (an anchor before the update would be lost)");
    }
    if !plan.iov_lumped.is_empty() {
        return refuse("iov_lumped random effects");
    }
    Ok(())
}

/// Every subject filtered over `support`, on `threads` (none: the ambient pool).
pub fn run_imm(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &ImmSupport,
    request: &ImmRequest,
    solver: GenericOdeSolverPolicy,
    threads: Option<usize>,
) -> Result<ImmReport> {
    crate::prepared::region(&population.subjects, threads, || {
        run_imm_in_region(plan, population, support, request, solver)
    })?
}

fn run_imm_in_region(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &ImmSupport,
    request: &ImmRequest,
    solver: GenericOdeSolverPolicy,
) -> Result<ImmReport> {
    refuse_unsupported(plan)?;
    let points = support.points.len();
    request.validate(points)?;
    let q = plan.eta_dimension();
    if points == 0 || support.weights.len() != points || support.points.iter().any(|p| p.len() != q)
    {
        return Err(MantraError::Validation(format!(
            "the support needs one weight and {q} random effects per point"
        )));
    }
    let total: f64 = support.weights.iter().sum();
    if support.weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        || total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(MantraError::Validation(
            "the support's weights must be non-negative with a positive sum".into(),
        ));
    }
    let prior: Vec<f64> = support.weights.iter().map(|w| w / total).collect();
    let results = mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
        filter_subject(plan, subject, support, &prior, request, solver)
    });
    let mut subjects = Vec::new();
    let mut failed_subjects = Vec::new();
    for (subject, result) in population.subjects.iter().zip(results) {
        match result {
            Ok(filtered) => subjects.push(filtered),
            Err(error) => failed_subjects.push(FailedImmSubject {
                subject: subject.subject.0.clone(),
                reason: error.to_string(),
            }),
        }
    }
    Ok(ImmReport {
        schema_version: IMM_REPORT_SCHEMA.into(),
        model_id: plan.model.id.0.clone(),
        support_digest: request.support_digest.clone(),
        support_points: points,
        update_grid: request.update_grid,
        transition: request.transition.clone(),
        approximation: APPROXIMATION.into(),
        effects: plan.eta_ids.iter().map(|id| id.0.clone()).collect(),
        subjects,
        failed_subjects,
    })
}

fn is_scored(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
    )
}

/// The positions, in execution order, of the records that close each interval.
fn update_positions(events: &[EventRecord], grid: UpdateGrid) -> Vec<usize> {
    match grid {
        UpdateGrid::EachObservation => events
            .iter()
            .enumerate()
            .filter(|(_, r)| is_scored(&r.event))
            .map(|(i, _)| i)
            .collect(),
        UpdateGrid::EachDoseInterval => {
            let mut ends: Vec<usize> = events
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, r)| matches!(r.event, EventKind::Dose { .. }))
                .map(|(i, _)| i - 1)
                .collect();
            ends.push(events.len() - 1);
            ends.dedup();
            ends
        }
    }
}

/// The interval `(start, end]` of `events` as a subject of its own that starts at `start`'s time
/// with the declared initial state the caller injects (no `start` for the first interval, which
/// runs from the subject's own start).
fn interval_subject(
    subject: &SubjectEvents,
    events: &[EventRecord],
    start: Option<usize>,
    end: usize,
) -> Result<SubjectEvents> {
    let Some(start) = start else {
        return Ok(SubjectEvents {
            subject: subject.subject.clone(),
            events: events[..=end].to_vec(),
        });
    };
    let at = events[start].time;
    let base_row = events.iter().map(|r| r.source_row).max().unwrap_or(0) + 1;
    let mut carried: Vec<EventRecord> = Vec::new();
    let mut push = |event: EventKind| {
        let row = base_row + carried.len();
        carried.push(EventRecord {
            record_values: Default::default(),
            subject: subject.subject.clone(),
            time: at,
            order: Some(i32::MIN + carried.len() as i32 + 1),
            source_row: row,
            endpoint: None,
            nominal_time: None,
            event,
        });
    };
    push(EventKind::StateStart { equilibrate: None });
    // Every covariate value, and the last value of each series before the update, in force at
    // the interval's start.
    let mut series: Vec<(String, EventKind)> = Vec::new();
    for record in &events[..=start] {
        match &record.event {
            EventKind::CovariateValue { .. } => push(record.event.clone()),
            EventKind::SeriesEvent { series: id, .. } => {
                series.retain(|(s, _)| s != id);
                series.push((id.clone(), record.event.clone()));
            }
            _ => {}
        }
    }
    for (_, event) in series {
        push(event);
    }
    // A dose before the update that is still in progress there: a pending recorded lag carried
    // over, a running infusion re-expressed from the update.
    for record in &events[..=start] {
        let EventKind::Dose {
            administration,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
            tags,
        } = &record.event
        else {
            continue;
        };
        let begins = record.time + lag.unwrap_or(0.0);
        let amount_value = amount.ok_or_else(|| {
            MantraError::Unsupported(
                "mantra imm needs every dose's amount in the record (issue #293)".into(),
            )
        })?;
        let length = match (rate, duration) {
            (_, Some(d)) => *d,
            (Some(r), None) if *r > 0.0 => amount_value / r,
            _ => 0.0,
        };
        if begins > at {
            push(EventKind::Dose {
                administration: *administration,
                amount: *amount,
                rate: *rate,
                duration: *duration,
                lag: Some(begins - at),
                bioavailability: *bioavailability,
                tags: tags.clone(),
            });
        } else if length > 0.0 && begins + length > at {
            let remaining = begins + length - at;
            push(EventKind::Dose {
                administration: *administration,
                amount: Some(amount_value * remaining / length),
                rate: *rate,
                duration: duration.map(|_| remaining),
                lag: None,
                bioavailability: *bioavailability,
                tags: tags.clone(),
            });
        }
    }
    // The interval's own records: everything restated at its start carries an order below any
    // record's own, so it comes first.
    let mut all = carried;
    all.extend(events[start + 1..=end].iter().cloned());
    all.sort_by(execution_order);
    Ok(SubjectEvents {
        subject: subject.subject.clone(),
        events: all,
    })
}

/// `plan` with every compartment's declared initial amount the literal `amounts`.
fn with_initial_amounts(plan: &mut ExecutableModelPlan, names: &[String], amounts: &[f64]) {
    plan.initial_state = names
        .iter()
        .zip(amounts)
        .enumerate()
        .map(|(index, (name, &value))| CompiledInitialValue {
            compartment: name.clone(),
            index,
            source: InitialValueSource::Literal {
                value: value.max(0.0),
            },
        })
        .collect();
}

struct PointInterval {
    nll: f64,
    predictions: Vec<(usize, f64, f64, Option<f64>)>,
    end_state: Vec<f64>,
}

fn propagate(
    plan: &ExecutableModelPlan,
    interval: &SubjectEvents,
    eta: &[f64],
    end_time: f64,
    solver: GenericOdeSolverPolicy,
) -> Result<PointInterval> {
    let nll =
        crate::zero_variance::observation_nll_at_eta_or_zero_density(plan, interval, eta, solver)?;
    let predictions = crate::simulate_subject_predictions(plan, interval, eta, solver)?
        .into_iter()
        .filter(|p| {
            interval
                .events
                .iter()
                .any(|r| r.source_row == p.source_row && is_scored(&r.event))
        })
        .map(|p| (p.source_row, p.time, p.prediction, p.observation))
        .collect();
    let probed = crate::derived_metrics::probe::lower_probes_for_execution(
        interval,
        &plan.endpoints[0].id,
        &[(end_time, AnalysisProbeSide::After)],
    );
    let points = crate::evaluate_probes(plan, &probed, eta, solver)?;
    let end_state = points.last().and_then(|p| p.state.clone()).ok_or_else(|| {
        MantraError::Unsupported(
            "mantra imm needs the kernel's whole state as compartment amounts; an absorption \
                 dose history is not one (issue #293)"
                .into(),
        )
    })?;
    Ok(PointInterval {
        nll,
        predictions,
        end_state,
    })
}

fn filter_subject(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    support: &ImmSupport,
    prior: &[f64],
    request: &ImmRequest,
    solver: GenericOdeSolverPolicy,
) -> Result<SubjectImm> {
    let mut events = subject.events.clone();
    events.sort_by(execution_order);
    let names = plan.kernel.compartment_names();
    let n = support.points.len();
    let mut working = plan.clone();
    let mut mu = prior.to_vec();
    let mut states: Vec<Vec<f64>> = Vec::new();
    let mut updates = Vec::new();
    let mut previous: Option<usize> = None;
    let mut log_score = 0.0;
    for (index, end) in update_positions(&events, request.update_grid)
        .into_iter()
        .enumerate()
    {
        let interval = interval_subject(subject, &events, previous, end)?;
        let end_time = events[end].time;
        // The mixed prior of this update and each point's mixing weights.
        let c: Vec<f64> = (0..n)
            .map(|j| {
                (0..n)
                    .map(|l| request.transition_probability(l, j, n) * mu[l])
                    .sum()
            })
            .collect();
        let mut results = Vec::with_capacity(n);
        for j in 0..n {
            let run_plan = if previous.is_some() {
                let mut x0 = vec![0.0; names.len()];
                if c[j] > 0.0 {
                    for l in 0..n {
                        let weight = request.transition_probability(l, j, n) * mu[l] / c[j];
                        for (x, s) in x0.iter_mut().zip(&states[l]) {
                            *x += weight * s;
                        }
                    }
                } else {
                    x0.clone_from(&states[j]);
                }
                with_initial_amounts(&mut working, &names, &x0);
                &working
            } else {
                plan
            };
            let result = propagate(run_plan, &interval, &support.points[j], end_time, solver)
                .map_err(|error| {
                    MantraError::Validation(format!(
                        "subject {}, update {index}, support point {j}: {error}",
                        subject.subject.0
                    ))
                })?;
            results.push(result);
        }
        // The update, in logarithms: `ln w_j = ln c_j - nll_j`.
        let log_w: Vec<f64> = (0..n)
            .map(|j| {
                if c[j] > 0.0 {
                    mantra_types::math::ln(c[j]) - results[j].nll
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let top = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !top.is_finite() {
            return Err(MantraError::Validation(format!(
                "subject {}, update {index}: the interval's records have zero density at every \
                 support point with mass",
                subject.subject.0
            )));
        }
        let log_total = mantra_types::math::log_sum_exp(&log_w);
        let filtered: Vec<f64> = log_w
            .iter()
            .map(|v| mantra_types::math::exp(v - log_total))
            .collect();
        log_score += log_total;
        let records = results[0]
            .predictions
            .iter()
            .enumerate()
            .map(|(r, &(source_row, time, _, observation))| ImmRecord {
                source_row,
                time,
                observation,
                predictive_mean: (0..n).map(|j| c[j] * results[j].predictions[r].2).sum(),
                filtered_mean: (0..n)
                    .map(|j| filtered[j] * results[j].predictions[r].2)
                    .sum(),
            })
            .collect();
        let q = support.points[0].len();
        let effect_mean = (0..q)
            .map(|e| (0..n).map(|j| filtered[j] * support.points[j][e]).sum())
            .collect();
        updates.push(ImmUpdate {
            index,
            time: end_time,
            source_row: events[end].source_row,
            records,
            log_predictive_density: log_total,
            probabilities: filtered.clone(),
            effect_mean,
        });
        states = results.into_iter().map(|r| r.end_state).collect();
        mu = filtered;
        previous = Some(end);
    }
    Ok(SubjectImm {
        subject: subject.subject.0.clone(),
        log_score,
        updates,
    })
}
