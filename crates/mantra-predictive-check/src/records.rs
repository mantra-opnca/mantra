//! The records a predictive check compares: each observation-class record of the design with its
//! state, value, limits and population prediction (PRED, the prediction with every random effect
//! at its prior mean), and the simulated values of the same records in each replicate.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::{PredictionRecordState, SimulationReport};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use std::collections::BTreeMap;

/// One observation-class record of the observed design.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckRecord {
    pub subject: String,
    pub source_row: usize,
    pub endpoint: String,
    pub time: f64,
    /// The population prediction at the record, where a corrected check formed it (`None` until
    /// [`with_population_predictions`] does).
    pub pred: Option<f64>,
    pub state: PredictionRecordState,
    pub value: Option<f64>,
    pub lloq: Option<f64>,
    pub uloq: Option<f64>,
}

/// A record's key: subject, source row and endpoint.
pub type RecordKey = (String, usize, String);

impl CheckRecord {
    pub fn key(&self) -> RecordKey {
        (self.subject.clone(), self.source_row, self.endpoint.clone())
    }
}

/// Every observation-class record of `population`, in subject and record order, as the design
/// states it. No model is run and no population prediction is formed: `pred` is `None` until
/// [`with_population_predictions`] fills it, which only a corrected check needs (issue #393). A
/// FREM plan is refused by name: its covariate records belong to the joint objective, which no
/// check compares.
pub fn observed_records(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Vec<CheckRecord>, String> {
    if plan.frem().is_some() {
        return Err(
            "a predictive check of a FREM model reads a FREM simulation (`mantra frem simulate`, or \
             `mantra simulate --experiment`), which says whether its replicates drew the covariates with the effects (`joint`) or \
             conditioned on the recorded ones (`conditional`); a plain simulation does not \
             (docs/vpc.md, \"FREM models\")"
                .into(),
        );
    }
    response_records(plan, population)
}

/// Every observation-class record of `population`: a FREM plan's are its response records, its
/// baseline covariates being declared covariates of the events, not records. Read through
/// [`observed_records`] unless the check has its FREM simulation's experiment (issue #405).
pub fn response_records(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Vec<CheckRecord>, String> {
    let mut out = Vec::new();
    for subject in &population.subjects {
        for record in &subject.events {
            let Some(r) = mantra_engine::observation_class_record(plan, record).map_err(|e| {
                format!(
                    "subject {} row {}: {e}",
                    subject.subject.0, record.source_row
                )
            })?
            else {
                continue;
            };
            out.push(CheckRecord {
                subject: subject.subject.0.clone(),
                source_row: record.source_row,
                endpoint: plan.endpoints[r.endpoint].id.0.clone(),
                time: record.time,
                pred: None,
                state: r.record_state,
                value: r.observation,
                lloq: r.lloq,
                uloq: r.uloq,
            });
        }
    }
    Ok(out)
}

/// Fills each record's population prediction (PRED, every random effect at zero) from `plan`. A
/// prediction- or reference-corrected check reads it; an uncorrected one never does. A plan whose
/// population prediction is not the subject-level prior mean is refused by name (occasion, group,
/// mixture or FREM structure, or model-triggered events): there the reference is declared
/// ([`with_reference_predictions`]).
pub fn with_population_predictions(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    records: &mut [CheckRecord],
) -> Result<(), String> {
    population_prediction_is_defined(plan)?;
    let zero = vec![0.0; plan.eta_dimension()];
    let mut pred: BTreeMap<RecordKey, f64> = BTreeMap::new();
    for subject in &population.subjects {
        let predictions = mantra_engine::simulate_subject_predictions(plan, subject, &zero, policy.generic_ode_solver)
            .map_err(|e| {
                format!(
                    "population predictions of subject {} (random effects at zero): {e}; a corrected \
                     check is defined here for single-level plans, whose population prediction is that",
                    subject.subject.0
                )
            })?;
        for p in predictions {
            pred.insert(
                (
                    p.subject.0.clone(),
                    p.source_row,
                    plan.endpoints[p.endpoint].id.0.clone(),
                ),
                p.prediction,
            );
        }
    }
    for r in records.iter_mut() {
        r.pred = Some(*pred.get(&r.key()).ok_or_else(|| {
            format!(
                "no population prediction of subject {} row {} (endpoint {})",
                r.subject, r.source_row, r.endpoint
            )
        })?);
    }
    Ok(())
}

/// Fills the population prediction of each record of `endpoint` under a declared reference
/// (issue #405, `docs/vpc.md` "Reference predictions"); undeclared, or `typical`, it is
/// [`with_population_predictions`] unchanged. Each kind is refused by name on a plan it does not
/// describe.
pub fn with_reference_predictions(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    reference: Option<&crate::vpc::ReferencePrediction>,
    endpoint: &str,
    records: &mut [CheckRecord],
) -> Result<(), String> {
    use crate::vpc::ReferencePrediction as R;
    let Some(reference) = reference else {
        return with_population_predictions(plan, population, policy, records);
    };
    let refuse = |why: String| {
        Err(format!(
            "reference_prediction `{}`: {why}",
            serde_json::to_value(reference)
                .ok()
                .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(str::to_string))
                .unwrap_or_default()
        ))
    };
    if plan.frem().is_some() {
        return refuse(
            "a FREM model's population prediction depends on its covariate experiment; no \
             reference of one is built"
                .into(),
        );
    }
    let mixture = plan.population_mixture.as_ref();
    let first = plan.endpoints[0].id.0.clone();
    let mut pred: BTreeMap<RecordKey, f64> = BTreeMap::new();
    let zero = vec![0.0; plan.eta_dimension()];
    match reference {
        R::Typical => return with_population_predictions(plan, population, policy, records),
        R::AllEffectsZero | R::TypicalWithModelEvents => {
            if mixture.is_some() {
                return refuse(
                    "a population mixture's prediction at zero effects is a class's; declare \
                     `mixture_class` or `mixture_expected`"
                        .into(),
                );
            }
            match (reference, has_model_events(plan)) {
                (R::AllEffectsZero, true) => {
                    return refuse(
                        "the model's rules generate doses that differ with the trajectory; \
                         declare `typical_with_model_events` to read the doses they generate on \
                         the typical one"
                            .into(),
                    )
                }
                (R::TypicalWithModelEvents, false) => {
                    return refuse(
                        "the model declares no `model_events` rules; declare `all_effects_zero`"
                            .into(),
                    )
                }
                _ => {}
            }
            let config = mantra_engine::simulate::SimulationConfig {
                seed: 0,
                replicates: 1,
                with_random_effects: false,
                with_residual_noise: false,
                generic_ode_solver: policy.generic_ode_solver,
                ..Default::default()
            };
            let report = if plan.occasion_block.is_some() {
                mantra_engine::simulate_population_occasion_aware_stochastic(
                    plan, population, &config, policy, "",
                )
            } else {
                mantra_engine::simulate_population_stochastic(plan, population, &config, policy, "")
            }
            .map_err(|e| format!("the prediction with every random effect at zero: {e}"))?;
            if let Some(failure) = report.failures.first() {
                return Err(format!(
                    "the prediction with every random effect at zero failed for subject {}: {}",
                    failure.subject.0, failure.message
                ));
            }
            for r in &report.records {
                let e = r
                    .endpoint
                    .as_ref()
                    .map_or_else(|| first.clone(), |e| e.0.clone());
                pred.insert((r.subject.0.clone(), r.source_row, e), r.prediction);
            }
        }
        R::MixtureClass { .. } | R::MixtureExpected => {
            let Some(mixture) = mixture else {
                return refuse("the model declares no population mixture".into());
            };
            let classes: Vec<(&mantra_model::MixtureClass, f64)> = match reference {
                R::MixtureClass { class } => {
                    let found = mixture.classes.iter().find(|c| c.id.0 == *class);
                    match found {
                        Some(c) => vec![(c, 1.0)],
                        None => {
                            return refuse(format!(
                                "`{class}` is not a class of the mixture ({})",
                                mixture
                                    .classes
                                    .iter()
                                    .map(|c| c.id.0.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))
                        }
                    }
                }
                _ => mixture
                    .classes
                    .iter()
                    .zip(mixture.weights.values().iter().copied())
                    .collect(),
            };
            for (class, weight) in classes {
                let bound = mantra_engine::bind_mixture_class(plan, class)
                    .map_err(|e| format!("mixture class `{}`: {e}", class.id.0))?;
                for subject in &population.subjects {
                    let predictions = mantra_engine::simulate_subject_predictions(
                        &bound,
                        subject,
                        &zero,
                        policy.generic_ode_solver,
                    )
                    .map_err(|e| {
                        format!(
                            "the prediction of subject {} in class `{}` at zero random effects: {e}",
                            subject.subject.0, class.id.0
                        )
                    })?;
                    for p in predictions {
                        *pred
                            .entry((
                                p.subject.0.clone(),
                                p.source_row,
                                plan.endpoints[p.endpoint].id.0.clone(),
                            ))
                            .or_insert(0.0) += weight * p.prediction;
                    }
                }
            }
        }
        R::HiddenState { .. } | R::ChainMarginal => {
            let structure = mantra_engine::latent_structure(plan, "a corrected predictive check")
                .map_err(|e| e.to_string())?;
            if structure != mantra_engine::LatentStructure::SingleLevel || mixture.is_some() {
                return refuse(
                    "a chain's reference is built on a single-level plan with no population \
                     mixture"
                        .into(),
                );
            }
            let index = plan
                .endpoints
                .iter()
                .position(|e| e.id.0 == endpoint)
                .ok_or_else(|| format!("no endpoint `{endpoint}`"))?;
            for subject in &population.subjects {
                let units = mantra_engine::hidden_markov_decoding::chain_reference(
                    plan,
                    subject,
                    &zero,
                    policy.generic_ode_solver,
                )
                .map_err(|e| {
                    format!(
                        "the chain's reference of subject {} at zero random effects: {e}",
                        subject.subject.0
                    )
                })?;
                for (_, chain_records) in units {
                    for r in chain_records.iter().filter(|r| r.endpoint == index) {
                        let value = match reference {
                            R::HiddenState { state } => {
                                let states = chain_state_ids(plan, index);
                                let at =
                                    states.iter().position(|s| s == state).ok_or_else(|| {
                                        format!(
                                        "reference_prediction `hidden_state`: `{state}` is not a \
                                         state of endpoint `{endpoint}`'s chain ({})",
                                        states.join(", ")
                                    )
                                    })?;
                                r.state_means[at]
                            }
                            _ => r.prior.iter().zip(&r.state_means).map(|(p, m)| p * m).sum(),
                        };
                        pred.insert(
                            (
                                subject.subject.0.clone(),
                                r.source_row,
                                endpoint.to_string(),
                            ),
                            value,
                        );
                    }
                }
            }
        }
    }
    for r in records.iter_mut().filter(|r| r.endpoint == endpoint) {
        r.pred = Some(*pred.get(&r.key()).ok_or_else(|| {
            format!(
                "no reference prediction of subject {} row {} (endpoint {}): a chain's reference \
                 is defined at the records its chain scores",
                r.subject, r.source_row, r.endpoint
            )
        })?);
    }
    Ok(())
}

/// The state ids of endpoint `index`'s chain, its own or the shared one it is a member of.
fn chain_state_ids(plan: &ExecutableModelPlan, index: usize) -> Vec<String> {
    use mantra_model::ResidualError;
    if let ResidualError::Custom(custom) = &plan.endpoints[index].residual {
        if let Some(chain) = &custom.hidden_markov {
            return chain.states.iter().map(|s| s.id.0.clone()).collect();
        }
    }
    plan.hidden_markov_chains
        .iter()
        .filter(|c| c.members.iter().any(|m| m.endpoint == index))
        .flat_map(|c| c.chain.hidden_markov.iter())
        .flat_map(|h| h.states.iter().map(|s| s.id.0.clone()))
        .collect()
}

/// The refusal [`with_population_predictions`] states: PRED is the prediction with the subject-level
/// random effects at zero only on a single-level plan with no population mixture, FREM covariate
/// block or model-triggered events. An occasion plan once passed here, its kappas silently at zero
/// (issue #324).
fn population_prediction_is_defined(plan: &ExecutableModelPlan) -> Result<(), String> {
    let structure = mantra_engine::latent_structure(plan, "a corrected predictive check")
        .map_err(|e| e.to_string())?;
    let refused = |what: &str, declare: &str| {
        Err(format!(
            "a prediction- or reference-corrected check reads the population prediction (PRED), \
             every random effect at zero, which is the default only on single-level plans; this \
             plan has {what}, so its reference is declared: {declare}. An uncorrected check \
             (`correction: none`) reads no PRED and is accepted"
        ))
    };
    if plan.population_mixture.is_some() {
        return refused(
            "a population mixture",
            "`reference_prediction` `mixture_class` (one class's typical prediction) or \
             `mixture_expected` (the weighted mean of the classes')",
        );
    }
    if plan.frem().is_some() {
        return refused(
            "a FREM covariate block",
            "none is built for a FREM model; check it uncorrected",
        );
    }
    if has_model_events(plan) {
        return refused(
            "`model_events` rules (PRED would have to follow the doses they generate)",
            "`reference_prediction` `typical_with_model_events` (the rules' doses on the typical \
             trajectory)",
        );
    }
    if structure != mantra_engine::LatentStructure::SingleLevel {
        return refused(
            &format!("{} random effects", structure.name()),
            "`reference_prediction` `all_effects_zero` (every random effect, of every level, at \
             zero)",
        );
    }
    Ok(())
}

/// Whether the plan's model declares model-triggered events (issue #194): the doses they generate
/// differ by replicate and are not in the observed design.
pub fn has_model_events(plan: &ExecutableModelPlan) -> bool {
    !plan.model_events.is_empty()
}

/// The dose times of a subject, ascending.
pub fn dose_times(subject: &SubjectEvents) -> Vec<f64> {
    let mut times: Vec<f64> = subject
        .events
        .iter()
        .filter(|r| {
            matches!(
                r.event,
                EventKind::Dose { .. }
                    | EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
                    | EventKind::InfusionStart { .. }
            )
        })
        .map(|r| r.time)
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times
}

/// What a simulated value of a record is: a value, below the declared limit, or absent (its
/// subject's simulation failed in that replicate, or no value was drawn).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimulatedValue {
    Value(f64),
    /// Below the limit: the record's own, or the request's declared one.
    Censored,
    /// Above the record's own upper limit.
    CensoredAbove,
    /// Right-censored at a limit the simulation placed with the record: a `time_to_event` draw
    /// with no event by the end of follow-up, at that time with its value and upper limit both that
    /// time (issue #387). The template record may be an event with no limit of its own.
    CensoredAt(f64),
    Absent,
    /// After the simulated subject's follow-up ended (a declared terminal event of a derived-metric
    /// check, `docs/vpc.md`): the record is not in that replicate, which is not a failure.
    Unfollowed,
    /// A derived series value (a derived-metric check's series view) this replicate has no known
    /// value of at the record, its visit or reference being censored: not compared, and not a
    /// failure (issue #324: it was counted absent, as a failed subject simulation).
    Undefined,
}

/// The simulated values of the design's records.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulatedValues {
    /// One entry per replicate, in replicate order.
    pub values: BTreeMap<RecordKey, Vec<SimulatedValue>>,
    /// The replicates the simulation declares, whether or not each produced a record.
    pub replicates: usize,
    /// Records of a declared time grid (`simulate --sample-grid`): not of the design, left out.
    pub grid_records: usize,
}

/// The simulated values of each record of the design. A record a replicate has no row for is
/// `Absent` there; a time-grid record is left out and counted; any other simulated row for a
/// record the design does not have is refused by name. A simulation that failed as a whole, or
/// drew no random effects or no residual noise, is not a predictive distribution of the records
/// and is refused by name.
pub fn simulated_values(
    report: &SimulationReport,
    records: &[CheckRecord],
    first_endpoint: &str,
) -> Result<SimulatedValues, String> {
    simulated_values_of(report, records.iter().map(CheckRecord::key), first_endpoint)
}

/// Refuses a simulation that failed as a whole, or drew no random effects or no residual noise:
/// it is not a predictive distribution of the records.
pub fn predictive(report: &SimulationReport) -> Result<(), String> {
    if let Some(failure) = &report.simulation_failure {
        return Err(format!("the simulation failed as a whole: {failure}"));
    }
    let p = &report.provenance;
    if !p.with_random_effects || !p.with_residual_noise {
        return Err(format!(
            "the simulation drew {}: a predictive check compares the records with their predictive \
             distribution, which needs both random effects and residual noise",
            match (p.with_random_effects, p.with_residual_noise) {
                (false, false) => "neither random effects nor residual noise",
                (false, true) => "no random effects",
                _ => "no residual noise",
            }
        ));
    }
    Ok(())
}

/// The simulated value of one record: its drawn value, or below or above its template's limit.
pub fn simulated_value(record: &mantra_engine::SimulatedRecord) -> SimulatedValue {
    match (record.simulated_observation, record.record_state) {
        // A `time_to_event` draw censored at the end of follow-up is placed at that time with its
        // value and limit equal to it (issue #387). For any other record the three coincide only
        // where the draw is censored at the record's own limit, which this reads the same way.
        (Some(v), PredictionRecordState::Censored)
            if record.uloq == Some(v) && record.time == v =>
        {
            SimulatedValue::CensoredAt(v)
        }
        (Some(v), PredictionRecordState::Censored) if record.uloq.is_some_and(|u| v > u) => {
            SimulatedValue::CensoredAbove
        }
        (_, PredictionRecordState::Censored) => SimulatedValue::Censored,
        (Some(v), _) => SimulatedValue::Value(v),
        (None, _) => SimulatedValue::Absent,
    }
}

/// [`simulated_values`] for the design's record keys alone.
pub fn simulated_values_of(
    report: &SimulationReport,
    keys: impl IntoIterator<Item = RecordKey>,
    first_endpoint: &str,
) -> Result<SimulatedValues, String> {
    predictive(report)?;
    let replicates = report.provenance.replicates;
    let mut values: BTreeMap<RecordKey, Vec<SimulatedValue>> = keys
        .into_iter()
        .map(|key| (key, vec![SimulatedValue::Absent; replicates]))
        .collect();
    let mut grid_records = 0usize;
    for r in &report.records {
        if r.grid {
            grid_records += 1;
            continue;
        }
        let endpoint = r
            .endpoint
            .as_ref()
            .map(|e| e.0.clone())
            .unwrap_or_else(|| first_endpoint.to_string());
        let key = (r.subject.0.clone(), r.source_row, endpoint);
        let Some(slots) = values.get_mut(&key) else {
            return Err(format!(
                "the simulation has a record (subject {}, row {}, endpoint {}) the observed design does not: \
                 the simulation is not of these events",
                key.0, key.1, key.2
            ));
        };
        let Some(slot) = slots.get_mut(r.replicate) else {
            return Err(format!(
                "the simulation has a record of replicate {} but declares {replicates} replicates",
                r.replicate
            ));
        };
        // The simulator re-derives each drawn value's state against its template record's own
        // limits: a value censored there is censored here, below or above as the limit is.
        *slot = simulated_value(r);
    }
    Ok(SimulatedValues {
        values,
        replicates,
        grid_records,
    })
}

/// An event-time endpoint's record on one side of a check: the event, a right-censoring at its
/// limit, or no value (a failed or unfollowed simulation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EventTime {
    Event(f64),
    Censored(f64),
    Absent,
}

/// An observed record's event time: `Ok(None)` for a state that holds none (missing, excluded,
/// aggregate), refused for a left- or interval-censored one, which has no event-time treatment.
pub fn observed_event_time(r: &CheckRecord) -> Result<Option<EventTime>, String> {
    match (r.state, r.value, r.lloq, r.uloq) {
        (PredictionRecordState::Observed, Some(t), _, _) => Ok(Some(EventTime::Event(t))),
        (PredictionRecordState::Censored, _, None, Some(u)) => Ok(Some(EventTime::Censored(u))),
        (PredictionRecordState::Observed | PredictionRecordState::Censored, ..) => Err(format!(
            "subject {} source row {}: a left- or interval-censored event time has no treatment \
             (only a right-censored one does)",
            r.subject, r.source_row
        )),
        (
            PredictionRecordState::Aggregate
            | PredictionRecordState::Missing
            | PredictionRecordState::Excluded,
            ..,
        ) => Ok(None),
    }
}

/// A simulated value's event time, `uloq` its record's limit; `None` for a value censored below
/// a limit, which has no event-time treatment. A value censored above a limit its record does not
/// declare (a simulation of other events than the record's) is refused.
pub fn simulated_event_time(
    value: SimulatedValue,
    uloq: Option<f64>,
) -> Result<Option<EventTime>, String> {
    Ok(match value {
        SimulatedValue::Value(t) => Some(EventTime::Event(t)),
        SimulatedValue::CensoredAbove => Some(EventTime::Censored(uloq.ok_or(
            "the simulated event time is censored above a limit, and its record declares no \
             upper limit: the simulation is not of the record's events",
        )?)),
        SimulatedValue::CensoredAt(limit) => Some(EventTime::Censored(limit)),
        SimulatedValue::Censored => None,
        // `Undefined` is drawn only by a derived series view, never at an event time.
        SimulatedValue::Absent | SimulatedValue::Unfollowed | SimulatedValue::Undefined => {
            Some(EventTime::Absent)
        }
    })
}
