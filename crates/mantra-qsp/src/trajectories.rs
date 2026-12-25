//! `mantra.qsp-trajectories/v1alpha1`: each experiment's endpoints at the protocol's declared
//! output times, and optionally on an even grid (issue #329, `docs/qsp.md`). The times are
//! compiled as `missing_observation` records through the ordinary compile path and simulated by
//! the engine's deterministic prediction: no record is scored and nothing is drawn.

use crate::compile::{compile, Compiled, Origin};
use crate::measurements::{MeasuredRecord, MeasurementRow, QspMeasurements, MEASUREMENTS_SCHEMA};
use crate::protocol::{QspProtocol, Split};
use mantra_model::{GenericOdeSolverPolicy, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const TRAJECTORIES_SCHEMA: &str = "mantra.qsp-trajectories/v1alpha1";

/// The replicate the output records are compiled under: the model is deterministic, so every
/// replicate of an experiment has one trajectory.
const OUTPUT_REPLICATE: &str = "output";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Trajectories {
    pub schema_version: String,
    pub protocol: String,
    /// The semantic hash of the package simulated.
    pub model_semantic_hash: String,
    /// The SHA-256 of the protocol's canonical JSON.
    pub protocol_digest: String,
    /// The points of the even grid added to each output, when one was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_points: Option<usize>,
    pub experiments: Vec<ExperimentTrajectory>,
    /// With `--fit`: the fit's objective and every measured record with its prediction and
    /// residual at the estimates (`view.rs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted: Option<crate::view::FittedRecords>,
    /// Each equilibrated experiment's residual test under the simulated values (issue #329,
    /// slice 3).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equilibria: Vec<crate::equilibrium::EquilibriumCertificate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentTrajectory {
    pub id: String,
    pub condition: String,
    pub split: Split,
    /// Why the experiment could not be simulated; its endpoints are then empty. A failed
    /// experiment stays in the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub endpoints: Vec<EndpointTrajectory>,
    /// With `--states`: every dynamic state's amount at the experiment's output times.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<QuantityTrajectory>,
    /// With `--fluxes`: every declared reaction's flux at the experiment's output times.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fluxes: Vec<QuantityTrajectory>,
    /// Why the states or fluxes asked for could not be read, when one value could not: then none
    /// of them is written for the experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_failure: Option<String>,
}

/// One state's amount or one reaction's flux over an experiment's output times (each distinct
/// output time once, read at the same place in the event order as the endpoints' values).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantityTrajectory {
    /// The state's or the reaction's id.
    pub id: String,
    /// The amount's unit, or the flux's (amount per time).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub times: Vec<f64>,
    pub values: Vec<f64>,
}

/// The internal quantities `mantra qsp simulate` adds to the endpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraceSelection {
    /// Every dynamic state's amount.
    pub states: bool,
    /// Every declared reaction's flux; refused for a model that declares no reactions.
    pub fluxes: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointTrajectory {
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub times: Vec<f64>,
    /// The model's prediction at each time, residual-free.
    pub values: Vec<f64>,
}

/// The output records of every experiment: each requested endpoint at its declared times and,
/// with `grid_points`, at that many evenly spaced times from the experiment's state start to its
/// last declared time. A time an intervention shares reads the state before it: the record takes
/// an order below the intervention's, which must then declare one.
pub fn output_measurements(
    protocol: &QspProtocol,
    grid_points: Option<usize>,
) -> Result<QspMeasurements> {
    protocol.validate()?;
    if grid_points.is_some_and(|n| n < 2) {
        return Err(MantraError::Validation(
            "an output grid needs at least two points".into(),
        ));
    }
    let mut rows = Vec::new();
    for experiment in &protocol.experiments {
        let start = experiment
            .interventions
            .iter()
            .find(|i| matches!(i.action, crate::protocol::Action::StateStart))
            .map_or(0.0, |i| i.time);
        // At a time shared with interventions, the lowest of their orders; `None` inside when
        // one of them declares none.
        // A state start always executes first, so it never needs an output to be ordered.
        let mut shared: BTreeMap<u64, Option<i32>> = BTreeMap::new();
        for intervention in experiment
            .interventions
            .iter()
            .filter(|i| !matches!(i.action, crate::protocol::Action::StateStart))
        {
            let key = intervention.time.to_bits();
            let order = intervention.order;
            shared
                .entry(key)
                .and_modify(|lowest| {
                    *lowest = match (*lowest, order) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        _ => None,
                    }
                })
                .or_insert(order);
        }
        let mut used: BTreeMap<u64, i32> = BTreeMap::new();
        for output in &experiment.outputs {
            let mut times = output.times.clone();
            if let Some(n) = grid_points {
                let end = output.times.iter().copied().fold(start, f64::max);
                times.extend((0..n).map(|k| start + (end - start) * k as f64 / (n - 1) as f64));
            }
            times.sort_by(f64::total_cmp);
            times.dedup();
            for time in times {
                let order = match shared.get(&time.to_bits()) {
                    None => None,
                    Some(None) => {
                        return Err(MantraError::Validation(format!(
                            "experiment {} reports endpoint {} at {time}, where an intervention \
                             with no `order` acts: give the intervention an order so the output \
                             reads the state before it",
                            experiment.id, output.endpoint
                        )))
                    }
                    Some(Some(lowest)) => {
                        let taken = used.entry(time.to_bits()).or_insert(0);
                        *taken += 1;
                        Some(lowest - *taken)
                    }
                };
                rows.push(MeasurementRow {
                    experiment: experiment.id.clone(),
                    replicate: Some(OUTPUT_REPLICATE.into()),
                    endpoint: output.endpoint.clone(),
                    time,
                    order,
                    weight: None,
                    record_values: Default::default(),
                    record: MeasuredRecord::MissingObservation,
                });
            }
        }
    }
    Ok(QspMeasurements {
        schema_version: MEASUREMENTS_SCHEMA.into(),
        protocol: protocol.id.clone(),
        record_values: Vec::new(),
        rows,
    })
}

/// Simulates the protocol's outputs under `package`'s values, experiments in parallel under the
/// policy's thread request; the result does not depend on it.
pub fn simulate(
    package: &ModelPackage,
    protocol: &QspProtocol,
    grid_points: Option<usize>,
    policy: &RuntimePolicy,
) -> Result<Trajectories> {
    simulate_with(
        package,
        protocol,
        grid_points,
        TraceSelection::default(),
        policy,
    )
}

/// [`simulate`], with the states and reaction fluxes `traces` asks for.
pub fn simulate_with(
    package: &ModelPackage,
    protocol: &QspProtocol,
    grid_points: Option<usize>,
    traces: TraceSelection,
    policy: &RuntimePolicy,
) -> Result<Trajectories> {
    policy.validate()?;
    let outputs = output_measurements(protocol, grid_points)?;
    let compiled = compile(package, protocol, Some(&outputs), None)?;
    let solver = policy.generic_ode_solver;
    let mut trajectories = mantra_exec::scope(policy.num_threads, || {
        let subjects = output_subjects(&compiled);
        trajectories_of(
            &compiled.plan,
            &compiled,
            &subjects,
            protocol,
            &outputs,
            grid_points,
            solver,
        )
    })??;
    if traces.states || traces.fluxes {
        add_traces(
            &mut trajectories,
            &compiled,
            traces,
            solver,
            policy.num_threads.unwrap_or(1),
        )?;
    }
    trajectories.equilibria = crate::equilibrium::certificates(
        &compiled,
        protocol,
        solver,
        policy.num_threads.unwrap_or(1),
    )?;
    Ok(trajectories)
}

/// Per compiled subject, its experiment's place in the report's, and the measurement row of each of
/// its source rows: what every plan's trajectories read of the compilation.
pub(crate) struct OutputSubjects {
    experiments: Vec<usize>,
    origin: BTreeMap<usize, usize>,
}

pub(crate) fn output_subjects(compiled: &Compiled) -> OutputSubjects {
    let place = |subject: &str| {
        compiled
            .report
            .experiments
            .iter()
            .position(|e| e.subjects.iter().any(|s| s.subject == subject))
            .expect("every compiled subject is an experiment's")
    };
    OutputSubjects {
        experiments: compiled
            .population
            .subjects
            .iter()
            .map(|subject| place(&subject.subject.0))
            .collect(),
        origin: compiled
            .report
            .source_rows
            .iter()
            .filter_map(|row| match row.origin {
                Origin::Measurement { index } => Some((row.source_row, index)),
                Origin::ConditionValue { .. }
                | Origin::Intervention { .. }
                | Origin::EquilibrationStart => None,
            })
            .collect(),
    }
}

/// What a trajectory reads of a [`mantra_engine::Prediction`], which also names its subject: a batch
/// holds one of these a record between threads, never a string.
pub(crate) struct OutputValue {
    source_row: usize,
    endpoint: usize,
    time: f64,
    value: f64,
}

pub(crate) fn output_values(predictions: Vec<mantra_engine::Prediction>) -> Vec<OutputValue> {
    predictions
        .iter()
        .map(|prediction| OutputValue {
            source_row: prediction.source_row,
            endpoint: prediction.endpoint,
            time: prediction.time,
            value: prediction.prediction,
        })
        .collect()
}

/// The trajectories of `compiled`'s subjects under `plan`: its own, or a virtual patient's.
pub(crate) fn trajectories_of(
    plan: &mantra_model::ExecutableModelPlan,
    compiled: &Compiled,
    subjects: &OutputSubjects,
    protocol: &QspProtocol,
    outputs: &QspMeasurements,
    grid_points: Option<usize>,
    solver: GenericOdeSolverPolicy,
) -> Result<Trajectories> {
    let simulated = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &compiled.population.subjects,
        |subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
            mantra_engine::simulate_subject(bound.as_ref().unwrap_or(plan), subject, &[], solver)
                .map(output_values)
        },
    );
    trajectories_from(
        plan,
        compiled,
        subjects,
        protocol,
        outputs,
        grid_points,
        simulated,
    )
}

/// The trajectories of the compiled subjects' predictions, given in the population's order.
pub(crate) fn trajectories_from(
    plan: &mantra_model::ExecutableModelPlan,
    compiled: &Compiled,
    subjects: &OutputSubjects,
    protocol: &QspProtocol,
    outputs: &QspMeasurements,
    grid_points: Option<usize>,
    simulated: Vec<Result<Vec<OutputValue>>>,
) -> Result<Trajectories> {
    // Keyed by experiment id, then written in the protocol's order.
    let mut by_id: BTreeMap<String, ExperimentTrajectory> = BTreeMap::new();
    for (&experiment, result) in subjects.experiments.iter().zip(simulated) {
        let experiment = &compiled.report.experiments[experiment];
        let mut endpoints: Vec<EndpointTrajectory> = Vec::new();
        let failure = match result {
            Err(error) => Some(error.to_string()),
            Ok(values) => {
                for prediction in values {
                    let row = &outputs.rows[subjects.origin[&prediction.source_row]];
                    let index = match endpoints.iter().position(|e| e.endpoint == row.endpoint) {
                        Some(index) => index,
                        None => {
                            endpoints.push(EndpointTrajectory {
                                endpoint: row.endpoint.clone(),
                                unit: plan.model.endpoints[prediction.endpoint]
                                    .unit
                                    .as_ref()
                                    .map(|unit| unit.symbol.clone()),
                                times: Vec::new(),
                                values: Vec::new(),
                            });
                            endpoints.len() - 1
                        }
                    };
                    endpoints[index].times.push(prediction.time);
                    endpoints[index].values.push(prediction.value);
                }
                None
            }
        };
        by_id.insert(
            experiment.id.clone(),
            ExperimentTrajectory {
                id: experiment.id.clone(),
                condition: experiment.condition.clone(),
                split: experiment.split,
                failure,
                endpoints,
                states: Vec::new(),
                fluxes: Vec::new(),
                trace_failure: None,
            },
        );
    }
    let experiments = protocol
        .experiments
        .iter()
        .filter_map(|experiment| by_id.remove(&experiment.id))
        .collect();
    Ok(Trajectories {
        schema_version: TRAJECTORIES_SCHEMA.into(),
        protocol: protocol.id.clone(),
        model_semantic_hash: compiled.report.digests.model_semantic_hash.clone(),
        protocol_digest: compiled.report.digests.protocol.clone(),
        grid_points,
        experiments,
        fitted: None,
        equilibria: Vec::new(),
    })
}

/// Each state's declared unit, and each reaction's flux unit: its states' one declared unit per
/// time unit (the event document's, which the model/data boundary holds equal to the model's). A
/// state with no declared unit has none, and so does a reaction whose states declare none or
/// several, or any reaction of a document with no units; nothing is assumed.
fn trace_units(
    plan: &mantra_model::ExecutableModelPlan,
    time: Option<&str>,
) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let Some((declared, reactions)) = plan.model.components.iter().find_map(|c| match c {
        mantra_model::StructuralComponent::GenericOde {
            state_units,
            reactions,
            ..
        } => Some((state_units, reactions)),
        _ => None,
    }) else {
        return Default::default();
    };
    let states: BTreeMap<String, String> = declared
        .iter()
        .map(|(state, unit)| (state.0.clone(), unit.symbol.clone()))
        .collect();
    let fluxes = reactions
        .iter()
        .filter_map(|reaction| {
            let mut units = reaction
                .stoichiometry
                .keys()
                .map(|state| states.get(&state.0));
            let (time, first) = (time?, units.next()??);
            if !units.all(|unit| unit == Some(first)) {
                return None;
            }
            let amount = if first.contains(['/', '.']) {
                format!("({first})")
            } else {
                first.clone()
            };
            Some((reaction.id.0.clone(), format!("{amount}/{time}")))
        })
        .collect();
    (states, fluxes)
}

/// Reads the states and fluxes `traces` asks for at every output record, through the engine's
/// output trace (`state` and `reaction` row sources), on the side before the record in the event
/// order: the place the endpoints' values are read, so an output at an intervention's time reads
/// both before it. Each distinct time of an experiment is written once.
fn add_traces(
    trajectories: &mut Trajectories,
    compiled: &Compiled,
    traces: TraceSelection,
    solver: GenericOdeSolverPolicy,
    threads: usize,
) -> Result<()> {
    use mantra_engine::output_trace::{
        compute_output_traces, ComponentFlow, EventSelector, OutputTraceInputs, OutputTraceRequest,
        RecordClass, RowQuantity, RowSource, Side, TraceContext, TraceSchedule, ValueStatus,
        OUTPUT_TRACE_REQUEST_SCHEMA,
    };
    use mantra_types::SemanticId;
    let plan = &compiled.plan;
    let states = if traces.states {
        crate::equilibrium::state_names(plan)
    } else {
        Vec::new()
    };
    let reactions: Vec<String> = if traces.fluxes {
        let declared = match &plan.kernel {
            mantra_model::CompiledComponent::GenericOde(ode) => ode.reactions.as_ref(),
            _ => None,
        };
        let Some(declared) = declared else {
            return Err(MantraError::Validation(
                "the model declares no reactions: fluxes are read only from declared reactions, \
                 never inferred from the derivatives (`docs/qsp.md`, \"Reaction declarations\")"
                    .into(),
            ));
        };
        declared.ids.iter().map(|id| id.0.clone()).collect()
    } else {
        Vec::new()
    };
    let (state_units, flux_units) = trace_units(
        plan,
        compiled.events.units.as_ref().map(|u| u.time.as_str()),
    );
    let mut row_quantities = Vec::new();
    for state in &states {
        row_quantities.push(RowQuantity {
            id: SemanticId(format!("state:{state}")),
            source: RowSource::State {
                compartment: SemanticId(state.clone()),
            },
            unit: None,
        });
    }
    for reaction in &reactions {
        row_quantities.push(RowQuantity {
            id: SemanticId(format!("flux:{reaction}")),
            source: RowSource::ComponentFlow {
                flow: ComponentFlow::Reaction {
                    reaction: SemanticId(reaction.clone()),
                },
            },
            unit: None,
        });
    }
    let request = OutputTraceRequest {
        schema_version: OUTPUT_TRACE_REQUEST_SCHEMA.into(),
        context: TraceContext::TypicalForSubject,
        schedule: TraceSchedule::Events {
            selector: EventSelector {
                record_classes: vec![RecordClass::Missing],
                ..EventSelector::default()
            },
            record_side: Side::Before,
        },
        row_quantities,
        subject_quantities: Vec::new(),
        run_quantities: Vec::new(),
    };
    let inputs = OutputTraceInputs {
        model_hash: String::new(),
        event_fingerprint: String::new(),
        solver,
        threads,
        evaluation: None,
    };
    let report = compute_output_traces(plan, &compiled.population, &request, &inputs)?;
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    for failure in &report.failures {
        failures
            .entry(failure.subject.clone())
            .or_insert_with(|| failure.message.clone());
    }
    // Each experiment's rows, in the trace's order (the subject's event order).
    let mut read: BTreeMap<String, (Vec<QuantityTrajectory>, Vec<QuantityTrajectory>)> =
        BTreeMap::new();
    let mut seen: BTreeMap<String, std::collections::BTreeSet<u64>> = BTreeMap::new();
    for row in &report.rows {
        let Some((experiment, _)) = compiled.experiment_of(&row.subject) else {
            continue;
        };
        if failures.contains_key(&row.subject) {
            continue;
        }
        if !seen
            .entry(experiment.id.clone())
            .or_default()
            .insert(row.time.to_bits())
        {
            continue;
        }
        let entry = read.entry(experiment.id.clone()).or_insert_with(|| {
            let make = |ids: &[String], units: &BTreeMap<String, String>| {
                ids.iter()
                    .map(|id| QuantityTrajectory {
                        id: id.clone(),
                        unit: units.get(id).cloned(),
                        times: Vec::new(),
                        values: Vec::new(),
                    })
                    .collect::<Vec<_>>()
            };
            (make(&states, &state_units), make(&reactions, &flux_units))
        });
        let mut push = |set: &mut Vec<QuantityTrajectory>, prefix: &str| {
            for quantity in set.iter_mut() {
                let key = format!("{prefix}:{}", quantity.id);
                let value = row.values.iter().find(|v| v.id.0 == key);
                match value.map(|v| (v.status, v.value, v)) {
                    Some((ValueStatus::Ok, Some(x), v)) => {
                        if quantity.unit.is_none() {
                            quantity.unit = v.unit.clone();
                        }
                        quantity.times.push(row.time);
                        quantity.values.push(x);
                    }
                    other => {
                        let reason = other
                            .and_then(|(_, _, v)| v.reason.clone())
                            .unwrap_or_else(|| "no value".into());
                        failures.entry(row.subject.clone()).or_insert_with(|| {
                            format!("{} at time {}: {reason}", quantity.id, row.time)
                        });
                    }
                }
            }
        };
        push(&mut entry.0, "state");
        push(&mut entry.1, "flux");
    }
    for experiment in &mut trajectories.experiments {
        let failed = compiled
            .report
            .experiments
            .iter()
            .find(|e| e.id == experiment.id)
            .and_then(|e| e.subjects.iter().find_map(|s| failures.get(&s.subject)));
        if let Some(reason) = failed {
            experiment.trace_failure = Some(reason.clone());
            continue;
        }
        if let Some((states, fluxes)) = read.remove(&experiment.id) {
            experiment.states = states;
            experiment.fluxes = fluxes;
        }
    }
    Ok(())
}
