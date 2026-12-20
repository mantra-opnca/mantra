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
    policy.generic_ode_solver.tolerances.validate()?;
    let outputs = output_measurements(protocol, grid_points)?;
    let compiled = compile(package, protocol, Some(&outputs), None)?;
    let solver = policy.generic_ode_solver;
    let mut trajectories = mantra_exec::scope(policy.num_threads, || {
        trajectories_of(&compiled, protocol, &outputs, grid_points, solver)
    })??;
    trajectories.equilibria = crate::equilibrium::certificates(
        &compiled,
        protocol,
        solver,
        policy.num_threads.unwrap_or(1),
    )?;
    Ok(trajectories)
}

fn trajectories_of(
    compiled: &Compiled,
    protocol: &QspProtocol,
    outputs: &QspMeasurements,
    grid_points: Option<usize>,
    solver: GenericOdeSolverPolicy,
) -> Result<Trajectories> {
    let plan = &compiled.plan;
    let simulated = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &compiled.population.subjects,
        |subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
            mantra_engine::simulate_subject(bound.as_ref().unwrap_or(plan), subject, &[], solver)
        },
    );
    let origin: BTreeMap<usize, usize> = compiled
        .report
        .source_rows
        .iter()
        .filter_map(|row| match row.origin {
            Origin::Measurement { index } => Some((row.source_row, index)),
            Origin::ConditionValue { .. }
            | Origin::Intervention { .. }
            | Origin::EquilibrationStart => None,
        })
        .collect();
    // Keyed by experiment id, then written in the protocol's order.
    let mut by_id: BTreeMap<String, ExperimentTrajectory> = BTreeMap::new();
    for (subject, result) in compiled.population.subjects.iter().zip(simulated) {
        let (experiment, _) = compiled
            .experiment_of(&subject.subject.0)
            .expect("every compiled subject is an experiment's");
        let mut endpoints: Vec<EndpointTrajectory> = Vec::new();
        let failure = match result {
            Err(error) => Some(error.to_string()),
            Ok(predictions) => {
                for prediction in predictions {
                    let row = &outputs.rows[origin[&prediction.source_row]];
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
                    endpoints[index].values.push(prediction.prediction);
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
