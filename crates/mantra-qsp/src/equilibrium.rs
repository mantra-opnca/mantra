//! The equilibrium certificate of an equilibrated experiment (issue #329, slice 3; `docs/qsp.md`,
//! "Equilibrated initial states").
//!
//! An `integrate` equilibration runs the model for its declared duration under the experiment's
//! condition before the experiment's state start; the compile path writes that run into the
//! events, so every engine path (simulation, every derivative order of the objective) reads the
//! run's end as the experiment's initial state with the run's own exact sensitivities. Whether the
//! run reached an equilibrium is checked here, at the experiment's state start, never assumed: the
//! state and its net rate of change from the dynamics alone are read through the output trace
//! (`state`, `net_internal_rate`, the state before any intervention at that time), and the scaled
//! residual `max_i |dx_i/dt| / (|x_i| + absolute_floor)` must not exceed the declared tolerance. A
//! certificate that fails is reported with its residual, never dropped.

use crate::compile::{subject_id, Compiled};
use crate::protocol::{Equilibration, EquilibrationMethod, InitialStatePolicy, QspProtocol};
use mantra_engine::output_trace::{
    compute_output_traces, ComponentFlow, OutputTraceInputs, OutputTraceRequest, RowQuantity,
    RowSource, Side, TraceContext, TraceSchedule, ValueStatus,
};
use mantra_model::GenericOdeSolverPolicy;
use mantra_types::{Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One state at an equilibrated experiment's state start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumState {
    pub state: String,
    pub amount: f64,
    /// `dx/dt` from the dynamics alone, in the state's unit per protocol time unit.
    pub rate: f64,
    /// `|rate| / (|amount| + absolute_floor)`.
    pub scaled_rate: f64,
}

/// The residual test of one equilibrated experiment's run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumCertificate {
    pub experiment: String,
    pub method: EquilibrationMethod,
    pub duration: f64,
    /// The experiment's state start, where the run ends and the test is read.
    pub time: f64,
    pub residual_tolerance: f64,
    pub absolute_floor: f64,
    /// The largest scaled rate; absent where the test could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// Whether the residual is within the tolerance.
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<EquilibriumState>,
    /// Why the test could not be read (a failed run), when it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The component's dynamic states, in plan order: a `generic_ode`'s compartments without its
/// output quadratures, or a kernel's compartments.
pub(crate) fn state_names(plan: &mantra_model::ExecutableModelPlan) -> Vec<String> {
    match &plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => ode.compartments
            [..ode.compartments.len() - ode.quadratures]
            .iter()
            .map(|c| c.0.clone())
            .collect(),
        kernel => kernel.compartment_names(),
    }
}

/// The certificate of every equilibrated experiment, in protocol order, under `compiled.plan`'s
/// values. The model is deterministic, so one replicate stands for the experiment.
pub fn certificates(
    compiled: &Compiled,
    protocol: &QspProtocol,
    solver: GenericOdeSolverPolicy,
    threads: usize,
) -> Result<Vec<EquilibriumCertificate>> {
    let plan = &compiled.plan;
    let states = state_names(plan);
    let mut out = Vec::new();
    for experiment in &protocol.experiments {
        let InitialStatePolicy::Equilibrated(equilibration) = &experiment.initial_state else {
            continue;
        };
        let time = experiment
            .interventions
            .iter()
            .find(|i| matches!(i.action, crate::protocol::Action::StateStart))
            .map_or(0.0, |i| i.time);
        let subject = compiled
            .population
            .subjects
            .iter()
            .find(|s| {
                s.subject.0.starts_with(&format!("{}#", experiment.id))
                    || s.subject.0 == subject_id(&experiment.id, "1")
            })
            .cloned();
        let certificate = match subject {
            None => failed(experiment.id.clone(), equilibration, time, "no subject"),
            Some(subject) => {
                let population = mantra_data::SegmentedPopulation {
                    subjects: vec![subject],
                    ..compiled.population.clone()
                };
                certificate(
                    plan,
                    &population,
                    &states,
                    &experiment.id,
                    equilibration,
                    time,
                    solver,
                    threads,
                )?
            }
        };
        out.push(certificate);
    }
    Ok(out)
}

fn failed(
    experiment: String,
    e: &Equilibration,
    time: f64,
    reason: &str,
) -> EquilibriumCertificate {
    EquilibriumCertificate {
        experiment,
        method: e.method,
        duration: e.duration,
        time,
        residual_tolerance: e.residual_tolerance,
        absolute_floor: e.absolute_floor,
        residual: None,
        passed: false,
        states: Vec::new(),
        failure: Some(reason.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn certificate(
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    states: &[String],
    experiment: &str,
    equilibration: &Equilibration,
    time: f64,
    solver: GenericOdeSolverPolicy,
    threads: usize,
) -> Result<EquilibriumCertificate> {
    let mut row_quantities = Vec::new();
    for state in states {
        row_quantities.push(RowQuantity {
            id: SemanticId(format!("amount:{state}")),
            source: RowSource::State {
                compartment: SemanticId(state.clone()),
            },
            unit: None,
        });
        row_quantities.push(RowQuantity {
            id: SemanticId(format!("rate:{state}")),
            source: RowSource::ComponentFlow {
                flow: ComponentFlow::NetInternalRate {
                    compartment: SemanticId(state.clone()),
                },
            },
            unit: None,
        });
    }
    let request = OutputTraceRequest {
        schema_version: mantra_engine::output_trace::OUTPUT_TRACE_REQUEST_SCHEMA.into(),
        context: TraceContext::TypicalForSubject,
        schedule: TraceSchedule::Times {
            values: vec![time],
            event_side: Side::Before,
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
    let report = compute_output_traces(plan, population, &request, &inputs)?;
    if let Some(failure) = report.failures.first() {
        return Ok(failed(
            experiment.to_string(),
            equilibration,
            time,
            &failure.message,
        ));
    }
    let Some(row) = report.rows.first() else {
        return Ok(failed(
            experiment.to_string(),
            equilibration,
            time,
            "the trace wrote no row at the state start",
        ));
    };
    let value = |id: &str| -> std::result::Result<f64, String> {
        let quantity = row
            .values
            .iter()
            .find(|v| v.id.0 == id)
            .ok_or_else(|| format!("{id} is missing"))?;
        match (quantity.status, quantity.value) {
            (ValueStatus::Ok, Some(v)) => Ok(v),
            _ => Err(quantity
                .reason
                .clone()
                .unwrap_or_else(|| format!("{id} is unavailable"))),
        }
    };
    let mut out = Vec::new();
    for state in states {
        let read = value(&format!("amount:{state}"))
            .and_then(|amount| value(&format!("rate:{state}")).map(|rate| (amount, rate)));
        match read {
            Ok((amount, rate)) => out.push(EquilibriumState {
                state: state.clone(),
                amount,
                rate,
                scaled_rate: rate.abs() / (amount.abs() + equilibration.absolute_floor),
            }),
            Err(reason) => return Ok(failed(experiment.to_string(), equilibration, time, &reason)),
        }
    }
    let residual = out.iter().map(|s| s.scaled_rate).fold(0.0f64, f64::max);
    Ok(EquilibriumCertificate {
        experiment: experiment.to_string(),
        method: equilibration.method,
        duration: equilibration.duration,
        time,
        residual_tolerance: equilibration.residual_tolerance,
        absolute_floor: equilibration.absolute_floor,
        residual: Some(residual),
        passed: residual.is_finite() && residual <= equilibration.residual_tolerance,
        states: out,
        failure: None,
    })
}
