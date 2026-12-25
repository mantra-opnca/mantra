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
//!
//! A `newton` or `auto` equilibration is a root the engine finds at the state start itself
//! (`mantra_model::equilibrium`). Its certificate repeats that solve on values under the same
//! conditions (a pre-condition's, where one is declared) and reports each attempt, the conserved
//! totals held, the residual at the root and the eigenvalues of the dynamics' Jacobian on the
//! directions the totals leave free: a root is `stable` where every one has a negative real part,
//! `marginal` where the largest real part is within [`MARGINAL_RELATIVE`] of the largest modulus,
//! `unstable` past it, `nonphysical` with a state below `-absolute_floor`. Whether the root is the
//! only one reachable is not checked (`multiplicity: not_checked`).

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

/// The relative band around zero in which the largest real part of the free spectrum makes a
/// root `marginal`: a fraction of the spectrum's largest modulus.
pub const MARGINAL_RELATIVE: f64 = 1e-8;

/// What a root equilibration's root is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RootClass {
    /// Every free eigenvalue has a negative real part.
    Stable,
    /// The largest real part is within the marginal band of zero.
    Marginal,
    /// An eigenvalue's real part is positive past the marginal band.
    Unstable,
    /// A state is below `-absolute_floor`; the engine refuses it as a start.
    Nonphysical,
}

/// Whether the root's uniqueness was examined: never, so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Multiplicity {
    NotChecked,
}

/// An eigenvalue of the dynamics' Jacobian at the root, on the free directions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Eigenvalue {
    pub re: f64,
    pub im: f64,
}

/// What a root equilibration's solve found: every attempt, the totals held, the root's class and
/// its free spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RootReport {
    pub attempts: Vec<mantra_model::equilibrium::RootAttempt>,
    /// Each conserved total held, as the compiler names it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conserved: Vec<String>,
    /// Absent where no root was found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<RootClass>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free_spectrum: Vec<Eigenvalue>,
    pub multiplicity: Multiplicity,
}

/// The residual test of one equilibrated experiment's run or root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquilibriumCertificate {
    pub experiment: String,
    pub method: EquilibrationMethod,
    /// `integrate` only: the run's length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// The condition a root was found under, where it is not the experiment's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_condition: Option<String>,
    /// `newton` and `auto` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<RootReport>,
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

/// Whether [`certificates`] has anything to read.
pub(crate) fn any_equilibrated(protocol: &QspProtocol) -> bool {
    let equilibrated = |policy: &_| matches!(policy, InitialStatePolicy::Equilibrated(_));
    protocol
        .experiments
        .iter()
        .any(|experiment| equilibrated(&experiment.initial_state))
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
                if equilibration.run_duration().is_none() {
                    out.push(root_certificate(
                        plan,
                        protocol,
                        &population.subjects[0],
                        &states,
                        &experiment.id,
                        equilibration,
                        time,
                    )?);
                    continue;
                }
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
        duration: e.run_duration(),
        pre_condition: e.pre_condition.clone(),
        root: None,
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
        duration: equilibration.run_duration(),
        pre_condition: None,
        root: None,
        time,
        residual_tolerance: equilibration.residual_tolerance,
        absolute_floor: equilibration.absolute_floor,
        residual: Some(residual),
        passed: residual.is_finite() && residual <= equilibration.residual_tolerance,
        states: out,
        failure: None,
    })
}

/// The certificate of a root equilibration: the engine's solve repeated on values under the
/// state start's conditions.
fn root_certificate(
    plan: &mantra_model::ExecutableModelPlan,
    protocol: &QspProtocol,
    subject: &mantra_data::SubjectEvents,
    states: &[String],
    experiment: &str,
    equilibration: &Equilibration,
    time: f64,
) -> Result<EquilibriumCertificate> {
    let mut request = mantra_types::equilibration::StartEquilibration {
        method: match equilibration.method {
            EquilibrationMethod::Auto => mantra_types::equilibration::RootMethod::Auto,
            EquilibrationMethod::Newton | EquilibrationMethod::Integrate => {
                mantra_types::equilibration::RootMethod::Newton
            }
        },
        residual_tolerance: equilibration.residual_tolerance,
        absolute_floor: equilibration.absolute_floor,
        max_iterations: equilibration.max_iterations.unwrap_or(1),
        covariates: Default::default(),
        assignment: equilibration.assignment.clone(),
    };
    if let Some(pre) = &equilibration.pre_condition {
        let condition = protocol
            .condition(pre)
            .expect("a pre-condition is validated against the protocol");
        for (covariate, value) in &condition.values {
            if let mantra_data::SeriesValue::Number(number) = value {
                request.covariates.insert(covariate.clone(), *number);
            }
        }
    }
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let plan = bound.as_ref().unwrap_or(plan);
    let fixed = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    let random = plan.eta_ids.iter().map(|id| (id.clone(), 0.0)).collect();
    let mut certificate = failed(experiment.to_string(), equilibration, time, "");
    certificate.failure = None;
    let report = |attempts, conserved, class, free_spectrum| RootReport {
        attempts,
        conserved,
        class,
        free_spectrum,
        multiplicity: Multiplicity::NotChecked,
    };
    let equilibrium = match plan.equilibrium_at(&fixed, &random, time, &request) {
        Ok(equilibrium) => equilibrium,
        Err(error) => {
            certificate.failure = Some(error.to_string());
            certificate.root = Some(report(Vec::new(), Vec::new(), None, Vec::new()));
            return Ok(certificate);
        }
    };
    let spectrum: Vec<Eigenvalue> = equilibrium
        .free_spectrum()
        .into_iter()
        .map(|(re, im)| Eigenvalue { re, im })
        .collect();
    let modulus = spectrum
        .iter()
        .map(|z| mantra_types::math::hypot(z.re, z.im))
        .fold(0.0_f64, f64::max);
    let abscissa = spectrum
        .iter()
        .map(|z| z.re)
        .fold(f64::NEG_INFINITY, f64::max);
    let class = if equilibrium
        .root
        .iter()
        .any(|x| *x < -equilibration.absolute_floor)
    {
        RootClass::Nonphysical
    } else if spectrum.is_empty() || abscissa.abs() <= MARGINAL_RELATIVE * modulus {
        RootClass::Marginal
    } else if abscissa < 0.0 {
        RootClass::Stable
    } else {
        RootClass::Unstable
    };
    let names: Vec<&str> = equilibrium.states.iter().map(|s| s.0.as_str()).collect();
    certificate.states = states
        .iter()
        .filter_map(|state| {
            let i = names.iter().position(|n| n == state)?;
            let amount = equilibrium.root[i];
            let rate = equilibrium.rates[i];
            Some(EquilibriumState {
                state: state.clone(),
                amount,
                rate,
                scaled_rate: rate.abs() / (amount.abs() + equilibration.absolute_floor),
            })
        })
        .collect();
    certificate.residual = Some(equilibrium.residual);
    certificate.passed = equilibrium.residual <= equilibration.residual_tolerance;
    certificate.root = Some(report(
        equilibrium.attempts.clone(),
        equilibrium
            .conservation
            .iter()
            .map(|row| row.source.clone())
            .collect(),
        Some(class),
        spectrum,
    ));
    Ok(certificate)
}
