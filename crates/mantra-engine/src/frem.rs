//! A subject's FREM covariates (issue #212): checked against the event document once per
//! population, bound once per subject.
//!
//! A FREM covariate is a declared, time-invariant, numeric covariate the model never reads: the
//! joint block scores it. Unlike a covariate an expression reads (issue #187), it may admit
//! declared missing states, since a missing value is marginalized out of the joint Gaussian
//! exactly: the subject's covariate term simply leaves its row out.

use mantra_data::SegmentedPopulation;
use mantra_data::{DeclaredValueType, EventDeclarations, EventKind, SeriesValue, SubjectEvents};
use mantra_model::frem::SubjectFremBinding;
use mantra_model::ExecutableModelPlan;
use mantra_model::RuntimePolicy;
use mantra_types::{math, MantraError, Result, SemanticId, SubjectId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rng::KeyedRng;
use crate::simulate::{
    SimulationConfig, SimulationFailure, SimulationProvenance, SimulationReport,
};

/// Checks each FREM covariate of `plan` against `declarations` and records the scale of its
/// recorded unit in the declared one (`c_declared = scale * c_recorded`); a plan without FREM is
/// returned as it is.
pub fn bind_frem_declarations(
    plan: ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<ExecutableModelPlan> {
    bind_trajectory_declarations(&plan, declarations)?;
    let Some(block) = plan.frem() else {
        return Ok(plan);
    };
    let mut scales = Vec::with_capacity(block.dimension());
    for covariate in &block.covariates {
        let name = &covariate.covariate.0;
        if declarations.series(name).is_some() {
            return Err(MantraError::Unsupported(format!(
                "FREM covariate {name} is declared as a time-varying series; a baseline FREM \
                 covariate is a time-invariant `covariates` declaration with one value per \
                 subject (issue #212)"
            )));
        }
        let declaration = declarations.covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {name} is modelled, but the event document declares no such \
                 covariate"
            ))
        })?;
        let DeclaredValueType::Numeric { unit, lower, .. } = &declaration.value else {
            return Err(MantraError::Unsupported(format!(
                "FREM covariate {name} is declared {}: a FREM covariate has a Gaussian \
                 coordinate, so it must be numeric (a categorical covariate needs its own \
                 distribution, which issue #212 leaves out)",
                match declaration.value {
                    DeclaredValueType::Categorical { .. } => "categorical",
                    _ => "a marker",
                }
            )));
        };
        if matches!(
            covariate.transform,
            mantra_model::frem::FremTransform::Log { .. }
        ) && !lower.is_some_and(|lower| lower > 0.0)
        {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is log-transformed, so its declaration must bound it \
                 below by a positive number (`lower`); a value at or below zero has no \
                 coordinate"
            )));
        }
        let recorded = Unit {
            symbol: unit.clone(),
        }
        .signature()
        .map_err(|error| {
            MantraError::Validation(format!(
                "FREM covariate {name}'s declared unit {unit}: {error}"
            ))
        })?;
        let declared = covariate.unit.signature()?;
        if recorded.dimension() != declared.dimension() {
            return Err(MantraError::Validation(format!(
                "FREM covariate {name} is recorded in {unit}, which is not a unit of the same \
                 dimension as the model's {}",
                covariate.unit.symbol
            )));
        }
        scales.push(recorded.scale() / declared.scale());
    }
    plan.with_frem_recorded_scales(scales)
}

/// A plan's FREM trajectories against the event document's declarations (issue #212, Stage 2):
/// each trajectory's covariate is a declared measured covariate in the endpoint's unit, and every
/// measured covariate the document declares has a trajectory that observes it.
fn bind_trajectory_declarations(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    for trajectory in plan.frem_trajectories() {
        let name = &trajectory.covariate.0;
        let declaration = declarations.measured_covariate(name).ok_or_else(|| {
            MantraError::Validation(format!(
                "the model describes measured covariate {name} by a trajectory, but the event \
                 document declares no measured covariate {name} (`measured_covariates`)"
            ))
        })?;
        let DeclaredValueType::Numeric { unit, lower, .. } = &declaration.value else {
            unreachable!("a measured covariate is declared numeric");
        };
        if trajectory.domain == mantra_model::frem_trajectory::FremTrajectoryDomain::Positive
            && !lower.is_some_and(|lower| lower >= 0.0)
        {
            return Err(MantraError::Validation(format!(
                "measured covariate {name}'s trajectory is positive, so its declaration must bound \
                 it below by zero or more (`lower`)"
            )));
        }
        if let Some(endpoint_unit) = &plan.model.endpoints[trajectory.endpoint].unit {
            let recorded = Unit {
                symbol: unit.clone(),
            }
            .signature()
            .map_err(|error| {
                MantraError::Validation(format!("measured covariate {name}'s unit {unit}: {error}"))
            })?;
            let modelled = endpoint_unit.signature()?;
            if recorded.dimension() != modelled.dimension() || recorded.scale() != modelled.scale()
            {
                return Err(MantraError::Validation(format!(
                    "measured covariate {name} is recorded in {unit}, but its trajectory's \
                     endpoint {} is in {}; record the measurements in the endpoint's unit",
                    trajectory.endpoint_id.0, endpoint_unit.symbol
                )));
            }
        }
    }
    for declaration in &declarations.measured_covariates {
        if plan.frem_trajectory(&declaration.id).is_none() {
            return Err(MantraError::Validation(format!(
                "the event document measures covariate {}, but the model declares no FREM \
                 trajectory for it; a measurement is an observation of a modelled trajectory",
                declaration.id
            )));
        }
    }
    Ok(())
}

/// One subject's covariate measurements against their trajectories' declarations (issue #212,
/// Stage 2): each lies in its observation window, and a positive trajectory's values are
/// positive.
pub fn check_trajectory_measurements(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<()> {
    if plan.frem_trajectories().is_empty() {
        return Ok(());
    }
    for record in &subject.events {
        let Some(endpoint) = &record.endpoint else {
            continue;
        };
        // A measurement names its covariate; a record built in code may name the trajectory's
        // endpoint itself, and is checked the same.
        let Some(trajectory) = plan.frem_trajectories().iter().find(|trajectory| {
            trajectory.covariate == *endpoint || trajectory.endpoint_id == *endpoint
        }) else {
            continue;
        };
        let window = trajectory.window;
        if record.time < window.start || record.time > window.end {
            return Err(MantraError::Validation(format!(
                "subject {} source row {}: a measurement of {} at time {} lies outside its \
                 trajectory's observation window [{}, {}]",
                subject.subject.0,
                record.source_row,
                trajectory.covariate.0,
                record.time,
                window.start,
                window.end
            )));
        }
        if let EventKind::Observation { value } = record.event {
            if trajectory.domain == mantra_model::frem_trajectory::FremTrajectoryDomain::Positive
                && value <= 0.0
            {
                return Err(MantraError::Validation(format!(
                    "subject {} source row {}: measurement {value} of {} is not positive, but its \
                     trajectory's domain is",
                    subject.subject.0, record.source_row, trajectory.covariate.0
                )));
            }
        }
    }
    Ok(())
}

/// One subject's FREM binding from its `covariate_value` records: one record per FREM covariate
/// (the event document's own rule), a value or a declared missing state.
pub fn subject_frem_binding(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Option<SubjectFremBinding>> {
    let Some(block) = plan.frem() else {
        return Ok(None);
    };
    let mut binding = SubjectFremBinding::default();
    for (k, covariate) in block.covariates.iter().enumerate() {
        let scale = covariate.recorded_scale.ok_or_else(|| {
            MantraError::Validation(format!(
                "FREM covariate {} was not checked against the event document's declarations \
                 before a subject was bound (issue #212); bind the plan to the population first",
                covariate.covariate.0
            ))
        })?;
        let mut records = subject
            .events
            .iter()
            .filter_map(|record| match &record.event {
                EventKind::CovariateValue {
                    covariate: id,
                    value,
                    missing,
                } if *id == covariate.covariate.0 => Some((value, missing)),
                _ => None,
            });
        let (Some(record), None) = (records.next(), records.next()) else {
            return Err(MantraError::Validation(format!(
                "subject {} must carry exactly one covariate_value record for FREM covariate {}",
                subject.subject.0, covariate.covariate.0
            )));
        };
        match record {
            (Some(SeriesValue::Number(value)), None) => {
                let declared = scale * value;
                binding.observed.push(k);
                binding
                    .coordinates
                    .push(covariate.transform.coordinate(declared)?);
                binding.log_jacobian +=
                    covariate.transform.log_jacobian(declared) + math::ln(scale);
            }
            (None, Some(_)) => {}
            _ => {
                return Err(MantraError::Validation(format!(
                    "subject {}'s FREM covariate {} must be a number or a declared missing state",
                    subject.subject.0, covariate.covariate.0
                )))
            }
        }
    }
    Ok(Some(binding))
}

/// Attaches a FREM plan's objective declaration to a population evaluation (issue #212).
pub(crate) fn declare_frem_objective(
    model: &ExecutableModelPlan,
    evaluation: &mut crate::PopulationEvaluation,
) {
    let Some(block) = model.frem() else {
        return;
    };
    let mut declaration = block.objective_declaration();
    declaration.covariate_density_nll = evaluation
        .subjects
        .iter()
        .map(|subject| subject.covariate_density_nll)
        .sum();
    evaluation.frem = Some(Box::new(declaration));
}

/// The schema of a [`FremSimulationReport`].
pub const FREM_SIMULATION_REPORT_SCHEMA: &str = "mantra.frem-simulation-report/v1alpha1";

/// Which experiment a FREM simulation runs (issue #212). Neither is a default: the two answer
/// different questions, and a report always says which it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremSimulationExperiment {
    /// The joint model: each subject's response effects and covariate coordinates drawn
    /// together, `w ~ N(0, I)`, `eta = Lee w`, `z = mu + Lze w + Lzz u`, `c = h^-1(z)`; the
    /// covariates the events record are not read, and the drawn ones are reported.
    Joint,
    /// The response model given each subject's recorded covariates: `eta | z_O`, the Gaussian
    /// conditional `N(B_O (z_O - mu_O), V_O)` of the joint block (`w` from its posterior given
    /// `z_O`), a subject with every covariate missing drawing from the marginal `N(0, Omega)`.
    ConditionalOnRecordedCovariates,
}

impl FremSimulationExperiment {
    pub fn description(self) -> &'static str {
        match self {
            Self::Joint => {
                "joint: response effects and covariate coordinates drawn from the joint block; \
                 recorded covariates not read"
            }
            Self::ConditionalOnRecordedCovariates => {
                "conditional: response effects drawn from their conditional distribution given \
                 each subject's recorded covariates (marginal where none is recorded)"
            }
        }
    }
}

/// One simulated covariate value of a joint FREM simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulatedFremCovariate {
    pub replicate: usize,
    pub subject: SubjectId,
    pub covariate: SemanticId,
    /// In the model's declared unit for the covariate.
    pub value: f64,
    pub unit: Unit,
    /// Its Gaussian coordinate `z = h(c)`.
    pub coordinate: f64,
}

/// A FREM simulation: the experiment it ran, the response records, and for the joint experiment
/// the covariates drawn with them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremSimulationReport {
    pub schema_version: String,
    pub experiment: FremSimulationExperiment,
    pub experiment_description: String,
    pub simulation: SimulationReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<SimulatedFremCovariate>,
}

type SubjectDraw = (
    Vec<crate::simulate::SimulatedRecord>,
    Vec<SimulatedFremCovariate>,
);

/// One subject's replicate of a FREM simulation.
fn simulate_frem_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    experiment: FremSimulationExperiment,
) -> Result<SubjectDraw> {
    let block = model
        .frem()
        .ok_or_else(|| MantraError::Validation("not a FREM plan".into()))?;
    let q = block.response_dimension;
    let mut rng = KeyedRng::new(
        config.seed,
        config.run_id.as_deref(),
        replicate,
        &subject.subject.0,
        "random_effects",
    );
    let lee = model.omega_lower()?.to_vec();
    let draws = config.with_random_effects;
    match experiment {
        FremSimulationExperiment::Joint => {
            let w = if draws {
                rng.sample_standard_normal_vector(q)
            } else {
                vec![0.0; q]
            };
            let mut covariate_rng = KeyedRng::new(
                config.seed,
                config.run_id.as_deref(),
                replicate,
                &subject.subject.0,
                "frem_covariates",
            );
            let k = block.dimension();
            let u = if draws {
                covariate_rng.sample_standard_normal_vector(k)
            } else {
                vec![0.0; k]
            };
            let eta: Vec<f64> = (0..q)
                .map(|i| (0..=i).map(|j| lee[i][j] * w[j]).sum())
                .collect();
            let mut covariates = Vec::with_capacity(k);
            for (index, covariate) in block.covariates.iter().enumerate() {
                let row = &block.rows[index];
                let coordinate = block.means[index]
                    + (0..q).map(|j| row[j] * w[j]).sum::<f64>()
                    + (0..k).map(|c| row[q + c] * u[c]).sum::<f64>();
                covariates.push(SimulatedFremCovariate {
                    replicate,
                    subject: subject.subject.clone(),
                    covariate: covariate.covariate.clone(),
                    value: covariate.transform.value(coordinate),
                    unit: covariate.unit.clone(),
                    coordinate,
                });
            }
            let records =
                crate::simulate::simulate_subject_at_eta(model, subject, replicate, config, &eta)?;
            Ok((records, covariates))
        }
        FremSimulationExperiment::ConditionalOnRecordedCovariates => {
            let bound = crate::covariates::bind_subject_covariates(model, subject)?
                .unwrap_or_else(|| model.clone());
            let term = bound
                .frem_subject_term()?
                .expect("a FREM plan has a subject term");
            // w | z_O has precision I + M'M = U U' and mean (I + M'M)^-1 M'b.
            let mut precision = term.hessian(q);
            for (i, row) in precision.iter_mut().enumerate() {
                row[i] += 1.0;
            }
            let upper = crate::cholesky(&precision)?;
            let target: Vec<f64> = (0..q)
                .map(|j| term.m.iter().zip(&term.b).map(|(row, b)| row[j] * b).sum())
                .collect();
            let mean = crate::solve_cholesky(&upper, &target)?;
            let w = if draws {
                // `U^-T xi`, by back substitution.
                let xi = rng.sample_standard_normal_vector(q);
                let mut x = vec![0.0; q];
                for i in (0..q).rev() {
                    let tail: f64 = (i + 1..q).map(|k| upper[k][i] * x[k]).sum();
                    x[i] = (xi[i] - tail) / upper[i][i];
                }
                mean.iter()
                    .zip(&x)
                    .map(|(m, x)| m + x)
                    .collect::<Vec<f64>>()
            } else {
                mean
            };
            let eta: Vec<f64> = (0..q)
                .map(|i| (0..=i).map(|j| lee[i][j] * w[j]).sum())
                .collect();
            let records =
                crate::simulate::simulate_subject_at_eta(&bound, subject, replicate, config, &eta)?;
            Ok((records, Vec::new()))
        }
    }
}

/// A FREM plan's population simulation under a named experiment (issue #212). The plan must be
/// bound to the population's declarations for the conditional experiment. Failures stay in the
/// report, counted, where the config captures them.
pub fn simulate_frem(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    experiment: FremSimulationExperiment,
) -> Result<FremSimulationReport> {
    if model.frem().is_none() {
        return Err(MantraError::Validation(
            "a FREM simulation needs a FREM plan".into(),
        ));
    }
    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));
    let replicates = config.replicates.max(1);
    let mut tasks = Vec::with_capacity(replicates * ordered.len());
    for replicate in 0..replicates {
        for subject in &ordered {
            tasks.push((replicate, *subject));
        }
    }
    let capture = policy.capture_subject_failures || config.capture_failures;
    let run = || {
        mantra_exec::map(
            crate::simulate::REPLICATE_SUBJECT,
            &tasks,
            |(replicate, subject)| {
                simulate_frem_subject(model, subject, *replicate, config, experiment)
                    .map_err(|error| (*replicate, subject.subject.clone(), error))
            },
        )
    };
    let outcomes = crate::prepared::region(&population.subjects, policy.num_threads, run)?;
    let mut records = Vec::new();
    let mut covariates = Vec::new();
    let mut failures = Vec::new();
    for outcome in outcomes {
        match outcome {
            Ok((subject_records, subject_covariates)) => {
                records.extend(subject_records);
                covariates.extend(subject_covariates);
            }
            Err((replicate, subject, error)) => {
                if !capture {
                    return Err(MantraError::Numerical(format!(
                        "replicate {replicate} subject {} failed FREM simulation: {error}",
                        subject.0
                    )));
                }
                failures.push(SimulationFailure {
                    replicate,
                    subject,
                    error_kind: crate::simulate::classify_simulation_error(&error),
                    message: error.to_string(),
                    eta: None,
                });
            }
        }
    }
    let simulation_failure = (records.is_empty() && !failures.is_empty())
        .then(|| format!("all {} simulation tasks failed", tasks.len()));
    Ok(FremSimulationReport {
        schema_version: FREM_SIMULATION_REPORT_SCHEMA.into(),
        experiment,
        experiment_description: experiment.description().into(),
        simulation: SimulationReport {
            schema_version: crate::simulate::SIMULATION_REPORT_SCHEMA.into(),
            model_id: model.model.id.clone(),
            model_hash: model_hash.into(),
            provenance: SimulationProvenance {
                rng_algorithm: "ChaCha8".into(),
                seed: config.seed,
                replicates,
                with_random_effects: config.with_random_effects,
                with_residual_noise: config.with_residual_noise,
                execution: policy.execution.provenance(),
                threads: policy
                    .num_threads
                    .unwrap_or_else(mantra_exec::current_threads),
            },
            records,
            failures,
            simulation_failure,
        },
        covariates,
    })
}
