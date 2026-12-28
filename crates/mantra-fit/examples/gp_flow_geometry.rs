//! Issue #337: runs a list of shared-field fits for `validation/scripts/gp_flow_geometry_evidence.py`,
//! which simulates the data and scores every result with its own solver.
//!
//!     gp_flow_geometry TASKS.json RESULTS.json
//!
//! A task is a package, an event document, and either a request, optionally with the correction's
//! information, or none: then the package has no shared field and is fitted as it stands by
//! `LaplaceContinuous`.
//! A task that fails keeps its place with its reason.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate_subject_with_sensitivities;
use mantra_fit::any_fit::{fit_any, LatentStructureSettings};
use mantra_fit::variational::global_field::{
    correction_information, fit_global_field, CorrectionInformation, FieldFit, FieldObjective,
    GlobalFieldRequest,
};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_information::MovingBasis;
use mantra_model::{load_model_package, GenericOdeSolverMethod, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, OdeGradientRealization, Result, SemanticId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Instant;

#[derive(Deserialize)]
struct Geometry {
    nuisance: Vec<SemanticId>,
    draws: usize,
}

#[derive(Deserialize)]
struct Task {
    name: String,
    package: Value,
    events: Value,
    request: Option<GlobalFieldRequest>,
    #[serde(default)]
    geometry: Option<Geometry>,
    #[serde(default)]
    relative_tolerance: Option<f64>,
    /// The integrator of every derivative order; the policy's own when absent.
    #[serde(default)]
    solver: Option<GenericOdeSolverMethod>,
    #[serde(default)]
    ode_gradient: OdeGradientRealization,
    threads: usize,
}

/// A model without the shared field, fitted by `LaplaceContinuous`.
#[derive(Serialize)]
struct Laplace {
    objective: f64,
    converged: bool,
    model: ScientificModel,
}

#[derive(Serialize)]
struct Outcome {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<String>,
    predictions: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fit: Option<FieldFit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    laplace: Option<Laplace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    geometry: Option<CorrectionInformation>,
    seconds: f64,
}

/// What one task made.
#[derive(Default)]
struct Made {
    fit: Option<FieldFit>,
    laplace: Option<Laplace>,
    geometry: Option<CorrectionInformation>,
    predictions: Vec<Vec<f64>>,
    seconds: f64,
}

fn run(task: &Task) -> Result<Made> {
    let json =
        |v: &Value| serde_json::to_vec(v).map_err(|e| MantraError::Validation(e.to_string()));
    let plan = load_model_package(&json(&task.package)?)?
        .package
        .compile()?;
    let population = compile_event_document(&load_event_document(&json(&task.events)?)?.document)?;
    let mut policy = RuntimePolicy {
        num_threads: Some(task.threads),
        ..RuntimePolicy::default()
    };
    if let Some(tolerance) = task.relative_tolerance {
        policy.generic_ode_solver.tolerances.rtol = tolerance;
        policy.generic_ode_solver.tolerances.atol = tolerance * 1e-2;
    }
    if let Some(method) = task.solver {
        let of = &mut policy.generic_ode_solver;
        (of.value_only, of.first_order) = (method, method);
        (of.second_order, of.higher_order) = (method, method);
    }
    policy.execution.ode_gradient = task.ode_gradient;
    let start = Instant::now();
    let Some(request) = &task.request else {
        let config = FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        };
        let fit = fit_any(
            OptimizerKind::Bfgs,
            &plan,
            &population,
            &policy,
            &config,
            &LatentStructureSettings::default(),
        )?;
        return Ok(Made {
            laplace: Some(Laplace {
                objective: fit.objective(),
                converged: fit.converged(),
                model: fit.model().clone(),
            }),
            seconds: start.elapsed().as_secs_f64(),
            ..Made::default()
        });
    };
    let fit = fit_global_field(&plan, &population, &policy, request)?;
    let seconds = start.elapsed().as_secs_f64();
    let objective = FieldObjective::new(
        &plan,
        &population,
        &policy,
        &request.coefficients,
        request.prior.mapped()?,
        MovingBasis::for_omega(&plan)?.latent_dimension(),
    )?;
    let psi: Vec<f64> = fit.conventional.iter().map(|(_, v)| *v).collect();
    // Every subject's records at the posterior means, for the script's own solver to repeat.
    let m = objective.field_dimension();
    let at_mean = objective.plan_at(&psi, &fit.posterior.global[..m])?;
    let basis = MovingBasis::for_omega(&at_mean)?;
    let predictions = (population.subjects.iter().zip(&fit.posterior.subjects))
        .map(|(subject, own)| {
            let effects = basis.eta(&own.local[..objective.effects_dimension()]);
            let found = simulate_subject_with_sensitivities(
                &at_mean,
                subject,
                &effects,
                policy.generic_ode_solver,
            )?;
            Ok((found.iter())
                .filter(|p| p.prediction.observation.is_some())
                .map(|p| p.prediction.prediction)
                .collect())
        })
        .collect::<Result<Vec<Vec<f64>>>>()?;
    let Some(asked) = &task.geometry else {
        return Ok(Made {
            fit: Some(fit),
            predictions,
            seconds,
            ..Made::default()
        });
    };
    let geometry = correction_information(
        &objective,
        &psi,
        &fit.posterior,
        &asked.nuisance,
        request.seed,
        asked.draws,
    )?;
    Ok(Made {
        fit: Some(fit),
        geometry: Some(geometry),
        predictions,
        seconds,
        ..Made::default()
    })
}

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    let [tasks, results] = paths.as_slice() else {
        eprintln!("usage: gp_flow_geometry TASKS.json RESULTS.json");
        std::process::exit(2);
    };
    let tasks: Vec<Task> =
        serde_json::from_slice(&std::fs::read(tasks).expect("the task file")).expect("the tasks");
    let outcomes: Vec<Outcome> = tasks
        .iter()
        .map(|task| {
            let started = Instant::now();
            let (failure, made) = match run(task) {
                Ok(made) => (None, made),
                Err(e) => (
                    Some(e.to_string()),
                    Made {
                        seconds: started.elapsed().as_secs_f64(),
                        ..Made::default()
                    },
                ),
            };
            Outcome {
                name: task.name.clone(),
                failure,
                fit: made.fit,
                laplace: made.laplace,
                geometry: made.geometry,
                predictions: made.predictions,
                seconds: made.seconds,
            }
        })
        .collect();
    std::fs::write(results, serde_json::to_vec(&outcomes).expect("the results"))
        .expect("the result file");
}
