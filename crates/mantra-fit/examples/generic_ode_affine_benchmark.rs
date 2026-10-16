//! Issue #139: what executing a `generic_ode` proved affine in its state by the matrix
//! exponential costs and changes, beside the integrator, on checked-in models.
//!
//! Each case is a model and event document the affine survey accepts. On each backend (the
//! integrator, under the default `GenericOdeSolverPolicy`'s steppers and tolerances, and the matrix
//! exponential, each set by `ExecutableModelPlan::with_generic_ode_backend`) it times:
//!
//! - simulating every subject at the population values (value only);
//! - the Laplace population objective (`evaluate_population`: every subject's conditional mode
//!   search and its Laplace term);
//! - the population gradient by the full implicit closure;
//! - a fit by the default optimizer from the package's own values.
//!
//! The simulation, objective and gradient are the median of five repeats; the fit runs once. Beside
//! the timings it records how far apart the two backends put the objective at the start and at
//! each fit's end, and the largest relative difference of a fitted parameter.
//!
//! On demand (`just generic-ode-affine-benchmark`); the report is stamped with the revision it ran
//! at and rendered into `validation/generic_ode_affine/README.md` by
//! `validation/scripts/generic_ode_affine_evidence.py`.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, simulate_subject};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{
    load_model_package, CompiledGenericOdeBackend, ExecutableModelPlan, RuntimePolicy,
};
use serde_json::{json, Value};

const CASES: [(&str, &str, &str); 5] = [
    (
        "warfarin, depot and central (FeRx)",
        "validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json",
        "validation/ferx/cases/warfarin_ode_laplace/mantra/events.json",
    ),
    (
        "PK and PD, two endpoints (FeRx)",
        "validation/ferx/cases/pkpd_two_endpoint/mantra/model.template.json",
        "validation/ferx/cases/pkpd_two_endpoint/mantra/events.json",
    ),
    (
        "random slope, constant input only (FeRx)",
        "validation/ferx/cases/tier0_random_slope/mantra/model.template.json",
        "validation/ferx/cases/tier0_random_slope/mantra/events.json",
    ),
    (
        "categorical covariate",
        "validation/categorical_covariates/fixtures/initial_sex_categorical_generic_ode.model.json",
        "validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json",
    ),
    (
        "composed PK and effect compartment",
        "validation/model_composition/flattened/pkpd_effect_emax.model.json",
        "validation/model_composition/fixtures/pkpd_effect_emax.events.json",
    ),
];

const REPEATS: usize = 5;

fn median_seconds(mut run: impl FnMut()) -> f64 {
    let mut times: Vec<f64> = (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[REPEATS / 2]
}

fn load(root: &Path, model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&std::fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    // The composition's event document names its endpoints as the composition declares them;
    // the flattened package prefixes each with its child (`pk.CONC`).
    let mut raw: Value =
        serde_json::from_slice(&std::fs::read(root.join(events)).unwrap()).unwrap();
    let flattened: Vec<String> = plan
        .endpoints
        .iter()
        .map(|endpoint| endpoint.id.0.clone())
        .collect();
    for record in raw["records"].as_array_mut().unwrap() {
        if let Some(name) = record["endpoint"].as_str() {
            if let Some(full) = flattened
                .iter()
                .find(|id| id.rsplit('.').next() == Some(name))
            {
                record["endpoint"] = json!(full);
            }
        }
    }
    let document = load_event_document(&serde_json::to_vec(&raw).unwrap())
        .unwrap()
        .document;
    (plan, compile_event_document(&document).unwrap())
}

/// One backend's timings and fit.
fn measure(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Value {
    let policy = RuntimePolicy::default();
    let eta = vec![0.0; plan.eta_dimension()];
    let simulate = median_seconds(|| {
        for subject in &population.subjects {
            simulate_subject(plan, subject, &eta, policy.generic_ode_solver).unwrap();
        }
    });
    let mut objective = f64::NAN;
    let evaluate = median_seconds(|| {
        objective = evaluate_population(plan, population, &policy)
            .unwrap()
            .objective_value()
            .unwrap();
    });
    let gradient = median_seconds(|| {
        population_laplace_nll_implicit_function_theorem_closure(plan, population, &policy)
            .unwrap();
    });
    let start = Instant::now();
    let fit = fit_with_optimizer(
        OptimizerKind::default_kind(),
        plan,
        population,
        &policy,
        &FitConfig::default(),
    );
    let fit_seconds = start.elapsed().as_secs_f64();
    let fit = match fit {
        Ok(fit) => json!({
            "seconds": fit_seconds,
            "iterations": fit.iterations.len(),
            "converged": fit.converged,
            "objective": fit.objective,
            "parameters": fit.model.parameters.iter()
                .map(|parameter| (parameter.id.0.clone(), json!(parameter.value)))
                .collect::<serde_json::Map<_, _>>(),
        }),
        Err(error) => json!({"seconds": fit_seconds, "error": error.to_string()}),
    };
    json!({
        "simulate_seconds": simulate,
        "objective_seconds": evaluate,
        "gradient_seconds": gradient,
        "objective": objective,
        "fit": fit,
    })
}

fn largest_parameter_difference(a: &Value, b: &Value) -> Option<f64> {
    let (a, b) = (
        a.get("parameters")?.as_object()?,
        b.get("parameters")?.as_object()?,
    );
    Some(a.iter().fold(0.0_f64, |worst, (id, x)| {
        let (x, y) = (x.as_f64().unwrap(), b[id].as_f64().unwrap());
        worst.max((x - y).abs() / x.abs().max(y.abs()).max(f64::MIN_POSITIVE))
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = root.join("validation/generic_ode_affine/reports/benchmark.json");
    let mut cases = Vec::new();
    for (label, model, events) in CASES {
        let (plan, population) = load(&root, model, events);
        let exponential =
            plan.with_generic_ode_backend(CompiledGenericOdeBackend::MatrixExponential)?;
        // Compilation resolves the exponential for these models (issue #139); the integrator arm
        // is forced.
        let plan = plan.with_generic_ode_backend(CompiledGenericOdeBackend::Integrator)?;
        eprintln!("{label}: integrator");
        let integrator = measure(&plan, &population);
        eprintln!("{label}: matrix exponential");
        let matrix_exponential = measure(&exponential, &population);
        let ratio = |key: &str| {
            integrator[key].as_f64().unwrap() / matrix_exponential[key].as_f64().unwrap()
        };
        let fit_ratio = integrator["fit"]["seconds"].as_f64().unwrap()
            / matrix_exponential["fit"]["seconds"].as_f64().unwrap();
        let objective_gap = (integrator["objective"].as_f64().unwrap()
            - matrix_exponential["objective"].as_f64().unwrap())
        .abs();
        let fit_objective_gap = match (
            integrator["fit"]["objective"].as_f64(),
            matrix_exponential["fit"]["objective"].as_f64(),
        ) {
            (Some(a), Some(b)) => json!((a - b).abs()),
            _ => Value::Null,
        };
        cases.push(json!({
            "case": label,
            "model": model,
            "events": events,
            "subjects": population.subjects.len(),
            "compartments": plan.ode_tape_leaf_ids().map_or(0, |(_, _, states)| states.len()),
            "integrator": integrator,
            "matrix_exponential": matrix_exponential,
            "speedup": {
                "simulate": ratio("simulate_seconds"),
                "objective": ratio("objective_seconds"),
                "gradient": ratio("gradient_seconds"),
                "fit": fit_ratio,
            },
            "objective_gap_at_start": objective_gap,
            "fit_objective_gap": fit_objective_gap,
            "fit_parameter_largest_relative_difference":
                largest_parameter_difference(&integrator["fit"], &matrix_exponential["fit"]),
        }));
    }
    let mut report = json!({
        "issue": 139,
        "optimizer": format!("{:?}", OptimizerKind::default_kind()),
        "repeats": REPEATS,
        "cases": cases,
    });
    evidence_provenance::stamp(&mut report, &root);
    std::fs::create_dir_all(output.parent().unwrap())?;
    std::fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", output.display());
    Ok(())
}
