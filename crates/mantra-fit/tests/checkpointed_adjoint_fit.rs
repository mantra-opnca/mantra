//! Issue #329, slice 5: a fixed-effects fit whose gradient is taken by the checkpointed adjoint
//! (`OdeGradientRealization::CheckpointedAdjoint`) reaches the forward-sensitivity fit's optimum
//! and says how it was computed; every fit that would not read it refuses it by name.
//!
//! The data are three subjects of the closed `L + R <-> C` binding system, each started at its
//! equilibrium (the root moves with the binding constants), dosed with ligand at 1 h and observed
//! through the declared complex output before and after. A gradient that missed the root's
//! derivatives or the output's would stop `lbfgs` away from the forward fit's optimum.

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, RuntimePolicy, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::{math, ExecutionPolicy, OdeGradientRealization, SubjectId};
use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);

fn plan_with(scale: &[(&str, f64)]) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    for (id, by) in scale {
        let parameters = document["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        let entry = parameters.iter_mut().find(|p| p["id"] == *id).unwrap();
        entry["value"] = (entry["value"].as_f64().unwrap() * by).into();
    }
    let package = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package;
    // The volume and the ligand's baseline are held: with only the complex observed, the binding
    // constants, both baselines and the volume are not identified together.
    let request: HeldParameterRequest = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "L0"}]
    }))
    .unwrap();
    let held = resolve_held_parameters(&package.scientific_model, &request).unwrap();
    package
        .compile()
        .unwrap()
        .with_held_parameters(&held)
        .unwrap()
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        first_order: GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    }
}

fn policy(ode_gradient: OdeGradientRealization) -> RuntimePolicy {
    RuntimePolicy {
        generic_ode_solver: solver(),
        execution: ExecutionPolicy {
            ode_gradient,
            ..ExecutionPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

const OBSERVED: [f64; 6] = [0.5, 1.5, 2.0, 3.0, 5.0, 8.0];

/// Three subjects at their equilibria, dosed 1, 3 and 6 nmol of ligand at 1 h, observed at the
/// truth's complex concentration with a fixed proportional wiggle.
fn population() -> SegmentedPopulation {
    let truth = plan_with(&[]);
    let mut records = Vec::new();
    let mut row = 0;
    for (s, dose) in [1.0, 3.0, 6.0].into_iter().enumerate() {
        let subject = SubjectId(format!("s{s}"));
        let mut push = |time: f64, observed: bool, event: EventKind| {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: observed.then(|| SemanticId("COMPLEX".into())),
                subject: subject.clone(),
                time,
                order: None,
                source_row: row,
                event,
            });
            row += 1;
        };
        push(
            0.0,
            false,
            EventKind::StateStart {
                equilibrate: Some(StartEquilibration {
                    assignment: None,
                    method: RootMethod::Newton,
                    residual_tolerance: 1e-10,
                    absolute_floor: 1e-12,
                    max_iterations: 50,
                    covariates: Default::default(),
                }),
            },
        );
        push(1.0, false, EventKind::BolusDose { amount: dose });
        for &time in &OBSERVED {
            push(time, true, EventKind::Observation { value: 1.0 });
        }
    }
    let mut population = compile_events(&records).unwrap();
    for (s, subject) in population.subjects.iter_mut().enumerate() {
        let predictions = mantra_engine::simulate_subject(&truth, subject, &[], solver()).unwrap();
        let mut index = 0;
        for record in &mut subject.events {
            if let EventKind::Observation { value } = &mut record.event {
                let wiggle = 1.0 + 0.04 * math::sin((3 * s + index) as f64 + 0.5);
                *value = predictions[index].prediction * wiggle;
                index += 1;
            }
        }
    }
    population
}

fn estimate(fit: &mantra_fit::FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

#[test]
fn the_adjoint_fit_reaches_the_forward_fit_and_names_its_gradient() {
    let start = plan_with(&[("KON", 1.5), ("KOFF", 0.7), ("PROP", 2.0)]);
    let population = population();
    // A tolerance tighter than the default, so both fits stop at the same stationary point and
    // not merely within the default test of it.
    let config = FitConfig {
        max_iterations: 400,
        gradient_tolerance: 1e-8,
        objective_tolerance: 1e-14,
        ..FitConfig::default()
    };
    let forward = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &start,
        &population,
        &policy(OdeGradientRealization::Forward),
        &config,
    )
    .unwrap();
    let adjoint = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &start,
        &population,
        &policy(OdeGradientRealization::CheckpointedAdjoint),
        &config,
    )
    .unwrap();
    assert!(forward.converged && adjoint.converged);
    assert!(
        (forward.objective - adjoint.objective).abs() <= 1e-8 * (1.0 + forward.objective.abs()),
        "{} against {}",
        forward.objective,
        adjoint.objective
    );
    for id in ["KON", "KOFF", "R0", "PROP"] {
        let (f, a) = (estimate(&forward, id), estimate(&adjoint, id));
        assert!((f - a).abs() <= 1e-3 * f.abs(), "{id}: {f} against {a}");
    }
    // The fit moved: the start was not already the optimum.
    assert!(estimate(&adjoint, "KOFF") > 1.5 * 0.14);
    assert_eq!(forward.execution, None);
    assert_eq!(
        adjoint.execution.map(|e| e.ode_gradient),
        Some(OdeGradientRealization::CheckpointedAdjoint)
    );
}

#[test]
fn a_fit_that_would_not_read_the_adjoint_refuses_it_by_name() {
    let plan = plan_with(&[]);
    let population = population();
    let adjoint = policy(OdeGradientRealization::CheckpointedAdjoint);
    let config = FitConfig::default();
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Euclidean] {
        let error = fit_with_optimizer(optimizer, &plan, &population, &adjoint, &config)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("checkpointed adjoint") && error.contains("bfgs and lbfgs"),
            "{error}"
        );
    }
    // Another solver method.
    let mut other = adjoint.clone();
    other.generic_ode_solver.first_order = GenericOdeSolverMethod::Tsit45;
    let error = fit_with_optimizer(OptimizerKind::Lbfgs, &plan, &population, &other, &config)
        .unwrap_err()
        .to_string();
    assert!(error.contains("integrated by bdf"), "{error}");
}

/// The neural hybrid ODE with its random effects at zero, fitted to its own events.
fn pooled_neural_ode() -> (ExecutableModelPlan, SegmentedPopulation) {
    fn at_zero(node: &mut Value) {
        match node {
            Value::Object(map) if map.get("op").is_some_and(|op| op == "random_effect") => {
                *node = serde_json::json!({"op": "constant", "value": 0.0});
            }
            Value::Object(map) => map.values_mut().for_each(at_zero),
            Value::Array(items) => items.iter_mut().for_each(at_zero),
            _ => {}
        }
    }
    let fixture = |name: &str| {
        std::fs::read(format!(
            "{}/../../fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let mut document: Value =
        serde_json::from_slice(&fixture("neural_hybrid_ode.model.json")).unwrap();
    let model = document["scientific_model"].as_object_mut().unwrap();
    model["random_effects"] = serde_json::json!([]);
    at_zero(&mut model["individual_parameters"]);
    let events = mantra_data::load_event_document(&fixture("neural_hybrid_ode.events.json"))
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&events).unwrap();
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    (plan, population)
}

/// On an explicit first-order stepper the adjoint sweeps the forward pass's own steps, so a pooled
/// fit takes the forward fit's path, at any number of threads.
#[test]
fn a_pooled_fit_on_an_explicit_stepper_takes_the_forward_fit_s_path() {
    let (plan, population) = pooled_neural_ode();
    let fit = |ode_gradient, threads| {
        let mut policy = policy(ode_gradient);
        policy.generic_ode_solver.first_order = GenericOdeSolverMethod::Vern7Jet;
        policy.num_threads = Some(threads);
        let config = FitConfig {
            max_iterations: 6,
            ..FitConfig::default()
        };
        fit_with_optimizer(OptimizerKind::Lbfgs, &plan, &population, &policy, &config).unwrap()
    };
    let forward = fit(OdeGradientRealization::Forward, 4);
    let adjoint = fit(OdeGradientRealization::CheckpointedAdjoint, 4);
    assert_eq!(forward.iterations.len(), adjoint.iterations.len());
    let first = forward.iterations[0].objective;
    assert!(forward.objective < first - 1e-3, "the fit did not move");
    assert!(
        (forward.objective - adjoint.objective).abs() <= 1e-7 * forward.objective.abs(),
        "{} against {}",
        forward.objective,
        adjoint.objective
    );
    for threads in [1, 8] {
        let again = fit(OdeGradientRealization::CheckpointedAdjoint, threads);
        assert_eq!(again.objective.to_bits(), adjoint.objective.to_bits());
    }
}

/// The binding model starts at a solved equilibrium, which the explicit sweep does not cover.
#[test]
fn an_explicit_stepper_s_adjoint_refuses_an_uncovered_plan_before_the_fit() {
    let mut policy = policy(OdeGradientRealization::CheckpointedAdjoint);
    policy.generic_ode_solver.first_order = GenericOdeSolverMethod::Vern7Jet;
    let error = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan_with(&[]),
        &population(),
        &policy,
        &FitConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("checkpointed adjoint") && error.contains("explicit first-order stepper"),
        "{error}"
    );
}
