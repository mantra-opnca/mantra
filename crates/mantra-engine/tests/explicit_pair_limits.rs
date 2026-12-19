//! The explicit jet steppers' limits and records (issue #437), on the flat drive (the recorded
//! right-hand-side programs in force) and on the carrier drive, at every order and in lanes:
//! - a declared step budget stops each solve by name, as it stops the implicit steppers
//!   (`step_budget.rs`);
//! - a traced or watched solve records its runs, its accepted states and its outputs, and tracing
//!   never steers the solve;
//! - the affine split refuses a plan with model events by name.
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::compiled::Interpreter;
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_engine::step_trace;
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GenericOdeTolerances, ModelPackage,
};
use mantra_types::{MantraError, OdeSolverFailureKind};
use serde_json::{json, Value};

const PAIRS: [GenericOdeSolverMethod; 2] = [
    GenericOdeSolverMethod::Tsit45Jet,
    GenericOdeSolverMethod::Vern7Jet,
];

fn root() -> &'static str {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../")
}

fn subjects(events: &[u8]) -> Vec<SubjectEvents> {
    let document = load_event_document(events).unwrap().document;
    compile_event_document(&document).unwrap().subjects
}

fn oral_subject() -> SubjectEvents {
    subjects(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .remove(0)
}

/// The fixture's dose and records on an oscillator: about ten periods over the fixture's day, a
/// few hundred steps, inside the default budget and far outside a budget of 20.
fn oscillator() -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    let state = |id: &str| json!({"op": "state", "id": id});
    let w = json!({"op": "fixed", "id": "W"});
    model["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "multiply", "args": [w, state("Central")]},
            {"op": "negate", "arg": {"op": "multiply", "args": [w, state("Depot")]}}
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}
    }]);
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "W", "value": 2.5, "unit": {"symbol": "1/h"}, "domain": "positive",
        "role": "structural"
    }));
    model["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    let package: ModelPackage = serde_json::from_value(package).unwrap();
    package.compile().unwrap()
}

fn policy(method: GenericOdeSolverMethod, step_budget: usize) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        backend: GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            step_budget,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn under_programs<R>(programs: bool, run: impl FnOnce() -> R) -> R {
    if programs {
        TapePrograms::new(Arc::new(Interpreter)).run(run)
    } else {
        run()
    }
}

fn out_of_budget(error: &MantraError, budget: usize) -> bool {
    matches!(
        error,
        MantraError::OdeSolverFailure {
            kind: OdeSolverFailureKind::StepBudgetExceeded,
            ..
        }
    ) && error.to_string().contains(&format!("{budget}-step budget"))
}

/// Each solve the default budget lets through, run again under a budget of 20 steps, stops there
/// by name: the value solve, the first-order solve, the joint second-order pass and each lane of
/// the lane loop (as that point's own solve does), on both drives.
#[test]
fn every_explicit_pair_solve_stops_at_the_declared_step_budget() {
    let plan = oscillator();
    let subject = oral_subject();
    let eta = vec![0.0; plan.eta_dimension()];
    for method in PAIRS {
        for programs in [true, false] {
            under_programs(programs, || {
                let roomy = policy(method, GenericOdeTolerances::default().step_budget);
                mantra_engine::simulate_subject_predictions(&plan, &subject, &eta, roomy).unwrap();
                mantra_engine::conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, roomy)
                    .unwrap();

                let tight = policy(method, 20);
                let label = format!("{method:?}, programs {programs}");
                let value =
                    mantra_engine::simulate_subject_predictions(&plan, &subject, &eta, tight)
                        .unwrap_err();
                assert!(out_of_budget(&value, 20), "{label}: {value}");
                let first = mantra_engine::simulate_subject_with_sensitivities(
                    &plan, &subject, &eta, tight,
                )
                .unwrap_err();
                assert!(out_of_budget(&first, 20), "{label}: {first}");
                let second = mantra_engine::conditional_nll_joint_gradient_hessian(
                    &plan, &subject, &eta, tight,
                )
                .unwrap_err();
                assert!(out_of_budget(&second, 20), "{label}: {second}");

                let points = [eta.clone(), vec![0.1; eta.len()], vec![-0.1; eta.len()]];
                let refs: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
                let (found, _) =
                    mantra_engine::lane_passes::conditional_nll_joint_gradient_hessians_at(
                        &plan, &subject, &refs, 4, tight,
                    );
                for (point, found) in points.iter().zip(found) {
                    let error = found.unwrap_err();
                    let single = mantra_engine::conditional_nll_joint_gradient_hessian(
                        &plan, &subject, point, tight,
                    )
                    .unwrap_err();
                    assert_eq!(error.to_string(), single.to_string(), "{label}");
                    assert!(out_of_budget(&error, 20), "{label}: {error}");
                }
            });
        }
    }
}

/// A traced solve records its runs, each target covered by a counted attempt, and gives the
/// untraced solve's result; a watched one records its accepted states in time order and its
/// outputs.
#[test]
fn a_traced_or_watched_explicit_pair_solve_records_its_runs() {
    let plan = oscillator();
    let subject = oral_subject();
    let eta = vec![0.05; plan.eta_dimension()];
    for method in PAIRS {
        for programs in [true, false] {
            under_programs(programs, || {
                let solver = policy(method, GenericOdeTolerances::default().step_budget);
                let label = format!("{method:?}, programs {programs}");
                let runs: [&dyn Fn() -> String; 3] = [
                    &|| {
                        format!(
                            "{:?}",
                            mantra_engine::simulate_subject_predictions(
                                &plan, &subject, &eta, solver
                            )
                            .unwrap()
                        )
                    },
                    &|| {
                        format!(
                            "{:?}",
                            mantra_engine::simulate_subject_with_sensitivities(
                                &plan, &subject, &eta, solver
                            )
                            .unwrap()
                        )
                    },
                    &|| {
                        format!(
                            "{:?}",
                            mantra_engine::conditional_nll_joint_gradient_hessian(
                                &plan, &subject, &eta, solver
                            )
                            .unwrap()
                        )
                    },
                ];
                for run in runs {
                    let untraced = run();
                    let (traced, records) = step_trace::traced(run);
                    assert_eq!(traced, untraced, "{label}: tracing records, never steers");
                    for record in &records {
                        assert_eq!(
                            record.attempts_at_target.len(),
                            record.targets.len(),
                            "{label}"
                        );
                        assert!(
                            record.attempts_at_target.windows(2).all(|w| w[0] <= w[1]),
                            "{label}: attempts count up"
                        );
                    }
                    let (watched, watch) = step_trace::watched_states(2, run);
                    assert_eq!(watched, untraced, "{label}: watching records, never steers");
                    assert!(
                        watch.accepted.windows(2).all(|w| w[0].time <= w[1].time),
                        "{label}: accepted states in time order"
                    );
                }
            });
        }
    }
}

fn rescue() -> (ExecutableModelPlan, SubjectEvents) {
    let read = |file: &str| {
        std::fs::read(format!("{}validation/model_events/fixtures/{file}", root())).unwrap()
    };
    let plan = mantra_model::load_model_package(&read("rescue.model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(!plan.model_events.is_empty());
    (plan, subjects(&read("rescue.events.json")).remove(0))
}

/// The affine split needs no decision solve of the integrator's own state, so a plan with model
/// events is refused by name under it, where `tsit45_jet` solves the plan.
#[test]
fn a_plan_with_model_events_is_refused_by_name_under_the_affine_split() {
    let (plan, subject) = rescue();
    let eta = vec![0.0; plan.eta_dimension()];
    for programs in [true, false] {
        under_programs(programs, || {
            let tsit = policy(GenericOdeSolverMethod::Tsit45Jet, 200_000);
            mantra_engine::simulate_subject_predictions(&plan, &subject, &eta, tsit).unwrap();

            let split = GenericOdeSolverPolicy {
                backend: GenericOdeBackendChoice::AffineSplit,
                ..tsit
            };
            let message = mantra_engine::simulate_subject_predictions(&plan, &subject, &eta, split)
                .unwrap_err()
                .to_string();
            assert!(message.contains("affine_split"), "{message}");
        });
    }
}

/// Under the recorded programs the affine split runs on the explicit pairs' flat drive at every
/// order, which refuses by name what it does not run: a plan with model events, and a component
/// that is affine in its whole state (it has no block to split off).
#[test]
fn the_flat_drive_refuses_by_name_what_the_affine_split_does_not_run() {
    under_programs(true, || {
        let split = GenericOdeSolverPolicy {
            backend: GenericOdeBackendChoice::AffineSplit,
            ..policy(GenericOdeSolverMethod::Tsit45Jet, 200_000)
        };
        let (plan, subject) = rescue();
        let eta = vec![0.0; plan.eta_dimension()];
        let first =
            mantra_engine::simulate_subject_with_sensitivities(&plan, &subject, &eta, split)
                .unwrap_err()
                .to_string();
        assert!(first.contains("affine_split"), "{first}");
        let second =
            mantra_engine::conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, split)
                .unwrap_err()
                .to_string();
        assert!(second.contains("affine_split"), "{second}");

        let read = |file: &str| std::fs::read(format!("{}fixtures/{file}", root())).unwrap();
        let affine = mantra_model::load_model_package(&read("two_compartment_iv_bolus.model.json"))
            .unwrap()
            .package
            .compile()
            .unwrap();
        let affine_subject = subjects(&read("two_compartment_iv_bolus.events.json")).remove(0);
        let eta = vec![0.0; affine.eta_dimension()];
        for vern7 in [false, true] {
            let solver = if vern7 {
                GenericOdeSolverPolicy {
                    backend: GenericOdeBackendChoice::AffineSplit,
                    ..policy(GenericOdeSolverMethod::Vern7Jet, 200_000)
                }
            } else {
                split
            };
            let first = mantra_engine::simulate_subject_with_sensitivities(
                &affine,
                &affine_subject,
                &eta,
                solver,
            )
            .unwrap_err()
            .to_string();
            assert!(first.contains("affine in its whole state"), "{first}");
            let second = mantra_engine::conditional_nll_joint_gradient_hessian(
                &affine,
                &affine_subject,
                &eta,
                solver,
            )
            .unwrap_err()
            .to_string();
            assert!(second.contains("affine in its whole state"), "{second}");
        }
    });
}
