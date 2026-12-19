//! A program back end that refuses every tape (issue #425; the explicit pairs' drive takes the same
//! programs, issue #437): each branch it is handed is closed with the reason named, the passes walk
//! their tapes, and every pass gives the bits it gives with no back end installed.
//!
//! One test in its own binary: installing a back end is once per process.

use std::sync::Arc;

use mantra_data::SubjectEvents;
use mantra_engine::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use mantra_engine::kernel_program::higher_order_tapes;
use mantra_model::lanes::recorded::ScalarProgram;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverMethod, GradingPolicy, RuntimePolicy};

struct Refusing;

impl ProgramBackend for Refusing {
    fn name(&self) -> &'static str {
        "refusing"
    }

    fn compile(
        &self,
        _program: &ScalarProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        Err("this back end refuses every program".into())
    }
}

fn case(name: &str) -> (ExecutableModelPlan, Vec<SubjectEvents>) {
    let read = |file: &str| {
        std::fs::read(format!(
            "{}/../../validation/ferx/cases/{name}/mantra/{file}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let plan = mantra_model::load_model_package(&read("model.template.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let subjects = mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects;
    (plan, subjects)
}

fn passes(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Vec<Result<Vec<u64>, String>> {
    let default = RuntimePolicy::default().generic_ode_solver;
    let mut out = Vec::new();
    for method in [
        default.higher_order,
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let solver = mantra_model::GenericOdeSolverPolicy {
            higher_order: method,
            ..default
        };
        let eta: Vec<f64> = (0..plan.eta_ids.len())
            .map(|k| 0.2 * (1.0 + 0.3 * k as f64))
            .collect();
        for order in [3, 4] {
            let pass = if order == 4 {
                mantra_engine::conditional_nll_joint_higher_order_derivatives(
                    plan,
                    subject,
                    &eta,
                    GradingPolicy::Hessian,
                    solver,
                )
            } else {
                mantra_engine::conditional_nll_joint_third_order_derivatives(
                    plan,
                    subject,
                    &eta,
                    GradingPolicy::Gradient,
                    solver,
                )
            };
            out.push(
                pass.map(|jet| {
                    let mut entries = Vec::new();
                    jet.push_entries(&mut entries);
                    entries.iter().map(|entry| entry.to_bits()).collect()
                })
                .map_err(|error| error.to_string()),
            );
        }
    }
    out
}

#[test]
fn a_refused_tape_is_closed_by_name_and_its_passes_walk_to_the_same_bits() {
    let (plan, subjects) = case("mm_oral_ode");
    assert!(plan.ode_tape_leaf_ids().is_some());
    let subject = &subjects[0];
    assert!(higher_order_tapes::closed_keys().is_empty());
    let without = passes(&plan, subject);

    assert!(higher_order_tapes::install(Arc::new(Refusing)));
    // The first run queues each branch it meets; the back end refuses each, which closes it.
    let queued = passes(&plan, subject);
    higher_order_tapes::wait_for_queued();
    let closed = passes(&plan, subject);
    assert_eq!(queued, without);
    assert_eq!(closed, without);

    let keys = higher_order_tapes::closed_keys();
    assert!(!keys.is_empty(), "no branch was closed");
    assert!(
        keys.iter()
            .all(|key| key.contains("the back end refused the tape's program")),
        "{keys:?}"
    );
    let statistics = higher_order_tapes::statistics();
    assert!(
        statistics.refused > 0 && statistics.closed > 0,
        "{statistics:?}"
    );
}
