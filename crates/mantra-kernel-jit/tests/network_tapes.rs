//! Whole population gradients whose `generic_ode` tape calls a network, with the tape compiled by
//! Cranelift (issue #425), against the same gradients with no back end installed.
//!
//! One test in its own binary: installing a back end is once per process, so the gradients with
//! none are taken first.

use std::path::Path;
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::kernel_program::higher_order_tapes;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_kernel_jit::Cranelift;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, LogDetHessianModel,
    RuntimePolicy,
};
use serde_json::Value;

#[path = "../../support/varied_network.rs"]
mod varied_network;

fn fixture(name: &str) -> Vec<u8> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    std::fs::read(root.join(name)).unwrap()
}

/// One gradient: which derivative, by which stepper.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Arm {
    /// Theta-linear third order: a call is one fused step.
    Forward(GenericOdeSolverMethod),
    /// Third order with a dense second derivative: a call's operations are walked.
    ClosureThird,
    /// Fourth order: a call's operations are walked.
    ClosureFourth,
}

const ARMS: [Arm; 5] = [
    // `bdf` is the default, which `network_forward` steps by `rodas4_jet`.
    Arm::Forward(GenericOdeSolverMethod::Bdf),
    Arm::Forward(GenericOdeSolverMethod::Tsit45Jet),
    Arm::Forward(GenericOdeSolverMethod::Vern7Jet),
    Arm::ClosureThird,
    Arm::ClosureFourth,
];

fn gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    arm: Arm,
    threads: usize,
) -> Vec<u64> {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    let values = match arm {
        Arm::Forward(method) => {
            policy.generic_ode_solver.higher_order = method;
            let adjoint = population_laplace_nll_implicit_adjoint_gradient_network_forward(
                plan, population, &policy, None,
            )
            .unwrap();
            assert!(adjoint.failed_subjects.is_empty());
            adjoint.gradient.gradient.values
        }
        Arm::ClosureThird | Arm::ClosureFourth => {
            policy.generic_ode_solver.higher_order = GenericOdeSolverMethod::Tsit45Jet;
            if arm == Arm::ClosureThird {
                policy.logdet_hessian = LogDetHessianModel::Excluded;
            }
            population_laplace_nll_implicit_function_theorem_closure(plan, population, &policy)
                .unwrap()
                .0
                .gradient
                .values
        }
    };
    values.iter().map(|value| value.to_bits()).collect()
}

/// Every gradient compiled is the walk's to the bit, at 1, 2 and 8 threads and while the programs
/// are being made, over a network with one hidden layer and one with two, a skip, a frozen weight,
/// a positive second output and a shared weight; and in each the program did answer calls. Fails
/// for a compiled loop that differs from the walk at any member, a fused program run where the
/// solve walks the operations or the reverse, and for a drive that never asks for a program.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_gradient_with_compiled_network_tapes_is_the_walks_to_the_bit() {
    let hybrid: Value = serde_json::from_slice(&fixture("neural_hybrid_ode.model.json")).unwrap();
    let document = load_event_document(&fixture("neural_hybrid_ode.events.json")).unwrap();
    let mut population = compile_event_document(&document.document).unwrap();
    population.subjects.truncate(2);
    let plans: Vec<(&str, ExecutableModelPlan)> = [
        ("one hidden layer", hybrid.clone()),
        ("two hidden layers", varied_network::varied(hybrid.clone())),
        ("a shared weight", varied_network::shared(hybrid)),
    ]
    .into_iter()
    .map(|(name, model)| {
        let package = load_model_package(&serde_json::to_vec(&model).unwrap()).unwrap();
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            package.package.compile().unwrap(),
            &population.declarations,
        )
        .unwrap();
        (name, plan)
    })
    .collect();
    let all = |threads| -> Vec<Vec<u64>> {
        plans
            .iter()
            .flat_map(|(_, plan)| ARMS.map(|arm| gradient(plan, &population, arm, threads)))
            .collect()
    };

    let walked = all(1);
    assert!(higher_order_tapes::held_programs().is_empty());
    assert!(higher_order_tapes::install(Arc::new(Cranelift)));
    assert_eq!(all(8), walked, "while the programs are made");
    higher_order_tapes::wait_for_queued();
    all(1);
    higher_order_tapes::wait_for_queued();

    for (index, want) in walked.iter().enumerate() {
        let (name, plan) = &plans[index / ARMS.len()];
        let arm = ARMS[index % ARMS.len()];
        let before = higher_order_tapes::statistics();
        for threads in [1, 2, 8] {
            assert_eq!(
                gradient(plan, &population, arm, threads),
                *want,
                "{name}, {arm:?}, {threads} threads"
            );
        }
        let after = higher_order_tapes::statistics();
        let (compiled, by_walk) = (
            after.in_program - before.in_program,
            after.walked - before.walked,
        );
        assert!(
            compiled > 100 && by_walk * 20 < compiled,
            "{name}, {arm:?}: {compiled} calls compiled, {by_walk} walked: {:?}",
            higher_order_tapes::closed_keys()
        );
    }
    // Controls: both walks were programs, at both orders.
    let held = higher_order_tapes::held_programs();
    for (order, fused) in [(3, true), (3, false), (4, false)] {
        assert!(
            held.iter()
                .any(|held| held.looped && held.order == order && held.fused == fused),
            "order {order} fused {fused}: {held:?}"
        );
    }
    assert_eq!(higher_order_tapes::statistics().refused, 0);
}
