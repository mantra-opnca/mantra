//! Issue #332: a plan whose rules generate events never runs on a path that reads the recorded
//! stream alone. Each path is asked with a plan it accepts, then with the same plan given rules,
//! so a gate that stops asking fails here instead of dropping the events.

use super::*;
use mantra_data::{compile_event_document, load_event_document};
use mantra_model::model_events::CompiledModelEvents;

/// Each closed-form kind's plan and a subject its fast paths run.
fn accepted() -> Vec<(ExecutableModelPlan, SubjectEvents)> {
    macro_rules! case {
        ($name:literal) => {
            case(
                include_bytes!(concat!("../../../../fixtures/", $name, ".model.json")),
                include_bytes!(concat!("../../../../fixtures/", $name, ".events.json")),
            )
        };
    }
    vec![
        case!("one_compartment_oral"),
        case!("mammillary_two_compartment"),
        case!("one_compartment_michaelis_menten_multi_dose"),
        case!("one_compartment_zero_order_elimination_multi_dose"),
        case!("two_compartment_matrix_exponential"),
    ]
}

fn compiled(model: &[u8]) -> ExecutableModelPlan {
    mantra_model::load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn case(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SubjectEvents) {
    let document = load_event_document(events).unwrap().document;
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    (compiled(model), subject)
}

fn rules() -> CompiledModelEvents {
    let plan = compiled(include_bytes!(
        "../../../../validation/model_events/fixtures/rescue.model.json"
    ));
    assert!(!plan.model_events.is_empty());
    plan.model_events.clone()
}

/// `accepts` holds for `plan` and not for `plan` with rules.
fn gated(path: &str, plan: &ExecutableModelPlan, accepts: impl Fn(&ExecutableModelPlan) -> bool) {
    let kind = plan.kernel.kind_name();
    assert!(accepts(plan), "{path} takes the {kind} plan without rules");
    let mut with_rules = plan.clone();
    with_rules.model_events = rules();
    assert!(!accepts(&with_rules), "{path} runs a {kind} plan's rules");
}

#[test]
fn the_lane_loops_refuse_a_plan_with_model_events() {
    for (plan, subject) in accepted() {
        let kernel = Kernel::of(&plan).unwrap();
        gated("the lane loop", &plan, |plan| {
            kernel.executes(plan, &subject)
        });
    }
}

#[test]
fn every_kernel_program_refuses_a_plan_with_model_events() {
    let solver = GenericOdeSolverPolicy::default();
    for (plan, subject) in accepted() {
        let q = plan.eta_dimension();
        gated("the first-order program", &plan, |plan| {
            FirstOrderProgram::new(plan, q, solver).is_ok()
        });
        gated("the second-order program", &plan, |plan| {
            SecondOrderProgram::new(plan, q, solver).is_ok()
        });
        gated("the value program", &plan, |plan| {
            ValueProgram::new(plan, solver).is_ok()
        });
        gated("the first-order sensitivities program", &plan, |plan| {
            first_order_sensitivities_program(plan, &subject).is_ok()
        });
        gated("the mode search's program", &plan, |plan| {
            SubjectModeSensitivities::program(plan, &subject).is_ok()
        });
    }
}

#[test]
fn a_device_batch_refuses_a_plan_with_model_events() {
    let (plan, _) = accepted().remove(0);
    gated("the value batch", &plan, |plan| {
        crate::value_batch::problem(plan, GenericOdeSolverPolicy::default(), false).is_ok()
    });
}

#[test]
fn the_factored_joint_pass_refuses_a_plan_with_model_events() {
    for (plan, _) in accepted() {
        // The matrix exponential has no factored pass with or without rules.
        if !matches!(plan.kernel, CompiledComponent::MatrixExponential(_)) {
            gated("the factored joint pass", &plan, |plan| {
                crate::factored_joint::refusal(plan, GenericOdeSolverPolicy::default()).is_none()
            });
        }
    }
}
