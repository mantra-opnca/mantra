//! The implicit-adjoint `LaplaceContinuous` gradient under the factored joint pass (issue #434)
//! contracts the adjoint's weights in the individual values (`factored_adjoint`) and never forms
//! the joint third-order derivative. It is the direct realization's gradient to rounding, split
//! the same way (the mode held, and its correction) with the same adjoint, on every kernel the
//! pass admits and on every Omega structure the moving basis carries: dense, a held interior cell
//! (a dependent factor entry), a `same` replica (a chart coordinate writing two cells of `B`) and
//! a block-diagonal structure. A dropped chain term (the moving basis's chart derivative, a
//! residual parameter, the third-order contraction) is off by a whole term. A plan the factored
//! pass does not cover is refused by name before any subject runs.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::population_laplace_nll_implicit_adjoint_gradient;
use mantra_manifolds::CovarianceChart;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, SemanticId};
use mantra_types::{math, ExecutionPolicy, JointPassRealization};

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(events: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(events).unwrap().document).unwrap()
}

/// `plan` with its Omega chart moved off the declared start.
fn moved(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let coordinates: Vec<f64> = plan
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(c, x)| x + 0.08 * math::cos(c as f64 + 1.0))
        .collect();
    plan.with_free_omega_coordinates(&coordinates).unwrap()
}

fn policy(pass: JointPassRealization) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            joint_pass: pass,
            ..ExecutionPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

/// `b` is `a` to rounding: each entry within `1e-9` of the vector's largest entry plus `1e-8` of
/// its own size. Returns whether any entry's bits differ.
fn agree(label: &str, what: &str, a: &[f64], b: &[f64]) -> bool {
    assert_eq!(a.len(), b.len(), "{label}: {what} lengths");
    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= 1e-9 * scale + 1e-8 * x.abs(),
            "{label}: {what} {i}: direct {x} against factored {y}"
        );
    }
    a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
}

fn check(label: &str, plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> bool {
    let direct = population_laplace_nll_implicit_adjoint_gradient(
        plan,
        population,
        &policy(JointPassRealization::Direct),
    )
    .unwrap_or_else(|e| panic!("{label}, direct: {e}"));
    let factored = population_laplace_nll_implicit_adjoint_gradient(
        plan,
        population,
        &policy(JointPassRealization::Factored),
    )
    .unwrap_or_else(|e| panic!("{label}, factored: {e}"));
    assert_eq!(direct.failed_subjects, factored.failed_subjects, "{label}");
    assert_eq!(
        direct.unconverged_subjects, factored.unconverged_subjects,
        "{label}"
    );
    assert_eq!(direct.subjects.len(), factored.subjects.len(), "{label}");
    assert!(!direct.subjects.is_empty(), "{label}: no subject evaluated");
    let mut differs = agree(
        label,
        "gradient",
        &direct.gradient.gradient.values,
        &factored.gradient.gradient.values,
    );
    differs |= agree(label, "stop", &direct.stop_values, &factored.stop_values);
    differs |= agree(
        label,
        "correction",
        &direct.ebe_sensitivity_correction,
        &factored.ebe_sensitivity_correction,
    );
    for (a, b) in direct.subjects.iter().zip(&factored.subjects) {
        assert_eq!(a.subject, b.subject, "{label}");
        // The mode is the search's, whichever pass differentiates at it.
        assert_eq!(a.eta_hat, b.eta_hat, "{label}: {:?}", a.subject);
        let subject = format!("{label}, {:?}", a.subject);
        agree(&subject, "subject gradient", &a.gradient, &b.gradient);
        agree(&subject, "adjoint", &a.adjoint, &b.adjoint);
    }
    differs
}

#[test]
fn the_factored_adjoint_is_the_direct_adjoint_gradient_on_every_kernel_and_structure() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let read = |path: &str| std::fs::read(format!("{root}{path}")).unwrap();
    let kernels = [
        ("one_compartment_oral", "one_compartment_oral"),
        (
            "one_compartment_oral_heavy_tail_t_dist",
            "one_compartment_oral",
        ),
        ("mammillary_two_compartment", "mammillary_two_compartment"),
        (
            "mammillary_three_compartment",
            "mammillary_three_compartment",
        ),
        (
            "mammillary_four_compartment_extravascular",
            "mammillary_four_compartment_extravascular",
        ),
        ("mammillary_dual_absorption", "mammillary_dual_absorption"),
        (
            "one_compartment_michaelis_menten_multi_dose",
            "one_compartment_michaelis_menten_multi_dose",
        ),
        (
            "one_compartment_zero_order_elimination_multi_dose",
            "one_compartment_zero_order_elimination_multi_dose",
        ),
        // A `generic_ode` proved affine, through its factored dynamics (issue #434).
        ("two_compartment_iv_bolus", "two_compartment_iv_bolus"),
    ];
    let mut ran = 0;
    for (model, events) in kernels {
        let plan = moved(&compile(&read(&format!("fixtures/{model}.model.json"))));
        let population = population(&read(&format!("fixtures/{events}.events.json")));
        if check(model, &plan, &population) {
            ran += 1;
        }
    }
    let warfarin = "validation/ferx/cases/warfarin_ode_laplace/mantra";
    let plan = moved(&compile(&read(&format!("{warfarin}/model.template.json"))));
    if check(
        "warfarin_ode_laplace",
        &plan,
        &population(&read(&format!("{warfarin}/events.json"))),
    ) {
        ran += 1;
    }

    let cell = compile(&read(
        "validation/parameter_holding/fixtures/cell_initial.model.json",
    ));
    let block = cell.model.random_effects[0].id.clone();
    let effects: Vec<SemanticId> = cell.eta_ids.iter().take(2).cloned().collect();
    let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
        block,
        effects: [effects[0].clone(), effects[1].clone()],
    }]);
    let held = cell
        .with_held_parameters(&resolve_held_parameters(&cell.model, &request).unwrap())
        .unwrap();
    let cell_population = population(&read(
        "validation/parameter_holding/fixtures/cell_population.events.json",
    ));
    if check("held cell", &moved(&held), &cell_population) {
        ran += 1;
    }

    let replica = compile(&read(
        "validation/covariance_replication/fixtures/initial.model.json",
    ));
    assert!(!replica.omega_replicas.is_empty());
    let replica_population = population(&read(
        "validation/covariance_replication/fixtures/population.events.json",
    ));
    if check("replica", &moved(&replica), &replica_population) {
        ran += 1;
    }

    let mut document: serde_json::Value =
        serde_json::from_slice(&read("fixtures/one_compartment_oral.model.json")).unwrap();
    document["scientific_model"]["random_effects"][0]["structure"] = serde_json::json!({
        "kind": "block_diagonal",
        "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]],
    });
    let structured = compile(&serde_json::to_vec(&document).unwrap());
    assert!(structured.free_omega_structure().is_some());
    let oral = population(&read("fixtures/one_compartment_oral.events.json"));
    if check("block diagonal", &moved(&structured), &oral) {
        ran += 1;
    }
    // The factored realization ran: a case whose every entry kept its bits would not show it.
    assert!(ran >= 8, "{ran} cases differed in their last bits");
}

#[test]
fn a_plan_the_factored_pass_does_not_cover_is_refused_before_any_subject() {
    let plan = compile(include_bytes!(
        "../../../fixtures/two_compartment_matrix_exponential.model.json"
    ));
    let population = population(include_bytes!(
        "../../../fixtures/two_compartment_matrix_exponential.events.json"
    ));
    let error = population_laplace_nll_implicit_adjoint_gradient(
        &plan,
        &population,
        &policy(JointPassRealization::Factored),
    )
    .expect_err("an uncovered plan is refused");
    let message = error.to_string();
    assert!(
        message.contains("factored joint pass") && message.contains("reads the plan's leaves"),
        "{message}"
    );
}
