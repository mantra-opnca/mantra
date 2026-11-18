//! The first-order moving-basis joint gradient (issue #304, a posterior sampler's leapfrog step)
//! is the second-order blocks' first order: value, theta gradient and latent gradient agree with
//! `subject_moving_joint_blocks_at` on a dense Omega, a held interior cell (whose dependent factor
//! entry moves with several coordinates), a `same` replica (a chart coordinate writing two cells
//! of `B`) and a block-diagonal structure.

use mantra_data::{compile_event_document, load_event_document};
use mantra_information::{
    subject_moving_joint_blocks_at, subject_moving_joint_gradient_at, MovingBasis,
    OmegaPrecomputedDerivatives,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, SemanticId};
use mantra_types::math;

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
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

fn check(label: &str, plan: &ExecutableModelPlan, events: &[u8]) {
    let population =
        compile_event_document(&load_event_document(events).unwrap().document).unwrap();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(plan).unwrap();
    let basis = MovingBasis::for_omega(plan).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let k = basis.latent_dimension();
    let mut compared = 0;
    for (s, subject) in population.subjects.iter().take(3).enumerate() {
        let w: Vec<f64> = (0..k)
            .map(|j| 0.6 * math::sin(1.3 * (j + 2 * s) as f64 + 0.4))
            .collect();
        let first = subject_moving_joint_gradient_at(plan, subject, &w, &basis, solver)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let blocks =
            subject_moving_joint_blocks_at(plan, subject, &w, &precomputed, solver).unwrap();
        let close = |a: f64, b: f64, what: String| {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
                "{label}, subject {s}, {what}: first order {a} against the blocks' {b}"
            );
        };
        close(
            first.conditional_nll,
            blocks.conditional_nll,
            "value".into(),
        );
        assert_eq!(first.theta_gradient.len(), blocks.theta_gradient.len());
        assert_eq!(first.latent_gradient.len(), blocks.eta_gradient.len());
        for (i, (a, b)) in first
            .theta_gradient
            .iter()
            .zip(&blocks.theta_gradient)
            .enumerate()
        {
            close(*a, *b, format!("theta {i}"));
            compared += 1;
        }
        for (j, (a, b)) in first
            .latent_gradient
            .iter()
            .zip(&blocks.eta_gradient)
            .enumerate()
        {
            close(*a, *b, format!("latent {j}"));
            compared += 1;
        }
    }
    assert!(compared > 6, "{label}: {compared} entries compared");
}

#[test]
fn the_first_order_gradient_is_the_blocks_first_order_on_every_omega_structure() {
    let dense = compile(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    check(
        "dense",
        &moved(&dense),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );

    let cell = compile(include_bytes!(
        "../../../validation/parameter_holding/fixtures/cell_initial.model.json"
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
    check(
        "held cell",
        &moved(&held),
        include_bytes!(
            "../../../validation/parameter_holding/fixtures/cell_population.events.json"
        ),
    );

    let replica = compile(include_bytes!(
        "../../../validation/covariance_replication/fixtures/initial.model.json"
    ));
    assert!(!replica.omega_replicas.is_empty());
    check(
        "replica",
        &moved(&replica),
        include_bytes!(
            "../../../validation/covariance_replication/fixtures/population.events.json"
        ),
    );

    // The oral fixture's Omega is block-shaped already ({CL, V} and KA): declared so, the chart
    // drops the cross-block entries. A closed-form kernel, so both passes agree to rounding (a
    // `generic_ode` plan's first- and second-order passes integrate different sensitivity
    // systems and agree to the integrator's tolerance only).
    let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    document["scientific_model"]["random_effects"][0]["structure"] = serde_json::json!({
        "kind": "block_diagonal",
        "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]],
    });
    let structured = compile(&serde_json::to_vec(&document).unwrap());
    assert!(structured.free_omega_structure().is_some());
    check(
        "block diagonal",
        &moved(&structured),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );
}

#[test]
fn a_frem_plan_is_refused_by_name() {
    let plan = compile(include_bytes!(
        "../../../fixtures/frem/one_compartment_oral_frem.model.json"
    ));
    let basis = MovingBasis::for_omega(&plan).unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let w = vec![0.0; basis.latent_dimension()];
    let error = subject_moving_joint_gradient_at(
        &plan,
        &population.subjects[0],
        &w,
        &basis,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("FREM"), "{error}");
}
