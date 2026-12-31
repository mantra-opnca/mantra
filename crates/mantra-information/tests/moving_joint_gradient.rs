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
    let plan = &mantra_engine::covariates::bind_series_backed_covariates(
        plan.clone(),
        &population.declarations,
    )
    .unwrap();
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
        // The closure takes a plan whose FREM covariates are the subject's.
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)
            .unwrap()
            .unwrap_or_else(|| plan.clone());
        let blocks =
            subject_moving_joint_blocks_at(&bound, subject, &w, &precomputed, solver).unwrap();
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

/// Issue #494: on a FREM plan the gradient has the covariates' density and the FREM block's
/// coordinates, as the closures' second-order pass does.
#[test]
fn a_frem_plan_has_its_covariates_density() {
    check(
        "FREM",
        &moved(&compile(include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem.model.json"
        ))),
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json"),
    );
}

/// Issue #362: the batch a posterior sampler takes at a state is each subject's per-subject
/// gradient to the bit, its error included, with the engine passes in lanes or not: subjects in
/// lanes (the oral fixture at several dose levels), a subject the engine refuses among others in
/// lanes, and
/// a FREM plan, whose covariate term is added to either pass.
#[test]
fn the_batch_is_each_subjects_gradient_to_the_bit() {
    use mantra_information::subjects_moving_joint_gradients_at;
    let solver = GenericOdeSolverPolicy::default();
    let bits =
        |result: &mantra_types::Result<mantra_information::SubjectJointGradient>| match result {
            Err(error) => format!("error: {error}"),
            Ok(term) => format!(
                "{:016x} {:?} {:?}",
                term.conditional_nll.to_bits(),
                term.theta_gradient
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                term.latent_gradient
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            ),
        };
    let check = |label: &str,
                 plan: &ExecutableModelPlan,
                 population: &mantra_data::SegmentedPopulation,
                 laned: bool| {
        let basis = MovingBasis::for_omega(plan).unwrap();
        let k = basis.latent_dimension();
        let ws: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|s| {
                (0..k)
                    .map(|j| 0.4 * math::sin(0.9 * (j + 3 * s) as f64 + 0.2))
                    .collect()
            })
            .collect();
        let ws: Vec<&[f64]> = ws.iter().map(Vec::as_slice).collect();
        let single: Vec<String> = population
            .subjects
            .iter()
            .zip(&ws)
            .map(|(subject, w)| {
                bits(&subject_moving_joint_gradient_at(
                    plan, subject, w, &basis, solver,
                ))
            })
            .collect();
        let mut in_lanes = 0;
        for (lanes, threads) in [(1, 1), (2, 1), (4, 2), (8, 8)] {
            let (results, offered, taken) =
                mantra_engine::prepared::region(&population.subjects, Some(threads), || {
                    subjects_moving_joint_gradients_at(
                        plan,
                        &population.subjects,
                        &ws,
                        &basis,
                        lanes,
                        solver,
                    )
                })
                .unwrap();
            assert!(taken <= offered && offered <= population.subjects.len());
            in_lanes += taken;
            let batched: Vec<String> = results.iter().map(bits).collect();
            assert_eq!(batched, single, "{label}: {lanes} lanes, {threads} threads");
        }
        // Outside a region over the population every pass is per subject.
        let (results, _, taken) =
            subjects_moving_joint_gradients_at(plan, &population.subjects, &ws, &basis, 2, solver);
        assert_eq!(taken, 0, "{label}");
        assert_eq!(
            results.iter().map(bits).collect::<Vec<_>>(),
            single,
            "{label}"
        );
        assert_eq!(in_lanes > 0, laned, "{label}");
        single
    };

    // The oral fixture's two subjects at four dose levels: eight subjects of two lengths.
    let mut document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    let once = std::mem::take(&mut document.records);
    for copy in 0..4 {
        for record in &once {
            let mut record = record.clone();
            record.subject = mantra_types::SubjectId(format!("{}-{copy}", record.subject.0));
            record.source_row = document.records.len();
            if let mantra_data::EventKind::Dose {
                amount: Some(amount),
                ..
            } = &mut record.event
            {
                *amount *= 1.0 + 0.2 * copy as f64;
            }
            document.records.push(record);
        }
    }
    let population = compile_event_document(&document).unwrap();
    let plan = moved(&compile(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    )));
    let shown = check("oral", &plan, &population, true);
    assert!(shown.iter().all(|shown| !shown.starts_with("error")));

    // A subject the engine refuses, among subjects it does not.
    let plan = compile(include_bytes!(
        "../../../validation/error-handling/fixtures/oral_lognormal.model.json"
    ));
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/error-handling/fixtures/mixed_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let shown = check("a failing subject", &plan, &population, true);
    assert!(shown.iter().any(|shown| shown.starts_with("error")));
    assert!(shown.iter().any(|shown| !shown.starts_with("error")));

    // A FREM plan.
    let plan = compile(include_bytes!(
        "../../../fixtures/frem/one_compartment_oral_frem.model.json"
    ));
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let shown = check("FREM", &plan, &population, true);
    assert!(shown.iter().all(|shown| !shown.starts_with("error")));
}

/// Issue #425: the gradient through a subject's kernel program is the per-subject function's
/// to the bit and to the error, with the program made once and kept while the plan's parameter
/// values move, as a sampler's states move them. Fails for a program that holds anything read
/// from a parameter value, and for a pass that differs from the engine's in any bit.
#[test]
fn the_gradient_through_a_kept_program_is_the_per_subject_gradient_to_the_bit() {
    use mantra_information::{subject_moving_joint_gradient_in_program, SubjectGradientProgram};
    let solver = GenericOdeSolverPolicy::default();
    let bits = |result: mantra_types::Result<mantra_information::SubjectJointGradient>| match result
    {
        Err(error) => format!("error: {error}"),
        Ok(term) => format!(
            "{:016x} {:?} {:?}",
            term.conditional_nll.to_bits(),
            term.theta_gradient
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            term.latent_gradient
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        ),
    };
    // Returns, per subject, whether its passes ran in a program.
    let check = |label: &str, plans: &[ExecutableModelPlan], events: &[u8]| {
        let population =
            compile_event_document(&load_event_document(events).unwrap().document).unwrap();
        let mut held: Vec<SubjectGradientProgram> =
            vec![Default::default(); population.subjects.len()];
        for (point, plan) in plans.iter().enumerate() {
            let basis = MovingBasis::for_omega(plan).unwrap();
            let k = basis.latent_dimension();
            for (s, subject) in population.subjects.iter().enumerate() {
                for draw in 0..3 {
                    let w: Vec<f64> = (0..k)
                        .map(|j| 0.5 * math::sin(0.7 * (j + 3 * s + 5 * draw + point) as f64))
                        .collect();
                    assert_eq!(
                        bits(subject_moving_joint_gradient_in_program(
                            plan,
                            subject,
                            &w,
                            &basis,
                            solver,
                            &mut held[s],
                        )),
                        bits(subject_moving_joint_gradient_at(
                            plan, subject, &w, &basis, solver
                        )),
                        "{label}: point {point}, subject {s}, draw {draw}"
                    );
                }
            }
        }
        held.iter()
            .map(SubjectGradientProgram::in_program)
            .collect::<Vec<_>>()
    };

    // Three points of one plan: the declared start, Omega moved, and Omega moved twice.
    let start = compile(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    let once = moved(&start);
    let twice = moved(&once);
    let in_program = check(
        "oral",
        &[start, once, twice],
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );
    assert!(in_program.iter().all(|subject| *subject == Some(true)));

    // A subject the engine refuses, among subjects it does not: the same errors.
    let plan = compile(include_bytes!(
        "../../../validation/error-handling/fixtures/oral_lognormal.model.json"
    ));
    check(
        "a failing subject",
        &[plan.clone(), moved(&plan)],
        include_bytes!("../../../validation/error-handling/fixtures/mixed_population.events.json"),
    );

    // A FREM plan is refused before any program is asked for.
    let plan = compile(include_bytes!(
        "../../../fixtures/frem/one_compartment_oral_frem.model.json"
    ));
    let in_program = check(
        "FREM",
        &[plan],
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json"),
    );
    assert!(in_program.iter().all(Option::is_none));

    // A `generic_ode` plan has no kernel program, so no subject is asked for one.
    let plan = compile(include_bytes!(
        "../../../fixtures/generic_ode_multi_route.model.json"
    ));
    let in_program = check(
        "generic_ode",
        &[plan.clone(), moved(&plan)],
        include_bytes!("../../../fixtures/generic_ode_multi_route.events.json"),
    );
    assert!(in_program.iter().all(Option::is_none));
}
