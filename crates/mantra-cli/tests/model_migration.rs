use mantra_api::{data, engine, geometry, information, model};

fn package(bytes: &[u8]) -> model::ModelPackage {
    model::load_model_package(bytes).unwrap().package
}

#[test]
fn v1alpha1_migration_preserves_the_executable_scientific_slice() {
    let legacy = package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.v1alpha1.json"
    ));
    let current = package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    let events = data::load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap();
    let population = data::compile_events(&events.document.records).unwrap();
    let legacy_plan = legacy.compile().unwrap();
    let current_plan = current.compile().unwrap();

    assert_eq!(
        legacy.semantic_hash().unwrap(),
        current.semantic_hash().unwrap()
    );
    for subject in &population.subjects {
        let legacy_predictions = engine::simulate_subject(
            &legacy_plan,
            subject,
            &vec![0.0; legacy_plan.eta_dimension()],
            model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let current_predictions = engine::simulate_subject(
            &current_plan,
            subject,
            &vec![0.0; current_plan.eta_dimension()],
            model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(legacy_predictions, current_predictions);
    }

    let policy = model::RuntimePolicy::default();
    assert_eq!(
        engine::evaluate_population(&legacy_plan, &population, &policy).unwrap(),
        engine::evaluate_population(&current_plan, &population, &policy).unwrap()
    );
    assert_eq!(
        information::expected_fim_eta_zero(
            &legacy_plan,
            &population,
            1e-5,
            model::GenericOdeSolverPolicy::default()
        )
        .unwrap(),
        information::expected_fim_eta_zero(
            &current_plan,
            &population,
            1e-5,
            model::GenericOdeSolverPolicy::default()
        )
        .unwrap()
    );
    assert_eq!(
        geometry::analyze_geometry(
            &legacy,
            &population,
            &policy,
            &geometry::GeometryRequest::default(),
        )
        .unwrap(),
        geometry::analyze_geometry(
            &current,
            &population,
            &policy,
            &geometry::GeometryRequest::default(),
        )
        .unwrap()
    );
}
