//! A model that reads an `omega` leaf (issue #97) evaluates its individual parameters by value:
//! the leaf resolves through the value-only map as it does through the derivative maps. Without
//! it, `mantra diagnostics` refused every such model ("unresolved fixed parameter or covariate
//! __omega::..."), and a fit recorded its diagnostics as unavailable (found under issue #87).

use mantra_model::load_model_package;

#[test]
fn a_model_reading_an_omega_leaf_evaluates_its_individual_parameters() {
    let path = format!(
        "{}/../../validation/linear_algebra/fixtures/solve_initial.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let plan = load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(
        !plan.omega_leaf_values.is_empty(),
        "the fixture reads an omega leaf"
    );
    let eta = vec![0.0; plan.eta_ids.len()];
    let values = plan.evaluate_all_individual_parameters(&eta).unwrap();
    assert!(!values.is_empty());
    assert!(values.iter().all(|(_, v)| v.is_finite()), "{values:?}");
}
