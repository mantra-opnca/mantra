//! A FREM plan's chart coordinates and its natural parameters (issues #212, #302) are one map
//! and its inverse: the natural values `parameter_point_at` reports (covariate means, level
//! shifts, thresholds, the joint block's covariate rows as covariances) return the coordinates
//! they came from through `coordinates_from_natural_values`, which rebuilds the block from the
//! covariances alone (a Cholesky of the joint matrix, with an ordinal latent's pivot held at one).
//! A wrong row cursor or a dropped mean, shift or threshold moves a coordinate.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn setup(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded = load_event_document(events).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn round_trip(model: &[u8], events: &[u8]) -> usize {
    let (plan, population) = setup(model, events);
    let policy = RuntimePolicy::default();
    let field = PopulationMetricField::new(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let start = field.coordinates().unwrap();
    // Off the declared point too, so no coordinate round-trips by sitting at a special value.
    let moved: Vec<f64> = start
        .iter()
        .enumerate()
        .map(|(i, c)| c + 0.03 * mantra_types::math::sin(1.0 + i as f64))
        .collect();
    for coordinates in [start.clone(), moved] {
        let point = field.parameter_point_at(&coordinates).unwrap();
        assert_eq!(
            point.natural_values.len(),
            field.natural_parameter_descriptors().unwrap().len()
        );
        let back = field
            .coordinates_from_natural_values(&point.natural_values)
            .unwrap();
        assert_eq!(back.len(), coordinates.len());
        for (i, (a, b)) in back.iter().zip(&coordinates).enumerate() {
            assert!(
                (a - b).abs() <= 1e-9 * b.abs().max(1.0),
                "coordinate {i}: {a} vs {b}"
            );
        }
    }
    // A natural vector of the wrong length is refused by name.
    let point = field.parameter_point_at(&start).unwrap();
    let short = &point.natural_values[..point.natural_values.len() - 1];
    let error = field
        .coordinates_from_natural_values(short)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("natural parameter dimension mismatch"),
        "{error}"
    );
    start.len()
}

#[test]
fn a_continuous_frem_block_round_trips_through_its_natural_covariances() {
    let dimension = round_trip(
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json"),
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json"),
    );
    assert!(dimension > 0);
}

#[test]
fn a_categorical_frem_block_round_trips_its_level_shifts_and_cell_weights() {
    round_trip(
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json"),
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json"),
    );
}

#[test]
fn an_ordinal_frem_block_round_trips_its_thresholds_with_the_latent_pivot_held_at_one() {
    round_trip(
        include_bytes!("../../../fixtures/frem/linear_ordinal.model.json"),
        include_bytes!("../../../fixtures/frem/linear_ordinal.events.json"),
    );
}

#[test]
fn the_expected_block_product_refuses_a_frem_model_by_name() {
    let (plan, population) = setup(
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json"),
        include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json"),
    );
    let policy = RuntimePolicy::default();
    let error = PopulationMetricField::new(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ExpectedBlockProduct,
        1e-4,
        0.0,
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("expected block-product information does not support a FREM model"),
        "{error}"
    );
}
