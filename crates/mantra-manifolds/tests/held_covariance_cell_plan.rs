//! A held interior covariance cell (issue #209) from the held-parameter request to the chart the
//! fitters move on: what resolves, what is refused by name, and that a move on the chart leaves
//! the held number exactly where the model declared it while the variances move.

use mantra_manifolds::CovarianceChart;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, CovarianceStructure, ModelPackage, SemanticId};

fn package() -> ModelPackage {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    load_model_package(bytes).unwrap().package
}

fn id(name: &str) -> SemanticId {
    SemanticId(name.into())
}

fn cell(a: &str, b: &str) -> HeldTarget {
    HeldTarget::CovarianceCell {
        block: id("IIV"),
        effects: [id(a), id(b)],
    }
}

fn held_plan(targets: Vec<HeldTarget>) -> mantra_model::ExecutableModelPlan {
    let package = package();
    let plan = package.compile().unwrap();
    let resolved = resolve_held_parameters(
        &package.scientific_model,
        &HeldParameterRequest::new(targets),
    )
    .unwrap();
    plan.with_held_parameters(&resolved).unwrap()
}

#[test]
fn a_held_cell_leaves_its_coordinate_and_keeps_the_declared_number_through_a_move() {
    // Omega = [[.09, .01, 0], [.01, .09, 0], [0, 0, .16]]: hold Cov(CL, V) = .01.
    let plan = held_plan(vec![cell("ETA_V", "ETA_CL")]);
    assert_eq!(plan.omega_coordinate_dimension(), 5);
    assert_eq!(
        plan.omega_free_coordinate_entries(),
        vec![(0, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    );
    assert!(plan.has_any_held_parameters());
    assert_eq!(plan.omega_free_dimension(), 3, "both effects stay free");

    let point = plan.free_omega_chart_point().unwrap();
    let coordinates = point.coordinates().unwrap();
    assert_eq!(coordinates.len(), 5);
    let moved: Vec<f64> = coordinates
        .iter()
        .enumerate()
        .map(|(c, x)| x + 0.07 * (c as f64 + 1.0))
        .collect();
    let after = plan.with_free_omega_coordinates(&moved).unwrap();
    assert_eq!(after.omega[1][0], 0.01, "the declared number, to the bit");
    assert_eq!(after.omega[0][1], 0.01);
    assert_ne!(after.omega[0][0], plan.omega[0][0], "its variances moved");
    assert_ne!(after.omega[1][1], plan.omega[1][1]);
    // The plan carries the request through a recompiling mutator.
    let written = after.with_omega(&after.omega).unwrap();
    assert_eq!(written.omega_held_cells, plan.omega_held_cells);
    // A move on the chart reads back.
    let read_back = after
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap();
    for (read, written) in read_back.iter().zip(&moved) {
        assert!((read - written).abs() <= 1e-12 * written.abs().max(1.0));
    }
    // The request the plan reports is the one that made it.
    assert_eq!(
        plan.held_parameter_request().unwrap().held,
        vec![cell("ETA_CL", "ETA_V")]
    );
}

#[test]
fn a_held_zero_cell_inside_a_dense_block_is_a_cell_no_group_or_structure_covers() {
    // Cov(KA, CL) = 0 held while Cov(KA, V) and the variances are free: neither a whole group, a
    // `same` tie, nor a block-diagonal structure says that.
    let plan = held_plan(vec![cell("ETA_KA", "ETA_CL")]);
    assert_eq!(plan.omega_coordinate_dimension(), 5);
    let point = plan.free_omega_chart_point().unwrap();
    let mut x = point.coordinates().unwrap();
    // Free the cell it does not hold: Cov(KA, V) moves off its declared zero.
    let at = plan
        .omega_free_coordinate_entries()
        .iter()
        .position(|&e| e == (2, 1))
        .unwrap();
    x[at] = 0.03;
    let after = plan.with_free_omega_coordinates(&x).unwrap();
    assert_eq!(after.omega[2][0], 0.0);
    assert_ne!(after.omega[2][1], 0.0);
}

#[test]
fn a_held_cell_is_refused_by_name_where_it_is_no_interior_cell_of_the_block() {
    let package = package();
    let resolve = |targets: Vec<HeldTarget>| {
        resolve_held_parameters(
            &package.scientific_model,
            &HeldParameterRequest::new(targets),
        )
    };
    let refused = |targets: Vec<HeldTarget>, needle: &str| {
        let error = resolve(targets).unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    refused(vec![cell("ETA_CL", "ETA_CL")], "twice");
    refused(vec![cell("ETA_CL", "ETA_Q")], "ETA_Q");
    refused(
        vec![cell("ETA_CL", "ETA_V"), cell("ETA_V", "ETA_CL")],
        "more than once",
    );
    refused(
        vec![
            cell("ETA_CL", "ETA_V"),
            HeldTarget::RandomEffectGroup {
                block: id("IIV"),
                effects: vec![id("ETA_CL"), id("ETA_V")],
            },
        ],
        "held group",
    );
    // A cell across two groups of a declared structure is a structural zero.
    let mut structured = package.clone();
    structured.scientific_model.random_effects[0].structure =
        Some(CovarianceStructure::BlockDiagonal {
            blocks: vec![vec![id("ETA_CL"), id("ETA_V")], vec![id("ETA_KA")]],
        });
    let error = resolve_held_parameters(
        &structured.scientific_model,
        &HeldParameterRequest::new(vec![cell("ETA_KA", "ETA_CL")]),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("structural zero"), "{error}");
}

fn correlation(a: &str, b: &str) -> HeldTarget {
    HeldTarget::CorrelationCell {
        block: id("IIV"),
        effects: [id(a), id(b)],
    }
}

/// Issue #325: a held correlation resolves to the number the declared covariance has, leaves its
/// coordinate, lets the covariance follow the variances through a move, and is carried back out as
/// the request that made it.
#[test]
fn a_held_correlation_keeps_its_ratio_while_the_covariance_follows_the_variances() {
    // Omega = [[.09, .01, 0], [.01, .09, 0], [0, 0, .16]]: hold Corr(CL, V) = .01 / .09.
    let plan = held_plan(vec![correlation("ETA_V", "ETA_CL")]);
    assert_eq!(plan.omega_coordinate_dimension(), 5);
    let held = plan.free_omega_held_cells();
    assert_eq!(held.len(), 1);
    assert!(held[0].correlation);
    assert!((held[0].value - 0.01 / 0.09).abs() < 1e-15);

    let point = plan.free_omega_chart_point().unwrap();
    let coordinates = point.coordinates().unwrap();
    let moved: Vec<f64> = coordinates
        .iter()
        .enumerate()
        .map(|(c, x)| x + 0.07 * (c as f64 + 1.0))
        .collect();
    let after = plan.with_free_omega_coordinates(&moved).unwrap();
    let rho = after.omega[1][0] / (after.omega[0][0] * after.omega[1][1]).sqrt();
    assert!(
        (rho - 0.01 / 0.09).abs() < 1e-12,
        "the ratio is held: {rho}"
    );
    assert_ne!(after.omega[1][0], plan.omega[1][0], "the covariance moved");
    // A recompiling mutator keeps it, and a move on the chart reads back.
    let written = after.with_omega(&after.omega).unwrap();
    assert_eq!(written.omega_held_cells, plan.omega_held_cells);
    let read_back = after
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap();
    for (read, written) in read_back.iter().zip(&moved) {
        assert!((read - written).abs() <= 1e-12 * written.abs().max(1.0));
    }
    assert_eq!(
        plan.held_parameter_request().unwrap().held,
        vec![correlation("ETA_CL", "ETA_V")]
    );
}

#[test]
fn a_held_correlation_is_refused_by_name_where_the_chart_has_none() {
    let package = package();
    let resolve = |targets: Vec<HeldTarget>| {
        resolve_held_parameters(
            &package.scientific_model,
            &HeldParameterRequest::new(targets),
        )
    };
    let refused = |targets: Vec<HeldTarget>, needle: &str| {
        let error = resolve(targets).unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    // Not the first effect: the quadratic with a negative discriminant.
    refused(
        vec![correlation("ETA_KA", "ETA_V")],
        "first effect of its group",
    );
    // A variance is no interior cell.
    refused(vec![correlation("ETA_CL", "ETA_CL")], "twice");
    // Beside a held covariance cell, whose solve reads the same row.
    refused(
        vec![correlation("ETA_V", "ETA_CL"), cell("ETA_KA", "ETA_V")],
        "correlation and a covariance cell",
    );
    refused(
        vec![correlation("ETA_V", "ETA_CL"), cell("ETA_V", "ETA_CL")],
        "more than once",
    );
}
