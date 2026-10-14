//! A declared block-diagonal Omega structure (issue #34), from the grammar to the chart the
//! fitters move on: what compiles, what is refused, and that a move on the chart can never make a
//! structural zero anything but zero.

use mantra_manifolds::CovarianceChart;
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, CovarianceStructure, ModelPackage, SemanticId};

/// `one_compartment_oral`: Omega over `ETA_CL, ETA_V, ETA_KA` with `CL`-`V` correlated and `KA`
/// independent of both.
fn package() -> ModelPackage {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    load_model_package(bytes).unwrap().package
}

fn ids(names: &[&str]) -> Vec<SemanticId> {
    names
        .iter()
        .map(|name| SemanticId((*name).into()))
        .collect()
}

fn structured(blocks: &[&[&str]]) -> ModelPackage {
    let mut package = package();
    package.scientific_model.random_effects[0].structure =
        Some(CovarianceStructure::BlockDiagonal {
            blocks: blocks.iter().map(|block| ids(block)).collect(),
        });
    package
}

#[test]
fn a_block_diagonal_omega_has_only_its_within_group_coordinates() {
    let dense = package().compile().unwrap();
    assert_eq!(dense.omega_coordinate_dimension(), 6);
    assert!(dense.free_omega_structure().is_none());

    let plan = structured(&[&["ETA_CL", "ETA_V"], &["ETA_KA"]])
        .compile()
        .unwrap();
    assert_eq!(plan.free_omega_structure(), Some(vec![vec![0, 1], vec![2]]));
    assert_eq!(plan.omega_coordinate_dimension(), 4);
    assert_eq!(
        plan.omega_free_coordinate_entries(),
        vec![(0, 0), (1, 0), (1, 1), (2, 2)]
    );
    let point = plan.free_omega_chart_point().unwrap();
    let coordinates = point.coordinates().unwrap();
    assert_eq!(coordinates.len(), 4);
    let (_, jacobian) = point
        .natural_lower_triangle_and_coordinate_jacobian()
        .unwrap();
    assert!(jacobian.iter().all(|row| row.len() == 4));

    // A move on every coordinate leaves the structural cells exactly zero and the rest moved.
    let moved: Vec<f64> = coordinates
        .iter()
        .enumerate()
        .map(|(c, value)| value + 0.1 * (c as f64 + 1.0))
        .collect();
    let after = plan.with_free_omega_coordinates(&moved).unwrap();
    for (i, j) in [(2, 0), (2, 1), (0, 2), (1, 2)] {
        assert_eq!(after.omega[i][j], 0.0, "Omega[{i}][{j}] left zero");
        assert_eq!(after.omega_lower().unwrap()[i.max(j)][i.min(j)], 0.0);
    }
    assert_ne!(after.omega[1][0], plan.omega[1][0]);
    // Read back to rounding: the logged diagonal goes through `exp` and `ln`.
    let read_back = after
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap();
    assert_eq!(read_back.len(), moved.len());
    for (read, written) in read_back.iter().zip(&moved) {
        assert!((read - written).abs() <= 4.0 * f64::EPSILON * written.abs().max(1.0));
    }
    // The dense chart's coordinates are refused where the structure has fewer.
    assert!(plan.with_free_omega_coordinates(&[0.0; 6]).is_err());
}

#[test]
fn a_structure_disagreeing_with_the_declaration_is_refused_by_name() {
    // `CL` and `V` are correlated 0.01: putting them in different groups contradicts it.
    let error = structured(&[&["ETA_CL"], &["ETA_V", "ETA_KA"]])
        .compile()
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("ETA_V") && error.contains("ETA_CL") && error.contains("structural zero"),
        "{error}"
    );
    for (blocks, needle) in [
        (
            &[&["ETA_CL", "ETA_V"][..]][..],
            "do not name its effect ETA_KA",
        ),
        (
            &[&["ETA_CL", "ETA_V"][..], &["ETA_KA", "ETA_V"][..]][..],
            "more than once",
        ),
        (
            &[&["ETA_CL", "ETA_V"][..], &["ETA_KA", "ETA_Q"][..]][..],
            "names ETA_Q",
        ),
        (&[&["ETA_CL", "ETA_V", "ETA_KA"][..], &[][..]][..], "empty"),
    ] {
        let error = structured(blocks).compile().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    }
}

#[test]
fn a_structure_on_an_occasion_block_is_refused() {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral_iov_formulation.model.json");
    let mut package = load_model_package(bytes).unwrap().package;
    package.compile().unwrap();
    let occasion = package
        .scientific_model
        .random_effects
        .iter_mut()
        .find(|block| !block.level.is_subject())
        .unwrap();
    occasion.structure = Some(CovarianceStructure::BlockDiagonal {
        blocks: vec![occasion.effects.clone()],
    });
    let name = occasion.id.0.clone();
    let error = package.compile().unwrap_err().to_string();
    assert!(
        error.contains(&name) && error.contains("subject-level block only"),
        "{error}"
    );
}

#[test]
fn a_factor_with_a_nonzero_structural_cell_is_refused_by_the_plan() {
    let plan = structured(&[&["ETA_CL", "ETA_V"], &["ETA_KA"]])
        .compile()
        .unwrap();
    let mut lower = plan.free_omega_lower().unwrap().to_vec();
    lower[2][0] = 1e-3;
    let error = plan.with_free_omega_factor(&lower).unwrap_err().to_string();
    assert!(error.contains("structural zero"), "{error}");
}

#[test]
fn holding_a_group_leaves_the_structure_of_what_is_still_free() {
    let plan = structured(&[&["ETA_CL", "ETA_V"], &["ETA_KA"]])
        .compile()
        .unwrap();
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("IIV".into()),
        effects: ids(&["ETA_KA"]),
    }]);
    let resolved = mantra_model::held::resolve_held_parameters(&plan.model, &request).unwrap();
    let held = plan.with_held_parameters(&resolved).unwrap();
    // One group is left free, so the free sub-block is dense.
    assert!(held.free_omega_structure().is_none());
    assert_eq!(held.omega_coordinate_dimension(), 3);
}

#[test]
fn an_undeclared_structure_leaves_the_wire_form_and_hash_alone() {
    let plain = package();
    let text = serde_json::to_string(&plain).unwrap();
    assert!(!text.contains("structure"));
    let declared = structured(&[&["ETA_CL", "ETA_V"], &["ETA_KA"]]);
    let round_trip: ModelPackage =
        serde_json::from_str(&serde_json::to_string(&declared).unwrap()).unwrap();
    assert_eq!(round_trip, declared);
    assert_ne!(
        plain.semantic_hash().unwrap(),
        declared.semantic_hash().unwrap()
    );
}
