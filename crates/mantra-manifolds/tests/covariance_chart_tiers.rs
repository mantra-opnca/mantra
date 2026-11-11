//! The covariance chart of every tier of a plan (issue #278): Omega whole and free, the occasion
//! block's Pi, the period block's Rho and a group tier's `Sigma_group`. A chart point carries the
//! factor the plan holds, and a move on the chart hands a factor back to the plan, so the
//! variance a coordinate names is the variance the plan then holds. The blocks here are 1 x 1, so
//! every expected value is a square of a standard deviation written down by hand.

use mantra_manifolds::{CholeskyPattern, CovarianceChart, SpdPoint};
use mantra_model::{
    load_model_package, CovarianceStructure, ExecutableModelPlan, ModelPackage, SemanticId,
};
use mantra_types::math;
use std::sync::Arc;

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// IIV, an occasion block (variance 0.03) and a group tier on SITE (variance 0.09).
fn group_plan() -> ExecutableModelPlan {
    plan_of(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"
    ))
}

/// IIV (0.04), an occasion block (0.01) and a period block (0.01).
fn period_plan() -> ExecutableModelPlan {
    plan_of(include_bytes!(
        "../../../validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json"
    ))
}

fn oral_package() -> ModelPackage {
    load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b}");
}

#[test]
fn the_occasion_block_chart_point_holds_pi_and_its_factor_and_moves_by_coordinates() {
    let plan = group_plan();
    let point = plan.pi_chart_point().unwrap();
    close(point.matrix()[0][0], 0.03, 1e-18);
    close(point.lower()[0][0], 0.03_f64.sqrt(), 1e-16);
    // The log-Cholesky coordinate of a 1 x 1 block is the log of its standard deviation.
    close(
        point.coordinates().unwrap()[0],
        math::ln(0.03_f64.sqrt()),
        1e-15,
    );
    // The free sub-block is the whole block here.
    assert_eq!(plan.free_pi_chart_point().unwrap().matrix(), point.matrix());

    // Standard deviation 0.2 is variance 0.04; the plan then holds that Pi and that factor.
    let moved = plan.with_free_pi_coordinates(&[math::ln(0.2_f64)]).unwrap();
    let after = moved.pi_chart_point().unwrap();
    close(after.matrix()[0][0], 0.04, 1e-15);
    close(after.lower()[0][0], 0.2, 1e-15);
    // The other tiers are untouched.
    assert_eq!(moved.omega, plan.omega);
    assert_eq!(
        moved.sigma_group_chart_point(0).unwrap().matrix(),
        plan.sigma_group_chart_point(0).unwrap().matrix()
    );
    // A coordinate vector of the wrong length is refused, not truncated.
    assert!(plan.with_free_pi_coordinates(&[0.0, 0.0, 0.0]).is_err());
}

#[test]
fn the_period_block_chart_point_holds_rho_and_its_factor_and_moves_by_coordinates() {
    let plan = period_plan();
    let point = plan.rho_chart_point().unwrap();
    close(point.matrix()[0][0], 0.01, 1e-18);
    close(point.lower()[0][0], 0.1, 1e-16);
    close(point.coordinates().unwrap()[0], math::ln(0.1_f64), 1e-15);
    assert_eq!(
        plan.free_rho_chart_point().unwrap().matrix(),
        point.matrix()
    );

    let moved = plan
        .with_free_rho_coordinates(&[math::ln(0.3_f64)])
        .unwrap();
    let after = moved.rho_chart_point().unwrap();
    close(after.matrix()[0][0], 0.09, 1e-15);
    close(after.lower()[0][0], 0.3, 1e-15);
    // The occasion block of the same plan is its own tier and does not move.
    assert_eq!(
        moved.pi_chart_point().unwrap().matrix(),
        plan.pi_chart_point().unwrap().matrix()
    );
    assert!(plan.with_free_rho_coordinates(&[]).is_err());
}

#[test]
fn a_group_tiers_sigma_chart_point_moves_by_coordinates_and_an_absent_tier_is_refused() {
    let plan = group_plan();
    let point = plan.sigma_group_chart_point(0).unwrap();
    close(point.matrix()[0][0], 0.09, 1e-18);
    close(point.lower()[0][0], 0.3, 1e-16);

    let moved = plan
        .with_sigma_group_coordinates(0, &[math::ln(0.5_f64)])
        .unwrap();
    let after = moved.sigma_group_chart_point(0).unwrap();
    close(after.matrix()[0][0], 0.25, 1e-15);
    close(after.lower()[0][0], 0.5, 1e-15);
    assert_eq!(
        moved.pi_chart_point().unwrap().matrix(),
        plan.pi_chart_point().unwrap().matrix()
    );

    let error = plan
        .with_sigma_group_coordinates(3, &[0.0])
        .unwrap_err()
        .to_string();
    assert_eq!(error, "validation error: the plan has no group tier 3");
    assert!(plan.with_sigma_group_coordinates(0, &[0.0, 0.0]).is_err());
}

#[test]
fn a_tier_the_plan_does_not_declare_has_no_chart_point() {
    let plan = oral_package().compile().unwrap();
    assert!(plan.pi_chart_point().is_err());
    assert!(plan.free_pi_chart_point().is_err());
    assert!(plan.rho_chart_point().is_err());
    assert!(plan.free_rho_chart_point().is_err());
    assert!(plan.sigma_group_lower(0).is_err());
    // A plan with an occasion block but no period block has Pi and no Rho.
    let with_occasion = group_plan();
    assert!(with_occasion.pi_chart_point().is_ok());
    assert!(with_occasion.rho_chart_point().is_err());
}

#[test]
fn omegas_chart_point_follows_the_declared_structure() {
    let ids = |names: &[&str]| -> Vec<SemanticId> {
        names.iter().map(|n| SemanticId((*n).into())).collect()
    };
    let structured = |blocks: &[&[&str]]| {
        let mut package = oral_package();
        package.scientific_model.random_effects[0].structure =
            Some(CovarianceStructure::BlockDiagonal {
                blocks: blocks.iter().map(|b| ids(b)).collect(),
            });
        package.compile().unwrap()
    };

    // Dense: all six lower coordinates, no pattern.
    let dense = oral_package().compile().unwrap();
    let dense_point = dense.omega_chart_point().unwrap();
    assert!(dense_point.pattern().is_none());
    assert_eq!(dense_point.coordinate_count(), 6);

    // CL-V correlated, KA apart: the whole-Omega chart drops the two cross-group cells.
    let two_blocks = structured(&[&["ETA_CL", "ETA_V"], &["ETA_KA"]]);
    let point = two_blocks.omega_chart_point().unwrap();
    let pattern = point.pattern().expect("a block-diagonal pattern");
    assert_eq!(pattern.entries(), &[(0, 0), (1, 0), (1, 1), (2, 2)]);
    assert_eq!(point.coordinates().unwrap().len(), 4);
    assert_eq!(point.matrix(), &two_blocks.omega);

    // Every effect in one block is dense, and a dense structure leaves the point dense.
    let one_block = structured(&[&["ETA_CL", "ETA_V", "ETA_KA"]]);
    assert!(one_block.omega_chart_point().unwrap().pattern().is_none());
    assert_eq!(one_block.omega_chart_point().unwrap().coordinate_count(), 6);
}

#[test]
fn a_cholesky_pattern_refuses_a_vector_or_matrix_of_another_dimension() {
    let pattern = CholeskyPattern::block_diagonal(3, &[vec![0, 1], vec![2]]).unwrap();
    assert_eq!(pattern.group_of(), &[0, 0, 1]);
    assert_eq!(
        pattern.restrict(&[1.0, 2.0]).unwrap_err().to_string(),
        "validation error: a dense log-Cholesky vector of length 2 was restricted to a pattern of dimension 3"
    );
    let wrong = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    assert_eq!(
        pattern
            .check_structural_zeros(&wrong, "covariance")
            .unwrap_err()
            .to_string(),
        "validation error: a 2-dimensional covariance does not match a 3-dimensional covariance structure"
    );
    // Dense order restricted to the free entries (0,0) (1,0) (1,1) (2,2).
    let dense: Vec<usize> = (0..6).collect();
    assert_eq!(pattern.restrict(&dense).unwrap(), vec![0, 1, 2, 5]);
}

#[test]
fn an_spd_point_checks_its_dimensions_and_reads_back_the_factor_it_was_made_from() {
    // Matrix and factor of different sizes are refused before either is trusted.
    let error =
        SpdPoint::from_matrix_and_lower(vec![vec![4.0, 0.0], vec![0.0, 1.0]], vec![vec![2.0]])
            .unwrap_err()
            .to_string();
    assert_eq!(
        error,
        "validation error: SPD matrix and factor dimensions differ"
    );
    let ragged = SpdPoint::from_matrix_and_lower(
        vec![vec![4.0, 0.0], vec![0.0]],
        vec![vec![2.0, 0.0], vec![0.0, 1.0]],
    );
    assert!(ragged.is_err());

    // Three coordinates are a 2 x 2 factor; two are not.
    assert_eq!(
        SpdPoint::from_coordinates(2, &[0.0, 0.0])
            .unwrap_err()
            .to_string(),
        "validation error: SPD coordinate dimension mismatch"
    );
    // The retraction refuses a tangent of the wrong length and a non-finite step.
    let point = SpdPoint::new(vec![vec![4.0, 0.0], vec![0.0, 1.0]]).unwrap();
    for (tangent, step) in [
        (vec![1.0, 1.0], 1.0),
        (vec![1.0, 1.0, 1.0], f64::NAN),
        (vec![1.0, 1.0, 1.0], f64::INFINITY),
    ] {
        assert_eq!(
            point
                .retract_coordinates(&tangent, step)
                .unwrap_err()
                .to_string(),
            "validation error: invalid SPD tangent step"
        );
    }
    // And moves by addition in coordinates: ln 2 + ln 2 is a factor of 4, a variance of 16.
    let moved = point
        .retract_coordinates(&[1.0, 0.0, 0.0], math::ln(2.0_f64))
        .unwrap();
    close(moved.matrix()[0][0], 16.0, 1e-12);
    close(moved.matrix()[1][1], 1.0, 1e-15);
}

#[test]
fn an_spd_points_matrix_wire_form_round_trips_and_its_pivot_fraction_is_read_from_the_factor() {
    let point = SpdPoint::new(vec![vec![4.0, 2.0], vec![2.0, 5.0]]).unwrap();
    let json = serde_json::to_string(&point).unwrap();
    assert_eq!(json, r#"{"matrix":[[4.0,2.0],[2.0,5.0]]}"#);
    let back: SpdPoint = serde_json::from_str(&json).unwrap();
    assert_eq!(back.matrix(), point.matrix());
    assert_eq!(back.lower(), point.lower());
    // A wire matrix that is not positive definite is refused when read, not carried.
    assert!(serde_json::from_str::<SpdPoint>(r#"{"matrix":[[1.0,2.0],[2.0,1.0]]}"#).is_err());

    // L = [[2, 0], [1, 2]]: pivots 4 and 4 against variances 4 and 5, so the smallest share is
    // min(4 / 4, 4 / 5) = 0.8.
    close(point.min_pivot_fraction(), 0.8, 1e-15);
    assert_eq!(
        point.clone().into_matrix(),
        vec![vec![4.0, 2.0], vec![2.0, 5.0]]
    );
    // A pattern attached to a point is shared, not copied per use.
    let pattern = Arc::new(CholeskyPattern::block_diagonal(2, &[vec![0], vec![1]]).unwrap());
    let diagonal = SpdPoint::new(vec![vec![4.0, 0.0], vec![0.0, 1.0]])
        .unwrap()
        .with_pattern(Arc::clone(&pattern))
        .unwrap();
    assert!(Arc::ptr_eq(diagonal.pattern().unwrap(), &pattern));
}

/// The group fixture with a second group-level effect on `V` (issue #325): a dense 2 x 2 tier.
fn two_effect_group_plan(cross: f64) -> ExecutableModelPlan {
    let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"][2]["effects"] = serde_json::json!(["KAPPA_SITE", "KAPPA_SITE_V"]);
    model["random_effects"][2]["covariance"] = serde_json::json!([[0.09, cross], [cross, 0.05]]);
    model["individual_parameters"][1]["expression"] = serde_json::json!({
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE_V"}}
        ]
    });
    plan_of(&serde_json::to_vec(&document).unwrap())
}

/// Issue #325: a group tier holds a cell as the other tiers do. The tier's free chart point has one
/// coordinate fewer, a move on it writes the cell as the declared number to the bit and leaves the
/// variances the coordinates name, and a held group leaves a tier of one coordinate.
#[test]
fn a_group_tier_holds_a_cell_or_a_group_on_its_chart() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    let id = |name: &str| SemanticId(name.into());
    let plan = two_effect_group_plan(0.012);
    let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
        block: id("IOG"),
        effects: [id("KAPPA_SITE"), id("KAPPA_SITE_V")],
    }]);
    let held = plan
        .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap();
    let point = held.free_group_chart_point(0).unwrap();
    assert_eq!(
        point.coordinates().unwrap().len(),
        2,
        "the cell has no coordinate"
    );
    // Two variances at their own log-Cholesky pivots: the cell's own coordinate is solved.
    let moved = held
        .with_free_group_coordinates(0, &[math::ln(0.3), math::ln(0.2)])
        .unwrap();
    let sigma = &moved.group_chain[0].sigma_group;
    assert_eq!(sigma[1][0], 0.012, "the held cell is the declared number");
    assert_eq!(sigma[0][1], 0.012);
    close(sigma[0][0], 0.09, 1e-15);
    // The factor the plan carries reproduces the cell, and the second pivot is the coordinate's.
    let lower = moved.sigma_group_lower(0).unwrap();
    close(lower[1][0] * lower[0][0], 0.012, 1e-15);
    close(lower[1][1], 0.2, 1e-15);

    // A held group leaves the other effect alone on the chart.
    let plan = two_effect_group_plan(0.0);
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: id("IOG"),
        effects: vec![id("KAPPA_SITE_V")],
    }]);
    let held = plan
        .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap();
    let point = held.free_group_chart_point(0).unwrap();
    assert_eq!(
        point.coordinates().unwrap(),
        vec![math::ln(0.09_f64.sqrt())]
    );
    let moved = held
        .with_free_group_coordinates(0, &[math::ln(0.4)])
        .unwrap();
    close(moved.group_chain[0].sigma_group[0][0], 0.16, 1e-15);
    assert_eq!(moved.group_chain[0].sigma_group[1][1], 0.05);
    assert_eq!(moved.group_chain[0].sigma_group[1][0], 0.0);
}
