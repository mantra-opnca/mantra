//! The chart round-trips every block through the model plan.
use mantra_types::math;

use super::support::*;
use crate::*;
use mantra_model::load_model_package;
use mantra_types::SemanticId;

/// Issue #138's single highest-risk implementation detail: `JointCoordinates::to_vec()` is
/// `[fixed; omega; residual]` order, but the IFT closure's `theta` (and hence
/// `eta_theta_sensitivity`'s columns) is `[fixed_log; residual_log; omega_log_cholesky]`
/// order. `to_theta_order_vec` must actually reorder, not just relabel — this test would catch
/// a copy-paste of `to_vec`'s body that silently kept the wrong order.
#[test]
fn to_theta_order_vec_reorders_omega_and_residual_relative_to_to_vec() {
    let blocks = |pi: Vec<f64>, rho: Vec<f64>, weights: Vec<f64>| {
        JointCoordinates::from_blocks(vec![
            (ParameterBlockKind::Fixed, vec![1.0, 2.0]),
            (ParameterBlockKind::Omega, vec![30.0, 31.0, 32.0]),
            (ParameterBlockKind::Pi, pi),
            (ParameterBlockKind::Rho, rho),
            (ParameterBlockKind::Residual, vec![4.0]),
            (ParameterBlockKind::MixtureWeights, weights),
        ])
        .unwrap()
    };
    let coordinates = blocks(Vec::new(), Vec::new(), Vec::new());
    assert_eq!(
        coordinates.to_vec(),
        vec![1.0, 2.0, 30.0, 31.0, 32.0, 4.0],
        "to_vec must stay [fixed; omega; residual] (JointCoordinates::with_vec's own contract)"
    );
    assert_eq!(
        coordinates.to_theta_order_vec(),
        vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0],
        "to_theta_order_vec must be [fixed; residual; omega], matching \
         mantra-information's theta_parameter_names/eta_theta_sensitivity column order"
    );
    // With an occasion block (issue #52 Stage 4) `pi` follows `omega` in both orders, so the
    // information crate's `[fixed; residual; omega; pi]` theta is one contiguous reorder.
    let with_pi = blocks(vec![50.0], Vec::new(), Vec::new());
    assert_eq!(
        with_pi.to_vec(),
        vec![1.0, 2.0, 30.0, 31.0, 32.0, 50.0, 4.0]
    );
    assert_eq!(
        with_pi.to_theta_order_vec(),
        vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 50.0]
    );
    let round_trip = with_pi.with_vec(&with_pi.to_vec());
    assert_eq!(round_trip.pi(), vec![50.0]);
    assert_eq!(round_trip.residual(), vec![4.0]);
    assert!((joint_dot(&with_pi, &with_pi) - joint_norm(&with_pi).powi(2)).abs() < 1e-9);

    // Issue #81 Stage 2a phase 4: with a period block, `rho` follows `pi` in both orders too.
    let with_pi_and_rho = blocks(vec![50.0], vec![70.0], Vec::new());
    assert_eq!(
        with_pi_and_rho.to_vec(),
        vec![1.0, 2.0, 30.0, 31.0, 32.0, 50.0, 70.0, 4.0]
    );
    assert_eq!(
        with_pi_and_rho.to_theta_order_vec(),
        vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 50.0, 70.0]
    );
    let round_trip = with_pi_and_rho.with_vec(&with_pi_and_rho.to_vec());
    assert_eq!(round_trip.pi(), vec![50.0]);
    assert_eq!(round_trip.rho(), vec![70.0]);
    assert_eq!(round_trip.residual(), vec![4.0]);
    assert!(
        (joint_dot(&with_pi_and_rho, &with_pi_and_rho) - joint_norm(&with_pi_and_rho).powi(2))
            .abs()
            < 1e-9
    );

    // Issue #175: `weights` is always appended last, in both orders, with no interleaving.
    let with_weights = blocks(Vec::new(), Vec::new(), vec![60.0]);
    assert_eq!(
        with_weights.to_vec(),
        vec![1.0, 2.0, 30.0, 31.0, 32.0, 4.0, 60.0]
    );
    assert_eq!(
        with_weights.to_theta_order_vec(),
        vec![1.0, 2.0, 4.0, 30.0, 31.0, 32.0, 60.0]
    );
    let weights_round_trip = with_weights.with_vec(&with_weights.to_vec());
    assert_eq!(weights_round_trip.weights(), vec![60.0]);
    assert_eq!(weights_round_trip.pi(), Vec::<f64>::new());
}

/// `read_coordinates`/`apply_coordinates` round-trip the occasion-level covariance through its
/// log-Cholesky chart, and leave an eta-only plan's coordinates exactly as before.
#[test]
fn coordinates_round_trip_the_pi_block_and_stay_empty_without_one() {
    let eta_only = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let plain = read_coordinates(&eta_only).unwrap();
    assert!(plain.pi().is_empty());
    assert_eq!(
        plain.to_vec().len(),
        plain.fixed().len() + plain.omega().len() + plain.residual().len()
    );

    let iov = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let block = iov.occasion_block.as_ref().unwrap();
    let r = block.kappa_ids.len();
    let coordinates = read_coordinates(&iov).unwrap();
    assert_eq!(coordinates.pi().len(), r * (r + 1) / 2);
    let applied = apply_coordinates(&iov, &coordinates).unwrap();
    let applied_pi = &applied.occasion_block.as_ref().unwrap().pi;
    for (row, expected) in applied_pi.iter().zip(&block.pi) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
    // Moving the Pi coordinates moves Pi and nothing else.
    let mut moved = coordinates.clone();
    moved.block_mut(ParameterBlockKind::Pi)[0] += 0.3;
    let applied = apply_coordinates(&iov, &moved).unwrap();
    let moved_pi = &applied.occasion_block.as_ref().unwrap().pi;
    assert!((moved_pi[0][0] - block.pi[0][0] * math::exp(0.6_f64)).abs() < 1e-9);
    for (row, expected) in applied.omega.iter().zip(&iov.omega) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "Omega must be untouched: {a} vs {b}");
        }
    }
    assert_eq!(
        applied.residual_log_coordinates(),
        iov.residual_log_coordinates()
    );
}

/// `read_coordinates`/`apply_coordinates` round-trip the period-level covariance through its
/// own log-Cholesky chart the same way the Pi test above does one tier up (issue #81 Stage 2a
/// phase 4), and leave a period-less plan's coordinates exactly as before.
#[test]
fn coordinates_round_trip_the_rho_block_and_stay_empty_without_one() {
    let iov = load_model_package(include_bytes!(
        "../../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let plain = read_coordinates(&iov).unwrap();
    assert!(plain.rho().is_empty());

    let mut value = serde_json::to_value(&iov.model).unwrap();
    value["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "IOP",
            "effects": ["KAPPA_PERIOD"],
            "covariance": [[0.05]],
            "level": {"period": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }}
        }));
    let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
    let period_plan = period_model.compile().unwrap();
    let period_block = period_plan.period_block.as_ref().unwrap();
    let u = period_block.kappa_ids.len();
    let coordinates = read_coordinates(&period_plan).unwrap();
    assert_eq!(coordinates.rho().len(), u * (u + 1) / 2);
    let applied = apply_coordinates(&period_plan, &coordinates).unwrap();
    let applied_rho = &applied.period_block.as_ref().unwrap().rho;
    for (row, expected) in applied_rho.iter().zip(&period_block.rho) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }
    // Moving the Rho coordinates moves Rho and nothing else.
    let mut moved = coordinates.clone();
    moved.block_mut(ParameterBlockKind::Rho)[0] += 0.3;
    let applied = apply_coordinates(&period_plan, &moved).unwrap();
    let moved_rho = &applied.period_block.as_ref().unwrap().rho;
    assert!((moved_rho[0][0] - period_block.rho[0][0] * math::exp(0.6_f64)).abs() < 1e-9);
    let applied_pi = &applied.occasion_block.as_ref().unwrap().pi;
    let original_pi = &period_plan.occasion_block.as_ref().unwrap().pi;
    for (row, expected) in applied_pi.iter().zip(original_pi) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "Pi must be untouched: {a} vs {b}");
        }
    }
    for (row, expected) in applied.omega.iter().zip(&period_plan.omega) {
        for (a, b) in row.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12, "Omega must be untouched: {a} vs {b}");
        }
    }
}

#[test]
fn residual_and_omega_coordinate_round_trip_through_the_model_plan() {
    let model = iv_model(TRUTH_CL, TRUTH_V, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let coordinates = read_coordinates(&model).unwrap();
    let rebuilt = apply_coordinates(&model, &coordinates).unwrap();
    for (rebuilt_parameter, original_parameter) in
        rebuilt.model.parameters.iter().zip(&model.model.parameters)
    {
        assert_eq!(rebuilt_parameter.id, original_parameter.id);
        assert!((rebuilt_parameter.value - original_parameter.value).abs() < 1e-9);
    }
    for (rebuilt_row, original_row) in rebuilt.omega.iter().zip(&model.omega) {
        for (rebuilt_value, original_value) in rebuilt_row.iter().zip(original_row) {
            assert!((rebuilt_value - original_value).abs() < 1e-9);
        }
    }

    assert_eq!(
        model.residual_parameter_ids(),
        vec![SemanticId("SIGMA_ADD".into())]
    );
    assert!(model.with_omega(&[vec![1.0, 0.0], vec![0.0]]).is_err());
    assert!(model.with_residual_log_coordinates(&[0.0, 0.0]).is_err());
}
