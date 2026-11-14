//! The quasi-Newton state's first step (issue #331): the gradient scaled to at most unit length
//! until a curvature pair is taken, and the dense state's identity scaled by the first pair
//! (Nocedal and Wright, eq. 6.20), checked against `mantra-reference`'s dense BFGS unroll.

use crate::bfgs::QuasiNewton;
use mantra_reference::optimizers::reference_dense_bfgs_unroll;

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn assert_close(actual: &[f64], expected: &[f64], what: &str) {
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-14 * (1.0 + e.abs()),
            "{what}: entry {i} was {a}, expected {e}"
        );
    }
}

/// The group model-event study's start had a chart gradient of norm 376; an unscaled first step
/// moved the full gradient length.
#[test]
fn a_fresh_state_steps_along_the_gradient_scaled_to_unit_length() {
    let g = vec![300.0, -200.0, 96.0];
    let length = norm(&g);
    assert!(length > 300.0);
    for state in [QuasiNewton::new(3, None), QuasiNewton::new(3, Some(10))] {
        let (p, g_dot_p) = state.direction(&g);
        assert!(
            (norm(&p) - 1.0).abs() < 1e-15,
            "first step length {}",
            norm(&p)
        );
        let expected: Vec<f64> = g.iter().map(|v| -v / length).collect();
        assert_close(&p, &expected, "first direction");
        assert!((g_dot_p + length).abs() < 1e-12 * length);
    }
    // A gradient already shorter than one chart unit is not lengthened.
    let small = vec![0.3, -0.4, 0.0];
    for state in [QuasiNewton::new(3, None), QuasiNewton::new(3, Some(10))] {
        let (p, _) = state.direction(&small);
        assert_close(&p, &[-0.3, 0.4, 0.0], "short first direction");
    }
}

#[test]
fn the_dense_state_scales_its_identity_by_the_first_pair() {
    let s1 = vec![0.5, -0.2, 0.1];
    let y1 = vec![0.8, -0.1, 0.3];
    let s_dot_y: f64 = s1.iter().zip(&y1).map(|(a, b)| a * b).sum();
    let gamma = s_dot_y / y1.iter().map(|v| v * v).sum::<f64>();
    let mut state = QuasiNewton::new(3, None);
    // The pair's curvature is well inside Powell's damping threshold, so the update is plain BFGS.
    state.update(s1.clone(), y1.clone());
    let g = vec![1.5, -2.0, 0.7];
    let (p, _) = state.direction(&g);
    let expected_h =
        reference_dense_bfgs_unroll(std::slice::from_ref(&s1), std::slice::from_ref(&y1), gamma);
    let expected: Vec<f64> = expected_h
        .iter()
        .map(|row| -row.iter().zip(&g).map(|(h, v)| h * v).sum::<f64>())
        .collect();
    assert_close(&p, &expected, "dense direction after the first pair");
    // The update from the unscaled identity is a different direction.
    let unscaled_h = reference_dense_bfgs_unroll(&[s1], &[y1], 1.0);
    let unscaled: Vec<f64> = unscaled_h
        .iter()
        .map(|row| -row.iter().zip(&g).map(|(h, v)| h * v).sum::<f64>())
        .collect();
    let difference: f64 = p.iter().zip(&unscaled).map(|(a, b)| (a - b).abs()).sum();
    assert!(
        difference > 1e-2,
        "the identity was not rescaled ({difference})"
    );
}

#[test]
fn a_first_pair_without_positive_curvature_is_not_taken() {
    let mut state = QuasiNewton::new(3, None);
    state.update(vec![0.5, -0.2, 0.1], vec![-0.8, 0.1, -0.3]);
    let g = vec![30.0, -40.0, 0.0];
    let (p, _) = state.direction(&g);
    assert_close(
        &p,
        &[-0.6, 0.8, 0.0],
        "direction after a refused first pair",
    );
}

#[test]
fn the_limited_state_after_its_first_pair_is_the_scaled_unroll() {
    let s1 = vec![0.5, -0.2, 0.1];
    let y1 = vec![0.8, -0.1, 0.3];
    let s_dot_y: f64 = s1.iter().zip(&y1).map(|(a, b)| a * b).sum();
    let gamma = s_dot_y / y1.iter().map(|v| v * v).sum::<f64>();
    let mut state = QuasiNewton::new(3, Some(10));
    state.update(s1.clone(), y1.clone());
    let g = vec![1.5, -2.0, 0.7];
    let (p, _) = state.direction(&g);
    let expected_h = reference_dense_bfgs_unroll(&[s1], &[y1], gamma);
    let expected: Vec<f64> = expected_h
        .iter()
        .map(|row| -row.iter().zip(&g).map(|(h, v)| h * v).sum::<f64>())
        .collect();
    assert_close(&p, &expected, "limited direction after the first pair");
}
