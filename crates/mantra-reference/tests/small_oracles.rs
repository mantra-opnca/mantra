//! Small oracles and refusal arms of the reference crate (issue #324), each held to a value
//! computed by hand here or to the refusal it must give.

use std::collections::BTreeMap;

use mantra_model::{CensoringLimits, Expression, ResidualError};
use mantra_reference::em::reference_gauss_hermite_posterior_moments;
use mantra_reference::generic_ode_transit::{
    integrate_transit_forced_ode, transit_forcing_reference,
};
use mantra_reference::likelihood::{reference_evaluate_expression, reference_record_nll};
use mantra_reference::optimizers::quadratic_objective;
use mantra_types::math;
use serde_json::{json, Value};

fn eval(node: Value) -> Result<f64, String> {
    let parsed: Expression = serde_json::from_value(node).unwrap_or_else(|e| panic!("{e}"));
    reference_evaluate_expression(&parsed, 0.0, None, CensoringLimits::NONE, &BTreeMap::new())
}

fn constants(values: &[f64]) -> Vec<Value> {
    values
        .iter()
        .map(|v| json!({"op": "constant", "value": v}))
        .collect()
}

fn linear_algebra(function: &str, matrix: &[f64], n: usize, extra: Value) -> Value {
    let mut node = json!({"op": "linear_algebra", "function": function, "n": n,
                          "matrix": constants(matrix)});
    for (key, value) in extra.as_object().unwrap_or_else(|| panic!("object")) {
        node[key] = value.clone();
    }
    node
}

#[test]
fn a_singular_matrix_is_refused_by_det_solve_and_inverse_entry() {
    // Rank one: the second row is twice the first.
    let singular = [1.0, 2.0, 2.0, 4.0];
    let cases = [
        ("det", json!({}), "det of a numerically singular matrix"),
        (
            "solve",
            json!({"vector": constants(&[1.0, 1.0]), "index": 0}),
            "solve of a numerically singular matrix",
        ),
        (
            "inverse_entry",
            json!({"row": 0, "col": 1}),
            "inverse of a numerically singular matrix",
        ),
    ];
    for (function, extra, expected) in cases {
        let e = eval(linear_algebra(function, &singular, 2, extra.clone())).expect_err(function);
        assert_eq!(e, expected);
        // The same request on a regular matrix, [[2, 1], [1, 3]]: det 5, A^-1 = [[3, -1], [-1, 2]] / 5,
        // and A^-1 (1, 1) = (2/5, 1/5).
        let value = eval(linear_algebra(function, &[2.0, 1.0, 1.0, 3.0], 2, extra))
            .unwrap_or_else(|e| panic!("{function}: {e}"));
        let expected_value = match function {
            "det" => 5.0,
            "solve" => 0.4,
            _ => -0.2,
        };
        assert!(
            (value - expected_value).abs() < 1e-14,
            "{function}: {value}"
        );
    }
}

#[test]
fn the_inverse_of_a_one_by_one_matrix_is_its_reciprocal() {
    let value = eval(linear_algebra(
        "inverse_entry",
        &[4.0],
        1,
        json!({"row": 0, "col": 0}),
    ))
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(value, 0.25);
}

#[test]
fn a_smoothed_select_blends_its_branches_over_the_ramp() {
    // weight = clamp((lhs - rhs) / width + 1/2, 0, 1), value = otherwise + (then - otherwise) weight.
    let node = |lhs: f64| {
        json!({"op": "select", "cmp": "gt",
               "lhs": {"op": "constant", "value": lhs}, "rhs": {"op": "constant", "value": 1.0},
               "then": {"op": "constant", "value": 10.0},
               "otherwise": {"op": "constant", "value": 2.0},
               "smoothing": {"width": 2.0, "unit": {"symbol": "h"}}})
    };
    let at = |lhs: f64| eval(node(lhs)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(at(1.0), 6.0); // weight 1/2
    assert_eq!(at(1.5), 8.0); // weight 3/4
    assert_eq!(at(-5.0), 2.0); // clamped to otherwise
    assert_eq!(at(9.0), 10.0); // clamped to then
}

#[test]
fn a_zero_residual_variance_has_no_density() {
    let proportional = ResidualError::Proportional { sigma_prop: 0.2 };
    let e = reference_record_nll(&proportional, 0.0, Some(1.0), CensoringLimits::NONE)
        .expect_err("zero prediction under a proportional error");
    assert!(e.contains("zero residual variance at prediction 0"), "{e}");
    // At prediction 5 the variance is (0.2 * 5)^2 = 1.
    let nll = reference_record_nll(&proportional, 5.0, Some(6.0), CensoringLimits::NONE)
        .unwrap_or_else(|e| panic!("{e}"));
    let expected = 0.5 * (math::ln(2.0 * std::f64::consts::PI) + 1.0);
    assert!((nll - expected).abs() < 1e-14, "{nll} vs {expected}");
}

#[test]
fn the_quadratic_objective_is_half_x_a_x_minus_b_x() {
    let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
    let b = [1.0, -1.0];
    // x = (1, 2): x'Ax = 2 + 2*2 + 12 = 18, so 9 - (1 - 2) = 10.
    assert_eq!(quadratic_objective(&a, &b, &[1.0, 2.0]), 10.0);
    assert_eq!(quadratic_objective(&a, &b, &[0.0, 0.0]), 0.0);
}

#[test]
fn the_transit_forcing_sums_the_doses_already_given() {
    // N = 1 is an exponential input: R(dt) = F D ktr exp(-ktr dt).
    let (ktr, f) = (0.5, 0.8);
    let doses = [(0.0, 100.0), (4.0, 50.0), (10.0, 70.0)];
    let at = |t: f64| transit_forcing_reference(&doses, ktr, 1.0, f, t);
    let one = |amount: f64, dt: f64| f * amount * ktr * math::exp(-ktr * dt);
    // Gamma(1) = 1 by the oracle's own Lanczos series, good to rounding.
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
    assert!(
        near(at(2.0), one(100.0, 2.0)),
        "{} vs {}",
        at(2.0),
        one(100.0, 2.0)
    );
    let expected = one(100.0, 6.0) + one(50.0, 2.0);
    assert!(near(at(6.0), expected), "{} vs {expected}", at(6.0));
    // Before the first dose and at a dose's own instant (elapsed zero) a dose contributes nothing.
    assert_eq!(transit_forcing_reference(&doses, ktr, 1.0, f, -1.0), 0.0);
    assert!(near(at(4.0), one(100.0, 4.0)));
}

#[test]
fn integrating_over_no_time_returns_the_start() {
    let y = integrate_transit_forced_ode(|_, y| vec![-y[0]], 3.0, &[2.0], 3.0, 10);
    assert_eq!(y, vec![2.0]);
    // Over a unit of time, RK4 on y' = -y gives e^-1 to its order.
    let y = integrate_transit_forced_ode(|_, y| vec![-y[0]], 0.0, &[1.0], 1.0, 100);
    assert!((y[0] - math::exp(-1.0)).abs() < 1e-9);
}

#[test]
fn gauss_hermite_moments_of_a_gaussian_are_its_mean_and_covariance() {
    // A correlated bivariate Gaussian, the rule centred at its mean and scaled by its factor:
    // every weight is the rule's own, so the moments are exact at any node count above one.
    let mean = [1.0, -2.0];
    let covariance: [[f64; 2]; 2] = [[4.0, 1.2], [1.2, 1.0]];
    let l11 = covariance[0][0].sqrt();
    let l21 = covariance[1][0] / l11;
    let l22 = (covariance[1][1] - l21 * l21).sqrt();
    let scale = vec![vec![l11, 0.0], vec![l21, l22]];
    let det = covariance[0][0] * covariance[1][1] - covariance[0][1] * covariance[1][0];
    let precision = [
        [covariance[1][1] / det, -covariance[0][1] / det],
        [-covariance[1][0] / det, covariance[0][0] / det],
    ];
    let nll = |x: &[f64]| {
        let d = [x[0] - mean[0], x[1] - mean[1]];
        0.5 * (0..2)
            .map(|i| (0..2).map(|j| d[i] * precision[i][j] * d[j]).sum::<f64>())
            .sum::<f64>()
    };
    let (m, c) = reference_gauss_hermite_posterior_moments(&nll, &mean, &scale, 5);
    for i in 0..2 {
        assert!((m[i] - mean[i]).abs() < 1e-12, "mean {i}: {}", m[i]);
        for j in 0..2 {
            assert!(
                (c[i][j] - covariance[i][j]).abs() < 1e-12,
                "cov {i}{j}: {}",
                c[i][j]
            );
        }
    }
}

#[test]
fn gauss_hermite_moments_recover_an_off_centre_gaussian() {
    // N(0.5, 1) integrated by a rule centred at 0 with unit scale: the integrand's ratio to the
    // rule's weight is exp(2 u d - d^2), smooth, so 20 nodes give the moments to rounding.
    let nll = |x: &[f64]| 0.5 * (x[0] - 0.5).powi(2);
    let (m, c) = reference_gauss_hermite_posterior_moments(&nll, &[0.0], &[vec![1.0]], 20);
    assert!((m[0] - 0.5).abs() < 1e-10, "{}", m[0]);
    assert!((c[0][0] - 1.0).abs() < 1e-9, "{}", c[0][0]);
}

/// A closed-form CDF or survival that rounds to zero has no logarithm: the reference says so
/// rather than returning `-inf` (an exponential at its support's edge and far in its tail).
#[test]
fn a_tail_mass_that_rounds_to_zero_is_reported_not_logged() {
    use mantra_model::DistributionFamily;
    use mantra_reference::distributions::{reference_log_cdf, reference_log_sf};
    let cdf = reference_log_cdf(DistributionFamily::Exponential, 0.0, &[1.0]).unwrap();
    assert!(cdf.unwrap_err().contains("not representable"));
    let sf = reference_log_sf(DistributionFamily::Exponential, 1.0e4, &[1.0]).unwrap();
    assert!(sf.unwrap_err().contains("not representable"));
    let inside = reference_log_sf(DistributionFamily::Exponential, 2.0, &[0.5]).unwrap();
    assert!((inside.unwrap() + 1.0).abs() <= 1e-15);
}
