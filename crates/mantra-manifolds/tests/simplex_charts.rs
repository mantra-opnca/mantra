//! The two simplex charts (ordered sampling times, probability vectors): what each constructor
//! refuses and says, the closed-form coordinates and retractions, the boundary margins, and the
//! probability simplex's second derivatives against central differences of its Jacobian.

use mantra_manifolds::{OrderedSimplexPoint, ProbabilitySimplexPoint};
use mantra_types::math;

fn message<T: std::fmt::Debug>(result: mantra_types::Result<T>) -> String {
    result.expect_err("expected a refusal").to_string()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b}");
}

// ---- ordered simplex ------------------------------------------------------------------------

#[test]
fn an_ordered_simplex_point_must_be_finite_ascending_and_inside_the_horizon() {
    let cases: Vec<(Vec<f64>, f64, &str)> = vec![
        (
            vec![1.0],
            0.0,
            "max_time must be finite and strictly positive, got 0",
        ),
        (
            vec![1.0],
            -2.0,
            "max_time must be finite and strictly positive, got -2",
        ),
        (
            vec![1.0],
            f64::NAN,
            "max_time must be finite and strictly positive",
        ),
        (
            vec![1.0],
            f64::INFINITY,
            "max_time must be finite and strictly positive",
        ),
        (
            vec![],
            5.0,
            "ordered simplex must have at least one time point",
        ),
        (vec![1.0, f64::NAN], 5.0, "time at index 1 is not finite"),
        (vec![2.0, 1.0], 5.0, "times[1]=1 <= previous=2"),
        (vec![2.0, 2.0], 5.0, "times[1]=2 <= previous=2"),
        (vec![0.0, 1.0], 5.0, "times[0]=0 <= previous=0"),
        (
            vec![1.0, 5.0],
            5.0,
            "last time 5 must be strictly less than max_time 5",
        ),
        (
            vec![1.0, 6.0],
            5.0,
            "last time 6 must be strictly less than max_time 5",
        ),
    ];
    for (times, max_time, expected) in cases {
        let error = message(OrderedSimplexPoint::new(times.clone(), max_time));
        assert!(
            error.starts_with("validation error: ") && error.contains(expected),
            "{times:?} / {max_time}: {error}"
        );
    }
}

#[test]
fn ordered_increments_proportions_and_alr_coordinates_follow_the_closed_forms() {
    let point = OrderedSimplexPoint::new(vec![1.0, 3.0], 6.0).unwrap();
    assert_eq!(point.dimension(), 2);
    assert_eq!(point.increments(), vec![1.0, 2.0, 3.0]);
    let proportions = point.proportions();
    for (got, want) in proportions.iter().zip([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]) {
        close(*got, want, 1e-16);
    }
    // xi_k = ln(delta_k / delta_{K+1}).
    let coordinates = point.coordinates().unwrap();
    close(coordinates[0], math::ln(1.0_f64 / 3.0), 1e-15);
    close(coordinates[1], math::ln(2.0_f64 / 3.0), 1e-15);
    // The chart's inverse reproduces the times.
    let back = OrderedSimplexPoint::from_coordinates(2, 6.0, &coordinates).unwrap();
    close(back.times[0], 1.0, 1e-12);
    close(back.times[1], 3.0, 1e-12);
    assert_eq!(back.max_time, 6.0);
}

#[test]
fn a_hand_built_ordered_point_with_a_non_positive_increment_is_refused_by_name() {
    // The fields are public, so a point can be built past `new`'s checks; the chart must still
    // refuse to take a log of a non-positive increment.
    let no_reference = OrderedSimplexPoint {
        times: vec![1.0, 2.0],
        max_time: 2.0,
    };
    assert_eq!(
        message(no_reference.coordinates()),
        "validation error: reference increment must be positive"
    );
    let descending = OrderedSimplexPoint {
        times: vec![2.0, 1.0],
        max_time: 3.0,
    };
    assert_eq!(
        message(descending.coordinates()),
        "validation error: all increments must be positive"
    );
}

#[test]
fn ordered_from_coordinates_refuses_a_bad_request_by_name() {
    assert_eq!(
        message(OrderedSimplexPoint::from_coordinates(2, 6.0, &[0.0])),
        "validation error: ordered simplex coordinate dimension mismatch: expected 2, got 1"
    );
    assert_eq!(
        message(OrderedSimplexPoint::from_coordinates(0, 6.0, &[])),
        "validation error: ordered simplex count must be at least 1"
    );
    for max_time in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            message(OrderedSimplexPoint::from_coordinates(1, max_time, &[0.0])),
            "validation error: ordered simplex max_time must be positive and finite",
            "{max_time}"
        );
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            message(OrderedSimplexPoint::from_coordinates(2, 6.0, &[0.0, bad])),
            "validation error: coordinate values must be finite"
        );
    }
}

#[test]
fn ordered_retraction_is_addition_in_coordinates_and_refuses_a_bad_request() {
    let point = OrderedSimplexPoint::new(vec![1.0, 3.0], 6.0).unwrap();
    // Adding minus the coordinates lands on xi = 0, the uniform spacing 2, 4 of six.
    let tangent: Vec<f64> = point.coordinates().unwrap().iter().map(|c| -c).collect();
    let uniform = point.retract(&tangent, 1.0).unwrap();
    close(uniform.times[0], 2.0, 1e-12);
    close(uniform.times[1], 4.0, 1e-12);
    // A zero step is the identity (to the round trip of the chart).
    let same = point.retract(&[1.0, 1.0], 0.0).unwrap();
    close(same.times[0], 1.0, 1e-12);
    close(same.times[1], 3.0, 1e-12);
    assert_eq!(
        message(point.retract(&[1.0], 1.0)),
        "validation error: tangent length 1 != coordinate dimension 2"
    );
    assert_eq!(
        message(point.retract(&[1.0, 1.0], f64::INFINITY)),
        "validation error: step must be finite"
    );
}

#[test]
fn ordered_boundary_margin_is_one_at_uniform_spacing_and_falls_with_the_smallest_gap() {
    let uniform = OrderedSimplexPoint::new(vec![2.0, 4.0], 6.0).unwrap();
    assert_eq!(uniform.boundary_margin(), 1.0);
    assert_eq!(uniform.min_increment(), 2.0);
    // Increments 1, 2, 3: (K + 1) * min / T_max = 3 * 1 / 6.
    let uneven = OrderedSimplexPoint::new(vec![1.0, 3.0], 6.0).unwrap();
    close(uneven.boundary_margin(), 0.5, 1e-15);
    assert_eq!(uneven.min_increment(), 1.0);
    // Coalescing times: the margin is the gap, not the position.
    let coalesced = OrderedSimplexPoint::new(vec![3.0, 3.0 + 1e-6], 6.0).unwrap();
    close(coalesced.boundary_margin(), 3.0 * 1e-6 / 6.0, 1e-12);
}

// ---- probability simplex ----------------------------------------------------------------------

#[test]
fn a_probability_point_must_be_positive_finite_and_sum_to_one() {
    let cases: Vec<(Vec<f64>, &str)> = vec![
        (vec![1.0], "requires at least 2 components, got 1"),
        (vec![], "requires at least 2 components, got 0"),
        (
            vec![0.0, 1.0],
            "probability at index 0 must be finite and strictly positive, got 0",
        ),
        (
            vec![0.5, -0.5],
            "probability at index 1 must be finite and strictly positive, got -0.5",
        ),
        (
            vec![0.5, f64::NAN],
            "probability at index 1 must be finite and strictly positive",
        ),
        (
            vec![0.5, f64::INFINITY],
            "probability at index 1 must be finite and strictly positive",
        ),
        (
            vec![0.5, 0.5001],
            "probabilities must sum to 1.0, got sum 1.0001",
        ),
    ];
    for (probabilities, expected) in cases {
        let error = message(ProbabilitySimplexPoint::new(probabilities.clone()));
        assert!(
            error.starts_with("validation error: ") && error.contains(expected),
            "{probabilities:?}: {error}"
        );
    }
}

#[test]
fn a_rounding_sized_discrepancy_in_the_sum_is_normalised_away() {
    let point = ProbabilitySimplexPoint::new(vec![0.2, 0.3, 0.5 + 5e-7]).unwrap();
    let sum: f64 = point.probabilities.iter().sum();
    close(sum, 1.0, 1e-15);
    let raw_sum = 1.0 + 5e-7;
    close(point.probabilities[0], 0.2 / raw_sum, 1e-15);
    assert_eq!(point.count(), 3);
    assert_eq!(point.coordinate_dimension(), 2);
}

#[test]
fn probability_coordinates_are_log_ratios_to_the_last_component_and_invert() {
    let point = ProbabilitySimplexPoint::new(vec![0.2, 0.3, 0.5]).unwrap();
    let coordinates = point.coordinates().unwrap();
    close(coordinates[0], math::ln(0.2_f64 / 0.5), 1e-15);
    close(coordinates[1], math::ln(0.3_f64 / 0.5), 1e-15);
    let back = ProbabilitySimplexPoint::from_coordinates(3, &coordinates).unwrap();
    for (got, want) in back.probabilities.iter().zip([0.2, 0.3, 0.5]) {
        close(*got, want, 1e-14);
    }
    // A hand-built point with a vanishing reference component is refused by name.
    let no_reference = ProbabilitySimplexPoint {
        probabilities: vec![1.0, 0.0],
    };
    assert_eq!(
        message(no_reference.coordinates()),
        "validation error: reference probability must be positive"
    );
}

#[test]
fn probability_from_coordinates_refuses_a_bad_request_by_name() {
    assert_eq!(
        message(ProbabilitySimplexPoint::from_coordinates(1, &[])),
        "validation error: probability simplex count must be at least 2, got 1"
    );
    assert_eq!(
        message(ProbabilitySimplexPoint::from_coordinates(3, &[0.0])),
        "validation error: coordinate dimension mismatch: expected 2, got 1"
    );
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            message(ProbabilitySimplexPoint::from_coordinates(3, &[0.0, bad])),
            "validation error: coordinate values must be finite"
        );
    }
}

#[test]
fn probability_retraction_adds_in_coordinates_and_survives_an_enormous_step() {
    let point = ProbabilitySimplexPoint::new(vec![0.2, 0.3, 0.5]).unwrap();
    let tangent: Vec<f64> = point.coordinates().unwrap().iter().map(|c| -c).collect();
    let uniform = point.retract(&tangent, 1.0).unwrap();
    for p in &uniform.probabilities {
        close(*p, 1.0 / 3.0, 1e-14);
    }
    // A huge step saturates against the clamp: every component stays strictly positive.
    let extreme = point.retract(&[1.0, -1.0], 1e4).unwrap();
    assert!(extreme.probabilities.iter().all(|p| *p > 0.0));
    close(extreme.probabilities.iter().sum::<f64>(), 1.0, 1e-12);
    assert!(extreme.probabilities[0] > 1.0 - 1e-12);
    assert_eq!(
        message(point.retract(&[1.0], 1.0)),
        "validation error: tangent length 1 != coordinate dimension 2"
    );
    assert_eq!(
        message(point.retract(&[1.0, 1.0], f64::NAN)),
        "validation error: step must be finite"
    );
}

#[test]
fn probability_boundary_margin_is_k_times_the_smallest_probability() {
    let uniform = ProbabilitySimplexPoint::new(vec![0.25; 4]).unwrap();
    assert_eq!(uniform.boundary_margin(), 1.0);
    assert_eq!(uniform.min_probability(), 0.25);
    let skewed = ProbabilitySimplexPoint::new(vec![0.1, 0.3, 0.6]).unwrap();
    assert_eq!(skewed.min_probability(), 0.1);
    close(skewed.boundary_margin(), 0.3, 1e-15);
}

#[test]
fn probability_second_derivatives_match_central_differences_of_the_jacobian() {
    let point = ProbabilitySimplexPoint::new(vec![0.2, 0.3, 0.5]).unwrap();
    let coordinates = point.coordinates().unwrap();
    let hessians = point.second_coordinate_derivatives().unwrap();
    assert_eq!(hessians.len(), 3);
    let h = 1e-5;
    for l in 0..2 {
        let mut plus = coordinates.clone();
        let mut minus = coordinates.clone();
        plus[l] += h;
        minus[l] -= h;
        let jac_plus = ProbabilitySimplexPoint::from_coordinates(3, &plus)
            .unwrap()
            .coordinate_jacobian()
            .unwrap();
        let jac_minus = ProbabilitySimplexPoint::from_coordinates(3, &minus)
            .unwrap()
            .coordinate_jacobian()
            .unwrap();
        for i in 0..3 {
            for j in 0..2 {
                let numeric = (jac_plus[i][j] - jac_minus[i][j]) / (2.0 * h);
                close(hessians[i][j][l], numeric, 1e-8);
            }
        }
    }
    for hessian in &hessians {
        assert_eq!(hessian.len(), 2);
        assert_eq!(hessian[0][1], hessian[1][0]);
    }
    // The components sum to one on the whole simplex, so their second derivatives cancel.
    for j in 0..2 {
        for l in 0..2 {
            close(hessians.iter().map(|h| h[j][l]).sum::<f64>(), 0.0, 1e-15);
        }
    }
}
