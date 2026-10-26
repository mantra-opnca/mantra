//! The windowed-sequence chart's contracts through the public surface: every refusal names what it
//! refuses, a retraction is a step in the chart's coordinates (a zero step returns the point), the
//! slack and kink margins are hand computations, the second derivatives match central differences
//! where the spacing branch is active at every later time, and a windowed factor of a product
//! manifold contributes its own coordinates and boundary report. Beside it: the eigen-solver's
//! refusal of a matrix that is not square, the flat chart's identity transport, and the ordered
//! simplex chart pulling back a last time that rounding put on its horizon.

use mantra_manifolds::{
    symmetric_eigen, symmetric_eigenvalues, transport::transport_coordinate_tangent,
    ManifoldFactor, ProductManifold, ProductPoint, ProductPointFactor, WindowedSequencePoint,
    WindowedSequenceSpec,
};

fn message<T: std::fmt::Debug>(result: mantra_types::Result<T>) -> String {
    result.expect_err("expected a refusal").to_string()
}

fn spec(lower: &[f64], upper: &[f64], gaps: &[f64]) -> WindowedSequenceSpec {
    WindowedSequenceSpec {
        lower: lower.to_vec(),
        upper: upper.to_vec(),
        gaps: gaps.to_vec(),
    }
}

/// Every later time's lower limit is its predecessor plus the gap (windows all start at zero).
fn spacing_spec() -> WindowedSequenceSpec {
    spec(&[0.0, 0.0, 0.0], &[10.0, 10.0, 10.0], &[1.0, 1.0])
}

#[test]
fn a_malformed_spec_is_refused_by_name() {
    let sizes = message(WindowedSequencePoint::new(
        vec![1.0, 2.0],
        spec(&[0.0, 0.0], &[3.0], &[0.5]),
    ));
    assert!(sizes.contains("got 2 lower, 1 upper, 1 gaps"), "{sizes}");
    let empty = message(WindowedSequencePoint::new(vec![], spec(&[], &[], &[])));
    assert!(empty.contains("K >= 1 windows"), "{empty}");

    let interval = message(WindowedSequencePoint::new(
        vec![1.0, 2.0],
        spec(&[0.0, 5.0], &[3.0, 4.0], &[0.5]),
    ));
    assert!(interval.contains("window 1 (5, 4)"), "{interval}");
    let infinite = message(WindowedSequencePoint::new(
        vec![1.0],
        spec(&[0.0], &[f64::INFINITY], &[]),
    ));
    assert!(infinite.contains("window 0"), "{infinite}");

    let gaps = message(WindowedSequencePoint::new(
        vec![1.0, 2.0],
        spec(&[0.0, 0.0], &[3.0, 4.0], &[-0.5]),
    ));
    assert!(
        gaps.contains("gaps must be finite and nonnegative"),
        "{gaps}"
    );
}

/// The latest-feasible check passes (`1 - 0.7` rounds above `0.3`), but the earliest feasible second
/// time, `0.3 + 0.7`, rounds to the end of its window: the room the windows leave is below rounding,
/// and the spec is refused by name rather than giving a point with no interior.
#[test]
fn windows_whose_room_is_below_rounding_are_refused_by_name() {
    let squeezed = spec(&[0.3, 0.0], &[10.0, 1.0], &[0.7]);
    assert!(squeezed.upper_limits()[0] > 0.3);
    let refused = message(WindowedSequencePoint::new(vec![0.3, 1.0], squeezed));
    assert!(
        refused.contains(
            "no room for time 1: its earliest feasible value 1 is not below its latest 1"
        ),
        "{refused}"
    );
}

#[test]
fn a_point_or_coordinates_of_the_wrong_length_are_refused_by_name() {
    let length = message(WindowedSequencePoint::new(vec![1.0], spacing_spec()));
    assert!(length.contains("3 windows but 1 times"), "{length}");

    let coordinates = message(WindowedSequencePoint::from_coordinates(
        &spacing_spec(),
        &[0.0, 0.0],
    ));
    assert!(
        coordinates.contains("needs 3 finite coordinates"),
        "{coordinates}"
    );
    let nan = message(WindowedSequencePoint::from_coordinates(
        &spacing_spec(),
        &[0.0, f64::NAN, 0.0],
    ));
    assert!(nan.contains("needs 3 finite coordinates"), "{nan}");
}

#[test]
fn slack_kink_margin_and_dimension_are_the_hand_values() {
    // B = (min(10, 10 - 1, 10 - 2), min(10, 10 - 1), 10) = (8, 9, 10); lower limits
    // (0, 2 + 1, 4.5 + 1) = (0, 3, 5.5).
    let point = WindowedSequencePoint::new(vec![2.0, 4.5, 9.0], spacing_spec()).unwrap();
    assert_eq!(point.dimension(), 3);
    assert_eq!(spacing_spec().upper_limits(), vec![8.0, 9.0, 10.0]);
    // Slacks: min(2, 6) = 2, min(1.5, 4.5) = 1.5, min(3.5, 1) = 1.
    assert_eq!(point.min_slack(), 1.0);
    // Kink: |2 + 1 - 0| = 3, |4.5 + 1 - 0| = 5.5.
    assert_eq!(point.kink_margin(), 3.0);
    // Coordinates are logits of (2/8, 1.5/6, 3.5/4.5).
    let z = point.coordinates().unwrap();
    let logit = |u: f64| mantra_types::math::ln(u / (1.0 - u));
    for (a, b) in z.iter().zip([logit(0.25), logit(0.25), logit(3.5 / 4.5)]) {
        assert!((a - b).abs() < 1e-12, "{z:?}");
    }
}

#[test]
fn a_retraction_is_a_step_in_the_chart_coordinates() {
    let point = WindowedSequencePoint::new(vec![2.0, 4.5, 9.0], spacing_spec()).unwrap();
    let tangent = [0.4, -1.2, 0.7];
    let moved = point.retract(&tangent, 0.5).unwrap();
    let z = point.coordinates().unwrap();
    let expected: Vec<f64> = z.iter().zip(&tangent).map(|(a, b)| a + 0.5 * b).collect();
    for (a, b) in moved.coordinates().unwrap().iter().zip(&expected) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    let still = point.retract(&tangent, 0.0).unwrap();
    for (a, b) in still.times.iter().zip(&point.times) {
        assert!((a - b).abs() < 1e-12);
    }
    // A long step still lands strictly inside.
    let far = point.retract(&[8.0, 8.0, 8.0], 1.0).unwrap();
    assert!(far.times[0] < 8.0 && far.times[1] < 9.0 && far.times[2] < 10.0);
    assert!(far.min_slack() > 0.0);
    // A step long enough to leave a later time no representable value inside its window is
    // refused by name (the trust region treats it as a refused trial and shrinks).
    let squeezed = message(point.retract(&[40.0, 40.0, 40.0], 1.0));
    assert!(
        squeezed.contains("is not strictly inside its feasible interval"),
        "{squeezed}"
    );

    let short = message(point.retract(&[1.0], 1.0));
    assert!(
        short.contains("tangent of the chart's dimension"),
        "{short}"
    );
    let infinite = message(point.retract(&tangent, f64::INFINITY));
    assert!(infinite.contains("finite step"), "{infinite}");
}

#[test]
fn second_derivatives_match_central_differences_where_the_spacing_branch_chains() {
    let z = [0.3, -0.4, 0.6];
    let point = WindowedSequencePoint::from_coordinates(&spacing_spec(), &z).unwrap();
    let jacobian = point.coordinate_jacobian().unwrap();
    // Every later time moves with its predecessor: the Jacobian is full lower triangular.
    assert!(jacobian[2][0] != 0.0 && jacobian[2][1] != 0.0 && jacobian[1][0] != 0.0);
    assert_eq!(jacobian[0][1], 0.0);
    let second = point.second_coordinate_derivatives().unwrap();
    let h = 1e-5;
    for l in 0..3 {
        let shifted = |by: f64| {
            let mut moved = z.to_vec();
            moved[l] += by;
            WindowedSequencePoint::from_coordinates(&spacing_spec(), &moved)
                .unwrap()
                .coordinate_jacobian()
                .unwrap()
        };
        let (plus, minus) = (shifted(h), shifted(-h));
        for i in 0..3 {
            for j in 0..3 {
                let fd = (plus[i][j] - minus[i][j]) / (2.0 * h);
                assert!(
                    (second[i][j][l] - fd).abs() < 1e-6,
                    "d2 t_{i}/dz_{j} dz_{l}: {} vs {fd}",
                    second[i][j][l]
                );
                assert_eq!(second[i][j][l], second[i][l][j]);
            }
        }
    }
}

#[test]
fn a_windowed_factor_contributes_its_coordinates_and_boundary_report() {
    let windowed = WindowedSequencePoint::new(vec![2.0, 4.5, 9.0], spacing_spec()).unwrap();
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::Real { dimension: 1 },
        ManifoldFactor::WindowedSequence {
            spec: spacing_spec(),
        },
    ]);
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![7.0]),
            ProductPointFactor::WindowedSequence(windowed.clone()),
        ],
    };
    let mut expected = vec![7.0];
    expected.extend(windowed.coordinates().unwrap());
    assert_eq!(point.coordinates().unwrap(), expected);

    let diagnostics = point
        .boundary_diagnostics(&manifold, Some(&["dose".into(), "times".into()]))
        .unwrap();
    let status = &diagnostics.factors[1];
    assert_eq!(status.label, "times");
    assert_eq!(status.factor_kind, "windowed_sequence");
    assert_eq!(status.min_distance, 1.0);
    assert_eq!(status.normalized_margin, 1.0);
    assert!(
        status
            .message
            .contains("times (windowed_sequence): well within interior"),
        "{}",
        status.message
    );

    // A slack below one is the margin itself.
    let tight = WindowedSequencePoint::new(vec![2.0, 4.5, 9.75], spacing_spec()).unwrap();
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![7.0]),
            ProductPointFactor::WindowedSequence(tight),
        ],
    };
    let diagnostics = point.boundary_diagnostics(&manifold, None).unwrap();
    assert_eq!(diagnostics.factors[1].label, "factor_1");
    assert_eq!(diagnostics.factors[1].normalized_margin, 0.25);

    // Within 0.05 of the latest time is a warning that carries the factor's own details.
    let near = WindowedSequencePoint::new(vec![2.0, 4.5, 9.99], spacing_spec()).unwrap();
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![7.0]),
            ProductPointFactor::WindowedSequence(near),
        ],
    };
    let diagnostics = point.boundary_diagnostics(&manifold, None).unwrap();
    let message = &diagnostics.factors[1].message;
    assert!(diagnostics.has_warning, "{message}");
    assert!(
        message.contains("min slack = 1.00e-2, kink margin = 3.00e0"),
        "{message}"
    );
}

#[test]
fn an_empty_or_ragged_matrix_has_no_eigenvalues() {
    let empty = message(symmetric_eigenvalues(&[]));
    assert!(empty.contains("non-empty and square"), "{empty}");
    let ragged = message(symmetric_eigenvalues(&[vec![1.0, 0.0], vec![0.0]]));
    assert!(ragged.contains("non-empty and square"), "{ragged}");
    // The eigensystem refuses the same shapes, and a non-finite entry, by name.
    let empty = message(symmetric_eigen(&[]));
    assert!(empty.contains("must be non-empty and square"), "{empty}");
    let ragged = message(symmetric_eigen(&[vec![1.0, 0.0], vec![0.0]]));
    assert!(ragged.contains("must be non-empty and square"), "{ragged}");
    let nan = message(symmetric_eigen(&[vec![1.0, f64::NAN], vec![f64::NAN, 1.0]]));
    assert!(nan.contains("contains non-finite values"), "{nan}");
}

#[test]
fn a_coordinate_tangent_is_transported_unchanged() {
    let tangent = [0.5, -1.25, 3.0];
    assert_eq!(transport_coordinate_tangent(&tangent), tangent.to_vec());
}

#[test]
fn an_ordered_simplex_whose_rounded_last_time_reaches_the_horizon_is_pulled_inside() {
    // A hundred thousand equal proportions and a remainder at the 1e-12 floor: in exact arithmetic
    // the last time is 3 (1 - 1e-12), but the running sum of the first 100000 rounds to
    // 3 + 5.8e-12 (a float simulation of the same sums), at or past the horizon. The chart pulls the
    // last time back to `max_time (1 - 1e-12)` rather than refusing its own image.
    let count = 100_000;
    let point =
        mantra_manifolds::OrderedSimplexPoint::from_coordinates(count, 3.0, &vec![40.0; count])
            .unwrap();
    assert_eq!(point.times[count - 1], 3.0 - 1e-12 * 3.0);
    assert!(point.times[count - 2] < point.times[count - 1]);
    assert!((point.times[0] - 3e-5).abs() < 1e-12);
}

#[test]
fn an_ordered_simplex_whose_rounded_times_pass_each_other_keeps_them_in_order() {
    // As above, with one more coordinate whose proportion is at the floor: the running sum puts the
    // last two times at or past the horizon. The last is pulled back to `3 (1 - 1e-12)` and the one
    // before it, now not below it, to `1e-12 * 3` under that (a float simulation of the same sums).
    let count = 100_001;
    let mut coordinates = vec![40.0; count - 1];
    coordinates.push(0.0);
    let point =
        mantra_manifolds::OrderedSimplexPoint::from_coordinates(count, 3.0, &coordinates).unwrap();
    assert_eq!(point.times[count - 1], 3.0 - 1e-12 * 3.0);
    assert_eq!(point.times[count - 2], point.times[count - 1] - 1e-12 * 3.0);
    assert!(point.times[count - 3] < point.times[count - 2]);
}
