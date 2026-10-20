//! The product manifold's contracts: the concatenated chart, the block-diagonal Jacobian, the
//! refusals a mis-matched point or tangent gets by name, and the boundary report of each factor
//! kind. Expected values are hand computations (logs of known ratios, the logistic function at a
//! known coordinate), not the production formulas run a second time.

use mantra_manifolds::{
    BoundaryDiagnostics, BoundaryThreatLevel, FactorBoundaryStatus, ManifoldFactor,
    OrderedSimplexPoint, ProbabilitySimplexPoint, ProductManifold, ProductPoint,
    ProductPointFactor, SpdPoint,
};
use mantra_types::math;

fn message<T: std::fmt::Debug>(result: mantra_types::Result<T>) -> String {
    result.expect_err("expected a refusal").to_string()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b}");
}

fn unbounded_point() -> ProductPoint {
    ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![1.5, -2.0]),
            ProductPointFactor::LogPositive(vec![4.0]),
            ProductPointFactor::OrderedSimplex(
                OrderedSimplexPoint::new(vec![3.0, 6.0], 12.0).unwrap(),
            ),
            ProductPointFactor::ProbabilitySimplex(
                ProbabilitySimplexPoint::new(vec![0.2, 0.3, 0.5]).unwrap(),
            ),
            ProductPointFactor::SpdCholesky(
                SpdPoint::new(vec![vec![4.0, 0.0], vec![0.0, 1.0]]).unwrap(),
            ),
        ],
    }
}

fn unbounded_manifold() -> ProductManifold {
    ProductManifold::new(vec![
        ManifoldFactor::Real { dimension: 2 },
        ManifoldFactor::LogPositive { dimension: 1 },
        ManifoldFactor::OrderedSimplex {
            max_time: 12.0,
            count: 2,
        },
        ManifoldFactor::ProbabilitySimplex { count: 3 },
        ManifoldFactor::SpdCholesky { dimension: 2 },
    ])
}

#[test]
fn factor_dimensions_count_coordinates_and_natural_values_separately() {
    // A probability simplex of K categories has K natural values and K - 1 coordinates; an SPD
    // block of dimension p has p (p + 1) / 2 of each; the rest are one for one.
    let expected = [
        (ManifoldFactor::Real { dimension: 3 }, 3, 3),
        (ManifoldFactor::LogPositive { dimension: 2 }, 2, 2),
        (
            ManifoldFactor::Bounded {
                bounds: vec![(0.0, 1.0), (2.0, 3.0)],
            },
            2,
            2,
        ),
        (
            ManifoldFactor::OrderedSimplex {
                max_time: 5.0,
                count: 4,
            },
            4,
            4,
        ),
        (ManifoldFactor::ProbabilitySimplex { count: 5 }, 4, 5),
        (ManifoldFactor::SpdCholesky { dimension: 3 }, 6, 6),
    ];
    for (factor, coordinates, natural) in &expected {
        assert_eq!(factor.coordinate_dimension(), *coordinates, "{factor:?}");
        assert_eq!(factor.natural_dimension(), *natural, "{factor:?}");
    }
    let product = ProductManifold::new(expected.iter().map(|row| row.0.clone()).collect());
    assert_eq!(product.total_coordinate_dimension(), 3 + 2 + 2 + 4 + 4 + 6);
    assert_eq!(product.total_natural_dimension(), 3 + 2 + 2 + 4 + 5 + 6);
}

#[test]
fn manifold_free_coordinates_concatenate_each_factors_own_chart() {
    let coordinates = unbounded_point().coordinates().unwrap();
    let ln2 = std::f64::consts::LN_2;
    // Real is the identity, LogPositive the log, the ordered simplex the additive log-ratio of
    // its increments (3, 3, 6) against the last, the probability simplex the log-ratio against
    // the last probability, and the SPD block the log-Cholesky coordinates of diag(4, 1) whose
    // factor is diag(2, 1).
    let expected = [
        1.5,
        -2.0,
        math::ln(4.0_f64),
        -ln2,
        -ln2,
        math::ln(0.2_f64 / 0.5),
        math::ln(0.3_f64 / 0.5),
        ln2,
        0.0,
        0.0,
    ];
    assert_eq!(coordinates.len(), expected.len());
    for (got, want) in coordinates.iter().zip(expected) {
        close(*got, want, 1e-14);
    }
    // The same flattening against the manifold agrees with the manifold-free one.
    assert_eq!(
        unbounded_point()
            .to_coordinates(&unbounded_manifold())
            .unwrap(),
        coordinates
    );
}

#[test]
fn a_non_positive_log_positive_value_is_refused_in_both_flattenings() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let point = ProductPoint {
            factors: vec![ProductPointFactor::LogPositive(vec![bad])],
        };
        assert!(
            message(point.coordinates()).contains("non-positive"),
            "{bad}"
        );
        let manifold = ProductManifold::new(vec![ManifoldFactor::LogPositive { dimension: 1 }]);
        assert!(
            message(point.to_coordinates(&manifold)).contains("non-positive"),
            "{bad}"
        );
    }
}

#[test]
fn bounded_coordinates_need_the_manifold_that_carries_the_bounds() {
    let point = ProductPoint {
        factors: vec![ProductPointFactor::Bounded(vec![5.0])],
    };
    assert_eq!(
        message(point.coordinates()),
        "validation error: bounded factor coordinates require manifold factor specification"
    );
    let manifold = ProductManifold::new(vec![ManifoldFactor::Bounded {
        bounds: vec![(0.0, 20.0)],
    }]);
    // logit of (5 - 0) / (20 - 5)
    close(
        point.to_coordinates(&manifold).unwrap()[0],
        math::ln(5.0_f64 / 15.0),
        1e-15,
    );
}

#[test]
fn to_coordinates_names_each_kind_of_mismatch() {
    let manifold = unbounded_manifold();
    let mut short = unbounded_point();
    short.factors.pop();
    assert_eq!(
        message(short.to_coordinates(&manifold)),
        "validation error: factor count mismatch: point has 4, manifold has 5"
    );

    let cases: Vec<(ProductPointFactor, ManifoldFactor, &str)> = vec![
        (
            ProductPointFactor::Real(vec![1.0]),
            ManifoldFactor::Real { dimension: 2 },
            "dimension mismatch in Real factor",
        ),
        (
            ProductPointFactor::LogPositive(vec![1.0, 2.0]),
            ManifoldFactor::LogPositive { dimension: 1 },
            "dimension mismatch in LogPositive factor",
        ),
        (
            ProductPointFactor::Bounded(vec![0.5, 0.5]),
            ManifoldFactor::Bounded {
                bounds: vec![(0.0, 1.0)],
            },
            "dimension mismatch in Bounded factor",
        ),
        (
            ProductPointFactor::Bounded(vec![1.0]),
            ManifoldFactor::Bounded {
                bounds: vec![(0.0, 1.0)],
            },
            "bounded value 1 outside (0, 1)",
        ),
        (
            ProductPointFactor::Bounded(vec![0.0]),
            ManifoldFactor::Bounded {
                bounds: vec![(0.0, 1.0)],
            },
            "bounded value 0 outside (0, 1)",
        ),
        (
            ProductPointFactor::Real(vec![1.0]),
            ManifoldFactor::LogPositive { dimension: 1 },
            "factor type mismatch",
        ),
    ];
    for (point_factor, manifold_factor, expected) in cases {
        let point = ProductPoint {
            factors: vec![point_factor],
        };
        let manifold = ProductManifold::new(vec![manifold_factor]);
        let error = message(point.to_coordinates(&manifold));
        assert!(error.contains(expected), "{error} lacks {expected}");
    }
}

#[test]
fn from_coordinates_refuses_a_wrong_length_and_inverts_to_coordinates() {
    let manifold = unbounded_manifold();
    assert_eq!(
        message(ProductPoint::from_coordinates(&manifold, &[0.0; 9])),
        "validation error: coordinate dimension mismatch: expected 10, got 9"
    );
    let point = unbounded_point();
    let coordinates = point.to_coordinates(&manifold).unwrap();
    let back = ProductPoint::from_coordinates(&manifold, &coordinates).unwrap();
    let again = back.to_coordinates(&manifold).unwrap();
    for (a, b) in coordinates.iter().zip(&again) {
        close(*a, *b, 1e-13);
    }
    // The Real factor comes back as itself.
    assert_eq!(back.factors[0], ProductPointFactor::Real(vec![1.5, -2.0]));
    let ProductPointFactor::LogPositive(values) = &back.factors[1] else {
        panic!("LogPositive expected");
    };
    close(values[0], 4.0, 1e-13);
}

#[test]
fn a_bounded_factor_is_the_scaled_logistic_of_its_coordinate_on_both_sides_of_zero() {
    let manifold = ProductManifold::new(vec![ManifoldFactor::Bounded {
        bounds: vec![(0.0, 10.0), (-1.0, 1.0)],
    }]);
    let logistic = |c: f64| 1.0 / (1.0 + math::exp(-c));
    // The positive coordinate takes the 1 / (1 + e^-c) branch, the negative one e^c / (1 + e^c).
    let point = ProductPoint::from_coordinates(&manifold, &[2.0, -3.0]).unwrap();
    let ProductPointFactor::Bounded(values) = &point.factors[0] else {
        panic!("Bounded expected");
    };
    close(values[0], 10.0 * logistic(2.0), 1e-13);
    close(values[1], -1.0 + 2.0 * logistic(-3.0), 1e-13);
    close(values[0], 8.807970779778824, 1e-12);
    // An enormous coordinate stays strictly inside the open interval.
    let edge = ProductPoint::from_coordinates(&manifold, &[800.0, -800.0]).unwrap();
    let ProductPointFactor::Bounded(values) = &edge.factors[0] else {
        panic!("Bounded expected");
    };
    assert!(values[0] < 10.0 && values[0] > 10.0 - 1e-13);
    assert!(values[1] > -1.0 && values[1] < -1.0 + 1e-13);
}

#[test]
fn the_natural_jacobian_is_block_diagonal_with_the_identity_on_real_factors() {
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::Real { dimension: 2 },
        ManifoldFactor::LogPositive { dimension: 1 },
        ManifoldFactor::Bounded {
            bounds: vec![(0.0, 10.0)],
        },
        ManifoldFactor::ProbabilitySimplex { count: 3 },
    ]);
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![1.0, 2.0]),
            ProductPointFactor::LogPositive(vec![3.0]),
            ProductPointFactor::Bounded(vec![4.0]),
            ProductPointFactor::ProbabilitySimplex(
                ProbabilitySimplexPoint::new(vec![0.5, 0.25, 0.25]).unwrap(),
            ),
        ],
    };
    let (natural, jacobian) = point.natural_and_coordinate_jacobian(&manifold).unwrap();
    assert_eq!(natural, vec![1.0, 2.0, 3.0, 4.0, 0.5, 0.25, 0.25]);
    assert_eq!(jacobian.len(), 7);
    assert!(jacobian.iter().all(|row| row.len() == 2 + 1 + 1 + 2));
    // Identity on Real, d exp(x) / dx = value on LogPositive, (v - l)(u - v)/(u - l) on Bounded.
    assert_eq!(jacobian[0], vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(jacobian[1], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(jacobian[2], vec![0.0, 0.0, 3.0, 0.0, 0.0, 0.0]);
    close(jacobian[3][3], 4.0 * 6.0 / 10.0, 1e-15);
    // The probability block: p_i (delta_ij - p_j) in the last two columns, rows 4..7.
    let p = [0.5, 0.25, 0.25];
    for i in 0..3 {
        for j in 0..2 {
            let delta = if i == j { 1.0 } else { 0.0 };
            close(jacobian[4 + i][4 + j], p[i] * (delta - p[j]), 1e-15);
        }
        // Nothing leaks into the other factors' columns.
        assert!(jacobian[4 + i][..4].iter().all(|v| *v == 0.0));
    }
    // A factor of the wrong kind is refused.
    let wrong = ProductPoint {
        factors: vec![ProductPointFactor::LogPositive(vec![1.0])],
    };
    let one_real = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 1 }]);
    assert_eq!(
        message(wrong.natural_and_coordinate_jacobian(&one_real)),
        "validation error: factor type mismatch"
    );
}

#[test]
fn retraction_adds_the_scaled_tangent_in_coordinates_and_refuses_a_bad_request() {
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::Real { dimension: 1 },
        ManifoldFactor::LogPositive { dimension: 1 },
    ]);
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![1.0]),
            ProductPointFactor::LogPositive(vec![2.0]),
        ],
    };
    let moved = point.retract(&manifold, &[0.5, 1.0], 2.0).unwrap();
    assert_eq!(moved.factors[0], ProductPointFactor::Real(vec![2.0]));
    let ProductPointFactor::LogPositive(values) = &moved.factors[1] else {
        panic!("LogPositive expected");
    };
    // ln 2 + 2 * 1 on the log chart.
    close(values[0], 2.0 * math::exp(2.0_f64), 1e-12);
    assert_eq!(
        message(point.retract(&manifold, &[0.5], 1.0)),
        "validation error: tangent length 1 != coordinate dimension 2"
    );
    assert_eq!(
        message(point.retract(&manifold, &[0.5, 1.0], f64::NAN)),
        "validation error: step must be finite"
    );
}

#[test]
fn boundary_diagnostics_label_factors_and_read_a_real_factor_as_interior() {
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::Real { dimension: 2 },
        ManifoldFactor::LogPositive { dimension: 1 },
    ]);
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Real(vec![0.0, 0.0]),
            ProductPointFactor::LogPositive(vec![1.0]),
        ],
    };
    let unlabeled = point.boundary_diagnostics(&manifold, None).unwrap();
    assert_eq!(unlabeled.factors[0].label, "factor_0");
    assert_eq!(unlabeled.factors[1].label, "factor_1");
    let real = &unlabeled.factors[0];
    assert_eq!(real.factor_kind, "real");
    assert!(real.min_distance.is_infinite());
    assert_eq!(real.normalized_margin, 1.0);
    assert_eq!(real.threat_level, BoundaryThreatLevel::Interior);
    assert_eq!(
        real.message,
        "factor_0 (real): well within interior (margin=1.0000)"
    );
    // A log-positive value v has margin v / (v + 1): 1 gives one half.
    assert_eq!(unlabeled.factors[1].normalized_margin, 0.5);
    assert!(!unlabeled.has_warning && !unlabeled.has_critical);
    assert_eq!(unlabeled.min_normalized_margin, 0.5);

    // Supplied labels win by position; a missing one falls back to the index.
    let labels = vec!["theta".to_string()];
    let labeled = point
        .boundary_diagnostics(&manifold, Some(&labels))
        .unwrap();
    assert_eq!(labeled.factors[0].label, "theta");
    assert_eq!(labeled.factors[1].label, "factor_1");

    let wrong = ProductManifold::new(vec![
        ManifoldFactor::LogPositive { dimension: 2 },
        ManifoldFactor::LogPositive { dimension: 1 },
    ]);
    assert_eq!(
        message(point.boundary_diagnostics(&wrong, None)),
        "validation error: factor type mismatch"
    );
}

#[test]
fn a_matrix_that_is_not_positive_definite_is_critical_with_zero_margin() {
    // The point trusts the matrix it is given beside its factor; an indefinite matrix has an
    // eigenvalue of -1, which the diagnostic must call a boundary collision, not a ratio.
    let indefinite = SpdPoint::from_matrix_and_lower(
        vec![vec![1.0, 2.0], vec![2.0, 1.0]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
    )
    .unwrap();
    let manifold = ProductManifold::new(vec![ManifoldFactor::SpdCholesky { dimension: 2 }]);
    let point = ProductPoint {
        factors: vec![ProductPointFactor::SpdCholesky(indefinite)],
    };
    let report = point.boundary_diagnostics(&manifold, None).unwrap();
    let status = &report.factors[0];
    assert_eq!(status.factor_kind, "spd_cholesky");
    close(status.min_distance, -1.0, 1e-12);
    assert_eq!(status.normalized_margin, 0.0);
    assert_eq!(status.threat_level, BoundaryThreatLevel::Critical);
    assert!(report.has_critical && report.has_warning);
    assert!(status
        .message
        .starts_with("CRITICAL: factor_0 (spd_cholesky)"));
}

#[test]
fn every_factor_kind_reports_its_own_distance_and_margin() {
    let manifold = ProductManifold::new(vec![
        ManifoldFactor::Bounded {
            bounds: vec![(0.0, 10.0), (0.0, 2.0)],
        },
        ManifoldFactor::OrderedSimplex {
            max_time: 6.0,
            count: 2,
        },
        ManifoldFactor::ProbabilitySimplex { count: 3 },
    ]);
    let point = ProductPoint {
        factors: vec![
            ProductPointFactor::Bounded(vec![5.0, 0.5]),
            ProductPointFactor::OrderedSimplex(
                OrderedSimplexPoint::new(vec![1.0, 3.0], 6.0).unwrap(),
            ),
            ProductPointFactor::ProbabilitySimplex(
                ProbabilitySimplexPoint::new(vec![0.1, 0.3, 0.6]).unwrap(),
            ),
        ],
    };
    let report = point.boundary_diagnostics(&manifold, None).unwrap();
    // Bounded: distances 5 and 0.5 -> 0.5; margins 2d/span = 1.0 and 0.5 -> 0.5.
    close(report.factors[0].min_distance, 0.5, 1e-15);
    close(report.factors[0].normalized_margin, 0.5, 1e-15);
    // Ordered simplex: increments 1, 2, 3 -> min 1; margin 3 * 1 / 6.
    close(report.factors[1].min_distance, 1.0, 1e-15);
    close(report.factors[1].normalized_margin, 0.5, 1e-15);
    // Probability simplex: min 0.1; margin 3 * 0.1.
    close(report.factors[2].min_distance, 0.1, 1e-15);
    close(report.factors[2].normalized_margin, 0.3, 1e-15);
    close(report.min_normalized_margin, 0.3, 1e-15);
    assert_eq!(
        report
            .factors
            .iter()
            .map(|f| f.factor_kind.as_str())
            .collect::<Vec<_>>(),
        vec!["bounded", "ordered_simplex", "probability_simplex"]
    );
}

#[test]
fn threat_levels_switch_at_one_thousandth_and_five_hundredths_and_word_themselves() {
    let level =
        |margin: f64| FactorBoundaryStatus::new("p", "probability_simplex", 1e-6, margin, None);
    assert_eq!(level(0.0009999).threat_level, BoundaryThreatLevel::Critical);
    assert_eq!(level(0.001).threat_level, BoundaryThreatLevel::Warning);
    assert_eq!(level(0.0499999).threat_level, BoundaryThreatLevel::Warning);
    assert_eq!(level(0.05).threat_level, BoundaryThreatLevel::Interior);
    // The margin is a fraction: out-of-range inputs are clamped, not reported.
    assert_eq!(level(7.0).normalized_margin, 1.0);
    assert_eq!(level(-7.0).normalized_margin, 0.0);

    let critical = FactorBoundaryStatus::new("p", "probability_simplex", 1e-6, 1e-4, Some("note"));
    assert_eq!(
        critical.message,
        "CRITICAL: p (probability_simplex) is dangerously close to boundary (margin=1.0000e-4, dist=1.00e-6) - note"
    );
    let warning = FactorBoundaryStatus::new("p", "probability_simplex", 2.5e-3, 0.01, None);
    assert_eq!(
        warning.message,
        "WARNING: p (probability_simplex) is approaching boundary (margin=0.0100, dist=2.50e-3)"
    );
    let warning_with_details =
        FactorBoundaryStatus::new("p", "probability_simplex", 2.5e-3, 0.01, Some("why"));
    assert!(warning_with_details.message.ends_with(" - why"));
}

#[test]
fn aggregate_diagnostics_take_the_smallest_margin_and_the_worst_threat() {
    let empty = BoundaryDiagnostics::new(Vec::new());
    assert_eq!(empty.min_normalized_margin, 1.0);
    assert!(!empty.has_warning && !empty.has_critical);

    let interior = FactorBoundaryStatus::new("a", "real", f64::INFINITY, 1.0, None);
    let warning = FactorBoundaryStatus::new("b", "bounded", 0.1, 0.01, None);
    let critical = FactorBoundaryStatus::new("c", "bounded", 0.0, 0.0, None);
    let only_warning = BoundaryDiagnostics::new(vec![interior.clone(), warning.clone()]);
    assert_eq!(only_warning.min_normalized_margin, 0.01);
    assert!(only_warning.has_warning && !only_warning.has_critical);
    let both = BoundaryDiagnostics::new(vec![interior, warning, critical]);
    assert_eq!(both.min_normalized_margin, 0.0);
    assert!(both.has_warning && both.has_critical);
}

// ---- the scalar chart helpers ---------------------------------------------------------------------

#[test]
fn log_retraction_multiplies_by_the_exponential_of_the_scaled_tangent_and_refuses_non_positive_points(
) {
    use mantra_manifolds::log_retract;
    let moved = log_retract(&[2.0, 5.0], &[1.0, -1.0], 0.5).unwrap();
    close(moved[0], 2.0 * math::exp(0.5_f64), 1e-14);
    close(moved[1], 5.0 * math::exp(-0.5_f64), 1e-14);
    // A zero step is the identity.
    let same = log_retract(&[2.0, 5.0], &[1.0, -1.0], 0.0).unwrap();
    close(same[0], 2.0, 1e-15);
    close(same[1], 5.0, 1e-15);
    let invalid = "validation error: invalid positive-manifold point or tangent";
    assert_eq!(message(log_retract(&[2.0], &[1.0, 1.0], 1.0)), invalid);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(message(log_retract(&[bad], &[1.0], 1.0)), invalid);
    }
}

#[test]
fn the_bounded_helpers_refuse_degenerate_bounds_and_points_on_or_outside_them() {
    use mantra_manifolds::{bounded_coordinate_jacobian, bounded_retract};
    assert_eq!(
        message(bounded_coordinate_jacobian(
            &[0.5],
            &[(0.0, 1.0), (0.0, 1.0)]
        )),
        "validation error: bounded coordinate dimension mismatch"
    );
    for bounds in [
        (1.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
    ] {
        assert_eq!(
            message(bounded_coordinate_jacobian(&[0.5], &[bounds])),
            "validation error: invalid bounds for bounded coordinate"
        );
        assert_eq!(
            message(bounded_retract(&[0.5], &[bounds], &[1.0], 1.0)),
            "validation error: invalid bounds"
        );
    }
    for value in [0.0, 1.0, -0.5, 2.0] {
        let jacobian = message(bounded_coordinate_jacobian(&[value], &[(0.0, 1.0)]));
        assert!(jacobian.contains(&format!("value {value} outside open bounds (0, 1)")));
        let retract = message(bounded_retract(&[value], &[(0.0, 1.0)], &[1.0], 1.0));
        assert!(retract.contains(&format!("point value {value} outside open bounds (0, 1)")));
    }
    let invalid = "validation error: invalid bounded point, bounds, or tangent";
    assert_eq!(
        message(bounded_retract(&[0.5], &[(0.0, 1.0)], &[1.0, 1.0], 1.0)),
        invalid
    );
    assert_eq!(
        message(bounded_retract(&[0.5], &[(0.0, 1.0)], &[1.0], f64::NAN)),
        invalid
    );
    assert_eq!(
        message(bounded_retract(
            &[0.5, 0.5],
            &[(0.0, 1.0)],
            &[1.0, 1.0],
            1.0
        )),
        invalid
    );

    // The Jacobian is (v - l)(u - v)/(u - l); the retraction is the scaled logistic of the shifted
    // logit: from the midpoint of (0, 10) the coordinate is 0 and one unit up gives 10 / (1 + e^-1).
    close(
        bounded_coordinate_jacobian(&[2.0], &[(0.0, 10.0)]).unwrap()[0],
        2.0 * 8.0 / 10.0,
        1e-15,
    );
    let up = bounded_retract(&[5.0], &[(0.0, 10.0)], &[1.0], 1.0).unwrap();
    close(up[0], 10.0 / (1.0 + math::exp(-1.0_f64)), 1e-13);
    let down = bounded_retract(&[5.0], &[(0.0, 10.0)], &[-1.0], 1.0).unwrap();
    close(down[0], 10.0 - up[0], 1e-13);
}
