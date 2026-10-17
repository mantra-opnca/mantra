//! The two search directions the natural-gradient family solves for: a dense regularized metric
//! system and the diagonal one, against hand solutions and the floors they document.

use crate::chart_units::ChartUnit;
use crate::{dense_natural_gradient_direction, diagonal_direction};
use mantra_types::MantraError;

fn unit_free(count: usize) -> Vec<ChartUnit> {
    vec![ChartUnit::ONE; count]
}

/// `G d = g` for `G = [[4, 1], [1, 3]]` and `g = (1, 2)`: with `det G = 11`,
/// `d = (1/11) [[3, -1], [-1, 4]] g = (1/11, 7/11)`.
#[test]
fn the_dense_direction_solves_the_metric_system_and_the_ridge_loads_its_diagonal() {
    let metric = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
    let gradient = [1.0, 2.0];
    let plain =
        dense_natural_gradient_direction(metric.clone(), &gradient, 0.0, &unit_free(2)).unwrap();
    assert!((plain[0] - 1.0 / 11.0).abs() < 1e-14);
    assert!((plain[1] - 7.0 / 11.0).abs() < 1e-14);

    // A ridge of 0.5 adds half of each diagonal entry: [[6, 1], [1, 4.5]], det 26,
    // d = (1/26) [[4.5, -1], [-1, 6]] g = (2.5/26, 11/26).
    let ridged = dense_natural_gradient_direction(metric, &gradient, 0.5, &unit_free(2)).unwrap();
    assert!((ridged[0] - 2.5 / 26.0).abs() < 1e-14);
    assert!((ridged[1] - 11.0 / 26.0).abs() < 1e-14);

    // A coordinate with no information is lifted by the floor of its unit, not by nothing: a
    // zero entry in a unit whose square is 4 takes `ridge / 4`.
    let degenerate = vec![vec![0.0]];
    let lifted = dense_natural_gradient_direction(
        degenerate,
        &[3.0],
        0.2,
        &[ChartUnit::Scale { squared: 4.0 }],
    )
    .unwrap();
    assert!(
        (lifted[0] - 3.0 / (0.2 / 4.0)).abs() < 1e-9,
        "{}",
        lifted[0]
    );
}

#[test]
fn the_dense_direction_refuses_an_indefinite_metric_and_a_chart_of_another_length() {
    let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    match dense_natural_gradient_direction(indefinite, &[1.0, 1.0], 1e-6, &unit_free(2)) {
        Err(MantraError::Numerical(message)) => {
            assert_eq!(
                message,
                "regularized expected-information metric is not SPD"
            )
        }
        other => panic!("{other:?}"),
    }
    let metric = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
    match dense_natural_gradient_direction(metric, &[1.0, 1.0], 1e-6, &unit_free(3)) {
        Err(MantraError::Validation(message)) => assert_eq!(
            message,
            "a metric over 2 coordinates was given the chart units of 3"
        ),
        other => panic!("{other:?}"),
    }
}

/// `d_i = g_i / (m_i + ridge max(m_i, floor_i))` with `m_i = max(|h_i|, 1e-8 floor_i)`: the
/// curvature enters by its magnitude, so a negative curvature still gives a bounded direction, and
/// a curvature below `1e-8` of a unit of information is held there.
#[test]
fn the_diagonal_direction_divides_by_the_floored_magnitude_of_the_curvature() {
    let units = unit_free(3);
    let direction = diagonal_direction(&[2.0, 2.0, 2.0], &[4.0, -4.0, 0.0], 0.0, &units);
    assert_eq!(direction[0], 0.5);
    assert_eq!(
        direction[1], 0.5,
        "negative curvature enters by its magnitude"
    );
    assert_eq!(
        direction[2],
        2.0 / 1e-8,
        "no curvature is held at the floor"
    );

    // The ridge is relative to the magnitude, or to one unit where the magnitude is smaller.
    let ridged = diagonal_direction(&[2.0, 2.0], &[4.0, 0.25], 0.5, &unit_free(2));
    assert_eq!(ridged[0], 2.0 / (4.0 + 0.5 * 4.0));
    assert_eq!(ridged[1], 2.0 / (0.25 + 0.5 * 1.0));

    // In a unit whose square is 4 the floors are a quarter: one unit of information is 1/4.
    let scaled = diagonal_direction(&[1.0], &[0.0], 0.0, &[ChartUnit::Scale { squared: 4.0 }]);
    assert!((scaled[0] - 1.0 / (1e-8 * 0.25)).abs() <= 1e-6 * scaled[0]);
}
