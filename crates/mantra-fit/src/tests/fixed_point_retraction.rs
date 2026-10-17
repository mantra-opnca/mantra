//! The optimizer-invariance study's retraction: the model after one coordinate-additive step
//! `x - alpha d` along the extracted direction `d`, in the plan's own chart.

use super::support::*;
use crate::fixed_point::{
    fixed_point_direction_experimental, retracted_model_experimental, FixedPointMetric,
};
use crate::*;
use mantra_model::RuntimePolicy;

fn flat(coordinates: &JointCoordinates) -> Vec<f64> {
    coordinates
        .fixed()
        .iter()
        .chain(coordinates.omega())
        .chain(coordinates.residual())
        .copied()
        .collect()
}

#[test]
fn a_retracted_model_sits_alpha_along_minus_the_direction_in_the_charts_coordinates() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();
    for kind in [
        FixedPointMetric::NaturalGradient,
        FixedPointMetric::Fisher,
        FixedPointMetric::Rtr,
    ] {
        let report =
            fixed_point_direction_experimental(&model, &population, &policy, &config, kind)
                .unwrap();
        assert_eq!(report.block_sizes, [2, 3, 1], "{kind:?}");
        assert_eq!(report.direction.len(), 6);
        // The direction is a descent direction: it has a positive inner product with the gradient
        // (a step is `x - alpha d`).
        let slope: f64 = report
            .gradient
            .iter()
            .zip(&report.direction)
            .map(|(g, d)| g * d)
            .sum();
        assert!(slope > 0.0, "{kind:?}: {slope}");
        for alpha in [0.0, 0.25, 1.0] {
            let scientific =
                retracted_model_experimental(&model, &population, &policy, &config, kind, alpha)
                    .unwrap();
            let moved = flat(&read_coordinates(&scientific.compile().unwrap()).unwrap());
            assert_eq!(moved.len(), report.coordinates.len());
            for (index, ((now, before), d)) in moved
                .iter()
                .zip(&report.coordinates)
                .zip(&report.direction)
                .enumerate()
            {
                let expected = before - alpha * d;
                assert!(
                    (now - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                    "{kind:?} alpha {alpha} coordinate {index}: {now} vs {expected}"
                );
            }
        }
    }
}
