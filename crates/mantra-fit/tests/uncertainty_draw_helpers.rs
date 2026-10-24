//! The numerical helpers behind the draw-based uncertainty reports and SIR, each checked against a
//! hand computation: the Box-Cox maps and the search that picks them, the draw summaries, the
//! importance weights and the resampling, and the two tangent-draw constructions.

use mantra_fit::geometric_uncertainty::{
    affine_draw, apply_box_cox, box_cox_log_abs_jacobian, connection_corrected_draw,
    deterministic_resample_indices, deterministic_resample_without_replacement,
    fit_box_cox_transforms, invert_box_cox, normalize_log_weights, standard_normal_draws,
    summarize_parameter_draws, BoxCoxTransform, NaturalParameterDescriptor, NaturalParameterKind,
    ParameterDerivation, ParameterPoint,
};
use mantra_manifolds::{LeviCivitaConnection, MetricTensor};
use mantra_types::math;
use mantra_types::MantraError;

fn validation_message(error: MantraError) -> String {
    match error {
        MantraError::Validation(message) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn box_cox_maps_are_the_textbook_power_and_log_transforms_and_invert_each_other() {
    let power = BoxCoxTransform {
        lambda: Some(0.5),
        shift: 1.0,
    };
    // (sqrt(3 + 1) - 1) / 0.5 = 2
    assert!(close(power.forward(3.0).unwrap(), 2.0, 1e-14));
    assert!(close(power.inverse(2.0).unwrap(), 3.0, 1e-14));
    // d/dx = (x + shift)^(lambda - 1), so its log is (lambda - 1) ln(x + shift)
    assert!(close(
        power.log_abs_forward_derivative(3.0).unwrap(),
        -0.5 * math::ln(4.0_f64),
        1e-14
    ));

    // A lambda within 1e-5 of zero is the log, whose inverse is the exponential.
    let logarithm = BoxCoxTransform {
        lambda: Some(1e-7),
        shift: 0.0,
    };
    assert!(close(
        logarithm.forward(std::f64::consts::E).unwrap(),
        1.0,
        1e-14
    ));
    assert!(close(
        logarithm.inverse(2.0).unwrap(),
        math::exp(2.0_f64),
        1e-14
    ));

    // `None` is the identity and has a zero log-derivative.
    let identity = BoxCoxTransform {
        lambda: None,
        shift: 7.0,
    };
    assert_eq!(identity.forward(-3.5).unwrap(), -3.5);
    assert_eq!(identity.inverse(-3.5).unwrap(), -3.5);
    assert_eq!(identity.log_abs_forward_derivative(-3.5).unwrap(), 0.0);

    for transform in [power, logarithm] {
        for value in [0.25, 1.0, 9.0] {
            let there = transform.forward(value).unwrap();
            assert!(close(transform.inverse(there).unwrap(), value, 1e-12));
        }
    }
}

#[test]
fn box_cox_refuses_inputs_outside_its_real_support_by_name() {
    let power = BoxCoxTransform {
        lambda: Some(0.5),
        shift: 1.0,
    };
    // x + shift must be positive, for the map and for its derivative alike
    for value in [-1.0, -2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            validation_message(power.forward(value).unwrap_err()),
            "Box-Cox input must be finite and positive after shifting"
        );
    }
    assert_eq!(
        validation_message(power.log_abs_forward_derivative(-1.0).unwrap_err()),
        "Box-Cox derivative requires a positive shifted input"
    );
    // lambda * y + 1 must be positive to take a real root
    assert_eq!(
        validation_message(power.inverse(-2.0).unwrap_err()),
        "Box-Cox inverse is outside its real-valued support"
    );
    // Within support but overflowing: 10001^100 is not a double.
    let steep = BoxCoxTransform {
        lambda: Some(0.01),
        shift: 0.0,
    };
    assert!(matches!(
        steep.inverse(1.0e6),
        Err(MantraError::Numerical(message)) if message == "Box-Cox inverse produced a non-finite value"
    ));
}

#[test]
fn box_cox_maps_over_a_vector_check_their_lengths_and_sum_the_log_jacobian() {
    let transforms = [
        BoxCoxTransform {
            lambda: Some(0.5),
            shift: 1.0,
        },
        BoxCoxTransform {
            lambda: None,
            shift: 0.0,
        },
        BoxCoxTransform {
            lambda: Some(2.0),
            shift: 0.0,
        },
    ];
    let natural = [3.0, 10.0, 4.0];
    let transformed = apply_box_cox(&natural, &transforms).unwrap();
    assert!(close(transformed[0], 2.0, 1e-14));
    assert_eq!(transformed[1], 10.0);
    assert!(close(transformed[2], 7.5, 1e-14)); // (16 - 1) / 2
    let back = invert_box_cox(&transformed, &transforms).unwrap();
    for (a, b) in back.iter().zip(&natural) {
        assert!(close(*a, *b, 1e-12));
    }
    // -0.5 ln 4 + 0 + (2 - 1) ln 4
    assert!(close(
        box_cox_log_abs_jacobian(&natural, &transforms).unwrap(),
        0.5 * math::ln(4.0_f64),
        1e-14
    ));
    assert_eq!(
        validation_message(apply_box_cox(&natural[..2], &transforms).unwrap_err()),
        "Box-Cox transform dimension mismatch"
    );
    assert_eq!(
        validation_message(invert_box_cox(&natural[..2], &transforms).unwrap_err()),
        "Box-Cox inverse dimension mismatch"
    );
    assert_eq!(
        validation_message(box_cox_log_abs_jacobian(&natural[..2], &transforms).unwrap_err()),
        "Box-Cox Jacobian dimension mismatch"
    );
}

/// The plotting-position quantiles `Phi^-1((i + 1/2) / n)` of a standard normal. A sample made of
/// them is exactly normal on the scores the search correlates against, and its exponential is
/// exactly lognormal, so the transform the search must pick is known without running it.
fn normal_quantiles(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| mantra_engine::diagnostics::standard_normal_quantile((i as f64 + 0.5) / n as f64))
        .collect()
}

#[test]
fn the_box_cox_search_finds_the_log_for_lognormal_draws_and_the_identity_for_normal_ones() {
    let z = normal_quantiles(60);
    let lognormal: Vec<Vec<f64>> = z.iter().map(|&q| vec![math::exp(q), 10.0 + q]).collect();
    let fitted = [1.0, 10.0];
    let transforms = fit_box_cox_transforms(&lognormal, &fitted).unwrap();
    // Column 0: transformed by lambda = 0 (the grid's -3 + 15 * 0.2) it is exactly normal.
    let lambda = transforms[0].lambda.expect("the log is not the identity");
    assert!(lambda.abs() < 1e-9, "{lambda}");
    assert_eq!(transforms[0].shift, 0.0);
    // Column 1 is already normal: lambda = 1 is within 0.2 of one, which is the identity.
    assert_eq!(
        transforms[1],
        BoxCoxTransform {
            lambda: None,
            shift: 0.0
        }
    );
}

#[test]
fn the_box_cox_search_shifts_a_sample_that_reaches_zero_just_inside_the_positive_axis() {
    let z = normal_quantiles(60);
    let samples: Vec<Vec<f64>> = z.iter().map(|&q| vec![math::exp(q) - 3.0]).collect();
    let minimum = samples
        .iter()
        .map(|sample| sample[0])
        .fold(f64::INFINITY, f64::min);
    let transforms = fit_box_cox_transforms(&samples, &[1.0]).unwrap();
    let transform = transforms[0];
    assert!(transform.lambda.is_some());
    assert!(close(transform.shift, 1e-5 - minimum, 1e-12));
    // Every draw is positive after the shift, so the transform applies to all of them.
    for sample in &samples {
        transform.forward(sample[0]).unwrap();
    }
    // The fitted value counts toward the minimum too.
    let lower_fitted = fit_box_cox_transforms(&samples, &[minimum - 2.0]).unwrap();
    assert!(close(lower_fitted[0].shift, 1e-5 - (minimum - 2.0), 1e-12));
}

#[test]
fn the_box_cox_search_refuses_fewer_than_two_samples_or_ragged_ones() {
    let message = "Box-Cox fitting requires at least two equal-dimension samples";
    assert_eq!(
        validation_message(fit_box_cox_transforms(&[vec![1.0]], &[1.0]).unwrap_err()),
        message
    );
    assert_eq!(
        validation_message(fit_box_cox_transforms(&[vec![1.0], vec![2.0]], &[]).unwrap_err()),
        message
    );
    assert_eq!(
        validation_message(
            fit_box_cox_transforms(&[vec![1.0], vec![2.0, 3.0]], &[1.0]).unwrap_err()
        ),
        message
    );
}

fn descriptor(
    parameter: &str,
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    percent_rse_meaningful: bool,
) -> NaturalParameterDescriptor {
    NaturalParameterDescriptor {
        parameter: parameter.into(),
        coordinate_parameter: format!("coordinate_{parameter}"),
        kind: NaturalParameterKind::FixedPositive,
        chart: "log_positive".into(),
        lower_bound,
        upper_bound,
        percent_rse_meaningful,
        derivation: ParameterDerivation::Independent,
        endpoint: None,
    }
}

fn point(coordinates: &[f64], natural: &[f64]) -> ParameterPoint {
    ParameterPoint {
        coordinates: coordinates.to_vec(),
        natural_values: natural.to_vec(),
        natural_jacobian: vec![vec![0.0; coordinates.len()]; coordinates.len()],
        log_abs_natural_jacobian_determinant: 0.0,
    }
}

#[test]
fn draw_summaries_are_the_sample_standard_deviation_interpolated_quantiles_and_boundary_distances()
{
    let descriptors = [
        descriptor("A", Some(0.5), Some(10.0), true),
        descriptor("B", None, None, false),
        descriptor("C", Some(-1.0), None, true),
    ];
    // Natural values of A: 1..5; coordinates are their logs; B: 10 twice, then 12, 14, 16.
    // C: symmetric about an estimate of exactly zero, whose percent RSE is undefined.
    let a = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
    let b = [10.0, 10.0, 12.0, 14.0, 16.0];
    let c = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let draws: Vec<ParameterPoint> = (0..5)
        .map(|i| point(&[math::ln(a[i]), b[i], c[i]], &[a[i], b[i], c[i]]))
        .collect();
    let fitted = point(&[math::ln(3.0_f64), 12.0, 0.0], &[3.0, 12.0, 0.0]);
    let summaries = summarize_parameter_draws(&descriptors, &fitted, &draws).unwrap();
    assert_eq!(summaries.len(), 3);

    let first = &summaries[0];
    assert_eq!(first.parameter, "A");
    assert_eq!(first.estimate_natural, 3.0);
    assert_eq!(first.estimate_coordinate, math::ln(3.0_f64));
    // sample variance of 1..5 is 2.5
    assert!(close(
        first.natural_standard_deviation,
        2.5_f64.sqrt(),
        1e-14
    ));
    // position p (n - 1): 0.1 -> 1.1, 2 -> 3, 3.9 -> 4.9
    assert!(close(first.natural_quantile_025, 1.1, 1e-14));
    assert!(close(first.natural_median, 3.0, 1e-14));
    assert!(close(first.natural_quantile_975, 4.9, 1e-14));
    assert!(close(
        first.relative_standard_error_percent.unwrap(),
        100.0 * 2.5_f64.sqrt() / 3.0,
        1e-14
    ));
    assert_eq!(
        first.relative_standard_error_status,
        "reported_for_natural_ratio_scale"
    );
    assert_eq!(first.minimum_lower_boundary_distance, Some(0.5)); // 1 - 0.5
    assert_eq!(first.minimum_upper_boundary_distance, Some(5.0)); // 10 - 5
    let logs: Vec<f64> = a.iter().map(|v| math::ln(*v)).collect();
    let mean = logs.iter().sum::<f64>() / 5.0;
    let variance = logs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 4.0;
    assert!(close(
        first.coordinate_standard_deviation,
        variance.sqrt(),
        1e-14
    ));

    // Not a ratio scale: no percent RSE, and the status says why; no bounds, no distances.
    let second = &summaries[1];
    assert_eq!(second.relative_standard_error_percent, None);
    assert_eq!(
        second.relative_standard_error_status,
        "omitted_for_non_ratio_or_coupled_quantity"
    );
    assert_eq!(second.minimum_lower_boundary_distance, None);
    assert_eq!(second.minimum_upper_boundary_distance, None);
    assert_eq!(second.natural_median, 12.0);

    // A ratio-scale parameter at an estimate of exactly zero has no relative error either.
    let third = &summaries[2];
    assert_eq!(third.relative_standard_error_percent, None);
    assert_eq!(third.minimum_lower_boundary_distance, Some(-1.0)); // -2 - (-1)
}

#[test]
fn draw_summaries_refuse_no_draws_or_draws_of_the_wrong_dimension_by_name() {
    let descriptors = [descriptor("A", None, None, true)];
    let fitted = point(&[0.0], &[1.0]);
    let message = "parameter summaries require non-empty equal-dimension draws";
    assert_eq!(
        validation_message(summarize_parameter_draws(&descriptors, &fitted, &[]).unwrap_err()),
        message
    );
    let wide = point(&[0.0, 0.0], &[1.0, 1.0]);
    assert_eq!(
        validation_message(
            summarize_parameter_draws(&descriptors, &fitted, std::slice::from_ref(&wide))
                .unwrap_err()
        ),
        message
    );
    assert_eq!(
        validation_message(
            summarize_parameter_draws(&descriptors, &wide, std::slice::from_ref(&fitted))
                .unwrap_err()
        ),
        message
    );
}

#[test]
fn importance_weights_are_the_softmax_of_the_log_weights_with_their_effective_sample_size() {
    // weights proportional to 1 : 3
    let (weights, ess) = normalize_log_weights(&[0.0, math::ln(3.0_f64)]).unwrap();
    assert!(close(weights[0], 0.25, 1e-14));
    assert!(close(weights[1], 0.75, 1e-14));
    // 1 / (0.25^2 + 0.75^2)
    assert!(close(ess, 1.6, 1e-13));
    // Only differences matter: shifting every log weight by a large constant changes nothing.
    let (shifted, shifted_ess) =
        normalize_log_weights(&[500.0, 500.0 + math::ln(3.0_f64)]).unwrap();
    assert!(close(shifted[1], 0.75, 1e-12));
    assert!(close(shifted_ess, 1.6, 1e-12));
    // Equal weights have an effective sample size of the draw count.
    let (_, equal) = normalize_log_weights(&[2.0, 2.0, 2.0, 2.0]).unwrap();
    assert!(close(equal, 4.0, 1e-13));

    for bad in [&[][..], &[0.0, f64::NAN][..], &[f64::NEG_INFINITY, 0.0][..]] {
        assert_eq!(
            validation_message(normalize_log_weights(bad).unwrap_err()),
            "SIR log weights must be non-empty and finite"
        );
    }
}

#[test]
fn resampling_follows_the_weights_and_refuses_unnormalized_ones() {
    // All the mass on one draw: every resample is that draw, whatever the seed.
    for seed in [1, 2, 3] {
        assert_eq!(
            deterministic_resample_indices(&[0.0, 1.0, 0.0], 6, seed).unwrap(),
            vec![1; 6]
        );
    }
    // Reproducible for a seed, and a different seed gives a different stream.
    let weights = [0.1, 0.2, 0.3, 0.4];
    let first = deterministic_resample_indices(&weights, 40, 7).unwrap();
    assert_eq!(
        first,
        deterministic_resample_indices(&weights, 40, 7).unwrap()
    );
    assert_ne!(
        first,
        deterministic_resample_indices(&weights, 40, 8).unwrap()
    );
    assert!(first.iter().all(|index| *index < 4));
    // With replacement, the draw frequencies follow the weights.
    let many = deterministic_resample_indices(&weights, 4000, 11).unwrap();
    for (index, weight) in weights.iter().enumerate() {
        let frequency = many.iter().filter(|i| **i == index).count() as f64 / 4000.0;
        assert!((frequency - weight).abs() < 0.03, "{index}: {frequency}");
    }
    let message = "SIR resampling weights must be finite, nonnegative, and normalized";
    for bad in [
        &[][..],
        &[0.5, 0.4][..],
        &[1.5, -0.5][..],
        &[f64::NAN, 1.0][..],
    ] {
        assert_eq!(
            validation_message(deterministic_resample_indices(bad, 3, 1).unwrap_err()),
            message
        );
    }
}

#[test]
fn resampling_without_replacement_never_repeats_a_draw_and_skips_zero_weights() {
    let weights = [0.0, 0.5, 0.0, 0.25, 0.25];
    for seed in 0..20 {
        let mut chosen = deterministic_resample_without_replacement(&weights, 3, seed).unwrap();
        chosen.sort_unstable();
        assert_eq!(chosen, vec![1, 3, 4], "seed {seed}");
    }
    let order = deterministic_resample_without_replacement(&weights, 3, 5).unwrap();
    assert_eq!(
        order,
        deterministic_resample_without_replacement(&weights, 3, 5).unwrap()
    );
    // Asking for more draws than carry weight runs the weights out, and says so.
    match deterministic_resample_without_replacement(&weights, 4, 5) {
        Err(MantraError::Numerical(message)) => {
            assert_eq!(
                message,
                "SIR weights were exhausted before resampling completed"
            )
        }
        other => panic!("{other:?}"),
    }
    let invalid = "invalid SIR resampling-without-replacement configuration";
    assert_eq!(
        validation_message(deterministic_resample_without_replacement(&weights, 6, 1).unwrap_err()),
        invalid
    );
    assert_eq!(
        validation_message(deterministic_resample_without_replacement(&[], 0, 1).unwrap_err()),
        invalid
    );
    assert_eq!(
        validation_message(
            deterministic_resample_without_replacement(&[0.6, 0.6], 1, 1).unwrap_err()
        ),
        invalid
    );
}

#[test]
fn an_affine_draw_is_the_coordinates_plus_the_scaled_whitened_normal() {
    // G = [[4, 2], [2, 5]] = L L^T with L = [[2, 0], [1, 2]]; the draw direction solves L^T v = z:
    // v2 = z2 / 2, v1 = (z1 - v2) / 2.
    let metric = MetricTensor::new(vec![vec![4.0, 2.0], vec![2.0, 5.0]]).unwrap();
    let z = [1.0, 2.0];
    let draw = affine_draw(&[10.0, 20.0], &metric, &z, 0.5).unwrap();
    assert!(close(draw[0], 10.0 + 0.5 * 0.0, 1e-14)); // v1 = (1 - 1) / 2
    assert!(close(draw[1], 20.0 + 0.5 * 1.0, 1e-14)); // v2 = 1
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            validation_message(affine_draw(&[10.0, 20.0], &metric, &z, scale).unwrap_err()),
            "invalid affine uncertainty draw configuration"
        );
    }
    assert_eq!(
        validation_message(affine_draw(&[10.0], &metric, &z, 1.0).unwrap_err()),
        "invalid affine uncertainty draw configuration"
    );
}

#[test]
fn a_connection_corrected_draw_subtracts_half_the_christoffel_quadratic_form() {
    let metric = MetricTensor::new(vec![vec![4.0, 0.0], vec![0.0, 1.0]]).unwrap();
    let z = [2.0, 3.0];
    // whitened direction (z1 / 2, z2) = (1, 3); at scale 2 the velocity is (2, 6)
    let velocity = [2.0, 6.0];
    let mut coefficients = vec![vec![vec![0.0; 2]; 2]; 2];
    coefficients[0][0][1] = 0.25;
    coefficients[0][1][0] = 0.25;
    coefficients[1][1][1] = -0.5;
    let connection = LeviCivitaConnection { coefficients };
    let draw = connection_corrected_draw(&[1.0, 1.0], &metric, &connection, &z, 2.0).unwrap();
    // x^k + v^k - (1/2) Gamma^k_ij v^i v^j
    assert!(close(
        draw[0],
        1.0 + velocity[0] - 0.5 * (2.0 * 0.25 * velocity[0] * velocity[1]),
        1e-14
    ));
    assert!(close(
        draw[1],
        1.0 + velocity[1] - 0.5 * (-0.5 * velocity[1] * velocity[1]),
        1e-14
    ));
    // Flat coordinates (zero connection) reduce to the affine draw.
    let flat = LeviCivitaConnection {
        coefficients: vec![vec![vec![0.0; 2]; 2]; 2],
    };
    assert_eq!(
        connection_corrected_draw(&[1.0, 1.0], &metric, &flat, &z, 2.0).unwrap(),
        affine_draw(&[1.0, 1.0], &metric, &z, 2.0).unwrap()
    );
    let message = "connection-corrected uncertainty draw dimension mismatch";
    assert_eq!(
        validation_message(connection_corrected_draw(&[1.0], &metric, &flat, &z, 2.0).unwrap_err()),
        message
    );
    assert_eq!(
        validation_message(
            connection_corrected_draw(&[1.0, 1.0], &metric, &flat, &z, 0.0).unwrap_err()
        ),
        message
    );
    let short = LeviCivitaConnection {
        coefficients: vec![vec![vec![0.0; 2]; 2]],
    };
    assert_eq!(
        validation_message(
            connection_corrected_draw(&[1.0, 1.0], &metric, &short, &z, 2.0).unwrap_err()
        ),
        message
    );
    // A correction that overflows is refused rather than returned.
    let mut huge = vec![vec![vec![0.0; 2]; 2]; 2];
    huge[0][0][0] = f64::MAX;
    let blowup = LeviCivitaConnection { coefficients: huge };
    assert!(matches!(
        connection_corrected_draw(&[1.0, 1.0], &metric, &blowup, &z, 2.0),
        Err(MantraError::Numerical(message)) if message == "connection-corrected draw produced non-finite coordinates"
    ));
}

#[test]
fn standard_normal_draws_are_reproducible_per_seed_and_independent_across_replicates() {
    let draws = standard_normal_draws(42, 50, 3);
    assert_eq!(draws.len(), 50);
    assert!(draws.iter().all(|draw| draw.len() == 3));
    assert_eq!(draws, standard_normal_draws(42, 50, 3));
    assert_ne!(draws, standard_normal_draws(43, 50, 3));
    // Replicate r of a longer run is replicate r of a shorter one: replicates are keyed, not
    // consumed from one stream.
    assert_eq!(draws[..10], standard_normal_draws(42, 10, 3)[..]);
    assert_ne!(draws[0], draws[1]);
    // 150 standard normal values: mean near 0 and variance near 1 (about 5 standard errors).
    let all: Vec<f64> = draws.iter().flatten().copied().collect();
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let variance =
        all.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (all.len() - 1) as f64;
    assert!(mean.abs() < 0.4, "{mean}");
    assert!((variance - 1.0).abs() < 0.5, "{variance}");
}

/// The chi-square quantile function against closed forms and published percentiles: two degrees
/// of freedom invert `1 - exp(-x/2)`, and the one-degree-of-freedom 95th and 99th percentiles are
/// the squares of the normal's 97.5th and 99.5th.
#[test]
fn the_chi_square_quantile_inverts_the_cdf_at_closed_forms_and_known_percentiles() {
    let chi_square_quantile =
        |p: f64, df: usize| mantra_model::chi_square::quantile(p, df).unwrap();
    for p in [0.025, 0.5, 0.9, 0.975, 0.999] {
        let expected = -2.0 * math::ln(1.0_f64 - p);
        assert!(
            close(chi_square_quantile(p, 2), expected, 1e-12),
            "df 2 at {p}"
        );
    }
    assert!(close(
        chi_square_quantile(0.95, 1),
        3.841458820694124,
        1e-12
    ));
    assert!(close(
        chi_square_quantile(0.99, 1),
        6.634896601021213,
        1e-12
    ));
    // A large degree of freedom needs the bracket to grow past its first guess.
    assert!(close(chi_square_quantile(0.5, 100), 99.33411, 1e-6));
    // A quantile is increasing in its probability.
    assert!(chi_square_quantile(0.9, 5) < chi_square_quantile(0.95, 5));
}
