//! What a fit request says about itself in words and in the rank test of its fixed-effect metric:
//! the spellings each analysis-request enum accepts, the line a non-default stopping policy writes
//! into a report, and the thresholds `FixedEffectMetric::Auto` switches on.

use crate::chart_units::ChartUnit;
use crate::*;
use mantra_types::MantraError;

fn validation_message(error: MantraError) -> String {
    match error {
        MantraError::Validation(message) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn latent_coordinates_parse_by_their_label_and_refuse_anything_else_by_name() {
    assert_eq!(
        "centered".parse::<LatentCoordinates>(),
        Ok(LatentCoordinates::Centered)
    );
    assert_eq!(
        "non-centered".parse::<LatentCoordinates>(),
        Ok(LatentCoordinates::NonCentered)
    );
    assert_eq!(LatentCoordinates::Centered.label(), "centered");
    assert_eq!(LatentCoordinates::NonCentered.label(), "non-centered");
    for state in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
        assert_eq!(state.label().parse::<LatentCoordinates>(), Ok(state));
    }
    assert!(LatentCoordinates::Centered.is_default());
    assert!(!LatentCoordinates::NonCentered.is_default());
    // Not case-folded and not abbreviated: a request names its state exactly.
    assert_eq!(
        "Centered".parse::<LatentCoordinates>(),
        Err("unknown latent coordinates 'Centered': expected centered or non-centered".to_string())
    );
    assert!("noncentered".parse::<LatentCoordinates>().is_err());
}

#[test]
fn fixed_effect_metric_parses_its_documented_spellings_and_refuses_anything_else_by_name() {
    for spelling in ["eta-zero", "eta-zero-expected", "eta_zero_expected"] {
        assert_eq!(
            spelling.parse::<FixedEffectMetric>().unwrap(),
            FixedEffectMetric::EtaZeroExpected
        );
    }
    for spelling in ["conditional-gauss-newton", "conditional_gauss_newton"] {
        assert_eq!(
            spelling.parse::<FixedEffectMetric>().unwrap(),
            FixedEffectMetric::ConditionalGaussNewton
        );
    }
    assert_eq!(
        "auto".parse::<FixedEffectMetric>().unwrap(),
        FixedEffectMetric::Auto
    );
    assert_eq!(
        validation_message("newton".parse::<FixedEffectMetric>().unwrap_err()),
        "unknown fixed-effect metric 'newton'; expected one of 'eta-zero', \
         'conditional-gauss-newton', 'auto'"
    );
    assert!(FixedEffectMetric::Auto.is_default());
    assert!(!FixedEffectMetric::EtaZeroExpected.is_default());
}

/// The description is what a fit result prints as its metric when a block is not the historical
/// one, so each choice must name what it is and the three must differ.
#[test]
fn each_fixed_effect_metric_describes_the_block_it_assembles() {
    let eta_zero = FixedEffectMetric::EtaZeroExpected.description();
    let conditional = FixedEffectMetric::ConditionalGaussNewton.description();
    let auto = FixedEffectMetric::Auto.description();
    assert_eq!(eta_zero, "individual_expected_fim_at_eta_zero");
    assert!(conditional.starts_with("conditional_gauss_newton at each subject's"));
    assert!(auto.starts_with("auto: individual_expected_fim_at_eta_zero unless numerically"));
    assert!(auto.contains("AUTO_FIXED_EFFECT_METRIC_PIVOT_FLOOR"));
    assert!(auto.ends_with("for the whole block"));
}

#[test]
fn plateau_forms_and_gates_parse_and_resolve_as_declared() {
    for (spelling, expected) in [
        ("historical", PlateauObjective::Historical),
        ("absolute", PlateauObjective::Absolute),
        ("relative", PlateauObjective::Relative),
    ] {
        assert_eq!(spelling.parse::<PlateauObjective>().unwrap(), expected);
    }
    assert_eq!(
        validation_message("scaled".parse::<PlateauObjective>().unwrap_err()),
        "unknown plateau objective form 'scaled'; expected one of 'historical', 'absolute', \
         'relative'"
    );
    // `Historical` reads as the fitter's own form; a declared form replaces it.
    assert_eq!(
        PlateauObjective::Historical.resolve(PlateauObjective::Relative),
        PlateauObjective::Relative
    );
    assert_eq!(
        PlateauObjective::Absolute.resolve(PlateauObjective::Relative),
        PlateauObjective::Absolute
    );
    assert_eq!(
        PlateauObjective::Relative.resolve(PlateauObjective::Absolute),
        PlateauObjective::Relative
    );

    assert_eq!(
        "historical".parse::<PlateauStepGate>().unwrap(),
        PlateauStepGate::Historical
    );
    assert_eq!(
        "none".parse::<PlateauStepGate>().unwrap(),
        PlateauStepGate::Disabled
    );
    assert_eq!(
        "disabled".parse::<PlateauStepGate>().unwrap(),
        PlateauStepGate::Disabled
    );
    assert_eq!(
        "2.5e-7".parse::<PlateauStepGate>().unwrap(),
        PlateauStepGate::Below(2.5e-7)
    );
    assert_eq!(
        validation_message("tight".parse::<PlateauStepGate>().unwrap_err()),
        "unknown plateau step gate 'tight'; expected 'historical', 'none' or a number"
    );
    assert_eq!(
        PlateauStepGate::Historical.bound(),
        Some(DEFAULT_PLATEAU_STEP_GATE)
    );
    assert_eq!(PlateauStepGate::Disabled.bound(), None);
    assert_eq!(PlateauStepGate::Below(3e-4).bound(), Some(3e-4));
}

#[test]
fn a_stopping_policy_describes_exactly_its_non_default_rules() {
    assert_eq!(StoppingPolicy::default().description(), "");
    let policy = StoppingPolicy {
        plateau_objective: PlateauObjective::Relative,
        plateau_step_gate: PlateauStepGate::Disabled,
        acceptance_ratio: Some(0.01),
        radius_min: Some(1e-9),
        radius_max: Some(10.0),
        armijo_c1: Some(0.001),
        armijo_backtrack: Some(0.25),
        armijo_max_trials: Some(7),
        ..StoppingPolicy::default()
    };
    assert_eq!(
        policy.description(),
        "plateau_objective=Relative, plateau_step_gate=Disabled, acceptance_ratio=0.01, \
         radius_min=0.000000001, radius_max=10, armijo_c1=0.001, armijo_backtrack=0.25, \
         armijo_max_trials=7"
    );
    // A single declared rule is the whole line; the rest stay the fitter's own and unmentioned.
    let only_gate = StoppingPolicy {
        plateau_step_gate: PlateauStepGate::Below(1e-9),
        ..StoppingPolicy::default()
    };
    assert_eq!(only_gate.description(), "plateau_step_gate=Below(1e-9)");
}

#[test]
fn the_starting_radius_is_the_historical_one_held_under_a_declared_maximum() {
    let default = StoppingPolicy::default();
    assert_eq!(default.starting_radius(7.0), 7.0);
    // The default maximum never clamps a start.
    assert_eq!(default.starting_radius(1.0e6), 1.0e6);
    let capped = StoppingPolicy {
        radius_max: Some(3.0),
        ..StoppingPolicy::default()
    };
    assert_eq!(capped.starting_radius(7.0), 3.0);
    assert_eq!(capped.starting_radius(2.0), 2.0);
}

#[test]
fn a_conditional_hessian_stop_must_be_finite_and_not_negative() {
    let family = OptimizerFamily::TrustRegion;
    for threshold in [-0.1, f64::NAN, f64::INFINITY] {
        let policy = StoppingPolicy {
            conditional_hessian_stop_below: Some(threshold),
            ..StoppingPolicy::default()
        };
        let message = validation_message(policy.validate_for(family, "fit_rtr").unwrap_err());
        assert!(
            message.contains("conditional_hessian_stop_below")
                && message.contains("must be finite and not negative"),
            "{threshold}: {message}"
        );
    }
    for threshold in [0.0, 0.3] {
        let policy = StoppingPolicy {
            conditional_hessian_stop_below: Some(threshold),
            ..StoppingPolicy::default()
        };
        assert!(policy.validate_for(family, "fit_rtr").is_ok());
    }
}

fn unit_free(count: usize) -> Vec<ChartUnit> {
    vec![ChartUnit::ONE; count]
}

#[test]
fn the_rank_diagnostic_reads_scale_free_ratios_of_the_fixed_block() {
    // No coordinates: nothing is degenerate.
    let empty = fixed_effect_metric_rank_diagnostic(&[], &[]);
    assert_eq!(
        (empty.min_relative_diagonal, empty.min_correlation_pivot),
        (1.0, 1.0)
    );
    assert!(!fixed_effect_metric_is_degenerate(&[], &[]));

    // Independent coordinates, one carrying a quarter of the other's information.
    let diagonal = vec![vec![4.0, 0.0], vec![0.0, 1.0]];
    let reading = fixed_effect_metric_rank_diagnostic(&diagonal, &unit_free(2));
    assert_eq!(reading.min_relative_diagonal, 0.25);
    assert!((reading.min_correlation_pivot - 1.0).abs() < 1e-14);
    assert!(!fixed_effect_metric_is_degenerate(&diagonal, &unit_free(2)));

    // Correlation 0.9: the second pivot is 1 - r^2 = 0.19 whatever the scales.
    for scale in [1.0, 1.0e-6, 1.0e6] {
        let correlated = vec![
            vec![scale * scale, 0.9 * scale * 2.0 * scale],
            vec![0.9 * scale * 2.0 * scale, 4.0 * scale * scale],
        ];
        let reading = fixed_effect_metric_rank_diagnostic(&correlated, &unit_free(2));
        assert!(
            (reading.min_correlation_pivot - 0.19).abs() < 1e-9,
            "scale {scale}: {}",
            reading.min_correlation_pivot
        );
        assert!(!fixed_effect_metric_is_degenerate(
            &correlated,
            &unit_free(2)
        ));
    }

    // Exact collinearity (a block no data direction separates): the correlation matrix has no
    // factor, which reads as a zero pivot and is degenerate.
    let collinear = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
    let reading = fixed_effect_metric_rank_diagnostic(&collinear, &unit_free(2));
    assert_eq!(reading.min_correlation_pivot, 0.0);
    assert!(fixed_effect_metric_is_degenerate(&collinear, &unit_free(2)));

    // A coordinate with essentially no information next to another is degenerate, at the floor.
    let uninformed = vec![vec![1.0, 0.0], vec![0.0, 1.0e-12]];
    assert!(fixed_effect_metric_is_degenerate(
        &uninformed,
        &unit_free(2)
    ));
    let weak = vec![vec![1.0, 0.0], vec![0.0, 1.0e-8]];
    assert!(!fixed_effect_metric_is_degenerate(&weak, &unit_free(2)));
}

#[test]
fn the_rank_diagnostic_reads_a_block_with_no_usable_diagonal_as_degenerate() {
    let all_zero = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let zero = fixed_effect_metric_rank_diagnostic(&all_zero, &unit_free(2));
    assert_eq!(
        (zero.min_relative_diagonal, zero.min_correlation_pivot),
        (0.0, 0.0)
    );
    // One coordinate with no information, or a non-finite entry, is as bad as all of them.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let block = vec![vec![1.0, 0.0], vec![0.0, bad]];
        let reading = fixed_effect_metric_rank_diagnostic(&block, &unit_free(2));
        assert_eq!(
            (reading.min_relative_diagonal, reading.min_correlation_pivot),
            (0.0, 0.0),
            "{bad}"
        );
        assert!(fixed_effect_metric_is_degenerate(&block, &unit_free(2)));
    }
}

/// An entry of a coordinate with no unit of its own (a real-domain fixed effect, as large as the
/// units it is written in make it) is compared with nothing, so it can neither be the weak
/// coordinate nor make another one look weak.
#[test]
fn a_coordinate_with_no_unit_is_not_compared_with_the_others_diagonal_entries() {
    let block = vec![vec![1.0e-30, 0.0], vec![0.0, 1.0]];
    let units = [ChartUnit::OwnEntry, ChartUnit::ONE];
    let reading = fixed_effect_metric_rank_diagnostic(&block, &units);
    assert_eq!(reading.min_relative_diagonal, 1.0);
    assert!(!fixed_effect_metric_is_degenerate(&block, &units));
    // With units for both, the same block is degenerate.
    assert!(fixed_effect_metric_is_degenerate(&block, &unit_free(2)));
}
