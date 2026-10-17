//! The eta-only metric field on a two-class `population_mixture` plan with fitted mixing weights:
//! its observed curvature is the class-marginalized one with the weight coordinate appended, its
//! expected-information metric is declared as the Monte Carlo score estimator it is, and the
//! weights have a natural point, a Jacobian and an inverse like every other parameter.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_fit::geometric_uncertainty::{
    ExperimentalMetricKind, NaturalParameterKind, ParameterDerivation, PopulationMetricField,
};
use mantra_fit::FixedEffectMetric;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use serde_json::json;
use support::two_class_mixture_model;

fn plan() -> ExecutableModelPlan {
    two_class_mixture_model(2.5, 7.0, json!({"kind": "fit", "initial": [0.4, 0.6]}))
}

fn field<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a mantra_data::SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: ExperimentalMetricKind,
) -> PopulationMetricField<'a> {
    PopulationMetricField::new(plan, population, policy, kind, 1e-4, 1e-6).unwrap()
}

#[test]
fn a_mixtures_expected_block_product_is_declared_as_the_monte_carlo_score_estimator() {
    let (plan, population, policy) = (
        plan(),
        support::truth_population(3),
        RuntimePolicy::default(),
    );
    let field = field(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ExpectedBlockProduct,
    );
    // No eta=0 expected FIM exists for a class marginal, so the fixed block is not switched.
    assert_eq!(
        field.fixed_block().unwrap(),
        FixedEffectMetric::EtaZeroExpected
    );
    let provenance = field.provenance().unwrap();
    assert!(
        provenance.expectation.starts_with(
            "blockwise Monte Carlo score-outer-product expected information (issue #175)"
        ),
        "{}",
        provenance.expectation
    );
    assert!(provenance
        .expectation
        .contains("mixture_weight_bhhh_metric"));
    assert!(provenance
        .chart
        .contains("mixture weight simplex additive-log-ratio"));
    assert!(provenance
        .block_treatment
        .contains("(if MixtureWeights::Fit) the mixture weight simplex"));
    assert_eq!(
        provenance.objective,
        "none: optimization-style metric evaluated around a LaplaceContinuous fit"
    );
}

/// The expected-information metric of a fitted mixture is a score outer product over simulated
/// replicates, block diagonal across fixed, residual, Omega and the weight simplex: symmetric,
/// with a nonnegative diagonal, no information carried across blocks, and a weight entry the
/// observed-data estimator informs.
#[test]
fn a_mixtures_expected_block_product_is_block_diagonal_with_a_weight_block() {
    let (plan, population, policy) = (
        plan(),
        support::truth_population(3),
        RuntimePolicy::default(),
    );
    let field = field(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ExpectedBlockProduct,
    );
    let coordinates = field.coordinates().unwrap();
    let values = field.metric_values_at(&coordinates).unwrap();
    let n = coordinates.len();
    assert_eq!(values.len(), n);
    let weight = n - 1;
    assert!(values[weight][weight] > 0.0, "{}", values[weight][weight]);
    for i in 0..n {
        assert!(values[i][i] >= 0.0, "diagonal {i}");
        for j in 0..i {
            assert!(
                (values[i][j] - values[j][i]).abs()
                    <= 1e-9 * values[i][i].max(values[j][j]).max(1.0),
                "({i}, {j})"
            );
        }
        // The weight block is its own: no information is carried between it and the others.
        if i != weight {
            assert_eq!(values[i][weight], 0.0, "({i}, weight)");
        }
    }
}

/// The observed Hessian of a fitted mixture is the Hessian of its objective in the field's
/// chart, weight coordinate last. Second differences of `laplace_nll_at` check the class-typical
/// clearances, the weight coordinate and the cross term between them.
#[test]
fn a_mixtures_observed_hessian_carries_the_weight_coordinate_and_its_cross_terms() {
    let (plan, population, policy) = (
        plan(),
        support::truth_population(3),
        RuntimePolicy::default(),
    );
    let field = field(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let coordinates = field.coordinates().unwrap();
    let names = field.parameter_names().unwrap();
    assert_eq!(names.len(), coordinates.len());
    assert_eq!(names.last().unwrap(), "mixture_weight_phi_0");
    let values = field.metric_values_at(&coordinates).unwrap();
    assert_eq!(values.len(), coordinates.len());

    let weight = coordinates.len() - 1;
    let step = 1e-3;
    let at = |moves: &[(usize, f64)]| {
        let mut point = coordinates.clone();
        for (index, amount) in moves {
            point[*index] += amount * step;
        }
        field.laplace_nll_at(&point).unwrap()
    };
    let centre = at(&[]);
    for (i, j) in [
        (0, 0),
        (1, 1),
        (weight, weight),
        (0, weight),
        (1, weight),
        (0, 1),
    ] {
        let expected = if i == j {
            (at(&[(i, 1.0)]) - 2.0 * centre + at(&[(i, -1.0)])) / (step * step)
        } else {
            (at(&[(i, 1.0), (j, 1.0)]) - at(&[(i, 1.0), (j, -1.0)]) - at(&[(i, -1.0), (j, 1.0)])
                + at(&[(i, -1.0), (j, -1.0)]))
                / (4.0 * step * step)
        };
        let scale = expected.abs().max(1.0);
        assert!(
            (values[i][j] - expected).abs() <= 2e-3 * scale,
            "({i}, {j}) {}: {} vs {expected}",
            names[i],
            values[i][j]
        );
        assert_eq!(values[i][j], values[j][i], "({i}, {j}) symmetry");
    }
}

#[test]
fn the_mixing_weights_have_a_natural_point_a_jacobian_and_an_inverse() {
    let (plan, population, policy) = (
        plan(),
        support::truth_population(3),
        RuntimePolicy::default(),
    );
    let field = field(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let coordinates = field.coordinates().unwrap();
    let point = field.parameter_point_at(&coordinates).unwrap();
    let descriptors = field.natural_parameter_descriptors().unwrap();
    // Two classes: two natural probabilities, one coordinate (the last class is the reference).
    let weights: Vec<_> = descriptors
        .iter()
        .enumerate()
        .filter(|(_, d)| d.kind == NaturalParameterKind::MixtureWeight)
        .collect();
    assert_eq!(weights.len(), 2);
    assert_eq!(weights[0].1.derivation, ParameterDerivation::Independent);
    assert!(matches!(
        &weights[1].1.derivation,
        ParameterDerivation::MixtureWeightReference { .. }
    ));
    for (_, descriptor) in &weights {
        assert_eq!(descriptor.chart, "additive_log_ratio_probability_simplex");
        assert_eq!(
            (descriptor.lower_bound, descriptor.upper_bound),
            (Some(0.0), Some(1.0))
        );
    }
    // The natural weights are the declared 0.4 / 0.6, summing to one.
    let (first, second) = (weights[0].0, weights[1].0);
    assert!((point.natural_values[first] - 0.4).abs() < 1e-12);
    assert!((point.natural_values[second] - 0.6).abs() < 1e-12);
    // Their Jacobian column is the derivative of the natural weights in the one coordinate: with
    // w1 = 1 / (1 + exp(-phi)) the derivatives are w1 (1 - w1) and -w1 (1 - w1), both in the
    // weight coordinate's column.
    let column = coordinates.len() - 1;
    let slope = 0.4 * 0.6;
    assert!((point.natural_jacobian[first][column].abs() - slope).abs() < 1e-12);
    assert!((point.natural_jacobian[second][column].abs() - slope).abs() < 1e-12);
    assert!(
        (point.natural_jacobian[first][column] + point.natural_jacobian[second][column]).abs()
            < 1e-12
    );
    // And the inverse map returns the coordinates, which are not read off the plan again.
    let back = field
        .coordinates_from_natural_values(&point.natural_values)
        .unwrap();
    assert_eq!(back.len(), coordinates.len());
    for (a, b) in back.iter().zip(&coordinates) {
        assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "{a} vs {b}");
    }
}
