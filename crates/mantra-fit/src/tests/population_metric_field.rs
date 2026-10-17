//! The eta-only metric field (`PopulationMetricField`): the observed-curvature kinds against
//! differences of the objective they differentiate, the names it reports under, the natural and
//! coordinate maps, and what it refuses.

use super::support::*;
use crate::geometric_uncertainty::{
    ExperimentalMetricKind, NaturalParameterKind, ParameterDerivation, PopulationMetricField,
};
use mantra_model::{
    ExecutableModelPlan, MarginalApproximation, ParameterDomain, RuntimePolicy, ScientificModel,
};
use mantra_types::MantraError;

fn field<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a mantra_data::SegmentedPopulation,
    policy: &'a RuntimePolicy,
    approximation: MarginalApproximation,
    kind: ExperimentalMetricKind,
) -> PopulationMetricField<'a> {
    PopulationMetricField::new_with_approximation(
        model,
        population,
        policy,
        approximation,
        kind,
        1e-4,
        1e-6,
    )
    .unwrap()
}

/// The Hessian of `objective` by central differences at `coordinates`: second differences on the
/// diagonal and the four-point mixed difference off it.
#[allow(clippy::needless_range_loop)]
fn finite_difference_hessian(
    objective: &dyn Fn(&[f64]) -> f64,
    coordinates: &[f64],
    step: f64,
) -> Vec<Vec<f64>> {
    let n = coordinates.len();
    let at = |moves: &[(usize, f64)]| {
        let mut point = coordinates.to_vec();
        for (index, amount) in moves {
            point[*index] += amount * step;
        }
        objective(&point)
    };
    let centre = at(&[]);
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        hessian[i][i] = (at(&[(i, 1.0)]) - 2.0 * centre + at(&[(i, -1.0)])) / (step * step);
        for j in 0..i {
            let value = (at(&[(i, 1.0), (j, 1.0)])
                - at(&[(i, 1.0), (j, -1.0)])
                - at(&[(i, -1.0), (j, 1.0)])
                + at(&[(i, -1.0), (j, -1.0)]))
                / (4.0 * step * step);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    hessian
}

fn assert_matrices_agree(label: &str, got: &[Vec<f64>], expected: &[Vec<f64>]) {
    let scale = expected
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (got_row, expected_row)) in got.iter().zip(expected).enumerate() {
        for (j, (a, b)) in got_row.iter().zip(expected_row).enumerate() {
            assert!(
                (a - b).abs() <= 2e-4 * scale + 1e-7,
                "{label}[{i}][{j}]: {a} vs {b} (scale {scale})"
            );
        }
    }
}

/// The observed-Hessian kind is the Hessian of the objective the field itself evaluates, in the
/// field's own `[fixed; residual; omega]` chart. The reference is second differences of that
/// objective, which share no derivative code with the implicit-function-theorem closure.
#[test]
fn the_observed_laplace_hessian_is_the_finite_difference_hessian_of_the_laplace_objective() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let field = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let coordinates = field.coordinates().unwrap();
    assert_eq!(coordinates.len(), 2 + 1 + 3);
    let expected = finite_difference_hessian(
        &|point| field.laplace_nll_at(point).unwrap(),
        &coordinates,
        1e-3,
    );
    assert_matrices_agree(
        "observed Laplace Hessian",
        &field.metric_values_at(&coordinates).unwrap(),
        &expected,
    );
}

/// Under a multi-node request the same kind is the adaptive Gauss-Hermite Hessian, named so, and
/// differentiates the adaptive objective (not the Laplace one), which differs from it at this
/// point.
#[test]
fn a_multi_node_request_turns_the_observed_hessian_into_the_adaptive_one() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let approximation = MarginalApproximation::from_nodes(3).unwrap();
    let adaptive = field(
        &model,
        &population,
        &policy,
        approximation,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let laplace = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    assert_eq!(adaptive.marginal_approximation(), approximation);
    assert_eq!(
        laplace.marginal_approximation(),
        MarginalApproximation::LaplaceContinuous
    );
    assert_eq!(
        adaptive.operator_label(),
        "full observed adaptive Gauss-Hermite Hessian"
    );
    assert_eq!(laplace.operator_label(), "full observed Laplace Hessian");

    let provenance = adaptive.provenance().unwrap();
    assert_eq!(provenance.kind, ExperimentalMetricKind::ObservedAgqHessian);
    assert!(
        provenance
            .objective
            .starts_with("AdaptiveGaussHermiteContinuous (")
            && provenance.objective.ends_with("9 nodes per subject)"),
        "{}",
        provenance.objective
    );
    assert!(provenance
        .expectation
        .starts_with("none: realized-data observed Hessian of the adaptive Gauss-Hermite"));
    assert!(provenance
        .random_effect_treatment
        .starts_with(&provenance.objective));
    assert_eq!(
        provenance.block_treatment,
        "full dense cross-block curvature"
    );
    assert_eq!(
        laplace.provenance().unwrap().kind,
        ExperimentalMetricKind::ObservedLaplaceHessian
    );
    assert_eq!(laplace.provenance().unwrap().objective, "LaplaceContinuous");

    let coordinates = adaptive.coordinates().unwrap();
    let expected = finite_difference_hessian(
        &|point| adaptive.laplace_nll_at(point).unwrap(),
        &coordinates,
        1e-3,
    );
    let got = adaptive.metric_values_at(&coordinates).unwrap();
    assert_matrices_agree("observed adaptive Hessian", &got, &expected);
    // It is not the Laplace curvature under another name.
    let laplace_values = laplace.metric_values_at(&coordinates).unwrap();
    let largest_difference = got
        .iter()
        .flatten()
        .zip(laplace_values.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(largest_difference > 1e-4, "{largest_difference}");
}

/// One node is the Laplace term, so the single-node request is the Laplace field, not an
/// adaptive one.
#[test]
fn a_one_node_request_is_the_laplace_field() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let one = MarginalApproximation::from_nodes(1).unwrap();
    let field = field(
        &model,
        &population,
        &policy,
        one,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    assert_eq!(
        field.marginal_approximation(),
        MarginalApproximation::LaplaceContinuous
    );
    assert_eq!(field.operator_label(), "full observed Laplace Hessian");
}

#[test]
fn the_expected_block_product_names_the_fit_objective_it_is_evaluated_around() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let laplace = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
        ExperimentalMetricKind::ExpectedBlockProduct,
    );
    assert_eq!(
        laplace.operator_label(),
        "expected block-product information"
    );
    assert_eq!(
        laplace.provenance().unwrap().objective,
        "none: optimization-style metric evaluated around a LaplaceContinuous fit"
    );
    let adaptive = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::from_nodes(3).unwrap(),
        ExperimentalMetricKind::ExpectedBlockProduct,
    );
    // The declared expected-information metric does not depend on the objective's resolution,
    // so the kind is kept; only its provenance names the objective of the fit it surrounds.
    assert_eq!(
        adaptive.provenance().unwrap().kind,
        ExperimentalMetricKind::ExpectedBlockProduct
    );
    assert!(adaptive.provenance().unwrap().objective.starts_with(
        "none: optimization-style metric evaluated around a AdaptiveGaussHermiteContinuous ("
    ));
}

#[test]
fn the_eta_only_field_refuses_a_bad_step_ridge_or_coordinate_vector_by_name() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let kind = ExperimentalMetricKind::ObservedLaplaceHessian;
    let build =
        |step, ridge| PopulationMetricField::new(&model, &population, &policy, kind, step, ridge);
    for step in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        match build(step, 1e-6) {
            Err(MantraError::Validation(message)) => assert_eq!(
                message,
                "metric finite-difference step must be finite and positive"
            ),
            other => panic!("step {step}: {:?}", other.err()),
        }
    }
    for ridge in [-1e-6, f64::NAN] {
        match build(1e-4, ridge) {
            Err(MantraError::Validation(message)) => {
                assert_eq!(message, "metric ridge must be finite and nonnegative")
            }
            other => panic!("ridge {ridge}: {:?}", other.err()),
        }
    }
    let field = build(1e-4, 0.0).unwrap();
    match field.apply_coordinates(&[0.0; 5]) {
        Err(MantraError::Validation(message)) => assert_eq!(
            message,
            "population metric coordinate dimension mismatch: expected 6, got 5"
        ),
        other => panic!("{:?}", other.err()),
    }
}

/// A scientific model with the named parameters moved to a domain and value.
fn redomain(
    model: &ExecutableModelPlan,
    edits: &[(&str, ParameterDomain, f64)],
) -> ExecutableModelPlan {
    let mut scientific: ScientificModel = model.model.clone();
    for (id, domain, value) in edits {
        let parameter = scientific
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == *id)
            .unwrap();
        parameter.domain = *domain;
        parameter.value = *value;
    }
    scientific.compile().unwrap()
}

/// The map from coordinates to natural values and its inverse are separate code: the inverse of
/// the reported natural point is the coordinate vector it came from, on every domain a fixed
/// effect and a residual scale can take.
#[test]
fn natural_values_map_back_to_the_coordinates_they_came_from_on_every_domain() {
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let base = perturbed_initial_model();
    let variants: Vec<Vec<(&str, ParameterDomain, f64)>> = vec![
        vec![],
        vec![
            ("CL", ParameterDomain::Real, 3.2),
            (
                "V",
                ParameterDomain::Bounded {
                    lower: 1.0,
                    upper: 60.0,
                },
                24.0,
            ),
            (
                "SIGMA_ADD",
                ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 2.0,
                },
                0.4,
            ),
        ],
        vec![
            ("CL", ParameterDomain::GreaterThan { lower: 1.0 }, 3.2),
            ("V", ParameterDomain::LessThan { upper: 100.0 }, 24.0),
            (
                "SIGMA_ADD",
                ParameterDomain::GreaterThan { lower: 0.1 },
                0.4,
            ),
        ],
        vec![
            ("CL", ParameterDomain::Nonnegative, 3.2),
            ("SIGMA_ADD", ParameterDomain::Nonnegative, 0.4),
        ],
    ];
    for edits in variants {
        let model = redomain(&base, &edits);
        let field = field(
            &model,
            &population,
            &policy,
            MarginalApproximation::LaplaceContinuous,
            ExperimentalMetricKind::ObservedLaplaceHessian,
        );
        let coordinates = field.coordinates().unwrap();
        let point = field.parameter_point_at(&coordinates).unwrap();
        let back = field
            .coordinates_from_natural_values(&point.natural_values)
            .unwrap();
        assert_eq!(back.len(), coordinates.len(), "{edits:?}");
        for (a, b) in back.iter().zip(&coordinates) {
            assert!(
                (a - b).abs() <= 1e-10 * b.abs().max(1.0),
                "{edits:?}: {a} vs {b}"
            );
        }
        // One descriptor per natural value, in the same order, and each stays inside its bounds.
        let descriptors = field.natural_parameter_descriptors().unwrap();
        assert_eq!(descriptors.len(), point.natural_values.len());
        for (descriptor, value) in descriptors.iter().zip(&point.natural_values) {
            assert!(descriptor.lower_bound.is_none_or(|bound| *value > bound));
            assert!(descriptor.upper_bound.is_none_or(|bound| *value < bound));
        }
    }
}

#[test]
fn the_natural_to_coordinate_map_refuses_a_wrong_length_or_a_value_outside_a_domain() {
    let model = perturbed_initial_model();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let field = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let coordinates = field.coordinates().unwrap();
    let natural = field
        .parameter_point_at(&coordinates)
        .unwrap()
        .natural_values;
    assert_eq!(natural.len(), 2 + 1 + 3);
    match field.coordinates_from_natural_values(&natural[..5]) {
        Err(MantraError::Validation(message)) => assert_eq!(
            message,
            "natural parameter dimension mismatch: expected 6, got 5"
        ),
        other => panic!("{:?}", other.err()),
    }
    // The residual scale (third natural value) must stay positive.
    for bad in [0.0, -0.1, f64::NAN] {
        let mut changed = natural.clone();
        changed[2] = bad;
        match field.coordinates_from_natural_values(&changed) {
            Err(MantraError::Validation(message)) => {
                assert_eq!(message, "residual parameter SIGMA_ADD must remain positive")
            }
            other => panic!("{bad}: {:?}", other.err()),
        }
    }
    // A fixed effect on the log chart cannot be non-positive.
    let mut negative = natural.clone();
    negative[0] = -1.0;
    assert!(field.coordinates_from_natural_values(&negative).is_err());
    // An Omega that is not positive definite is refused, not repaired.
    let mut indefinite = natural.clone();
    indefinite[3] = -0.01; // omega_variance[ETA_CL]
    assert!(field.coordinates_from_natural_values(&indefinite).is_err());
}

/// A held effect is reported (it has a natural value) but is not estimated: its descriptor says so
/// with the value it was held at, and it has no coordinate.
#[test]
fn a_held_random_effect_variance_is_reported_held_at_its_declared_value() {
    let model = perturbed_initial_model_with_held_eta_cl();
    let population = truth_population();
    let policy = RuntimePolicy::default();
    let field = field(
        &model,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
        ExperimentalMetricKind::ObservedLaplaceHessian,
    );
    let descriptors = field.natural_parameter_descriptors().unwrap();
    let held: Vec<_> = descriptors
        .iter()
        .filter(|descriptor| descriptor.derivation != ParameterDerivation::Independent)
        .collect();
    assert!(!held.is_empty());
    let variance = descriptors
        .iter()
        .find(|descriptor| descriptor.parameter == "omega_variance[ETA_CL]")
        .unwrap();
    assert_eq!(variance.kind, NaturalParameterKind::OmegaVariance);
    assert_eq!(
        variance.derivation,
        ParameterDerivation::HeldFixed {
            declared_value: model.omega[0][0]
        }
    );
    // V's variance is estimated.
    let other = descriptors
        .iter()
        .find(|descriptor| descriptor.parameter == "omega_variance[ETA_V]")
        .unwrap();
    assert_eq!(other.derivation, ParameterDerivation::Independent);
    // The held variance has a natural value but no coordinate: its Jacobian row is zero.
    let coordinates = field.coordinates().unwrap();
    assert!(coordinates.len() < descriptors.len());
    let point = field.parameter_point_at(&coordinates).unwrap();
    let row = descriptors
        .iter()
        .position(|descriptor| descriptor.parameter == "omega_variance[ETA_CL]")
        .unwrap();
    assert_eq!(point.natural_values[row], model.omega[0][0]);
    assert!(point.natural_jacobian[row]
        .iter()
        .all(|entry| *entry == 0.0));
}
