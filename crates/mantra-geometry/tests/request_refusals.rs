//! A geometry request is refused before any work where it cannot be served: a request whose
//! weak-direction count or profile-probe settings are not usable, and the information kinds
//! `analyze_geometry` does not consume (the mixture's adaptive observed Hessian, the first-order
//! Fisher-Rao law, the occasion/group variance-component information), each naming the kind.
//! Every adaptive kind names the objective it differentiates, the mixture's included.

use mantra_geometry::profile_probes::ProfileProbeRequest;
use mantra_geometry::{analyze_geometry, objective_approximation, GeometryRequest};
use mantra_information::first_order_marginal::FirstOrderInformationVariant;
use mantra_information::InformationKind;
use mantra_model::{GridFactor, MarginalApproximation, RuntimePolicy};
use std::num::NonZeroUsize;

fn read(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn refusal(kind: InformationKind) -> String {
    let package =
        mantra_model::load_model_package(&read("fixtures/one_compartment_oral.model.json"))
            .unwrap()
            .package;
    let events =
        mantra_data::load_event_document(&read("fixtures/one_compartment_oral.events.json"))
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&events).unwrap();
    analyze_geometry(
        &package,
        &population,
        &RuntimePolicy::default(),
        &GeometryRequest {
            information_kind: kind,
            ..GeometryRequest::default()
        },
    )
    .expect_err("the kind is not consumed")
    .to_string()
}

#[test]
fn analyze_geometry_names_each_information_kind_it_does_not_consume() {
    let three = NonZeroUsize::new(3).unwrap();
    for (kind, expected) in [
        (
            InformationKind::PopulationMixtureAgqNllObservedHessian {
                nodes_per_dimension: three,
                grid_factor: GridFactor::default(),
                anchor: mantra_model::GridAnchor::default(),
            },
            "does not consume PopulationMixtureAgqNllObservedHessian",
        ),
        (
            InformationKind::FirstOrderFisherRao {
                variant: FirstOrderInformationVariant::Full,
                linearization: Default::default(),
            },
            "does not consume FirstOrderFisherRao",
        ),
        (
            InformationKind::VarianceComponentExpectedInformationLogCholesky,
            "does not support VarianceComponentExpectedInformationLogCholesky",
        ),
        (
            InformationKind::PopulationExpectedCurvatureNllObservedHessian,
            "does not consume PopulationExpectedCurvatureNllObservedHessian",
        ),
        (
            InformationKind::LaplaceExpectedScoreInformation,
            "does not consume LaplaceExpectedScoreInformation",
        ),
        (
            InformationKind::PriorMomentGaussianFisherRao {
                variant: FirstOrderInformationVariant::Full,
                points_per_dimension: 3,
            },
            "does not consume PriorMomentGaussianFisherRao",
        ),
    ] {
        let message = refusal(kind);
        assert!(message.contains(expected), "{kind:?}: {message}");
    }
}

#[test]
fn the_mixture_s_adaptive_kind_differentiates_its_own_adaptive_objective() {
    let three = NonZeroUsize::new(3).unwrap();
    let expected = MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: three,
        grid_factor: GridFactor::default(),
        anchor: mantra_model::GridAnchor::default(),
    };
    assert_eq!(
        objective_approximation(InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension: three,
            grid_factor: GridFactor::default(),
            anchor: mantra_model::GridAnchor::default(),
        }),
        expected
    );
    assert_eq!(
        objective_approximation(InformationKind::PopulationLaplaceNllObservedHessian),
        MarginalApproximation::LaplaceContinuous
    );
    assert_eq!(
        objective_approximation(InformationKind::PopulationExpectedCurvatureNllObservedHessian),
        MarginalApproximation::LaplaceExpectedCurvatureContinuous
    );
}

#[test]
fn an_unusable_request_is_refused_by_the_setting_it_names() {
    let message = GeometryRequest {
        weak_direction_count: 0,
        ..GeometryRequest::default()
    }
    .validate()
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("weak_direction_count must be positive"),
        "{message}"
    );

    for (field, probes) in [
        (
            "gradient_tolerance",
            ProfileProbeRequest {
                gradient_tolerance: 0.0,
                ..ProfileProbeRequest::default()
            },
        ),
        (
            "finite_difference_step",
            ProfileProbeRequest {
                finite_difference_step: f64::NAN,
                ..ProfileProbeRequest::default()
            },
        ),
    ] {
        let message = GeometryRequest {
            profile_probes: Some(probes),
            ..GeometryRequest::default()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(
            message.contains(&format!(
                "profile_probes: {field} must be positive and finite"
            )),
            "{message}"
        );
    }
    assert!(GeometryRequest {
        profile_probes: Some(ProfileProbeRequest::default()),
        ..GeometryRequest::default()
    }
    .validate()
    .is_ok());
}

#[test]
fn an_unusable_curvature_request_is_refused_by_the_setting_it_names() {
    use mantra_geometry::curvature::{CurvatureRequest, MetricRegularization};
    let base = CurvatureRequest::default();
    let cases: Vec<(CurvatureRequest, &str)> = vec![
        (
            CurvatureRequest {
                metric_derivative_step: 0.0,
                ..base.clone()
            },
            "curvature.metric_derivative_step must be positive and finite",
        ),
        (
            CurvatureRequest {
                stability_tolerance: f64::INFINITY,
                ..base.clone()
            },
            "curvature.stability_tolerance must be positive and finite",
        ),
        (
            CurvatureRequest {
                stability_absolute_floor: -1.0,
                ..base.clone()
            },
            "curvature.stability_absolute_floor must be positive and finite",
        ),
        (
            CurvatureRequest {
                refinement_factor: 1.0,
                ..base.clone()
            },
            "curvature.refinement_factor must be finite and greater than 1",
        ),
        (
            CurvatureRequest {
                direction_count: 0,
                ..base.clone()
            },
            "curvature.direction_count must be positive",
        ),
        (
            CurvatureRequest {
                geodesic_information_distance: Some(f64::NAN),
                ..base.clone()
            },
            "curvature.geodesic_information_distance must be positive and finite",
        ),
        (
            CurvatureRequest {
                max_path_samples: 1,
                ..base.clone()
            },
            "max_path_samples >= 2",
        ),
        (
            CurvatureRequest {
                geodesic_integration_steps: 0,
                ..base.clone()
            },
            "curvature.geodesic_integration_steps must be positive",
        ),
        (
            CurvatureRequest {
                regularization: MetricRegularization::Ridge { lambda: 0.0 },
                ..base.clone()
            },
            "curvature ridge lambda must be positive and finite",
        ),
    ];
    for (request, expected) in cases {
        // Through the geometry request, which validates its curvature section.
        let message = GeometryRequest {
            curvature: Some(request),
            ..GeometryRequest::default()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(message.contains(expected), "{expected}: {message}");
    }
    assert!(CurvatureRequest {
        geodesic_information_distance: None,
        regularization: MetricRegularization::Ridge { lambda: 1e-6 },
        ..base
    }
    .validate()
    .is_ok());
}
