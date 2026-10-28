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
    };
    assert_eq!(
        objective_approximation(InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension: three,
            grid_factor: GridFactor::default(),
        }),
        expected
    );
    assert_eq!(
        objective_approximation(InformationKind::PopulationLaplaceNllObservedHessian),
        MarginalApproximation::LaplaceContinuous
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
