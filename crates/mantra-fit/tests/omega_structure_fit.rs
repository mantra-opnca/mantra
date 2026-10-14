//! Issue #34: a declared block-diagonal Omega is what every production optimizer fits. The
//! structural zeros stay exactly zero through the chart, the metric, the trust region and the
//! fitted model it writes back. The unstructured control, which starts at the same diagonal
//! numbers, estimates the covariances, so an optimizer that ignored the declaration fails here.

use mantra_data::SegmentedPopulation;
use mantra_fit::{fit_with_optimizer, FitConfig, LatentCoordinates, OptimizerKind};
use mantra_model::{
    load_model_package, CovarianceStructure, ModelPackage, RuntimePolicy, SemanticId,
};

fn package() -> ModelPackage {
    load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
}

fn population() -> SegmentedPopulation {
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../validation/basic/fixtures/simple_population.events.json"
    ))
    .unwrap()
    .document;
    mantra_data::compile_event_document(&document).unwrap()
}

/// `ETA_CL` and `ETA_V` in one group, `ETA_KA` alone: one free covariance, two structural zeros.
fn structured() -> ModelPackage {
    let mut package = package();
    package.scientific_model.random_effects[0].structure =
        Some(CovarianceStructure::BlockDiagonal {
            blocks: vec![
                vec![SemanticId("ETA_CL".into()), SemanticId("ETA_V".into())],
                vec![SemanticId("ETA_KA".into())],
            ],
        });
    package
}

const STRUCTURAL: [(usize, usize); 2] = [(2, 0), (2, 1)];

fn configurations() -> Vec<(String, OptimizerKind, FitConfig)> {
    let config = FitConfig {
        max_iterations: 4,
        ..FitConfig::default()
    };
    let mut out: Vec<(String, OptimizerKind, FitConfig)> = [
        OptimizerKind::Rtr,
        OptimizerKind::Rbfgs,
        OptimizerKind::Fisher,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Euclidean,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::JointSimultaneous,
    ]
    .into_iter()
    .map(|kind| (format!("{kind:?}"), kind, config.clone()))
    .collect();
    out.push((
        "JointSimultaneous non-centered".into(),
        OptimizerKind::JointSimultaneous,
        FitConfig {
            latent_coordinates: LatentCoordinates::NonCentered,
            ..config
        },
    ));
    out
}

#[test]
fn every_optimizer_keeps_a_declared_structural_zero_exactly_zero() {
    let plan = structured().compile().unwrap();
    assert_eq!(plan.omega_coordinate_dimension(), 4);
    let population = population();
    let policy = RuntimePolicy::default();
    for (name, kind, config) in configurations() {
        let result = fit_with_optimizer(kind, &plan, &population, &policy, &config)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let block = &result.model.random_effects[0];
        assert!(block.structure.is_some(), "{name}: the structure is kept");
        let covariance = &block.covariance;
        for (i, j) in STRUCTURAL {
            assert_eq!(covariance[i][j], 0.0, "{name}: Omega[{i}][{j}]");
            assert_eq!(covariance[j][i], 0.0, "{name}: Omega[{j}][{i}]");
            if let Some(lower) = &block.covariance_cholesky {
                assert_eq!(lower[i][j], 0.0, "{name}: L[{i}][{j}]");
            }
        }
        assert_ne!(
            covariance[1][0], 0.0,
            "{name}: the within-group covariance is estimated"
        );
        // The fitted model is a model the structure still describes.
        result.model.compile().unwrap();
    }
}

#[test]
fn without_the_declaration_the_same_numbers_are_estimated_covariances() {
    let plan = package().compile().unwrap();
    assert_eq!(plan.omega_coordinate_dimension(), 6);
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population(),
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 4,
            ..FitConfig::default()
        },
    )
    .unwrap();
    let covariance = &result.model.random_effects[0].covariance;
    assert!(
        STRUCTURAL.iter().any(|&(i, j)| covariance[i][j] != 0.0),
        "an unstructured block estimates every covariance: {covariance:?}"
    );
}
