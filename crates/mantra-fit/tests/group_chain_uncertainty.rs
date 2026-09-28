//! Issue #81 axis 1 item D1: multi-tier group-hub parameter-uncertainty reporting
//! (`mantra_fit::group_chain_uncertainty::estimate_group_chain_parameter_uncertainty`), the
//! sibling of `group_uncertainty.rs`'s own round-trip test for a genuine `group_chain` tree.
//! Reuses `group_chain_fit.rs`'s own model/population fixtures via `#[path]` rather than
//! duplicating them.

#[path = "group_chain_fit.rs"]
mod chain_fit;

use mantra_fit::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField,
};
use mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental;
use mantra_fit::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use mantra_fit::uncertainty::{DofvQualificationPolicy, DrawConstruction, UncertaintyDrawRequest};
use mantra_model::{load_model_package, ExecutableModelPlan, ResidualEffectBinding, SemanticId};
use serde_json::json;

/// Issue #81 axis 3 phase 5: before this guard, a declared residual-effect binding (even a
/// Subject-level one) passed through this uncertainty metric field silently unapplied rather than
/// erroring, since no engine-level closure/information-module support exists for it here yet.
#[test]
fn new_rejects_a_residual_effect_binding() {
    let mut model = chain_fit::group_chain_model(
        chain_fit::TRUE_CL,
        chain_fit::TRUE_V,
        chain_fit::TRUE_SIGMA_ADD,
        chain_fit::TRUE_OMEGA_VAR,
        chain_fit::TRUE_SIGMA_SITE_VAR,
        Some(chain_fit::TRUE_SIGMA_STUDY_VAR),
    );
    model.residual_effects.push(ResidualEffectBinding {
        id: SemanticId("ROG_SIGMA".into()),
        scale: SemanticId("SIGMA".into()),
        effect: SemanticId("ETA_CL".into()),
    });
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let population = chain_fit::generate_population(1);
    let policy = chain_fit::eta_policy();
    let error = GroupChainMetricField::new(
        &plan,
        &population,
        &policy,
        GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        1e-4,
        1e-6,
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("residual-effect"), "{error}");
}

fn package_for(model: &mantra_model::ExecutableModelPlan) -> mantra_model::ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": model.model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

/// A round trip (fit, then estimate uncertainty) confirms a nonzero, symmetric cross term among
/// the sandwich-derived blocks (omega x sigma_tier_0) survives into the reported metric, and that
/// the qualification/report machinery produces a well-formed report for a genuine 2-tier chain.
#[test]
fn round_trip_reports_uncertainty_with_a_nonzero_cross_term() {
    let population = chain_fit::generate_population(0x81_0081_0081_0D51);
    let start = chain_fit::group_chain_model(
        chain_fit::TRUE_CL,
        chain_fit::TRUE_V,
        chain_fit::TRUE_SIGMA_ADD,
        chain_fit::TRUE_OMEGA_VAR,
        chain_fit::TRUE_SIGMA_SITE_VAR,
        Some(chain_fit::TRUE_SIGMA_STUDY_VAR),
    )
    .compile()
    .unwrap();
    let package = package_for(&start);
    let policy = chain_fit::eta_policy();
    let fit_result = fit_trust_region_group_chain_experimental(
        &start,
        &population,
        &policy,
        &chain_fit::fit_config(),
    )
    .expect("chain fit runs");

    let request = GroupChainParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            construction: DrawConstruction::Affine,
            seed: 7,
            count: 20,
            metric_derivative_step: 1e-3,
            maximum_failure_fraction: 0.2,
            quantile_probabilities: vec![0.025, 0.975],
        }),
        d_ofv: Some(DofvQualificationPolicy::default()),
        ..GroupChainParameterUncertaintyRequest::default()
    };
    let report = estimate_group_chain_parameter_uncertainty(
        &package,
        &fit_result,
        &population,
        &policy,
        &request,
    )
    .expect("uncertainty estimation runs");

    // omega is right after the fixed block; sigma_tier_0 (SITE) follows it -- their cross term
    // must be present and symmetric, mirroring phase C-xi's own round-trip check.
    let p = start.fixed_parameter_ids.len();
    let omega_index = p;
    let sigma_site_index = p + start.omega_coordinate_dimension();
    let a = report.metric.values[omega_index][sigma_site_index];
    let b = report.metric.values[sigma_site_index][omega_index];
    assert!((a - b).abs() < 1e-9, "metric must be symmetric: {a} vs {b}");
    assert_ne!(a, 0.0, "omega x sigma_tier_0 cross term must be nonzero");

    assert_eq!(
        report.parameters.len(),
        report.fitted_point.coordinates.len()
    );
    assert_eq!(report.counts.requested, 20);
    assert!(
        report.counts.successful > 0,
        "at least some draws should succeed"
    );
}

/// The multi-tier sibling of `group_uncertainty.rs`'s own `ConnectionAware` round trip (issue #81
/// axis 1 items A/B/`ConnectionAware` port): a real fit followed by a `ConnectionAware` uncertainty
/// request produces a populated, well-formed report rather than the `Unsupported` rejection this
/// path used to return by name.
#[test]
fn connection_aware_draws_produce_a_populated_report() {
    let population = chain_fit::generate_population(0x81_0081_0081_0D51);
    let start = chain_fit::group_chain_model(
        chain_fit::TRUE_CL,
        chain_fit::TRUE_V,
        chain_fit::TRUE_SIGMA_ADD,
        chain_fit::TRUE_OMEGA_VAR,
        chain_fit::TRUE_SIGMA_SITE_VAR,
        Some(chain_fit::TRUE_SIGMA_STUDY_VAR),
    )
    .compile()
    .unwrap();
    let package = package_for(&start);
    let policy = chain_fit::eta_policy();
    let fit_result = fit_trust_region_group_chain_experimental(
        &start,
        &population,
        &policy,
        &chain_fit::fit_config(),
    )
    .expect("chain fit runs");

    let request = GroupChainParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            construction: DrawConstruction::ConnectionAware,
            seed: 1,
            count: 5,
            metric_derivative_step: 1e-3,
            maximum_failure_fraction: 0.2,
            quantile_probabilities: vec![0.025, 0.975],
        }),
        ..GroupChainParameterUncertaintyRequest::default()
    };
    let report = estimate_group_chain_parameter_uncertainty(
        &package,
        &fit_result,
        &population,
        &policy,
        &request,
    )
    .expect("ConnectionAware uncertainty estimation now runs for a multi-tier chain");

    assert_eq!(report.counts.requested, 5);
    assert!(
        report.counts.successful > 0,
        "at least some ConnectionAware draws should succeed"
    );
    for row in &report.metric.values {
        for value in row {
            assert!(value.is_finite());
        }
    }
}
