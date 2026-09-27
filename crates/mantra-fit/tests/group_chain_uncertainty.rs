//! Issue #81 axis 1 item D1: multi-tier group-hub parameter-uncertainty reporting
//! (`mantra_fit::group_chain_uncertainty::estimate_group_chain_parameter_uncertainty`), the
//! sibling of `group_uncertainty.rs`'s own round-trip test for a genuine `group_chain` tree.
//! Reuses `group_chain_fit.rs`'s own model/population fixtures via `#[path]` rather than
//! duplicating them.

#[path = "group_chain_fit.rs"]
mod chain_fit;

use mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental;
use mantra_fit::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use mantra_fit::uncertainty::{DofvQualificationPolicy, DrawConstruction, UncertaintyDrawRequest};
use mantra_model::load_model_package;
use serde_json::json;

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

#[test]
fn connection_aware_draws_are_rejected_by_name() {
    let request = GroupChainParameterUncertaintyRequest {
        draws: Some(UncertaintyDrawRequest {
            construction: DrawConstruction::ConnectionAware,
            seed: 1,
            count: 5,
            metric_derivative_step: 1e-3,
            maximum_failure_fraction: 0.2,
            quantile_probabilities: vec![],
        }),
        ..GroupChainParameterUncertaintyRequest::default()
    };
    let error = request
        .validate()
        .expect_err("ConnectionAware must be rejected");
    assert!(error.to_string().contains("ConnectionAware"), "{error}");
}
