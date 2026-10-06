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
use mantra_fit::group_chain_fit::GroupChainFitConfig;
use mantra_fit::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use mantra_fit::uncertainty::{DofvQualificationPolicy, DrawConstruction, UncertaintyDrawRequest};
use mantra_fit::FitConfig;
use mantra_model::{
    load_model_package, ExecutableModelPlan, Expression, ParameterDomain, ParameterRole,
    PopulationParameter, ResidualEffectBinding, SemanticId, Unit,
};
use mantra_types::Status;
use serde_json::json;

/// Issue #81 axis 3 phase 9e: a Subject-level residual-effect binding is now supported end to end
/// (phase 5 only proved it was rejected rather than silently unapplied; phase 9c built the real
/// support).
#[test]
fn new_supports_a_subject_level_residual_effect_binding() {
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
    let field = GroupChainMetricField::new(
        &plan,
        &population,
        &policy,
        GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        1e-4,
        1e-6,
    )
    .expect("a Subject-level residual-effect binding should be supported (issue #81 phase 9e)");
    let coordinates = field.coordinates().unwrap();
    let metric = field.metric_at(&coordinates).unwrap();
    for row in metric.values() {
        for value in row {
            assert!(value.is_finite());
        }
    }
}

/// The provenance has to name the fixed-effect block the metric was actually built from. `BETA`
/// multiplies `ETA_CL` inside the clearance exponent, so the `latent = 0` expected block carries
/// no information on it and the field switches to conditional Gauss-Newton at each unit's joint
/// mode (issue #81 axis 1 item B).
///
/// Fails under: a provenance that says "fixed effects at latent=0" whatever `metric_at` built,
/// which is what it did before issue #231.
#[test]
fn provenance_names_the_fixed_effect_block_the_metric_was_built_from() {
    let kind =
        GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
    let population = chain_fit::generate_population(3);
    let policy = chain_fit::eta_policy();
    let mut model = chain_fit::group_chain_model(
        chain_fit::TRUE_CL,
        chain_fit::TRUE_V,
        chain_fit::TRUE_SIGMA_ADD,
        chain_fit::TRUE_OMEGA_VAR,
        chain_fit::TRUE_SIGMA_SITE_VAR,
        Some(chain_fit::TRUE_SIGMA_STUDY_VAR),
    );

    let plain = model.compile().unwrap();
    let field =
        GroupChainMetricField::new(&plain, &population, &policy, kind, 1e-4, 1e-4, 1e-6).unwrap();
    assert!(!field.fixed_block_is_conditional().unwrap());
    let expectation = field.provenance().unwrap().expectation;
    assert!(
        expectation.contains("fixed effects at latent=0"),
        "{expectation}"
    );

    model.parameters.insert(
        2,
        PopulationParameter {
            id: SemanticId("BETA".into()),
            value: 0.5,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        },
    );
    let Expression::Multiply { args } = &mut model.individual_parameters[0].expression else {
        panic!("CL_i is CL * exp(sum of effects)");
    };
    let Expression::Exp { arg } = &mut args[1] else {
        panic!("CL_i is CL * exp(sum of effects)");
    };
    let Expression::Add { args: effects } = arg.as_mut() else {
        panic!("CL_i is CL * exp(sum of effects)");
    };
    effects.push(Expression::Multiply {
        args: vec![
            Expression::Fixed {
                id: SemanticId("BETA".into()),
            },
            Expression::RandomEffect {
                id: SemanticId("ETA_CL".into()),
            },
        ],
    });
    let scaled = model.compile().unwrap();
    let field =
        GroupChainMetricField::new(&scaled, &population, &policy, kind, 1e-4, 1e-4, 1e-6).unwrap();
    assert!(field.fixed_block_is_conditional().unwrap());
    let expectation = field.provenance().unwrap().expectation;
    assert!(
        expectation.contains("fixed effects by conditional Gauss-Newton"),
        "{expectation}"
    );
    assert!(
        !expectation.contains("fixed effects at latent=0"),
        "{expectation}"
    );
    let metric = field.metric_at(&field.coordinates().unwrap()).unwrap();
    assert!(metric.values()[2][2] > 0.0, "BETA is informed at the modes");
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
#[ignore = "heavy: run with just check-heavy"]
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

/// Issue #81 axis 3 phase 9e: `estimate_group_chain_parameter_uncertainty` now supports a
/// Group-level (second-tier, `KAPPA_STUDY`) residual-effect binding end to end -- the multi-tier
/// sibling of `group_uncertainty.rs`'s own round-trip test, and the harder of the two cases since
/// it exercises the flat cross-tier offset rather than the single-tier one.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn estimates_uncertainty_for_a_group_level_residual_effect_binding_on_the_second_tier() {
    let population = chain_fit::generate_population(1);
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
        effect: SemanticId("KAPPA_STUDY".into()),
    });
    let model: ExecutableModelPlan = model.compile().unwrap();
    assert_eq!(
        model.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(1)
    );
    let package = package_for(&model);
    let policy = chain_fit::eta_policy();
    // This identity-metric MVP fitter is documented as needing many iterations on some cohorts
    // (mirrors `group_chain_fit.rs`'s own `fits_a_group_level_residual_effect_binding_on_the_second_tier`).
    let config = GroupChainFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            ..chain_fit::fit_config().fit
        },
        ..chain_fit::fit_config()
    };
    let fit_result =
        fit_trust_region_group_chain_experimental(&model, &population, &policy, &config)
            .expect("a Group-level residual-effect binding should fit end to end");

    let report = estimate_group_chain_parameter_uncertainty(
        &package,
        &fit_result,
        &population,
        &policy,
        &GroupChainParameterUncertaintyRequest::default(),
    )
    .unwrap();
    // Mirrors `group_chain_fit.rs`'s own "converged or shrank by an order of magnitude"
    // tolerance: an unconverged identity-metric MVP fit still produces a `Warning`-qualified
    // report (the metric/covariance are computed regardless, per `qualified`'s own definition in
    // `group_uncertainty.rs`) rather than an error, so both statuses confirm the report machinery
    // ran end to end for this binding.
    assert!(
        matches!(report.status, Status::Ok | Status::Warning),
        "{:?}",
        report.diagnostics
    );
    let coordinate_covariance = report.coordinate_matrix_summary.covariance.unwrap();
    for (i, row) in coordinate_covariance.iter().enumerate() {
        assert!(
            row[i].is_finite() && row[i] > 0.0,
            "diagonal {i} not positive finite"
        );
    }
}

/// The multi-tier sibling of `group_uncertainty.rs`'s own `ConnectionAware` round trip (issue #81
/// axis 1 items A/B/`ConnectionAware` port): a real fit followed by a `ConnectionAware` uncertainty
/// request produces a populated, well-formed report rather than the `Unsupported` rejection this
/// path used to return by name.
#[test]
#[ignore = "heavy: run with just check-heavy"]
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
    // Fails under: the provenance naming the affine construction whatever was requested, which
    // contradicted `draw_construction` on the line above it in the same report.
    assert_eq!(
        report.provenance.draw_construction,
        Some(DrawConstruction::ConnectionAware)
    );
    let approximation = report.provenance.draw_approximation.as_deref().unwrap();
    assert!(
        approximation.contains("Levi-Civita connection correction"),
        "{approximation}"
    );
    for row in &report.metric.values {
        for value in row {
            assert!(value.is_finite());
        }
    }
}
