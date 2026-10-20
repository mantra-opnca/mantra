//! The dOFV assessment's reference distribution and statistic, and the plan an uncertainty report
//! is built on, each against a closed form or a recompilation done here.

use super::support::*;
use crate::uncertainty::{
    chi_square_cdf, compile_fitted_plan, d_ofv_qualification, DofvQualificationPolicy,
};
use crate::*;
use mantra_model::{ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::math;
use mantra_types::SemanticId;

/// The chi-square CDF against closed forms: `1 - exp(-x/2)` for two degrees of freedom,
/// `1 - exp(-x/2) (1 + x/2)` for four, and the textbook percentiles of one degree of freedom. The
/// series and the continued fraction (`x < k/2 + 1` or not) both meet a closed form.
#[test]
fn the_chi_square_cdf_matches_its_closed_forms_on_both_sides_of_the_series_switch() {
    for x in [0.1_f64, 1.0, 3.0, 5.0, 12.0, 40.0] {
        let two = 1.0 - math::exp(-x / 2.0);
        assert!((chi_square_cdf(x, 2) - two).abs() < 1e-13, "df 2 at {x}");
        let four = 1.0 - math::exp(-x / 2.0) * (1.0 + x / 2.0);
        assert!((chi_square_cdf(x, 4) - four).abs() < 1e-13, "df 4 at {x}");
    }
    // The 95th and 99th percentiles of the chi-square with one degree of freedom.
    assert!((chi_square_cdf(3.841458820694124, 1) - 0.95).abs() < 1e-12);
    assert!((chi_square_cdf(6.634896601021213, 1) - 0.99).abs() < 1e-12);
    // Outside the support, and far into the tail.
    assert_eq!(chi_square_cdf(0.0, 3), 0.0);
    assert_eq!(chi_square_cdf(-2.0, 3), 0.0);
    assert!((chi_square_cdf(2000.0, 3) - 1.0).abs() < 1e-15);
}

/// The statistic of a dOFV sample is the largest amount by which the chi-square CDF exceeds the
/// empirical one, taken at the left limit of each jump; the allowance is the one-sided DKW band
/// `sqrt(ln(1/alpha) / (2 n))`.
#[test]
fn the_dofv_qualification_compares_the_chi_square_cdf_with_the_empirical_one() {
    let policy = DofvQualificationPolicy { alpha: 0.01 };
    // Two draws, 6.0 and 0.2 (ordered 0.2, 6.0), two degrees of freedom:
    // F(0.2) - 0/2 = 0.0952 and F(6.0) - 1/2 = 0.4502.
    let qualification = d_ofv_qualification(&[6.0, 0.2], 2, &policy, 1, 3);
    let expected_excess = (1.0 - math::exp(-3.0_f64) - 0.5).max(1.0 - math::exp(-0.1_f64));
    let allowance = (math::ln(100.0_f64) / 4.0).sqrt();
    assert_eq!(qualification.degrees_of_freedom, 2);
    assert_eq!(qualification.evaluated_draws, 2);
    let excess = qualification
        .maximum_chi_square_cdf_excess_over_empirical
        .unwrap();
    assert!((excess - expected_excess).abs() < 1e-13, "{excess}");
    assert!((qualification.one_sided_dkw_allowance.unwrap() - allowance).abs() < 1e-13);
    assert!(qualification.cdf_adequate);
    assert_eq!(qualification.below_fitted_objective, 1);
    assert_eq!(qualification.unconverged_draws, 3);

    // The test is one-sided. A sample whose dOFV is far larger than a chi-square's (the empirical
    // CDF well below it) exceeds the band; one piled at zero (empirical CDF above it everywhere)
    // has no excess at all and is not rejected by this test.
    let too_large = d_ofv_qualification(&[50.0; 40], 2, &policy, 0, 0);
    assert!(!too_large.cdf_adequate);
    let excess = too_large
        .maximum_chi_square_cdf_excess_over_empirical
        .unwrap();
    assert!(
        (excess - (1.0 - math::exp(-25.0_f64))).abs() < 1e-13,
        "{excess}"
    );
    assert!(excess > too_large.one_sided_dkw_allowance.unwrap());
    let too_small = d_ofv_qualification(&[0.0; 40], 2, &policy, 0, 0);
    assert_eq!(
        too_small.maximum_chi_square_cdf_excess_over_empirical,
        Some(0.0)
    );
    assert!(too_small.cdf_adequate);

    // No evaluated draw is no assessment, which is not adequate.
    let empty = d_ofv_qualification(&[], 2, &policy, 0, 2);
    assert_eq!(empty.evaluated_draws, 0);
    assert_eq!(empty.maximum_chi_square_cdf_excess_over_empirical, None);
    assert_eq!(empty.one_sided_dkw_allowance, None);
    assert!(!empty.cdf_adequate);
    assert_eq!(empty.unconverged_draws, 2);
}

fn package_of(model: &ScientificModel) -> ModelPackage {
    mantra_model::load_model_package(
        &serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

/// The plan a report is built on is the fitted model, hashed as the fitted package, with the
/// source package's own hash kept apart; a held parameter stays held in it.
#[test]
fn the_fitted_plan_is_the_fit_recompiled_with_both_hashes_and_the_hold_reapplied() {
    let population = truth_population();
    let config = FitConfig {
        max_iterations: 2,
        ..FitConfig::default()
    };
    let source = perturbed_initial_model_with_held_eta_cl();
    let package = package_of(&source.model);
    let fit = fit_fisher(&source, &population, &RuntimePolicy::default(), &config).unwrap();
    assert!(fit.held.is_some());
    let (source_hash, fitted_hash, plan) =
        compile_fitted_plan(&package, &fit, &population).unwrap();
    assert_eq!(source_hash, package.semantic_hash().unwrap());
    assert_eq!(fitted_hash, package_of(&fit.model).semantic_hash().unwrap());
    // The fit moved something, so the two hashes differ.
    assert_ne!(source_hash, fitted_hash);
    for (id, value) in plan.fixed_parameter_values() {
        let fitted = fit
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value;
        assert_eq!(value, fitted, "{id}");
    }
    assert_eq!(
        plan.omega[1][1],
        fit.model.random_effects[0].covariance[1][1]
    );
    // The held effect is still held in the recompiled plan, at its declared variance.
    assert_eq!(plan.omega_free_dimension(), 1);
    assert_eq!(plan.omega[0][0], source.omega[0][0]);

    // A fit that does not belong to the package is refused before anything is built.
    let mut renamed = package.clone();
    renamed.scientific_model.id = SemanticId("another-model".into());
    assert!(compile_fitted_plan(&renamed, &fit, &population).is_err());
}
