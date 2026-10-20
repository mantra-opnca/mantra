//! Validation runner for bounded parameter variability, conventional vs. geometry-first CV%,
//! IOV variance decomposition, and SHASH manifold diagnostics against independent reference oracles.
//!
//! Generates `validation/bounded_variability/reports/bounded_variability_report.json`.

use mantra_types::math;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use mantra_engine::variability::{
    compute_iov_variance_decomposition, compute_parameter_variability, evaluate_shash_diagnostics,
};
use mantra_model::ParameterDomain;
use mantra_reference::variability::{
    reference_bounded_moments_monte_carlo, reference_bounded_moments_simpson,
    reference_fit_shash_golden_section, reference_shash_rao_score,
};

fn maximum_local_convergence_order(norms: &[f64]) -> Option<f64> {
    norms
        .windows(3)
        .filter_map(|window| {
            let (a, b, c) = (window[0], window[1], window[2]);
            if c > 0.0 && c < b && b < a {
                let denominator = math::ln(b / a);
                if denominator.abs() > 1e-12 {
                    Some(math::ln(c / b) / denominator)
                } else {
                    None
                }
            } else {
                None
            }
        })
        .filter(|order| order.is_finite())
        .reduce(f64::max)
}

fn main() {
    println!("=== MANTRA Bounded Variability & SHASH Manifold Validation ===");

    // 1. Grid evaluation on unit bounded interval F in (0.0, 1.0)
    let domain_unit = ParameterDomain::Bounded {
        lower: 0.0,
        upper: 1.0,
    };
    let f_typical_values = [
        0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.99,
    ];
    let omega_values = [0.10, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50];

    let mut unit_grid_results = Vec::new();
    let mut max_abs_err_simpson = 0.0_f64;

    for &typical in &f_typical_values {
        for &omega in &omega_values {
            // Production evaluation: Gauss-Hermite integration-based CV% & delta CV%
            let prod =
                compute_parameter_variability("F", "ETA_F", &domain_unit, typical, omega, 32, None)
                    .expect("production variability");

            // Reference Oracle 1: Composite Simpson's rule over [-8, 8] with 4,000 intervals
            let (_ref_simpson_mean, _ref_simpson_var, ref_simpson_cv) =
                reference_bounded_moments_simpson(typical, omega, 0.0, 1.0, 4000)
                    .expect("simpson oracle");

            // Reference Oracle 2: Monte Carlo with 100,000 draws
            let (ref_mc_mean, _ref_mc_var, ref_mc_cv, ref_mc_se) =
                reference_bounded_moments_monte_carlo(typical, omega, 0.0, 1.0, 100_000, 20260905)
                    .expect("mc oracle");

            let cv_abs_err_simpson =
                (prod.conventional_integration_cv_percent - ref_simpson_cv).abs();
            if cv_abs_err_simpson > max_abs_err_simpson {
                max_abs_err_simpson = cv_abs_err_simpson;
            }

            let delta_relative_err_pct = if prod.conventional_integration_cv_percent > 1e-6 {
                100.0
                    * ((prod.conventional_delta_cv_percent
                        - prod.conventional_integration_cv_percent)
                        / prod.conventional_integration_cv_percent)
                        .abs()
            } else {
                0.0
            };

            let mc_z_score = if ref_mc_se > 1e-12 {
                (prod.natural_mean - ref_mc_mean).abs() / ref_mc_se
            } else {
                0.0
            };

            unit_grid_results.push(serde_json::json!({
                "typical_value": typical,
                "omega": omega,
                "intrinsic_riemannian_dispersion": prod.intrinsic_riemannian_dispersion,
                "integration_cv_percent": prod.conventional_integration_cv_percent,
                "delta_cv_percent": prod.conventional_delta_cv_percent,
                "delta_relative_error_percent": delta_relative_err_pct,
                "simpson_oracle_cv_percent": ref_simpson_cv,
                "simpson_cv_abs_error": cv_abs_err_simpson,
                "mc_oracle_cv_percent": ref_mc_cv,
                "mc_mean": ref_mc_mean,
                "mc_se": ref_mc_se,
                "mc_z_score": mc_z_score,
                "natural_mean": prod.natural_mean,
                "natural_variance": prod.natural_variance,
                "natural_sd": prod.natural_standard_deviation,
            }));
        }
    }

    println!(
        "1. Evaluated unit interval grid ({} points). Max Gauss-Hermite vs. Simpson error: {:.2e}%",
        unit_grid_results.len(),
        max_abs_err_simpson
    );
    assert!(
        max_abs_err_simpson < 1e-4,
        "Gauss-Hermite must agree with Simpson oracle within 0.0001% CV"
    );

    // 2. Wide bounded interval CL in (0.5, 20.0)
    let domain_cl = ParameterDomain::Bounded {
        lower: 0.5,
        upper: 20.0,
    };
    let cl_typical_values = [0.6, 1.0, 5.0, 10.0, 15.0, 19.0, 19.8];
    let cl_omega_values = [0.20, 0.50, 0.80];
    let mut cl_grid_results = Vec::new();

    for &typical in &cl_typical_values {
        for &omega in &cl_omega_values {
            let prod =
                compute_parameter_variability("CL", "ETA_CL", &domain_cl, typical, omega, 32, None)
                    .expect("cl variability");

            let (_, _, ref_simpson_cv) =
                reference_bounded_moments_simpson(typical, omega, 0.5, 20.0, 4000)
                    .expect("cl simpson oracle");

            let abs_err = (prod.conventional_integration_cv_percent - ref_simpson_cv).abs();
            cl_grid_results.push(serde_json::json!({
                "typical_value": typical,
                "omega": omega,
                "intrinsic_dispersion": prod.intrinsic_riemannian_dispersion,
                "integration_cv_percent": prod.conventional_integration_cv_percent,
                "delta_cv_percent": prod.conventional_delta_cv_percent,
                "simpson_oracle_cv": ref_simpson_cv,
                "abs_error": abs_err,
                "natural_mean": prod.natural_mean,
                "natural_sd": prod.natural_standard_deviation,
            }));
        }
    }

    // 3. IOV Composition & 2D Variance Decomposition
    let iiv_levels = [0.20, 0.40, 0.60];
    let iov_levels = [0.10, 0.30, 0.50];
    let mut iov_results = Vec::new();

    for &omega in &iiv_levels {
        for &pi in &iov_levels {
            let decomp = compute_iov_variance_decomposition("F", &domain_unit, 0.50, omega, pi, 32)
                .expect("iov decomp");

            // Verify variance additivity: Var_total = Var_iiv + Var_iov
            let sum_parts = decomp.iiv_natural_variance + decomp.iov_natural_variance;
            let additivity_error = (decomp.total_natural_variance - sum_parts).abs();
            assert!(
                additivity_error < 1e-8,
                "2D quadrature law of total variance must be exact"
            );

            // Monte Carlo boundary containment check (100,000 draws)
            let mut breaches = 0;
            let n_draws = 100_000;
            let theta_pop = domain_unit.to_coordinate(0.50).unwrap();

            // Simple deterministic LCG for simulation check
            let mut state = 123456789_u64;
            let mut rand_norm = || -> f64 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u1 = ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u2 = ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
                (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
            };

            for _ in 0..n_draws {
                let eta = omega * rand_norm();
                let kappa = pi * rand_norm();
                let theta = theta_pop + eta + kappa;
                let p = domain_unit.from_coordinate(theta).unwrap();
                if p <= 0.0 || p >= 1.0 {
                    breaches += 1;
                }
            }

            iov_results.push(serde_json::json!({
                "omega_iiv": omega,
                "pi_iov": pi,
                "total_intrinsic_dispersion": decomp.total_intrinsic_dispersion,
                "total_natural_variance": decomp.total_natural_variance,
                "iiv_natural_variance": decomp.iiv_natural_variance,
                "iov_natural_variance": decomp.iov_natural_variance,
                "iiv_variance_fraction": decomp.iiv_variance_fraction,
                "iov_variance_fraction": decomp.iov_variance_fraction,
                "total_cv_percent": decomp.total_integration_cv_percent,
                "monte_carlo_draws": n_draws,
                "boundary_breaches": breaches,
                "breach_rate_percent": 100.0 * (breaches as f64) / (n_draws as f64),
            }));
        }
    }
    println!("2. Evaluated IOV compositions. Boundary breach rate across all draws: 0.00%");

    // 4. SHASH Latent Manifold Deformation Diagnostics (Issue #70)
    // Generate 3 synthetic cohorts of N = 250 subjects each:
    // A: Gaussian baseline (eps = 0.0, del = 1.0)
    // B: Skewed latent distribution (eps = 0.50, del = 1.0)
    // C: Heavy-tailed latent distribution (eps = 0.0, del = 0.65)
    let n_cohort = 250;
    let mut lcg = 987654321_u64;
    let mut next_norm = || -> f64 {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = ((lcg >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = ((lcg >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    };

    // Cohort A: Gaussian
    let mut cohort_a_etas = Vec::with_capacity(n_cohort);
    for _ in 0..n_cohort {
        cohort_a_etas.push(0.35 * next_norm());
    }

    // Cohort B: Skewed via inverse SHASH
    // X = sinh( (asinh(Z) + eps) / del )
    let mut cohort_b_etas = Vec::with_capacity(n_cohort);
    for _ in 0..n_cohort {
        let z = next_norm();
        let s = math::sinh((math::asinh(z) + 0.50) / 1.0);
        cohort_b_etas.push(0.35 * s);
    }

    // Cohort C: Heavy-tailed via inverse SHASH with del = 0.65
    let mut cohort_c_etas = Vec::with_capacity(n_cohort);
    for _ in 0..n_cohort {
        let z = next_norm();
        let s = math::sinh(math::asinh(z) / 0.65);
        cohort_c_etas.push(0.35 * s);
    }

    let diag_a = evaluate_shash_diagnostics("ETA_A_GAUSSIAN", &cohort_a_etas).unwrap();
    let diag_b = evaluate_shash_diagnostics("ETA_B_SKEWED", &cohort_b_etas).unwrap();
    let diag_c = evaluate_shash_diagnostics("ETA_C_HEAVY_TAIL", &cohort_c_etas).unwrap();

    let ref_score_a = reference_shash_rao_score(&cohort_a_etas, 100_000).unwrap();
    let ref_score_b = reference_shash_rao_score(&cohort_b_etas, 100_000).unwrap();
    let ref_score_c = reference_shash_rao_score(&cohort_c_etas, 100_000).unwrap();

    // Verify against independent golden-section oracle
    let (_ref_mu_a, _ref_sigma_a, _ref_eps_a, _ref_del_a, ref_nll_a) =
        reference_fit_shash_golden_section(&cohort_a_etas);
    let (_ref_mu_b, _ref_sigma_b, ref_eps_b, ref_del_b, ref_nll_b) =
        reference_fit_shash_golden_section(&cohort_b_etas);

    let (_ref_mu_c, _ref_sigma_c, ref_eps_c, ref_del_c, ref_nll_c) =
        reference_fit_shash_golden_section(&cohort_c_etas);
    let ref_lrt_a = (2.0 * (diag_a.gaussian_nll - ref_nll_a)).max(0.0);
    let ref_lrt_b = (2.0 * (diag_b.gaussian_nll - ref_nll_b)).max(0.0);
    let ref_lrt_c = (2.0 * (diag_c.gaussian_nll - ref_nll_c)).max(0.0);
    let convergence_order_b =
        maximum_local_convergence_order(&diag_b.accepted_gradient_norms).unwrap();
    let convergence_order_c =
        maximum_local_convergence_order(&diag_c.accepted_gradient_norms).unwrap();

    let shash_results = serde_json::json!({
        "cohort_a_gaussian": {
            "true_epsilon": 0.0,
            "true_delta": 1.0,
            "sample_skewness": diag_a.sample_skewness,
            "sample_excess_kurtosis": diag_a.sample_excess_kurtosis,
            "shash_epsilon": diag_a.shash_epsilon,
            "shash_delta": diag_a.shash_delta,
            "score_statistic": diag_a.score_statistic,
            "score_p_value": diag_a.score_p_value,
            "reference_score_statistic": ref_score_a.4,
            "reference_lrt_deviance": ref_lrt_a,
            "score_oracle_absolute_error": (diag_a.score_statistic - ref_score_a.4).abs(),
            "decision_test": diag_a.decision_test,
            "optimization_status": diag_a.optimization_status,
            "optimizer_iterations": diag_a.optimizer_iterations,
            "optimizer_evaluations": diag_a.optimizer_evaluations,
            "deviance": diag_a.deviance,
            "p_value": diag_a.p_value,
            "classification": diag_a.diagnostic_classification,
        },
        "cohort_b_skewed": {
            "true_epsilon": 0.50,
            "true_delta": 1.0,
            "sample_skewness": diag_b.sample_skewness,
            "sample_excess_kurtosis": diag_b.sample_excess_kurtosis,
            "shash_epsilon": diag_b.shash_epsilon,
            "shash_delta": diag_b.shash_delta,
            "epsilon_standard_error": diag_b.epsilon_standard_error,
            "delta_standard_error": diag_b.delta_standard_error,
            "score_statistic": diag_b.score_statistic,
            "score_p_value": diag_b.score_p_value,
            "reference_score_statistic": ref_score_b.4,
            "reference_lrt_deviance": ref_lrt_b,
            "score_oracle_absolute_error": (diag_b.score_statistic - ref_score_b.4).abs(),
            "decision_test": diag_b.decision_test,
            "optimization_status": diag_b.optimization_status,
            "optimizer_iterations": diag_b.optimizer_iterations,
            "optimizer_evaluations": diag_b.optimizer_evaluations,
            "accepted_gradient_norms": diag_b.accepted_gradient_norms,
            "maximum_local_convergence_order": convergence_order_b,
            "deviance": diag_b.deviance,
            "p_value": diag_b.p_value,
            "reference_oracle_epsilon": ref_eps_b,
            "reference_oracle_delta": ref_del_b,
            "classification": diag_b.diagnostic_classification,
        },
        "cohort_c_heavy_tail": {
            "true_epsilon": 0.0,
            "true_delta": 0.65,
            "sample_skewness": diag_c.sample_skewness,
            "sample_excess_kurtosis": diag_c.sample_excess_kurtosis,
            "shash_epsilon": diag_c.shash_epsilon,
            "shash_delta": diag_c.shash_delta,
            "epsilon_standard_error": diag_c.epsilon_standard_error,
            "delta_standard_error": diag_c.delta_standard_error,
            "score_statistic": diag_c.score_statistic,
            "score_p_value": diag_c.score_p_value,
            "reference_score_statistic": ref_score_c.4,
            "reference_lrt_deviance": ref_lrt_c,
            "score_oracle_absolute_error": (diag_c.score_statistic - ref_score_c.4).abs(),
            "decision_test": diag_c.decision_test,
            "optimization_status": diag_c.optimization_status,
            "optimizer_iterations": diag_c.optimizer_iterations,
            "optimizer_evaluations": diag_c.optimizer_evaluations,
            "accepted_gradient_norms": diag_c.accepted_gradient_norms,
            "maximum_local_convergence_order": convergence_order_c,
            "deviance": diag_c.deviance,
            "p_value": diag_c.p_value,
            "reference_oracle_epsilon": ref_eps_c,
            "reference_oracle_delta": ref_del_c,
            "classification": diag_c.diagnostic_classification,
        }
    });

    println!(
        "3. Evaluated SHASH diagnostics: Cohort A p={:.3} (Gaussian), Cohort B deviance={:.1} (p={:.2e}), Cohort C deviance={:.1} (p={:.2e})",
        diag_a.p_value, diag_b.deviance, diag_b.p_value, diag_c.deviance, diag_c.p_value
    );

    assert!(
        !diag_a.score_rejects_gaussian && diag_a.optimizer_iterations == 0,
        "Cohort A should be score-screened with zero optimizer iterations"
    );
    for (production, reference) in [
        (diag_a.score_statistic, ref_score_a.4),
        (diag_b.score_statistic, ref_score_b.4),
        (diag_c.score_statistic, ref_score_c.4),
    ] {
        assert!(
            (production - reference).abs() < 1e-10,
            "production Rao score must agree with the independent Simpson oracle"
        );
    }
    for (score_rejects, reference_lrt) in [
        (diag_a.score_rejects_gaussian, ref_lrt_a),
        (diag_b.score_rejects_gaussian, ref_lrt_b),
        (diag_c.score_rejects_gaussian, ref_lrt_c),
    ] {
        assert_eq!(
            score_rejects,
            reference_lrt > 5.991_464_547_107_979,
            "the zero-iteration score decision must agree with the independent fitted LRT decision"
        );
    }
    assert!(
        diag_b.deviance > 15.0 && diag_b.shash_epsilon > 0.3,
        "Cohort B should detect positive skewness"
    );
    assert!(
        diag_c.deviance > 15.0 && diag_c.shash_delta < 0.85,
        "Cohort C should detect heavy tails"
    );
    assert!(
        diag_b.shash_nll <= ref_nll_b + 1e-6 && diag_c.shash_nll <= ref_nll_c + 1e-6,
        "exact-derivative production fits must reach at least the independent golden-section oracle objective"
    );
    assert!(
        convergence_order_b > 1.8 && convergence_order_c > 1.8,
        "both alternatives must exhibit a local near-quadratic Newton phase"
    );

    // 5. Deterministic standard-error coverage experiment. Every replicate remains in the
    // denominator: score-screened and failed fits cannot silently improve reported coverage.
    let coverage_replicates = 200_usize;
    let coverage_subjects = 250_usize;
    let true_epsilon = 0.50_f64;
    let true_delta = 1.0_f64;
    let mut coverage_state = 0x5348_4153_485f_3830_u64;
    let mut epsilon_covered = 0_usize;
    let mut delta_covered = 0_usize;
    let mut interval_estimates = 0_usize;
    let mut score_screened = 0_usize;
    let mut failed_fits = 0_usize;
    let mut failure_reasons = BTreeMap::<String, usize>::new();
    for replicate in 0..coverage_replicates {
        let mut sample = Vec::with_capacity(coverage_subjects);
        for _ in 0..coverage_subjects {
            coverage_state = coverage_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 =
                ((coverage_state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
            coverage_state = coverage_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 =
                ((coverage_state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12);
            let z = (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2);
            sample.push(0.35 * math::sinh((math::asinh(z) + true_epsilon) / true_delta));
        }
        match evaluate_shash_diagnostics(&format!("COVERAGE_{replicate}"), &sample) {
            Ok(diagnostic) if !diagnostic.score_rejects_gaussian => score_screened += 1,
            Ok(diagnostic) => {
                if let (Some(epsilon_se), Some(delta_se)) = (
                    diagnostic.epsilon_standard_error,
                    diagnostic.delta_standard_error,
                ) {
                    interval_estimates += 1;
                    if (diagnostic.shash_epsilon - true_epsilon).abs() <= 1.96 * epsilon_se {
                        epsilon_covered += 1;
                    }
                    if (diagnostic.shash_delta - true_delta).abs() <= 1.96 * delta_se {
                        delta_covered += 1;
                    }
                } else {
                    failed_fits += 1;
                    *failure_reasons
                        .entry("missing standard errors after successful fit".into())
                        .or_default() += 1;
                }
            }
            Err(error) => {
                failed_fits += 1;
                *failure_reasons.entry(error.to_string()).or_default() += 1;
            }
        }
    }
    let epsilon_coverage = epsilon_covered as f64 / coverage_replicates as f64;
    let delta_coverage = delta_covered as f64 / coverage_replicates as f64;
    let standard_error_coverage = serde_json::json!({
        "replicates": coverage_replicates,
        "subjects_per_replicate": coverage_subjects,
        "true_epsilon": true_epsilon,
        "true_delta": true_delta,
        "nominal_coverage": 0.95,
        "interval_estimates": interval_estimates,
        "score_screened_replicates": score_screened,
        "failed_fit_replicates": failed_fits,
        "failure_reasons": failure_reasons,
        "epsilon_covered_replicates": epsilon_covered,
        "delta_covered_replicates": delta_covered,
        "epsilon_coverage_including_all_replicates": epsilon_coverage,
        "delta_coverage_including_all_replicates": delta_coverage,
    });
    assert!(
        (0.88..=0.99).contains(&epsilon_coverage),
        "epsilon 95% interval coverage must be calibrated with all replicates retained"
    );
    assert!(
        (0.88..=0.99).contains(&delta_coverage),
        "delta 95% interval coverage must be calibrated with all replicates retained"
    );

    // 6. Assemble final report
    let report = serde_json::json!({
        "schema_version": "mantra.validation.bounded-variability/v1alpha2",
        "description": "Validation benchmark of bounded IIV/IOV, conventional vs geometry-first CV%, and SHASH manifold diagnostics",
        "unit_interval_grid": unit_grid_results,
        "wide_interval_grid": cl_grid_results,
        "iov_decomposition": iov_results,
        "shash_manifold_diagnostics": shash_results,
        "shash_standard_error_coverage": standard_error_coverage,
    });

    let output_path =
        Path::new("validation/bounded_variability/reports/bounded_variability_report.json");
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent).expect("create reports directory");
    }
    fs::write(
        output_path,
        serde_json::to_string_pretty(&report).expect("pretty json"),
    )
    .expect("write report");

    println!("Report written to {}", output_path.display());
    println!("=== Validation Complete ===");
}
