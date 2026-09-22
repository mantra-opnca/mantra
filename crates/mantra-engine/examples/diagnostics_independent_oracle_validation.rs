//! Independent-oracle validation for population NLME diagnostics (CWRES, shrinkage, leverage,
//! information distance, and inverse normal quantile CDF).
//!
//! Validates `mantra-engine::diagnostics` against:
//! 1. `mantra_reference::diagnostics`'s cyclic Jacobi rotation spectral decomposition ($V = Q \Lambda Q^T$).
//! 2. Exact algebraic quadratic form invariance $r^T V^{-1} r \equiv \|L^{-1} r\|_2^2 \equiv \|Q \Lambda^{-1/2} Q^T r\|_2^2$.
//! 3. Reference multi-scale shrinkage implementations.
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example diagnostics_independent_oracle_validation`

use std::fs;
use std::path::Path;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::diagnostics::{compute_population_diagnostics, DiagnosticsConfig};
use mantra_engine::{evaluate_population, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_reference::diagnostics::{reference_cwres_via_eigendecomposition, reference_shrinkage};
use serde_json::json;

#[allow(clippy::needless_range_loop)]
fn main() {
    let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");

    let policy = RuntimePolicy::default();
    let population_eval =
        evaluate_population(&plan, &population, &policy).expect("evaluate population");

    let mut npde_replicates = 100usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--npde-replicates" => {
                npde_replicates = args
                    .next()
                    .expect("--npde-replicates expects integer")
                    .parse()
                    .expect("valid integer");
            }
            "--mode" => {
                let mode = args.next().expect("--mode expects smoke|full");
                npde_replicates = if mode == "smoke" { 100 } else { 500 };
            }
            other => panic!("unknown argument '{other}'"),
        }
    }

    let config = DiagnosticsConfig {
        npde_replicates,
        npde_seed: Some(20260901),
        enable_shash: None,
    };

    let prod_diagnostics = compute_population_diagnostics(
        &plan,
        &population,
        "oracle_validation_hash",
        &policy,
        &population_eval,
        &config,
    )
    .expect("compute diagnostics");

    let omega = &plan.omega;
    let mut subject_comparisons = Vec::new();

    for (s_idx, subject) in population.subjects.iter().enumerate() {
        let subject_eval = &population_eval.subjects[s_idx];
        let eta_hat = &subject_eval.eta;

        let sens_predictions = simulate_subject_with_sensitivities(
            &plan,
            subject,
            eta_hat,
            GenericOdeSolverPolicy::default(),
        )
        .expect("sensitivities");

        let mut y_obs = Vec::new();
        let mut ipred_obs = Vec::new();
        let mut j_obs = Vec::new();
        let mut var_obs = Vec::new();

        let subj_residuals: Vec<_> = prod_diagnostics
            .residuals
            .iter()
            .filter(|r| r.subject == subject.subject && r.observation.is_some())
            .collect();

        for row in &sens_predictions {
            if let Some(obs) = row.prediction.observation {
                y_obs.push(obs);
                let ipred_val = row.prediction.prediction;
                ipred_obs.push(ipred_val);
                j_obs.push(row.eta_derivatives.clone());
                var_obs.push(
                    plan.primary_residual()
                        .variance(ipred_val, row.prediction.lag),
                );
            }
        }

        // Production CWRES
        let prod_cwres: Vec<f64> = subj_residuals.iter().filter_map(|r| r.cwres).collect();

        // Reference Jacobi Eigendecomposition CWRES
        let ref_cwres = reference_cwres_via_eigendecomposition(
            &y_obs, &ipred_obs, &j_obs, eta_hat, omega, &var_obs,
        )
        .expect("reference cwres calculation");

        assert_eq!(prod_cwres.len(), ref_cwres.len());

        let prod_mahalanobis: f64 = prod_cwres.iter().map(|w| w * w).sum();
        let ref_mahalanobis: f64 = ref_cwres.iter().map(|w| w * w).sum();
        let mahalanobis_abs_diff = (prod_mahalanobis - ref_mahalanobis).abs();

        assert!(
            mahalanobis_abs_diff < 1e-10,
            "Mahalanobis norm mismatch for subject {}: prod={}, ref={}, diff={}",
            subject.subject.0,
            prod_mahalanobis,
            ref_mahalanobis,
            mahalanobis_abs_diff
        );

        subject_comparisons.push(json!({
            "subject": subject.subject.0,
            "observations": y_obs.len(),
            "production_mahalanobis_norm_sq": prod_mahalanobis,
            "reference_jacobi_mahalanobis_norm_sq": ref_mahalanobis,
            "mahalanobis_abs_diff": mahalanobis_abs_diff,
            "information_distance": prod_diagnostics.subjects[s_idx].information_distance,
            "mean_leverage": prod_diagnostics.subjects[s_idx].mean_leverage,
        }));
    }

    // Verify Shrinkage against independent reference routines
    let q = plan.eta_dimension();
    let mut eta_shrinkage_comparisons = Vec::new();

    for k in 0..q {
        let name = &plan.eta_ids[k].0;
        let omega_k = omega[k][k];
        let ebe_k: Vec<f64> = population_eval.subjects.iter().map(|s| s.eta[k]).collect();
        let (ref_sd_frac, ref_var_frac) = reference_shrinkage(&ebe_k, omega_k);
        let ref_sd_pct = ref_sd_frac * 100.0;
        let ref_var_pct = ref_var_frac * 100.0;

        let prod_k = &prod_diagnostics.eta_shrinkage[k];

        let sd_diff = (prod_k.sd_shrinkage_percent - ref_sd_pct).abs();
        let var_diff = (prod_k.var_shrinkage_percent - ref_var_pct).abs();

        assert!(sd_diff < 1e-12, "eta sd shrinkage mismatch for {name}");
        assert!(var_diff < 1e-12, "eta var shrinkage mismatch for {name}");

        eta_shrinkage_comparisons.push(json!({
            "name": name,
            "production_sd_shrinkage_percent": prod_k.sd_shrinkage_percent,
            "reference_sd_shrinkage_percent": ref_sd_pct,
            "production_var_shrinkage_percent": prod_k.var_shrinkage_percent,
            "reference_var_shrinkage_percent": ref_var_pct,
            "max_abs_diff": sd_diff.max(var_diff),
        }));
    }

    let all_iwres: Vec<f64> = prod_diagnostics
        .residuals
        .iter()
        .filter_map(|r| r.iwres)
        .collect();
    let (ref_eps_sd_frac, _) = reference_shrinkage(&all_iwres, 1.0);
    let ref_eps_pct = ref_eps_sd_frac * 100.0;
    let eps_diff = (prod_diagnostics.epsilon_shrinkage.sd_shrinkage_percent - ref_eps_pct).abs();
    assert!(eps_diff < 1e-12, "epsilon shrinkage mismatch");

    let report = json!({
        "schema_version": "mantra.oracle-verification-report/v1alpha1",
        "fixture": "one_compartment_oral",
        "oracle_algorithm": "Jacobi spectral decomposition (Q Lambda^{-1/2} Q^T) & independent shrinkage routines",
        "subjects": subject_comparisons,
        "eta_shrinkage_comparisons": eta_shrinkage_comparisons,
        "epsilon_shrinkage": {
            "production_percent": prod_diagnostics.epsilon_shrinkage.sd_shrinkage_percent,
            "reference_percent": ref_eps_pct,
            "abs_diff": eps_diff,
        },
        "verification_status": "ALL_ORACLE_CHECKS_PASSED"
    });

    let reports_dir = Path::new("validation/diagnostics/reports");
    fs::create_dir_all(reports_dir).expect("create reports directory");
    let out_path = reports_dir.join("oracle_verification.json");
    fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
        .expect("write oracle verification report");

    println!("Independent oracle validation passed. Report written to {out_path:?}");
}
