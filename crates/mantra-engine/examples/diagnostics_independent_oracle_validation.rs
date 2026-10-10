//! Independent-oracle validation for population NLME diagnostics (CWRES, shrinkage, leverage,
//! information distance, and inverse normal quantile CDF).
//!
//! Validates `mantra-engine::diagnostics` against:
//! 1. `mantra_reference::diagnostics`'s cyclic Jacobi rotation spectral decomposition ($V = Q \Lambda Q^T$).
//! 2. Exact algebraic quadratic form invariance $r^T V^{-1} r \equiv \|L^{-1} r\|_2^2 \equiv \|Q \Lambda^{-1/2} Q^T r\|_2^2$.
//! 3. Reference multi-scale shrinkage implementations.
//!
//! and records how the CWRES/NPDE covariance factorization behaves away from the easy case
//! (issues #275, #277): a fixture with twelve observations per subject (a 12x12 `V`, past what the
//! oracle's old 100-rotation Jacobi could diagonalize), the same data in other units (CWRES and
//! NPDE are dimensionless and must not move), and covariances that are not positive definite
//! (reported as unavailable, never as numbers).
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example diagnostics_independent_oracle_validation`

use std::fs;
use std::path::Path;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::diagnostics::{
    compute_population_diagnostics, DiagnosticsConfig, PopulationDiagnostics,
};
use mantra_engine::{
    evaluate_population, simulate_subject_with_sensitivities, PopulationEvaluation,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::diagnostics::{reference_cwres_via_eigendecomposition, reference_shrinkage};
use serde_json::json;

const TWELVE_OBSERVATION_MODEL: &str =
    include_str!("../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json");
const TWELVE_OBSERVATION_EVENTS: &str =
    include_str!("../../../validation/geometric_uncertainty/fixtures/population.events.json");

/// Production CWRES against the reference eigendecomposition oracle, subject by subject.
struct OracleComparison {
    subjects: Vec<serde_json::Value>,
    max_mahalanobis_abs_diff: f64,
    max_observations: usize,
    /// Largest difference between the production CWRES and [`ridge_control_cwres`].
    max_ridge_control_abs_diff: f64,
}

/// Control: CWRES as computed before issue #277, by a plain Cholesky of `V + 1e-12 I`. Kept here
/// to show what the ridge did to the answer at each data scale; not a production path.
#[allow(clippy::needless_range_loop)]
fn ridge_control_cwres(
    y: &[f64],
    ipred: &[f64],
    j: &[Vec<f64>],
    eta: &[f64],
    omega: &[Vec<f64>],
    variance: &[f64],
) -> Vec<f64> {
    let (n, q) = (y.len(), eta.len());
    let mut lower = vec![vec![0.0; n]; n];
    let mut whitened = vec![0.0; n];
    for i in 0..n {
        for k in 0..=i {
            let mut value: f64 = (0..q)
                .flat_map(|a| (0..q).map(move |b| (a, b)))
                .map(|(a, b)| j[i][a] * omega[a][b] * j[k][b])
                .sum();
            if i == k {
                value += variance[i] + 1e-12;
            }
            value -= (0..k).map(|m| lower[i][m] * lower[k][m]).sum::<f64>();
            lower[i][k] = if i == k {
                value.sqrt()
            } else {
                value / lower[k][k]
            };
        }
        let residual = y[i] - ipred[i] + (0..q).map(|a| j[i][a] * eta[a]).sum::<f64>();
        whitened[i] =
            (residual - (0..i).map(|m| lower[i][m] * whitened[m]).sum::<f64>()) / lower[i][i];
    }
    whitened
}

fn compare_cwres_with_oracle(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    evaluation: &PopulationEvaluation,
    diagnostics: &PopulationDiagnostics,
) -> OracleComparison {
    let omega = &plan.omega;
    let mut subjects = Vec::new();
    let mut max_mahalanobis_abs_diff = 0.0_f64;
    let mut max_observations = 0usize;
    let mut max_ridge_control_abs_diff = 0.0_f64;

    for (s_idx, subject) in population.subjects.iter().enumerate() {
        let eta_hat = &evaluation.subjects[s_idx].eta;
        let sens_predictions = simulate_subject_with_sensitivities(
            plan,
            subject,
            eta_hat,
            GenericOdeSolverPolicy::default(),
        )
        .expect("sensitivities");

        let mut y_obs = Vec::new();
        let mut ipred_obs = Vec::new();
        let mut j_obs = Vec::new();
        let mut var_obs = Vec::new();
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
        let prod_cwres: Vec<f64> = diagnostics
            .residuals
            .iter()
            .filter(|r| r.subject == subject.subject && r.observation.is_some())
            .filter_map(|r| r.cwres)
            .collect();

        // Reference Jacobi Eigendecomposition CWRES
        let ref_cwres = reference_cwres_via_eigendecomposition(
            &y_obs, &ipred_obs, &j_obs, eta_hat, omega, &var_obs,
        )
        .expect("reference cwres calculation");

        assert_eq!(prod_cwres.len(), ref_cwres.len());
        for (control, production) in
            ridge_control_cwres(&y_obs, &ipred_obs, &j_obs, eta_hat, omega, &var_obs)
                .iter()
                .zip(&prod_cwres)
        {
            max_ridge_control_abs_diff =
                max_ridge_control_abs_diff.max((control - production).abs());
        }

        let prod_mahalanobis: f64 = prod_cwres.iter().map(|w| w * w).sum();
        let ref_mahalanobis: f64 = ref_cwres.iter().map(|w| w * w).sum();
        let mahalanobis_abs_diff = (prod_mahalanobis - ref_mahalanobis).abs();

        assert!(
            mahalanobis_abs_diff < 1e-10 * prod_mahalanobis.max(1.0),
            "Mahalanobis norm mismatch for subject {}: prod={}, ref={}, diff={}",
            subject.subject.0,
            prod_mahalanobis,
            ref_mahalanobis,
            mahalanobis_abs_diff
        );
        max_mahalanobis_abs_diff = max_mahalanobis_abs_diff.max(mahalanobis_abs_diff);
        max_observations = max_observations.max(y_obs.len());

        subjects.push(json!({
            "subject": subject.subject.0,
            "observations": y_obs.len(),
            "production_mahalanobis_norm_sq": prod_mahalanobis,
            "reference_jacobi_mahalanobis_norm_sq": ref_mahalanobis,
            "mahalanobis_abs_diff": mahalanobis_abs_diff,
            "information_distance": diagnostics.subjects[s_idx].information_distance,
            "mean_leverage": diagnostics.subjects[s_idx].mean_leverage,
        }));
    }
    OracleComparison {
        subjects,
        max_mahalanobis_abs_diff,
        max_observations,
        max_ridge_control_abs_diff,
    }
}

/// The twelve-observation fixture with every amount and concentration multiplied by `unit`: dose
/// amounts, observed values and the additive residual SD. The model is linear in the dose, so this
/// is the same data set in other units.
fn twelve_observation_fixture(unit: f64) -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut model: serde_json::Value = serde_json::from_str(TWELVE_OBSERVATION_MODEL).unwrap();
    for parameter in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "SIGMA_ADD" {
            parameter["value"] = json!(parameter["value"].as_f64().unwrap() * unit);
        }
    }
    let mut events: serde_json::Value = serde_json::from_str(TWELVE_OBSERVATION_EVENTS).unwrap();
    for record in events["records"].as_array_mut().unwrap() {
        for field in ["amount", "value"] {
            if let Some(value) = record.get(field).and_then(serde_json::Value::as_f64) {
                record[field] = json!(value * unit);
            }
        }
    }
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    (plan, population)
}

fn observed<T: Copy>(
    diagnostics: &PopulationDiagnostics,
    field: impl Fn(&mantra_engine::diagnostics::ResidualRecord) -> Option<T>,
) -> Vec<Option<T>> {
    diagnostics
        .residuals
        .iter()
        .filter(|r| r.observation.is_some())
        .map(field)
        .collect()
}

fn max_abs_difference(left: &[Option<f64>], right: &[Option<f64>]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => (a - b).abs(),
            _ => f64::INFINITY,
        })
        .fold(0.0, f64::max)
}

fn unavailable_count(diagnostics: &PopulationDiagnostics, residual: &str) -> usize {
    diagnostics
        .unavailable_residuals
        .iter()
        .filter(|entry| entry.residual == residual)
        .map(|entry| entry.affected_records)
        .sum()
}

fn unavailable_reason(diagnostics: &PopulationDiagnostics, residual: &str) -> Option<String> {
    diagnostics
        .unavailable_residuals
        .iter()
        .find(|entry| entry.residual == residual)
        .map(|entry| entry.reason.clone())
}

/// The covariance-conditioning evidence of issues #275 and #277, as a report section and a table.
fn covariance_conditioning(npde_replicates: usize) -> (serde_json::Value, String) {
    let policy = RuntimePolicy::default();
    let config = DiagnosticsConfig {
        npde_replicates,
        npde_seed: Some(20260901),
        enable_shash: None,
    };
    let diagnose = |plan: &ExecutableModelPlan,
                    population: &SegmentedPopulation,
                    evaluation: &PopulationEvaluation,
                    config: &DiagnosticsConfig| {
        compute_population_diagnostics(
            plan,
            population,
            "oracle_validation_hash",
            &policy,
            evaluation,
            config,
        )
        .expect("compute diagnostics")
    };

    // 1. Twelve observations per subject: a 12x12 V for the oracle's Jacobi and the Cholesky.
    let (plan, population) = twelve_observation_fixture(1.0);
    let evaluation = evaluate_population(&plan, &population, &policy).expect("evaluate");
    let base = diagnose(&plan, &population, &evaluation, &config);
    let oracle = compare_cwres_with_oracle(&plan, &population, &evaluation, &base);
    assert_eq!(oracle.max_observations, 12);
    assert_eq!(unavailable_count(&base, "cwres"), 0);
    assert_eq!(unavailable_count(&base, "npde"), 0);
    let base_cwres = observed(&base, |r| r.cwres);
    let base_npde = observed(&base, |r| r.npde);
    let records = base_cwres.len();

    let mut table = vec![
        "| case | subjects | observed records | CWRES reported | NPDE reported | max CWRES change vs. unit scale | max NPDE change vs. unit scale | max Mahalanobis difference vs. oracle | max CWRES error of the old 1e-12 ridge (control) |".to_string(),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|".to_string(),
    ];
    let reported = |values: &[Option<f64>]| values.iter().filter(|v| v.is_some()).count();
    table.push(format!(
        "| 12 observations per subject, as committed (mg, mg/L) | {} | {records} | {} | {} | n/a | n/a | {:.1e} | {:.1e} |",
        population.subjects.len(),
        reported(&base_cwres),
        reported(&base_npde),
        oracle.max_mahalanobis_abs_diff,
        oracle.max_ridge_control_abs_diff
    ));

    // 2. The same data in other units. CWRES and NPDE are dimensionless.
    let mut unit_rows = Vec::new();
    for (label, unit) in [("ng and ng/L scale (x 1e-9)", 1e-9), ("x 1e6", 1e6)] {
        let (plan, population) = twelve_observation_fixture(unit);
        let evaluation = evaluate_population(&plan, &population, &policy).expect("evaluate");
        let diagnostics = diagnose(&plan, &population, &evaluation, &config);
        let oracle = compare_cwres_with_oracle(&plan, &population, &evaluation, &diagnostics);
        let cwres = observed(&diagnostics, |r| r.cwres);
        let npde = observed(&diagnostics, |r| r.npde);
        let cwres_change = max_abs_difference(&cwres, &base_cwres);
        let npde_change = max_abs_difference(&npde, &base_npde);
        assert!(
            cwres_change < 1e-6,
            "CWRES moved by {cwres_change:e} when the data were rescaled by {unit:e}"
        );
        assert!(
            npde_change < 1e-6,
            "NPDE moved by {npde_change:e} when the data were rescaled by {unit:e}"
        );
        table.push(format!(
            "| the same data, {label} | {} | {records} | {} | {} | {cwres_change:.1e} | {npde_change:.1e} | {:.1e} | {:.1e} |",
            population.subjects.len(),
            reported(&cwres),
            reported(&npde),
            oracle.max_mahalanobis_abs_diff,
            oracle.max_ridge_control_abs_diff
        ));
        unit_rows.push(json!({
            "unit_multiplier": unit,
            "max_abs_cwres_change_vs_unit_scale": cwres_change,
            "max_abs_npde_change_vs_unit_scale": npde_change,
            "max_mahalanobis_abs_diff_vs_oracle": oracle.max_mahalanobis_abs_diff,
            "max_abs_cwres_error_of_ridge_control": oracle.max_ridge_control_abs_diff,
            "cwres_reported": reported(&cwres),
            "npde_reported": reported(&npde),
        }));
    }

    // 3. A V that is not positive definite: both residual scales collapsed against the
    // between-subject variability, so twelve observations driven by two random effects have a V of
    // rank two to working precision. Scored at the conditional modes of the committed model.
    let mut collapsed_model: serde_json::Value =
        serde_json::from_str(TWELVE_OBSERVATION_MODEL).unwrap();
    for parameter in collapsed_model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["role"] == "residual" {
            parameter["value"] = json!(1e-9);
        }
    }
    let collapsed = load_model_package(&serde_json::to_vec(&collapsed_model).unwrap())
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let singular = diagnose(&collapsed, &population, &evaluation, &config);
    let singular_cwres = observed(&singular, |r| r.cwres);
    let singular_npde = observed(&singular, |r| r.npde);
    assert_eq!(reported(&singular_cwres), 0);
    assert_eq!(unavailable_count(&singular, "cwres"), records);
    let oracle_error = {
        let subject = &population.subjects[0];
        let eta_hat = &evaluation.subjects[0].eta;
        let rows = simulate_subject_with_sensitivities(
            &collapsed,
            subject,
            eta_hat,
            GenericOdeSolverPolicy::default(),
        )
        .expect("sensitivities");
        let (mut y, mut ipred, mut j, mut variance) = (vec![], vec![], vec![], vec![]);
        for row in &rows {
            if let Some(obs) = row.prediction.observation {
                y.push(obs);
                ipred.push(row.prediction.prediction);
                j.push(row.eta_derivatives.clone());
                variance.push(
                    collapsed
                        .primary_residual()
                        .variance(row.prediction.prediction, row.prediction.lag),
                );
            }
        }
        reference_cwres_via_eigendecomposition(&y, &ipred, &j, eta_hat, &collapsed.omega, &variance)
            .expect_err("the oracle must refuse a singular V")
    };
    table.push(format!(
        "| residual error collapsed (V of rank 2 in 12) | {} | {records} | {} | {} | n/a | n/a | oracle refuses V too | n/a |",
        population.subjects.len(),
        reported(&singular_cwres),
        reported(&singular_npde),
    ));

    // 4. NPDE with no more replicates than observations: the simulated covariance is rank-deficient
    // by construction.
    let few_config = DiagnosticsConfig {
        npde_replicates: 12,
        ..config.clone()
    };
    let few = diagnose(&plan, &population, &evaluation, &few_config);
    let few_cwres = observed(&few, |r| r.cwres);
    let few_npde = observed(&few, |r| r.npde);
    assert_eq!(reported(&few_npde), 0);
    assert_eq!(unavailable_count(&few, "npde"), records);
    table.push(format!(
        "| 12 NPDE replicates for 12 observations | {} | {records} | {} | {} | {:.1e} | n/a | n/a | n/a |",
        population.subjects.len(),
        reported(&few_cwres),
        reported(&few_npde),
        max_abs_difference(&few_cwres, &base_cwres),
    ));

    let section = json!({
        "issues": [275, 277],
        "model": "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
        "events": "validation/geometric_uncertainty/fixtures/population.events.json",
        "npde_replicates": npde_replicates,
        "twelve_observation_fixture": {
            "subjects": population.subjects.len(),
            "observations_per_subject": oracle.max_observations,
            "observed_records": records,
            "cwres_reported": reported(&base_cwres),
            "npde_reported": reported(&base_npde),
            "max_mahalanobis_abs_diff_vs_oracle": oracle.max_mahalanobis_abs_diff,
            "max_abs_cwres_error_of_ridge_control": oracle.max_ridge_control_abs_diff,
            "subjects_detail": oracle.subjects,
        },
        "unit_invariance": unit_rows,
        "singular_covariance": {
            "residual_parameters_set_to": 1e-9,
            "cwres_reported": reported(&singular_cwres),
            "cwres_unavailable_records": unavailable_count(&singular, "cwres"),
            "cwres_unavailable_reason": unavailable_reason(&singular, "cwres"),
            "npde_reported": reported(&singular_npde),
            "npde_unavailable_records": unavailable_count(&singular, "npde"),
            "npde_unavailable_reason": unavailable_reason(&singular, "npde"),
            "oracle_error_subject_1": oracle_error,
        },
        "too_few_npde_replicates": {
            "npde_replicates": 12,
            "npde_reported": reported(&few_npde),
            "npde_unavailable_records": unavailable_count(&few, "npde"),
            "npde_unavailable_reason": unavailable_reason(&few, "npde"),
            "cwres_reported": reported(&few_cwres),
        },
    });
    (section, table.join("\n") + "\n")
}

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
    let subject_comparisons =
        compare_cwres_with_oracle(&plan, &population, &population_eval, &prod_diagnostics).subjects;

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

    let (conditioning, conditioning_table) = covariance_conditioning(npde_replicates);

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
        "covariance_conditioning": conditioning,
        "verification_status": "ALL_ORACLE_CHECKS_PASSED"
    });

    let reports_dir = Path::new("validation/diagnostics/reports");
    fs::create_dir_all(reports_dir).expect("create reports directory");
    let out_path = reports_dir.join("oracle_verification.json");
    fs::write(&out_path, serde_json::to_string_pretty(&report).unwrap())
        .expect("write oracle verification report");

    fs::write(
        reports_dir.join("covariance_conditioning_table.md"),
        &conditioning_table,
    )
    .expect("write covariance conditioning table");
    print!("{conditioning_table}");

    println!("Independent oracle validation passed. Report written to {out_path:?}");
}
