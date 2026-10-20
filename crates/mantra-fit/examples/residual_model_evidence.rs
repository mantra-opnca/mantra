//! Quantitative evidence for the built-in normal-family residual models (`additive_normal`,
//! `proportional_normal`, `combined_normal`, `power_normal`, `combined_sd_normal`, `log_normal`)
//! — issue #188 for the two newest kinds.
//!
//! Writes `validation/likelihood/reports/evidence.json`: per kind, the accuracy of `variance`
//! and `fisher_weight` against an independently hand-coded reference formula over a grid of
//! predictions and residual-parameter values, and parameter-recovery results (issue #188's
//! `power_normal`/`combined_sd_normal`/`sample_size_scaled` scenarios — `transform_both_sides`
//! has its own dedicated recovery study in `tbs_likelihood_evidence.rs`, since it needs a
//! box_cox-consistent simulator the generic one here does not provide) through the default `Rtr`
//! optimizer. `validation/scripts/plot_residual_models.py` renders the figures and README tables
//! from this file; nothing in the README is typed by hand.
use mantra_types::math;

#[path = "../tests/support/library_recovery.rs"]
mod recovery;

use mantra_model::ResidualError;
use recovery::residual_model_scenarios;
use serde_json::{json, Value};

const RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / (1.0 + want.abs())
}

/// Independently hand-coded (not calling `ResidualError::variance`/`fisher_weight`) reference
/// `(V(pred), I(pred))` for each kind.
fn reference(residual: &ResidualError, pred: f64) -> (f64, f64) {
    match residual {
        ResidualError::Additive { sigma_add } => {
            (sigma_add * sigma_add, 1.0 / (sigma_add * sigma_add))
        }
        ResidualError::Proportional { sigma_prop } => {
            let v = (sigma_prop * pred).powi(2);
            (v, 1.0 / v + 2.0 / (pred * pred))
        }
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            let v = sigma_add * sigma_add + (sigma_prop * pred).powi(2);
            let dv = 2.0 * sigma_prop * sigma_prop * pred;
            (v, 1.0 / v + 0.5 * (dv / v).powi(2))
        }
        ResidualError::Power { sigma_prop, power } => {
            let v = (sigma_prop * math::powf(pred.abs(), *power)).powi(2);
            (v, 1.0 / v + 2.0 * power * power / (pred * pred))
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let sigma = sigma_add + sigma_prop * pred.abs();
            let v = sigma * sigma;
            (v, (1.0 + 2.0 * sigma_prop * sigma_prop) / v)
        }
        ResidualError::LogNormal { sigma_log } => {
            let v = sigma_log * sigma_log;
            (v, 1.0 / (sigma_log * pred).powi(2))
        }
        ResidualError::Custom(_) => unreachable!("not exercised for the native normal family"),
    }
}

fn kind_name(residual: &ResidualError) -> &'static str {
    match residual {
        ResidualError::Additive { .. } => "additive_normal",
        ResidualError::Proportional { .. } => "proportional_normal",
        ResidualError::Combined { .. } => "combined_normal",
        ResidualError::Power { .. } => "power_normal",
        ResidualError::CombinedSd { .. } => "combined_sd_normal",
        ResidualError::LogNormal { .. } => "log_normal",
        ResidualError::Custom(_) => "custom",
    }
}

fn accuracy_case(residual: ResidualError) -> Value {
    let preds = [0.5_f64, 1.0, 2.0, 5.0, 10.0];
    let mut v_errors = Vec::new();
    let mut i_errors = Vec::new();
    for &pred in &preds {
        let (v_ref, i_ref) = reference(&residual, pred);
        v_errors.push(rel_err(residual.variance(pred, None), v_ref));
        i_errors.push(rel_err(residual.fisher_weight(pred, None), i_ref));
    }
    json!({
        "kind": kind_name(&residual),
        "variance_max_rel_error": v_errors.iter().cloned().fold(0.0_f64, f64::max),
        "fisher_weight_max_rel_error": i_errors.iter().cloned().fold(0.0_f64, f64::max),
    })
}

fn main() {
    let cases: Vec<Value> = vec![
        accuracy_case(ResidualError::Additive { sigma_add: 0.5 }),
        accuracy_case(ResidualError::Proportional { sigma_prop: 0.2 }),
        accuracy_case(ResidualError::Combined {
            sigma_add: 0.3,
            sigma_prop: 0.15,
        }),
        accuracy_case(ResidualError::Power {
            sigma_prop: 0.2,
            power: 1.3,
        }),
        accuracy_case(ResidualError::CombinedSd {
            sigma_add: 0.3,
            sigma_prop: 0.15,
        }),
        accuracy_case(ResidualError::LogNormal { sigma_log: 0.25 }),
    ];

    let mut recovery_rows = Vec::new();
    for scenario in residual_model_scenarios() {
        let mut per_param: std::collections::BTreeMap<&str, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut converged = 0;
        let mut max_gradient_norm = 0.0_f64;
        for &seed in &RECOVERY_SEEDS {
            for r in recovery::run(&scenario, seed) {
                per_param.entry(r.id).or_default().push(r.estimate);
                if r.converged {
                    converged += 1;
                }
                max_gradient_norm = max_gradient_norm.max(r.final_gradient_norm);
            }
        }
        let fits = RECOVERY_SEEDS.len();
        for (id, truth, _, start) in &scenario.residuals {
            let estimates = &per_param[id];
            let median = quantile(estimates, 0.5);
            recovery_rows.push(json!({
                "scenario": scenario.label,
                "parameter": id,
                "truth": truth,
                "start": start,
                "median": median,
                "q25": quantile(estimates, 0.25),
                "q75": quantile(estimates, 0.75),
                "converged": converged / scenario.residuals.len(),
                "fits": fits,
                "max_final_gradient_norm": max_gradient_norm,
            }));
        }
    }

    let max_v_error = cases
        .iter()
        .map(|c| c["variance_max_rel_error"].as_f64().unwrap())
        .fold(0.0_f64, f64::max);
    let max_i_error = cases
        .iter()
        .map(|c| c["fisher_weight_max_rel_error"].as_f64().unwrap())
        .fold(0.0_f64, f64::max);

    let report = json!({"cases": cases, "recovery": recovery_rows});
    std::fs::create_dir_all("validation/likelihood/reports").unwrap();
    std::fs::write(
        "validation/likelihood/reports/evidence.json",
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "wrote validation/likelihood/reports/evidence.json ({} kinds, {} recovery rows, max variance rel error {:.2e}, max fisher weight rel error {:.2e})",
        cases.len(), recovery_rows.len(), max_v_error, max_i_error
    );
}
